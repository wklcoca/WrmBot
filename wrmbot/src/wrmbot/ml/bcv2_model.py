"""Independent, synthetic-first BC-v2 model and training interface.

BC-v2 deliberately does not deserialize or extend the BC-v1 model.  Its input
is a fixed, causal projection of the G1 feature contract; its future-oriented
G2 labels stay on a supervision-only side channel.  The module provides a
small recurrent model and one checked update so the complete interface can be
exercised with synthetic tensors before a real generation is authorized.

The implementation is intentionally self-contained at the data boundary:
callers must provide already-materialized tensors and explicit masks.  No
replay reader, label reader, holdout path, generation writer, or online policy
is present here.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from wrmbot.rules import (
    CANDIDATE_RUNTIME_CONTRACT_V2_ID,
    CANDIDATE_RUNTIME_CONTRACT_V2_SHA256,
)

from wrmbot.evaluation.closed_loop import (
    BCV2ScheduledSamplingSchedule,
    FeedbackSource,
)

from .bcv2_g1_features import (
    BCV2_G1_FEATURE_CHANNELS,
    BCV2_G1_FEATURE_CONTRACT_ID,
    BCV2_G1_FEATURE_CONTRACT_SHA256,
    BCV2G1FeatureFrame,
)
from .bcv2_g2 import (
    BCV2_G2_PROTOCOL_ID,
    BCV2_G2_TARGET_SCHEMA,
    G2_EVENT_NAMES,
)
from .bcv2_materialize import (
    BCV2_CANDIDATE_FEATURE_DIM,
    BCV2_CANDIDATE_FEATURE_NAMES,
    BCV2_CANDIDATE_FEATURE_SCALES,
    BCV2_GLOBAL_FEATURE_DIM,
    BCV2_GLOBAL_FEATURE_NAMES,
    BCV2_MATERIALIZATION_CONTRACT_SHA256,
    BCV2_MATERIALIZATION_PROTOCOL,
)


BCV2_MODEL_PROTOCOL = "bcv2-model-training-v1"
BCV2_MODEL_CONFIG_VERSION = 1
BCV2_POSITION_CHANNELS = 2
BCV2_GLOBAL_FEATURES = 4
BCV2_PREVIOUS_ACTION_FEATURES = 11
BCV2_ACTION_CLASSES = 9
BCV2_EVENT_CLASSES = len(G2_EVENT_NAMES)
BCV2_DEFAULT_CANDIDATE_FEATURES = BCV2_CANDIDATE_FEATURE_DIM

BCV2_LOSS_WEIGHTS = {
    "candidate": 1.0,
    "action": 1.0,
    "value": 0.25,
    "event": 0.25,
    "home_risk": 0.25,
}


class BCV2ModelError(ValueError):
    """Stable fail-closed error for malformed BC-v2 tensors or states."""


class BCV2TrainingError(RuntimeError):
    """Raised when a BC-v2 update would violate a finite/mask invariant."""


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("ascii")


def bcv2_model_contract() -> dict[str, Any]:
    """Return the versioned model/training contract description."""

    return {
        "protocol": BCV2_MODEL_PROTOCOL,
        "version": BCV2_MODEL_CONFIG_VERSION,
        "input": {
            "causal_feature_contract": BCV2_G1_FEATURE_CONTRACT_ID,
            "causal_feature_contract_sha256": BCV2_G1_FEATURE_CONTRACT_SHA256,
            "feature_channels": BCV2_G1_FEATURE_CHANNELS,
            "position_channels": BCV2_POSITION_CHANNELS,
            "global_features": BCV2_GLOBAL_FEATURES,
            "previous_action_features": BCV2_PREVIOUS_ACTION_FEATURES,
            "candidate_feature_contract": BCV2_MATERIALIZATION_PROTOCOL,
            "candidate_feature_contract_sha256": BCV2_MATERIALIZATION_CONTRACT_SHA256,
            "candidate_feature_names": list(BCV2_CANDIDATE_FEATURE_NAMES),
            "candidate_feature_scales": dict(BCV2_CANDIDATE_FEATURE_SCALES),
            "candidate_feature_dim": BCV2_CANDIDATE_FEATURE_DIM,
            "global_feature_names": list(BCV2_GLOBAL_FEATURE_NAMES),
            "global_feature_dim": BCV2_GLOBAL_FEATURE_DIM,
        },
        "candidate_runtime_contract": {
            "contract_id": CANDIDATE_RUNTIME_CONTRACT_V2_ID,
            "contract_sha256": CANDIDATE_RUNTIME_CONTRACT_V2_SHA256,
        },
        "heads": {
            "candidate": "masked_multi_positive_log_loss",
            "action": "masked_flattened_action_cross_entropy",
            "value": "masked_mean_squared_error",
            "g2_protocol": BCV2_G2_PROTOCOL_ID,
            "g2_event": BCV2_G2_TARGET_SCHEMA,
            "g2_event_names": list(G2_EVENT_NAMES),
            "g2_home_risk": "masked_binary_cross_entropy_with_logits",
        },
        "loss_weights": dict(BCV2_LOSS_WEIGHTS),
        "history": {
            "source": "teacher_or_model_per_frame",
            "turn_zero": "teacher_initial_action",
            "model_action_feedback": "argmax_stop_gradient",
            "chunk_boundary": "hidden_and_feedback_stop_gradient",
            "padding": "zero_outputs_and_preserve_hidden",
        },
        "future_label_separation": "g2_targets_never_enter_model_inputs",
        "boundary": "synthetic_only_no_real_generation_or_bcv1_checkpoint_mixing",
    }


BCV2_MODEL_CONTRACT_SHA256 = sha256(
    _canonical_bytes(bcv2_model_contract())
).hexdigest()


def _require_finite_array(value: Any, name: str) -> jnp.ndarray:
    try:
        result = jnp.asarray(value, dtype=jnp.float32)
    except (TypeError, ValueError) as exc:
        raise BCV2ModelError(f"invalid_{name}") from exc
    if not bool(jnp.all(jnp.isfinite(result))):
        raise BCV2ModelError(f"non_finite_{name}")
    return result


def _require_binary_array(value: Any, name: str) -> jnp.ndarray:
    result = _require_finite_array(value, name)
    values = np.asarray(result)
    if not np.all(np.logical_or(values == 0.0, values == 1.0)):
        raise BCV2ModelError(f"non_binary_{name}")
    return result


def _require_probability_array(value: Any, name: str) -> jnp.ndarray:
    result = _require_finite_array(value, name)
    if bool(jnp.any(result < 0.0)) or bool(jnp.any(result > 1.0)):
        raise BCV2ModelError(f"out_of_range_{name}")
    return result


def _is_tracer(value: Any) -> bool:
    """Return whether ``value`` is being transformed by JAX.

    Host-side contract checks intentionally use Python booleans, but an
    optional initial hidden state can be differentiated by callers.  Do not
    force a tracer back to the host while a gradient/JIT transformation is
    active; finite checks for such values are performed by the training
    boundary after the transformed computation returns.
    """

    return isinstance(value, jax.core.Tracer)


def _position_grid(height: int, width: int) -> jnp.ndarray:
    if type(height) is not int or type(width) is not int or height < 1 or width < 1:
        raise BCV2ModelError("invalid_position_grid_shape")
    rows = np.linspace(0.0, 1.0, height, dtype=np.float32)
    cols = np.linspace(0.0, 1.0, width, dtype=np.float32)
    row_grid, col_grid = np.meshgrid(rows, cols, indexing="ij")
    return jnp.asarray(np.stack((row_grid, col_grid), axis=0))


def bcv2_g1_feature_tensor(frame: BCV2G1FeatureFrame) -> jnp.ndarray:
    """Convert one validated G1 frame into a model input tensor."""

    if not isinstance(frame, BCV2G1FeatureFrame):
        raise BCV2ModelError("g1_feature_frame_required")
    if frame.contract_sha256 != BCV2_G1_FEATURE_CONTRACT_SHA256:
        raise BCV2ModelError("g1_feature_contract_mismatch")
    result = _require_finite_array(frame.values, "g1_features")
    if result.shape != frame.shape:
        raise BCV2ModelError("g1_feature_tensor_shape_mismatch")
    if bool(jnp.any(result < -1.0)) or bool(jnp.any(result > 1.0)):
        raise BCV2ModelError("g1_feature_tensor_out_of_range")
    return result


def initial_bcv2_previous_action() -> jnp.ndarray:
    """Return the canonical turn-zero history vector (PASS sentinel)."""

    result = np.zeros((BCV2_PREVIOUS_ACTION_FEATURES,), dtype=np.float32)
    result[0] = 1.0
    return jnp.asarray(result)


def _decode_action_logits(action_logits: Any) -> jnp.ndarray:
    """Convert one action map to a stopped-gradient history feature vector."""

    if getattr(action_logits, "ndim", None) != 3:
        raise BCV2ModelError("invalid_action_logits_rank")
    channels, height, width = map(int, action_logits.shape)
    if channels != BCV2_ACTION_CLASSES or height < 1 or width < 1:
        raise BCV2ModelError("invalid_action_logits_shape")
    flat_index = jnp.argmax(action_logits.reshape(-1))
    cell_count = height * width
    action_class = flat_index // cell_count
    cell_index = flat_index % cell_count
    row = cell_index // width
    col = cell_index % width
    result = jnp.zeros((BCV2_PREVIOUS_ACTION_FEATURES,), dtype=jnp.float32)
    result = result.at[action_class].set(1.0)
    result = result.at[9].set(row / float(max(height - 1, 1)))
    result = result.at[10].set(col / float(max(width - 1, 1)))
    return jax.lax.stop_gradient(result)


def bcv2_decode_action_feedback(action_logits: Any) -> jnp.ndarray:
    """Public, contract-bound conversion used by offline diagnostics.

    The returned vector is the same stopped-gradient history representation
    used inside the recurrent scan.  Keeping this small wrapper public avoids
    downstream adapters reaching into a private implementation symbol.
    """

    return _decode_action_logits(action_logits)


@dataclass(frozen=True, slots=True)
class BCV2ModelConfig:
    """Static model dimensions included in checkpoint/provenance bindings."""

    hidden: int = 32
    candidate_features: int = BCV2_DEFAULT_CANDIDATE_FEATURES
    action_classes: int = BCV2_ACTION_CLASSES
    feature_channels: int = BCV2_G1_FEATURE_CHANNELS
    position_channels: int = BCV2_POSITION_CHANNELS
    global_features: int = BCV2_GLOBAL_FEATURES
    previous_action_features: int = BCV2_PREVIOUS_ACTION_FEATURES

    def __post_init__(self) -> None:
        for name in (
            "hidden",
            "candidate_features",
            "action_classes",
            "feature_channels",
            "position_channels",
            "global_features",
            "previous_action_features",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise BCV2ModelError(f"invalid_model_config_{name}")
        if self.hidden < 8:
            raise BCV2ModelError("model_hidden_too_small")
        if self.action_classes != BCV2_ACTION_CLASSES:
            raise BCV2ModelError("model_action_class_contract_mismatch")
        if self.feature_channels != BCV2_G1_FEATURE_CHANNELS:
            raise BCV2ModelError("model_g1_channel_contract_mismatch")
        if self.position_channels != BCV2_POSITION_CHANNELS:
            raise BCV2ModelError("model_position_channel_contract_mismatch")
        if self.global_features != BCV2_GLOBAL_FEATURES:
            raise BCV2ModelError("model_global_feature_contract_mismatch")
        if self.previous_action_features != BCV2_PREVIOUS_ACTION_FEATURES:
            raise BCV2ModelError("model_previous_action_contract_mismatch")
        if self.candidate_features != BCV2_CANDIDATE_FEATURE_DIM:
            raise BCV2ModelError("model_candidate_feature_contract_mismatch")

    def as_dict(self) -> dict[str, Any]:
        return {
            "protocol": BCV2_MODEL_PROTOCOL,
            "contract_sha256": BCV2_MODEL_CONTRACT_SHA256,
            "hidden": self.hidden,
            "candidate_features": self.candidate_features,
            "action_classes": self.action_classes,
            "feature_channels": self.feature_channels,
            "position_channels": self.position_channels,
            "global_features": self.global_features,
            "previous_action_features": self.previous_action_features,
        }

    @property
    def sha256(self) -> str:
        return sha256(_canonical_bytes(self.as_dict())).hexdigest()


class BCV2Model(eqx.Module):
    """Small recurrent BC-v2 model with independent G2 auxiliary heads."""

    conv_in: eqx.nn.Conv2d
    conv_res: eqx.nn.Conv2d
    global_proj: eqx.nn.Linear
    previous_action_proj: eqx.nn.Linear
    feature_summary_proj: eqx.nn.Linear
    frame_proj: eqx.nn.Linear
    gru: eqx.nn.GRUCell
    candidate_proj: eqx.nn.Linear
    interaction: eqx.nn.Linear
    candidate_head: eqx.nn.Linear
    action_context: eqx.nn.Linear
    action_head: eqx.nn.Conv2d
    value_head: eqx.nn.Linear
    event_head: eqx.nn.Linear
    home_risk_head: eqx.nn.Linear
    hidden: int = eqx.field(static=True)
    candidate_features: int = eqx.field(static=True)
    contract_sha256: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        hidden: int = 32,
        candidate_features: int = BCV2_DEFAULT_CANDIDATE_FEATURES,
        key: Any,
    ) -> None:
        config = BCV2ModelConfig(
            hidden=hidden,
            candidate_features=candidate_features,
        )
        if getattr(key, "shape", None) != (2,):
            raise BCV2ModelError("invalid_model_key")
        keys = jax.random.split(key, 15)
        self.hidden = config.hidden
        self.candidate_features = config.candidate_features
        self.contract_sha256 = BCV2_MODEL_CONTRACT_SHA256
        self.conv_in = eqx.nn.Conv2d(
            config.feature_channels + config.position_channels,
            config.hidden,
            kernel_size=3,
            padding=1,
            key=keys[0],
        )
        self.conv_res = eqx.nn.Conv2d(
            config.hidden,
            config.hidden,
            kernel_size=3,
            padding=1,
            key=keys[1],
        )
        self.global_proj = eqx.nn.Linear(
            config.global_features, config.hidden, key=keys[2]
        )
        self.previous_action_proj = eqx.nn.Linear(
            config.previous_action_features,
            config.hidden,
            key=keys[3],
        )
        self.feature_summary_proj = eqx.nn.Linear(
            config.feature_channels, config.hidden, key=keys[4]
        )
        self.frame_proj = eqx.nn.Linear(config.hidden * 4, config.hidden, key=keys[5])
        self.gru = eqx.nn.GRUCell(config.hidden, config.hidden, key=keys[6])
        self.candidate_proj = eqx.nn.Linear(
            config.candidate_features, config.hidden, key=keys[7]
        )
        self.interaction = eqx.nn.Linear(config.hidden * 2, config.hidden, key=keys[8])
        self.candidate_head = eqx.nn.Linear(config.hidden, 1, key=keys[9])
        self.action_context = eqx.nn.Linear(config.hidden, config.hidden, key=keys[10])
        self.action_head = eqx.nn.Conv2d(
            config.hidden, config.action_classes, kernel_size=1, key=keys[11]
        )
        self.value_head = eqx.nn.Linear(config.hidden, 1, key=keys[12])
        self.event_head = eqx.nn.Linear(config.hidden, BCV2_EVENT_CLASSES, key=keys[13])
        self.home_risk_head = eqx.nn.Linear(config.hidden, 1, key=keys[14])

    def step(
        self,
        feature_grid: Any,
        position_grid: Any,
        global_features: Any,
        candidate_features: Any,
        previous_action: Any,
        hidden: Any,
    ) -> tuple[Any, Any, Any, Any, Any, Any]:
        """Run one batch-major recurrent step."""

        current_input = jnp.concatenate((feature_grid, position_grid), axis=1)
        current = jax.nn.tanh(jax.vmap(self.conv_in)(current_input))
        current = jax.nn.tanh(current + jax.vmap(self.conv_res)(current))
        frame = jax.nn.tanh(
            jax.vmap(self.frame_proj)(
                jnp.concatenate(
                    (
                        jnp.mean(current, axis=(2, 3)),
                        jax.vmap(self.global_proj)(global_features),
                        jax.vmap(self.previous_action_proj)(previous_action),
                        jax.vmap(self.feature_summary_proj)(
                            jnp.mean(feature_grid, axis=(2, 3))
                        ),
                    ),
                    axis=1,
                )
            )
        )
        next_hidden = jax.vmap(self.gru)(frame, hidden)
        candidates = jax.vmap(
            lambda row: jax.vmap(self.candidate_proj)(row)
        )(candidate_features)
        context = jnp.broadcast_to(next_hidden[:, None, :], candidates.shape)
        interactions = jax.vmap(
            lambda row: jax.vmap(self.interaction)(row)
        )(
            jnp.concatenate((candidates, context), axis=-1)
        )
        candidate_logits = jax.vmap(
            lambda row: jax.vmap(self.candidate_head)(row)
        )(
            jax.nn.tanh(interactions)
        ).squeeze(-1)
        action_features = jax.nn.tanh(
            current + jax.vmap(self.action_context)(next_hidden)[:, :, None, None]
        )
        action_logits = jax.vmap(self.action_head)(action_features)
        value = jax.vmap(self.value_head)(next_hidden).squeeze(-1)
        event_logits = jax.vmap(self.event_head)(next_hidden)
        home_risk_logits = jax.vmap(self.home_risk_head)(next_hidden).squeeze(-1)
        return (
            candidate_logits,
            action_logits,
            value,
            event_logits,
            home_risk_logits,
            next_hidden,
        )


@dataclass(frozen=True, slots=True)
class BCV2SequenceBatch:
    """Validated batch-major tensors for a causal BC-v2 sequence."""

    feature_grid: Any
    position_grid: Any
    global_features: Any
    candidate_features: Any
    candidate_mask: Any
    positive_mask: Any
    action_mask: Any
    action_target: Any
    teacher_previous_action: Any
    history_source: Any
    step_mask: Any
    loss_mask: Any
    episode_start: Any
    value_target: Any
    value_mask: Any
    event_target: Any
    event_mask: Any
    home_risk_target: Any
    home_risk_mask: Any

    def __post_init__(self) -> None:
        arrays = {
            name: _require_finite_array(getattr(self, name), name)
            for name in (
                "feature_grid",
                "position_grid",
                "global_features",
                "candidate_features",
                "candidate_mask",
                "positive_mask",
                "action_mask",
                "action_target",
                "teacher_previous_action",
                "history_source",
                "step_mask",
                "loss_mask",
                "episode_start",
                "value_target",
                "value_mask",
                "event_target",
                "event_mask",
                "home_risk_target",
                "home_risk_mask",
            )
        }
        for name in (
            "candidate_mask",
            "positive_mask",
            "action_mask",
            "action_target",
            "history_source",
            "step_mask",
            "loss_mask",
            "episode_start",
            "value_mask",
            "event_mask",
            "home_risk_mask",
        ):
            arrays[name] = _require_binary_array(arrays[name], name)
        arrays["value_target"] = _require_probability_array(
            arrays["value_target"], "value_target"
        )
        arrays["event_target"] = _require_probability_array(
            arrays["event_target"], "event_target"
        )
        arrays["home_risk_target"] = _require_probability_array(
            arrays["home_risk_target"], "home_risk_target"
        )

        feature = arrays["feature_grid"]
        if feature.ndim != 5:
            raise BCV2ModelError("invalid_feature_grid_rank")
        batch, steps, channels, height, width = map(int, feature.shape)
        if batch < 1 or steps < 1 or channels != BCV2_G1_FEATURE_CHANNELS:
            raise BCV2ModelError("invalid_feature_grid_shape")
        if height < 1 or width < 1:
            raise BCV2ModelError("invalid_feature_grid_spatial_shape")
        if bool(jnp.any(feature < -1.0)) or bool(jnp.any(feature > 1.0)):
            raise BCV2ModelError("feature_grid_out_of_range")
        if arrays["position_grid"].shape != (batch, steps, BCV2_POSITION_CHANNELS, height, width):
            raise BCV2ModelError("position_grid_shape_mismatch")
        if bool(jnp.any(arrays["position_grid"] < 0.0)) or bool(
            jnp.any(arrays["position_grid"] > 1.0)
        ):
            raise BCV2ModelError("position_grid_out_of_range")
        if arrays["global_features"].shape != (batch, steps, BCV2_GLOBAL_FEATURES):
            raise BCV2ModelError("global_features_shape_mismatch")
        candidates = arrays["candidate_features"]
        if candidates.ndim != 4 or candidates.shape[:2] != (batch, steps):
            raise BCV2ModelError("candidate_features_shape_mismatch")
        candidate_count, candidate_features = map(int, candidates.shape[2:])
        if candidate_count < 1 or candidate_features < 1:
            raise BCV2ModelError("invalid_candidate_feature_shape")
        for name in ("candidate_mask", "positive_mask"):
            if arrays[name].shape != (batch, steps, candidate_count):
                raise BCV2ModelError(f"{name}_shape_mismatch")
        if bool(jnp.any(arrays["positive_mask"] > arrays["candidate_mask"])):
            raise BCV2ModelError("positive_mask_exceeds_candidate_mask")
        for name in (
            "action_mask",
            "action_target",
        ):
            if arrays[name].shape != (batch, steps, BCV2_ACTION_CLASSES, height, width):
                raise BCV2ModelError(f"{name}_shape_mismatch")
        if arrays["teacher_previous_action"].shape != (
            batch,
            steps,
            BCV2_PREVIOUS_ACTION_FEATURES,
        ):
            raise BCV2ModelError("teacher_previous_action_shape_mismatch")
        if bool(jnp.any(arrays["teacher_previous_action"] < 0.0)) or bool(
            jnp.any(arrays["teacher_previous_action"] > 1.0)
        ):
            raise BCV2ModelError("teacher_previous_action_out_of_range")
        for name in ("history_source", "step_mask", "loss_mask", "episode_start", "value_target", "value_mask", "home_risk_target", "home_risk_mask"):
            if arrays[name].shape != (batch, steps):
                raise BCV2ModelError(f"{name}_shape_mismatch")
        if arrays["event_target"].shape != (batch, steps, BCV2_EVENT_CLASSES):
            raise BCV2ModelError("event_target_shape_mismatch")
        if arrays["event_mask"].shape != (batch, steps, BCV2_EVENT_CLASSES):
            raise BCV2ModelError("event_mask_shape_mismatch")
        if bool(jnp.any(arrays["loss_mask"] > arrays["step_mask"])):
            raise BCV2ModelError("loss_mask_exceeds_step_mask")
        if bool(jnp.any(arrays["episode_start"] > arrays["step_mask"])):
            raise BCV2ModelError("episode_start_on_padding")
        if bool(jnp.any(arrays["history_source"][:, 0] > 0.0)):
            raise BCV2ModelError("turn_zero_model_history_forbidden")
        if bool(
            jnp.any(
                (arrays["episode_start"] > 0.5)
                & (arrays["history_source"] > 0.5)
            )
        ):
            raise BCV2ModelError("episode_start_model_history_forbidden")
        # Every active frame has at least one legal action and candidate.  A
        # padded frame may be all zero and contributes no loss.
        active = arrays["step_mask"] > 0.5
        # Padding is a trailing-only representation. Allowing an active frame
        # after an inactive one would make recurrent history depend on an
        # ambiguous gap and invalidate fixed-bucket equivalence.
        seen_inactive = jnp.cumsum((~active).astype(jnp.int32), axis=1) > 0
        if bool(jnp.any(active & seen_inactive)):
            raise BCV2ModelError("active_frame_after_padding")
        if bool(jnp.any(jnp.sum(arrays["action_mask"], axis=(2, 3, 4)) < active)):
            raise BCV2ModelError("active_frame_missing_legal_action")
        if bool(jnp.any(jnp.sum(arrays["candidate_mask"], axis=2) < active)):
            raise BCV2ModelError("active_frame_missing_candidate")
        supervised = active & (arrays["loss_mask"] > 0.5)
        if bool(jnp.any(jnp.sum(arrays["positive_mask"], axis=2) < supervised)):
            raise BCV2ModelError("supervised_frame_missing_positive_candidate")
        action_target_mass = jnp.sum(arrays["action_target"], axis=(2, 3, 4))
        if bool(jnp.any((action_target_mass != 1.0) & supervised)):
            raise BCV2ModelError("supervised_action_target_not_one_hot")
        target_legal = jnp.sum(arrays["action_target"] * arrays["action_mask"], axis=(2, 3, 4))
        if bool(jnp.any((target_legal != 1.0) & supervised)):
            raise BCV2ModelError("supervised_action_target_outside_mask")
        for name, array in arrays.items():
            object.__setattr__(self, name, array)

    @property
    def batch_size(self) -> int:
        return int(self.feature_grid.shape[0])

    @property
    def time_steps(self) -> int:
        return int(self.feature_grid.shape[1])

    @property
    def candidate_count(self) -> int:
        return int(self.candidate_features.shape[2])

    @property
    def candidate_feature_count(self) -> int:
        return int(self.candidate_features.shape[3])


@dataclass(frozen=True, slots=True)
class BCV2ForwardOutput:
    candidate_logits: Any
    action_logits: Any
    value: Any
    event_logits: Any
    home_risk_logits: Any
    hidden: Any


def scheduled_history_source_mask(
    schedule: BCV2ScheduledSamplingSchedule,
    *,
    optimizer_step: int,
    batch_size: int,
    time_steps: int,
) -> jnp.ndarray:
    """Build a batch-major 0/1 history-source mask from the stable schedule."""

    if not isinstance(schedule, BCV2ScheduledSamplingSchedule):
        raise BCV2ModelError("invalid_scheduled_sampling_schedule")
    if type(batch_size) is not int or batch_size < 1:
        raise BCV2ModelError("invalid_schedule_batch_size")
    if type(time_steps) is not int or time_steps < 1:
        raise BCV2ModelError("invalid_schedule_time_steps")
    sources = schedule.sources_for(optimizer_step, time_steps)
    encoded = np.asarray(
        [float(source is FeedbackSource.MODEL) for source in sources],
        dtype=np.float32,
    )
    encoded[0] = 0.0
    return jnp.asarray(np.broadcast_to(encoded, (batch_size, time_steps)))


def _initial_hidden(batch_size: int, hidden: int) -> jnp.ndarray:
    return jnp.zeros((batch_size, hidden), dtype=jnp.float32)


def _validate_forward_model(model: BCV2Model, batch: BCV2SequenceBatch) -> None:
    if not isinstance(model, BCV2Model):
        raise BCV2ModelError("invalid_bcv2_model")
    if model.contract_sha256 != BCV2_MODEL_CONTRACT_SHA256:
        raise BCV2ModelError("bcv2_model_contract_mismatch")
    if model.candidate_features != batch.candidate_feature_count:
        raise BCV2ModelError("candidate_feature_count_model_mismatch")


def bcv2_forward(
    model: BCV2Model,
    batch: BCV2SequenceBatch,
    *,
    initial_hidden: Any | None = None,
    chunk_size: int | None = None,
) -> BCV2ForwardOutput:
    """Run a causal sequence, optionally detaching at fixed chunk boundaries."""

    _validate_forward_model(model, batch)
    if chunk_size is not None and (type(chunk_size) is not int or chunk_size < 1):
        raise BCV2ModelError("invalid_bcv2_chunk_size")
    if initial_hidden is None:
        hidden = _initial_hidden(batch.batch_size, model.hidden)
    else:
        if _is_tracer(initial_hidden):
            hidden = jnp.asarray(initial_hidden, dtype=jnp.float32)
        else:
            hidden = _require_finite_array(initial_hidden, "initial_hidden")
        if hidden.shape != (batch.batch_size, model.hidden):
            raise BCV2ModelError("initial_hidden_shape_mismatch")
    initial_previous = jnp.broadcast_to(
        initial_bcv2_previous_action(),
        (batch.batch_size, BCV2_PREVIOUS_ACTION_FEATURES),
    )

    time_major = (
        jnp.swapaxes(batch.feature_grid, 0, 1),
        jnp.swapaxes(batch.position_grid, 0, 1),
        jnp.swapaxes(batch.global_features, 0, 1),
        jnp.swapaxes(batch.candidate_features, 0, 1),
        jnp.swapaxes(batch.teacher_previous_action, 0, 1),
        jnp.swapaxes(batch.history_source, 0, 1),
        jnp.swapaxes(batch.step_mask, 0, 1),
        jnp.swapaxes(batch.episode_start, 0, 1),
    )

    def scan_step(carry: tuple[Any, Any, Any], inputs: tuple[Any, ...]):
        index, carry_hidden, previous_model = carry
        (
            feature,
            position,
            global_features,
            candidates,
            teacher_previous,
            source,
            step_mask,
            episode_start,
        ) = inputs
        episode = episode_start > 0.5
        reset_hidden = jnp.where(
            episode[:, None],
            _initial_hidden(batch.batch_size, model.hidden),
            carry_hidden,
        )
        reset_previous_model = jnp.where(
            episode[:, None], initial_previous, previous_model
        )
        carry_hidden = reset_hidden
        if chunk_size is not None:
            boundary = (index > 0) & (index % chunk_size == 0)
            carry_hidden = jax.lax.cond(
                boundary,
                lambda value: jax.lax.stop_gradient(value),
                lambda value: value,
                carry_hidden,
            )
            reset_previous_model = jax.lax.cond(
                boundary,
                lambda value: jax.lax.stop_gradient(value),
                lambda value: value,
                reset_previous_model,
            )
        use_model = source[:, None] > 0.5
        previous = jnp.where(use_model, reset_previous_model, teacher_previous)
        candidate_logits, action_logits, value, event_logits, home_logits, next_hidden = model.step(
            feature,
            position,
            global_features,
            candidates,
            previous,
            carry_hidden,
        )
        active = step_mask > 0.5
        next_hidden = jnp.where(active[:, None], next_hidden, carry_hidden)
        next_previous_model = jax.vmap(_decode_action_logits)(action_logits)
        next_previous_model = jnp.where(
            active[:, None], next_previous_model, reset_previous_model
        )
        candidate_logits = jnp.where(
            active[:, None], candidate_logits, jnp.zeros_like(candidate_logits)
        )
        action_logits = jnp.where(
            active[:, None, None, None], action_logits, jnp.zeros_like(action_logits)
        )
        value = jnp.where(active, value, jnp.zeros_like(value))
        event_logits = jnp.where(
            active[:, None], event_logits, jnp.zeros_like(event_logits)
        )
        home_logits = jnp.where(active, home_logits, jnp.zeros_like(home_logits))
        return (
            index + 1,
            next_hidden,
            next_previous_model,
        ), (
            candidate_logits,
            action_logits,
            value,
            event_logits,
            home_logits,
            next_hidden,
        )

    (_, final_hidden, _), outputs = jax.lax.scan(
        scan_step,
        (jnp.asarray(0, dtype=jnp.int32), hidden, initial_previous),
        time_major,
    )
    candidate, action, value, event, home, hidden_history = outputs
    return BCV2ForwardOutput(
        candidate_logits=jnp.swapaxes(candidate, 0, 1),
        action_logits=jnp.swapaxes(action, 0, 1),
        value=jnp.swapaxes(value, 0, 1),
        event_logits=jnp.swapaxes(event, 0, 1),
        home_risk_logits=jnp.swapaxes(home, 0, 1),
        hidden=final_hidden,
    )


def bcv2_forward_chunked(
    model: BCV2Model,
    batch: BCV2SequenceBatch,
    *,
    chunk_size: int = 32,
    initial_hidden: Any | None = None,
) -> BCV2ForwardOutput:
    """Named chunked entry point used by training and future profiling."""

    return bcv2_forward(
        model,
        batch,
        initial_hidden=initial_hidden,
        chunk_size=chunk_size,
    )


@dataclass(frozen=True, slots=True)
class BCV2Loss:
    total: Any
    candidate: Any
    action: Any
    value: Any
    event: Any
    home_risk: Any
    candidate_numerator: Any
    candidate_denominator: Any
    action_numerator: Any
    action_denominator: Any
    value_numerator: Any
    value_denominator: Any
    event_numerator: Any
    event_denominator: Any
    home_risk_numerator: Any
    home_risk_denominator: Any


def _masked_mean(values: Any, mask: Any) -> tuple[Any, Any, Any]:
    numerator = jnp.sum(values * mask)
    denominator = jnp.sum(mask)
    return numerator / jnp.maximum(denominator, 1.0), numerator, denominator


def _masked_candidate_loss(
    candidate_logits: Any,
    candidate_mask: Any,
    positive_mask: Any,
    supervision_mask: Any,
) -> tuple[Any, Any, Any]:
    """Compute the masked multi-positive candidate loss from checked tensors.

    Keeping this calculation separate makes the direction of the
    anti-``FREE_ACTION`` gradient explicit: when a semantic candidate is
    positive, its probability contributes to ``positive_mass`` while the
    sentinel does not.  The caller remains responsible for validating the
    batch-level masks before invoking this helper.
    """

    masked_logits = jnp.where(candidate_mask > 0.0, candidate_logits, -1e9)
    log_probs = jax.nn.log_softmax(masked_logits, axis=-1)
    positive_mass = jnp.sum(
        jnp.where(positive_mask > 0.0, jnp.exp(log_probs), 0.0),
        axis=-1,
    )
    values = -jnp.log(jnp.maximum(positive_mass, 1e-8))
    return _masked_mean(values, supervision_mask)


def _bce_with_logits(logits: Any, targets: Any) -> Any:
    return jnp.maximum(logits, 0.0) - logits * targets + jnp.log1p(
        jnp.exp(-jnp.abs(logits))
    )


def bcv2_loss(
    model: BCV2Model,
    batch: BCV2SequenceBatch,
    *,
    chunk_size: int = 32,
    loss_weights: dict[str, float] | None = None,
) -> BCV2Loss:
    """Compute all BC-v2 losses with independent raw mask denominators."""

    _validate_forward_model(model, batch)
    weights = dict(BCV2_LOSS_WEIGHTS if loss_weights is None else loss_weights)
    if set(weights) != set(BCV2_LOSS_WEIGHTS):
        raise BCV2ModelError("loss_weight_keys_mismatch")
    for name, weight in weights.items():
        if type(weight) not in (int, float) or not isfinite(float(weight)) or float(weight) < 0.0:
            raise BCV2ModelError(f"invalid_loss_weight_{name}")
    output = bcv2_forward_chunked(model, batch, chunk_size=chunk_size)
    supervision_mask = batch.step_mask * batch.loss_mask

    candidate, candidate_num, candidate_den = _masked_candidate_loss(
        output.candidate_logits,
        batch.candidate_mask,
        batch.positive_mask,
        supervision_mask,
    )

    flat_action_logits = jnp.where(
        batch.action_mask > 0.0,
        output.action_logits,
        -1e9,
    ).reshape(
        batch.batch_size,
        batch.time_steps,
        -1,
    )
    action_log_probs = jax.nn.log_softmax(flat_action_logits, axis=-1)
    action_targets = jnp.argmax(
        batch.action_target.reshape(batch.batch_size, batch.time_steps, -1),
        axis=-1,
    )
    selected_action = jnp.take_along_axis(
        action_log_probs,
        action_targets[..., None],
        axis=-1,
    ).squeeze(-1)
    action, action_num, action_den = _masked_mean(
        -selected_action,
        supervision_mask,
    )

    value_mask = supervision_mask * batch.value_mask
    value, value_num, value_den = _masked_mean(
        (output.value - batch.value_target) ** 2,
        value_mask,
    )
    event_mask = supervision_mask[..., None] * batch.event_mask
    event, event_num, event_den = _masked_mean(
        _bce_with_logits(output.event_logits, batch.event_target),
        event_mask,
    )
    home_mask = supervision_mask * batch.home_risk_mask
    home, home_num, home_den = _masked_mean(
        _bce_with_logits(output.home_risk_logits, batch.home_risk_target),
        home_mask,
    )
    total = (
        float(weights["candidate"]) * candidate
        + float(weights["action"]) * action
        + float(weights["value"]) * value
        + float(weights["event"]) * event
        + float(weights["home_risk"]) * home
    )
    return BCV2Loss(
        total=total,
        candidate=candidate,
        action=action,
        value=value,
        event=event,
        home_risk=home,
        candidate_numerator=candidate_num,
        candidate_denominator=candidate_den,
        action_numerator=action_num,
        action_denominator=action_den,
        value_numerator=value_num,
        value_denominator=value_den,
        event_numerator=event_num,
        event_denominator=event_den,
        home_risk_numerator=home_num,
        home_risk_denominator=home_den,
    )


def _finite_leaves(value: Any) -> bool:
    leaves = jax.tree_util.tree_leaves(value)
    return bool(leaves) and all(bool(jnp.all(jnp.isfinite(item))) for item in leaves)


def _finite_array_tree(value: Any) -> bool:
    """Check array leaves in a state tree; empty state trees are valid."""

    leaves = jax.tree_util.tree_leaves(eqx.filter(value, eqx.is_array))
    return all(bool(jnp.all(jnp.isfinite(item))) for item in leaves)


@dataclass(frozen=True, slots=True)
class BCV2StepResult:
    model: BCV2Model
    optimizer_state: Any
    losses: BCV2Loss
    losses_finite: bool
    gradients_finite: bool
    updates_finite: bool
    parameters_finite: bool
    optimizer_state_finite: bool = True


def bcv2_train_step(
    model: BCV2Model,
    optimizer: Any,
    optimizer_state: Any,
    batch: BCV2SequenceBatch,
    *,
    chunk_size: int = 32,
) -> BCV2StepResult:
    """Run one fail-closed optimizer update on an already-materialized batch."""

    _validate_forward_model(model, batch)
    if not _finite_array_tree(optimizer_state):
        raise BCV2TrainingError("non_finite_bcv2_optimizer_state")

    def objective(value: BCV2Model) -> Any:
        return bcv2_loss(value, batch, chunk_size=chunk_size).total

    before, gradients = eqx.filter_value_and_grad(objective)(model)
    gradients_finite = _finite_leaves(eqx.filter(gradients, eqx.is_array))
    if not bool(jnp.isfinite(before)) or not gradients_finite:
        raise BCV2TrainingError("non_finite_bcv2_gradient_or_loss")
    updates, next_optimizer_state = optimizer.update(
        gradients,
        optimizer_state,
        eqx.filter(model, eqx.is_array),
    )
    updates_finite = _finite_leaves(eqx.filter(updates, eqx.is_array))
    if not updates_finite:
        raise BCV2TrainingError("non_finite_bcv2_updates")
    optimizer_state_finite = _finite_array_tree(next_optimizer_state)
    if not optimizer_state_finite:
        raise BCV2TrainingError("non_finite_bcv2_optimizer_state")
    next_model = eqx.apply_updates(model, updates)
    parameters_finite = _finite_leaves(eqx.filter(next_model, eqx.is_array))
    if not parameters_finite:
        raise BCV2TrainingError("non_finite_bcv2_parameters")
    losses = bcv2_loss(next_model, batch, chunk_size=chunk_size)
    losses_finite = all(
        bool(jnp.isfinite(value))
        for value in (
            before,
            losses.total,
            losses.candidate,
            losses.action,
            losses.value,
            losses.event,
            losses.home_risk,
        )
    )
    if not losses_finite:
        raise BCV2TrainingError("non_finite_bcv2_post_update_loss")
    return BCV2StepResult(
        model=next_model,
        optimizer_state=next_optimizer_state,
        losses=losses,
        losses_finite=losses_finite,
        gradients_finite=gradients_finite,
        updates_finite=updates_finite,
        parameters_finite=parameters_finite,
        optimizer_state_finite=optimizer_state_finite,
    )


def bcv2_parameter_sha256(model: BCV2Model) -> str:
    """Hash model arrays in deterministic tree order for synthetic binding."""

    if not isinstance(model, BCV2Model):
        raise BCV2ModelError("invalid_bcv2_model")
    digest = sha256()
    for leaf in jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array)):
        value = np.asarray(leaf)
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(value.shape).encode("ascii"))
        digest.update(value.tobytes())
    return digest.hexdigest()


def save_bcv2_checkpoint(model: BCV2Model, path: str | Path) -> None:
    """Save only a synthetic checkpoint payload; no generation is created."""

    if not isinstance(model, BCV2Model):
        raise BCV2ModelError("invalid_bcv2_model")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    eqx.tree_serialise_leaves(str(destination), model)


def load_bcv2_checkpoint(template: BCV2Model, path: str | Path) -> BCV2Model:
    """Reload a checkpoint into an explicitly matching model template."""

    if not isinstance(template, BCV2Model):
        raise BCV2ModelError("invalid_bcv2_model_template")
    try:
        result = eqx.tree_deserialise_leaves(str(path), template)
    except (OSError, ValueError, TypeError) as exc:
        raise BCV2ModelError("bcv2_checkpoint_reload_failed") from exc
    if bcv2_parameter_sha256(result) == "":
        raise BCV2ModelError("bcv2_checkpoint_empty")
    return result


__all__ = [
    "BCV2_ACTION_CLASSES",
    "BCV2_DEFAULT_CANDIDATE_FEATURES",
    "BCV2_EVENT_CLASSES",
    "BCV2_GLOBAL_FEATURES",
    "BCV2_LOSS_WEIGHTS",
    "BCV2_MODEL_CONFIG_VERSION",
    "BCV2_MODEL_CONTRACT_SHA256",
    "BCV2_MODEL_PROTOCOL",
    "BCV2_POSITION_CHANNELS",
    "BCV2_PREVIOUS_ACTION_FEATURES",
    "BCV2Model",
    "BCV2ModelConfig",
    "BCV2ModelError",
    "BCV2ForwardOutput",
    "BCV2Loss",
    "BCV2SequenceBatch",
    "BCV2StepResult",
    "BCV2TrainingError",
    "bcv2_forward",
    "bcv2_forward_chunked",
    "bcv2_decode_action_feedback",
    "bcv2_g1_feature_tensor",
    "bcv2_loss",
    "bcv2_model_contract",
    "bcv2_parameter_sha256",
    "initial_bcv2_previous_action",
    "load_bcv2_checkpoint",
    "save_bcv2_checkpoint",
    "scheduled_history_source_mask",
    "bcv2_train_step",
]
