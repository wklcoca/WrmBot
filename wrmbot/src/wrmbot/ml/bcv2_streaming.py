"""Offline BC-v2 streaming inference and causal-equivalence checks.

This module bridges one already-materialized frame at a time into the BC-v2
recurrent model.  It deliberately contains no replay reader, checkpoint
qualification, Executor invocation, or network policy adapter.  Its purpose
is to make the state carried by future online inference explicit and to prove
on fixtures that model-feedback streaming matches the existing batch-major
offline recurrence.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
from typing import Any, Iterable

import jax
import jax.numpy as jnp
import numpy as np

from .bcv2_materialize import (
    BCV2_CANDIDATE_FEATURE_DIM,
    BCV2_MATERIALIZATION_CONTRACT_SHA256,
    BCV2MaterializedFrame,
    collate_bcv2_materialized_sequences,
)
from .bcv2_model import (
    BCV2_ACTION_CLASSES,
    BCV2_EVENT_CLASSES,
    BCV2_MODEL_CONTRACT_SHA256,
    BCV2_PREVIOUS_ACTION_FEATURES,
    BCV2Model,
    bcv2_decode_action_feedback,
    bcv2_forward,
    initial_bcv2_previous_action,
)


BCV2_STREAMING_PROTOCOL = "bcv2-streaming-inference-v1"
BCV2_STREAMING_VERSION = 1


class BCV2StreamingError(ValueError):
    """Raised when a streaming state would lose causal equivalence."""


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("ascii")


def bcv2_streaming_contract() -> dict[str, Any]:
    """Return the immutable contract for one-frame recurrent inference."""

    return {
        "protocol": BCV2_STREAMING_PROTOCOL,
        "version": BCV2_STREAMING_VERSION,
        "model_contract_sha256": BCV2_MODEL_CONTRACT_SHA256,
        "materialization_contract_sha256": BCV2_MATERIALIZATION_CONTRACT_SHA256,
        "history": {
            "turn_zero": "canonical_pass_and_zero_hidden",
            "later_turns": "previous_model_action_feedback_only",
            "teacher_previous_action": "ignored_by_streaming_inference",
            "episode_reset": "explicit_begin_bcv2_stream",
        },
        "equivalence": {
            "offline_reference": "bcv2_forward_with_model_history_after_turn_zero",
            "logit_tolerance": 1e-6,
            "candidate_logits": "compare_only_active_frame_candidates",
        },
        "boundary": "offline_materialized_frames_only_no_executor_or_network",
    }


BCV2_STREAMING_CONTRACT_SHA256 = sha256(
    _canonical_bytes(bcv2_streaming_contract())
).hexdigest()


def _finite_array(value: Any, name: str) -> jnp.ndarray:
    result = jnp.asarray(value, dtype=jnp.float32)
    if not bool(jnp.all(jnp.isfinite(result))):
        raise BCV2StreamingError(f"non_finite_bcv2_stream_{name}")
    return result


def _require_model(model: Any) -> BCV2Model:
    if not isinstance(model, BCV2Model):
        raise BCV2StreamingError("invalid_bcv2_stream_model")
    if model.contract_sha256 != BCV2_MODEL_CONTRACT_SHA256:
        raise BCV2StreamingError("bcv2_stream_model_contract_mismatch")
    if model.candidate_features != BCV2_CANDIDATE_FEATURE_DIM:
        raise BCV2StreamingError("bcv2_stream_candidate_feature_mismatch")
    return model


def _require_spatial_shape(value: Any) -> tuple[int, int]:
    if (
        not isinstance(value, tuple)
        or len(value) != 2
        or any(type(item) is not int or item < 1 for item in value)
    ):
        raise BCV2StreamingError("invalid_bcv2_stream_spatial_shape")
    return value


@dataclass(frozen=True, slots=True)
class BCV2StreamingState:
    """Explicit causal state required to process the next materialized frame."""

    next_turn: int
    player_id: int
    spatial_shape: tuple[int, int]
    hidden: Any
    previous_action: Any

    def __post_init__(self) -> None:
        if type(self.next_turn) is not int or self.next_turn < 0:
            raise BCV2StreamingError("invalid_bcv2_stream_next_turn")
        if type(self.player_id) is not int or self.player_id < 0:
            raise BCV2StreamingError("invalid_bcv2_stream_player_id")
        height, width = _require_spatial_shape(self.spatial_shape)
        hidden = _finite_array(self.hidden, "hidden")
        previous = _finite_array(self.previous_action, "previous_action")
        if hidden.ndim != 1 or hidden.shape[0] < 1:
            raise BCV2StreamingError("invalid_bcv2_stream_hidden_shape")
        if previous.shape != (BCV2_PREVIOUS_ACTION_FEATURES,):
            raise BCV2StreamingError("invalid_bcv2_stream_previous_action_shape")
        if bool(jnp.any(previous < 0.0)) or bool(jnp.any(previous > 1.0)):
            raise BCV2StreamingError("invalid_bcv2_stream_previous_action_range")
        object.__setattr__(self, "spatial_shape", (height, width))
        object.__setattr__(self, "hidden", hidden)
        object.__setattr__(self, "previous_action", previous)


@dataclass(frozen=True, slots=True)
class BCV2StreamingStep:
    """One causal model output plus the state required by the following turn."""

    candidate_logits: Any
    action_logits: Any
    value: Any
    event_logits: Any
    home_risk_logits: Any
    state: BCV2StreamingState

    def __post_init__(self) -> None:
        if not isinstance(self.state, BCV2StreamingState):
            raise BCV2StreamingError("invalid_bcv2_stream_next_state")
        candidate = _finite_array(self.candidate_logits, "candidate_logits")
        action = _finite_array(self.action_logits, "action_logits")
        value = _finite_array(self.value, "value")
        event = _finite_array(self.event_logits, "event_logits")
        home = _finite_array(self.home_risk_logits, "home_risk_logits")
        height, width = self.state.spatial_shape
        if candidate.ndim != 1 or candidate.shape[0] < 1:
            raise BCV2StreamingError("invalid_bcv2_stream_candidate_logits_shape")
        if action.shape != (BCV2_ACTION_CLASSES, height, width):
            raise BCV2StreamingError("invalid_bcv2_stream_action_logits_shape")
        if value.shape != ():
            raise BCV2StreamingError("invalid_bcv2_stream_value_shape")
        if event.shape != (BCV2_EVENT_CLASSES,):
            raise BCV2StreamingError("invalid_bcv2_stream_event_logits_shape")
        if home.shape != ():
            raise BCV2StreamingError("invalid_bcv2_stream_home_risk_shape")
        object.__setattr__(self, "candidate_logits", candidate)
        object.__setattr__(self, "action_logits", action)
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "event_logits", event)
        object.__setattr__(self, "home_risk_logits", home)


@dataclass(frozen=True, slots=True)
class BCV2StreamingEquivalenceReport:
    """Numerical comparison between stream steps and the offline recurrence."""

    frames: int
    candidate_max_abs_difference: float
    action_max_abs_difference: float
    value_max_abs_difference: float
    event_max_abs_difference: float
    home_risk_max_abs_difference: float
    final_hidden_max_abs_difference: float
    tolerance: float
    equivalent: bool

    def __post_init__(self) -> None:
        if type(self.frames) is not int or self.frames < 1:
            raise BCV2StreamingError("invalid_bcv2_stream_equivalence_frames")
        for name in (
            "candidate_max_abs_difference",
            "action_max_abs_difference",
            "value_max_abs_difference",
            "event_max_abs_difference",
            "home_risk_max_abs_difference",
            "final_hidden_max_abs_difference",
            "tolerance",
        ):
            value = float(getattr(self, name))
            if not isfinite(value) or value < 0.0:
                raise BCV2StreamingError(f"invalid_bcv2_stream_equivalence_{name}")
        if type(self.equivalent) is not bool:
            raise BCV2StreamingError("invalid_bcv2_stream_equivalence_flag")

    def as_dict(self) -> dict[str, Any]:
        return {
            "protocol": BCV2_STREAMING_PROTOCOL,
            "contract_sha256": BCV2_STREAMING_CONTRACT_SHA256,
            "frames": self.frames,
            "candidate_max_abs_difference": self.candidate_max_abs_difference,
            "action_max_abs_difference": self.action_max_abs_difference,
            "value_max_abs_difference": self.value_max_abs_difference,
            "event_max_abs_difference": self.event_max_abs_difference,
            "home_risk_max_abs_difference": self.home_risk_max_abs_difference,
            "final_hidden_max_abs_difference": self.final_hidden_max_abs_difference,
            "tolerance": self.tolerance,
            "equivalent": self.equivalent,
            "asset_boundary": {
                "real_assets_opened": 0,
                "holdout_open_attempts": 0,
                "executor_or_network_calls": 0,
            },
        }


def begin_bcv2_stream(
    model: BCV2Model,
    *,
    player_id: int,
    spatial_shape: tuple[int, int],
) -> BCV2StreamingState:
    """Create an explicit turn-zero state for a new offline episode."""

    checked_model = _require_model(model)
    if type(player_id) is not int or player_id < 0:
        raise BCV2StreamingError("invalid_bcv2_stream_player_id")
    shape = _require_spatial_shape(spatial_shape)
    return BCV2StreamingState(
        next_turn=0,
        player_id=player_id,
        spatial_shape=shape,
        hidden=jnp.zeros((checked_model.hidden,), dtype=jnp.float32),
        previous_action=initial_bcv2_previous_action(),
    )


def _validate_step_frame(
    model: BCV2Model,
    frame: Any,
    state: BCV2StreamingState,
) -> BCV2MaterializedFrame:
    if not isinstance(frame, BCV2MaterializedFrame):
        raise BCV2StreamingError("invalid_bcv2_stream_frame")
    if frame.turn != state.next_turn:
        raise BCV2StreamingError("bcv2_stream_turn_discontinuity")
    if frame.player_id != state.player_id:
        raise BCV2StreamingError("bcv2_stream_player_mismatch")
    if tuple(frame.feature_grid.shape[1:]) != state.spatial_shape:
        raise BCV2StreamingError("bcv2_stream_spatial_shape_mismatch")
    if tuple(state.hidden.shape) != (model.hidden,):
        raise BCV2StreamingError("bcv2_stream_hidden_model_mismatch")
    if frame.candidate_features.shape[1] != model.candidate_features:
        raise BCV2StreamingError("bcv2_stream_candidate_feature_mismatch")
    expected_episode_start = float(state.next_turn == 0)
    if frame.episode_start != expected_episode_start:
        raise BCV2StreamingError("bcv2_stream_episode_start_mismatch")
    return frame


def bcv2_stream_step(
    model: BCV2Model,
    frame: BCV2MaterializedFrame,
    state: BCV2StreamingState,
) -> BCV2StreamingStep:
    """Run one frame using only causal model feedback from ``state``.

    ``frame.teacher_previous_action`` and ``frame.history_source`` are not
    used here.  The former remains a training-side field; a live adapter must
    not be able to change an online action by supplying a teacher label.
    """

    checked_model = _require_model(model)
    if not isinstance(state, BCV2StreamingState):
        raise BCV2StreamingError("invalid_bcv2_stream_state")
    checked_frame = _validate_step_frame(checked_model, frame, state)
    feature = jnp.asarray(checked_frame.feature_grid, dtype=jnp.float32)[None, ...]
    position = jnp.asarray(checked_frame.position_grid, dtype=jnp.float32)[None, ...]
    global_features = jnp.asarray(
        checked_frame.global_features, dtype=jnp.float32
    )[None, ...]
    candidates = jnp.asarray(
        checked_frame.candidate_features, dtype=jnp.float32
    )[None, ...]
    previous = state.previous_action[None, ...]
    hidden = state.hidden[None, ...]
    (
        candidate_logits,
        action_logits,
        value,
        event_logits,
        home_risk_logits,
        next_hidden,
    ) = checked_model.step(
        feature,
        position,
        global_features,
        candidates,
        previous,
        hidden,
    )
    feedback = bcv2_decode_action_feedback(action_logits[0])
    next_state = BCV2StreamingState(
        next_turn=state.next_turn + 1,
        player_id=state.player_id,
        spatial_shape=state.spatial_shape,
        hidden=next_hidden[0],
        previous_action=feedback,
    )
    return BCV2StreamingStep(
        candidate_logits=candidate_logits[0],
        action_logits=action_logits[0],
        value=value[0],
        event_logits=event_logits[0],
        home_risk_logits=home_risk_logits[0],
        state=next_state,
    )


def _max_abs_difference(left: Any, right: Any, name: str) -> float:
    left_array = np.asarray(left)
    right_array = np.asarray(right)
    if left_array.shape != right_array.shape:
        raise BCV2StreamingError(f"bcv2_stream_equivalence_{name}_shape_mismatch")
    if not np.all(np.isfinite(left_array)) or not np.all(np.isfinite(right_array)):
        raise BCV2StreamingError(f"non_finite_bcv2_stream_equivalence_{name}")
    if left_array.size == 0:
        return 0.0
    return float(
        np.max(
            np.abs(
                left_array.astype(np.float64) - right_array.astype(np.float64)
            )
        )
    )


def evaluate_bcv2_streaming_equivalence(
    model: BCV2Model,
    frames: Iterable[BCV2MaterializedFrame],
    *,
    chunk_size: int | None = None,
    atol: float = 1e-6,
) -> BCV2StreamingEquivalenceReport:
    """Compare self-feedback stream steps against ``bcv2_forward``.

    The input must start at turn zero and declare teacher history only on turn
    zero, model history afterwards.  This is the exact offline recurrence an
    online adapter must match; it consumes no label field other than the
    already-materialized frame envelope.
    """

    checked_model = _require_model(model)
    if type(atol) not in (int, float) or not isfinite(float(atol)) or float(atol) < 0.0:
        raise BCV2StreamingError("invalid_bcv2_stream_equivalence_tolerance")
    values = tuple(frames)
    if not values:
        raise BCV2StreamingError("empty_bcv2_stream_equivalence_frames")
    if any(not isinstance(frame, BCV2MaterializedFrame) for frame in values):
        raise BCV2StreamingError("invalid_bcv2_stream_equivalence_frame")
    for turn, frame in enumerate(values):
        if frame.turn != turn:
            raise BCV2StreamingError("bcv2_stream_equivalence_turn_discontinuity")
        expected_source = float(turn > 0)
        if frame.history_source != expected_source:
            raise BCV2StreamingError(
                "bcv2_stream_equivalence_requires_model_history"
            )

    batch = collate_bcv2_materialized_sequences((values,))
    offline = bcv2_forward(checked_model, batch, chunk_size=chunk_size)
    state = begin_bcv2_stream(
        checked_model,
        player_id=values[0].player_id,
        spatial_shape=tuple(values[0].feature_grid.shape[1:]),
    )
    candidate_difference = 0.0
    action_difference = 0.0
    value_difference = 0.0
    event_difference = 0.0
    home_risk_difference = 0.0
    for turn, frame in enumerate(values):
        streamed = bcv2_stream_step(checked_model, frame, state)
        count = len(frame.candidate_plans)
        candidate_difference = max(
            candidate_difference,
            _max_abs_difference(
                streamed.candidate_logits,
                offline.candidate_logits[0, turn, :count],
                "candidate",
            ),
        )
        action_difference = max(
            action_difference,
            _max_abs_difference(
                streamed.action_logits,
                offline.action_logits[0, turn],
                "action",
            ),
        )
        value_difference = max(
            value_difference,
            _max_abs_difference(
                streamed.value, offline.value[0, turn], "value"
            ),
        )
        event_difference = max(
            event_difference,
            _max_abs_difference(
                streamed.event_logits,
                offline.event_logits[0, turn],
                "event",
            ),
        )
        home_risk_difference = max(
            home_risk_difference,
            _max_abs_difference(
                streamed.home_risk_logits,
                offline.home_risk_logits[0, turn],
                "home_risk",
            ),
        )
        state = streamed.state
    hidden_difference = _max_abs_difference(
        state.hidden, offline.hidden[0], "final_hidden"
    )
    maximum = max(
        candidate_difference,
        action_difference,
        value_difference,
        event_difference,
        home_risk_difference,
        hidden_difference,
    )
    return BCV2StreamingEquivalenceReport(
        frames=len(values),
        candidate_max_abs_difference=candidate_difference,
        action_max_abs_difference=action_difference,
        value_max_abs_difference=value_difference,
        event_max_abs_difference=event_difference,
        home_risk_max_abs_difference=home_risk_difference,
        final_hidden_max_abs_difference=hidden_difference,
        tolerance=float(atol),
        equivalent=maximum <= float(atol),
    )


__all__ = [
    "BCV2_STREAMING_CONTRACT_SHA256",
    "BCV2_STREAMING_PROTOCOL",
    "BCV2_STREAMING_VERSION",
    "BCV2StreamingEquivalenceReport",
    "BCV2StreamingError",
    "BCV2StreamingState",
    "BCV2StreamingStep",
    "bcv2_stream_step",
    "bcv2_streaming_contract",
    "begin_bcv2_stream",
    "evaluate_bcv2_streaming_equivalence",
]
