"""BC-v1 training math and fail-closed mask accounting.

One optimizer update consumes one complete perspective sequence. TBPTT chunks
only bound the gradient graph: their unnormalised loss numerators are added
before the single optimizer update. Fixed epoch denominators make every valid
supervised frame carry the same coefficient even though perspective lengths
differ.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import gc
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Callable, Iterable, Mapping

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from wrmbot.rules import (
    CANDIDATE_RUNTIME_CONTRACT_ID,
    CANDIDATE_RUNTIME_CONTRACT_SHA256,
    require_candidate_runtime_contract,
)

from .bc import BCBatch, BCLoss, FEATURE_ORDER, PLAN_TYPES
from .bcv1 import (
    BCV1Model,
    BCV1SequenceBatch,
    TBPTT_STEPS,
    bcv1_forward_chunked,
)
from .generation import (
    LoadedGeneration,
    LoadedPlanGeneration,
    resume_generation,
    resume_plan_generation,
    write_generation,
)
from .sequence import (
    BCV1_SEQUENCE_SAMPLING_V2,
    OpeningSequenceTrainingSampler,
    SequencePlan,
    SequenceTrainingSampler,
    SequenceValidationReader,
    canonical_json_bytes,
)


class BCV1TrainingError(ValueError):
    """Raised when training math or masks violate the frozen protocol."""


def release_training_temporaries() -> None:
    """Release host references at update boundaries.

    Clearing JAX executable caches here would force recompilation of the next
    variable-shaped batch. Runtime batch bucketing bounds those shapes while
    retaining compiled programs across updates.
    """

    gc.collect()


@dataclass(frozen=True, slots=True)
class EpochLossNormalization:
    """Fixed denominators for one deterministic sequence plan epoch."""

    supervised_frames: int
    free_action_frames: int
    optimizer_updates: int

    def __post_init__(self) -> None:
        if (
            type(self.supervised_frames) is not int
            or self.supervised_frames < 1
            or type(self.free_action_frames) is not int
            or self.free_action_frames < 1
            or type(self.optimizer_updates) is not int
            or self.optimizer_updates < 1
        ):
            raise BCV1TrainingError("invalid_epoch_loss_normalization")

    @property
    def supervised_per_update(self) -> float:
        return self.supervised_frames / self.optimizer_updates

    @property
    def free_action_per_update(self) -> float:
        return self.free_action_frames / self.optimizer_updates


@dataclass(frozen=True, slots=True)
class LossSums:
    """Unnormalised component sums and their exact effective frame counts."""

    candidate: Any
    free_action: Any
    value: Any
    supervised_frames: Any
    free_action_frames: Any


def validate_loss_masks(
    step_mask: Any,
    loss_mask: Any,
    free_action_target: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate binary masks before they enter a compiled training step."""

    step = np.asarray(step_mask)
    loss = np.asarray(loss_mask)
    free = np.asarray(free_action_target)
    if not (step.shape == loss.shape == free.shape) or step.ndim < 1:
        raise BCV1TrainingError("training_mask_shape_mismatch")
    if not all(np.issubdtype(value.dtype, np.number) for value in (step, loss, free)):
        raise BCV1TrainingError("training_mask_non_numeric")
    if not all(np.all(np.isfinite(value)) for value in (step, loss, free)):
        raise BCV1TrainingError("training_mask_non_finite")
    if not all(np.all((value == 0) | (value == 1)) for value in (step, loss, free)):
        raise BCV1TrainingError("training_mask_non_binary")
    if np.any(loss > step):
        raise BCV1TrainingError("training_loss_mask_exceeds_step_mask")
    effective = step * loss
    if int(np.sum(effective)) < 1:
        raise BCV1TrainingError("empty_training_loss_mask")
    if np.any(free > effective):
        raise BCV1TrainingError("free_action_outside_training_loss_mask")
    return step, loss, free


def masked_loss_sums(
    candidate_losses: Any,
    free_action_losses: Any,
    value_losses: Any,
    *,
    step_mask: Any,
    loss_mask: Any,
    free_action_target: Any,
) -> LossSums:
    """Return exact numerators; callers validate masks before JIT execution."""

    candidate = jnp.asarray(candidate_losses)
    action = jnp.asarray(free_action_losses)
    value = jnp.asarray(value_losses)
    step = jnp.asarray(step_mask)
    loss = jnp.asarray(loss_mask)
    free = jnp.asarray(free_action_target)
    if not (
        candidate.shape
        == action.shape
        == value.shape
        == step.shape
        == loss.shape
        == free.shape
    ):
        raise BCV1TrainingError("training_loss_shape_mismatch")
    effective = step * loss
    free_effective = effective * free
    return LossSums(
        candidate=jnp.sum(candidate * effective),
        free_action=jnp.sum(action * free_effective),
        value=jnp.sum(value * effective),
        supervised_frames=jnp.sum(effective),
        free_action_frames=jnp.sum(free_effective),
    )


def add_loss_sums(values: Iterable[LossSums]) -> LossSums:
    """Add chunk or sequence numerators without introducing local means."""

    items = tuple(values)
    if not items:
        raise BCV1TrainingError("empty_loss_sums")
    return LossSums(
        candidate=sum((item.candidate for item in items), jnp.asarray(0.0)),
        free_action=sum((item.free_action for item in items), jnp.asarray(0.0)),
        value=sum((item.value for item in items), jnp.asarray(0.0)),
        supervised_frames=sum(
            (item.supervised_frames for item in items), jnp.asarray(0.0)
        ),
        free_action_frames=sum(
            (item.free_action_frames for item in items), jnp.asarray(0.0)
        ),
    )


def normalize_update_loss(
    sums: LossSums,
    normalization: EpochLossNormalization,
    *,
    candidate_weight: float = 1.0,
    free_action_weight: float = 1.0,
    value_weight: float = 0.25,
) -> BCLoss:
    """Normalise one perspective with fixed epoch-global denominators."""

    candidate = sums.candidate / normalization.supervised_per_update
    free_action = sums.free_action / normalization.free_action_per_update
    value = sums.value / normalization.supervised_per_update
    total = (
        candidate_weight * candidate
        + free_action_weight * free_action
        + value_weight * value
    )
    return BCLoss(total, candidate, free_action, value)


def normalize_epoch_loss(
    sums: LossSums,
    *,
    candidate_weight: float = 1.0,
    free_action_weight: float = 1.0,
    value_weight: float = 0.25,
) -> BCLoss:
    """Compute report metrics from global numerators, never batch means."""

    supervised = jnp.asarray(sums.supervised_frames)
    free = jnp.asarray(sums.free_action_frames)
    if supervised.ndim != 0 or free.ndim != 0:
        raise BCV1TrainingError("invalid_epoch_loss_counts")
    candidate = sums.candidate / supervised
    free_action = sums.free_action / free
    value = sums.value / supervised
    total = (
        candidate_weight * candidate
        + free_action_weight * free_action
        + value_weight * value
    )
    return BCLoss(total, candidate, free_action, value)


def supervised_source_counts(
    source_masks: Mapping[str, Any],
    *,
    step_mask: Any,
    loss_mask: Any,
) -> dict[str, int]:
    """Count effective supervised frames by mutually exclusive source."""

    step = np.asarray(step_mask)
    loss = np.asarray(loss_mask)
    if step.shape != loss.shape or step.ndim < 1:
        raise BCV1TrainingError("source_count_mask_shape_mismatch")
    if not np.all((step == 0) | (step == 1)) or not np.all(
        (loss == 0) | (loss == 1)
    ):
        raise BCV1TrainingError("source_count_mask_non_binary")
    effective = step * loss
    assigned = np.zeros_like(effective, dtype=np.int32)
    result: dict[str, int] = {}
    for source in sorted(source_masks):
        mask = np.asarray(source_masks[source])
        if mask.shape != effective.shape or not np.all((mask == 0) | (mask == 1)):
            raise BCV1TrainingError("invalid_source_mask")
        assigned += mask.astype(np.int32)
        result[source] = int(np.sum(effective * mask))
    if np.any(assigned != 1):
        raise BCV1TrainingError("source_masks_not_exclusive_and_complete")
    if sum(result.values()) != int(np.sum(effective)):
        raise BCV1TrainingError("source_count_mismatch")
    return result


TRAINING_PROTOCOL_ID = "bcv1-training-protocol-v1"
TRAINING_STATE_SCHEMA = 2
FREE_ACTION_TYPE_OFFSET = len(FEATURE_ORDER) + PLAN_TYPES.index(
    next(item for item in PLAN_TYPES if item.value == "free_action")
)
PASS_TYPE_OFFSET = len(FEATURE_ORDER) + PLAN_TYPES.index(
    next(item for item in PLAN_TYPES if item.value == "pass")
)


def _tree_leaves(tree: Any) -> list[Any]:
    return jax.tree_util.tree_leaves(eqx.filter(tree, eqx.is_array))


def _tree_all_finite(tree: Any) -> bool:
    leaves = _tree_leaves(tree)
    return bool(leaves) and all(
        bool(jnp.all(jnp.isfinite(leaf))) for leaf in leaves
    )


def _tree_global_norm(tree: Any) -> Any:
    leaves = _tree_leaves(tree)
    if not leaves:
        raise BCV1TrainingError("empty_training_tree")
    return jnp.sqrt(sum(jnp.sum(jnp.square(leaf)) for leaf in leaves))


def _require_exact_keys(value: Any, template: Any, path: str = "config") -> None:
    if isinstance(template, dict):
        if not isinstance(value, dict) or set(value) != set(template):
            raise BCV1TrainingError(f"{path}_keys_mismatch")
        for key in sorted(template):
            _require_exact_keys(value[key], template[key], f"{path}.{key}")
    elif isinstance(template, list):
        if not isinstance(value, list):
            raise BCV1TrainingError(f"{path}_type_mismatch")
    elif type(value) is not type(template):
        raise BCV1TrainingError(f"{path}_type_mismatch")


@dataclass(frozen=True, slots=True)
class BCV1TrainingConfig:
    """The frozen model-external parameters for training protocol v1."""

    seed: int = 0
    learning_rate: float = 3e-4
    adam_b1: float = 0.9
    adam_b2: float = 0.999
    adam_eps: float = 1e-8
    adam_eps_root: float = 0.0
    weight_decay: float = 1e-4
    gradient_clip_max_norm: float = 1.0
    sequence_batch_size: int = 1
    tbptt_steps: int = 32
    hidden: int = 32
    max_epochs: int = 20
    early_stopping_patience: int = 3
    candidate_weight: float = 1.0
    free_action_weight: float = 1.0
    value_weight: float = 0.25
    backend: str = "cpu"

    def __post_init__(self) -> None:
        frozen = {
            "seed": 0,
            "learning_rate": 3e-4,
            "adam_b1": 0.9,
            "adam_b2": 0.999,
            "adam_eps": 1e-8,
            "adam_eps_root": 0.0,
            "weight_decay": 1e-4,
            "gradient_clip_max_norm": 1.0,
            "sequence_batch_size": 1,
            "tbptt_steps": 32,
            "hidden": 32,
            "max_epochs": 20,
            "early_stopping_patience": 3,
            "candidate_weight": 1.0,
            "free_action_weight": 1.0,
            "value_weight": 0.25,
            "backend": "cpu",
        }
        if any(getattr(self, key) != value for key, value in frozen.items()):
            raise BCV1TrainingError("training_config_not_frozen_v1")

    def to_dict(self) -> dict[str, Any]:
        return {
            "batching": {
                "gradient_accumulation_steps": 1,
                "hidden_carry": "same_episode_across_chunks",
                "hidden_detach": "after_burn_in_and_each_chunk_boundary",
                "lane_count": 1,
                "maximum_optimizer_steps": 21_300,
                "optimizer_steps_per_epoch": 1_065,
                "optimizer_update_boundary": "complete_sequence_batch",
                "sequence_batch_size": self.sequence_batch_size,
                "tbptt_steps": self.tbptt_steps,
                "train_physical_frames_per_epoch": 277_816,
                "train_supervised_frames_per_epoch": 85_440,
                "train_tbptt_chunk_groups_per_epoch": 9_174,
                "validation_batches_per_epoch": 128,
                "validation_supervised_frames": 53_935,
                "validation_tbptt_chunk_groups": 1_746,
            },
            "checkpoint": {
                "atomic_generation": True,
                "frequency_epochs": 1,
                "latest_and_best_single_atomic_index": True,
                "mid_epoch": True,
                "mid_epoch_frequency_updates": 128,
                "resume_boundary": "next_unfinished_update",
                "recovery_outside_generation": True,
                "resume_requires_exact_provenance": True,
                "retain_all_generations": True,
            },
            "fail_closed": {
                "empty_batch": "abort",
                "mask_anomaly": "abort",
                "nonfinite": "abort_no_retry_no_skip",
                "oom": "abort_no_retry_no_resize",
                "test_or_holdout_open_attempt": "abort_and_invalidate_run",
                "zero_formal_free_action_count": "abort",
            },
            "gradient_clip": {
                "max_norm": self.gradient_clip_max_norm,
                "order": "finite_raw_grad_then_clip_then_adamw",
                "type": "global_norm",
            },
            "learning_rate": {
                "initial": self.learning_rate,
                "minimum": self.learning_rate,
                "scheduler": "constant",
                "warmup_steps": 0,
            },
            "loss": {
                "candidate_weight": self.candidate_weight,
                "free_action_denominator": "authorized_epoch_free_action_count/1065",
                "free_action_weight": self.free_action_weight,
                "normalization": "epoch_global_count_per_optimizer_step",
                "supervised_denominator": "85440/1065",
                "value_weight": self.value_weight,
            },
            "model_initialization": {
                "bcv0_checkpoint_input": False,
                "belief_channels": 14,
                "gru_hidden": self.hidden,
                "kind": "random",
                "spatial_width": self.hidden,
            },
            "numerics": {
                "amp_enabled": False,
                "automatic_retry": False,
                "backend": self.backend,
                "compute_dtype": "float32",
                "deterministic_same_environment": True,
                "fail_on_nonfinite": True,
                "optimizer_state_dtype": "moments_float32_step_int32",
                "parameter_dtype": "float32",
            },
            "optimizer": {
                "b1": self.adam_b1,
                "b2": self.adam_b2,
                "eps": self.adam_eps,
                "eps_root": self.adam_eps_root,
                "mu_dtype": "float32",
                "nesterov": False,
                "type": "adamw",
                "weight_decay": self.weight_decay,
                "weight_decay_exclusions": [],
                "weight_decay_mask": "all_trainable_float_arrays",
            },
            "protocol_id": TRAINING_PROTOCOL_ID,
            "resources": {
                "expected_epoch_seconds": 2_460,
                "expected_host_ram_gib": 8,
                "expected_max_training_seconds": 49_200,
                "expected_run_artifacts_mib_max": 64,
                "expected_vram_bytes": 0,
                "minimum_free_disk_gib": 5,
                "minimum_free_host_ram_gib": 12,
            },
            "schema": 1,
            "seed": self.seed,
            "selection": {
                "best_metric": "replay_validation.total_loss",
                "best_mode": "min",
                "early_stopping_patience": self.early_stopping_patience,
                "max_epochs": self.max_epochs,
                "min_delta": 0.0,
                "tie_break": "keep_earliest",
                "validation_frequency_epochs": 1,
            },
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "BCV1TrainingConfig":
        expected = cls().to_dict()
        candidate = dict(value)
        _require_exact_keys(candidate, expected)
        if candidate != expected:
            raise BCV1TrainingError("training_config_not_frozen_v1")
        return cls()

    @property
    def fingerprint(self) -> str:
        return sha256(canonical_json_bytes(self.to_dict())).hexdigest()


def make_bcv1_optimizer(config: BCV1TrainingConfig) -> optax.GradientTransformation:
    """Construct the explicitly frozen clip-then-AdamW chain."""

    return optax.chain(
        optax.clip_by_global_norm(config.gradient_clip_max_norm),
        optax.adamw(
            config.learning_rate,
            b1=config.adam_b1,
            b2=config.adam_b2,
            eps=config.adam_eps,
            eps_root=config.adam_eps_root,
            mu_dtype=jnp.float32,
            weight_decay=config.weight_decay,
            nesterov=False,
        ),
    )


def _validate_batch(batch: BCV1SequenceBatch, *, require_lane_one: bool) -> None:
    step, loss, free = validate_loss_masks(
        batch.step_mask, batch.loss_mask, batch.batch.free_action_target
    )
    if require_lane_one and step.shape[0] != 1:
        raise BCV1TrainingError("training_sequence_lane_count_mismatch")
    if step.ndim != 2 or step.shape[1] < 1:
        raise BCV1TrainingError("invalid_training_sequence_shape")
    if step.shape[1] % TBPTT_STEPS:
        raise BCV1TrainingError("training_sequence_not_tbptt_aligned")
    if np.any(np.asarray(batch.episode_start)[:, 1:] != 0) or np.any(
        np.asarray(batch.episode_start)[:, 0] != 1
    ):
        raise BCV1TrainingError("training_episode_boundary_mismatch")
    arrays = [
        getattr(batch.batch, name) for name in BCBatch.__dataclass_fields__
    ] + [batch.belief_grid, batch.previous_action, batch.episode_start]
    if any(not np.all(np.isfinite(np.asarray(array))) for array in arrays):
        raise BCV1TrainingError("non_finite_training_input")
    effective = step * loss
    positive = np.asarray(batch.batch.positive_mask)
    candidate_mask = np.asarray(batch.batch.candidate_mask)
    action_mask = np.asarray(batch.batch.action_mask)
    action_target = np.asarray(batch.batch.action_target)
    if np.any((positive > candidate_mask) * effective[..., None]):
        raise BCV1TrainingError("positive_target_outside_candidate_mask")
    if np.any((np.sum(positive, axis=-1) < 1) * effective):
        raise BCV1TrainingError("missing_positive_candidate_target")
    if np.any((np.sum(action_mask, axis=(-3, -2, -1)) < 1) * step):
        raise BCV1TrainingError("empty_observable_action_mask")
    if np.any((np.sum(action_target * action_mask, axis=(-3, -2, -1)) < 1) * effective):
        raise BCV1TrainingError("action_target_outside_observable_mask")
    if np.any((action_mask[..., 0, 0, 0] < 1) * step):
        raise BCV1TrainingError("observable_action_mask_missing_pass")


def _per_frame_losses(
    model: BCV1Model, batch: BCV1SequenceBatch
) -> tuple[Any, Any, Any, Any, Any, Any]:
    candidate_logits, action_logits, values, _hidden = bcv1_forward_chunked(
        model, batch, chunk_size=TBPTT_STEPS, detach_between_chunks=True
    )
    masked_candidates = jnp.where(
        batch.batch.candidate_mask > 0, candidate_logits, -1e9
    )
    candidate_log_probs = jax.nn.log_softmax(masked_candidates, axis=-1)
    positive_mass = jnp.sum(
        jnp.where(
            batch.batch.positive_mask > 0,
            jnp.exp(candidate_log_probs),
            0.0,
        ),
        axis=-1,
    )
    candidate_losses = -jnp.log(jnp.maximum(positive_mass, 1e-8))
    flat_action_logits = jnp.where(
        batch.batch.action_mask > 0, action_logits, -1e9
    ).reshape(action_logits.shape[0], action_logits.shape[1], -1)
    action_log_probs = jax.nn.log_softmax(flat_action_logits, axis=-1)
    action_targets = jnp.argmax(
        batch.batch.action_target.reshape(
            batch.batch.action_target.shape[0],
            batch.batch.action_target.shape[1],
            -1,
        ),
        axis=-1,
    )
    selected_action_log_probs = jnp.take_along_axis(
        action_log_probs, action_targets[..., None], axis=-1
    ).squeeze(-1)
    value_losses = (values - batch.batch.value_target) ** 2
    chosen_candidates = jnp.argmax(masked_candidates, axis=-1)
    action_predictions = jnp.argmax(flat_action_logits, axis=-1)
    return (
        candidate_losses,
        -selected_action_log_probs,
        value_losses,
        chosen_candidates,
        action_predictions,
        action_targets,
    )


def bcv1_loss_sums(model: BCV1Model, batch: BCV1SequenceBatch) -> LossSums:
    losses = _per_frame_losses(model, batch)
    return masked_loss_sums(
        losses[0],
        losses[1],
        losses[2],
        step_mask=batch.step_mask,
        loss_mask=batch.loss_mask,
        free_action_target=batch.batch.free_action_target,
    )


@dataclass(frozen=True, slots=True)
class BCV1UpdateResult:
    model: BCV1Model
    optimizer_state: Any
    sums: LossSums
    loss: BCLoss
    raw_gradient_norm: float
    clipped_gradient_norm: float
    update_norm: float
    clipped: bool


def train_bcv1_sequence(
    model: BCV1Model,
    optimizer: optax.GradientTransformation,
    optimizer_state: Any,
    batch: BCV1SequenceBatch,
    normalization: EpochLossNormalization,
    config: BCV1TrainingConfig,
) -> BCV1UpdateResult:
    """Apply exactly one update after one complete chronological sequence."""

    _validate_batch(batch, require_lane_one=True)

    def objective(current: BCV1Model):
        sums = bcv1_loss_sums(current, batch)
        loss = normalize_update_loss(
            sums,
            normalization,
            candidate_weight=config.candidate_weight,
            free_action_weight=config.free_action_weight,
            value_weight=config.value_weight,
        )
        return loss.total

    total, gradients = eqx.filter_value_and_grad(objective)(model)
    if not bool(jnp.isfinite(total)) or not _tree_all_finite(gradients):
        raise BCV1TrainingError("non_finite_raw_gradient_or_loss")
    sums = bcv1_loss_sums(model, batch)
    loss = normalize_update_loss(
        sums,
        normalization,
        candidate_weight=config.candidate_weight,
        free_action_weight=config.free_action_weight,
        value_weight=config.value_weight,
    )
    raw_norm = _tree_global_norm(gradients)
    if not bool(jnp.isfinite(raw_norm)):
        raise BCV1TrainingError("non_finite_raw_gradient_norm")
    updates, next_state = optimizer.update(
        gradients, optimizer_state, eqx.filter(model, eqx.is_array)
    )
    if not _tree_all_finite(updates) or not _tree_all_finite(next_state):
        raise BCV1TrainingError("non_finite_optimizer_update_or_state")
    update_norm = _tree_global_norm(updates)
    updated = eqx.apply_updates(model, updates)
    if not _tree_all_finite(updated):
        raise BCV1TrainingError("non_finite_updated_parameters")
    raw_value = float(raw_norm)
    return BCV1UpdateResult(
        updated,
        next_state,
        sums,
        loss,
        raw_value,
        min(raw_value, config.gradient_clip_max_norm),
        float(update_norm),
        raw_value > config.gradient_clip_max_norm,
    )


@dataclass(frozen=True, slots=True)
class ValidationSums:
    losses: LossSums
    candidate_hits: int
    multi_positive_hits: int
    sentinel_hits: int
    action_hits: int
    effective_candidate_frames: int
    requested_passes: int


def _validation_sums(model: BCV1Model, batch: BCV1SequenceBatch) -> ValidationSums:
    _validate_batch(batch, require_lane_one=False)
    per_frame = _per_frame_losses(model, batch)
    sums = masked_loss_sums(
        per_frame[0], per_frame[1], per_frame[2],
        step_mask=batch.step_mask,
        loss_mask=batch.loss_mask,
        free_action_target=batch.batch.free_action_target,
    )
    effective = np.asarray(batch.step_mask * batch.loss_mask).astype(bool)
    free = effective & np.asarray(batch.batch.free_action_target).astype(bool)
    chosen = np.asarray(per_frame[3])
    positive = np.asarray(batch.batch.positive_mask)
    hits = np.take_along_axis(positive, chosen[..., None], axis=-1).squeeze(-1) > 0
    action_hits = np.asarray(per_frame[4]) == np.asarray(per_frame[5])
    candidate_types = np.asarray(batch.batch.candidate_features)[
        ..., FREE_ACTION_TYPE_OFFSET
    ]
    chosen_is_free = np.take_along_axis(
        candidate_types, chosen[..., None], axis=-1
    ).squeeze(-1) > 0.5
    pass_types = np.asarray(batch.batch.candidate_features)[
        ..., PASS_TYPE_OFFSET
    ]
    chosen_is_pass = np.take_along_axis(
        pass_types, chosen[..., None], axis=-1
    ).squeeze(-1) > 0.5
    return ValidationSums(
        sums,
        int(np.sum(hits & effective)),
        int(np.sum(hits & effective)),
        int(np.sum(chosen_is_free & free)),
        int(np.sum(action_hits & free)),
        int(np.sum(effective & (np.sum(np.asarray(batch.batch.candidate_mask), axis=-1) > 0))),
        int(np.sum(chosen_is_pass & effective)),
    )


def evaluate_bcv1_validation(
    model: BCV1Model,
    batches: Iterable[BCV1SequenceBatch],
    config: BCV1TrainingConfig,
) -> dict[str, Any]:
    """Aggregate replay-validation metrics by global frame numerators."""

    values = tuple(_validation_sums(model, batch) for batch in batches)
    if not values:
        raise BCV1TrainingError("empty_validation_batches")
    sums = add_loss_sums(item.losses for item in values)
    supervised = int(sums.supervised_frames)
    free = int(sums.free_action_frames)
    if supervised < 1 or free < 1:
        raise BCV1TrainingError("empty_validation_denominator")
    losses = normalize_epoch_loss(
        sums,
        candidate_weight=config.candidate_weight,
        free_action_weight=config.free_action_weight,
        value_weight=config.value_weight,
    )
    result = {
        "action_accuracy": sum(item.action_hits for item in values) / free,
        "candidate_top1": sum(item.candidate_hits for item in values) / supervised,
        "effective_candidate_coverage": sum(
            item.effective_candidate_frames for item in values
        ) / supervised,
        "free_action_frames": free,
        "free_action_sentinel_accuracy": sum(
            item.sentinel_hits for item in values
        ) / free,
        "loss": {
            "candidate": float(losses.candidate),
            "free_action": float(losses.free_action),
            "total": float(losses.total),
            "value": float(losses.value),
        },
        "multi_positive_hit_rate": sum(
            item.multi_positive_hits for item in values
        ) / supervised,
        "requested_passes": sum(item.requested_passes for item in values),
        "requested_pass_rate": sum(item.requested_passes for item in values)
        / supervised,
        "supervised_frames": supervised,
    }
    if not all(
        np.isfinite(value)
        for value in (
            *result["loss"].values(),
            result["action_accuracy"], result["candidate_top1"],
            result["effective_candidate_coverage"],
            result["free_action_sentinel_accuracy"],
            result["multi_positive_hit_rate"],
            result["requested_pass_rate"],
        )
    ):
        raise BCV1TrainingError("non_finite_validation")
    return result


@dataclass(frozen=True, slots=True)
class LoadedSequenceTrainingRun:
    plan_generation: LoadedPlanGeneration | None
    train_sampler: SequenceTrainingSampler | OpeningSequenceTrainingSampler
    validation_reader: SequenceValidationReader
    train_plan: SequencePlan
    validation_plan: SequencePlan


def _sha_path(path: Path) -> str:
    try:
        return sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        raise BCV1TrainingError("missing_training_provenance") from exc


def _tree_sha(root: Path) -> str:
    if not root.is_dir():
        raise BCV1TrainingError("missing_training_provenance")
    manifest = {
        path.relative_to(root).as_posix(): {
            "bytes": path.stat().st_size,
            "sha256": _sha_path(path),
        }
        for path in sorted(path for path in root.rglob("*") if path.is_file())
    }
    return sha256(canonical_json_bytes(manifest)).hexdigest()


def load_sequence_training_run(
    *,
    labels: str | Path,
    dataset_lock: str | Path,
    frame_audit: str | Path,
    plan_output: str | Path,
    expected_plan_run_manifest: Mapping[str, Any],
    expected_generation: str,
    expected_generation_tree_sha256: str,
    expected_index_sha256: str,
    attestation_path: str | Path | None = None,
) -> LoadedSequenceTrainingRun:
    """Reload B2 through restricted train/validation readers only."""

    output = Path(plan_output)
    loaded = resume_plan_generation(output, expected_plan_run_manifest)
    if loaded is None or loaded.name != expected_generation:
        raise BCV1TrainingError("b2_generation_mismatch")
    if _tree_sha(loaded.root) != expected_generation_tree_sha256.lower():
        raise BCV1TrainingError("b2_generation_tree_mismatch")
    if _sha_path(output / "generation-index.json") != expected_index_sha256.lower():
        raise BCV1TrainingError("b2_generation_index_mismatch")
    if attestation_path is not None:
        from .attestation import AttestationError, verify_attestation
        try:
            verify_attestation(
                attestation_path,
                labels_manifest=Path(labels) / "manifest.json",
                b2_generation_tree=loaded.root,
                b2_train_plan=loaded.root / "train-sequence-plan.json",
                b2_validation_plan=loaded.root / "validation-sequence-plan.json",
                frame_audit=frame_audit,
                dataset_lock=dataset_lock,
                candidate_contract=CANDIDATE_RUNTIME_CONTRACT_ID,
                candidate_contract_sha256=CANDIDATE_RUNTIME_CONTRACT_SHA256,
            )
        except AttestationError as exc:
            raise BCV1TrainingError(str(exc)) from exc
    train_value = loaded.train_plan
    validation_value = loaded.validation_plan
    if train_value.get("schema") != 2 or validation_value.get("schema") != 2:
        raise BCV1TrainingError("formal_sequence_plan_schema_mismatch")
    if (
        train_value.get("sampling_protocol")
        != BCV1_SEQUENCE_SAMPLING_V2.protocol_id
        or train_value.get("sampling_protocol_sha256")
        != BCV1_SEQUENCE_SAMPLING_V2.fingerprint
    ):
        raise BCV1TrainingError("formal_sampling_protocol_mismatch")
    batch_size = train_value.get("batch_size")
    if batch_size != 1 or validation_value.get("batch_size") != 1:
        raise BCV1TrainingError("formal_sequence_lane_count_mismatch")
    audit_sha = _sha_path(Path(frame_audit))
    train_sampler = SequenceTrainingSampler(
        labels, dataset_lock, frame_audit,
        seed=0, batch_size=1,
        expected_frame_audit_sha256=audit_sha,
        sampling_protocol=BCV1_SEQUENCE_SAMPLING_V2,
    )
    validation_reader = SequenceValidationReader(
        labels, dataset_lock, frame_audit,
        batch_size=1,
        expected_frame_audit_sha256=audit_sha,
        sampling_protocol=BCV1_SEQUENCE_SAMPLING_V2,
    )
    train_plan = train_sampler.plan_epoch(int(train_value.get("epoch", -1)))
    validation_plan = validation_reader.build_plan()
    if (
        train_plan.to_bytes()
        != (loaded.root / "train-sequence-plan.json").read_bytes()
        or validation_plan.to_bytes()
        != (loaded.root / "validation-sequence-plan.json").read_bytes()
    ):
        raise BCV1TrainingError("b2_plan_regeneration_mismatch")
    return LoadedSequenceTrainingRun(
        loaded, train_sampler, validation_reader, train_plan, validation_plan
    )


def load_opening_sequence_training_run(
    *,
    labels: str | Path,
    dataset_lock: str | Path,
    frame_audit: str | Path,
    opening_plan: str | Path,
    validation_plan_path: str | Path,
    expected_plan_sha256: str,
    expected_generation: str,
    expected_generation_index_sha256: str,
    expected_generation_manifest_sha256: str,
    expected_generation_run_manifest_sha256: str,
    expected_selection_sha256: str,
    expected_validation_plan_sha256: str,
    expected_frame_audit_sha256: str,
    inventory_cache_path: str | Path | None = None,
    expected_inventory_cache_sha256: str | None = None,
    expected_inventory_bindings: Mapping[str, Any] | None = None,
) -> LoadedSequenceTrainingRun:
    """Load the immutable opening plan with the unchanged validation reader."""

    opening_path = Path(opening_plan)
    if _sha_path(opening_path) != expected_plan_sha256.lower():
        raise BCV1TrainingError("opening_plan_sha256_mismatch")
    generation_root = opening_path.parent
    manifest_path = generation_root / "generation-manifest.json"
    selection_path = generation_root / "opening-selection.json"
    index_path = generation_root.parent.parent / "generation-index.json"
    run_manifest_path = generation_root.parent.parent / "run-manifest.json"
    try:
        manifest_bytes = manifest_path.read_bytes()
        index_bytes = index_path.read_bytes()
        generation_manifest = json.loads(manifest_bytes.decode("utf-8"))
        index_value = json.loads(index_bytes.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise BCV1TrainingError("opening_generation_unavailable") from exc
    if (
        manifest_bytes != canonical_json_bytes(generation_manifest)
        or index_bytes != canonical_json_bytes(index_value)
        or generation_manifest.get("plan_schema") != "bcv1-opening-multi-interval-plan-v1"
        or generation_manifest.get("generation") != expected_generation
        or generation_manifest.get("plan_sha256") != expected_plan_sha256.lower()
        or _sha_path(manifest_path) != expected_generation_manifest_sha256.lower()
        or _sha_path(index_path) != expected_generation_index_sha256.lower()
        or _sha_path(run_manifest_path)
        != expected_generation_run_manifest_sha256.lower()
        or index_value.get("generation_manifest_sha256")
        != _sha_path(manifest_path)
        or index_value.get("generation") != generation_manifest.get("generation")
        or _sha_path(selection_path) != expected_selection_sha256.lower()
        or generation_manifest.get("selection_sha256") != expected_selection_sha256.lower()
        or generation_manifest.get("dataset_lock_sha256")
        != _sha_path(Path(dataset_lock))
        or generation_manifest.get("frame_audit_sha256")
        != expected_frame_audit_sha256.lower()
    ):
        raise BCV1TrainingError("opening_generation_binding_mismatch")
    train_sampler = OpeningSequenceTrainingSampler(
        labels,
        dataset_lock,
        frame_audit,
        opening_path,
        expected_frame_audit_sha256=expected_frame_audit_sha256,
        expected_candidate_contract=CANDIDATE_RUNTIME_CONTRACT_ID,
        expected_candidate_contract_sha256=CANDIDATE_RUNTIME_CONTRACT_SHA256,
        batch_size=1,
        inventory_cache_path=inventory_cache_path,
        expected_inventory_cache_sha256=expected_inventory_cache_sha256,
        expected_inventory_bindings=expected_inventory_bindings,
    )
    validation_path = Path(validation_plan_path)
    try:
        validation_bytes = validation_path.read_bytes()
        validation_value = json.loads(validation_bytes.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise BCV1TrainingError("opening_validation_plan_unavailable") from exc
    if (
        _sha_path(validation_path) != expected_validation_plan_sha256.lower()
        or validation_bytes != canonical_json_bytes(validation_value)
        or not isinstance(validation_value, dict)
        or validation_value.get("schema") != 2
        or validation_value.get("mode") != "validation"
        or not isinstance(validation_value.get("sampler_fingerprint"), str)
    ):
        raise BCV1TrainingError("opening_validation_plan_sha256_mismatch")
    validation_reader = SequenceValidationReader(
        labels,
        dataset_lock,
        frame_audit,
        batch_size=1,
        expected_frame_audit_sha256=expected_frame_audit_sha256,
        sampling_protocol=BCV1_SEQUENCE_SAMPLING_V2,
        sampler_fingerprint_override=validation_value["sampler_fingerprint"],
    )
    validation_plan = validation_reader.build_plan()
    if validation_plan.to_bytes() != validation_bytes:
        raise BCV1TrainingError("opening_validation_plan_regeneration_mismatch")
    return LoadedSequenceTrainingRun(
        plan_generation=None,
        train_sampler=train_sampler,
        validation_reader=validation_reader,
        train_plan=train_sampler.plan_epoch(0),
        validation_plan=validation_plan,
    )


@dataclass(frozen=True, slots=True)
class EpochExecution:
    model: BCV1Model
    optimizer_state: Any
    metrics: dict[str, Any]
    loss_sums: LossSums


def count_epoch_normalization(
    batches: Iterable[BCV1SequenceBatch],
) -> EpochLossNormalization:
    supervised = 0
    free = 0
    updates = 0
    for batch in batches:
        _validate_batch(batch, require_lane_one=True)
        effective = np.asarray(batch.step_mask * batch.loss_mask)
        supervised += int(np.sum(effective))
        free += int(np.sum(effective * np.asarray(batch.batch.free_action_target)))
        updates += 1
    return EpochLossNormalization(supervised, free, updates)


def run_bcv1_epoch(
    model: BCV1Model,
    optimizer: optax.GradientTransformation,
    optimizer_state: Any,
    batches: Iterable[BCV1SequenceBatch],
    config: BCV1TrainingConfig,
    *,
    normalization: EpochLossNormalization | None = None,
    progress_callback: Callable[[int, int, float], None] | None = None,
    start_update: int = 0,
    initial_accumulator: LossSums | None = None,
    initial_raw_norms: Iterable[float] = (),
    initial_clipped_norms: Iterable[float] = (),
    initial_update_norms: Iterable[float] = (),
    initial_clip_count: int = 0,
    recovery_callback: Callable[..., None] | None = None,
) -> EpochExecution:
    if type(start_update) is not int or start_update < 0:
        raise BCV1TrainingError("invalid_epoch_start_update")
    if initial_accumulator is not None and not isinstance(initial_accumulator, LossSums):
        raise BCV1TrainingError("invalid_epoch_accumulator")
    if normalization is None:
        materialized = tuple(batches)
        normalization = count_epoch_normalization(materialized)
        batches = materialized
    running_sums = initial_accumulator
    raw_norms: list[float] = list(initial_raw_norms)
    clipped_norms: list[float] = list(initial_clipped_norms)
    update_norms: list[float] = list(initial_update_norms)
    clip_count = int(initial_clip_count)
    update_count = start_update
    current = model
    state = optimizer_state
    remaining_skip = start_update
    for batch in batches:
        if remaining_skip:
            remaining_skip -= 1
            continue
        result = train_bcv1_sequence(
            current, optimizer, state, batch, normalization, config
        )
        current, state = result.model, result.optimizer_state
        running_sums = (
            result.sums
            if running_sums is None
            else add_loss_sums((running_sums, result.sums))
        )
        raw_norms.append(result.raw_gradient_norm)
        clipped_norms.append(result.clipped_gradient_norm)
        update_norms.append(result.update_norm)
        clip_count += int(result.clipped)
        update_count += 1
        aggregate = running_sums
        if progress_callback is not None:
            update_loss = normalize_update_loss(
                result.sums,
                normalization,
                candidate_weight=config.candidate_weight,
                free_action_weight=config.free_action_weight,
                value_weight=config.value_weight,
            )
            progress_callback(
                update_count,
                normalization.optimizer_updates,
                float(update_loss.total),
            )
        if recovery_callback is not None:
            recovery_callback(
                update_count, current, state, aggregate,
                tuple(raw_norms), tuple(clipped_norms), tuple(update_norms), clip_count,
            )
        if update_count % 16 == 0:
            release_training_temporaries()
    if update_count != normalization.optimizer_updates:
        raise BCV1TrainingError("optimizer_update_count_mismatch")
    if running_sums is None:
        raise BCV1TrainingError("empty_training_epoch")
    total_sums = running_sums
    report = normalize_epoch_loss(
        total_sums,
        candidate_weight=config.candidate_weight,
        free_action_weight=config.free_action_weight,
        value_weight=config.value_weight,
    )
    return EpochExecution(
        current,
        state,
        {
            "clip_count": clip_count,
            "free_action_frames": normalization.free_action_frames,
            "gradient_norm_clipped_max": max(clipped_norms),
            "gradient_norm_raw_max": max(raw_norms),
            "loss": {
                "candidate": float(report.candidate),
                "free_action": float(report.free_action),
                "total": float(report.total),
                "value": float(report.value),
            },
            "optimizer_steps": normalization.optimizer_updates,
            "supervised_frames": normalization.supervised_frames,
            "update_norm_max": max(update_norms),
        },
        total_sums,
    )


def save_optimizer_state(path: str | Path, state: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    eqx.tree_serialise_leaves(str(path), state)


def load_optimizer_state(path: str | Path, template: Any) -> Any:
    try:
        result = eqx.tree_deserialise_leaves(str(path), template)
    except Exception as exc:
        raise BCV1TrainingError("invalid_optimizer_checkpoint") from exc
    if not _tree_all_finite(result):
        raise BCV1TrainingError("non_finite_optimizer_checkpoint")
    return result


MID_EPOCH_RECOVERY_SCHEMA = 1


def _loss_sums_to_dict(sums: LossSums) -> dict[str, float]:
    values = {
        "candidate": sums.candidate,
        "free_action": sums.free_action,
        "value": sums.value,
        "supervised_frames": sums.supervised_frames,
        "free_action_frames": sums.free_action_frames,
    }
    result: dict[str, float] = {}
    for key, value in values.items():
        scalar = float(value)
        if not np.isfinite(scalar):
            raise BCV1TrainingError("non_finite_recovery_accumulator")
        result[key] = scalar
    return result


def _loss_sums_from_dict(value: Mapping[str, Any]) -> LossSums:
    keys = {"candidate", "free_action", "value", "supervised_frames", "free_action_frames"}
    if set(value) != keys or any(not isinstance(value[key], (int, float)) for key in keys):
        raise BCV1TrainingError("invalid_recovery_accumulator")
    numbers = {key: jnp.asarray(float(value[key])) for key in keys}
    if not all(bool(jnp.isfinite(item)) for item in numbers.values()):
        raise BCV1TrainingError("non_finite_recovery_accumulator")
    return LossSums(**numbers)


def _atomic_recovery_json(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_bytes(canonical_json_bytes(dict(value)))
    with temporary.open("r+b") as handle:
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _recovery_file_sha(path: Path) -> str:
    try:
        return sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        raise BCV1TrainingError("recovery_file_unavailable") from exc


def write_mid_epoch_recovery(
    output_dir: str | Path,
    *,
    epoch: int,
    next_update: int,
    total_updates: int,
    sequence_plan_sha256: str,
    run_manifest_sha256: str,
    provenance: Mapping[str, Any],
    random_state: Mapping[str, Any],
    model: BCV1Model,
    optimizer_state: Any,
    accumulator: LossSums,
    raw_gradient_norms: Iterable[float] = (),
    clipped_gradient_norms: Iterable[float] = (),
    update_norms: Iterable[float] = (),
    clip_count: int = 0,
) -> Path:
    """Atomically publish a resumable mid-epoch state outside generations."""
    if type(epoch) is not int or epoch < 0 or type(next_update) is not int:
        raise BCV1TrainingError("invalid_recovery_position")
    if not 0 < next_update <= total_updates:
        raise BCV1TrainingError("invalid_recovery_position")
    for value in (sequence_plan_sha256, run_manifest_sha256):
        if not isinstance(value, str) or len(value) != 64:
            raise BCV1TrainingError("invalid_recovery_binding")
    if not isinstance(provenance, Mapping) or not isinstance(random_state, Mapping):
        raise BCV1TrainingError("invalid_recovery_provenance")
    root = Path(output_dir) / "recovery"
    root.mkdir(parents=True, exist_ok=True)
    name = f"checkpoint-{next_update:08d}"
    final = root / name
    if final.exists():
        raise BCV1TrainingError("recovery_checkpoint_already_exists")
    temporary = Path(tempfile.mkdtemp(prefix=f".{name}.tmp-", dir=str(root)))
    try:
        eqx.tree_serialise_leaves(str(temporary / "model.eqx"), model)
        save_optimizer_state(temporary / "optimizer.eqx", optimizer_state)
        state = {
            "schema": MID_EPOCH_RECOVERY_SCHEMA,
            "epoch": epoch,
            "next_update": next_update,
            "total_updates": total_updates,
            "sequence_plan_sha256": sequence_plan_sha256,
            "run_manifest_sha256": run_manifest_sha256,
            "provenance": dict(provenance),
            "random_state": dict(random_state),
            "accumulator": _loss_sums_to_dict(accumulator),
            "raw_gradient_norms": [float(value) for value in raw_gradient_norms],
            "clipped_gradient_norms": [float(value) for value in clipped_gradient_norms],
            "update_norms": [float(value) for value in update_norms],
            "clip_count": int(clip_count),
        }
        _atomic_recovery_json(temporary / "state.json", state)
        manifest = {
            "schema": MID_EPOCH_RECOVERY_SCHEMA,
            "model_sha256": _recovery_file_sha(temporary / "model.eqx"),
            "optimizer_sha256": _recovery_file_sha(temporary / "optimizer.eqx"),
            "state_sha256": _recovery_file_sha(temporary / "state.json"),
        }
        _atomic_recovery_json(temporary / "manifest.json", manifest)
        with (temporary / "manifest.json").open("r+b") as handle:
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, final)
        pointer = {
            "schema": MID_EPOCH_RECOVERY_SCHEMA,
            "checkpoint": name,
            "manifest_sha256": _recovery_file_sha(final / "manifest.json"),
        }
        _atomic_recovery_json(root / "latest.json", pointer)
        return final
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def load_mid_epoch_recovery(
    output_dir: str | Path,
    *,
    model_template: BCV1Model,
    optimizer_template: Any,
    expected_epoch: int,
    expected_total_updates: int,
    expected_sequence_plan_sha256: str,
    expected_run_manifest_sha256: str,
    expected_provenance: Mapping[str, Any],
) -> tuple[BCV1Model, Any, dict[str, Any], LossSums, Path]:
    """Load only a complete, exactly bound recovery point."""
    root = Path(output_dir) / "recovery"
    try:
        pointer = json.loads((root / "latest.json").read_text(encoding="utf-8"))
        if pointer.get("schema") != MID_EPOCH_RECOVERY_SCHEMA:
            raise BCV1TrainingError("recovery_schema_mismatch")
        checkpoint = pointer.get("checkpoint")
        if not isinstance(checkpoint, str) or Path(checkpoint).name != checkpoint:
            raise BCV1TrainingError("recovery_checkpoint_invalid")
        final = root / checkpoint
        manifest = json.loads((final / "manifest.json").read_text(encoding="utf-8"))
        if _recovery_file_sha(final / "manifest.json") != pointer.get("manifest_sha256"):
            raise BCV1TrainingError("recovery_pointer_sha_mismatch")
        for filename, key in (("model.eqx", "model_sha256"), ("optimizer.eqx", "optimizer_sha256"), ("state.json", "state_sha256")):
            if _recovery_file_sha(final / filename) != manifest.get(key):
                raise BCV1TrainingError("recovery_file_sha_mismatch")
        state = json.loads((final / "state.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise BCV1TrainingError("recovery_unavailable") from exc
    if state.get("schema") != MID_EPOCH_RECOVERY_SCHEMA:
        raise BCV1TrainingError("recovery_state_schema_mismatch")
    if state.get("epoch") != expected_epoch or state.get("total_updates") != expected_total_updates:
        raise BCV1TrainingError("recovery_position_mismatch")
    if state.get("next_update", 0) <= 0 or state["next_update"] > expected_total_updates:
        raise BCV1TrainingError("recovery_position_mismatch")
    if state.get("sequence_plan_sha256") != expected_sequence_plan_sha256 or state.get("run_manifest_sha256") != expected_run_manifest_sha256:
        raise BCV1TrainingError("recovery_plan_or_manifest_mismatch")
    if state.get("provenance") != dict(expected_provenance):
        raise BCV1TrainingError("recovery_provenance_mismatch")
    try:
        model = eqx.tree_deserialise_leaves(str(final / "model.eqx"), model_template)
    except Exception as exc:
        raise BCV1TrainingError("invalid_recovery_model") from exc
    optimizer = load_optimizer_state(final / "optimizer.eqx", optimizer_template)
    if not _tree_all_finite(model):
        raise BCV1TrainingError("non_finite_recovery_model")
    for key in ("raw_gradient_norms", "clipped_gradient_norms", "update_norms"):
        if not isinstance(state.get(key), list) or not all(
            isinstance(value, (int, float)) and np.isfinite(value) for value in state[key]
        ):
            raise BCV1TrainingError("invalid_recovery_metrics")
    if type(state.get("clip_count")) is not int or state["clip_count"] < 0:
        raise BCV1TrainingError("invalid_recovery_metrics")
    return model, optimizer, state, _loss_sums_from_dict(state["accumulator"]), final


def training_code_fingerprint(root: str | Path) -> str:
    root = Path(root)
    paths = (
        "wrmbot/src/wrmbot/ml/bcv1.py",
        "wrmbot/src/wrmbot/ml/sequence.py",
        "wrmbot/src/wrmbot/ml/generation.py",
        "wrmbot/src/wrmbot/ml/training_v1.py",
        "wrmbot/src/wrmbot/rules/candidate_contract.py",
        "wrmbot/src/wrmbot/rules/candidates.py",
        "wrmbot/tools/train_bc_v1.py",
        "wrmbot/requirements-cloud-lock.txt",
    )
    digest = sha256()
    for relative in sorted(paths):
        file_sha = _sha_path(root / relative)
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_sha.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def build_training_run_manifest(
    *,
    config: BCV1TrainingConfig,
    provenance: Mapping[str, Any],
    formal: bool,
    synthetic: bool,
) -> dict[str, Any]:
    if formal == synthetic:
        raise BCV1TrainingError("training_run_kind_mismatch")
    required = {
        "b2_generation", "b2_generation_index_sha256",
        "b2_generation_tree_sha256", "dataset_lock_sha256",
        "frame_audit_sha256", "labels_manifest_sha256", "public_commit",
        "sampling_protocol", "sampling_protocol_sha256",
        "train_plan_sha256", "trainer_code_fingerprint",
        "validation_plan_sha256",
    }
    formal_required = {
        "private_commit",
        "opening_generation",
        "opening_generation_index_sha256",
        "opening_generation_manifest_sha256",
        "opening_generation_run_manifest_sha256",
        "opening_selection_sha256",
        "contract_attestation_sha256",
        "inventory_cache_sha256",
    }
    expected_keys = required | formal_required if formal else required
    if set(provenance) != expected_keys:
        raise BCV1TrainingError("training_provenance_keys_mismatch")
    manifest = {
        "b2_generation": provenance["b2_generation"],
        "b2_generation_index_sha256": provenance[
            "b2_generation_index_sha256"
        ],
        "b2_generation_tree_sha256": provenance[
            "b2_generation_tree_sha256"
        ],
        "candidate_runtime_contract": CANDIDATE_RUNTIME_CONTRACT_ID,
        "candidate_runtime_contract_sha256": (
            CANDIDATE_RUNTIME_CONTRACT_SHA256
        ),
        "config": config.to_dict(),
        "dataset_lock_sha256": provenance["dataset_lock_sha256"],
        "formal": formal,
        "frame_audit_sha256": provenance["frame_audit_sha256"],
        "labels_manifest_sha256": provenance["labels_manifest_sha256"],
        "model": "BC-v1",
        "public_commit": provenance["public_commit"],
        "sampling_protocol": provenance["sampling_protocol"],
        "sampling_protocol_sha256": provenance["sampling_protocol_sha256"],
        "schema": 1,
        "synthetic": synthetic,
        "train_plan_sha256": provenance["train_plan_sha256"],
        "trainer_code_fingerprint": provenance["trainer_code_fingerprint"],
        "validation_plan_sha256": provenance["validation_plan_sha256"],
    }
    if formal:
        manifest.update(
            {
                "private_commit": provenance["private_commit"],
                "opening_generation": provenance["opening_generation"],
                "opening_generation_index_sha256": provenance[
                    "opening_generation_index_sha256"
                ],
                "opening_generation_manifest_sha256": provenance[
                    "opening_generation_manifest_sha256"
                ],
                "opening_generation_run_manifest_sha256": provenance[
                    "opening_generation_run_manifest_sha256"
                ],
                "opening_selection_sha256": provenance[
                    "opening_selection_sha256"
                ],
                "contract_attestation_sha256": provenance[
                    "contract_attestation_sha256"
                ],
                "inventory_cache_sha256": provenance[
                    "inventory_cache_sha256"
                ],
            }
        )
    manifest["training_config_fingerprint"] = sha256(
        canonical_json_bytes(manifest)
    ).hexdigest()
    return manifest


def write_bcv1_generation(
    output_dir: str | Path,
    *,
    epoch: int,
    model: BCV1Model,
    optimizer_state: Any,
    state: Mapping[str, Any],
    sequence_plan_bytes: bytes,
    is_best: bool,
    interrupt_after: str | None = None,
) -> tuple[str, str]:
    return write_generation(
        output_dir,
        epoch=epoch,
        model_writer=lambda path: eqx.tree_serialise_leaves(str(path), model),
        optimizer_writer=lambda path: save_optimizer_state(path, optimizer_state),
        state=state,
        sequence_plan_bytes=sequence_plan_bytes,
        is_best=is_best,
        interrupt_after=interrupt_after,
    )


def resume_bcv1_training(
    output_dir: str | Path,
    run_manifest: Mapping[str, Any],
    config: BCV1TrainingConfig,
) -> tuple[BCV1Model, Any, LoadedGeneration, LoadedGeneration]:
    require_candidate_runtime_contract(
        run_manifest.get("candidate_runtime_contract"),
        run_manifest.get("candidate_runtime_contract_sha256"),
    )
    latest, best = resume_generation(output_dir, run_manifest)
    if latest is None or best is None:
        raise BCV1TrainingError("missing_bcv1_training_generation")
    state = latest.state
    if (
        state.get("schema") != TRAINING_STATE_SCHEMA
        or state.get("training_config_fingerprint")
        != run_manifest.get("training_config_fingerprint")
        or state.get("trainer_code_fingerprint")
        != run_manifest.get("trainer_code_fingerprint")
    ):
        raise BCV1TrainingError("bcv1_resume_state_mismatch")
    template = BCV1Model(hidden=config.hidden, key=jax.random.PRNGKey(config.seed))
    try:
        model = eqx.tree_deserialise_leaves(str(latest.root / "model.eqx"), template)
    except Exception as exc:
        raise BCV1TrainingError("invalid_model_checkpoint") from exc
    optimizer = make_bcv1_optimizer(config)
    optimizer_state = load_optimizer_state(
        latest.root / "optimizer.eqx", optimizer.init(template)
    )
    if not _tree_all_finite(model):
        raise BCV1TrainingError("non_finite_model_checkpoint")
    return model, optimizer_state, latest, best
