"""Synthetic-only BC-v2 training driver.

The driver is intentionally independent from the BC-v1 trainer and all
replay/label readers.  It consumes already materialized
``BCV2SequenceBatch`` objects, applies the deterministic closed-loop history
schedule at each optimizer update, and reports separate train/validation
aggregates.  It is a preparation harness, not a real-data generation or
checkpoint authorization path.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import json
from math import isfinite
from typing import Any, Callable, Iterable, Mapping

import jax
import jax.numpy as jnp

from wrmbot.evaluation import BCV2ScheduledSamplingSchedule

from .bcv2_model import (
    BCV2Loss,
    BCV2Model,
    BCV2SequenceBatch,
    BCV2StepResult,
    BCV2TrainingError,
    bcv2_loss,
    bcv2_train_step,
    scheduled_history_source_mask,
)


BCV2_TRAINING_PROTOCOL = "bcv2-synthetic-training-driver-v1"
BCV2_TRAINING_PROTOCOL_VERSION = 1


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("ascii")


def _block(value: Any) -> Any:
    """Synchronize an array tree before host-side metric extraction."""

    return jax.tree_util.tree_map(
        lambda item: item.block_until_ready() if hasattr(item, "block_until_ready") else item,
        value,
    )


def _finite_scalar(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise BCV2TrainingError(f"invalid_bcv2_metric_{name}") from exc
    if not isfinite(result):
        raise BCV2TrainingError(f"non_finite_bcv2_metric_{name}")
    return result


@dataclass(frozen=True, slots=True)
class BCV2SyntheticTrainingConfig:
    """Static settings for the synthetic driver.

    ``epochs`` and ``chunk_size`` are deliberately explicit so a future real
    runner cannot silently inherit an unrecorded schedule.  The schedule is
    bound by its own closed-loop contract and is never sampled from global
    process RNG state.
    """

    epochs: int = 1
    chunk_size: int = 32
    learning_rate: float = 1e-3
    schedule: BCV2ScheduledSamplingSchedule = BCV2ScheduledSamplingSchedule(
        warmup_steps=1,
        ramp_steps=4,
        max_model_probability=0.5,
        seed=0,
    )

    def __post_init__(self) -> None:
        if type(self.epochs) is not int or self.epochs < 1:
            raise BCV2TrainingError("invalid_bcv2_training_epochs")
        if type(self.chunk_size) is not int or self.chunk_size < 1:
            raise BCV2TrainingError("invalid_bcv2_training_chunk_size")
        if (
            type(self.learning_rate) not in (int, float)
            or not isfinite(float(self.learning_rate))
            or float(self.learning_rate) <= 0.0
        ):
            raise BCV2TrainingError("invalid_bcv2_learning_rate")
        if not isinstance(self.schedule, BCV2ScheduledSamplingSchedule):
            raise BCV2TrainingError("invalid_bcv2_scheduled_sampling_schedule")

    def as_dict(self) -> dict[str, Any]:
        return {
            "protocol": BCV2_TRAINING_PROTOCOL,
            "version": BCV2_TRAINING_PROTOCOL_VERSION,
            "epochs": self.epochs,
            "chunk_size": self.chunk_size,
            "learning_rate": float(self.learning_rate),
            "schedule": self.schedule.as_dict(),
            "asset_boundary": "synthetic_batches_only_no_real_assets",
        }

    @property
    def sha256(self) -> str:
        return sha256(_canonical_bytes(self.as_dict())).hexdigest()


@dataclass(frozen=True, slots=True)
class BCV2AggregateMetrics:
    """Numerators and counts retained without hiding empty-mask behavior."""

    candidate_numerator: float
    candidate_denominator: float
    action_numerator: float
    action_denominator: float
    value_numerator: float
    value_denominator: float
    event_numerator: float
    event_denominator: float
    home_risk_numerator: float
    home_risk_denominator: float
    optimizer_updates: int
    history_teacher_frames: int
    history_model_frames: int
    finite: bool = True

    def __post_init__(self) -> None:
        for name in (
            "candidate_numerator",
            "candidate_denominator",
            "action_numerator",
            "action_denominator",
            "value_numerator",
            "value_denominator",
            "event_numerator",
            "event_denominator",
            "home_risk_numerator",
            "home_risk_denominator",
        ):
            if not isfinite(float(getattr(self, name))) or float(getattr(self, name)) < 0.0:
                raise BCV2TrainingError(f"invalid_bcv2_aggregate_{name}")
        if type(self.optimizer_updates) is not int or self.optimizer_updates < 0:
            raise BCV2TrainingError("invalid_bcv2_aggregate_updates")
        if (
            type(self.history_teacher_frames) is not int
            or self.history_teacher_frames < 0
            or type(self.history_model_frames) is not int
            or self.history_model_frames < 0
        ):
            raise BCV2TrainingError("invalid_bcv2_history_counts")
        if type(self.finite) is not bool or not self.finite:
            raise BCV2TrainingError("non_finite_bcv2_aggregate")

    @property
    def supervised_frames(self) -> int:
        return int(round(self.candidate_denominator))

    @property
    def total_loss(self) -> float:
        # The public report retains raw component numerators and denominators;
        # this convenience value is a denominator-weighted diagnostic only.
        values = (
            self.candidate_numerator / max(self.candidate_denominator, 1.0),
            self.action_numerator / max(self.action_denominator, 1.0),
            0.25 * self.value_numerator / max(self.value_denominator, 1.0),
            0.25 * self.event_numerator / max(self.event_denominator, 1.0),
            0.25 * self.home_risk_numerator / max(self.home_risk_denominator, 1.0),
        )
        return sum(values)

    def as_dict(self) -> dict[str, Any]:
        return {
            "candidate_numerator": self.candidate_numerator,
            "candidate_denominator": self.candidate_denominator,
            "action_numerator": self.action_numerator,
            "action_denominator": self.action_denominator,
            "value_numerator": self.value_numerator,
            "value_denominator": self.value_denominator,
            "event_numerator": self.event_numerator,
            "event_denominator": self.event_denominator,
            "home_risk_numerator": self.home_risk_numerator,
            "home_risk_denominator": self.home_risk_denominator,
            "supervised_frames": self.supervised_frames,
            "optimizer_updates": self.optimizer_updates,
            "history_teacher_frames": self.history_teacher_frames,
            "history_model_frames": self.history_model_frames,
            "total_loss": self.total_loss,
            "finite": self.finite,
        }


@dataclass(frozen=True, slots=True)
class BCV2SyntheticEpoch:
    epoch: int
    global_step: int
    train: BCV2AggregateMetrics
    validation: BCV2AggregateMetrics

    def as_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "global_step": self.global_step,
            "train": self.train.as_dict(),
            "validation": self.validation.as_dict(),
        }


@dataclass(frozen=True, slots=True)
class BCV2SyntheticTrainingResult:
    model: BCV2Model
    optimizer_state: Any
    history: tuple[BCV2SyntheticEpoch, ...]
    global_step: int
    config_sha256: str
    protocol: str = BCV2_TRAINING_PROTOCOL

    def __post_init__(self) -> None:
        if type(self.history) is not tuple or not self.history:
            raise BCV2TrainingError("empty_bcv2_training_history")
        if type(self.global_step) is not int or self.global_step < 1:
            raise BCV2TrainingError("invalid_bcv2_global_step")
        if len(self.config_sha256) != 64:
            raise BCV2TrainingError("invalid_bcv2_config_sha256")
        if self.protocol != BCV2_TRAINING_PROTOCOL:
            raise BCV2TrainingError("bcv2_training_protocol_mismatch")

    def as_dict(self) -> dict[str, Any]:
        return {
            "protocol": self.protocol,
            "version": BCV2_TRAINING_PROTOCOL_VERSION,
            "global_step": self.global_step,
            "config_sha256": self.config_sha256,
            "history": [item.as_dict() for item in self.history],
            "synthetic": True,
            "real_assets_opened": 0,
            "holdout_open_attempts": 0,
        }


def probe_bcv2_optimizer_learning_rate(
    optimizer: Any,
    learning_rate: float,
    *,
    rtol: float = 0.05,
) -> float:
    """Behaviorally bind an external Optax optimizer to the config lr.

    ``BCV2SyntheticTrainingConfig.learning_rate`` is provenance metadata; the
    driver cannot read hyperparameters out of an arbitrary Optax
    transformation because they live in update closures.  This probe instead
    measures one update on a scalar ``param=0``/``gradient=1`` leaf.  For the
    common constant-lr families (sgd, momentum sgd, adam, adamw, rmsprop,
    lion) the first-step magnitude equals the learning rate, and evaluating
    at ``param=0`` keeps decoupled weight decay from polluting the estimate.
    A transform that behaves differently fails closed, so callers using an
    exotic schedule should not enable the probe.  Returns the measured rate.
    """

    if type(learning_rate) not in (int, float) or not isfinite(
        float(learning_rate)
    ) or float(learning_rate) <= 0.0:
        raise BCV2TrainingError("invalid_bcv2_probe_learning_rate")
    if type(rtol) is not float or not isfinite(rtol) or rtol < 0.0:
        raise BCV2TrainingError("invalid_bcv2_probe_rtol")
    if not hasattr(optimizer, "update") or not callable(optimizer.update):
        raise BCV2TrainingError("invalid_bcv2_probe_optimizer")
    target = float(learning_rate)
    param = jnp.zeros((), dtype=jnp.float32)
    gradient = jnp.ones((), dtype=jnp.float32)
    try:
        state = optimizer.init(param)
        updates, _ = optimizer.update(gradient, state, param)
    except Exception as exc:
        raise BCV2TrainingError("bcv2_learning_rate_probe_failed") from exc
    measured = float(jnp.max(jnp.abs(jnp.asarray(updates, dtype=jnp.float32))))
    if not isfinite(measured):
        raise BCV2TrainingError("non_finite_bcv2_learning_rate_probe")
    if measured <= 0.0 or abs(measured - target) > rtol * target:
        raise BCV2TrainingError(
            "bcv2_optimizer_learning_rate_mismatch"
        )
    return measured


def _batch_tuple(
    values: Iterable[BCV2SequenceBatch], name: str
) -> tuple[BCV2SequenceBatch, ...]:
    result = tuple(values)
    if not result or any(not isinstance(item, BCV2SequenceBatch) for item in result):
        raise BCV2TrainingError(f"invalid_bcv2_{name}_batches")
    candidate_features = result[0].candidate_feature_count
    for item in result:
        if item.candidate_feature_count != candidate_features:
            raise BCV2TrainingError(f"bcv2_{name}_candidate_feature_mismatch")
    return result


def _empty_aggregate() -> dict[str, float | int]:
    return {
        "candidate_numerator": 0.0,
        "candidate_denominator": 0.0,
        "action_numerator": 0.0,
        "action_denominator": 0.0,
        "value_numerator": 0.0,
        "value_denominator": 0.0,
        "event_numerator": 0.0,
        "event_denominator": 0.0,
        "home_risk_numerator": 0.0,
        "home_risk_denominator": 0.0,
        "optimizer_updates": 0,
        "history_teacher_frames": 0,
        "history_model_frames": 0,
    }


def _add_loss(
    accumulator: dict[str, float | int],
    loss: BCV2Loss,
    *,
    history_source: Any,
    step_mask: Any,
) -> None:
    for name in (
        "candidate_numerator",
        "candidate_denominator",
        "action_numerator",
        "action_denominator",
        "value_numerator",
        "value_denominator",
        "event_numerator",
        "event_denominator",
        "home_risk_numerator",
        "home_risk_denominator",
    ):
        accumulator[name] = float(accumulator[name]) + _finite_scalar(
            getattr(loss, name), name
        )
    active = jnp.asarray(step_mask) > 0.5
    source = jnp.asarray(history_source)
    if source.shape != active.shape:
        raise BCV2TrainingError("bcv2_history_source_step_mask_shape_mismatch")
    accumulator["history_model_frames"] = int(
        accumulator["history_model_frames"]
    ) + int(jnp.sum((source > 0.5) & active))
    accumulator["history_teacher_frames"] = int(
        accumulator["history_teacher_frames"]
    ) + int(jnp.sum((source <= 0.5) & active))


def _finish_aggregate(accumulator: dict[str, float | int]) -> BCV2AggregateMetrics:
    return BCV2AggregateMetrics(**accumulator)


UpdateCallback = Callable[[int, int, BCV2Model, Any, BCV2Loss], None]
RecoveryCallback = Callable[
    [
        int,
        int,
        int,
        int,
        BCV2Model,
        Any,
        Mapping[str, float | int],
        BCV2Loss,
    ],
    None,
]


_ACCUMULATOR_INT_FIELDS = {
    "optimizer_updates",
    "history_teacher_frames",
    "history_model_frames",
}


def _initial_train_accumulator(
    value: Mapping[str, Any] | None,
    *,
    expected_updates: int,
) -> dict[str, float | int]:
    """Validate a serialized train accumulator at an update boundary.

    A partial accumulator would make a resumed epoch's report silently
    incomparable with an uninterrupted run, so callers may only provide the
    complete set of fields produced by ``_empty_aggregate``.  The zero-update
    case still accepts ``None`` for convenience.
    """

    empty = _empty_aggregate()
    if value is None:
        if expected_updates != 0:
            raise BCV2TrainingError("missing_bcv2_resume_accumulator")
        return empty
    if not isinstance(value, Mapping) or set(value) != set(empty):
        raise BCV2TrainingError("invalid_bcv2_resume_accumulator")
    result: dict[str, float | int] = {}
    for name, default in empty.items():
        item = value[name]
        if name in _ACCUMULATOR_INT_FIELDS:
            if type(item) is not int or item < 0:
                raise BCV2TrainingError("invalid_bcv2_resume_accumulator_count")
            result[name] = item
        else:
            if (
                type(item) not in (int, float)
                or not isfinite(float(item))
                or float(item) < 0.0
            ):
                raise BCV2TrainingError("invalid_bcv2_resume_accumulator_value")
            result[name] = float(item)
    if int(result["optimizer_updates"]) != expected_updates:
        raise BCV2TrainingError("bcv2_resume_accumulator_update_mismatch")
    return result


def run_bcv2_synthetic_training(
    model: BCV2Model,
    optimizer: Any,
    optimizer_state: Any,
    train_batches: Iterable[BCV2SequenceBatch],
    validation_batches: Iterable[BCV2SequenceBatch],
    *,
    config: BCV2SyntheticTrainingConfig = BCV2SyntheticTrainingConfig(),
    start_epoch: int = 0,
    global_step: int = 0,
    start_update: int = 0,
    initial_train_accumulator: Mapping[str, Any] | None = None,
    update_callback: UpdateCallback | None = None,
    recovery_callback: RecoveryCallback | None = None,
    verify_learning_rate: bool = False,
) -> BCV2SyntheticTrainingResult:
    """Run deterministic synthetic epochs with explicit history feedback.

    Validation always uses teacher history and never updates parameters.  The
    callbacks are intentionally in-memory only; callers may use the recovery
    callback to persist an update-boundary snapshot without creating a formal
    generation.  ``start_update`` is the number of already-completed train
    batches in the first epoch.  When it is nonzero, the complete
    ``initial_train_accumulator`` from that boundary is required.
    ``verify_learning_rate`` optionally fails closed when the supplied
    optimizer's measured first-step magnitude does not match
    ``config.learning_rate``; it is opt-in because schedule-based or exotic
    transforms legitimately fail the constant-rate probe.
    """

    if not isinstance(model, BCV2Model):
        raise BCV2TrainingError("invalid_bcv2_training_model")
    if not isinstance(config, BCV2SyntheticTrainingConfig):
        raise BCV2TrainingError("invalid_bcv2_training_config")
    if type(verify_learning_rate) is not bool:
        raise BCV2TrainingError("invalid_bcv2_verify_learning_rate")
    if verify_learning_rate:
        probe_bcv2_optimizer_learning_rate(
            optimizer, config.learning_rate
        )
    if type(start_epoch) is not int or start_epoch < 0:
        raise BCV2TrainingError("invalid_bcv2_start_epoch")
    if type(global_step) is not int or global_step < 0:
        raise BCV2TrainingError("invalid_bcv2_start_step")
    if type(start_update) is not int or start_update < 0:
        raise BCV2TrainingError("invalid_bcv2_start_update")
    train = _batch_tuple(train_batches, "train")
    validation = _batch_tuple(validation_batches, "validation")
    if start_update > len(train):
        raise BCV2TrainingError("bcv2_start_update_exceeds_train_batches")
    if global_step < start_update:
        raise BCV2TrainingError("bcv2_start_step_before_update")
    if recovery_callback is not None and not callable(recovery_callback):
        raise BCV2TrainingError("invalid_bcv2_recovery_callback")
    if update_callback is not None and not callable(update_callback):
        raise BCV2TrainingError("invalid_bcv2_update_callback")
    initial_accumulator = _initial_train_accumulator(
        initial_train_accumulator,
        expected_updates=start_update,
    )
    if train[0].candidate_feature_count != model.candidate_features:
        raise BCV2TrainingError("bcv2_model_candidate_feature_mismatch")
    if validation[0].candidate_feature_count != model.candidate_features:
        raise BCV2TrainingError("bcv2_validation_candidate_feature_mismatch")

    history: list[BCV2SyntheticEpoch] = []
    current_model = model
    current_optimizer_state = optimizer_state
    for relative_epoch in range(config.epochs):
        epoch_number = start_epoch + relative_epoch
        if relative_epoch == 0:
            train_accumulator = dict(initial_accumulator)
            first_batch_index = start_update
        else:
            train_accumulator = _empty_aggregate()
            first_batch_index = 0
        for batch_index in range(first_batch_index, len(train)):
            batch = train[batch_index]
            source = scheduled_history_source_mask(
                config.schedule,
                optimizer_step=global_step,
                batch_size=batch.batch_size,
                time_steps=batch.time_steps,
            )
            scheduled_batch = replace(batch, history_source=source)
            result: BCV2StepResult = bcv2_train_step(
                current_model,
                optimizer,
                current_optimizer_state,
                scheduled_batch,
                chunk_size=config.chunk_size,
            )
            _block(result.model)
            _block(result.optimizer_state)
            _block(result.losses)
            if not (
                result.losses_finite
                and result.gradients_finite
                and result.updates_finite
                and result.parameters_finite
                and result.optimizer_state_finite
            ):
                raise BCV2TrainingError("bcv2_training_finite_gate_failed")
            current_model = result.model
            current_optimizer_state = result.optimizer_state
            _add_loss(
                train_accumulator,
                result.losses,
                history_source=source,
                step_mask=batch.step_mask,
            )
            train_accumulator["optimizer_updates"] = int(
                train_accumulator["optimizer_updates"]
            ) + 1
            global_step += 1
            if update_callback is not None:
                update_callback(
                    epoch_number,
                    batch_index + 1,
                    current_model,
                    current_optimizer_state,
                    result.losses,
                )
            if recovery_callback is not None:
                recovery_callback(
                    epoch_number,
                    batch_index + 1,
                    len(train),
                    global_step,
                    current_model,
                    current_optimizer_state,
                    dict(train_accumulator),
                    result.losses,
                )

        validation_accumulator = _empty_aggregate()
        for batch in validation:
            teacher_source = jnp.zeros(
                (batch.batch_size, batch.time_steps), dtype=jnp.float32
            )
            teacher_batch = replace(batch, history_source=teacher_source)
            losses = bcv2_loss(
                current_model, teacher_batch, chunk_size=config.chunk_size
            )
            _block(losses)
            _add_loss(
                validation_accumulator,
                losses,
                history_source=teacher_source,
                step_mask=batch.step_mask,
            )
        history.append(
            BCV2SyntheticEpoch(
                epoch=epoch_number,
                global_step=global_step,
                train=_finish_aggregate(train_accumulator),
                validation=_finish_aggregate(validation_accumulator),
            )
        )

    return BCV2SyntheticTrainingResult(
        model=current_model,
        optimizer_state=current_optimizer_state,
        history=tuple(history),
        global_step=global_step,
        config_sha256=config.sha256,
    )


__all__ = [
    "BCV2AggregateMetrics",
    "BCV2SyntheticEpoch",
    "BCV2SyntheticTrainingConfig",
    "BCV2SyntheticTrainingResult",
    "BCV2_TRAINING_PROTOCOL",
    "BCV2_TRAINING_PROTOCOL_VERSION",
    "RecoveryCallback",
    "probe_bcv2_optimizer_learning_rate",
    "run_bcv2_synthetic_training",
]
