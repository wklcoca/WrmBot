"""Synthetic-only JAX-JIT candidate for BC-v2 optimizer updates.

The normal BC-v2 step intentionally remains a transparent Python boundary.
This module provides an isolated candidate for profiling: the batch is
validated before entering the compiled function, while the compiled core
operates on the same tensors and optimizer transformation.  It does not read
replays, create generations, or authorize a real-data trainer.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable

import equinox as eqx
import jax
import jax.numpy as jnp

from .bcv2_model import (
    BCV2Loss,
    BCV2Model,
    BCV2SequenceBatch,
    BCV2StepResult,
    BCV2TrainingError,
    _validate_forward_model,
    bcv2_loss,
)


_BATCH_FIELDS = tuple(BCV2SequenceBatch.__dataclass_fields__)
_LOSS_FIELDS = tuple(BCV2Loss.__dataclass_fields__)
DEFAULT_BCV2_TIME_BUCKETS = (32, 64, 128, 256, 512, 1024, 2048)


def _unchecked_batch(arrays: tuple[Any, ...]) -> BCV2SequenceBatch:
    """Rebuild a validated batch without rerunning host checks under tracing.

    ``BCV2SequenceBatch`` performs deliberate Python/NumPy checks in
    ``__post_init__``.  Re-running those checks on JAX tracers would either
    force a host synchronization or fail with a tracer-conversion error.  The
    public wrapper validates the original batch first; this private helper is
    only used inside the compiled core and copies the exact field order.
    """

    if len(arrays) != len(_BATCH_FIELDS):
        raise ValueError("bcv2_jit_batch_field_count_mismatch")
    result = object.__new__(BCV2SequenceBatch)
    for name, value in zip(_BATCH_FIELDS, arrays, strict=True):
        object.__setattr__(result, name, value)
    return result


def _loss_values(loss: BCV2Loss) -> tuple[Any, ...]:
    return tuple(getattr(loss, name) for name in _LOSS_FIELDS)


def _finite_tree(value: Any) -> Any:
    leaves = jax.tree_util.tree_leaves(value)
    if not leaves:
        return jnp.asarray(False)
    return jnp.all(
        jnp.stack([jnp.all(jnp.isfinite(leaf)) for leaf in leaves])
    )


def _block(value: Any) -> None:
    """Synchronize a returned tree before host-side fail-closed checks."""

    for leaf in jax.tree_util.tree_leaves(value):
        if hasattr(leaf, "block_until_ready"):
            leaf.block_until_ready()


def select_bcv2_time_bucket(
    length: int,
    buckets: Iterable[int] = DEFAULT_BCV2_TIME_BUCKETS,
) -> int:
    """Return the smallest fixed time bucket containing ``length``."""

    if type(length) is not int or length < 1:
        raise ValueError("bcv2 sequence length must be a positive integer")
    values = tuple(buckets)
    if not values or any(type(item) is not int or item < 1 for item in values):
        raise ValueError("bcv2 time buckets must be positive integers")
    if tuple(sorted(set(values))) != values:
        raise ValueError("bcv2 time buckets must be strictly increasing")
    for bucket in values:
        if length <= bucket:
            return bucket
    raise ValueError(f"bcv2 sequence length {length} exceeds largest bucket {values[-1]}")


def pad_bcv2_sequence_batch(
    batch: BCV2SequenceBatch,
    target_time_steps: int,
) -> BCV2SequenceBatch:
    """Pad only the trailing time axis, preserving all effective masks."""

    if not isinstance(batch, BCV2SequenceBatch):
        raise TypeError("bcv2_jit_batch_required")
    if type(target_time_steps) is not int or target_time_steps < batch.time_steps:
        raise ValueError("invalid_bcv2_target_time_steps")
    if target_time_steps == batch.time_steps:
        return batch

    def pad(value: Any) -> Any:
        value = jnp.asarray(value)
        padding = [(0, 0), (0, target_time_steps - batch.time_steps)]
        padding.extend((0, 0) for _ in range(value.ndim - 2))
        return jnp.pad(value, padding)

    values = {
        name: pad(getattr(batch, name))
        for name in _BATCH_FIELDS
    }
    return BCV2SequenceBatch(**values)


def bucket_bcv2_sequence_batch(
    batch: BCV2SequenceBatch,
    buckets: Iterable[int] = DEFAULT_BCV2_TIME_BUCKETS,
) -> tuple[int, BCV2SequenceBatch]:
    """Choose and apply one deterministic fixed time bucket."""

    if not isinstance(batch, BCV2SequenceBatch):
        raise TypeError("bcv2_jit_batch_required")
    bucket = select_bcv2_time_bucket(batch.time_steps, buckets)
    return bucket, pad_bcv2_sequence_batch(batch, bucket)


def make_bcv2_jitted_train_step(
    optimizer: Any,
    *,
    chunk_size: int = 32,
) -> Callable[[BCV2Model, Any, BCV2SequenceBatch], BCV2StepResult]:
    """Build a cached, single-update JIT candidate.

    The returned callable should be reused for batches with the same padded
    shape.  A new shape can trigger a normal JAX compilation; callers that
    want to profile shape bucketing should construct one candidate and feed
    each bucket through it.  The default Python ``bcv2_train_step`` remains
    the reference implementation.
    """

    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("invalid_bcv2_jit_chunk_size")
    if not hasattr(optimizer, "update") or not callable(optimizer.update):
        raise TypeError("invalid_bcv2_jit_optimizer")

    @eqx.filter_jit
    def compiled(
        model: BCV2Model,
        optimizer_state: Any,
        *arrays: Any,
    ) -> tuple[Any, ...]:
        batch = _unchecked_batch(arrays)

        def objective(value: BCV2Model) -> Any:
            return bcv2_loss(value, batch, chunk_size=chunk_size).total

        before, gradients = eqx.filter_value_and_grad(objective)(model)
        gradients_finite = jnp.logical_and(
            jnp.isfinite(before), _finite_tree(eqx.filter(gradients, eqx.is_array))
        )
        updates, next_optimizer_state = optimizer.update(
            gradients,
            optimizer_state,
            eqx.filter(model, eqx.is_array),
        )
        updates_finite = _finite_tree(eqx.filter(updates, eqx.is_array))
        next_model = eqx.apply_updates(model, updates)
        parameters_finite = _finite_tree(
            eqx.filter(next_model, eqx.is_array)
        )
        after = bcv2_loss(next_model, batch, chunk_size=chunk_size)
        after_values = _loss_values(after)
        losses_finite = jnp.all(
            jnp.stack([jnp.isfinite(before), *map(jnp.isfinite, after_values)])
        )
        return (
            next_model,
            next_optimizer_state,
            before,
            after_values,
            losses_finite,
            gradients_finite,
            updates_finite,
            parameters_finite,
        )

    def checked(
        model: BCV2Model,
        optimizer_state: Any,
        batch: BCV2SequenceBatch,
    ) -> BCV2StepResult:
        if not isinstance(batch, BCV2SequenceBatch):
            raise TypeError("bcv2_jit_batch_required")
        _validate_forward_model(model, batch)
        arrays = tuple(getattr(batch, name) for name in _BATCH_FIELDS)
        result = compiled(model, optimizer_state, *arrays)
        _block(result)
        (
            next_model,
            next_optimizer_state,
            before,
            after_values,
            losses_finite,
            gradients_finite,
            updates_finite,
            parameters_finite,
        ) = result
        if not bool(jnp.isfinite(before)) or not bool(gradients_finite):
            raise BCV2TrainingError("non_finite_bcv2_gradient_or_loss")
        if not bool(updates_finite):
            raise BCV2TrainingError("non_finite_bcv2_updates")
        if not bool(parameters_finite):
            raise BCV2TrainingError("non_finite_bcv2_parameters")
        if not bool(losses_finite):
            raise BCV2TrainingError("non_finite_bcv2_post_update_loss")
        losses = BCV2Loss(*after_values)
        return BCV2StepResult(
            model=next_model,
            optimizer_state=next_optimizer_state,
            losses=losses,
            losses_finite=True,
            gradients_finite=True,
            updates_finite=True,
            parameters_finite=True,
        )

    return checked


def make_bcv2_bucketed_jitted_train_step(
    optimizer: Any,
    *,
    chunk_size: int = 32,
    buckets: Iterable[int] = DEFAULT_BCV2_TIME_BUCKETS,
) -> Callable[[BCV2Model, Any, BCV2SequenceBatch], BCV2StepResult]:
    """Build a cached JIT candidate with one executable per time bucket.

    The wrapper keeps the reference update ordering: every call still performs
    exactly one optimizer update.  Only trailing zero-mask padding and the
    compiled executable selection happen at this boundary.  ``buckets`` is
    copied and validated once so later mutation by a caller cannot silently
    change the compilation contract.
    """

    normalized_buckets = tuple(buckets)
    # Validate the bucket contract even before the first batch arrives.
    select_bcv2_time_bucket(1, normalized_buckets)
    compiled: dict[int, Callable[..., BCV2StepResult]] = {}

    def checked(
        model: BCV2Model,
        optimizer_state: Any,
        batch: BCV2SequenceBatch,
    ) -> BCV2StepResult:
        bucket, padded = bucket_bcv2_sequence_batch(batch, normalized_buckets)
        step = compiled.get(bucket)
        if step is None:
            step = make_bcv2_jitted_train_step(
                optimizer,
                chunk_size=chunk_size,
            )
            compiled[bucket] = step
        return step(model, optimizer_state, padded)

    return checked


def bcv2_train_step_jitted_candidate(
    model: BCV2Model,
    optimizer: Any,
    optimizer_state: Any,
    batch: BCV2SequenceBatch,
    *,
    chunk_size: int = 32,
) -> BCV2StepResult:
    """Run one isolated JIT candidate update.

    This convenience function is intended for one-off smoke tests.  For a
    real benchmark, use :func:`make_bcv2_jitted_train_step` once and reuse the
    returned callable so compilation is not included in every update.
    """

    return make_bcv2_jitted_train_step(
        optimizer,
        chunk_size=chunk_size,
    )(model, optimizer_state, batch)


__all__ = [
    "DEFAULT_BCV2_TIME_BUCKETS",
    "bucket_bcv2_sequence_batch",
    "bcv2_train_step_jitted_candidate",
    "make_bcv2_jitted_train_step",
    "make_bcv2_bucketed_jitted_train_step",
    "pad_bcv2_sequence_batch",
    "select_bcv2_time_bucket",
]
