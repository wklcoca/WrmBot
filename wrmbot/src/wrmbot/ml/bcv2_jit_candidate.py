"""Synthetic-only JAX-JIT candidate for BC-v2 optimizer updates.

The normal BC-v2 step intentionally remains a transparent Python boundary.
This module provides an isolated candidate for profiling: the batch is
validated before entering the compiled function, while the compiled core
operates on the same tensors and optimizer transformation.  It does not read
replays, create generations, or authorize a real-data trainer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence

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


@dataclass(frozen=True, slots=True)
class BCV2JittedBlockResult:
    """The result of an opt-in, sequential block of optimizer updates.

    A block is only a launch/scheduling optimization: updates consume the
    batches in their original order and the returned model/optimizer state is
    a valid recovery boundary.  The per-update losses are retained so callers
    can update the same accumulators as the reference trainer.
    """

    model: BCV2Model
    optimizer_state: Any
    losses: tuple[BCV2Loss, ...]
    bucket: int
    losses_finite: bool
    gradients_finite: bool
    updates_finite: bool
    parameters_finite: bool
    optimizer_state_finite: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.model, BCV2Model):
            raise TypeError("bcv2_jitted_block_model_required")
        if type(self.losses) is not tuple or not self.losses:
            raise ValueError("bcv2_jitted_block_losses_required")
        if any(not isinstance(loss, BCV2Loss) for loss in self.losses):
            raise TypeError("bcv2_jitted_block_loss_type_mismatch")
        if type(self.bucket) is not int or self.bucket < 1:
            raise ValueError("bcv2_jitted_block_bucket_invalid")
        for value in (
            self.losses_finite,
            self.gradients_finite,
            self.updates_finite,
            self.parameters_finite,
            self.optimizer_state_finite,
        ):
            if type(value) is not bool:
                raise TypeError("bcv2_jitted_block_finite_flag_invalid")

    @property
    def updates(self) -> int:
        """Number of optimizer updates completed by this block."""

        return len(self.losses)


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


def _finite_array_tree(value: Any) -> Any:
    """Check array leaves in a state tree; an empty state is valid."""

    leaves = jax.tree_util.tree_leaves(eqx.filter(value, eqx.is_array))
    if not leaves:
        return jnp.asarray(True)
    return jnp.all(
        jnp.stack([jnp.all(jnp.isfinite(leaf)) for leaf in leaves])
    )


def _block(value: Any) -> None:
    """Synchronize a returned tree before host-side fail-closed checks."""

    for leaf in jax.tree_util.tree_leaves(value):
        if hasattr(leaf, "block_until_ready"):
            leaf.block_until_ready()


def _copy_donatable_state(value: Any) -> Any:
    """Copy array leaves so buffer donation cannot invalidate caller state.

    ``donate`` hands the passed device buffers to the compiled function.  The
    model is the first positional argument and is excluded from donation, but
    the optimizer state is donated, so a caller that reuses its original
    optimizer-state object after a donated call would otherwise read freed
    buffers.  Donating a defensive copy keeps caller-owned trees valid while
    preserving the donation memory benefit.
    """

    return jax.tree_util.tree_map(
        lambda leaf: jnp.copy(leaf) if eqx.is_array(leaf) else leaf,
        value,
    )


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
    donate_buffers: bool = False,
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
    if type(donate_buffers) is not bool:
        raise TypeError("invalid_bcv2_jit_donate_buffers")
    if not hasattr(optimizer, "update") or not callable(optimizer.update):
        raise TypeError("invalid_bcv2_jit_optimizer")

    jit_kwargs = {"donate": "all-except-first"} if donate_buffers else {}

    @eqx.filter_jit(**jit_kwargs)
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
        optimizer_state_finite = _finite_array_tree(next_optimizer_state)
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
            optimizer_state_finite,
        )

    def checked(
        model: BCV2Model,
        optimizer_state: Any,
        batch: BCV2SequenceBatch,
    ) -> BCV2StepResult:
        if not isinstance(batch, BCV2SequenceBatch):
            raise TypeError("bcv2_jit_batch_required")
        _validate_forward_model(model, batch)
        if not bool(_finite_array_tree(optimizer_state)):
            raise BCV2TrainingError("non_finite_bcv2_optimizer_state")
        arrays = tuple(getattr(batch, name) for name in _BATCH_FIELDS)
        if donate_buffers:
            # JAX donation invalidates donated device buffers.  Copy the batch
            # leaves so callers may safely reuse a cached BCV2SequenceBatch,
            # and copy the optimizer-state arrays for the same reason: the
            # model (first argument) is not donated, the state is.
            arrays = tuple(jnp.copy(jnp.asarray(value)) for value in arrays)
            optimizer_state = _copy_donatable_state(optimizer_state)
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
            optimizer_state_finite,
        ) = result
        if not bool(jnp.isfinite(before)) or not bool(gradients_finite):
            raise BCV2TrainingError("non_finite_bcv2_gradient_or_loss")
        if not bool(updates_finite):
            raise BCV2TrainingError("non_finite_bcv2_updates")
        if not bool(optimizer_state_finite):
            raise BCV2TrainingError("non_finite_bcv2_optimizer_state")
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
            optimizer_state_finite=True,
        )

    return checked


def _stack_bcv2_block_batches(
    batches: Sequence[BCV2SequenceBatch],
    *,
    target_time_steps: int,
) -> tuple[Any, ...]:
    """Pad and stack a fixed-size update block at the Python boundary."""

    padded = tuple(
        pad_bcv2_sequence_batch(batch, target_time_steps) for batch in batches
    )
    reference_shapes = {
        name: tuple(getattr(padded[0], name).shape) for name in _BATCH_FIELDS
    }
    for batch in padded[1:]:
        for name in _BATCH_FIELDS:
            if tuple(getattr(batch, name).shape) != reference_shapes[name]:
                raise ValueError("bcv2_jitted_block_shape_mismatch")
    return tuple(
        jnp.stack(tuple(getattr(batch, name) for batch in padded), axis=0)
        for name in _BATCH_FIELDS
    )


def make_bcv2_bucketed_jitted_train_block(
    optimizer: Any,
    *,
    block_size: int = 8,
    chunk_size: int = 32,
    buckets: Iterable[int] = DEFAULT_BCV2_TIME_BUCKETS,
    donate_buffers: bool = False,
) -> Callable[[BCV2Model, Any, Sequence[BCV2SequenceBatch]], BCV2JittedBlockResult]:
    """Build an opt-in sequential multi-update JIT candidate.

    Exactly ``block_size`` batches are consumed in order inside one compiled
    ``lax.scan``.  The optimizer state and model are carried from one update
    to the next, so a caller can write a recovery snapshot after every block.
    All batches in a block are padded to one deterministic time bucket and
    must otherwise have matching shapes.  A short final block should use the
    reference or single-update candidate; accepting it here would create a
    second executable for every possible remainder.
    """

    if type(block_size) is not int or block_size < 2:
        raise ValueError("invalid_bcv2_jit_block_size")
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("invalid_bcv2_jit_chunk_size")
    if type(donate_buffers) is not bool:
        raise TypeError("invalid_bcv2_jit_donate_buffers")
    if not hasattr(optimizer, "update") or not callable(optimizer.update):
        raise TypeError("invalid_bcv2_jit_optimizer")
    normalized_buckets = tuple(buckets)
    select_bcv2_time_bucket(1, normalized_buckets)
    compiled_by_bucket: dict[int, Callable[..., Any]] = {}
    jit_kwargs = {"donate": "all-except-first"} if donate_buffers else {}

    def build_compiled() -> Callable[..., Any]:
        @eqx.filter_jit(**jit_kwargs)
        def compiled(
            model: BCV2Model,
            optimizer_state: Any,
            *stacked_arrays: Any,
        ) -> tuple[Any, ...]:
            def scan_step(
                carry: tuple[BCV2Model, Any],
                arrays: tuple[Any, ...],
            ) -> tuple[tuple[BCV2Model, Any], tuple[Any, ...]]:
                current_model, current_optimizer_state = carry
                batch = _unchecked_batch(arrays)

                def objective(value: BCV2Model) -> Any:
                    return bcv2_loss(
                        value, batch, chunk_size=chunk_size
                    ).total

                before, gradients = eqx.filter_value_and_grad(objective)(
                    current_model
                )
                gradients_finite = jnp.logical_and(
                    jnp.isfinite(before),
                    _finite_tree(eqx.filter(gradients, eqx.is_array)),
                )
                updates, next_optimizer_state = optimizer.update(
                    gradients,
                    current_optimizer_state,
                    eqx.filter(current_model, eqx.is_array),
                )
                updates_finite = _finite_tree(
                    eqx.filter(updates, eqx.is_array)
                )
                next_model = eqx.apply_updates(current_model, updates)
                parameters_finite = _finite_tree(
                    eqx.filter(next_model, eqx.is_array)
                )
                optimizer_state_finite = _finite_array_tree(
                    next_optimizer_state
                )
                losses = bcv2_loss(
                    next_model, batch, chunk_size=chunk_size
                )
                loss_values = _loss_values(losses)
                losses_finite = jnp.all(
                    jnp.stack(
                        [
                            jnp.isfinite(before),
                            *map(jnp.isfinite, loss_values),
                        ]
                    )
                )
                return (
                    (next_model, next_optimizer_state),
                    (
                        before,
                        loss_values,
                        losses_finite,
                        gradients_finite,
                        updates_finite,
                        parameters_finite,
                        optimizer_state_finite,
                    ),
                )

            return jax.lax.scan(
                scan_step,
                (model, optimizer_state),
                stacked_arrays,
            )

        return compiled

    def checked(
        model: BCV2Model,
        optimizer_state: Any,
        batches: Sequence[BCV2SequenceBatch],
    ) -> BCV2JittedBlockResult:
        try:
            rows = tuple(batches)
        except TypeError as exc:
            raise TypeError("bcv2_jitted_block_batches_required") from exc
        if len(rows) != block_size:
            raise ValueError("bcv2_jitted_block_size_mismatch")
        if not isinstance(model, BCV2Model):
            raise TypeError("bcv2_jitted_block_model_required")
        if not bool(_finite_array_tree(optimizer_state)):
            raise BCV2TrainingError("non_finite_bcv2_optimizer_state")
        for batch in rows:
            if not isinstance(batch, BCV2SequenceBatch):
                raise TypeError("bcv2_jitted_block_batch_required")
            _validate_forward_model(model, batch)
        target_time_steps = select_bcv2_time_bucket(
            max(batch.time_steps for batch in rows), normalized_buckets
        )
        stacked = _stack_bcv2_block_batches(
            rows, target_time_steps=target_time_steps
        )
        if donate_buffers:
            # The stacked arrays are already fresh copies, but the caller's
            # optimizer state would be donated and invalidated.
            optimizer_state = _copy_donatable_state(optimizer_state)
        compiled = compiled_by_bucket.get(target_time_steps)
        if compiled is None:
            compiled = build_compiled()
            compiled_by_bucket[target_time_steps] = compiled
        result = compiled(model, optimizer_state, *stacked)
        _block(result)
        (next_model, next_optimizer_state), diagnostics = result
        (
            _before_values,
            loss_values,
            losses_finite,
            gradients_finite,
            updates_finite,
            parameters_finite,
            optimizer_state_finite,
        ) = diagnostics
        if not bool(jnp.all(jnp.isfinite(_before_values))):
            raise BCV2TrainingError("non_finite_bcv2_block_pre_update_loss")
        if not bool(jnp.all(optimizer_state_finite)):
            raise BCV2TrainingError("non_finite_bcv2_block_optimizer_state")
        if not bool(jnp.all(gradients_finite)):
            raise BCV2TrainingError("non_finite_bcv2_block_gradients")
        if not bool(jnp.all(updates_finite)):
            raise BCV2TrainingError("non_finite_bcv2_block_updates")
        if not bool(jnp.all(parameters_finite)):
            raise BCV2TrainingError("non_finite_bcv2_block_parameters")
        if not bool(jnp.all(losses_finite)):
            raise BCV2TrainingError("non_finite_bcv2_block_losses")
        losses = tuple(
            BCV2Loss(
                *(values[index] for values in loss_values)
            )
            for index in range(block_size)
        )
        return BCV2JittedBlockResult(
            model=next_model,
            optimizer_state=next_optimizer_state,
            losses=losses,
            bucket=target_time_steps,
            losses_finite=True,
            gradients_finite=True,
            updates_finite=True,
            parameters_finite=True,
            optimizer_state_finite=True,
        )

    return checked


def make_bcv2_bucketed_jitted_train_step(
    optimizer: Any,
    *,
    chunk_size: int = 32,
    buckets: Iterable[int] = DEFAULT_BCV2_TIME_BUCKETS,
    donate_buffers: bool = False,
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
                donate_buffers=donate_buffers,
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
    "BCV2JittedBlockResult",
    "DEFAULT_BCV2_TIME_BUCKETS",
    "bucket_bcv2_sequence_batch",
    "bcv2_train_step_jitted_candidate",
    "make_bcv2_bucketed_jitted_train_block",
    "make_bcv2_jitted_train_step",
    "make_bcv2_bucketed_jitted_train_step",
    "pad_bcv2_sequence_batch",
    "select_bcv2_time_bucket",
]
