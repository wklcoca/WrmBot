"""Semantic tests for the isolated BC-v2 JIT update candidate."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

import equinox as eqx

from wrmbot.ml import (
    BCV2_ACTION_CLASSES,
    BCV2_EVENT_CLASSES,
    BCV2Model,
    BCV2SequenceBatch,
    BCV2TrainingError,
    bcv2_forward,
    bucket_bcv2_sequence_batch,
    bcv2_train_step,
    make_bcv2_bucketed_jitted_train_block,
    make_bcv2_bucketed_jitted_train_step,
    make_bcv2_jitted_train_step,
    load_bcv2_recovery,
    pad_bcv2_sequence_batch,
    select_bcv2_time_bucket,
    write_bcv2_recovery,
)


def _batch(*, time_steps: int = 4, padded_tail: int = 0) -> BCV2SequenceBatch:
    batch_size, height, width, candidates, features = 1, 3, 3, 3, 16
    feature = np.zeros(
        (batch_size, time_steps, 5, height, width), dtype=np.float32
    )
    feature[:, :, 0] = 0.2
    position = np.zeros(
        (batch_size, time_steps, 2, height, width), dtype=np.float32
    )
    position[:, :, 0] = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    position[:, :, 1] = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    global_features = np.full(
        (batch_size, time_steps, 4), 0.25, dtype=np.float32
    )
    candidate_features = np.zeros(
        (batch_size, time_steps, candidates, features), dtype=np.float32
    )
    candidate_features[:, :, 0, 0] = 0.5
    candidate_features[:, :, 1, 1] = -0.25
    candidate_mask = np.ones(
        (batch_size, time_steps, candidates), dtype=np.float32
    )
    positive_mask = np.zeros_like(candidate_mask)
    positive_mask[:, :, 0] = 1.0
    action_mask = np.ones(
        (batch_size, time_steps, BCV2_ACTION_CLASSES, height, width),
        dtype=np.float32,
    )
    action_target = np.zeros_like(action_mask)
    for turn in range(time_steps - padded_tail):
        action_target[0, turn, turn % BCV2_ACTION_CLASSES, turn % height, 0] = 1.0
    step_mask = np.ones((batch_size, time_steps), dtype=np.float32)
    if padded_tail:
        step_mask[:, -padded_tail:] = 0.0
        candidate_mask[:, -padded_tail:] = 0.0
        positive_mask[:, -padded_tail:] = 0.0
        action_mask[:, -padded_tail:] = 0.0
    previous = np.zeros((batch_size, time_steps, 11), dtype=np.float32)
    previous[:, :, 0] = 1.0
    return BCV2SequenceBatch(
        feature_grid=feature,
        position_grid=position,
        global_features=global_features,
        candidate_features=candidate_features,
        candidate_mask=candidate_mask,
        positive_mask=positive_mask,
        action_mask=action_mask,
        action_target=action_target,
        teacher_previous_action=previous,
        history_source=np.zeros_like(step_mask),
        step_mask=step_mask,
        loss_mask=step_mask,
        episode_start=np.pad(
            np.ones((batch_size, 1), dtype=np.float32),
            ((0, 0), (0, time_steps - 1)),
        ),
        value_target=np.full((batch_size, time_steps), 0.5, dtype=np.float32),
        value_mask=step_mask,
        event_target=np.zeros(
            (batch_size, time_steps, BCV2_EVENT_CLASSES), dtype=np.float32
        ),
        event_mask=np.ones(
            (batch_size, time_steps, BCV2_EVENT_CLASSES), dtype=np.float32
        ),
        home_risk_target=np.zeros((batch_size, time_steps), dtype=np.float32),
        home_risk_mask=step_mask,
    )


def _max_tree_difference(left: object, right: object) -> float:
    left_leaves = jax.tree_util.tree_leaves(eqx.filter(left, eqx.is_array))
    right_leaves = jax.tree_util.tree_leaves(eqx.filter(right, eqx.is_array))
    assert len(left_leaves) == len(right_leaves)
    return max(
        (
            float(jnp.max(jnp.abs(left_value - right_value)))
            for left_value, right_value in zip(left_leaves, right_leaves)
        ),
        default=0.0,
    )


def _model_and_state() -> tuple[BCV2Model, object, object]:
    model = BCV2Model(hidden=8, candidate_features=16, key=jax.random.PRNGKey(7))
    optimizer = optax.adam(1e-3)
    return model, optimizer, optimizer.init(model)


def _nan_state_optimizer() -> optax.GradientTransformation:
    base = optax.adam(1e-3)

    def init_fn(params):
        return base.init(params)

    def update_fn(updates, state, params=None, **extra_args):
        next_updates, next_state = base.update(
            updates, state, params, **extra_args
        )

        def poison(value):
            array = jnp.asarray(value)
            if jnp.issubdtype(array.dtype, jnp.floating):
                return jnp.full_like(array, jnp.nan)
            return value

        return next_updates, jax.tree_util.tree_map(poison, next_state)

    return optax.GradientTransformation(init_fn, update_fn)


def _empty_recovery_accumulator() -> dict[str, float | int]:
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


def _add_recovery_loss(
    accumulator: dict[str, float | int], loss: object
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
        accumulator[name] = float(accumulator[name]) + float(
            getattr(loss, name)
        )
    accumulator["optimizer_updates"] = int(accumulator["optimizer_updates"]) + 1


def test_jitted_candidate_matches_reference_step() -> None:
    batch = _batch()
    model, optimizer, state = _model_and_state()
    reference = bcv2_train_step(model, optimizer, state, batch, chunk_size=2)
    candidate_step = make_bcv2_jitted_train_step(optimizer, chunk_size=2)
    candidate = candidate_step(model, state, batch)

    assert candidate.losses_finite
    assert candidate.gradients_finite
    assert candidate.updates_finite
    assert candidate.parameters_finite
    assert candidate.optimizer_state_finite
    for field in (
        "total",
        "candidate",
        "action",
        "value",
        "event",
        "home_risk",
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
        np.testing.assert_allclose(
            np.asarray(getattr(candidate.losses, field)),
            np.asarray(getattr(reference.losses, field)),
            rtol=1e-5,
            atol=1e-5,
        )
    # The compiled and reference reductions may differ by a few float32 ulps
    # on ROCm; this is a semantic candidate, not a byte-identical replacement.
    assert _max_tree_difference(candidate.model, reference.model) <= 1e-3
    assert _max_tree_difference(candidate.optimizer_state, reference.optimizer_state) <= 1e-5


def test_jitted_callable_is_deterministic_after_compilation() -> None:
    batch = _batch(padded_tail=1)
    model, optimizer, state = _model_and_state()
    candidate_step = make_bcv2_jitted_train_step(optimizer, chunk_size=2)
    left = candidate_step(model, state, batch)
    right = candidate_step(model, state, batch)
    assert _max_tree_difference(left.model, right.model) == 0.0
    assert _max_tree_difference(left.optimizer_state, right.optimizer_state) == 0.0
    assert float(left.losses.total) == float(right.losses.total)


def test_donated_jitted_candidate_allows_cached_batch_reuse() -> None:
    """Donation must not invalidate a caller-owned cached synthetic batch."""

    batch = _batch()
    model, optimizer, state = _model_and_state()
    candidate_step = make_bcv2_jitted_train_step(
        optimizer,
        chunk_size=2,
        donate_buffers=True,
    )

    first = candidate_step(model, state, batch)
    second = candidate_step(first.model, first.optimizer_state, batch)

    assert first.losses_finite and second.losses_finite
    assert first.optimizer_state_finite and second.optimizer_state_finite
    assert np.isfinite(float(second.losses.total))


def test_donated_jitted_candidate_allows_optimizer_state_reuse() -> None:
    """Donation must not invalidate a caller-owned optimizer-state tree.

    The compiled core donates every argument except the model, so without a
    defensive copy the caller's original optimizer-state buffers would be
    freed on device backends.  Reusing the original state must reproduce the
    reference update exactly.
    """

    batch = _batch()
    model, optimizer, state = _model_and_state()
    candidate_step = make_bcv2_jitted_train_step(
        optimizer,
        chunk_size=2,
        donate_buffers=True,
    )

    donated = candidate_step(model, state, batch)
    reference = bcv2_train_step(model, optimizer, state, batch, chunk_size=2)
    reused = candidate_step(model, state, batch)

    assert _max_tree_difference(donated.model, reference.model) <= 2e-3
    assert _max_tree_difference(reused.model, reference.model) <= 2e-3
    assert _max_tree_difference(
        donated.optimizer_state, reference.optimizer_state
    ) <= 1e-8
    assert _max_tree_difference(
        reused.optimizer_state, reference.optimizer_state
    ) <= 1e-8


def test_donated_block_candidate_allows_optimizer_state_reuse() -> None:
    """The block candidate must also copy its donatable optimizer state."""

    model, optimizer, state = _model_and_state()
    block = make_bcv2_bucketed_jitted_train_block(
        optimizer,
        block_size=2,
        chunk_size=2,
        donate_buffers=True,
    )

    donated = block(model, state, (_batch(), _batch()))
    reference_model = model
    reference_state = state
    for _ in range(2):
        updated = bcv2_train_step(
            reference_model, optimizer, reference_state, _batch(), chunk_size=2
        )
        reference_model = updated.model
        reference_state = updated.optimizer_state
    reused = block(model, state, (_batch(), _batch()))

    assert donated.losses_finite and reused.losses_finite
    assert _max_tree_difference(donated.model, reference_model) <= 2e-3
    assert _max_tree_difference(reused.model, reference_model) <= 2e-3


def test_jitted_update_boundary_recovery_matches_uninterrupted(tmp_path) -> None:
    """A restarted JIT callable must preserve model, optimizer, and sums."""

    batches = tuple(_batch() for _ in range(8))
    initial_model, optimizer, initial_state = _model_and_state()

    control_step = make_bcv2_jitted_train_step(optimizer, chunk_size=2)
    control_model, control_state = initial_model, initial_state
    control_accumulator = _empty_recovery_accumulator()
    for batch in batches:
        result = control_step(control_model, control_state, batch)
        control_model, control_state = result.model, result.optimizer_state
        _add_recovery_loss(control_accumulator, result.losses)

    interrupted_step = make_bcv2_jitted_train_step(optimizer, chunk_size=2)
    interrupted_model, interrupted_state = initial_model, initial_state
    interrupted_accumulator = _empty_recovery_accumulator()
    for batch in batches[:4]:
        result = interrupted_step(interrupted_model, interrupted_state, batch)
        interrupted_model, interrupted_state = result.model, result.optimizer_state
        _add_recovery_loss(interrupted_accumulator, result.losses)

    recovery_root = tmp_path / "jit-recovery"
    write_bcv2_recovery(
        recovery_root,
        model=interrupted_model,
        optimizer_state=interrupted_state,
        epoch=0,
        next_update=4,
        total_updates=len(batches),
        global_step=4,
        config_sha256="a" * 64,
        accumulator=interrupted_accumulator,
    )
    restored = load_bcv2_recovery(
        recovery_root,
        model_template=initial_model,
        optimizer_template=initial_state,
        expected_epoch=0,
        expected_next_update=4,
        expected_total_updates=len(batches),
        expected_global_step=4,
        expected_config_sha256="a" * 64,
    )
    assert restored.metadata["accumulator"] == interrupted_accumulator

    resumed_step = make_bcv2_jitted_train_step(optimizer, chunk_size=2)
    resumed_model, resumed_state = restored.model, restored.optimizer_state
    resumed_accumulator = dict(restored.metadata["accumulator"])
    for batch in batches[4:]:
        result = resumed_step(resumed_model, resumed_state, batch)
        resumed_model, resumed_state = result.model, result.optimizer_state
        _add_recovery_loss(resumed_accumulator, result.losses)

    tolerance = 1e-3 if jax.default_backend() == "gpu" else 1e-6
    assert _max_tree_difference(resumed_model, control_model) <= tolerance
    assert _max_tree_difference(resumed_state, control_state) <= tolerance
    for name, expected in control_accumulator.items():
        actual = resumed_accumulator[name]
        if isinstance(expected, int):
            assert actual == expected
        else:
            np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)


def test_jitted_candidate_preserves_padding_denominators() -> None:
    batch = _batch(time_steps=5, padded_tail=2)
    model, optimizer, state = _model_and_state()
    reference = bcv2_train_step(model, optimizer, state, batch, chunk_size=2)
    candidate = make_bcv2_jitted_train_step(optimizer, chunk_size=2)(
        model, state, batch
    )
    for field in (
        "candidate_denominator",
        "action_denominator",
        "value_denominator",
        "event_denominator",
        "home_risk_denominator",
    ):
        assert float(getattr(candidate.losses, field)) == float(
            getattr(reference.losses, field)
        )


def test_jitted_candidate_rejects_invalid_boundary_inputs() -> None:
    model, optimizer, state = _model_and_state()
    with pytest.raises(ValueError, match="invalid_bcv2_jit_chunk_size"):
        make_bcv2_jitted_train_step(optimizer, chunk_size=0)
    candidate_step = make_bcv2_jitted_train_step(optimizer, chunk_size=2)
    with pytest.raises(TypeError, match="bcv2_jit_batch_required"):
        candidate_step(model, state, object())  # type: ignore[arg-type]


def test_jitted_candidate_rejects_nonfinite_optimizer_state() -> None:
    model, _optimizer, _state = _model_and_state()
    optimizer = _nan_state_optimizer()
    state = optimizer.init(model)

    with pytest.raises(BCV2TrainingError, match="non_finite_bcv2_optimizer_state"):
        bcv2_train_step(model, optimizer, state, _batch(), chunk_size=2)
    candidate_step = make_bcv2_jitted_train_step(optimizer, chunk_size=2)
    with pytest.raises(BCV2TrainingError, match="non_finite_bcv2_optimizer_state"):
        candidate_step(model, state, _batch())


def test_jitted_block_rejects_nonfinite_optimizer_state() -> None:
    model, _optimizer, _state = _model_and_state()
    optimizer = _nan_state_optimizer()
    state = optimizer.init(model)
    block = make_bcv2_bucketed_jitted_train_block(
        optimizer, block_size=2, chunk_size=2, buckets=(4, 8)
    )

    with pytest.raises(BCV2TrainingError, match="non_finite_bcv2_block_optimizer_state"):
        block(model, state, (_batch(), _batch()))


def test_time_bucket_padding_preserves_effective_masks() -> None:
    batch = _batch(time_steps=5, padded_tail=2)
    assert select_bcv2_time_bucket(5, (4, 8)) == 8
    bucket, padded = bucket_bcv2_sequence_batch(batch, (4, 8))
    assert bucket == 8
    assert padded.time_steps == 8
    np.testing.assert_array_equal(
        np.asarray(padded.step_mask[:, : batch.time_steps]),
        np.asarray(batch.step_mask),
    )
    assert float(jnp.sum(padded.step_mask)) == float(jnp.sum(batch.step_mask))
    assert float(jnp.sum(padded.loss_mask)) == float(jnp.sum(batch.loss_mask))
    assert bool(jnp.all(padded.step_mask[:, batch.time_steps :] == 0.0))
    with pytest.raises(ValueError, match="invalid_bcv2_target_time_steps"):
        pad_bcv2_sequence_batch(batch, 4)
    with pytest.raises(ValueError, match="strictly increasing"):
        select_bcv2_time_bucket(3, (8, 4))


def test_bucketed_callable_reuses_one_step_per_bucket_and_matches_reference() -> None:
    model, optimizer, state = _model_and_state()
    bucketed = make_bcv2_bucketed_jitted_train_step(
        optimizer,
        chunk_size=2,
        buckets=(4, 8),
    )
    short = _batch(time_steps=3)
    long = _batch(time_steps=5, padded_tail=1)
    short_result = bucketed(model, state, short)
    long_result = bucketed(short_result.model, short_result.optimizer_state, long)
    reference_short = bcv2_train_step(model, optimizer, state, short, chunk_size=2)
    reference_long = bcv2_train_step(
        reference_short.model,
        optimizer,
        reference_short.optimizer_state,
        long,
        chunk_size=2,
    )
    assert _max_tree_difference(long_result.model, reference_long.model) <= 2e-3
    assert _max_tree_difference(
        long_result.optimizer_state, reference_long.optimizer_state
    ) <= 2e-5
    np.testing.assert_allclose(
        np.asarray(long_result.losses.total),
        np.asarray(reference_long.losses.total),
        atol=1e-5,
        rtol=1e-5,
    )


def test_time_bucket_padding_is_inert_with_model_history_feedback() -> None:
    source = _batch(time_steps=5)
    source = replace(
        source,
        history_source=jnp.asarray([[0.0, 1.0, 1.0, 1.0, 1.0]], dtype=jnp.float32),
    )
    bucket, padded = bucket_bcv2_sequence_batch(source, (8, 16))
    assert bucket == 8
    model, _optimizer, _state = _model_and_state()
    original = bcv2_forward(model, source, chunk_size=2)
    expanded = bcv2_forward(model, padded, chunk_size=2)
    for left, right in zip(
        (
            original.candidate_logits,
            original.action_logits,
            original.value,
            original.event_logits,
            original.home_risk_logits,
        ),
        (
            expanded.candidate_logits,
            expanded.action_logits,
            expanded.value,
            expanded.event_logits,
            expanded.home_risk_logits,
        ),
    ):
        np.testing.assert_allclose(
            np.asarray(left),
            np.asarray(right)[:, : source.time_steps],
            atol=1e-6,
            rtol=1e-6,
        )


def test_jitted_block_preserves_sequential_update_order_and_recovery_boundary(
    tmp_path,
) -> None:
    """A compiled block is equivalent to ordered single updates at its boundary."""

    batches = tuple(_batch(time_steps=3 + (index % 2)) for index in range(8))
    initial_model, optimizer, initial_state = _model_and_state()

    reference_model, reference_state = initial_model, initial_state
    reference_losses = []
    for batch in batches:
        step = bcv2_train_step(
            reference_model,
            optimizer,
            reference_state,
            batch,
            chunk_size=2,
        )
        reference_model, reference_state = step.model, step.optimizer_state
        reference_losses.append(step.losses)

    block = make_bcv2_bucketed_jitted_train_block(
        optimizer,
        block_size=4,
        chunk_size=2,
        buckets=(4, 8),
    )
    first = block(initial_model, initial_state, batches[:4])
    assert first.bucket == 4
    assert first.losses_finite
    assert first.gradients_finite
    assert first.updates_finite
    assert first.parameters_finite
    assert first.optimizer_state_finite

    # Exercise the actual serialized block boundary before continuing.  A
    # direct in-memory handoff would not catch missing accumulator bindings.
    accumulator = _empty_recovery_accumulator()
    for loss in first.losses:
        _add_recovery_loss(accumulator, loss)
    recovery_root = tmp_path / "block-recovery"
    write_bcv2_recovery(
        recovery_root,
        model=first.model,
        optimizer_state=first.optimizer_state,
        epoch=0,
        next_update=4,
        total_updates=8,
        global_step=4,
        config_sha256="b" * 64,
        accumulator=accumulator,
    )
    restored = load_bcv2_recovery(
        recovery_root,
        model_template=initial_model,
        optimizer_template=initial_state,
        expected_epoch=0,
        expected_next_update=4,
        expected_total_updates=8,
        expected_global_step=4,
        expected_config_sha256="b" * 64,
    )
    assert restored.metadata["accumulator"] == accumulator
    second = block(restored.model, restored.optimizer_state, batches[4:])
    assert second.bucket == 4
    # A scan changes the reduction/rounding schedule even on CPU; this is an
    # opt-in performance candidate, so keep the bound explicit rather than
    # claiming byte-identical parameters.
    tolerance = 2e-3
    assert _max_tree_difference(second.model, reference_model) <= tolerance
    assert _max_tree_difference(second.optimizer_state, reference_state) <= tolerance
    for actual, expected in zip(
        first.losses + second.losses, reference_losses, strict=True
    ):
        np.testing.assert_allclose(
            np.asarray(actual.total),
            np.asarray(expected.total),
            atol=2e-5,
            rtol=2e-5,
        )


def test_jitted_block_requires_fixed_update_count_and_reuses_bucket() -> None:
    model, optimizer, state = _model_and_state()
    block = make_bcv2_bucketed_jitted_train_block(
        optimizer,
        block_size=2,
        chunk_size=2,
        buckets=(4, 8),
    )
    with pytest.raises(ValueError, match="block_size_mismatch"):
        block(model, state, (_batch(time_steps=3),))
    first = block(model, state, (_batch(time_steps=3), _batch(time_steps=4)))
    second = block(model, state, (_batch(time_steps=3), _batch(time_steps=4)))
    assert first.bucket == second.bucket == 4
    assert _max_tree_difference(first.model, second.model) == 0.0
    assert _max_tree_difference(first.optimizer_state, second.optimizer_state) == 0.0
