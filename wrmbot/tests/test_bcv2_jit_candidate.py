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
    bcv2_forward,
    bucket_bcv2_sequence_batch,
    bcv2_train_step,
    make_bcv2_bucketed_jitted_train_step,
    make_bcv2_jitted_train_step,
    pad_bcv2_sequence_batch,
    select_bcv2_time_bucket,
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
