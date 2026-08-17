from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from wrmbot.ml.training_v1 import (
    BCV1TrainingError,
    EpochLossNormalization,
    add_loss_sums,
    masked_loss_sums,
    normalize_epoch_loss,
    normalize_update_loss,
    supervised_source_counts,
    validate_loss_masks,
)


def _sums(values, *, step=None, loss=None, free=None):
    values = jnp.asarray(values, dtype=jnp.float32)
    shape = values.shape
    step = jnp.ones(shape) if step is None else jnp.asarray(step, dtype=jnp.float32)
    loss = jnp.ones(shape) if loss is None else jnp.asarray(loss, dtype=jnp.float32)
    free = jnp.zeros(shape) if free is None else jnp.asarray(free, dtype=jnp.float32)
    return masked_loss_sums(
        values,
        values + 10.0,
        values + 20.0,
        step_mask=step,
        loss_mask=loss,
        free_action_target=free,
    )


def test_update_is_one_perspective_and_gradients_scale_by_supervised_frames() -> None:
    normalization = EpochLossNormalization(4, 2, 2)

    def objective(parameter, frames):
        per_frame = parameter * jnp.asarray(frames, dtype=jnp.float32)
        sums = masked_loss_sums(
            per_frame,
            jnp.zeros_like(per_frame),
            jnp.zeros_like(per_frame),
            step_mask=jnp.ones_like(per_frame),
            loss_mask=jnp.ones_like(per_frame),
            free_action_target=jnp.zeros_like(per_frame),
        )
        return normalize_update_loss(sums, normalization).candidate

    short = jax.grad(objective)(jnp.asarray(1.0), jnp.asarray([2.0]))
    long = jax.grad(objective)(jnp.asarray(1.0), jnp.asarray([2.0, 2.0, 2.0]))
    assert float(long) == pytest.approx(3.0 * float(short))


def test_epoch_report_is_frame_weighted_not_perspective_weighted() -> None:
    short = _sums([1.0], free=[1])
    long = _sums([3.0, 3.0, 3.0], free=[1, 0, 0])
    report = normalize_epoch_loss(add_loss_sums([short, long]))
    assert float(report.candidate) == pytest.approx(2.5)
    assert float(report.candidate) != pytest.approx((1.0 + 3.0) / 2.0)


def test_rechunking_same_frames_preserves_epoch_loss_and_counts() -> None:
    values = jnp.arange(1, 8, dtype=jnp.float32)
    step = jnp.asarray([1, 1, 1, 1, 1, 1, 0], dtype=jnp.float32)
    loss = jnp.asarray([0, 1, 1, 1, 0, 1, 0], dtype=jnp.float32)
    free = jnp.asarray([0, 0, 1, 0, 0, 1, 0], dtype=jnp.float32)
    full = _sums(values, step=step, loss=loss, free=free)
    chunks = add_loss_sums(
        [
            _sums(values[start:stop], step=step[start:stop], loss=loss[start:stop], free=free[start:stop])
            for start, stop in ((0, 2), (2, 5), (5, 7))
        ]
    )
    left = normalize_epoch_loss(full)
    right = normalize_epoch_loss(chunks)
    for field in left.__dataclass_fields__:
        assert float(getattr(left, field)) == pytest.approx(float(getattr(right, field)))
    assert int(chunks.supervised_frames) == 4
    assert int(chunks.free_action_frames) == 2


def test_history_padding_and_partial_chunk_use_actual_loss_mask_count() -> None:
    sums = _sums(
        [100.0, 2.0, 4.0, 200.0, 300.0],
        step=[1, 1, 1, 1, 0],
        loss=[0, 1, 1, 0, 0],
        free=[0, 1, 0, 0, 0],
    )
    assert int(sums.supervised_frames) == 2
    assert int(sums.free_action_frames) == 1
    assert float(sums.candidate) == pytest.approx(6.0)
    assert float(sums.free_action) == pytest.approx(12.0)


def test_source_statistics_restore_50_30_15_5_by_supervised_frames() -> None:
    total = 20
    step = jnp.ones((total,))
    loss = jnp.ones((total,))
    masks = {
        "anti_aj_human": [0] * 16 + [1] * 3 + [0],
        "averagejoe": [1] * 10 + [0] * 10,
        "championship": [0] * 10 + [1] * 6 + [0] * 4,
        "im_srry": [0] * 19 + [1],
    }
    assert supervised_source_counts(masks, step_mask=step, loss_mask=loss) == {
        "anti_aj_human": 3,
        "averagejoe": 10,
        "championship": 6,
        "im_srry": 1,
    }


@pytest.mark.parametrize(
    "step,loss,free,reason",
    (
        ([1, 1], [0, 0], [0, 0], "empty_training_loss_mask"),
        ([1, 0], [1, 1], [0, 0], "training_loss_mask_exceeds_step_mask"),
        ([1, 1], [1, 1], [0, 1.5], "training_mask_non_binary"),
        ([1, 1], [1, 0], [0, 1], "free_action_outside_training_loss_mask"),
    ),
)
def test_invalid_or_empty_masks_fail_closed(step, loss, free, reason) -> None:
    with pytest.raises(BCV1TrainingError, match=reason):
        validate_loss_masks(step, loss, free)
