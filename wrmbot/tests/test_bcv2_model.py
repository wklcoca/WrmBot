from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from wrmbot.evaluation import BCV2ScheduledSamplingSchedule
from wrmbot.ml import (
    BCV2_ACTION_CLASSES,
    BCV2_EVENT_CLASSES,
    BCV2_G1_FEATURE_CHANNELS,
    BCV2_G1_FEATURE_NAMES,
    BCV2_MODEL_CONTRACT_SHA256,
    BCV2_MODEL_PROTOCOL,
    BCV2Model,
    BCV2ModelConfig,
    BCV2ModelError,
    BCV2SequenceBatch,
    bcv2_forward,
    bcv2_g1_feature_tensor,
    bcv2_loss,
    bcv2_model_contract,
    bcv2_parameter_sha256,
    bcv2_train_step,
    initial_bcv2_previous_action,
    load_bcv2_checkpoint,
    save_bcv2_checkpoint,
    scheduled_history_source_mask,
)
from wrmbot.ml.bcv2_g1_features import BCV2G1FeatureFrame, BCV2G1MapRules
from wrmbot.ml.bcv2_model import _masked_candidate_loss


ROOT = Path(__file__).resolve().parents[1]


def _synthetic_batch(
    *, batch_size: int = 2, time_steps: int = 4, height: int = 3, width: int = 3
) -> BCV2SequenceBatch:
    candidates = 3
    candidate_features = 16
    feature = np.zeros(
        (batch_size, time_steps, BCV2_G1_FEATURE_CHANNELS, height, width),
        dtype=np.float32,
    )
    feature[:, :, 0] = 0.25
    feature[:, :, 1] = -0.125
    feature[:, :, 2] = 0.05
    position = np.zeros(
        (batch_size, time_steps, 2, height, width), dtype=np.float32
    )
    rows = np.linspace(0.0, 1.0, height, dtype=np.float32)
    cols = np.linspace(0.0, 1.0, width, dtype=np.float32)
    position[:, :, 0] = rows[:, None]
    position[:, :, 1] = cols[None, :]
    global_features = np.zeros(
        (batch_size, time_steps, 4), dtype=np.float32
    )
    global_features[:, :, 0] = 0.2
    global_features[:, :, 1] = 0.4
    global_features[:, :, 2] = 0.6
    global_features[:, :, 3] = 0.8
    candidate = np.zeros(
        (batch_size, time_steps, candidates, candidate_features), dtype=np.float32
    )
    candidate[:, :, :, 0] = 0.1
    candidate[:, :, 1, 1] = 0.3
    candidate[:, :, 2, 2] = -0.2
    candidate_mask = np.ones((batch_size, time_steps, candidates), dtype=np.float32)
    positive_mask = np.zeros_like(candidate_mask)
    positive_mask[:, :, 0] = 1.0
    action_mask = np.ones(
        (batch_size, time_steps, BCV2_ACTION_CLASSES, height, width),
        dtype=np.float32,
    )
    action_target = np.zeros_like(action_mask)
    for batch_index in range(batch_size):
        for turn in range(time_steps):
            action_class = (batch_index + turn) % BCV2_ACTION_CLASSES
            row = (batch_index + turn) % height
            col = (2 * turn + batch_index) % width
            action_target[batch_index, turn, action_class, row, col] = 1.0
    teacher_previous = np.broadcast_to(
        np.asarray(initial_bcv2_previous_action()),
        (batch_size, time_steps, 11),
    ).copy()
    for turn in range(1, time_steps):
        teacher_previous[:, turn, 0] = 0.0
        teacher_previous[:, turn, turn % BCV2_ACTION_CLASSES] = 1.0
        teacher_previous[:, turn, 9] = turn / max(time_steps - 1, 1)
        teacher_previous[:, turn, 10] = 0.5
    return BCV2SequenceBatch(
        feature_grid=feature,
        position_grid=position,
        global_features=global_features,
        candidate_features=candidate,
        candidate_mask=candidate_mask,
        positive_mask=positive_mask,
        action_mask=action_mask,
        action_target=action_target,
        teacher_previous_action=teacher_previous,
        history_source=np.zeros((batch_size, time_steps), dtype=np.float32),
        step_mask=np.ones((batch_size, time_steps), dtype=np.float32),
        loss_mask=np.ones((batch_size, time_steps), dtype=np.float32),
        episode_start=np.pad(
            np.ones((batch_size, 1), dtype=np.float32),
            ((0, 0), (0, time_steps - 1)),
        ),
        value_target=np.full((batch_size, time_steps), 0.5, dtype=np.float32),
        value_mask=np.ones((batch_size, time_steps), dtype=np.float32),
        event_target=np.zeros(
            (batch_size, time_steps, BCV2_EVENT_CLASSES), dtype=np.float32
        ),
        event_mask=np.ones(
            (batch_size, time_steps, BCV2_EVENT_CLASSES), dtype=np.float32
        ),
        home_risk_target=np.zeros((batch_size, time_steps), dtype=np.float32),
        home_risk_mask=np.ones((batch_size, time_steps), dtype=np.float32),
    )


def _model() -> BCV2Model:
    return BCV2Model(hidden=8, candidate_features=16, key=jax.random.PRNGKey(7))


def test_bcv2_model_contract_and_g1_tensor_are_bound() -> None:
    contract = bcv2_model_contract()
    assert contract["protocol"] == BCV2_MODEL_PROTOCOL
    assert contract["input"]["feature_channels"] == BCV2_G1_FEATURE_CHANNELS
    encoded = json.dumps(
        contract, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    ).encode("ascii")
    assert hashlib.sha256(encoded).hexdigest() == BCV2_MODEL_CONTRACT_SHA256

    rules = BCV2G1MapRules()
    values = tuple(
        tuple(tuple(0.1 for _ in range(2)) for _ in range(2))
        for _ in range(BCV2_G1_FEATURE_CHANNELS)
    )
    frame = BCV2G1FeatureFrame(
        turn=0,
        player_id=0,
        channel_names=BCV2_G1_FEATURE_NAMES,
        values=values,
        map_rules_sha256=rules.sha256,
    )
    tensor = bcv2_g1_feature_tensor(frame)
    assert tensor.shape == (BCV2_G1_FEATURE_CHANNELS, 2, 2)
    assert bool(jnp.all(jnp.isfinite(tensor)))

    schema = json.loads(
        (ROOT / "schemas" / "bcv2-model-training-v1.json").read_text()
    )
    assert schema["properties"]["protocol"]["const"] == BCV2_MODEL_PROTOCOL


def test_forward_shapes_history_schedule_and_finiteness() -> None:
    batch = _synthetic_batch()
    model = _model()
    output = bcv2_forward(model, batch, chunk_size=2)
    assert output.candidate_logits.shape == (2, 4, 3)
    assert output.action_logits.shape == (2, 4, 9, 3, 3)
    assert output.value.shape == (2, 4)
    assert output.event_logits.shape == (2, 4, 3)
    assert output.home_risk_logits.shape == (2, 4)
    assert output.hidden.shape == (2, 8)
    for value in (
        output.candidate_logits,
        output.action_logits,
        output.value,
        output.event_logits,
        output.home_risk_logits,
        output.hidden,
    ):
        assert bool(jnp.all(jnp.isfinite(value)))

    schedule = BCV2ScheduledSamplingSchedule(
        warmup_steps=0, ramp_steps=0, max_model_probability=1.0, seed=19
    )
    source = scheduled_history_source_mask(
        schedule, optimizer_step=3, batch_size=2, time_steps=4
    )
    assert source.shape == (2, 4)
    assert bool(jnp.all(source[:, 0] == 0.0))
    assert bool(jnp.all(source[:, 1:] == 1.0))
    assert jnp.array_equal(
        source,
        scheduled_history_source_mask(
            schedule, optimizer_step=3, batch_size=2, time_steps=4
        ),
    )
    model_history = replace(batch, history_source=source)
    model_output = bcv2_forward(model, model_history, chunk_size=2)
    assert bool(jnp.all(jnp.isfinite(model_output.hidden)))

    padded = replace(
        batch,
        step_mask=batch.step_mask.at[:, -1].set(0.0),
        loss_mask=batch.loss_mask.at[:, -1].set(0.0),
    )
    padded_output = bcv2_forward(model, padded, chunk_size=2)
    assert bool(jnp.all(padded_output.candidate_logits[:, -1] == 0.0))
    assert bool(jnp.all(padded_output.action_logits[:, -1] == 0.0))
    assert bool(jnp.all(padded_output.value[:, -1] == 0.0))
    short = BCV2SequenceBatch(
        **{
            field.name: getattr(batch, field.name)[:, :-1]
            for field in __import__("dataclasses").fields(batch)
        }
    )
    short_output = bcv2_forward(model, short, chunk_size=2)
    assert bool(jnp.allclose(padded_output.hidden, short_output.hidden, atol=0.0))


def test_loss_and_one_checked_update_keep_all_heads_finite() -> None:
    batch = _synthetic_batch()
    model = _model()
    losses = bcv2_loss(model, batch, chunk_size=2)
    assert float(losses.candidate_denominator) == 8.0
    assert float(losses.action_denominator) == 8.0
    assert float(losses.event_denominator) == 24.0
    assert bool(jnp.isfinite(losses.total))
    optimizer = optax.adam(1e-3)
    result = bcv2_train_step(model, optimizer, optimizer.init(model), batch, chunk_size=2)
    assert result.losses_finite
    assert result.gradients_finite
    assert result.updates_finite
    assert result.parameters_finite
    assert float(result.losses.total) != float(losses.total)

    masked = replace(
        batch,
        event_target=jnp.ones_like(batch.event_target),
        event_mask=jnp.zeros_like(batch.event_mask),
    )
    masked_loss = bcv2_loss(model, masked, chunk_size=2)
    assert float(masked_loss.event_denominator) == 0.0
    assert float(masked_loss.event) == 0.0


def test_candidate_loss_pushes_free_action_down_for_semantic_positive() -> None:
    logits = jnp.zeros((1, 1, 3), dtype=jnp.float32)
    candidate_mask = jnp.ones_like(logits)
    supervision_mask = jnp.ones((1, 1), dtype=jnp.float32)

    def loss_for(
        value: jnp.ndarray, positive_mask: jnp.ndarray
    ) -> jnp.ndarray:
        return _masked_candidate_loss(
            value,
            candidate_mask,
            positive_mask,
            supervision_mask,
        )[0]

    semantic_only = jnp.asarray([[[1.0, 0.0, 0.0]]], dtype=jnp.float32)
    gradient = jax.grad(lambda value: loss_for(value, semantic_only))(logits)
    # At equal logits, the semantic positive receives a negative gradient and
    # every negative candidate—including FREE_ACTION—receives a positive one.
    assert float(gradient[0, 0, 0]) < 0.0
    assert float(gradient[0, 0, 1]) > 0.0
    assert float(gradient[0, 0, 2]) > 0.0

    multi_positive = jnp.asarray([[[1.0, 1.0, 0.0]]], dtype=jnp.float32)
    multi_gradient = jax.grad(
        lambda value: _masked_candidate_loss(
            value,
            candidate_mask,
            multi_positive,
            supervision_mask,
        )[0]
    )(logits)
    assert float(multi_gradient[0, 0, 0]) < 0.0
    assert float(multi_gradient[0, 0, 1]) < 0.0
    assert float(multi_gradient[0, 0, 2]) > 0.0


def test_checkpoint_roundtrip_is_byte_stable(tmp_path: Path) -> None:
    model = _model()
    path = tmp_path / "bcv2-model.eqx"
    save_bcv2_checkpoint(model, path)
    restored = load_bcv2_checkpoint(_model(), path)
    assert bcv2_parameter_sha256(restored) == bcv2_parameter_sha256(model)
    for left, right in zip(
        jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array)),
        jax.tree_util.tree_leaves(eqx.filter(restored, eqx.is_array)),
    ):
        assert np.array_equal(np.asarray(left), np.asarray(right))


def test_hidden_is_detached_at_chunk_boundary() -> None:
    batch = _synthetic_batch()
    # A zero episode_start permits an incoming hidden state, which makes the
    # detach boundary observable without introducing a future-information
    # path into the model.
    batch = replace(batch, episode_start=jnp.zeros_like(batch.episode_start))
    model = _model()
    initial = jnp.zeros((batch.batch_size, model.hidden), dtype=jnp.float32)

    def final_hidden(value: jnp.ndarray, chunk_size: int | None) -> jnp.ndarray:
        return jnp.sum(
            bcv2_forward(
                model, batch, initial_hidden=value, chunk_size=chunk_size
            ).hidden
        )

    full_gradient = jax.grad(lambda value: final_hidden(value, None))(initial)
    chunked_gradient = jax.grad(lambda value: final_hidden(value, 2))(initial)
    assert float(jnp.max(jnp.abs(full_gradient))) > 0.0
    assert float(jnp.max(jnp.abs(chunked_gradient))) == 0.0


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("feature_grid", jnp.asarray(np.nan), "non_finite_feature_grid"),
        ("history_source", None, "turn_zero_model_history_forbidden"),
        ("loss_mask", None, "loss_mask_exceeds_step_mask"),
    ),
)
def test_batch_contract_rejects_invalid_masks_and_values(
    field: str, value: object, message: str
) -> None:
    batch = _synthetic_batch()
    if field == "feature_grid":
        replacement = jnp.full_like(batch.feature_grid, jnp.nan)
    elif field == "history_source":
        replacement = batch.history_source.at[:, 0].set(1.0)
    else:
        replacement = jnp.ones_like(batch.loss_mask)
        # step_mask remains one, so this is only invalid after setting a
        # second copy of the batch's step mask to zero.
        step_replacement = batch.step_mask.at[:, 0].set(0.0)
        with pytest.raises(BCV2ModelError, match=message):
            replace(
                batch,
                step_mask=step_replacement,
                loss_mask=replacement,
            )
        return
    with pytest.raises(BCV2ModelError, match=message):
        replace(batch, **{field: replacement})


def test_batch_contract_requires_teacher_history_at_episode_boundaries() -> None:
    batch = _synthetic_batch(batch_size=1, time_steps=3)
    episode_start = batch.episode_start.at[:, 1].set(1.0)
    history_source = batch.history_source.at[:, 1].set(1.0)
    with pytest.raises(
        BCV2ModelError, match="episode_start_model_history_forbidden"
    ):
        replace(
            batch,
            episode_start=episode_start,
            history_source=history_source,
        )

    padded_start = batch.episode_start.at[:, -1].set(1.0)
    padded_step = batch.step_mask.at[:, -1].set(0.0)
    padded_loss = batch.loss_mask.at[:, -1].set(0.0)
    with pytest.raises(BCV2ModelError, match="episode_start_on_padding"):
        replace(
            batch,
            episode_start=padded_start,
            step_mask=padded_step,
            loss_mask=padded_loss,
        )


def test_batch_contract_rejects_active_frame_after_padding() -> None:
    batch = _synthetic_batch(batch_size=1, time_steps=3)
    step_mask = batch.step_mask.at[:, 1].set(0.0)
    loss_mask = batch.loss_mask.at[:, 1].set(0.0)
    with pytest.raises(BCV2ModelError, match="active_frame_after_padding"):
        replace(batch, step_mask=step_mask, loss_mask=loss_mask)


def test_model_config_rejects_contract_dimension_changes() -> None:
    with pytest.raises(BCV2ModelError, match="model_g1_channel_contract_mismatch"):
        BCV2ModelConfig(feature_channels=BCV2_G1_FEATURE_CHANNELS + 1)
