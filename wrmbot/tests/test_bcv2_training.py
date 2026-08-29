from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from wrmbot.ml import (
    BCV2_ACTION_CLASSES,
    BCV2_EVENT_CLASSES,
    BCV2SyntheticTrainingConfig,
    BCV2SequenceBatch,
    BCV2TrainingError,
    BCV2RecoveryError,
    BCV2Model,
    bcv2_forward,
    bcv2_parameter_sha256,
    probe_bcv2_optimizer_learning_rate,
    run_bcv2_synthetic_training,
    load_bcv2_recovery,
    write_bcv2_recovery,
)
from wrmbot.evaluation import BCV2ScheduledSamplingSchedule


ROOT = Path(__file__).resolve().parents[1]


def _batch(*, batch_size: int = 1, time_steps: int = 3) -> BCV2SequenceBatch:
    height = width = 3
    candidates = 2
    features = 16
    feature = np.zeros((batch_size, time_steps, 5, height, width), np.float32)
    feature[:, :, 0] = 0.2
    position = np.zeros((batch_size, time_steps, 2, height, width), np.float32)
    position[:, :, 0] = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    position[:, :, 1] = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    global_features = np.full((batch_size, time_steps, 4), 0.25, np.float32)
    candidate = np.zeros((batch_size, time_steps, candidates, features), np.float32)
    candidate[:, :, 0, 0] = 0.5
    candidate[:, :, 1, 1] = -0.25
    candidate_mask = np.ones((batch_size, time_steps, candidates), np.float32)
    positive_mask = np.zeros_like(candidate_mask)
    positive_mask[:, :, 0] = 1.0
    action_mask = np.ones(
        (batch_size, time_steps, BCV2_ACTION_CLASSES, height, width), np.float32
    )
    action_target = np.zeros_like(action_mask)
    for batch_index in range(batch_size):
        for turn in range(time_steps):
            action_target[
                batch_index,
                turn,
                (batch_index + turn) % BCV2_ACTION_CLASSES,
                turn % height,
                (turn + 1) % width,
            ] = 1.0
    previous = np.zeros((batch_size, time_steps, 11), np.float32)
    previous[:, :, 0] = 1.0
    step_mask = np.ones((batch_size, time_steps), np.float32)
    return BCV2SequenceBatch(
        feature_grid=feature,
        position_grid=position,
        global_features=global_features,
        candidate_features=candidate,
        candidate_mask=candidate_mask,
        positive_mask=positive_mask,
        action_mask=action_mask,
        action_target=action_target,
        teacher_previous_action=previous,
        history_source=np.zeros_like(step_mask),
        step_mask=step_mask,
        loss_mask=step_mask,
        episode_start=np.pad(
            np.ones((batch_size, 1), np.float32),
            ((0, 0), (0, time_steps - 1)),
        ),
        value_target=np.full((batch_size, time_steps), 0.5, np.float32),
        value_mask=step_mask,
        event_target=np.zeros(
            (batch_size, time_steps, BCV2_EVENT_CLASSES), np.float32
        ),
        event_mask=np.ones(
            (batch_size, time_steps, BCV2_EVENT_CLASSES), np.float32
        ),
        home_risk_target=np.zeros((batch_size, time_steps), np.float32),
        home_risk_mask=step_mask,
    )


def _run(*, epochs: int = 2):
    model = BCV2Model(hidden=8, candidate_features=16, key=jax.random.PRNGKey(11))
    optimizer = optax.adam(1e-3)
    config = BCV2SyntheticTrainingConfig(
        epochs=epochs,
        chunk_size=2,
        schedule=BCV2ScheduledSamplingSchedule(
            warmup_steps=0,
            ramp_steps=0,
            max_model_probability=1.0,
            seed=3,
        ),
    )
    return run_bcv2_synthetic_training(
        model,
        optimizer,
        optimizer.init(model),
        (_batch(), _batch()),
        (_batch(),),
        config=config,
    )


def test_synthetic_driver_runs_multiple_updates_and_reports_history_sources() -> None:
    result = _run()
    assert result.global_step == 4
    assert len(result.history) == 2
    assert result.history[-1].train.optimizer_updates == 2
    assert result.history[-1].train.history_model_frames == 4
    assert result.history[-1].train.history_teacher_frames == 2
    assert result.history[-1].validation.history_model_frames == 0
    assert result.history[-1].validation.history_teacher_frames == 3
    assert result.as_dict()["synthetic"] is True
    assert result.as_dict()["holdout_open_attempts"] == 0


def test_synthetic_driver_is_deterministic_for_same_model_and_schedule() -> None:
    left = _run()
    right = _run()
    assert bcv2_parameter_sha256(left.model) == bcv2_parameter_sha256(right.model)
    assert left.as_dict() == right.as_dict()


def test_history_source_counters_ignore_padded_frames() -> None:
    train = replace(
        _batch(),
        step_mask=jnp.asarray([[1.0, 1.0, 0.0]]),
        loss_mask=jnp.asarray([[1.0, 1.0, 0.0]]),
    )
    validation = train
    model = BCV2Model(hidden=8, candidate_features=16, key=jax.random.PRNGKey(12))
    config = BCV2SyntheticTrainingConfig(
        epochs=1,
        chunk_size=2,
        schedule=BCV2ScheduledSamplingSchedule(
            warmup_steps=0,
            ramp_steps=0,
            max_model_probability=1.0,
            seed=5,
        ),
    )
    result = run_bcv2_synthetic_training(
        model,
        optax.adam(1e-3),
        optax.adam(1e-3).init(model),
        (train,),
        (validation,),
        config=config,
    )
    epoch = result.history[0]
    assert epoch.train.history_teacher_frames == 1
    assert epoch.train.history_model_frames == 1
    assert epoch.validation.history_teacher_frames == 2
    assert epoch.validation.history_model_frames == 0


def test_mid_epoch_recovery_resumes_from_update_boundary(tmp_path) -> None:
    train = (_batch(), _batch())
    validation = (_batch(),)
    model = BCV2Model(hidden=8, candidate_features=16, key=jax.random.PRNGKey(41))
    optimizer = optax.adam(1e-3)
    config = BCV2SyntheticTrainingConfig(epochs=1, chunk_size=2)
    control = run_bcv2_synthetic_training(
        model,
        optimizer,
        optimizer.init(model),
        train,
        validation,
        config=config,
    )

    recovery_root = tmp_path / "recovery"

    class Interrupted(RuntimeError):
        pass

    def checkpoint(
        epoch,
        next_update,
        total_updates,
        global_step,
        current_model,
        current_optimizer_state,
        accumulator,
        latest_loss,
    ) -> None:
        assert (epoch, next_update, total_updates, global_step) == (0, 1, 2, 1)
        assert accumulator["optimizer_updates"] == 1
        assert latest_loss is not None
        write_bcv2_recovery(
            recovery_root,
            model=current_model,
            optimizer_state=current_optimizer_state,
            epoch=epoch,
            next_update=next_update,
            total_updates=total_updates,
            global_step=global_step,
            config_sha256=config.sha256,
            accumulator=accumulator,
        )
        raise Interrupted()

    with pytest.raises(Interrupted):
        run_bcv2_synthetic_training(
            model,
            optimizer,
            optimizer.init(model),
            train,
            validation,
            config=config,
            recovery_callback=checkpoint,
        )

    restored = load_bcv2_recovery(
        recovery_root,
        model_template=BCV2Model(
            hidden=8, candidate_features=16, key=jax.random.PRNGKey(41)
        ),
        optimizer_template=optimizer.init(model),
        expected_epoch=0,
        expected_next_update=1,
        expected_total_updates=2,
        expected_global_step=1,
        expected_config_sha256=config.sha256,
    )
    resumed = run_bcv2_synthetic_training(
        restored.model,
        optimizer,
        restored.optimizer_state,
        train,
        validation,
        config=config,
        global_step=int(restored.metadata["global_step"]),
        start_update=int(restored.metadata["next_update"]),
        initial_train_accumulator=restored.metadata["accumulator"],
    )
    assert resumed.history[-1].as_dict() == control.history[-1].as_dict()
    assert bcv2_parameter_sha256(resumed.model) == bcv2_parameter_sha256(control.model)
    for left, right in zip(
        jax.tree_util.tree_leaves(resumed.optimizer_state),
        jax.tree_util.tree_leaves(control.optimizer_state),
    ):
        assert np.allclose(np.asarray(left), np.asarray(right), atol=1e-6)


def test_synthetic_driver_rejects_incomplete_resume_accumulator() -> None:
    model = BCV2Model(hidden=8, candidate_features=16, key=jax.random.PRNGKey(42))
    optimizer = optax.adam(1e-3)
    with pytest.raises(BCV2TrainingError, match="missing_bcv2_resume_accumulator"):
        run_bcv2_synthetic_training(
            model,
            optimizer,
            optimizer.init(model),
            (_batch(),),
            (_batch(),),
            start_update=1,
            global_step=1,
        )
    with pytest.raises(BCV2TrainingError, match="bcv2_start_step_before_update"):
        run_bcv2_synthetic_training(
            model,
            optimizer,
            optimizer.init(model),
            (_batch(),),
            (_batch(),),
            start_update=1,
            global_step=0,
            initial_train_accumulator={"optimizer_updates": 1},
        )


def test_g2_targets_are_supervision_only() -> None:
    batch = _batch()
    model = BCV2Model(hidden=8, candidate_features=16, key=jax.random.PRNGKey(9))
    altered = replace(
        batch,
        value_target=jnp.ones_like(batch.value_target),
        event_target=jnp.ones_like(batch.event_target),
        home_risk_target=jnp.ones_like(batch.home_risk_target),
    )
    left = bcv2_forward(model, batch, chunk_size=2)
    right = bcv2_forward(model, altered, chunk_size=2)
    for left_value, right_value in zip(
        (left.candidate_logits, left.action_logits, left.value, left.event_logits, left.home_risk_logits),
        (right.candidate_logits, right.action_logits, right.value, right.event_logits, right.home_risk_logits),
    ):
        assert jnp.array_equal(left_value, right_value)


def test_synthetic_driver_rejects_invalid_inputs() -> None:
    model = BCV2Model(hidden=8, candidate_features=16, key=jax.random.PRNGKey(4))
    optimizer = optax.adam(1e-3)
    with pytest.raises(BCV2TrainingError, match="invalid_bcv2_train_batches"):
        run_bcv2_synthetic_training(
            model,
            optimizer,
            optimizer.init(model),
            (),
            (_batch(),),
        )
    with pytest.raises(BCV2TrainingError, match="candidate_feature_mismatch"):
        run_bcv2_synthetic_training(
            model,
            optimizer,
            optimizer.init(model),
            (_batch(),),
            (replace(_batch(), candidate_features=jnp.zeros((1, 3, 2, 15))),),
        )


def test_recovery_snapshot_roundtrip_and_bindings(tmp_path) -> None:
    model = BCV2Model(hidden=8, candidate_features=16, key=jax.random.PRNGKey(31))
    optimizer = optax.adam(1e-3)
    state = optimizer.init(model)
    destination = tmp_path / "recovery"
    accumulator = {
        "candidate_numerator": 1.5,
        "candidate_denominator": 2.0,
        "action_numerator": 1.0,
        "action_denominator": 2.0,
        "value_numerator": 0.5,
        "value_denominator": 2.0,
        "event_numerator": 0.0,
        "event_denominator": 0.0,
        "home_risk_numerator": 0.0,
        "home_risk_denominator": 0.0,
        "optimizer_updates": 2,
        "history_teacher_frames": 1,
        "history_model_frames": 1,
    }
    metadata = write_bcv2_recovery(
        destination,
        model=model,
        optimizer_state=state,
        epoch=0,
        next_update=2,
        total_updates=4,
        global_step=2,
        config_sha256="a" * 64,
        accumulator=accumulator,
    )
    loaded = load_bcv2_recovery(
        destination,
        model_template=BCV2Model(
            hidden=8, candidate_features=16, key=jax.random.PRNGKey(31)
        ),
        optimizer_template=optimizer.init(model),
        expected_epoch=0,
        expected_next_update=2,
        expected_total_updates=4,
        expected_global_step=2,
        expected_config_sha256="a" * 64,
    )
    assert metadata == loaded.metadata
    assert bcv2_parameter_sha256(loaded.model) == bcv2_parameter_sha256(model)
    assert loaded.metadata["asset_boundary"]["holdout_open_attempts"] == 0


def test_recovery_rejects_nonfinite_optimizer_state(tmp_path) -> None:
    model = BCV2Model(hidden=8, candidate_features=16, key=jax.random.PRNGKey(34))
    optimizer = optax.adam(1e-3)
    state = optimizer.init(model)

    def poison(value):
        array = np.asarray(value)
        if np.issubdtype(array.dtype, np.floating):
            return jnp.full_like(value, jnp.nan)
        return value

    poisoned_state = jax.tree_util.tree_map(poison, state)
    with pytest.raises(BCV2RecoveryError, match="non_finite_bcv2_recovery_state"):
        write_bcv2_recovery(
            tmp_path / "nonfinite",
            model=model,
            optimizer_state=poisoned_state,
            epoch=0,
            next_update=0,
            total_updates=1,
            global_step=0,
            config_sha256="d" * 64,
            accumulator={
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
            },
        )


def test_recovery_rejects_incomplete_accumulator(tmp_path) -> None:
    model = BCV2Model(hidden=8, candidate_features=16, key=jax.random.PRNGKey(33))
    optimizer = optax.adam(1e-3)
    with pytest.raises(BCV2RecoveryError, match="invalid_bcv2_recovery_accumulator"):
        write_bcv2_recovery(
            tmp_path / "incomplete",
            model=model,
            optimizer_state=optimizer.init(model),
            epoch=0,
            next_update=1,
            total_updates=2,
            global_step=1,
            config_sha256="c" * 64,
            accumulator={},
        )


def test_recovery_snapshot_fails_closed_on_tamper_or_extra_file(tmp_path) -> None:
    model = BCV2Model(hidden=8, candidate_features=16, key=jax.random.PRNGKey(32))
    optimizer = optax.adam(1e-3)
    state = optimizer.init(model)
    destination = tmp_path / "recovery"
    write_bcv2_recovery(
        destination,
        model=model,
        optimizer_state=state,
        epoch=0,
        next_update=0,
        total_updates=1,
        global_step=0,
        config_sha256="b" * 64,
        accumulator={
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
        },
    )
    (destination / "extra.txt").write_text("no", encoding="utf-8")
    with pytest.raises(BCV2RecoveryError, match="directory_contents_mismatch"):
        load_bcv2_recovery(
            destination,
            model_template=model,
            optimizer_template=state,
        )
    (destination / "extra.txt").unlink()
    with (destination / "model.eqx").open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(BCV2RecoveryError, match="model_hash_mismatch"):
        load_bcv2_recovery(
            destination,
            model_template=model,
            optimizer_template=state,
        )


def test_recovery_schema_is_valid_json_and_versioned() -> None:
    schema = json.loads(
        (ROOT / "schemas" / "bcv2-synthetic-recovery-v1.json").read_text()
    )
    assert schema["properties"]["schema"]["const"] == "bcv2-synthetic-recovery-v1"
    assert schema["properties"]["version"]["const"] == 1


def test_learning_rate_probe_measures_constant_rate_optimizers() -> None:
    # Invariant: for constant-lr optax families the measured first-step
    # magnitude equals the declared learning rate, so an opt-in probe can
    # bind the external optimizer to the config value.
    cases = [
        (optax.adam(rate), rate) for rate in (1e-3, 2.5e-4)
    ] + [
        (optax.adamw(rate), rate) for rate in (1e-3,)
    ] + [
        (optax.sgd(rate), rate) for rate in (1e-2,)
    ] + [
        (optax.sgd(1e-3, momentum=0.9), 1e-3),
    ]
    for optimizer, rate in cases:
        measured = probe_bcv2_optimizer_learning_rate(optimizer, rate)
        assert abs(measured - rate) <= 0.05 * rate


def test_learning_rate_probe_fails_closed_on_mismatch_or_passthrough() -> None:
    with pytest.raises(BCV2TrainingError, match="learning_rate_mismatch"):
        probe_bcv2_optimizer_learning_rate(optax.adam(0.5), 1e-3)
    with pytest.raises(BCV2TrainingError, match="learning_rate_mismatch"):
        probe_bcv2_optimizer_learning_rate(optax.identity(), 1e-3)
    with pytest.raises(BCV2TrainingError, match="invalid_bcv2_probe_learning_rate"):
        probe_bcv2_optimizer_learning_rate(optax.adam(1e-3), 0.0)


def test_driver_verify_learning_rate_binds_external_optimizer() -> None:
    # Invariant: config.learning_rate is only provenance unless the caller
    # opts into the probe; with the probe enabled a mismatched optimizer is
    # rejected before any update runs.
    model = BCV2Model(hidden=8, candidate_features=16, key=jax.random.PRNGKey(11))
    config = BCV2SyntheticTrainingConfig(
        epochs=1,
        chunk_size=2,
        schedule=BCV2ScheduledSamplingSchedule(
            warmup_steps=0,
            ramp_steps=0,
            max_model_probability=0.0,
            seed=3,
        ),
    )
    mismatched = optax.adam(0.5)
    with pytest.raises(BCV2TrainingError, match="learning_rate_mismatch"):
        run_bcv2_synthetic_training(
            model,
            mismatched,
            mismatched.init(model),
            (_batch(),),
            (_batch(),),
            config=config,
            verify_learning_rate=True,
        )
    # Default stays backward compatible: no probe, no rejection.
    result = run_bcv2_synthetic_training(
        model,
        mismatched,
        mismatched.init(model),
        (_batch(),),
        (_batch(),),
        config=config,
    )
    assert result.global_step == 1
