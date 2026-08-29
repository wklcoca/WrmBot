from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from wrmbot.ml import (
    BCV1Model,
    BCV1TrainingConfig,
    BCV1TrainingError,
    GenerationError,
    initialize_run,
    resume_generation,
    count_epoch_normalization,
    evaluate_bcv1_validation,
    make_bcv1_optimizer,
    run_bcv1_epoch,
    train_bcv1_sequence,
    write_bcv1_generation,
    write_mid_epoch_recovery,
    load_mid_epoch_recovery,
    LossSums,
)
from wrmbot.ml.sequence import canonical_json_bytes


ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = ROOT / "wrmbot" / "tools" / "train_bc_v1.py"
SPEC = importlib.util.spec_from_file_location("train_bc_v1_tool", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)


def _files(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_config_round_trip_is_exact_and_fingerprinted() -> None:
    config = BCV1TrainingConfig()
    assert BCV1TrainingConfig.from_dict(config.to_dict()) == config
    assert len(config.fingerprint) == 64


def test_run_manifest_binds_candidate_runtime_contract() -> None:
    manifest = TOOL._run_manifest(ROOT)
    assert manifest["candidate_runtime_contract"] == (
        "candidate-runtime-contract-v1"
    )
    assert len(manifest["candidate_runtime_contract_sha256"]) == 64
    mismatched = dict(manifest, candidate_runtime_contract_sha256="0" * 64)
    from wrmbot.ml import resume_bcv1_training

    with pytest.raises(
        ValueError, match="candidate_runtime_contract_mismatch"
    ):
        resume_bcv1_training("unused", mismatched, BCV1TrainingConfig())


def test_formal_epoch_window_cannot_enter_epoch_one() -> None:
    assert list(TOOL._authorized_formal_epochs(0, 1)) == [0]
    assert list(TOOL._authorized_formal_epochs(1, 1)) == [1]
    with pytest.raises(BCV1TrainingError, match="formal_epoch_override_forbidden"):
        TOOL._authorized_formal_epochs(0, 2)
    with pytest.raises(BCV1TrainingError, match="formal_epoch_not_authorized"):
        TOOL._authorized_formal_epochs(2, 1)


def _formal_continuation_fixture(tmp_path: Path) -> tuple[Path, dict, dict]:
    """Create a tiny formal-shaped epoch-0 run without opening data shards."""

    digest = sha256(b"formal-continuation-fixture").hexdigest()
    synthetic_dataset = sha256(b"bcv1-c1-synthetic-dataset\n").hexdigest()
    provenance = {
        "b2_generation": "plan-generation-fixture",
        "b2_generation_index_sha256": digest,
        "b2_generation_tree_sha256": digest,
        "dataset_lock_sha256": synthetic_dataset,
        "frame_audit_sha256": digest,
        "labels_manifest_sha256": digest,
        "public_commit": "1" * 40,
        "sampling_protocol": TOOL.BCV1_SEQUENCE_SAMPLING_V2.protocol_id,
        "sampling_protocol_sha256": TOOL.BCV1_SEQUENCE_SAMPLING_V2.fingerprint,
        "train_plan_sha256": digest,
        "trainer_code_fingerprint": TOOL.training_code_fingerprint(ROOT),
        "validation_plan_sha256": digest,
        "private_commit": "2" * 40,
        "opening_generation": "opening-generation-fixture",
        "opening_generation_index_sha256": digest,
        "opening_generation_manifest_sha256": digest,
        "opening_generation_run_manifest_sha256": digest,
        "opening_selection_sha256": digest,
        "contract_attestation_sha256": digest,
        "inventory_cache_sha256": digest,
    }
    current = TOOL.build_training_run_manifest(
        config=BCV1TrainingConfig(), provenance=provenance,
        formal=True, synthetic=False,
    )
    source = json.loads(json.dumps(current))
    source["config"]["checkpoint"] = {
        "atomic_generation": True,
        "frequency_epochs": 1,
        "latest_and_best_single_atomic_index": True,
        "mid_epoch": False,
        "resume_boundary": "next_epoch_only",
        "resume_requires_exact_provenance": True,
        "retain_all_generations": True,
    }
    source.pop("training_config_fingerprint", None)
    source["training_config_fingerprint"] = sha256(
        canonical_json_bytes(source)
    ).hexdigest()
    root = tmp_path / "source"
    initialize_run(root, source, resume=False)
    train_batches, _validation_batches = TOOL.synthetic_batches()
    plan = TOOL._synthetic_plan(0, train_batches)
    plan_sha = sha256(plan).hexdigest()
    model = BCV1Model(hidden=32, key=jax.random.PRNGKey(0))
    optimizer_state = make_bcv1_optimizer(BCV1TrainingConfig()).init(model)
    binding = {
        "candidate_runtime_contract": source["candidate_runtime_contract"],
        "candidate_runtime_contract_sha256": source["candidate_runtime_contract_sha256"],
        "dataset_lock_sha256": source["dataset_lock_sha256"],
        "opening_generation": source["opening_generation"],
        "opening_generation_index_sha256": source["opening_generation_index_sha256"],
        "opening_generation_manifest_sha256": source["opening_generation_manifest_sha256"],
        "sampling_protocol": source["sampling_protocol"],
        "sampling_protocol_sha256": source["sampling_protocol_sha256"],
        "train_plan_sha256": plan_sha,
    }
    state = {
        "best_epoch": 0,
        "best_validation_loss": 1.0,
        "epoch": 0,
        "epochs_without_improvement": 0,
        "finite_checks": {
            "gradients": True, "inputs": True, "losses": True,
            "optimizer": True, "parameters": True, "validation": True,
        },
        "generation_binding": binding,
        "global_step": 1_065,
        "history": [],
        "next_epoch": 1,
        "optimizer_step": 1_065,
        "run_manifest_sha256": sha256(
            (root / "run-manifest.json").read_bytes()
        ).hexdigest(),
        "schema": 2,
        "sequence_plan_sha256": plan_sha,
        "trainer_code_fingerprint": source["trainer_code_fingerprint"],
        "training_config_fingerprint": source["training_config_fingerprint"],
    }
    TOOL.write_bcv1_generation(
        root, epoch=0, model=model, optimizer_state=optimizer_state,
        state=state, sequence_plan_bytes=plan, is_best=True,
    )
    return root, current, source


def test_strict_initial_generation_migration_binds_source_and_rejects_tamper(
    tmp_path: Path,
) -> None:
    source_root, current, source = _formal_continuation_fixture(tmp_path)
    loaded = TOOL._load_initial_generation(
        source_root, expected_run_manifest=current,
        config=BCV1TrainingConfig(),
    )
    assert loaded[2].state["epoch"] == 0
    assert loaded[2].state["next_epoch"] == 1
    assert loaded[2].state["global_step"] == 1_065
    assert loaded[4]["schema"] == "bcv1-epoch-continuation-v1"
    assert loaded[4]["source_run_manifest_sha256"] == sha256(
        (source_root / "run-manifest.json").read_bytes()
    ).hexdigest()

    new_root = tmp_path / "continuation"
    continuation_manifest = TOOL._attach_initial_generation_binding(
        current, loaded[4]
    )
    initialize_run(new_root, continuation_manifest, resume=False)
    TOOL._bootstrap_initial_generation(
        new_root,
        source_generation=loaded[2],
        model=loaded[0],
        optimizer_state=loaded[1],
        run_manifest=continuation_manifest,
    )
    latest, best = resume_generation(new_root, continuation_manifest)
    assert latest is not None and best is not None
    assert latest.state["epoch"] == 0
    assert latest.name == best.name

    model_path = loaded[2].root / "model.eqx"
    model_bytes = bytearray(model_path.read_bytes())
    model_bytes[-1] ^= 1
    model_path.write_bytes(model_bytes)
    with pytest.raises(BCV1TrainingError, match="initial_generation_invalid"):
        TOOL._load_initial_generation(
            source_root, expected_run_manifest=current,
            config=BCV1TrainingConfig(),
        )


def test_initial_generation_binding_changes_manifest_fingerprint() -> None:
    manifest = TOOL._run_manifest(ROOT)
    binding = {
        "schema": "bcv1-epoch-continuation-v1",
        "source_generation": "generation-0000-fixture",
        "source_global_step": 1_065,
    }
    attached = TOOL._attach_initial_generation_binding(manifest, binding)
    assert attached["initial_generation_binding"] == binding
    assert attached["training_config_fingerprint"] != manifest[
        "training_config_fingerprint"
    ]


def test_resume_reports_candidate_contract_mismatch_before_manifest_drift(
    tmp_path: Path,
) -> None:
    manifest = TOOL._run_manifest(ROOT)
    initialize_run(tmp_path, manifest, resume=False)
    path = tmp_path / "run-manifest.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    value["candidate_runtime_contract_sha256"] = "0" * 64
    path.write_text(
        json.dumps(value, ensure_ascii=True, separators=(",", ":"), sort_keys=True)
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    with pytest.raises(
        GenerationError, match="candidate_runtime_contract_mismatch"
    ):
        initialize_run(tmp_path, manifest, resume=True)


@pytest.mark.parametrize(
    "mutator",
    (
        lambda value: value.update(extra=True),
        lambda value: value.update(seed=1),
        lambda value: value["optimizer"].update(eps=1e-7),
        lambda value: value["loss"].pop("value_weight"),
    ),
)
def test_config_missing_unknown_or_changed_value_fails_closed(mutator) -> None:
    value = BCV1TrainingConfig().to_dict()
    mutator(value)
    with pytest.raises(BCV1TrainingError):
        BCV1TrainingConfig.from_dict(value)


def test_optimizer_is_explicit_clip_then_adamw() -> None:
    config = BCV1TrainingConfig()
    model = BCV1Model(hidden=32, key=jax.random.PRNGKey(0))
    optimizer = make_bcv1_optimizer(config)
    state = optimizer.init(model)
    leaves = jax.tree_util.tree_leaves(state)
    assert leaves
    assert all(bool(jnp.all(jnp.isfinite(item))) for item in leaves)


def test_prescribed_fixture_has_exact_lengths_masks_and_counts() -> None:
    train, validation = TOOL.synthetic_batches()
    assert len(train) == 5
    assert len(validation) == 2
    assert [int(jnp.sum(item.step_mask)) for item in train] == [1, 31, 32, 33, 65]
    assert [int(jnp.sum(item.loss_mask)) for item in train] == [1, 31, 31, 17, 33]
    assert sum(int(jnp.sum(item.loss_mask)) for item in train) == 113
    assert [int(jnp.sum(item.step_mask)) for item in validation] == [32, 33]


def test_epoch_normalization_uses_fixture_global_counts() -> None:
    train, _validation = TOOL.synthetic_batches()
    normalization = count_epoch_normalization(train)
    assert normalization.supervised_frames == 113
    assert normalization.free_action_frames == 5
    assert normalization.optimizer_updates == 5
    assert normalization.supervised_per_update == pytest.approx(113 / 5)
    assert normalization.free_action_per_update == pytest.approx(1)


def test_one_complete_sequence_produces_one_optimizer_update() -> None:
    train, _validation = TOOL.synthetic_batches()
    config = BCV1TrainingConfig()
    model = BCV1Model(hidden=32, key=jax.random.PRNGKey(0))
    optimizer = make_bcv1_optimizer(config)
    state = optimizer.init(model)
    execution = run_bcv1_epoch(model, optimizer, state, train, config)
    assert execution.metrics["optimizer_steps"] == 5
    assert execution.metrics["supervised_frames"] == 113
    assert execution.metrics["free_action_frames"] == 5
    assert execution.metrics["gradient_norm_clipped_max"] <= 1.0


def test_mid_epoch_recovery_round_trip_is_bound_and_atomic(tmp_path: Path) -> None:
    config = BCV1TrainingConfig()
    model = BCV1Model(hidden=32, key=jax.random.PRNGKey(0))
    optimizer = make_bcv1_optimizer(config)
    state = optimizer.init(model)
    provenance = {"dataset_lock_sha256": "a" * 64, "candidate_runtime_contract_sha256": "b" * 64}
    run_manifest = {"schema": 1}
    (tmp_path / "run-manifest.json").write_bytes(__import__("wrmbot.ml.sequence", fromlist=["canonical_json_bytes"]).canonical_json_bytes(run_manifest))
    run_sha = __import__("hashlib").sha256((tmp_path / "run-manifest.json").read_bytes()).hexdigest()
    sums = LossSums(*(jnp.asarray(1.0) for _ in range(5)))
    checkpoint = write_mid_epoch_recovery(
        tmp_path, epoch=0, next_update=128, total_updates=256,
        sequence_plan_sha256="c" * 64, run_manifest_sha256=run_sha,
        provenance=provenance, random_state={"seed": 0}, model=model,
        optimizer_state=state, accumulator=sums,
    )
    assert checkpoint.name == "checkpoint-00000128"
    assert (tmp_path / "recovery" / "latest.json").is_file()
    restored = load_mid_epoch_recovery(
        tmp_path, model_template=model, optimizer_template=state,
        expected_epoch=0, expected_total_updates=256,
        expected_sequence_plan_sha256="c" * 64, expected_run_manifest_sha256=run_sha,
        expected_provenance=provenance,
    )
    assert restored[2]["next_update"] == 128
    assert all(float(getattr(restored[3], key)) == 1.0 for key in (
        "candidate", "free_action", "value", "supervised_frames", "free_action_frames"
    ))
    altered = dict(provenance, dataset_lock_sha256="d" * 64)
    with pytest.raises(BCV1TrainingError, match="recovery_provenance_mismatch"):
        load_mid_epoch_recovery(
            tmp_path, model_template=model, optimizer_template=state,
            expected_epoch=0, expected_total_updates=256,
            expected_sequence_plan_sha256="c" * 64, expected_run_manifest_sha256=run_sha,
            expected_provenance=altered,
        )


def test_mid_epoch_resume_matches_uninterrupted_fixture(tmp_path: Path) -> None:
    train, _ = TOOL.synthetic_batches()
    config = BCV1TrainingConfig()
    normalization = count_epoch_normalization(train)
    optimizer = make_bcv1_optimizer(config)
    initial = BCV1Model(hidden=32, key=jax.random.PRNGKey(0))
    initial_state = optimizer.init(initial)
    control = run_bcv1_epoch(initial, optimizer, initial_state, train, config, normalization=normalization)

    interrupted_root = tmp_path / "interrupted"
    interrupted_root.mkdir()
    manifest = {"schema": 1}
    (interrupted_root / "run-manifest.json").write_bytes(
        __import__("wrmbot.ml.sequence", fromlist=["canonical_json_bytes"]).canonical_json_bytes(manifest)
    )
    run_sha = __import__("hashlib").sha256((interrupted_root / "run-manifest.json").read_bytes()).hexdigest()
    provenance = {"dataset_lock_sha256": "a" * 64}
    captured = {}

    class Interrupted(RuntimeError):
        pass

    def checkpoint(update, model, state, sums, raw_norms, clipped_norms, update_norms, clip_count):
        if update == 2:
            write_mid_epoch_recovery(
                interrupted_root, epoch=0, next_update=update,
                total_updates=normalization.optimizer_updates,
                sequence_plan_sha256="c" * 64, run_manifest_sha256=run_sha,
                provenance=provenance, random_state={"seed": 0}, model=model,
                optimizer_state=state, accumulator=sums,
                raw_gradient_norms=raw_norms,
                clipped_gradient_norms=clipped_norms,
                update_norms=update_norms,
                clip_count=clip_count,
            )
            raise Interrupted()

    with pytest.raises(Interrupted):
        run_bcv1_epoch(
            initial, optimizer, initial_state, train, config,
            normalization=normalization, recovery_callback=checkpoint,
        )
    model, state, recovery_state, accumulator, _ = load_mid_epoch_recovery(
        interrupted_root, model_template=initial, optimizer_template=initial_state,
        expected_epoch=0, expected_total_updates=normalization.optimizer_updates,
        expected_sequence_plan_sha256="c" * 64, expected_run_manifest_sha256=run_sha,
        expected_provenance=provenance,
    )
    resumed = run_bcv1_epoch(
        model, optimizer, state, train, config, normalization=normalization,
        start_update=int(recovery_state["next_update"]), initial_accumulator=accumulator,
        initial_raw_norms=recovery_state["raw_gradient_norms"],
        initial_clipped_norms=recovery_state["clipped_gradient_norms"],
        initial_update_norms=recovery_state["update_norms"],
        initial_clip_count=recovery_state["clip_count"],
    )
    assert resumed.metrics == control.metrics
    for field in ("candidate", "free_action", "value", "supervised_frames", "free_action_frames"):
        assert float(getattr(resumed.loss_sums, field)) == pytest.approx(float(getattr(control.loss_sums, field)))
    for left, right in zip(
        jax.tree_util.tree_leaves(eqx.filter(resumed.model, eqx.is_array)),
        jax.tree_util.tree_leaves(eqx.filter(control.model, eqx.is_array)),
    ):
        difference = float(jnp.max(jnp.abs(left - right)))
        if jax.default_backend() == "gpu":
            # GPU reduction order can differ across separately compiled
            # interrupted/resumed programs while preserving the same
            # training trajectory. Keep a tight float32 bound instead of
            # requiring bitwise equality that ROCm cannot guarantee.
            assert difference <= 1e-4
        else:
            assert difference == 0.0


def test_epoch_progress_callback_reports_each_completed_update() -> None:
    train, _validation = TOOL.synthetic_batches()
    config = BCV1TrainingConfig()
    model = BCV1Model(hidden=32, key=jax.random.PRNGKey(0))
    optimizer = make_bcv1_optimizer(config)
    events: list[tuple[int, int, float]] = []
    run_bcv1_epoch(
        model,
        optimizer,
        optimizer.init(model),
        train,
        config,
        progress_callback=lambda update, total, loss: events.append(
            (update, total, loss)
        ),
    )
    assert [item[0] for item in events] == [1, 2, 3, 4, 5]
    assert all(item[1] == 5 and jnp.isfinite(item[2]) for item in events)


def test_progress_sidecar_is_atomic_and_observational(tmp_path: Path, capsys) -> None:
    path = tmp_path / "progress.json"
    TOOL._write_progress_sidecar(
        path,
        epoch=1,
        optimizer_update=16,
        total_updates=1_065,
        started=time.perf_counter() - 1.0,
        last_update_loss=1.25,
    )
    value = json.loads(path.read_text(encoding="utf-8"))
    assert value["epoch"] == 1
    assert value["phase"] == "train"
    assert value["optimizer_update"] == 16
    assert value["total_updates"] == 1_065
    assert value["last_update_loss"] == 1.25
    assert isinstance(value["pid"], int)
    assert value["elapsed_seconds"] >= 0
    assert "memory_bytes" in value and "timestamp" in value
    assert "update=16/1065" in capsys.readouterr().out
    assert not list(tmp_path.glob(".progress.json.tmp-*"))


def test_validation_uses_global_frame_denominators() -> None:
    _train, validation = TOOL.synthetic_batches()
    config = BCV1TrainingConfig()
    model = BCV1Model(hidden=32, key=jax.random.PRNGKey(0))
    metrics = evaluate_bcv1_validation(model, validation, config)
    assert metrics["supervised_frames"] == 65
    assert metrics["free_action_frames"] == 2
    assert all(jnp.isfinite(value) for value in metrics["loss"].values())


@pytest.mark.parametrize(
    "field,reason",
    (
        ("step_mask", "training_mask_non_binary"),
        ("loss_mask", "training_mask_non_binary"),
        ("positive_mask", "positive_target_outside_candidate_mask"),
        ("action_target", "action_target_outside_observable_mask"),
    ),
)
def test_mask_anomalies_fail_before_optimizer(field: str, reason: str) -> None:
    train, _validation = TOOL.synthetic_batches()
    batch = train[0]
    if field in ("step_mask", "loss_mask"):
        batch = replace(batch, **{field: getattr(batch, field).at[0, 0].set(0.5)})
    else:
        parent = batch.batch
        if field == "positive_mask":
            changed = parent.positive_mask.at[0, 0, :].set(1.0)
        else:
            changed = parent.action_target.at[0, 0, ...].set(0.0)
        batch = replace(batch, batch=replace(parent, **{field: changed}))
    config = BCV1TrainingConfig()
    model = BCV1Model(hidden=32, key=jax.random.PRNGKey(0))
    optimizer = make_bcv1_optimizer(config)
    normalization = count_epoch_normalization(train)
    with pytest.raises(BCV1TrainingError, match=reason):
        train_bcv1_sequence(
            model, optimizer, optimizer.init(model), batch, normalization, config
        )


def test_nonfinite_input_fails_before_gradient() -> None:
    train, _validation = TOOL.synthetic_batches()
    batch = train[0]
    parent = replace(
        batch.batch,
        global_features=batch.batch.global_features.at[0, 0, 0].set(jnp.nan),
    )
    batch = replace(batch, batch=parent)
    config = BCV1TrainingConfig()
    model = BCV1Model(hidden=32, key=jax.random.PRNGKey(0))
    optimizer = make_bcv1_optimizer(config)
    with pytest.raises(BCV1TrainingError, match="non_finite_training_input"):
        train_bcv1_sequence(
            model,
            optimizer,
            optimizer.init(model),
            batch,
            count_epoch_normalization(train),
            config,
        )


def test_nonfinite_raw_gradient_never_reaches_optimizer() -> None:
    train, _validation = TOOL.synthetic_batches()
    config = BCV1TrainingConfig()
    model = BCV1Model(hidden=32, key=jax.random.PRNGKey(0))
    model = eqx.tree_at(
        lambda value: value.value_head.weight,
        model,
        jnp.full_like(model.value_head.weight, jnp.nan),
    )

    class SpyOptimizer:
        called = False

        def update(self, gradients, state, parameters):
            self.called = True
            raise AssertionError("optimizer must not receive non-finite gradients")

    optimizer = SpyOptimizer()
    with pytest.raises(BCV1TrainingError, match="non_finite_raw_gradient_or_loss"):
        train_bcv1_sequence(
            model,
            optimizer,
            (),
            train[0],
            count_epoch_normalization(train),
            config,
        )
    assert optimizer.called is False


def test_nonfinite_optimizer_update_fails_before_parameter_commit() -> None:
    train, _validation = TOOL.synthetic_batches()
    config = BCV1TrainingConfig()
    model = BCV1Model(hidden=32, key=jax.random.PRNGKey(0))

    class BadOptimizer:
        def update(self, gradients, state, parameters):
            updates = jax.tree_util.tree_map(
                lambda value: jnp.full_like(value, jnp.nan)
                if eqx.is_array(value)
                else value,
                gradients,
            )
            return updates, (jnp.asarray(0, dtype=jnp.int32),)

    with pytest.raises(
        BCV1TrainingError, match="non_finite_optimizer_update_or_state"
    ):
        train_bcv1_sequence(
            model,
            BadOptimizer(),
            (),
            train[0],
            count_epoch_normalization(train),
            config,
        )


def test_zero_epoch_free_action_count_fails_closed() -> None:
    train, _validation = TOOL.synthetic_batches()
    without_free = tuple(
        replace(
            batch,
            batch=replace(
                batch.batch,
                free_action_target=jnp.zeros_like(batch.batch.free_action_target),
            ),
        )
        for batch in train
    )
    with pytest.raises(BCV1TrainingError, match="invalid_epoch_loss_normalization"):
        count_epoch_normalization(without_free)


def test_synthetic_smoke_double_run_is_byte_identical(tmp_path: Path) -> None:
    left = tmp_path / "left"
    right = tmp_path / "right"
    first = TOOL.run_synthetic_smoke(left, repository_root=ROOT)
    second = TOOL.run_synthetic_smoke(right, repository_root=ROOT)
    assert first == second
    assert first["global_step"] == 5
    assert first["reload_max_abs_difference"] == 0
    assert first["formal_shards_opened"] == 0
    assert first["test_or_holdout_open_attempts"] == 0
    assert _files(left) == _files(right)


def test_two_epoch_resume_matches_uninterrupted_control(tmp_path: Path) -> None:
    control = tmp_path / "control"
    resumed = tmp_path / "resumed"
    TOOL.run_synthetic_smoke(control, repository_root=ROOT, epochs=2)
    TOOL.run_synthetic_smoke(resumed, repository_root=ROOT, epochs=1)
    TOOL.run_synthetic_smoke(
        resumed, repository_root=ROOT, epochs=2, resume=True
    )
    assert _files(control) == _files(resumed)
    manifest = json.loads((control / "smoke-manifest.json").read_text())
    assert manifest["global_step"] == 10


@pytest.mark.parametrize(
    "boundary",
    ("model", "optimizer", "state", "plan", "manifest", "directory", "index"),
)
def test_schema2_generation_interrupt_is_not_silently_adopted(
    tmp_path: Path, boundary: str
) -> None:
    root = tmp_path / boundary
    run_manifest = TOOL._run_manifest(ROOT)
    initialize_run(root, run_manifest, resume=False)
    train, _validation = TOOL.synthetic_batches()
    plan = TOOL._synthetic_plan(0, train)
    plan_sha = __import__("hashlib").sha256(plan).hexdigest()
    model = BCV1Model(hidden=32, key=jax.random.PRNGKey(0))
    optimizer_state = make_bcv1_optimizer(BCV1TrainingConfig()).init(model)
    state = {
        "best_epoch": 0,
        "best_validation_loss": 1.0,
        "epoch": 0,
        "epochs_without_improvement": 0,
        "finite_checks": {},
        "generation_binding": {
            "dataset_lock_sha256": run_manifest["dataset_lock_sha256"],
            "sampling_protocol": run_manifest["sampling_protocol"],
            "sampling_protocol_sha256": run_manifest["sampling_protocol_sha256"],
            "train_plan_sha256": plan_sha,
        },
        "global_step": 5,
        "history": [],
        "next_epoch": 1,
        "optimizer_step": 5,
        "run_manifest_sha256": __import__("hashlib").sha256(
            (root / "run-manifest.json").read_bytes()
        ).hexdigest(),
        "schema": 2,
        "sequence_plan_sha256": plan_sha,
        "trainer_code_fingerprint": run_manifest["trainer_code_fingerprint"],
        "training_config_fingerprint": run_manifest["training_config_fingerprint"],
    }
    with pytest.raises(RuntimeError, match=f"generation_interrupt_after_{boundary}"):
        write_bcv1_generation(
            root,
            epoch=0,
            model=model,
            optimizer_state=optimizer_state,
            state=state,
            sequence_plan_bytes=plan,
            is_best=True,
            interrupt_after=boundary,
        )
    latest, _best = resume_generation(root, run_manifest)
    if boundary == "index":
        assert latest is not None
    else:
        assert latest is None


def test_cli_has_no_test_or_holdout_path_options() -> None:
    source = TOOL_PATH.read_text(encoding="utf-8")
    assert "--test" not in source
    assert "--holdout" not in source


def test_resume_rejects_manifest_drift(tmp_path: Path) -> None:
    root = tmp_path / "drift"
    TOOL.run_synthetic_smoke(root, repository_root=ROOT)
    manifest_path = root / "run-manifest.json"
    value = json.loads(manifest_path.read_text())
    value["config"]["seed"] = 1
    manifest_path.write_bytes(
        __import__("wrmbot.ml.sequence", fromlist=["canonical_json_bytes"])
        .canonical_json_bytes(value)
    )
    with pytest.raises(GenerationError, match="resume_run_manifest_mismatch"):
        TOOL.run_synthetic_smoke(
            root, repository_root=ROOT, resume=True
        )
