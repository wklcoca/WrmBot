from __future__ import annotations

import gzip
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import optax
import pytest
from generals import GeneralsEnv, get_observation

from wrmbot.dataset import (
    DatasetLock,
    EVALUATION_SLICES,
    build_evaluation_assignments,
    create_dataset_lock,
)
from wrmbot.ml import BCPolicy, BCV0Model, bcv0_loss, bcv0_train_step, collate_examples, load_checkpoint, save_checkpoint


_TOOL_PATH = Path(__file__).parents[1] / "tools" / "train_bc_v0.py"
_TOOL_SPEC = spec_from_file_location("train_bc_v0", _TOOL_PATH)
assert _TOOL_SPEC is not None and _TOOL_SPEC.loader is not None
_TOOL = module_from_spec(_TOOL_SPEC)
_TOOL_SPEC.loader.exec_module(_TOOL)

_EVAL_PATH = Path(__file__).parents[1] / "tools" / "evaluate_bc_v0.py"
_EVAL_SPEC = spec_from_file_location("evaluate_bc_v0", _EVAL_PATH)
assert _EVAL_SPEC is not None and _EVAL_SPEC.loader is not None
_EVAL_TOOL = module_from_spec(_EVAL_SPEC)
_EVAL_SPEC.loader.exec_module(_EVAL_TOOL)

_PROMOTE_PATH = Path(__file__).parents[1] / "tools" / "promote_bc_v0.py"
_PROMOTE_SPEC = spec_from_file_location("promote_bc_v0", _PROMOTE_PATH)
assert _PROMOTE_SPEC is not None and _PROMOTE_SPEC.loader is not None
_PROMOTE_TOOL = module_from_spec(_PROMOTE_SPEC)
_PROMOTE_SPEC.loader.exec_module(_PROMOTE_TOOL)

_PAIR_PATH = Path(__file__).parents[1] / "tools" / "run_bc_pair_smoke.py"
_PAIR_SPEC = spec_from_file_location("run_bc_pair_smoke", _PAIR_PATH)
assert _PAIR_SPEC is not None and _PAIR_SPEC.loader is not None
_PAIR_TOOL = module_from_spec(_PAIR_SPEC)
_PAIR_SPEC.loader.exec_module(_PAIR_TOOL)

_ROOT_AUDIT_PATH = Path(__file__).parents[1] / "tools" / "audit_bcv0_pass_root.py"
_ROOT_AUDIT_SPEC = spec_from_file_location(
    "audit_bcv0_pass_root", _ROOT_AUDIT_PATH
)
assert _ROOT_AUDIT_SPEC is not None and _ROOT_AUDIT_SPEC.loader is not None
_ROOT_AUDIT_TOOL = module_from_spec(_ROOT_AUDIT_SPEC)
_ROOT_AUDIT_SPEC.loader.exec_module(_ROOT_AUDIT_TOOL)


FEATURES = (
    "source_armies", "movable_armies", "capture_margin", "fog_type",
    "frontier_gain", "source_risk", "anchor_distance", "is_leaf",
    "target_armies", "target_value", "route_length", "threat_distance",
    "defense_margin",
)


def _record(replay_id: str = "r", role: str = "averagejoe") -> dict:
    return {
        "schema_version": 3,
        "ruleset_epoch": "modern-standard-1v1-v3",
        "map_generation_epoch": "unknown_map_epoch",
        "replay_started_ms": None,
        "version_audit_sha256": "a" * 64,
        "exporter_fingerprint": "b" * 64,
        "replay_id": replay_id,
        "teacher_player_id": 0,
        "teacher_role": role,
        "replay_version": 18,
        "observation": [[
            ["land", 0, 3, True], ["land", -1, 1, True]
        ]],
        "observable_actions": [[1, 0, 0, 0, 0], [0, 0, 0, 3, 0]],
        "turn": 4,
        "player": 0,
        "candidates": [{
            "id": "candidate-1",
            "type": "expand",
            "target": [0, 1],
            "actions": [[0, 0, 0, 3, 0]],
            "features": [[name, 0.0] for name in FEATURES],
        }],
        "matched_candidate_ids": ["candidate-1"],
        "free_action_target": False,
        "teacher_action": [0, 0, 0, 3, 0],
        "outcome": 1,
    }


def test_bcv0_model_loss_checkpoint_and_step(tmp_path: Path) -> None:
    batch = collate_examples([_record(), _record("free")])
    model = BCV0Model(hidden=8, key=jax.random.PRNGKey(0))
    values = bcv0_loss(model, batch)
    assert bool(jnp.isfinite(values.total))
    optimizer = optax.adamw(1e-3)
    state = optimizer.init(model)
    result = bcv0_train_step(model, optimizer, state, batch)
    assert result.losses_finite
    assert result.gradients_finite
    assert result.parameters_finite
    path = tmp_path / "bcv0.eqx"
    save_checkpoint(result.model, path)
    restored = load_checkpoint(BCV0Model(hidden=8, key=jax.random.PRNGKey(0)), path)
    left = result.model(batch)
    right = restored(batch)
    assert max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(left, right)) <= 1e-6


def _write_dataset(root: Path) -> Path:
    roles = [
        ("averagejoe", "Average Joe"),
        ("champion_human", "Champion"),
        ("anti_aj_human", "Counter"),
        ("im_srry", "im srry.."),
    ]
    entries = []
    for index, (role, name) in enumerate(roles):
        for replay_index in range(12):
            replay_id = f"replay-{index}-{replay_index}"
            shard = f"{replay_id}.jsonl.gz"
            teacher_name = (
                f"{name}-{replay_index}"
                if role in ("champion_human", "anti_aj_human")
                else name
            )
            entry = {
                "replay_id": replay_id,
                "replay_version": 18,
                "teacher_role": role,
                "teacher_name": teacher_name,
                "teacher_player_id": 0,
                "frames": 8,
                "shard": shard,
                "content_sha256": "c" * 64,
                "teacher_provenance_sha256": "d" * 64,
            }
            entries.append(entry)
            with gzip.GzipFile(root / shard, "wb", mtime=0) as handle:
                for frame in range(8):
                    record = _record(replay_id, role)
                    record["teacher_name"] = teacher_name
                    record["turn"] = frame
                    handle.write((json.dumps(record) + "\n").encode())
    manifest = {
        "schema_version": 3,
        "exporter_fingerprint": "e" * 64,
        "version_audit_sha256": "f" * 64,
        "teacher_registry_sha256": "1" * 64,
        "frames": 32 * 12,
        "replays": entries,
        "failed_replays": [],
    }
    (root / "manifest.json").write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
    value = create_dataset_lock(
        root,
        dataset_id="bcv0-fixture",
        samples_per_epoch=8,
        max_frames_per_perspective_per_epoch=8,
    )
    lock_path = root / "dataset-lock.json"
    lock_path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
    return lock_path


def test_bcv0_training_writes_manifest_and_resumes(tmp_path: Path) -> None:
    lock_path = _write_dataset(tmp_path)
    frame_audit = tmp_path / "frame-audit.json"
    frame_audit.write_text(json.dumps({
        "schema": 1,
        "dataset_lock_sha256": sha256(lock_path.read_bytes()).hexdigest(),
        "labels_manifest_sha256": sha256(
            (tmp_path / "manifest.json").read_bytes()
        ).hexdigest(),
        "slices": {},
    }, sort_keys=True), encoding="utf-8")
    out = tmp_path / "out"
    first = _TOOL.run_training(
        tmp_path, lock_path, out,
        seed=0, batch_size=4, max_epochs=1, steps_per_epoch=1, hidden=8,
        frame_audit=frame_audit,
    )
    second = _TOOL.run_training(
        tmp_path, lock_path, out,
        seed=0, batch_size=4, max_epochs=2, steps_per_epoch=1, hidden=8,
        frame_audit=frame_audit, resume=True,
    )
    assert first["global_step"] == 1
    assert second["global_step"] == 2
    assert second["finite_checks"] == {
        "gradients": True, "losses": True, "parameters": True,
    }
    assert second["reload_max_abs_diff"] <= 1e-6
    assert second["checkpoint_filename"] == "bcv0.eqx"
    assert second["latest_checkpoint_filename"].startswith("generations/generation-")
    assert second["latest_checkpoint_filename"].endswith("/model.eqx")
    assert second["latest_generation"].startswith("generation-0001-")
    assert second["best_generation"].startswith("generation-")
    best_optimizer = out / "generations" / second["best_generation"] / "optimizer.eqx"
    latest_optimizer = out / "generations" / second["latest_generation"] / "optimizer.eqx"
    assert second["optimizer_sha256"] == sha256(best_optimizer.read_bytes()).hexdigest()
    assert second["latest_optimizer_sha256"] == sha256(
        latest_optimizer.read_bytes()
    ).hexdigest()
    assert second["frame_audit_sha256"] == sha256(frame_audit.read_bytes()).hexdigest()
    assert second["history"][-1]["validation"]["frames"] > 0
    assert (out / "checkpoint-manifest.json").is_file()
    pointer = json.loads((out / "latest-generation.json").read_text(encoding="utf-8"))
    assert pointer["generation"] == second["latest_generation"]
    state = json.loads(
        (out / "generations" / pointer["generation"] / "training-state.json")
        .read_text(encoding="utf-8")
    )
    assert state["schema"] == 2
    assert state["training_config"]["steps_per_epoch"] == 1


@pytest.mark.parametrize("interrupt_after", ("model", "optimizer", "state", "pointer"))
def test_bcv0_generation_interrupt_resume_matches_uninterrupted(
    tmp_path: Path, interrupt_after: str
) -> None:
    expected_labels = tmp_path / "expected-labels"
    actual_labels = tmp_path / "actual-labels"
    expected_labels.mkdir()
    actual_labels.mkdir()
    expected_lock = _write_dataset(expected_labels)
    actual_lock = _write_dataset(actual_labels)
    expected_out = tmp_path / "expected-out"
    actual_out = tmp_path / "actual-out"
    expected = _TOOL.run_training(
        expected_labels, expected_lock, expected_out,
        seed=0, batch_size=4, max_epochs=3, steps_per_epoch=1, hidden=8,
    )
    _TOOL.run_training(
        actual_labels, actual_lock, actual_out,
        seed=0, batch_size=4, max_epochs=1, steps_per_epoch=1, hidden=8,
    )
    with pytest.raises(RuntimeError, match=f"checkpoint_interrupt_after_{interrupt_after}"):
        _TOOL.run_training(
            actual_labels, actual_lock, actual_out,
            seed=0, batch_size=4, max_epochs=2, steps_per_epoch=1, hidden=8,
            resume=True, checkpoint_interrupt_after=interrupt_after,
        )
    resumed = _TOOL.run_training(
        actual_labels, actual_lock, actual_out,
        seed=0, batch_size=4, max_epochs=3, steps_per_epoch=1, hidden=8,
        resume=True,
    )
    assert resumed["checkpoint_sha256"] == expected["checkpoint_sha256"]
    assert resumed["global_step"] == expected["global_step"]
    assert resumed["best_epoch"] == expected["best_epoch"]
    assert [item["sample_keys_sha256"] for item in resumed["history"]] == [
        item["sample_keys_sha256"] for item in expected["history"]
    ]
    assert resumed["history"] == expected["history"]


def test_bcv0_generation_resume_rejects_hash_tampering(tmp_path: Path) -> None:
    lock_path = _write_dataset(tmp_path)
    out = tmp_path / "out"
    result = _TOOL.run_training(
        tmp_path, lock_path, out,
        seed=0, batch_size=4, max_epochs=1, steps_per_epoch=1, hidden=8,
    )
    model_path = out / "generations" / result["latest_generation"] / "model.eqx"
    model_path.write_bytes(model_path.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="checkpoint_generation_hash_mismatch"):
        _TOOL.run_training(
            tmp_path, lock_path, out,
            seed=0, batch_size=4, max_epochs=2, steps_per_epoch=1, hidden=8,
            resume=True,
        )


def test_bcv0_legacy_resume_requires_complete_triplet(tmp_path: Path) -> None:
    lock_path = _write_dataset(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / "bcv0-latest.eqx").write_bytes(b"partial")
    with pytest.raises(ValueError, match="missing_resume_state"):
        _TOOL.run_training(
            tmp_path, lock_path, out,
            seed=0, batch_size=4, max_epochs=2, steps_per_epoch=1, hidden=8,
            resume=True,
        )


def test_bcv0_generation_resume_rejects_training_config_change(tmp_path: Path) -> None:
    lock_path = _write_dataset(tmp_path)
    out = tmp_path / "out"
    _TOOL.run_training(
        tmp_path, lock_path, out,
        seed=0, batch_size=4, max_epochs=1, steps_per_epoch=1, hidden=8,
    )
    with pytest.raises(ValueError, match="resume_training_config_mismatch"):
        _TOOL.run_training(
            tmp_path, lock_path, out,
            seed=0, batch_size=8, max_epochs=2, steps_per_epoch=1, hidden=8,
            resume=True,
        )


def test_bcv0_evaluation_is_locked_and_deterministic(tmp_path: Path) -> None:
    lock_path = _write_dataset(tmp_path)
    out = tmp_path / "out"
    _TOOL.run_training(
        tmp_path, lock_path, out,
        seed=0, batch_size=4, max_epochs=1, steps_per_epoch=1, hidden=8,
    )
    first = _EVAL_TOOL.run_evaluation(
        tmp_path, lock_path, out, batch_size=4,
    )
    second = _EVAL_TOOL.run_evaluation(
        tmp_path, lock_path, out, batch_size=4,
    )
    assert first == second
    assert first["schema"] == 2
    assert first["dataset_lock_sha256"]
    assert first["bootstrap"] == {
        "cluster_unit": "replay_id", "samples": 10_000, "seed": 0,
    }
    assert set(first["slices"]) == {
        "replay_test", "player_holdout", "version_holdout_v19",
    }
    assert first["slices"]["version_holdout_v19"]["frames"] == 0
    assert first["slices"]["replay_test"]["frames"] > 0
    comparison = first["slices"]["replay_test"]["paired_cluster_bootstrap"]
    assert comparison["clusters"] > 0
    assert comparison["samples"] == 10_000
    assert set(comparison["metrics"]) == {
        "candidate_top1_vs_fixed_rule",
        "candidate_top1_vs_role_frequency",
        "free_action_accuracy_vs_role_frequency",
        "free_action_sentinel_vs_fixed_rule",
        "free_action_sentinel_vs_role_frequency",
        "value_mse_relative_improvement",
    }


def test_bcv0_promotion_is_read_only_and_fail_closed(tmp_path: Path) -> None:
    lock_path = _write_dataset(tmp_path)
    out = tmp_path / "out"
    _TOOL.run_training(
        tmp_path, lock_path, out,
        seed=0, batch_size=4, max_epochs=1, steps_per_epoch=1, hidden=8,
    )
    evaluation = _EVAL_TOOL.run_evaluation(
        tmp_path, lock_path, out, batch_size=4,
    )
    evaluation_path = tmp_path / "evaluation.json"
    evaluation_path.write_text(
        json.dumps(evaluation, sort_keys=True), encoding="utf-8"
    )
    before = {
        path.relative_to(out).as_posix(): sha256(path.read_bytes()).hexdigest()
        for path in out.rglob("*") if path.is_file()
    }
    first = _PROMOTE_TOOL.run_promotion(evaluation_path, out)
    second = _PROMOTE_TOOL.run_promotion(evaluation_path, out)
    after = {
        path.relative_to(out).as_posix(): sha256(path.read_bytes()).hexdigest()
        for path in out.rglob("*") if path.is_file()
    }
    assert first == second
    assert first["promoted"] is False
    assert first["decision"] == "rejected"
    assert first["reasons"]
    assert before == after


def test_bcv0_promotion_thresholds() -> None:
    metrics = {
        "candidate_top1_vs_role_frequency": {
            "point_estimate": 0.1, "confidence_interval_95": [0.01, 0.2],
        },
        "free_action_accuracy_vs_role_frequency": {
            "point_estimate": 0.08, "confidence_interval_95": [0.01, 0.15],
        },
        "value_mse_relative_improvement": {
            "point_estimate": 0.03, "confidence_interval_95": [0.005, 0.06],
        },
    }
    evaluation = {
        "schema": 2,
        "checkpoint_sha256": "a" * 64,
        "dataset_lock_sha256": "b" * 64,
        "evaluator_fingerprint": "c" * 64,
        "bootstrap": {
            "samples": 10_000, "seed": 0, "cluster_unit": "replay_id",
        },
        "slices": {"replay_test": {
            "evaluated_sample_keys_sha256": "d" * 64,
            "paired_cluster_bootstrap": {"metrics": metrics},
        }},
    }
    manifest = {
        "checkpoint_sha256": "a" * 64,
        "dataset_lock_sha256": "b" * 64,
        "finite_checks": {
            "losses": True, "gradients": True, "parameters": True,
        },
        "reload_max_abs_diff": 0.0,
    }
    passed = _PROMOTE_TOOL.promotion_decision(evaluation, manifest)
    assert passed["promoted"] is True
    assert passed["reasons"] == []

    metrics["candidate_top1_vs_role_frequency"]["confidence_interval_95"] = [0.0, 0.2]
    metrics["free_action_accuracy_vs_role_frequency"]["confidence_interval_95"] = [-0.01, 0.15]
    metrics["value_mse_relative_improvement"] = {
        "point_estimate": 0.019, "confidence_interval_95": [-0.005, 0.06],
    }
    rejected = _PROMOTE_TOOL.promotion_decision(evaluation, manifest)
    assert rejected["reasons"] == [
        "candidate_top1_ci_not_positive",
        "free_action_accuracy_ci_not_positive",
        "value_mse_improvement_below_2_percent",
        "value_mse_improvement_ci_not_positive",
    ]


def test_bcv0_policy_obeys_observable_mask(tmp_path: Path) -> None:
    del tmp_path
    env = GeneralsEnv(grid_dims=(4, 4), truncation=1, pool_size=1)
    state = env.init_state(jax.random.PRNGKey(3))
    observation = get_observation(state, 0)
    policy = BCPolicy(BCV0Model(hidden=8, key=jax.random.PRNGKey(0)))
    decision = policy.decide(observation, 0, jax.random.PRNGKey(1))
    assert not decision.diagnostics
    assert decision.action in decision.rule_decision.state.observable_actions
    assert decision.rule_decision.result.action == decision.action
    assert decision.decision_ms >= 0


def test_bc_pair_protocol_includes_all_frozen_opponents() -> None:
    assert tuple(name for name, _factory in _PAIR_TOOL.OPPONENTS) == (
        "FixedRule",
        "Hunter",
        "Expander",
    )


def test_bcv1_preflight_gate_fails_closed_on_all_pass() -> None:
    all_pass = {
        "requested_pass_rate": 1.0,
        "executed_move_rate": 0.0,
        "action_entropy_nats": 0.0,
        "unique_move_count": 0,
        "model_fallbacks": 100,
    }
    healthy = {
        "requested_pass_rate": 0.25,
        "executed_move_rate": 0.75,
        "action_entropy_nats": 1.0,
        "unique_move_count": 12,
        "model_fallbacks": 0,
    }

    assert not _ROOT_AUDIT_TOOL.bcv1_preflight_gate(all_pass)["passed"]
    assert not _ROOT_AUDIT_TOOL.bcv1_preflight_gate({})["passed"]
    assert _ROOT_AUDIT_TOOL.bcv1_preflight_gate(healthy)["passed"]


def test_bcv0_evaluation_reports_excluded_invalid_frames(tmp_path: Path) -> None:
    lock_path = _write_dataset(tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assignments = build_evaluation_assignments(manifest["replays"])
    target = next(item for item in assignments if item.evaluation_slice in EVALUATION_SLICES and item.evaluation_slice != "replay_validation" and item.evaluation_slice != "replay_train")
    entry = next(item for item in manifest["replays"] if (item["replay_id"], item["teacher_player_id"], item["teacher_role"]) == target.key)
    shard = tmp_path / entry["shard"]
    with gzip.open(shard, "rt", encoding="utf-8") as handle:
        lines = handle.readlines()
    record = json.loads(lines[0])
    record["teacher_action"] = [0, 0, 1, 3, 0]
    lines[0] = json.dumps(record) + "\n"
    with gzip.GzipFile(shard, "wb", mtime=0) as handle:
        handle.write("".join(lines).encode())
    out = tmp_path / "out"
    _TOOL.run_training(
        tmp_path, lock_path, out,
        seed=0, batch_size=4, max_epochs=1, steps_per_epoch=1, hidden=8,
    )
    report = _EVAL_TOOL.run_evaluation(
        tmp_path, lock_path, out, batch_size=4,
    )
    assert sum(item["excluded_frames"] for item in report["slices"].values()) > 0
    assert any(
        "teacher_action_outside_mask" in item["exclusion_reasons"]
        for item in report["slices"].values()
    )
