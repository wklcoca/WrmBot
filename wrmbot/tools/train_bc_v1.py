"""Run the BC-v1 C1 synthetic trainer smoke without opening formal shards."""

from __future__ import annotations

import argparse
import ctypes
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp

from wrmbot.ml.bcv1 import (
    BCV1Model,
    bcv1_forward_chunked,
    build_bcv1_sequence,
    collate_bcv1_sequences,
)
from wrmbot.ml.generation import GenerationError, initialize_run, resume_generation
from wrmbot.ml.sequence import BCV1_SEQUENCE_SAMPLING_V2, canonical_json_bytes
from wrmbot.ml.training_v1 import (
    BCV1TrainingConfig,
    BCV1TrainingError,
    build_training_run_manifest,
    count_epoch_normalization,
    evaluate_bcv1_validation,
    load_sequence_training_run,
    make_bcv1_optimizer,
    resume_bcv1_training,
    run_bcv1_epoch,
    training_code_fingerprint,
    write_bcv1_generation,
)


FEATURES = (
    "source_armies", "movable_armies", "capture_margin", "fog_type",
    "frontier_gain", "source_risk", "anchor_distance", "is_leaf",
    "target_armies", "target_value", "route_length", "threat_distance",
    "defense_margin",
)
TRAIN_LENGTHS = (1, 31, 32, 33, 65)
TRAIN_TARGET_STARTS = (0, 0, 1, 16, 32)
VALIDATION_LENGTHS = (32, 33)


def _record(turn: int, replay_id: str, *, free_action: bool) -> dict[str, Any]:
    action = [0, 0, 0, 3, 0]
    candidates = [
        {
            "actions": [],
            "features": [[name, 0.0] for name in FEATURES],
            "id": "free-action",
            "target": None,
            "type": "free_action",
        },
        {
            "actions": [action],
            "features": [[name, 0.0] for name in FEATURES],
            "id": "expand",
            "target": [0, 1],
            "type": "expand",
        },
        {
            "actions": [],
            "features": [[name, 0.0] for name in FEATURES],
            "id": "pass",
            "target": None,
            "type": "pass",
        },
    ]
    return {
        "candidates": candidates,
        "exporter_fingerprint": "b" * 64,
        "free_action_target": free_action,
        "map_generation_epoch": "synthetic",
        "matched_candidate_ids": [] if free_action else ["expand"],
        "observable_actions": [[1, 0, 0, 0, 0], action],
        "observation": [
            [["general", 0, 5 + turn, True], ["land", -1, 1, True]],
            [["unknown", None, None, False], ["mountain", None, 0, True]],
        ],
        "outcome": 1,
        "player": 0,
        "replay_id": replay_id,
        "replay_started_ms": None,
        "replay_version": 18,
        "ruleset_epoch": "synthetic",
        "schema_version": 3,
        "teacher_action": action,
        "teacher_player_id": 0,
        "teacher_role": "averagejoe",
        "turn": turn,
        "version_audit_sha256": "a" * 64,
    }


def synthetic_batches() -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    train = []
    for index, (length, target_start) in enumerate(
        zip(TRAIN_LENGTHS, TRAIN_TARGET_STARTS, strict=True)
    ):
        records = [
            _record(
                turn,
                f"synthetic-train-{index}",
                free_action=turn == target_start,
            )
            for turn in range(length)
        ]
        sequence = build_bcv1_sequence(records, target_start=target_start)
        train.append(collate_bcv1_sequences([sequence], pad_to_multiple=32))
    validation = []
    for index, length in enumerate(VALIDATION_LENGTHS):
        records = [
            _record(
                turn,
                f"synthetic-validation-{index}",
                free_action=turn == 0,
            )
            for turn in range(length)
        ]
        sequence = build_bcv1_sequence(records)
        validation.append(collate_bcv1_sequences([sequence], pad_to_multiple=32))
    return tuple(train), tuple(validation)


def _synthetic_plan(epoch: int, train_batches: tuple[Any, ...]) -> bytes:
    samples = []
    keys = []
    for index, (length, target_start, batch) in enumerate(
        zip(TRAIN_LENGTHS, TRAIN_TARGET_STARTS, train_batches, strict=True)
    ):
        supervised = int(jnp.sum(batch.step_mask * batch.loss_mask))
        key = sha256(
            canonical_json_bytes(
                ["bcv1-c1-synthetic", epoch, index, length, target_start]
            )
        ).hexdigest()
        keys.append(key)
        samples.append(
            {
                "history_only_frames": target_start,
                "perspective": [f"synthetic-train-{index}", 0, "averagejoe"],
                "sample_key": key,
                "source_group": "averagejoe",
                "supervised_frames": supervised,
                "target_start_turn": target_start,
                "target_stop_turn": length,
                "turn_zero": 0,
            }
        )
    dataset_sha = sha256(b"bcv1-c1-synthetic-dataset\n").hexdigest()
    return canonical_json_bytes(
        {
            "batch_groups": [[key] for key in keys],
            "batch_size": 1,
            "dataset_lock_sha256": dataset_sha,
            "epoch": epoch,
            "mode": "train",
            "sample_keys_sha256": sha256(canonical_json_bytes(keys)).hexdigest(),
            "samples": samples,
            "samples_per_epoch": BCV1_SEQUENCE_SAMPLING_V2.samples_per_epoch,
            "sampling_protocol": BCV1_SEQUENCE_SAMPLING_V2.protocol_id,
            "sampling_protocol_sha256": BCV1_SEQUENCE_SAMPLING_V2.fingerprint,
            "schema": 2,
            "supervised_frames": sum(item["supervised_frames"] for item in samples),
            "synthetic": True,
            "tbptt_steps": 32,
        }
    )


def _run_manifest(repository_root: Path) -> dict[str, Any]:
    dataset_sha = sha256(b"bcv1-c1-synthetic-dataset\n").hexdigest()
    synthetic_sha = sha256(b"bcv1-c1-synthetic\n").hexdigest()
    return build_training_run_manifest(
        config=BCV1TrainingConfig(),
        provenance={
            "b2_generation": "synthetic",
            "b2_generation_index_sha256": synthetic_sha,
            "b2_generation_tree_sha256": synthetic_sha,
            "dataset_lock_sha256": dataset_sha,
            "frame_audit_sha256": synthetic_sha,
            "labels_manifest_sha256": synthetic_sha,
            "public_commit": "synthetic-working-tree",
            "sampling_protocol": BCV1_SEQUENCE_SAMPLING_V2.protocol_id,
            "sampling_protocol_sha256": BCV1_SEQUENCE_SAMPLING_V2.fingerprint,
            "train_plan_sha256": synthetic_sha,
            "trainer_code_fingerprint": training_code_fingerprint(repository_root),
            "validation_plan_sha256": synthetic_sha,
        },
        formal=False,
        synthetic=True,
    )


def _probe_logits(model: BCV1Model, batch: Any) -> tuple[Any, ...]:
    return bcv1_forward_chunked(model, batch)[:3]


def run_synthetic_smoke(
    output_dir: Path,
    *,
    repository_root: Path,
    epochs: int = 1,
    resume: bool = False,
    interrupt_after: str | None = None,
) -> dict[str, Any]:
    if type(epochs) is not int or not 1 <= epochs <= 2:
        raise BCV1TrainingError("invalid_synthetic_smoke_epoch_count")
    config = BCV1TrainingConfig()
    run_manifest = _run_manifest(repository_root)
    train_batches, validation_batches = synthetic_batches()
    if sum(int(jnp.sum(batch.loss_mask * batch.step_mask)) for batch in train_batches) != 113:
        raise BCV1TrainingError("synthetic_supervised_count_mismatch")
    if len(train_batches) != 5 or len(validation_batches) != 2:
        raise BCV1TrainingError("synthetic_batch_count_mismatch")
    optimizer = make_bcv1_optimizer(config)
    if resume:
        initialize_run(output_dir, run_manifest, resume=True)
        latest, _best = resume_generation(output_dir, run_manifest)
        if latest is None:
            model = BCV1Model(hidden=32, key=jax.random.PRNGKey(0))
            optimizer_state = optimizer.init(model)
            start_epoch = 0
            global_step = 0
            best_loss = float("inf")
            best_epoch = -1
            without_improvement = 0
            history: list[dict[str, Any]] = []
        else:
            model, optimizer_state, latest, _best = resume_bcv1_training(
                output_dir, run_manifest, config
            )
            start_epoch = int(latest.state["next_epoch"])
            global_step = int(latest.state["global_step"])
            best_loss = float(latest.state["best_validation_loss"])
            best_epoch = int(latest.state["best_epoch"])
            without_improvement = int(latest.state["epochs_without_improvement"])
            history = list(latest.state["history"])
    else:
        initialize_run(output_dir, run_manifest, resume=False)
        model = BCV1Model(hidden=32, key=jax.random.PRNGKey(0))
        optimizer_state = optimizer.init(model)
        start_epoch = 0
        global_step = 0
        best_loss = float("inf")
        best_epoch = -1
        without_improvement = 0
        history = []
    for epoch in range(start_epoch, epochs):
        plan = _synthetic_plan(epoch, train_batches)
        execution = run_bcv1_epoch(
            model, optimizer, optimizer_state, train_batches, config
        )
        model, optimizer_state = execution.model, execution.optimizer_state
        validation = evaluate_bcv1_validation(
            model, validation_batches, config
        )
        global_step += len(train_batches)
        improved = validation["loss"]["total"] < best_loss
        if improved:
            best_loss = validation["loss"]["total"]
            best_epoch = epoch
            without_improvement = 0
        else:
            without_improvement += 1
        history.append(
            {
                "epoch": epoch,
                "sample_keys_sha256": json.loads(plan)["sample_keys_sha256"],
                "train": execution.metrics,
                "validation": validation,
            }
        )
        plan_sha = sha256(plan).hexdigest()
        binding = {
            "dataset_lock_sha256": run_manifest["dataset_lock_sha256"],
            "sampling_protocol": run_manifest["sampling_protocol"],
            "sampling_protocol_sha256": run_manifest[
                "sampling_protocol_sha256"
            ],
            "train_plan_sha256": plan_sha,
        }
        state = {
            "best_epoch": best_epoch,
            "best_validation_loss": best_loss,
            "epoch": epoch,
            "epochs_without_improvement": without_improvement,
            "finite_checks": {
                "gradients": True,
                "inputs": True,
                "losses": True,
                "optimizer": True,
                "parameters": True,
                "validation": True,
            },
            "generation_binding": binding,
            "global_step": global_step,
            "history": history,
            "next_epoch": epoch + 1,
            "optimizer_step": global_step,
            "run_manifest_sha256": sha256(
                (output_dir / "run-manifest.json").read_bytes()
            ).hexdigest(),
            "schema": 2,
            "sequence_plan_sha256": plan_sha,
            "trainer_code_fingerprint": run_manifest[
                "trainer_code_fingerprint"
            ],
            "training_config_fingerprint": run_manifest[
                "training_config_fingerprint"
            ],
        }
        write_bcv1_generation(
            output_dir,
            epoch=epoch,
            model=model,
            optimizer_state=optimizer_state,
            state=state,
            sequence_plan_bytes=plan,
            is_best=improved,
            interrupt_after=interrupt_after,
        )
    latest, best = resume_generation(output_dir, run_manifest)
    if latest is None or best is None:
        raise BCV1TrainingError("synthetic_smoke_generation_missing")
    restored_template = BCV1Model(hidden=32, key=jax.random.PRNGKey(0))
    restored = eqx.tree_deserialise_leaves(
        str(latest.root / "model.eqx"), restored_template
    )
    left = _probe_logits(model, train_batches[0])
    right = _probe_logits(restored, train_batches[0])
    reload_difference = max(
        float(jnp.max(jnp.abs(a - b))) for a, b in zip(left, right)
    )
    result = {
        "best_generation": best.name,
        "formal": False,
        "formal_shards_opened": 0,
        "global_step": int(latest.state["global_step"]),
        "history": latest.state["history"],
        "latest_generation": latest.name,
        "reload_max_abs_difference": reload_difference,
        "schema": 1,
        "synthetic": True,
        "test_or_holdout_open_attempts": 0,
        "train_episode_lengths": list(TRAIN_LENGTHS),
        "train_supervised_frames": 113,
        "validation_batches": 2,
        "validation_episode_lengths": list(VALIDATION_LENGTHS),
    }
    (output_dir / "smoke-manifest.json").write_bytes(canonical_json_bytes(result))
    return result


def _file_sha(path: Path) -> str:
    try:
        return sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        raise BCV1TrainingError("missing_formal_training_input") from exc


def _available_memory_bytes() -> int:
    if sys.platform == "win32":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("memory_load", ctypes.c_ulong),
                ("total_physical", ctypes.c_ulonglong),
                ("available_physical", ctypes.c_ulonglong),
                ("total_page_file", ctypes.c_ulonglong),
                ("available_page_file", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong),
                ("available_virtual", ctypes.c_ulonglong),
                ("available_extended_virtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise BCV1TrainingError("memory_preflight_unavailable")
        return int(status.available_physical)
    try:
        page_size = int(__import__("os").sysconf("SC_PAGE_SIZE"))
        pages = int(__import__("os").sysconf("SC_AVPHYS_PAGES"))
    except (AttributeError, OSError, ValueError) as exc:
        raise BCV1TrainingError("memory_preflight_unavailable") from exc
    return page_size * pages


def _clean_public_commit(repository_root: Path) -> str:
    try:
        status = subprocess.run(
            ["git", "-C", str(repository_root), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        commit = subprocess.run(
            ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise BCV1TrainingError("public_git_preflight_failed") from exc
    if status:
        raise BCV1TrainingError("formal_training_requires_clean_public_worktree")
    if len(commit) != 40:
        raise BCV1TrainingError("invalid_public_commit")
    return commit


def _formal_run_manifest(
    *,
    repository_root: Path,
    labels: Path,
    dataset_lock: Path,
    frame_audit: Path,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    required = {
        "b2_generation", "b2_generation_index_sha256",
        "b2_generation_tree_sha256", "dataset_lock_sha256",
        "frame_audit_sha256", "labels_manifest_sha256", "public_commit",
        "sampling_protocol", "sampling_protocol_sha256",
        "train_plan_sha256", "trainer_code_fingerprint",
        "validation_plan_sha256",
    }
    if set(provenance) != required:
        raise BCV1TrainingError("formal_provenance_keys_mismatch")
    actual = {
        "dataset_lock_sha256": _file_sha(dataset_lock),
        "frame_audit_sha256": _file_sha(frame_audit),
        "labels_manifest_sha256": _file_sha(labels / "manifest.json"),
        "public_commit": _clean_public_commit(repository_root),
        "sampling_protocol": BCV1_SEQUENCE_SAMPLING_V2.protocol_id,
        "sampling_protocol_sha256": BCV1_SEQUENCE_SAMPLING_V2.fingerprint,
        "trainer_code_fingerprint": training_code_fingerprint(repository_root),
    }
    if any(provenance.get(key) != value for key, value in actual.items()):
        raise BCV1TrainingError("formal_provenance_mismatch")
    return build_training_run_manifest(
        config=BCV1TrainingConfig(),
        provenance=provenance,
        formal=True,
        synthetic=False,
    )


def run_formal_training(
    *,
    labels: Path,
    dataset_lock: Path,
    frame_audit: Path,
    plan_output: Path,
    output_dir: Path,
    repository_root: Path,
    provenance: dict[str, Any],
    resume: bool = False,
) -> dict[str, Any]:
    """Run frozen formal v1; C1 implements this path but does not invoke it."""

    if _available_memory_bytes() < 12 * 1024**3:
        raise BCV1TrainingError("insufficient_formal_host_memory")
    output_parent = output_dir.parent
    output_parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output_parent).free < 5 * 1024**3:
        raise BCV1TrainingError("insufficient_formal_disk_space")
    config = BCV1TrainingConfig()
    run_manifest = _formal_run_manifest(
        repository_root=repository_root,
        labels=labels,
        dataset_lock=dataset_lock,
        frame_audit=frame_audit,
        provenance=provenance,
    )
    plan_manifest = json.loads(
        (plan_output / "run-manifest.json").read_text(encoding="utf-8")
    )
    loaded = load_sequence_training_run(
        labels=labels,
        dataset_lock=dataset_lock,
        frame_audit=frame_audit,
        plan_output=plan_output,
        expected_plan_run_manifest=plan_manifest,
        expected_generation=provenance["b2_generation"],
        expected_generation_tree_sha256=provenance[
            "b2_generation_tree_sha256"
        ],
        expected_index_sha256=provenance["b2_generation_index_sha256"],
    )
    optimizer = make_bcv1_optimizer(config)
    if resume:
        initialize_run(output_dir, run_manifest, resume=True)
        latest, _best = resume_generation(output_dir, run_manifest)
        if latest is None:
            raise BCV1TrainingError("formal_resume_generation_missing")
        model, optimizer_state, latest, _best = resume_bcv1_training(
            output_dir, run_manifest, config
        )
        start_epoch = int(latest.state["next_epoch"])
        global_step = int(latest.state["global_step"])
        best_loss = float(latest.state["best_validation_loss"])
        best_epoch = int(latest.state["best_epoch"])
        without_improvement = int(latest.state["epochs_without_improvement"])
        history = list(latest.state["history"])
    else:
        initialize_run(output_dir, run_manifest, resume=False)
        model = BCV1Model(hidden=32, key=jax.random.PRNGKey(0))
        optimizer_state = optimizer.init(model)
        start_epoch = 0
        global_step = 0
        best_loss = float("inf")
        best_epoch = -1
        without_improvement = 0
        history = []
    for epoch in range(start_epoch, config.max_epochs):
        plan = loaded.train_sampler.plan_epoch(epoch)
        normalization = count_epoch_normalization(
            loaded.train_sampler.iter_batches(plan)
        )
        if (
            normalization.optimizer_updates != 1_065
            or normalization.supervised_frames != 85_440
            or normalization.free_action_frames < 1
        ):
            raise BCV1TrainingError("formal_epoch_normalization_mismatch")
        execution = run_bcv1_epoch(
            model,
            optimizer,
            optimizer_state,
            loaded.train_sampler.iter_batches(plan),
            config,
            normalization=normalization,
        )
        model, optimizer_state = execution.model, execution.optimizer_state
        validation = evaluate_bcv1_validation(
            model,
            loaded.validation_reader.iter_batches(loaded.validation_plan),
            config,
        )
        if validation["supervised_frames"] != 53_935:
            raise BCV1TrainingError("formal_validation_count_mismatch")
        global_step += normalization.optimizer_updates
        improved = validation["loss"]["total"] < best_loss
        if improved:
            best_loss = validation["loss"]["total"]
            best_epoch = epoch
            without_improvement = 0
        else:
            without_improvement += 1
        history.append(
            {
                "epoch": epoch,
                "sample_keys_sha256": plan.sample_keys_sha256,
                "train": execution.metrics,
                "validation": validation,
            }
        )
        plan_bytes = plan.to_bytes()
        plan_sha = sha256(plan_bytes).hexdigest()
        binding = {
            "b2_generation": provenance["b2_generation"],
            "b2_generation_index_sha256": provenance[
                "b2_generation_index_sha256"
            ],
            "b2_generation_tree_sha256": provenance[
                "b2_generation_tree_sha256"
            ],
            "dataset_lock_sha256": provenance["dataset_lock_sha256"],
            "sampling_protocol": BCV1_SEQUENCE_SAMPLING_V2.protocol_id,
            "sampling_protocol_sha256": BCV1_SEQUENCE_SAMPLING_V2.fingerprint,
            "train_plan_sha256": plan_sha,
            "validation_plan_sha256": provenance["validation_plan_sha256"],
        }
        state = {
            "best_epoch": best_epoch,
            "best_validation_loss": best_loss,
            "epoch": epoch,
            "epochs_without_improvement": without_improvement,
            "finite_checks": {
                "gradients": True, "inputs": True, "losses": True,
                "optimizer": True, "parameters": True, "validation": True,
            },
            "generation_binding": binding,
            "global_step": global_step,
            "history": history,
            "next_epoch": epoch + 1,
            "optimizer_step": global_step,
            "run_manifest_sha256": sha256(
                (output_dir / "run-manifest.json").read_bytes()
            ).hexdigest(),
            "schema": 2,
            "sequence_plan_sha256": plan_sha,
            "trainer_code_fingerprint": run_manifest[
                "trainer_code_fingerprint"
            ],
            "training_config_fingerprint": run_manifest[
                "training_config_fingerprint"
            ],
        }
        write_bcv1_generation(
            output_dir,
            epoch=epoch,
            model=model,
            optimizer_state=optimizer_state,
            state=state,
            sequence_plan_bytes=plan_bytes,
            is_best=improved,
        )
        if without_improvement >= config.early_stopping_patience:
            break
    latest, best = resume_generation(output_dir, run_manifest)
    if latest is None or best is None:
        raise BCV1TrainingError("formal_training_generation_missing")
    result = {
        "best_epoch": best_epoch,
        "best_generation": best.name,
        "best_validation_loss": best_loss,
        "formal": True,
        "global_step": global_step,
        "latest_generation": latest.name,
        "schema": 1,
        "stopped_early": without_improvement >= config.early_stopping_patience,
        "synthetic": False,
        "candidate_runtime_contract": run_manifest[
            "candidate_runtime_contract"
        ],
        "candidate_runtime_contract_sha256": run_manifest[
            "candidate_runtime_contract_sha256"
        ],
    }
    (output_dir / "checkpoint-manifest.json").write_bytes(
        canonical_json_bytes(result)
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--repository-root", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--dataset-lock", type=Path)
    parser.add_argument("--frame-audit", type=Path)
    parser.add_argument("--plan-output", type=Path)
    parser.add_argument("--provenance", type=Path)
    args = parser.parse_args()
    try:
        formal_values = (
            args.labels, args.dataset_lock, args.frame_audit, args.plan_output,
            args.provenance,
        )
        if args.formal:
            if any(value is None for value in formal_values):
                raise BCV1TrainingError("missing_formal_training_argument")
            if args.epochs != 1:
                raise BCV1TrainingError("formal_epoch_override_forbidden")
            try:
                provenance = json.loads(
                    args.provenance.read_text(encoding="utf-8")
                )
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                raise BCV1TrainingError("invalid_formal_provenance") from exc
            if not isinstance(provenance, dict):
                raise BCV1TrainingError("invalid_formal_provenance")
            result = run_formal_training(
                labels=args.labels,
                dataset_lock=args.dataset_lock,
                frame_audit=args.frame_audit,
                plan_output=args.plan_output,
                output_dir=args.output_dir,
                repository_root=args.repository_root,
                provenance=provenance,
                resume=args.resume,
            )
        else:
            if any(value is not None for value in formal_values):
                raise BCV1TrainingError("formal_arguments_require_formal_mode")
            result = run_synthetic_smoke(
                args.output_dir,
                repository_root=args.repository_root,
                epochs=args.epochs,
                resume=args.resume,
            )
    except (BCV1TrainingError, GenerationError, OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
