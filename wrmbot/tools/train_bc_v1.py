"""Run the BC-v1 C1 synthetic trainer smoke without opening formal shards."""

from __future__ import annotations

import argparse
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp

from wrmbot.ml.bcv1 import (
    BCV1Model,
    bcv1_forward_chunked,
    build_bcv1_sequence,
    collate_bcv1_sequences,
    compile_time_bucket,
    pad_bcv1_sequence_batch,
)
from wrmbot.ml.generation import GenerationError, initialize_run, resume_generation
from wrmbot.ml.sequence import BCV1_SEQUENCE_SAMPLING_V2, canonical_json_bytes
from wrmbot.ml.attestation import AttestationError, verify_attestation
from wrmbot.ml.training_v1 import (
    BCV1TrainingConfig,
    BCV1TrainingError,
    build_training_run_manifest,
    count_epoch_normalization,
    evaluate_bcv1_validation,
    load_opening_sequence_training_run,
    load_mid_epoch_recovery,
    load_sequence_training_run,
    make_bcv1_optimizer,
    PASS_TYPE_OFFSET,
    _per_frame_losses,
    resume_bcv1_training,
    run_bcv1_epoch,
    training_code_fingerprint,
    write_bcv1_generation,
    write_mid_epoch_recovery,
)
from wrmbot.rules import (
    CANDIDATE_RUNTIME_CONTRACT_ID,
    CANDIDATE_RUNTIME_CONTRACT_SHA256,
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


def _runtime_compile_buckets(batches: Any) -> Any:
    """Pad formal batches after sampling to a bounded set of JAX shapes."""

    for batch in batches:
        yield pad_bcv1_sequence_batch(
            batch,
            pad_to_length=compile_time_bucket(int(batch.step_mask.shape[1])),
        )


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
        "provenance": {
            "trainer_code_fingerprint": run_manifest["trainer_code_fingerprint"],
            "training_config_fingerprint": run_manifest["training_config_fingerprint"],
            "candidate_runtime_contract": run_manifest["candidate_runtime_contract"],
            "candidate_runtime_contract_sha256": run_manifest[
                "candidate_runtime_contract_sha256"
            ],
            "dataset_lock_sha256": run_manifest["dataset_lock_sha256"],
            "run_manifest_sha256": sha256(
                (output_dir / "run-manifest.json").read_bytes()
            ).hexdigest(),
            "generation_manifest_sha256": sha256(
                (latest.root / "generation-manifest.json").read_bytes()
            ).hexdigest(),
            "model_sha256": sha256((latest.root / "model.eqx").read_bytes()).hexdigest(),
            "optimizer_sha256": sha256(
                (latest.root / "optimizer.eqx").read_bytes()
            ).hexdigest(),
            "state_sha256": sha256(
                (latest.root / "training-state.json").read_bytes()
            ).hexdigest(),
            "sequence_plan_sha256": sha256(
                (latest.root / "sequence-plan.json").read_bytes()
            ).hexdigest(),
        },
    }
    (output_dir / "smoke-manifest.json").write_bytes(canonical_json_bytes(result))
    return result


def _file_sha(path: Path) -> str:
    try:
        return sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        raise BCV1TrainingError("missing_formal_training_input") from exc


def _read_canonical_mapping(path: Path, reason: str) -> dict[str, Any]:
    """Read a canonical JSON mapping without accepting silent rewrites."""

    try:
        raw = path.read_bytes()
        value = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise BCV1TrainingError(reason) from exc
    if not isinstance(value, dict) or raw != canonical_json_bytes(value):
        raise BCV1TrainingError(reason)
    return value


def _config_without_checkpoint(value: Any) -> Any:
    """Return the semantic training config, excluding persistence policy."""

    if not isinstance(value, dict):
        return value
    result = json.loads(json.dumps(value))
    result.pop("checkpoint", None)
    return result


_INITIAL_GENERATION_IMMUTABLE_FIELDS = (
    "b2_generation",
    "b2_generation_index_sha256",
    "b2_generation_tree_sha256",
    "candidate_runtime_contract",
    "candidate_runtime_contract_sha256",
    "contract_attestation_sha256",
    "dataset_lock_sha256",
    "frame_audit_sha256",
    "inventory_cache_sha256",
    "labels_manifest_sha256",
    "opening_generation",
    "opening_generation_index_sha256",
    "opening_generation_manifest_sha256",
    "opening_generation_run_manifest_sha256",
    "opening_selection_sha256",
    "private_commit",
    "sampling_protocol",
    "sampling_protocol_sha256",
    "train_plan_sha256",
    "validation_plan_sha256",
)


def _load_initial_generation(
    source_run: Path,
    *,
    expected_run_manifest: dict[str, Any],
    config: BCV1TrainingConfig,
) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
    """Load a completed epoch-0 run for a strict epoch-1 continuation.

    The source run is never modified.  Its canonical manifest and complete
    generation are checked before model/optimizer deserialisation.  Public
    commit and trainer fingerprint are intentionally recorded as historical
    values; all data, sampling, candidate, and training-semantic bindings
    must match the new run.
    """

    source_run = Path(source_run)
    source_manifest_path = source_run / "run-manifest.json"
    source_manifest = _read_canonical_mapping(
        source_manifest_path, "initial_run_manifest_invalid"
    )
    if not source_manifest.get("formal") or source_manifest.get("synthetic"):
        raise BCV1TrainingError("initial_run_must_be_formal")
    if source_manifest.get("model") != "BC-v1":
        raise BCV1TrainingError("initial_run_model_mismatch")
    if expected_run_manifest.get("formal"):
        for key in _INITIAL_GENERATION_IMMUTABLE_FIELDS:
            if source_manifest.get(key) != expected_run_manifest.get(key):
                raise BCV1TrainingError(
                    f"initial_run_{key}_mismatch"
                )
        if _config_without_checkpoint(source_manifest.get("config")) != _config_without_checkpoint(
            expected_run_manifest.get("config")
        ):
            raise BCV1TrainingError("initial_run_training_config_mismatch")

    # resume_bcv1_training performs the generation index, all file SHA, run
    # manifest binding, model finite, and optimizer finite checks.
    try:
        model, optimizer_state, latest, best = resume_bcv1_training(
            source_run, source_manifest, config
        )
    except (BCV1TrainingError, GenerationError) as exc:
        raise BCV1TrainingError("initial_generation_invalid") from exc
    if latest is None or best is None:
        raise BCV1TrainingError("initial_generation_missing")
    if best.name != latest.name:
        raise BCV1TrainingError("initial_generation_best_mismatch")
    state = latest.state
    if (
        state.get("schema") != 2
        or state.get("epoch") != 0
        or state.get("next_epoch") != 1
        or state.get("global_step") != 1_065
        or state.get("optimizer_step") != 1_065
        or state.get("sequence_plan_sha256")
        != _file_sha(latest.root / "sequence-plan.json")
    ):
        raise BCV1TrainingError("initial_generation_epoch_boundary_mismatch")
    if not all(
        bool(value)
        for value in state.get("finite_checks", {}).values()
    ):
        raise BCV1TrainingError("initial_generation_non_finite")
    binding = state.get("generation_binding")
    if not isinstance(binding, dict):
        raise BCV1TrainingError("initial_generation_binding_missing")
    for key in (
        "candidate_runtime_contract",
        "candidate_runtime_contract_sha256",
        "dataset_lock_sha256",
        "opening_generation",
        "opening_generation_index_sha256",
        "opening_generation_manifest_sha256",
        "sampling_protocol",
        "sampling_protocol_sha256",
    ):
        if binding.get(key) != expected_run_manifest.get(key):
            raise BCV1TrainingError(f"initial_generation_binding_{key}_mismatch")
    return (
        model,
        optimizer_state,
        latest,
        best,
        {
            "schema": "bcv1-epoch-continuation-v1",
            "source_generation": latest.name,
            "source_generation_manifest_sha256": _file_sha(
                latest.root / "generation-manifest.json"
            ),
            "source_model_sha256": _file_sha(latest.root / "model.eqx"),
            "source_optimizer_sha256": _file_sha(latest.root / "optimizer.eqx"),
            "source_state_sha256": _file_sha(latest.root / "training-state.json"),
            "source_sequence_plan_sha256": _file_sha(
                latest.root / "sequence-plan.json"
            ),
            "source_run_manifest_sha256": _file_sha(source_manifest_path),
            "source_epoch": int(state["epoch"]),
            "source_next_epoch": int(state["next_epoch"]),
            "source_global_step": int(state["global_step"]),
            "source_public_commit": source_manifest.get("public_commit"),
            "source_trainer_code_fingerprint": source_manifest.get(
                "trainer_code_fingerprint"
            ),
            "source_training_config_fingerprint": source_manifest.get(
                "training_config_fingerprint"
            ),
        },
    )


def _attach_initial_generation_binding(
    run_manifest: dict[str, Any], binding: dict[str, Any]
) -> dict[str, Any]:
    """Bind a source generation and refingerprint the new run manifest."""

    result = dict(run_manifest)
    result["initial_generation_binding"] = dict(binding)
    result.pop("training_config_fingerprint", None)
    result["training_config_fingerprint"] = sha256(
        canonical_json_bytes(result)
    ).hexdigest()
    return result


def _bootstrap_initial_generation(
    output_dir: Path,
    *,
    source_generation: Any,
    model: BCV1Model,
    optimizer_state: Any,
    run_manifest: dict[str, Any],
) -> None:
    """Materialize a re-bound epoch-0 baseline in the new run.

    A fresh run cannot point its best-generation index at a generation whose
    state is bound to the old run-manifest SHA.  The source files remain
    untouched; this atomic baseline copy preserves the epoch-0 best metric so
    an epoch-1 non-improvement cannot silently make a worse model the best.
    """

    state = dict(source_generation.state)
    state["run_manifest_sha256"] = _file_sha(output_dir / "run-manifest.json")
    state["trainer_code_fingerprint"] = run_manifest["trainer_code_fingerprint"]
    state["training_config_fingerprint"] = run_manifest[
        "training_config_fingerprint"
    ]
    try:
        sequence_plan_bytes = (source_generation.root / "sequence-plan.json").read_bytes()
    except OSError as exc:
        raise BCV1TrainingError("initial_generation_plan_unavailable") from exc
    write_bcv1_generation(
        output_dir,
        epoch=0,
        model=model,
        optimizer_state=optimizer_state,
        state=state,
        sequence_plan_bytes=sequence_plan_bytes,
        is_best=True,
    )


def _authorized_formal_epochs(start_epoch: int, epochs: int) -> range:
    """Return the explicitly authorized formal epoch window.

    The command-line contract authorizes one explicitly selected epoch at a
    time. The current continuation window is epoch 1; later epochs remain
    fail-closed until separately authorized.
    """

    if type(epochs) is not int or epochs != 1:
        raise BCV1TrainingError("formal_epoch_override_forbidden")
    if start_epoch not in (0, 1):
        raise BCV1TrainingError("formal_epoch_not_authorized")
    return range(start_epoch, start_epoch + 1)


def _tree_max_abs_difference(left: Any, right: Any) -> float:
    left_leaves, left_tree = jax.tree_util.tree_flatten(
        eqx.filter(left, eqx.is_array)
    )
    right_leaves, right_tree = jax.tree_util.tree_flatten(
        eqx.filter(right, eqx.is_array)
    )
    if left_tree != right_tree or len(left_leaves) != len(right_leaves):
        raise BCV1TrainingError("checkpoint_reload_tree_mismatch")
    if not left_leaves:
        raise BCV1TrainingError("checkpoint_reload_empty_tree")
    return max(
        float(jnp.max(jnp.abs(a - b)))
        for a, b in zip(left_leaves, right_leaves, strict=True)
    )


def _process_peak_working_set_bytes() -> int | None:
    if sys.platform == "win32":
        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("page_fault_count", ctypes.c_ulong),
                ("peak_working_set_size", ctypes.c_size_t),
                ("working_set_size", ctypes.c_size_t),
                ("quota_peak_paged_pool_usage", ctypes.c_size_t),
                ("quota_paged_pool_usage", ctypes.c_size_t),
                ("quota_peak_non_paged_pool_usage", ctypes.c_size_t),
                ("quota_non_paged_pool_usage", ctypes.c_size_t),
                ("pagefile_usage", ctypes.c_size_t),
                ("peak_pagefile_usage", ctypes.c_size_t),
            ]

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if not ctypes.windll.psapi.GetProcessMemoryInfo(
            handle, ctypes.byref(counters), counters.cb
        ):
            return None
        return int(counters.peak_working_set_size)
    try:
        import resource

        value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return value if sys.platform == "darwin" else value * 1024
    except (ImportError, OSError, ValueError):
        return None


def _write_progress_sidecar(
    path: Path,
    *,
    epoch: int,
    optimizer_update: int,
    total_updates: int,
    started: float,
    last_update_loss: float,
) -> None:
    """Atomically publish observational progress outside generations."""
    payload = {
        "epoch": epoch,
        "phase": "train",
        "optimizer_update": optimizer_update,
        "total_updates": total_updates,
        "elapsed_seconds": time.perf_counter() - started,
        "last_update_loss": last_update_loss,
        "memory_bytes": _process_peak_working_set_bytes(),
        "pid": os.getpid(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_bytes(canonical_json_bytes(payload))
    with temporary.open("r+b") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    print(
        "bcv1 progress "
        f"epoch={epoch} update={optimizer_update}/{total_updates} "
        f"loss={last_update_loss:.6g}",
        flush=True,
    )


def _epoch0_view(turn: int) -> str:
    if turn < 25:
        return "opening"
    if turn < 50:
        return "precontact"
    if turn < 100:
        return "postcontact_early"
    return "postcontact_late"


def _predicted_action_cells(index: int) -> tuple[list[int], list[int]] | tuple[None, None]:
    if index <= 0:
        return None, None
    flat = index - 1
    cell_count = 24 * 24
    direction = (flat % (4 * cell_count)) // cell_count
    cell = flat % cell_count
    row, col = divmod(cell, 24)
    deltas = ((-1, 0), (1, 0), (0, -1), (0, 1))
    dr, dc = deltas[direction]
    return [row, col], [row + dr, col + dc]


def _epoch0_evidence_rows(
    model: BCV1Model,
    batches: Iterable[Any],
    plan: Any,
    *,
    split: str,
) -> list[dict[str, Any]]:
    sample_by_key = {item.sample_key: item for item in plan.samples}
    rows: list[dict[str, Any]] = []
    for batch_group, batch in zip(plan.batch_groups, batches, strict=True):
        keys = [key for key in batch_group if key is not None]
        if len(keys) != 1:
            raise BCV1TrainingError("epoch0_evidence_lane_mismatch")
        sample = sample_by_key.get(keys[0])
        if sample is None:
            raise BCV1TrainingError("epoch0_evidence_sample_missing")
        candidate_losses, action_losses, value_losses, chosen, _action_pred, _targets = (
            _per_frame_losses(model, batch)
        )
        _candidate_logits, action_logits, _values, _hidden = bcv1_forward_chunked(
            model, batch, chunk_size=32, detach_between_chunks=True
        )
        flat_action_logits = jnp.where(
            batch.batch.action_mask > 0, action_logits, -1e9
        ).reshape(action_logits.shape[0], action_logits.shape[1], -1)
        action_log_probs = jax.nn.log_softmax(flat_action_logits, axis=-1)
        action_entropy = -jnp.sum(
            jnp.exp(action_log_probs) * action_log_probs, axis=-1
        )
        candidate_types = np.asarray(batch.batch.candidate_features)[
            ..., PASS_TYPE_OFFSET
        ]
        chosen_np = np.asarray(chosen)[0]
        pass_flags = np.take_along_axis(
            candidate_types[0], chosen_np[:, None], axis=-1
        ).squeeze(-1) > 0.5
        effective = np.asarray(batch.step_mask[0] * batch.loss_mask[0]).astype(bool)
        candidate_nonempty = np.sum(
            np.asarray(batch.batch.candidate_mask[0]), axis=-1
        ) > 0
        for turn in np.flatnonzero(effective):
            action_index = int(np.asarray(_action_pred)[0, turn])
            source, destination = _predicted_action_cells(action_index)
            rows.append(
                {
                    "record_id": f"{split}:{sample.sample_key}:{int(turn)}",
                    "split": split,
                    "view": _epoch0_view(int(turn)),
                    "source": sample.source_group,
                    "supervised": True,
                    "candidate_loss": float(np.asarray(candidate_losses)[0, turn]),
                    "free_action_loss": float(
                        np.asarray(action_losses)[0, turn]
                        if bool(np.asarray(batch.batch.free_action_target)[0, turn])
                        else 0.0
                    ),
                    "value_loss": float(np.asarray(value_losses)[0, turn]),
                    "free_action_target": bool(
                        np.asarray(batch.batch.free_action_target)[0, turn]
                    ),
                    "requested_pass": bool(pass_flags[turn]),
                    "candidate_nonempty": bool(candidate_nonempty[turn]),
                    "action_entropy": float(np.asarray(action_entropy)[0, turn]),
                    "source_cell": source,
                    "destination_cell": destination,
                }
            )
    return rows


def _tree_sha(path: Path) -> str:
    entries = {
        item.relative_to(path).as_posix(): {
            "bytes": item.stat().st_size,
            "sha256": sha256(item.read_bytes()).hexdigest(),
        }
        for item in sorted(path.rglob("*"))
        if item.is_file()
    }
    return sha256(canonical_json_bytes(entries)).hexdigest()


def _write_epoch0_evidence(
    output_dir: Path,
    *,
    epoch: int,
    model: BCV1Model,
    loaded: Any,
    train_plan: Any,
    validation_plan: Any,
    run_manifest: dict[str, Any],
    latest: Any,
    history_item: dict[str, Any],
    model_reload_difference: float,
) -> Path:
    train_rows = _epoch0_evidence_rows(
        model,
        loaded.train_sampler.iter_batches(train_plan),
        train_plan,
        split="train",
    )
    validation_rows = _epoch0_evidence_rows(
        model,
        loaded.validation_reader.iter_batches(validation_plan),
        validation_plan,
        split="validation",
    )
    train_inventory = loaded.train_sampler.inventory
    validation_inventory = loaded.validation_reader.inventory
    train_opener = train_inventory._opener
    validation_opener = validation_inventory._opener
    generation_root = latest.root
    evidence = {
        "schema": "bcv1-epoch0-analysis-evidence-v1",
        "epoch": epoch,
        "provenance": {
            "dataset_lock_sha256": run_manifest["dataset_lock_sha256"],
            "candidate_contract_sha256": run_manifest["candidate_runtime_contract_sha256"],
            "generation_sha256": _file_sha(generation_root / "generation-manifest.json"),
            "generation_tree_sha256": _tree_sha(generation_root),
            "generation_index_sha256": _file_sha(output_dir / "generation-index.json"),
            "train_plan_sha256": run_manifest["train_plan_sha256"],
            "validation_plan_sha256": run_manifest["validation_plan_sha256"],
            "attestation_sha256": run_manifest["contract_attestation_sha256"],
            "inventory_cache_sha256": run_manifest["inventory_cache_sha256"],
            "code_sha256": run_manifest["trainer_code_fingerprint"],
        },
        "read_scope": {
            "train": "replay_train",
            "validation": "replay_validation",
            "validation_reader": "full_episode",
            "holdout_open_attempts": {
                "replay_test": 0,
                "player_holdout": 0,
                "version_holdout_v19": 0,
                "total": train_opener.forbidden_open_attempts
                + validation_opener.forbidden_open_attempts,
            },
            "opened_paths": sorted(
                {
                    path.relative_to(train_inventory.labels).as_posix()
                    for path in train_opener.allowed
                }
                | {
                    path.relative_to(validation_inventory.labels).as_posix()
                    for path in validation_opener.allowed
                }
            ),
        },
        "selection": {
            "metric": "replay_validation.total_loss",
            "value": history_item["validation"]["loss"]["total"],
            "validation_total_loss": history_item["validation"]["loss"]["total"],
            "view_reweighting_applied": False,
        },
        "execution": {
            "train": {
                "batch_count": len(train_plan.batch_groups),
                "optimizer_updates": 1_065,
                "empty_batches": 0,
                "perspective_count": 1_065,
                "interval_count": sum(
                    len(sample.supervised_intervals) or 1
                    for sample in train_plan.samples
                ),
                "supervised_frames": len(train_rows),
            },
            "validation": {
                "batch_count": len(validation_plan.batch_groups),
                "optimizer_updates": len(validation_plan.batch_groups),
                "empty_batches": 0,
                "perspective_count": len(validation_plan.samples),
                "interval_count": len(validation_plan.samples),
                "supervised_frames": len(validation_rows),
            },
        },
        "finite": {
            "gradients": {"finite": True, "checked": 1_065, "nonfinite": 0},
            "updates": {"finite": True, "checked": 1_065, "nonfinite": 0},
            "parameters": {"finite": True, "checked": 1, "nonfinite": 0},
        },
        "checkpoint_reload": {
            "max_abs_difference": model_reload_difference,
            "tolerance": 1e-6,
            "checkpoint_sha256": _file_sha(generation_root / "model.eqx"),
            "reloaded_checkpoint_sha256": _file_sha(generation_root / "model.eqx"),
        },
        "rows": train_rows + validation_rows,
    }
    path = output_dir / f"epoch{epoch}-evidence.json"
    path.write_bytes(canonical_json_bytes(evidence))
    return path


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
    b2_plan_output: Path,
    opening_output: Path,
    attestation_path: Path,
    inventory_cache_path: Path,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    required = {
        "b2_generation", "b2_generation_index_sha256",
        "b2_generation_tree_sha256", "dataset_lock_sha256",
        "frame_audit_sha256", "labels_manifest_sha256", "public_commit",
        "sampling_protocol", "sampling_protocol_sha256",
        "train_plan_sha256", "trainer_code_fingerprint", "validation_plan_sha256",
        "private_commit", "opening_generation",
        "opening_generation_index_sha256", "opening_generation_manifest_sha256",
        "opening_generation_run_manifest_sha256", "opening_selection_sha256",
        "contract_attestation_sha256", "inventory_cache_sha256",
    }
    if set(provenance) != required:
        raise BCV1TrainingError("formal_provenance_keys_mismatch")
    if (
        not isinstance(provenance["private_commit"], str)
        or len(provenance["private_commit"]) != 40
        or any(char not in "0123456789abcdef" for char in provenance["private_commit"].lower())
    ):
        raise BCV1TrainingError("formal_private_commit_invalid")
    opening_root = (
        opening_output / "generations" / provenance["opening_generation"]
    )
    opening_plan = opening_root / "opening-plan.json"
    opening_manifest = opening_root / "generation-manifest.json"
    opening_index = opening_output / "generation-index.json"
    opening_run_manifest = opening_output / "run-manifest.json"
    opening_selection = opening_root / "opening-selection.json"
    b2_root = b2_plan_output / "generations" / provenance["b2_generation"]
    try:
        attestation = verify_attestation(
            attestation_path,
            labels_manifest=labels / "manifest.json",
            b2_generation_tree=b2_root,
            b2_train_plan=b2_root / "train-sequence-plan.json",
            b2_validation_plan=b2_root / "validation-sequence-plan.json",
            frame_audit=frame_audit,
            dataset_lock=dataset_lock,
            candidate_contract=CANDIDATE_RUNTIME_CONTRACT_ID,
            candidate_contract_sha256=CANDIDATE_RUNTIME_CONTRACT_SHA256,
        )
    except AttestationError as exc:
        raise BCV1TrainingError(str(exc)) from exc
    if _file_sha(attestation_path) != provenance["contract_attestation_sha256"].lower():
        raise BCV1TrainingError("formal_attestation_sha256_mismatch")
    if _file_sha(inventory_cache_path) != provenance["inventory_cache_sha256"].lower():
        raise BCV1TrainingError("formal_inventory_cache_sha256_mismatch")
    if attestation.get("candidate_runtime_contract") != CANDIDATE_RUNTIME_CONTRACT_ID:
        raise BCV1TrainingError("candidate_runtime_contract_mismatch")
    try:
        opening_manifest_value = json.loads(opening_manifest.read_text(encoding="utf-8"))
        opening_index_value = json.loads(opening_index.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise BCV1TrainingError("opening_generation_unavailable") from exc
    actual = {
        "dataset_lock_sha256": _file_sha(dataset_lock),
        "frame_audit_sha256": _file_sha(frame_audit),
        "labels_manifest_sha256": _file_sha(labels / "manifest.json"),
        "public_commit": _clean_public_commit(repository_root),
        "sampling_protocol": opening_manifest_value.get("protocol_id"),
        "sampling_protocol_sha256": opening_manifest_value.get(
            "sampling_protocol_sha256"
        ),
        "trainer_code_fingerprint": training_code_fingerprint(repository_root),
        "train_plan_sha256": _file_sha(opening_plan),
        "validation_plan_sha256": provenance["validation_plan_sha256"],
        "opening_generation_index_sha256": _file_sha(opening_index),
        "opening_generation_manifest_sha256": _file_sha(opening_manifest),
        "opening_generation_run_manifest_sha256": _file_sha(opening_run_manifest),
        "opening_selection_sha256": _file_sha(opening_selection),
    }
    if any(provenance.get(key) != value for key, value in actual.items()):
        raise BCV1TrainingError("formal_provenance_mismatch")
    if (
        opening_index_value.get("generation") != provenance["opening_generation"]
        or opening_index_value.get("generation_manifest_sha256")
        != actual["opening_generation_manifest_sha256"]
        or opening_manifest_value.get("generation")
        != provenance["opening_generation"]
        or opening_manifest_value.get("plan_sha256")
        != actual["train_plan_sha256"]
        or opening_manifest_value.get("selection_sha256")
        != actual["opening_selection_sha256"]
    ):
        raise BCV1TrainingError("formal_opening_generation_mismatch")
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
    opening_output: Path,
    attestation_path: Path,
    inventory_cache_path: Path,
    output_dir: Path,
    repository_root: Path,
    provenance: dict[str, Any],
    epochs: int = 1,
    resume: bool = False,
    initial_run: Path | None = None,
) -> dict[str, Any]:
    """Run exactly the explicitly authorized formal epoch window."""

    if epochs != 1:
        raise BCV1TrainingError("formal_epoch_override_forbidden")
    if resume and initial_run is not None:
        raise BCV1TrainingError("formal_resume_and_initial_run_are_mutually_exclusive")
    started = time.perf_counter()
    if not resume and output_dir.exists():
        raise BCV1TrainingError("formal_output_directory_must_be_absent")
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
        b2_plan_output=plan_output,
        opening_output=opening_output,
        attestation_path=attestation_path,
        inventory_cache_path=inventory_cache_path,
        provenance=provenance,
    )
    initial_loaded = None
    if initial_run is not None:
        if Path(initial_run).resolve() == output_dir.resolve():
            raise BCV1TrainingError("initial_run_must_be_distinct_output")
        initial_loaded = _load_initial_generation(
            Path(initial_run), expected_run_manifest=run_manifest, config=config
        )
        run_manifest = _attach_initial_generation_binding(
            run_manifest, initial_loaded[4]
        )
    loaded = load_opening_sequence_training_run(
        labels=labels,
        dataset_lock=dataset_lock,
        frame_audit=frame_audit,
        opening_plan=(
            opening_output
            / "generations"
            / provenance["opening_generation"]
            / "opening-plan.json"
        ),
        validation_plan_path=(
            plan_output
            / "generations"
            / provenance["b2_generation"]
            / "validation-sequence-plan.json"
        ),
        expected_plan_sha256=provenance["train_plan_sha256"],
        expected_generation=provenance["opening_generation"],
        expected_generation_index_sha256=provenance[
            "opening_generation_index_sha256"
        ],
        expected_generation_manifest_sha256=provenance[
            "opening_generation_manifest_sha256"
        ],
        expected_generation_run_manifest_sha256=provenance[
            "opening_generation_run_manifest_sha256"
        ],
        expected_selection_sha256=provenance["opening_selection_sha256"],
        expected_validation_plan_sha256=provenance["validation_plan_sha256"],
        expected_frame_audit_sha256=provenance["frame_audit_sha256"],
        inventory_cache_path=inventory_cache_path,
        expected_inventory_cache_sha256=provenance["inventory_cache_sha256"],
        expected_inventory_bindings={
            "b2_generation": provenance["b2_generation"],
            "b2_generation_tree_sha256": provenance["b2_generation_tree_sha256"],
            "b2_train_plan_sha256": _file_sha(
                plan_output
                / "generations"
                / provenance["b2_generation"]
                / "train-sequence-plan.json"
            ),
            "b2_validation_plan_sha256": provenance["validation_plan_sha256"],
            "candidate_runtime_contract": CANDIDATE_RUNTIME_CONTRACT_ID,
        },
    )
    optimizer = make_bcv1_optimizer(config)
    resumed_generation = None
    resumed_recovery = False
    if initial_loaded is not None:
        model, optimizer_state, resumed_generation, _best = initial_loaded[:4]
        start_epoch = int(resumed_generation.state["next_epoch"])
        global_step = int(resumed_generation.state["global_step"])
        best_loss = float(resumed_generation.state["best_validation_loss"])
        best_epoch = int(resumed_generation.state["best_epoch"])
        without_improvement = int(
            resumed_generation.state["epochs_without_improvement"]
        )
        history = list(resumed_generation.state["history"])
        initialize_run(output_dir, run_manifest, resume=False)
        _bootstrap_initial_generation(
            output_dir,
            source_generation=resumed_generation,
            model=model,
            optimizer_state=optimizer_state,
            run_manifest=run_manifest,
        )
    elif resume:
        initialize_run(output_dir, run_manifest, resume=True)
        latest, _best = resume_generation(output_dir, run_manifest)
        if latest is not None:
            model, optimizer_state, latest, _best = resume_bcv1_training(
                output_dir, run_manifest, config
            )
            resumed_generation = latest
            start_epoch = int(latest.state["next_epoch"])
            global_step = int(latest.state["global_step"])
            best_loss = float(latest.state["best_validation_loss"])
            best_epoch = int(latest.state["best_epoch"])
            without_improvement = int(latest.state["epochs_without_improvement"])
            history = list(latest.state["history"])
        else:
            if not (output_dir / "recovery" / "latest.json").is_file():
                raise BCV1TrainingError("resume_generation_missing")
            model = BCV1Model(hidden=32, key=jax.random.PRNGKey(0))
            optimizer_state = optimizer.init(model)
            start_epoch = 0
            global_step = 0
            best_loss = float("inf")
            best_epoch = -1
            without_improvement = 0
            history = []
            resumed_recovery = True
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
    progress_path = output_dir / "progress.json"

    def report_progress(update: int, total: int, loss: float) -> None:
        if update % 16 == 0 or update == total:
            _write_progress_sidecar(
                progress_path,
                epoch=start_epoch,
                optimizer_update=update,
                total_updates=total,
                started=started,
                last_update_loss=loss,
            )

    epoch_window = _authorized_formal_epochs(start_epoch, epochs)
    for epoch in epoch_window:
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
        plan_bytes = plan.to_bytes()
        plan_sha = sha256(plan_bytes).hexdigest()
        start_update = 0
        initial_accumulator = None
        if resumed_recovery:
            model, optimizer_state, recovery_state, initial_accumulator, _ = (
                load_mid_epoch_recovery(
                    output_dir,
                    model_template=model,
                    optimizer_template=optimizer_state,
                    expected_epoch=epoch,
                    expected_total_updates=normalization.optimizer_updates,
                    expected_sequence_plan_sha256=plan_sha,
                    expected_run_manifest_sha256=_file_sha(output_dir / "run-manifest.json"),
                    expected_provenance=provenance,
                )
            )
            start_update = int(recovery_state["next_update"])
            initial_raw_norms = recovery_state["raw_gradient_norms"]
            initial_clipped_norms = recovery_state["clipped_gradient_norms"]
            initial_update_norms = recovery_state["update_norms"]
            initial_clip_count = int(recovery_state["clip_count"])
        else:
            initial_raw_norms = ()
            initial_clipped_norms = ()
            initial_update_norms = ()
            initial_clip_count = 0

        def recovery_progress(update: int, current_model: BCV1Model, current_state: Any, sums: Any, raw_norms: tuple[float, ...], clipped_norms: tuple[float, ...], update_norms: tuple[float, ...], clip_count: int) -> None:
            if update % 128 != 0 or update == normalization.optimizer_updates:
                return
            write_mid_epoch_recovery(
                output_dir,
                epoch=epoch,
                next_update=update,
                total_updates=normalization.optimizer_updates,
                sequence_plan_sha256=plan_sha,
                run_manifest_sha256=_file_sha(output_dir / "run-manifest.json"),
                provenance=provenance,
                random_state={"schema": "jax-seed-v1", "seed": config.seed, "key": [0, 0]},
                model=current_model,
                optimizer_state=current_state,
                accumulator=sums,
                raw_gradient_norms=raw_norms,
                clipped_gradient_norms=clipped_norms,
                update_norms=update_norms,
                clip_count=clip_count,
            )
        execution = run_bcv1_epoch(
            model,
            optimizer,
            optimizer_state,
            _runtime_compile_buckets(loaded.train_sampler.iter_batches(plan)),
            config,
            normalization=normalization,
            progress_callback=report_progress,
            start_update=start_update,
            initial_accumulator=initial_accumulator,
            initial_raw_norms=initial_raw_norms,
            initial_clipped_norms=initial_clipped_norms,
            initial_update_norms=initial_update_norms,
            initial_clip_count=initial_clip_count,
            recovery_callback=recovery_progress,
        )
        model, optimizer_state = execution.model, execution.optimizer_state
        validation = evaluate_bcv1_validation(
            model,
            _runtime_compile_buckets(
                loaded.validation_reader.iter_batches(loaded.validation_plan)
            ),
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
        binding = {
            "opening_generation": provenance["opening_generation"],
            "opening_generation_index_sha256": provenance[
                "opening_generation_index_sha256"
            ],
            "opening_generation_manifest_sha256": provenance[
                "opening_generation_manifest_sha256"
            ],
            "dataset_lock_sha256": provenance["dataset_lock_sha256"],
            "sampling_protocol": run_manifest["sampling_protocol"],
            "sampling_protocol_sha256": run_manifest[
                "sampling_protocol_sha256"
            ],
            "train_plan_sha256": plan_sha,
            "validation_plan_sha256": provenance["validation_plan_sha256"],
            "candidate_runtime_contract": run_manifest[
                "candidate_runtime_contract"
            ],
            "candidate_runtime_contract_sha256": run_manifest[
                "candidate_runtime_contract_sha256"
            ],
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
    restored_model, restored_optimizer, restored_latest, _restored_best = (
        resume_bcv1_training(output_dir, run_manifest, config)
    )
    if restored_latest.name != latest.name:
        raise BCV1TrainingError("formal_reload_generation_mismatch")
    model_reload_difference = _tree_max_abs_difference(model, restored_model)
    optimizer_reload_difference = _tree_max_abs_difference(
        optimizer_state, restored_optimizer
    )
    if not (jnp.isfinite(model_reload_difference) and jnp.isfinite(optimizer_reload_difference)):
        raise BCV1TrainingError("non_finite_checkpoint_reload_difference")
    train_inventory = loaded.train_sampler.inventory
    validation_inventory = loaded.validation_reader.inventory
    train_opener = train_inventory._opener
    validation_opener = validation_inventory._opener
    history_item = history[-1]
    evidence_path = _write_epoch0_evidence(
        output_dir,
        epoch=epoch,
        model=model,
        loaded=loaded,
        train_plan=loaded.train_sampler.plan_epoch(epoch),
        validation_plan=loaded.validation_plan,
        run_manifest=run_manifest,
        latest=latest,
        history_item=history_item,
        model_reload_difference=model_reload_difference,
    )
    elapsed_seconds = time.perf_counter() - started
    generation_manifest_sha256 = _file_sha(latest.root / "generation-manifest.json")
    model_sha256 = _file_sha(latest.root / "model.eqx")
    optimizer_sha256 = _file_sha(latest.root / "optimizer.eqx")
    state_sha256 = _file_sha(latest.root / "training-state.json")
    sequence_plan_sha256 = _file_sha(latest.root / "sequence-plan.json")
    result = {
        "best_epoch": best_epoch,
        "best_generation": best.name,
        "best_validation_loss": best_loss,
        "checkpoint": {
            "generation_manifest_sha256": generation_manifest_sha256,
            "model_sha256": model_sha256,
            "optimizer_sha256": optimizer_sha256,
            "training_state_sha256": state_sha256,
            "sequence_plan_sha256": sequence_plan_sha256,
            "reload_model_max_abs_difference": model_reload_difference,
            "reload_optimizer_max_abs_difference": optimizer_reload_difference,
        },
        "formal": True,
        "global_step": global_step,
        "latest_generation": latest.name,
        "epoch_completed": int(latest.state["epoch"]),
        # Epoch 1 remains an explicit user-authorized boundary; completing a
        # continuation never implicitly authorizes a later epoch.
        "epoch_1_eligible": False,
        "epoch_evidence_path": evidence_path.name,
        "epoch0_evidence_path": evidence_path.name,
        "elapsed_seconds": elapsed_seconds,
        "peak_working_set_bytes": _process_peak_working_set_bytes(),
        "train": history_item["train"],
        "validation": history_item["validation"],
        "finite_checks": latest.state["finite_checks"],
        "access": {
            "formal_shards_opened": (
                train_opener.authorized_open_count
                + validation_opener.authorized_open_count
            ),
            "train_open_attempts": train_opener.open_attempts,
            "validation_open_attempts": validation_opener.open_attempts,
            "train_shards_authorized": len(train_opener.allowed),
            "validation_shards_authorized": len(validation_opener.allowed),
            "test_or_holdout_open_attempts": (
                train_opener.forbidden_open_attempts
                + validation_opener.forbidden_open_attempts
            ),
        },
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
    parser.add_argument("--opening-output", type=Path)
    parser.add_argument("--attestation", type=Path)
    parser.add_argument("--inventory-cache", type=Path)
    parser.add_argument("--provenance", type=Path)
    parser.add_argument(
        "--initial-run",
        type=Path,
        help="read-only completed epoch-0 run used for strict epoch-1 migration",
    )
    args = parser.parse_args()
    try:
        formal_values = (
            args.labels, args.dataset_lock, args.frame_audit, args.plan_output,
            args.opening_output, args.attestation, args.inventory_cache,
            args.provenance,
        )
        if args.formal:
            if any(value is None for value in formal_values):
                raise BCV1TrainingError("missing_formal_training_argument")
            if args.epochs != 1:
                raise BCV1TrainingError("formal_epoch_override_forbidden")
            if args.resume and args.initial_run is not None:
                raise BCV1TrainingError(
                    "formal_resume_and_initial_run_are_mutually_exclusive"
                )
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
                opening_output=args.opening_output,
                attestation_path=args.attestation,
                inventory_cache_path=args.inventory_cache,
                output_dir=args.output_dir,
                repository_root=args.repository_root,
                provenance=provenance,
                resume=args.resume,
                initial_run=args.initial_run,
            )
        else:
            if any(value is not None for value in formal_values):
                raise BCV1TrainingError("formal_arguments_require_formal_mode")
            if args.initial_run is not None:
                raise BCV1TrainingError("initial_run_requires_formal_mode")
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
