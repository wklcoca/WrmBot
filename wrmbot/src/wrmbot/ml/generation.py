"""Fail-closed transactional checkpoint generations shared by ML tools."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any, Callable, Mapping

from .sequence import canonical_json_bytes


GENERATION_INDEX_SCHEMA = 1
GENERATION_MANIFEST_SCHEMA = 1
PLAN_GENERATION_INDEX_SCHEMA = 1
PLAN_GENERATION_MANIFEST_SCHEMA = 1
Writer = Callable[[Path], None]


class GenerationError(ValueError):
    """Stable failure for an incomplete, mismatched, or tampered generation."""


@dataclass(frozen=True, slots=True)
class LoadedGeneration:
    name: str
    root: Path
    state: dict[str, Any]
    sequence_plan: dict[str, Any]
    manifest: dict[str, Any]


@dataclass(frozen=True, slots=True)
class LoadedPlanGeneration:
    name: str
    root: Path
    train_plan: dict[str, Any]
    validation_plan: dict[str, Any]
    manifest: dict[str, Any]


def _sha(path: Path) -> str:
    try:
        return sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        raise GenerationError("incomplete_generation") from exc


def _fsync(path: Path) -> None:
    try:
        with path.open("r+b") as handle:
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as exc:
        raise GenerationError("generation_fsync_failed") from exc


def _atomic_bytes(path: Path, value: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{path.name}-", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _atomic_json(path: Path, value: Any) -> None:
    _atomic_bytes(path, canonical_json_bytes(value))


def _replace_directory(source: Path, destination: Path) -> None:
    """Retry only transient Windows sharing violations during atomic publish."""

    for attempt in range(21):
        try:
            os.replace(source, destination)
            return
        except PermissionError as exc:
            if attempt == 20:
                raise GenerationError("generation_directory_replace_failed") from exc
            time.sleep(0.05)


def _read_canonical_json(path: Path, reason: str) -> dict[str, Any]:
    try:
        raw = path.read_bytes()
        value = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise GenerationError(reason) from exc
    if not isinstance(value, dict) or raw != canonical_json_bytes(value):
        raise GenerationError(reason)
    return value


def _read_plan_bytes(value: bytes, mode: str) -> dict[str, Any]:
    try:
        plan = json.loads(value.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise GenerationError("invalid_sequence_plan") from exc
    if (
        not isinstance(plan, dict)
        or plan.get("schema") not in (1, 2)
        or plan.get("mode") != mode
        or value != canonical_json_bytes(plan)
    ):
        raise GenerationError("invalid_sequence_plan")
    return plan


def _plan_binding(
    train_plan: Mapping[str, Any], validation_plan: Mapping[str, Any]
) -> dict[str, Any]:
    if train_plan.get("schema") != validation_plan.get("schema"):
        raise GenerationError("sequence_plan_binding_mismatch")
    keys = (
        "assignments_sha256",
        "batch_size",
        "dataset_lock_sha256",
        "frame_audit_sha256",
        "labels_manifest_sha256",
        "sampler_fingerprint",
        "tbptt_steps",
    )
    binding = {key: train_plan.get(key) for key in keys}
    if any(validation_plan.get(key) != value for key, value in binding.items()):
        raise GenerationError("sequence_plan_binding_mismatch")
    if train_plan.get("schema") == 2:
        for key in (
            "sampling_protocol",
            "sampling_protocol_sha256",
            "samples_per_epoch",
        ):
            binding[key] = train_plan.get(key)
        if any(validation_plan.get(key) != value for key, value in binding.items()):
            raise GenerationError("sequence_plan_binding_mismatch")
    if (
        any(value is None for value in binding.values())
        or not isinstance(train_plan.get("sample_keys_sha256"), str)
        or not isinstance(validation_plan.get("sample_keys_sha256"), str)
    ):
        raise GenerationError("invalid_sequence_plan")
    return binding


def _validate_plan_run_binding(
    run_manifest: Mapping[str, Any], binding: Mapping[str, Any]
) -> None:
    protocol_keys = (
        "sampling_protocol",
        "sampling_protocol_sha256",
        "samples_per_epoch",
    )
    run_has_protocol = any(key in run_manifest for key in protocol_keys)
    plan_has_protocol = "sampling_protocol" in binding
    if run_has_protocol != plan_has_protocol or (
        run_has_protocol
        and any(run_manifest.get(key) != binding.get(key) for key in protocol_keys)
    ):
        raise GenerationError("sequence_plan_run_protocol_mismatch")


def initialize_run(
    output_dir: str | Path,
    run_manifest: Mapping[str, Any],
    *,
    resume: bool,
) -> None:
    root = Path(output_dir)
    expected = dict(run_manifest)
    if expected.get("schema") != 1:
        raise GenerationError("invalid_run_manifest")
    path = root / "run-manifest.json"
    if resume:
        actual = _read_canonical_json(path, "missing_run_manifest")
        if "candidate_runtime_contract" in expected and (
            actual.get("candidate_runtime_contract")
            != expected.get("candidate_runtime_contract")
            or actual.get("candidate_runtime_contract_sha256")
            != expected.get("candidate_runtime_contract_sha256")
        ):
            raise GenerationError("candidate_runtime_contract_mismatch")
        if actual != expected:
            raise GenerationError("resume_run_manifest_mismatch")
        return
    if root.exists() and any(root.iterdir()):
        raise GenerationError("nonempty_generation_output")
    root.mkdir(parents=True, exist_ok=True)
    _atomic_json(path, expected)


def _read_index(root: Path) -> dict[str, Any] | None:
    path = root / "generation-index.json"
    if not path.is_file():
        return None
    value = _read_canonical_json(path, "invalid_generation_index")
    if (
        value.get("schema") != GENERATION_INDEX_SCHEMA
        or not isinstance(value.get("latest_generation"), str)
        or not isinstance(value.get("best_generation"), str)
    ):
        raise GenerationError("invalid_generation_index")
    return value


def load_generation(output_dir: str | Path, generation_name: str) -> LoadedGeneration:
    if Path(generation_name).name != generation_name or not generation_name.startswith("generation-"):
        raise GenerationError("invalid_generation_name")
    root = Path(output_dir) / "generations" / generation_name
    manifest = _read_canonical_json(
        root / "generation-manifest.json", "incomplete_generation"
    )
    state = _read_canonical_json(root / "training-state.json", "incomplete_generation")
    plan = _read_canonical_json(root / "sequence-plan.json", "incomplete_generation")
    expected = {
        "model_sha256": _sha(root / "model.eqx"),
        "optimizer_sha256": _sha(root / "optimizer.eqx"),
        "sequence_plan_sha256": _sha(root / "sequence-plan.json"),
        "state_sha256": _sha(root / "training-state.json"),
    }
    if (
        manifest.get("schema") != GENERATION_MANIFEST_SCHEMA
        or manifest.get("generation") != generation_name
        or any(manifest.get(key) != value for key, value in expected.items())
    ):
        raise GenerationError("generation_hash_mismatch")
    if state.get("sequence_plan_sha256") != expected["sequence_plan_sha256"]:
        raise GenerationError("generation_state_plan_mismatch")
    if plan.get("schema") == 2:
        binding = state.get("generation_binding")
        if (
            plan.get("mode") != "train"
            or state.get("schema") != 2
            or not isinstance(binding, dict)
            or manifest.get("generation_binding") != binding
            or binding.get("dataset_lock_sha256")
            != plan.get("dataset_lock_sha256")
            or binding.get("sampling_protocol")
            != plan.get("sampling_protocol")
            or binding.get("sampling_protocol_sha256")
            != plan.get("sampling_protocol_sha256")
            or binding.get("train_plan_sha256")
            != expected["sequence_plan_sha256"]
        ):
            raise GenerationError("generation_schema2_binding_mismatch")
    return LoadedGeneration(generation_name, root, state, plan, manifest)


def resume_generation(
    output_dir: str | Path,
    expected_run_manifest: Mapping[str, Any],
) -> tuple[LoadedGeneration | None, LoadedGeneration | None]:
    root = Path(output_dir)
    initialize_run(root, expected_run_manifest, resume=True)
    index = _read_index(root)
    if index is None:
        return None, None
    latest = load_generation(root, index["latest_generation"])
    best = load_generation(root, index["best_generation"])
    run_sha = _sha(root / "run-manifest.json")
    for loaded in (latest, best):
        if loaded.state.get("run_manifest_sha256") != run_sha:
            raise GenerationError("generation_run_manifest_mismatch")
    return latest, best


def _read_plan_index(root: Path) -> dict[str, Any] | None:
    path = root / "generation-index.json"
    if not path.is_file():
        return None
    value = _read_canonical_json(path, "invalid_plan_generation_index")
    if (
        value.get("schema") != PLAN_GENERATION_INDEX_SCHEMA
        or value.get("kind") != "sequence-plan"
        or not isinstance(value.get("generation"), str)
    ):
        raise GenerationError("invalid_plan_generation_index")
    return value


def load_plan_generation(
    output_dir: str | Path, generation_name: str
) -> LoadedPlanGeneration:
    if (
        Path(generation_name).name != generation_name
        or not generation_name.startswith("plan-generation-")
    ):
        raise GenerationError("invalid_plan_generation_name")
    output = Path(output_dir)
    root = output / "generations" / generation_name
    manifest = _read_canonical_json(
        root / "generation-manifest.json", "incomplete_plan_generation"
    )
    try:
        train_bytes = (root / "train-sequence-plan.json").read_bytes()
        validation_bytes = (root / "validation-sequence-plan.json").read_bytes()
    except OSError as exc:
        raise GenerationError("incomplete_plan_generation") from exc
    train_plan = _read_plan_bytes(train_bytes, "train")
    validation_plan = _read_plan_bytes(validation_bytes, "validation")
    binding = _plan_binding(train_plan, validation_plan)
    run_manifest = _read_canonical_json(
        output / "run-manifest.json", "missing_run_manifest"
    )
    _validate_plan_run_binding(run_manifest, binding)
    expected = {
        **binding,
        "kind": "sequence-plan",
        "run_manifest_sha256": _sha(output / "run-manifest.json"),
        "schema": PLAN_GENERATION_MANIFEST_SCHEMA,
        "train_plan_sha256": sha256(train_bytes).hexdigest(),
        "train_sample_keys_sha256": train_plan["sample_keys_sha256"],
        "validation_plan_sha256": sha256(validation_bytes).hexdigest(),
        "validation_sample_keys_sha256": validation_plan["sample_keys_sha256"],
    }
    digest = sha256(canonical_json_bytes(expected)).hexdigest()
    expected_name = f"plan-generation-{digest[:20]}"
    expected["generation"] = expected_name
    if generation_name != expected_name or manifest != expected:
        raise GenerationError("plan_generation_hash_mismatch")
    return LoadedPlanGeneration(
        generation_name, root, train_plan, validation_plan, manifest
    )


def stage_plan_generation(
    output_dir: str | Path,
    *,
    train_plan_bytes: bytes,
    validation_plan_bytes: bytes,
    interrupt_after: str | None = None,
) -> str:
    """Write a plan-only generation without making it authoritative."""

    allowed = {None, "train_plan", "validation_plan", "manifest", "directory"}
    if interrupt_after not in allowed:
        raise GenerationError("invalid_plan_generation_interrupt")
    if not isinstance(train_plan_bytes, bytes) or not isinstance(
        validation_plan_bytes, bytes
    ):
        raise GenerationError("invalid_sequence_plan_bytes")
    train_plan = _read_plan_bytes(train_plan_bytes, "train")
    validation_plan = _read_plan_bytes(validation_plan_bytes, "validation")
    binding = _plan_binding(train_plan, validation_plan)
    root = Path(output_dir)
    run_manifest = root / "run-manifest.json"
    run_value = _read_canonical_json(run_manifest, "missing_run_manifest")
    _validate_plan_run_binding(run_value, binding)
    if _read_plan_index(root) is not None:
        raise GenerationError("plan_generation_already_committed")

    generations = root / "generations"
    generations.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=".plan-generation-", dir=generations)
    )
    _atomic_bytes(temporary / "train-sequence-plan.json", train_plan_bytes)
    if interrupt_after == "train_plan":
        raise RuntimeError("plan_generation_interrupt_after_train_plan")
    _atomic_bytes(
        temporary / "validation-sequence-plan.json", validation_plan_bytes
    )
    if interrupt_after == "validation_plan":
        raise RuntimeError("plan_generation_interrupt_after_validation_plan")
    content = {
        **binding,
        "kind": "sequence-plan",
        "run_manifest_sha256": _sha(run_manifest),
        "schema": PLAN_GENERATION_MANIFEST_SCHEMA,
        "train_plan_sha256": sha256(train_plan_bytes).hexdigest(),
        "train_sample_keys_sha256": train_plan["sample_keys_sha256"],
        "validation_plan_sha256": sha256(validation_plan_bytes).hexdigest(),
        "validation_sample_keys_sha256": validation_plan[
            "sample_keys_sha256"
        ],
    }
    digest = sha256(canonical_json_bytes(content)).hexdigest()
    name = f"plan-generation-{digest[:20]}"
    content["generation"] = name
    _atomic_json(temporary / "generation-manifest.json", content)
    if interrupt_after == "manifest":
        raise RuntimeError("plan_generation_interrupt_after_manifest")
    destination = generations / name
    if destination.exists():
        existing = load_plan_generation(root, name)
        if existing.manifest != content:
            raise GenerationError("plan_generation_collision")
        shutil.rmtree(temporary)
    else:
        _replace_directory(temporary, destination)
    if interrupt_after == "directory":
        raise RuntimeError("plan_generation_interrupt_after_directory")
    load_plan_generation(root, name)
    return name


def commit_plan_generation(
    output_dir: str | Path, generation_name: str
) -> LoadedPlanGeneration:
    """Atomically make one previously staged plan generation authoritative."""

    root = Path(output_dir)
    if _read_plan_index(root) is not None:
        raise GenerationError("plan_generation_already_committed")
    loaded = load_plan_generation(root, generation_name)
    index = {
        "generation": generation_name,
        "kind": "sequence-plan",
        "schema": PLAN_GENERATION_INDEX_SCHEMA,
    }
    _atomic_json(root / "generation-index.json", index)
    return load_plan_generation(root, generation_name)


def resume_plan_generation(
    output_dir: str | Path,
    expected_run_manifest: Mapping[str, Any],
) -> LoadedPlanGeneration | None:
    root = Path(output_dir)
    initialize_run(root, expected_run_manifest, resume=True)
    index = _read_plan_index(root)
    if index is None:
        return None
    return load_plan_generation(root, index["generation"])


def write_generation(
    output_dir: str | Path,
    *,
    epoch: int,
    model_writer: Writer,
    optimizer_writer: Writer,
    state: Mapping[str, Any],
    sequence_plan_bytes: bytes,
    is_best: bool,
    interrupt_after: str | None = None,
) -> tuple[str, str]:
    allowed = {
        None, "model", "optimizer", "state", "plan", "manifest",
        "directory", "index",
    }
    if interrupt_after not in allowed:
        raise GenerationError("invalid_generation_interrupt")
    if type(epoch) is not int or epoch < 0 or type(is_best) is not bool:
        raise GenerationError("invalid_generation_request")
    root = Path(output_dir)
    run_manifest = root / "run-manifest.json"
    if not run_manifest.is_file():
        raise GenerationError("missing_run_manifest")
    if not isinstance(sequence_plan_bytes, bytes):
        raise GenerationError("invalid_sequence_plan_bytes")
    try:
        plan_value = json.loads(sequence_plan_bytes.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise GenerationError("invalid_sequence_plan") from exc
    if (
        not isinstance(plan_value, dict)
        or plan_value.get("schema") not in (1, 2)
        or sequence_plan_bytes != canonical_json_bytes(plan_value)
    ):
        raise GenerationError("invalid_sequence_plan")
    if plan_value.get("schema") == 2 and plan_value.get("mode") != "train":
        raise GenerationError("invalid_sequence_plan")
    sequence_plan_sha = sha256(sequence_plan_bytes).hexdigest()
    state_value = dict(state)
    if (
        state_value.get("epoch") != epoch
        or state_value.get("next_epoch") != epoch + 1
        or state_value.get("sequence_plan_sha256") != sequence_plan_sha
        or state_value.get("run_manifest_sha256") != _sha(run_manifest)
    ):
        raise GenerationError("generation_state_binding_mismatch")
    run_value = _read_canonical_json(run_manifest, "invalid_run_manifest")
    generation_binding = state_value.get("generation_binding")
    if plan_value.get("schema") == 2:
        if (
            state_value.get("schema") != 2
            or not isinstance(generation_binding, dict)
            or generation_binding.get("dataset_lock_sha256")
            != plan_value.get("dataset_lock_sha256")
            or generation_binding.get("sampling_protocol")
            != plan_value.get("sampling_protocol")
            or generation_binding.get("sampling_protocol_sha256")
            != plan_value.get("sampling_protocol_sha256")
            or generation_binding.get("train_plan_sha256")
            != sequence_plan_sha
            or run_value.get("dataset_lock_sha256")
            != plan_value.get("dataset_lock_sha256")
            or run_value.get("sampling_protocol")
            != plan_value.get("sampling_protocol")
            or run_value.get("sampling_protocol_sha256")
            != plan_value.get("sampling_protocol_sha256")
        ):
            raise GenerationError("generation_schema2_binding_mismatch")
    current_latest, current_best_loaded = resume_generation(root, run_value)
    if (
        (current_latest is None and epoch != 0)
        or (
            current_latest is not None
            and current_latest.state.get("next_epoch") != epoch
        )
    ):
        raise GenerationError("generation_epoch_discontinuity")
    current_best = (
        current_best_loaded.name if current_best_loaded is not None else None
    )
    generations = root / "generations"
    generations.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".generation-{epoch:04d}-", dir=generations))
    try:
        model_writer(temporary / "model.eqx")
        _fsync(temporary / "model.eqx")
        if interrupt_after == "model":
            raise RuntimeError("generation_interrupt_after_model")
        optimizer_writer(temporary / "optimizer.eqx")
        _fsync(temporary / "optimizer.eqx")
        if interrupt_after == "optimizer":
            raise RuntimeError("generation_interrupt_after_optimizer")
        _atomic_json(temporary / "training-state.json", state_value)
        if interrupt_after == "state":
            raise RuntimeError("generation_interrupt_after_state")
        _atomic_bytes(temporary / "sequence-plan.json", sequence_plan_bytes)
        if interrupt_after == "plan":
            raise RuntimeError("generation_interrupt_after_plan")
        content = {
            "epoch": epoch,
            "model_sha256": _sha(temporary / "model.eqx"),
            "optimizer_sha256": _sha(temporary / "optimizer.eqx"),
            "schema": GENERATION_MANIFEST_SCHEMA,
            "sequence_plan_sha256": _sha(temporary / "sequence-plan.json"),
            "state_sha256": _sha(temporary / "training-state.json"),
        }
        if plan_value.get("schema") == 2:
            content["generation_binding"] = generation_binding
        digest = sha256(canonical_json_bytes(content)).hexdigest()
        name = f"generation-{epoch:04d}-{digest[:16]}"
        content["generation"] = name
        _atomic_json(temporary / "generation-manifest.json", content)
        if interrupt_after == "manifest":
            raise RuntimeError("generation_interrupt_after_manifest")
        destination = generations / name
        if destination.exists():
            existing = load_generation(root, name)
            if existing.manifest != content:
                raise GenerationError("generation_collision")
            shutil.rmtree(temporary)
        else:
            _replace_directory(temporary, destination)
        if interrupt_after == "directory":
            raise RuntimeError("generation_interrupt_after_directory")
        best = name if is_best or current_best is None else current_best
        index = {
            "best_generation": best,
            "latest_generation": name,
            "schema": GENERATION_INDEX_SCHEMA,
        }
        _atomic_json(root / "generation-index.json", index)
        if interrupt_after == "index":
            raise RuntimeError("generation_interrupt_after_index")
        return name, best
    except Exception:
        raise
