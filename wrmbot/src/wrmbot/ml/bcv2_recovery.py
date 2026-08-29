"""Atomic, synthetic-only BC-v2 update-boundary recovery snapshots."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Mapping

import equinox as eqx
import jax
import numpy as np

from .bcv2_model import BCV2Model, BCV2TrainingError, bcv2_parameter_sha256


BCV2_RECOVERY_SCHEMA = "bcv2-synthetic-recovery-v1"
BCV2_RECOVERY_PROTOCOL_VERSION = 1

# Keep this list in lock-step with ``bcv2_training._empty_aggregate``. A
# recovery snapshot is only useful when all loss denominators and history
# counters can be resumed without silently changing the epoch report.
_ACCUMULATOR_KEYS = (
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
    "optimizer_updates",
    "history_teacher_frames",
    "history_model_frames",
)
_ACCUMULATOR_INT_KEYS = frozenset(
    {"optimizer_updates", "history_teacher_frames", "history_model_frames"}
)


class BCV2RecoveryError(BCV2TrainingError):
    """Raised when a recovery snapshot is incomplete or fails its bindings."""


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("ascii")


def _file_sha256(path: Path, error: str) -> str:
    try:
        return sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        raise BCV2RecoveryError(error) from exc


def _write_bytes(path: Path, payload: bytes) -> None:
    with path.open("wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def _validate_counter(value: Any, name: str, *, allow_zero: bool = True) -> int:
    if type(value) is not int or (value < 0 if allow_zero else value < 1):
        raise BCV2RecoveryError(f"invalid_bcv2_recovery_{name}")
    return value


def _validate_accumulator(value: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != set(_ACCUMULATOR_KEYS):
        raise BCV2RecoveryError("invalid_bcv2_recovery_accumulator")
    result: dict[str, Any] = {}
    for key in _ACCUMULATOR_KEYS:
        item = value[key]
        if key in _ACCUMULATOR_INT_KEYS:
            if type(item) is not int or item < 0:
                raise BCV2RecoveryError("invalid_bcv2_recovery_accumulator_count")
            result[key] = item
            continue
        if type(item) not in (int, float) or not np.isfinite(float(item)):
            raise BCV2RecoveryError("non_finite_bcv2_recovery_accumulator")
        if float(item) < 0.0:
            raise BCV2RecoveryError("negative_bcv2_recovery_accumulator")
        result[key] = float(item)
    return result


def _validate_sha(value: Any, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise BCV2RecoveryError(f"invalid_bcv2_recovery_{name}")
    return value


def _assert_regular_file(path: Path, error: str) -> None:
    if not path.is_file() or path.is_symlink():
        raise BCV2RecoveryError(error)


def _finite_array_tree(value: Any) -> bool:
    """Check serializable numeric leaves before accepting a recovery state."""

    leaves = jax.tree_util.tree_leaves(eqx.filter(value, eqx.is_array))
    return all(bool(np.all(np.isfinite(np.asarray(leaf)))) for leaf in leaves)


def _optimizer_file_sha256(path: Path, error: str) -> str:
    return _file_sha256(path, error)


@dataclass(frozen=True, slots=True)
class BCV2RecoveryResult:
    model: BCV2Model
    optimizer_state: Any
    metadata: dict[str, Any]


def write_bcv2_recovery(
    destination: str | Path,
    *,
    model: BCV2Model,
    optimizer_state: Any,
    epoch: int,
    next_update: int,
    total_updates: int,
    global_step: int,
    config_sha256: str,
    accumulator: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically write a self-contained synthetic update-boundary snapshot."""

    if not isinstance(model, BCV2Model):
        raise BCV2RecoveryError("invalid_bcv2_recovery_model")
    if not _finite_array_tree(model) or not _finite_array_tree(optimizer_state):
        raise BCV2RecoveryError("non_finite_bcv2_recovery_state")
    epoch = _validate_counter(epoch, "epoch")
    next_update = _validate_counter(next_update, "next_update")
    total_updates = _validate_counter(total_updates, "total_updates", allow_zero=False)
    global_step = _validate_counter(global_step, "global_step")
    if next_update > total_updates:
        raise BCV2RecoveryError("recovery_update_exceeds_total")
    normalized_accumulator = _validate_accumulator(accumulator)
    if normalized_accumulator["optimizer_updates"] != next_update:
        raise BCV2RecoveryError("recovery_accumulator_update_mismatch")
    if global_step < next_update:
        raise BCV2RecoveryError("recovery_global_step_before_update")
    config_sha256 = _validate_sha(config_sha256, "config_sha256")
    target = Path(destination)
    if target.exists() or target.is_symlink():
        raise BCV2RecoveryError("recovery_destination_exists")
    parent = target.parent
    parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".bcv2-recovery-", dir=str(parent)))
    try:
        model_path = staging / "model.eqx"
        optimizer_path = staging / "optimizer.eqx"
        eqx.tree_serialise_leaves(str(model_path), model)
        eqx.tree_serialise_leaves(str(optimizer_path), optimizer_state)
        _assert_regular_file(model_path, "recovery_model_write_failed")
        _assert_regular_file(optimizer_path, "recovery_optimizer_write_failed")
        metadata = {
            "schema": BCV2_RECOVERY_SCHEMA,
            "version": BCV2_RECOVERY_PROTOCOL_VERSION,
            "epoch": epoch,
            "next_update": next_update,
            "total_updates": total_updates,
            "global_step": global_step,
            "config_sha256": config_sha256,
            "model_file": "model.eqx",
            "model_file_sha256": _file_sha256(model_path, "recovery_model_hash_failed"),
            "model_parameter_sha256": bcv2_parameter_sha256(model),
            "optimizer_file": "optimizer.eqx",
            "optimizer_file_sha256": _optimizer_file_sha256(
                optimizer_path, "recovery_optimizer_hash_failed"
            ),
            "accumulator": normalized_accumulator,
            "asset_boundary": {
                "synthetic": True,
                "real_assets_opened": 0,
                "holdout_open_attempts": 0,
            },
        }
        _write_bytes(staging / "recovery.json", _canonical_bytes(metadata))
        os.replace(str(staging), str(target))
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return metadata


def load_bcv2_recovery(
    source: str | Path,
    *,
    model_template: BCV2Model,
    optimizer_template: Any,
    expected_epoch: int | None = None,
    expected_next_update: int | None = None,
    expected_total_updates: int | None = None,
    expected_global_step: int | None = None,
    expected_config_sha256: str | None = None,
) -> BCV2RecoveryResult:
    """Validate and load a recovery snapshot into explicit templates."""

    if not isinstance(model_template, BCV2Model):
        raise BCV2RecoveryError("invalid_bcv2_recovery_model_template")
    root = Path(source)
    if not root.is_dir() or root.is_symlink():
        raise BCV2RecoveryError("recovery_directory_missing")
    try:
        names = {item.name for item in root.iterdir()}
    except OSError as exc:
        raise BCV2RecoveryError("recovery_directory_unreadable") from exc
    if names != {"recovery.json", "model.eqx", "optimizer.eqx"}:
        raise BCV2RecoveryError("recovery_directory_contents_mismatch")
    metadata_path = root / "recovery.json"
    _assert_regular_file(metadata_path, "recovery_metadata_missing")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BCV2RecoveryError("recovery_metadata_invalid") from exc
    if not isinstance(metadata, dict):
        raise BCV2RecoveryError("recovery_metadata_invalid")
    if metadata_path.read_bytes() != _canonical_bytes(metadata):
        raise BCV2RecoveryError("recovery_metadata_not_canonical")
    required = {
        "schema",
        "version",
        "epoch",
        "next_update",
        "total_updates",
        "global_step",
        "config_sha256",
        "model_file",
        "model_file_sha256",
        "model_parameter_sha256",
        "optimizer_file",
        "optimizer_file_sha256",
        "accumulator",
        "asset_boundary",
    }
    if set(metadata) != required:
        raise BCV2RecoveryError("recovery_metadata_keys_mismatch")
    if metadata["schema"] != BCV2_RECOVERY_SCHEMA or metadata["version"] != BCV2_RECOVERY_PROTOCOL_VERSION:
        raise BCV2RecoveryError("recovery_schema_mismatch")
    epoch = _validate_counter(metadata["epoch"], "epoch")
    next_update = _validate_counter(metadata["next_update"], "next_update")
    total_updates = _validate_counter(metadata["total_updates"], "total_updates", allow_zero=False)
    global_step = _validate_counter(metadata["global_step"], "global_step")
    if next_update > total_updates:
        raise BCV2RecoveryError("recovery_update_exceeds_total")
    accumulator = _validate_accumulator(metadata["accumulator"])
    if accumulator["optimizer_updates"] != next_update:
        raise BCV2RecoveryError("recovery_accumulator_update_mismatch")
    if global_step < next_update:
        raise BCV2RecoveryError("recovery_global_step_before_update")
    if expected_epoch is not None and epoch != expected_epoch:
        raise BCV2RecoveryError("recovery_epoch_mismatch")
    if expected_next_update is not None and next_update != expected_next_update:
        raise BCV2RecoveryError("recovery_next_update_mismatch")
    if expected_total_updates is not None and total_updates != expected_total_updates:
        raise BCV2RecoveryError("recovery_total_updates_mismatch")
    if expected_global_step is not None and global_step != expected_global_step:
        raise BCV2RecoveryError("recovery_global_step_mismatch")
    config_sha256 = _validate_sha(metadata["config_sha256"], "config_sha256")
    _validate_sha(metadata["model_file_sha256"], "model_file_sha256")
    _validate_sha(metadata["model_parameter_sha256"], "model_parameter_sha256")
    _validate_sha(metadata["optimizer_file_sha256"], "optimizer_file_sha256")
    if expected_config_sha256 is not None and config_sha256 != expected_config_sha256:
        raise BCV2RecoveryError("recovery_config_mismatch")
    boundary = metadata["asset_boundary"]
    if boundary != {
        "synthetic": True,
        "real_assets_opened": 0,
        "holdout_open_attempts": 0,
    }:
        raise BCV2RecoveryError("recovery_asset_boundary_mismatch")
    model_name = metadata["model_file"]
    optimizer_name = metadata["optimizer_file"]
    if model_name != "model.eqx" or optimizer_name != "optimizer.eqx":
        raise BCV2RecoveryError("recovery_file_name_mismatch")
    model_path = root / model_name
    optimizer_path = root / optimizer_name
    _assert_regular_file(model_path, "recovery_model_missing")
    _assert_regular_file(optimizer_path, "recovery_optimizer_missing")
    if _file_sha256(model_path, "recovery_model_hash_failed") != metadata["model_file_sha256"]:
        raise BCV2RecoveryError("recovery_model_hash_mismatch")
    if _optimizer_file_sha256(optimizer_path, "recovery_optimizer_hash_failed") != metadata["optimizer_file_sha256"]:
        raise BCV2RecoveryError("recovery_optimizer_hash_mismatch")
    try:
        model = eqx.tree_deserialise_leaves(str(model_path), model_template)
        optimizer_state = eqx.tree_deserialise_leaves(
            str(optimizer_path), optimizer_template
        )
    except (OSError, ValueError, TypeError) as exc:
        raise BCV2RecoveryError("recovery_deserialize_failed") from exc
    if not _finite_array_tree(model) or not _finite_array_tree(optimizer_state):
        raise BCV2RecoveryError("non_finite_bcv2_recovery_state")
    if bcv2_parameter_sha256(model) != metadata["model_parameter_sha256"]:
        raise BCV2RecoveryError("recovery_model_parameter_hash_mismatch")
    metadata["accumulator"] = accumulator
    return BCV2RecoveryResult(
        model=model,
        optimizer_state=optimizer_state,
        metadata=metadata,
    )


__all__ = [
    "BCV2_RECOVERY_PROTOCOL_VERSION",
    "BCV2_RECOVERY_SCHEMA",
    "BCV2RecoveryError",
    "BCV2RecoveryResult",
    "load_bcv2_recovery",
    "write_bcv2_recovery",
]
