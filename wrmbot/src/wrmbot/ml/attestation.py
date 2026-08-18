"""Contract-bound provenance attestations.

Attestations live beside immutable manifests.  This module never mutates an
attestation or the files it verifies; callers must provide the expected
digest values explicitly and a mismatch is always fatal.
"""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from typing import Any, Mapping

from .sequence import canonical_json_bytes


class AttestationError(ValueError):
    """Stable fail-closed error for missing or mismatched provenance."""


def _sha(path: Path, reason: str) -> str:
    try:
        if path.is_dir():
            entries = {
                item.relative_to(path).as_posix(): {
                    "bytes": item.stat().st_size,
                    "sha256": sha256(item.read_bytes()).hexdigest(),
                }
                for item in sorted(path.rglob("*"))
                if item.is_file()
            }
            return sha256(canonical_json_bytes(entries)).hexdigest()
        return sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        raise AttestationError(reason) from exc


def load_attestation(path: str | Path) -> dict[str, Any]:
    try:
        raw = Path(path).read_bytes()
        value = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise AttestationError("invalid_attestation") from exc
    if not isinstance(value, dict) or raw != canonical_json_bytes(value):
        raise AttestationError("invalid_attestation")
    return value


def verify_attestation(
    path: str | Path,
    *,
    labels_manifest: str | Path,
    b2_generation_tree: str | Path,
    b2_train_plan: str | Path,
    b2_validation_plan: str | Path,
    frame_audit: str | Path,
    dataset_lock: str | Path,
    candidate_contract: str,
    candidate_contract_sha256: str,
) -> dict[str, Any]:
    """Verify a sidecar against immutable files and return its value."""

    value = load_attestation(path)
    expected = {
        "labels_manifest_sha256": _sha(Path(labels_manifest), "missing_attested_labels"),
        "b2_generation_tree_sha256": _sha(Path(b2_generation_tree), "missing_attested_generation"),
        "b2_train_plan_sha256": _sha(Path(b2_train_plan), "missing_attested_train_plan"),
        "b2_validation_plan_sha256": _sha(Path(b2_validation_plan), "missing_attested_validation_plan"),
        "frame_audit_sha256": _sha(Path(frame_audit), "missing_attested_frame_audit"),
        "dataset_lock_sha256": _sha(Path(dataset_lock), "missing_attested_dataset_lock"),
        "candidate_runtime_contract": candidate_contract,
        "candidate_runtime_contract_sha256": candidate_contract_sha256,
    }
    for key, actual in expected.items():
        if value.get(key) != actual:
            raise AttestationError("attestation_mismatch")
    if value.get("schema") != "bcv1-contract-bound-attestation-v1":
        raise AttestationError("unsupported_attestation_schema")
    return value


__all__ = ["AttestationError", "load_attestation", "verify_attestation"]
