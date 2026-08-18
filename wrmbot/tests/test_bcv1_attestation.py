from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import pytest

from wrmbot.ml import AttestationError, canonical_json_bytes, verify_attestation


def _write(path: Path, value: bytes) -> str:
    path.write_bytes(value)
    return sha256(value).hexdigest()


def test_attestation_binds_every_immutable_input(tmp_path: Path) -> None:
    files = {}
    for name in ("labels", "generation", "train", "validation", "audit", "lock"):
        files[name] = tmp_path / name
    hashes = {name: _write(path, name.encode()) for name, path in files.items()}
    value = {
        "b2_generation_tree_sha256": hashes["generation"],
        "b2_train_plan_sha256": hashes["train"],
        "b2_validation_plan_sha256": hashes["validation"],
        "candidate_runtime_contract": "candidate-runtime-contract-v1",
        "candidate_runtime_contract_sha256": "a" * 64,
        "dataset_lock_sha256": hashes["lock"],
        "frame_audit_sha256": hashes["audit"],
        "labels_manifest_sha256": hashes["labels"],
        "schema": "bcv1-contract-bound-attestation-v1",
    }
    path = tmp_path / "attestation.json"
    path.write_bytes(canonical_json_bytes(value))
    assert verify_attestation(
        path,
        labels_manifest=files["labels"],
        b2_generation_tree=files["generation"],
        b2_train_plan=files["train"],
        b2_validation_plan=files["validation"],
        frame_audit=files["audit"],
        dataset_lock=files["lock"],
        candidate_contract="candidate-runtime-contract-v1",
        candidate_contract_sha256="a" * 64,
    ) == value
    value["dataset_lock_sha256"] = "0" * 64
    path.write_bytes(canonical_json_bytes(value))
    with pytest.raises(AttestationError, match="attestation_mismatch"):
        verify_attestation(
            path,
            labels_manifest=files["labels"],
            b2_generation_tree=files["generation"],
            b2_train_plan=files["train"],
            b2_validation_plan=files["validation"],
            frame_audit=files["audit"],
            dataset_lock=files["lock"],
            candidate_contract="candidate-runtime-contract-v1",
            candidate_contract_sha256="a" * 64,
        )
    value["dataset_lock_sha256"] = hashes["lock"]
    value["candidate_runtime_contract_sha256"] = "b" * 64
    path.write_bytes(canonical_json_bytes(value))
    with pytest.raises(AttestationError, match="attestation_mismatch"):
        verify_attestation(
            path,
            labels_manifest=files["labels"],
            b2_generation_tree=files["generation"],
            b2_train_plan=files["train"],
            b2_validation_plan=files["validation"],
            frame_audit=files["audit"],
            dataset_lock=files["lock"],
            candidate_contract="candidate-runtime-contract-v1",
            candidate_contract_sha256="a" * 64,
        )
