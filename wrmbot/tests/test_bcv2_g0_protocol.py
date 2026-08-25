from __future__ import annotations

import json
from pathlib import Path

import pytest

from wrmbot.ml import (
    BCV2G0ContractError,
    bcv2_g0_contract,
    bcv2_g0_contract_fingerprint,
    build_bcv2_g0_index,
    build_bcv2_g0_manifest,
    build_bcv2_g0_sidecar,
    generation_id,
    verify_bcv2_g0_bundle,
    verify_bcv2_g0_contract,
    verify_bcv2_g0_index,
    verify_bcv2_g0_manifest,
    verify_bcv2_g0_sidecar,
    write_bcv2_g0_bundle,
)


PUBLIC_COMMIT = "a" * 40
IMPLEMENTATION_SHA = "b" * 64


def test_g0_contract_is_versioned_protocol_only_and_not_bcv1() -> None:
    first = bcv2_g0_contract()
    second = bcv2_g0_contract()
    assert first == second
    assert first["channel_schema"]["channel_count"] == 0
    assert first["channel_schema"]["features"] == []
    assert first["model_schema"]["checkpoint_compatibility"] == "none"
    assert first["candidate_runtime_contract"]["status"] == "not_bound"
    assert first["v1_interoperability"] == {
        "read_bcv1_assets": False,
        "write_bcv1_namespace": False,
        "fourteen_channel_input_allowed": False,
        "legacy_fingerprint_allowed": False,
    }
    assert bcv2_g0_contract_fingerprint() == first["contract_fingerprint"]
    verify_bcv2_g0_contract(first)


def test_g0_rejects_fourteen_channels_and_legacy_fingerprint() -> None:
    value = bcv2_g0_contract()
    value["channel_schema"]["channel_count"] = 14
    with pytest.raises(BCV2G0ContractError, match="contract_mismatch"):
        verify_bcv2_g0_contract(value)

    value = bcv2_g0_contract()
    value["v1_interoperability"]["legacy_fingerprint_allowed"] = True
    with pytest.raises(BCV2G0ContractError, match="contract_mismatch"):
        verify_bcv2_g0_contract(value)


def test_generation_namespace_and_rollback_are_same_generation_family() -> None:
    root = build_bcv2_g0_manifest()
    verify_bcv2_g0_manifest(root)
    child = build_bcv2_g0_manifest(
        sequence=1, parent_generation=root["generation"]["id"]
    )
    verify_bcv2_g0_manifest(child)
    assert child["generation"]["rollback"]["rollback_target"] == root[
        "generation"
    ]["id"]
    assert generation_id(0) == root["generation"]["id"]
    with pytest.raises(BCV2G0ContractError, match="generation_parent_discontinuity"):
        verify_bcv2_g0_manifest(
            build_bcv2_g0_manifest(
                sequence=2, parent_generation=root["generation"]["id"]
            )
        )


def test_manifest_index_sidecar_contracts_round_trip() -> None:
    manifest = build_bcv2_g0_manifest()
    index = build_bcv2_g0_index(manifest)
    sidecar = build_bcv2_g0_sidecar(
        manifest,
        index,
        public_commit=PUBLIC_COMMIT,
        implementation_fingerprint=IMPLEMENTATION_SHA,
    )
    verify_bcv2_g0_manifest(manifest)
    verify_bcv2_g0_index(index, manifest)
    verify_bcv2_g0_sidecar(
        sidecar,
        manifest,
        index,
        expected_public_commit=PUBLIC_COMMIT,
        expected_implementation_fingerprint=IMPLEMENTATION_SHA,
    )


def test_bundle_files_are_canonical_and_reloadable(tmp_path: Path) -> None:
    root = tmp_path / "synthetic-g0"
    paths = write_bcv2_g0_bundle(
        root,
        public_commit=PUBLIC_COMMIT,
        implementation_fingerprint=IMPLEMENTATION_SHA,
    )
    assert all(path.is_file() for path in paths)
    verify_bcv2_g0_bundle(
        root,
        expected_public_commit=PUBLIC_COMMIT,
        expected_implementation_fingerprint=IMPLEMENTATION_SHA,
    )
    for path in paths:
        raw = path.read_bytes()
        assert raw == (
            json.dumps(json.loads(raw), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + "\n"
        ).encode("utf-8")


@pytest.mark.parametrize("which", ["manifest", "index", "sidecar"])
def test_tampered_metadata_fails_closed(tmp_path: Path, which: str) -> None:
    root = tmp_path / "bundle"
    write_bcv2_g0_bundle(
        root,
        public_commit=PUBLIC_COMMIT,
        implementation_fingerprint=IMPLEMENTATION_SHA,
    )
    path = root / {
        "manifest": "manifest.json",
        "index": "generation-index.json",
        "sidecar": "attestation.json",
    }[which]
    value = json.loads(path.read_text(encoding="utf-8"))
    if which == "manifest":
        value["assets"]["train"] = ["fixture/not-a-real-asset"]
    elif which == "index":
        value["best_generation"] = "bcv2-g0-generation-0000-0000000000000000"
    else:
        value["holdout_open_attempts"] = 1
    path.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(BCV2G0ContractError):
        verify_bcv2_g0_bundle(root)


def test_wrong_commit_or_implementation_fails_closed(tmp_path: Path) -> None:
    root = tmp_path / "bundle"
    write_bcv2_g0_bundle(
        root,
        public_commit=PUBLIC_COMMIT,
        implementation_fingerprint=IMPLEMENTATION_SHA,
    )
    with pytest.raises(BCV2G0ContractError, match="public_commit_mismatch"):
        verify_bcv2_g0_bundle(root, expected_public_commit="c" * 40)
    with pytest.raises(BCV2G0ContractError, match="implementation_fingerprint_mismatch"):
        verify_bcv2_g0_bundle(root, expected_implementation_fingerprint="d" * 64)


def test_bundle_writer_and_checker_reject_unexpected_files(tmp_path: Path) -> None:
    root = tmp_path / "bundle"
    write_bcv2_g0_bundle(
        root,
        public_commit=PUBLIC_COMMIT,
        implementation_fingerprint=IMPLEMENTATION_SHA,
    )
    (root / "unexpected.bin").write_bytes(b"not a G0 metadata file")
    with pytest.raises(BCV2G0ContractError, match="unexpected_asset"):
        verify_bcv2_g0_bundle(root)
    with pytest.raises(BCV2G0ContractError, match="nonempty_bcv2_g0_bundle"):
        write_bcv2_g0_bundle(
            root,
            public_commit=PUBLIC_COMMIT,
            implementation_fingerprint=IMPLEMENTATION_SHA,
        )
