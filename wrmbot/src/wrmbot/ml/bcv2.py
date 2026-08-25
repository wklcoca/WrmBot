"""BC-v2-G0 protocol-only contracts.

G0 deliberately has no model, sampler, or data-loader implementation.  It
defines a versioned namespace in which later BC-v2 generations can be
developed without making BC-v1 assets writable or implicitly compatible.
Every public helper in this module is synthetic-metadata only: it reads or
writes JSON metadata supplied by the caller and never discovers replay,
labels, checkpoints, or holdout files.
"""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Mapping


BCV2_G0_CONTRACT_SCHEMA = "wrmbot.bcv2.g0.contract.v1"
BCV2_G0_MANIFEST_SCHEMA = "wrmbot.bcv2.g0.manifest.v1"
BCV2_G0_SIDECAR_SCHEMA = "wrmbot.bcv2.g0.attestation.v1"
BCV2_G0_INDEX_SCHEMA = "wrmbot.bcv2.g0.generation-index.v1"
BCV2_G0_PROTOCOL_ID = "bcv2-g0-protocol-v1"
BCV2_G0_CHANNEL_SCHEMA = "bcv2-g0-channel-schema-v1"
BCV2_G0_MODEL_SCHEMA = "bcv2-g0-model-schema-v1"
BCV2_G0_GENERATION_NAMESPACE = "bcv2-g0"

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_HEX40 = re.compile(r"^[0-9a-f]{40}$")
_GENERATION = re.compile(r"^bcv2-g0-generation-[0-9]{4}-[0-9a-f]{16}$")


class BCV2G0ContractError(ValueError):
    """Stable fail-closed error for an invalid or mixed G0 bundle."""


def _canonical_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def _sha(value: Any) -> str:
    return sha256(_canonical_bytes(value)).hexdigest()


def _file_sha(path: Path, reason: str) -> str:
    try:
        return sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        raise BCV2G0ContractError(reason) from exc


def _require_sha(value: Any, reason: str) -> str:
    if not isinstance(value, str) or _HEX64.fullmatch(value) is None:
        raise BCV2G0ContractError(reason)
    return value


def _require_commit(value: Any, reason: str) -> str:
    if not isinstance(value, str) or _HEX40.fullmatch(value) is None:
        raise BCV2G0ContractError(reason)
    return value


def _require_exact(value: Mapping[str, Any], keys: set[str], reason: str) -> None:
    if set(value) != keys:
        raise BCV2G0ContractError(reason)


def _channel_schema_without_fingerprint() -> dict[str, Any]:
    # G0 is a protocol/data-pipeline generation.  A zero-channel model schema
    # is intentional: it prevents a BC-v1 14-channel tensor from being
    # silently treated as a BC-v2 model input before G1 defines one.
    return {
        "schema": BCV2_G0_CHANNEL_SCHEMA,
        "version": 1,
        "channel_count": 0,
        "features": [],
        "kind": "protocol_only_no_model_input",
    }


def _model_schema_without_fingerprint(channel_fingerprint: str) -> dict[str, Any]:
    return {
        "schema": BCV2_G0_MODEL_SCHEMA,
        "version": 1,
        "model_id": "BC-v2-G0-protocol-only",
        "input_channel_schema_sha256": channel_fingerprint,
        "behavior_change": False,
        "checkpoint_compatibility": "none",
        "training_implemented": False,
    }


def _protocol_without_fingerprint(
    channel_fingerprint: str, model_fingerprint: str
) -> dict[str, Any]:
    return {
        "schema": BCV2_G0_CONTRACT_SCHEMA,
        "protocol_id": BCV2_G0_PROTOCOL_ID,
        "generation_namespace": BCV2_G0_GENERATION_NAMESPACE,
        "channel_schema_sha256": channel_fingerprint,
        "model_schema_sha256": model_fingerprint,
        "training_math": "not_defined_in_g0",
        "sampler": "not_defined_in_g0",
        "candidate_runtime": "not_bound_in_g0",
        "asset_mode": "synthetic_fixture_only",
    }


def bcv2_g0_contract() -> dict[str, Any]:
    """Return the canonical immutable G0 contract.

    The returned mapping is newly allocated on every call.  G0 has no
    checkpoint or dataset binding; later generations must define their own
    contract rather than adding fields to this one.
    """

    channel = _channel_schema_without_fingerprint()
    channel["fingerprint"] = _sha(channel)
    model = _model_schema_without_fingerprint(channel["fingerprint"])
    model["fingerprint"] = _sha(model)
    protocol = _protocol_without_fingerprint(
        channel["fingerprint"], model["fingerprint"]
    )
    protocol["protocol_fingerprint"] = _sha(protocol)
    contract = {
        **protocol,
        "channel_schema": channel,
        "model_schema": model,
        "candidate_runtime_contract": {
            "status": "not_bound",
            "contract_id": None,
            "sha256": None,
        },
        "v1_interoperability": {
            "read_bcv1_assets": False,
            "write_bcv1_namespace": False,
            "fourteen_channel_input_allowed": False,
            "legacy_fingerprint_allowed": False,
        },
    }
    contract["contract_fingerprint"] = _sha(contract)
    return contract


def bcv2_g0_contract_fingerprint() -> str:
    return bcv2_g0_contract()["contract_fingerprint"]


def generation_id(
    sequence: int,
    *,
    parent_generation: str | None = None,
    contract_fingerprint: str | None = None,
) -> str:
    """Create a deterministic G0 generation name without touching the FS."""

    if type(sequence) is not int or sequence < 0:
        raise BCV2G0ContractError("invalid_generation_sequence")
    if parent_generation is not None and _GENERATION.fullmatch(parent_generation) is None:
        raise BCV2G0ContractError("invalid_parent_generation")
    contract_sha = contract_fingerprint or bcv2_g0_contract_fingerprint()
    _require_sha(contract_sha, "invalid_contract_fingerprint")
    if sequence == 0 and parent_generation is not None:
        raise BCV2G0ContractError("root_generation_has_parent")
    if sequence > 0 and parent_generation is None:
        raise BCV2G0ContractError("nonroot_generation_missing_parent")
    identity = {
        "namespace": BCV2_G0_GENERATION_NAMESPACE,
        "sequence": sequence,
        "parent_generation": parent_generation,
        "contract_fingerprint": contract_sha,
    }
    return f"{BCV2_G0_GENERATION_NAMESPACE}-generation-{sequence:04d}-{_sha(identity)[:16]}"


def _generation_metadata(
    sequence: int, parent_generation: str | None, contract_sha: str
) -> dict[str, Any]:
    current = generation_id(
        sequence, parent_generation=parent_generation, contract_fingerprint=contract_sha
    )
    return {
        "namespace": BCV2_G0_GENERATION_NAMESPACE,
        "id": current,
        "sequence": sequence,
        "status": "synthetic_protocol_only",
        "rollback": {
            "parent_generation": parent_generation,
            "rollback_target": parent_generation,
            "cross_namespace_allowed": False,
            "bcv1_fallback": "forbidden",
        },
    }


def build_bcv2_g0_manifest(
    *, sequence: int = 0, parent_generation: str | None = None
) -> dict[str, Any]:
    """Build a synthetic-only manifest for a protocol generation."""

    contract = bcv2_g0_contract()
    return {
        "schema": BCV2_G0_MANIFEST_SCHEMA,
        "contract_fingerprint": contract["contract_fingerprint"],
        "protocol_id": contract["protocol_id"],
        "protocol_fingerprint": contract["protocol_fingerprint"],
        "generation": _generation_metadata(
            sequence, parent_generation, contract["contract_fingerprint"]
        ),
        "assets": {
            "mode": "synthetic_fixture_only",
            "train": [],
            "validation": [],
            "test": [],
            "player_holdout": [],
            "version_holdout_v19": [],
        },
        "data_access": {
            "allowed_slices": [],
            "train_open_attempts": 0,
            "validation_open_attempts": 0,
            "test_open_attempts": 0,
            "player_holdout_open_attempts": 0,
            "version_holdout_v19_open_attempts": 0,
        },
        "model": {
            "status": "not_implemented",
            "checkpoint_compatibility": "none",
            "model_behavior_changed": False,
        },
    }


def manifest_sha256(manifest: Mapping[str, Any]) -> str:
    return _sha(dict(manifest))


def build_bcv2_g0_index(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Build an in-memory generation index; no generation files are created."""

    verify_bcv2_g0_manifest(manifest)
    generation = manifest["generation"]
    return {
        "schema": BCV2_G0_INDEX_SCHEMA,
        "namespace": BCV2_G0_GENERATION_NAMESPACE,
        "contract_fingerprint": manifest["contract_fingerprint"],
        "manifest_sha256": manifest_sha256(manifest),
        "latest_generation": generation["id"],
        "best_generation": generation["id"],
        "rollback_generation": generation["rollback"]["rollback_target"],
    }


def index_sha256(index: Mapping[str, Any]) -> str:
    return _sha(dict(index))


def build_bcv2_g0_sidecar(
    manifest: Mapping[str, Any],
    index: Mapping[str, Any],
    *,
    public_commit: str,
    implementation_fingerprint: str,
) -> dict[str, Any]:
    """Create a sidecar binding only synthetic metadata and code provenance."""

    verify_bcv2_g0_manifest(manifest)
    verify_bcv2_g0_index(index, manifest)
    _require_commit(public_commit, "invalid_public_commit")
    _require_sha(implementation_fingerprint, "invalid_implementation_fingerprint")
    return {
        "schema": BCV2_G0_SIDECAR_SCHEMA,
        "contract_fingerprint": manifest["contract_fingerprint"],
        "manifest_sha256": manifest_sha256(manifest),
        "generation_index_sha256": index_sha256(index),
        "public_commit": public_commit,
        "implementation_fingerprint": implementation_fingerprint,
        "asset_mode": "synthetic_fixture_only",
        "holdout_open_attempts": 0,
        "private_asset_paths": [],
    }


def verify_bcv2_g0_contract(value: Mapping[str, Any]) -> None:
    """Validate the complete immutable G0 contract structure."""

    expected = bcv2_g0_contract()
    if not isinstance(value, Mapping):
        raise BCV2G0ContractError("invalid_bcv2_g0_contract")
    if dict(value) != expected:
        # A field addition is deliberately not accepted: future generations
        # need a new schema/fingerprint instead of mutating G0 in place.
        raise BCV2G0ContractError("bcv2_g0_contract_mismatch")
    if value.get("channel_schema", {}).get("channel_count") != 0:
        raise BCV2G0ContractError("bcv2_g0_fourteen_channel_mismatch")
    if value.get("v1_interoperability", {}).get("read_bcv1_assets"):
        raise BCV2G0ContractError("bcv1_asset_mixing_forbidden")


def verify_bcv2_g0_manifest(manifest: Mapping[str, Any]) -> None:
    if not isinstance(manifest, Mapping):
        raise BCV2G0ContractError("invalid_bcv2_g0_manifest")
    if manifest.get("schema") != BCV2_G0_MANIFEST_SCHEMA:
        raise BCV2G0ContractError("unsupported_bcv2_g0_manifest")
    verify_bcv2_g0_contract(bcv2_g0_contract())
    if set(manifest) != {
        "schema",
        "contract_fingerprint",
        "protocol_id",
        "protocol_fingerprint",
        "generation",
        "assets",
        "data_access",
        "model",
    }:
        raise BCV2G0ContractError("invalid_bcv2_g0_manifest")
    if manifest.get("contract_fingerprint") != bcv2_g0_contract_fingerprint():
        raise BCV2G0ContractError("bcv2_g0_contract_mismatch")
    if manifest.get("protocol_id") != BCV2_G0_PROTOCOL_ID or manifest.get(
        "protocol_fingerprint"
    ) != bcv2_g0_contract()["protocol_fingerprint"]:
        raise BCV2G0ContractError("bcv2_g0_protocol_mismatch")
    assets = manifest.get("assets")
    if not isinstance(assets, Mapping) or set(assets) != {
        "mode", "train", "validation", "test", "player_holdout", "version_holdout_v19"
    } or assets.get("mode") != "synthetic_fixture_only":
        raise BCV2G0ContractError("bcv2_g0_real_assets_forbidden")
    for key in ("train", "validation", "test", "player_holdout", "version_holdout_v19"):
        if assets.get(key) != []:
            raise BCV2G0ContractError("bcv2_g0_asset_reference_forbidden")
    access = manifest.get("data_access")
    if not isinstance(access, Mapping) or set(access) != {
        "allowed_slices",
        "train_open_attempts",
        "validation_open_attempts",
        "test_open_attempts",
        "player_holdout_open_attempts",
        "version_holdout_v19_open_attempts",
    } or access.get("allowed_slices") != []:
        raise BCV2G0ContractError("bcv2_g0_data_access_forbidden")
    for key in (
        "train_open_attempts",
        "validation_open_attempts",
        "test_open_attempts",
        "player_holdout_open_attempts",
        "version_holdout_v19_open_attempts",
    ):
        if access.get(key) != 0:
            raise BCV2G0ContractError("bcv2_g0_data_access_forbidden")
    generation = manifest.get("generation")
    if not isinstance(generation, Mapping):
        raise BCV2G0ContractError("invalid_bcv2_g0_generation")
    required = {"namespace", "id", "sequence", "status", "rollback"}
    _require_exact(generation, required, "invalid_bcv2_g0_generation")
    if generation.get("namespace") != BCV2_G0_GENERATION_NAMESPACE or _GENERATION.fullmatch(
        str(generation.get("id"))
    ) is None:
        raise BCV2G0ContractError("invalid_bcv2_g0_generation")
    sequence = generation.get("sequence")
    if type(sequence) is not int or sequence < 0:
        raise BCV2G0ContractError("invalid_generation_sequence")
    rollback = generation.get("rollback")
    if not isinstance(rollback, Mapping):
        raise BCV2G0ContractError("invalid_bcv2_g0_rollback")
    if set(rollback) != {
        "parent_generation",
        "rollback_target",
        "cross_namespace_allowed",
        "bcv1_fallback",
    }:
        raise BCV2G0ContractError("invalid_bcv2_g0_rollback")
    parent = rollback.get("parent_generation")
    if parent is not None and _GENERATION.fullmatch(str(parent)) is None:
        raise BCV2G0ContractError("invalid_parent_generation")
    if sequence == 0 and parent is not None:
        raise BCV2G0ContractError("root_generation_has_parent")
    if sequence > 0 and (
        parent is None or int(str(parent).split("-")[-2]) != sequence - 1
    ):
        raise BCV2G0ContractError("generation_parent_discontinuity")
    if rollback.get("rollback_target") != parent or rollback.get("cross_namespace_allowed") is not False:
        raise BCV2G0ContractError("cross_namespace_rollback_forbidden")
    if rollback.get("bcv1_fallback") != "forbidden":
        raise BCV2G0ContractError("bcv1_fallback_forbidden")
    if generation_id(
        sequence,
        parent_generation=parent,
        contract_fingerprint=manifest["contract_fingerprint"],
    ) != generation["id"]:
        raise BCV2G0ContractError("generation_id_mismatch")
    model = manifest.get("model")
    if not isinstance(model, Mapping) or model != {
        "status": "not_implemented",
        "checkpoint_compatibility": "none",
        "model_behavior_changed": False,
    }:
        raise BCV2G0ContractError("bcv2_g0_model_binding_forbidden")


def verify_bcv2_g0_index(index: Mapping[str, Any], manifest: Mapping[str, Any]) -> None:
    verify_bcv2_g0_manifest(manifest)
    if not isinstance(index, Mapping) or set(index) != {
        "schema",
        "namespace",
        "contract_fingerprint",
        "manifest_sha256",
        "latest_generation",
        "best_generation",
        "rollback_generation",
    }:
        raise BCV2G0ContractError("invalid_bcv2_g0_index")
    if index.get("schema") != BCV2_G0_INDEX_SCHEMA or index.get(
        "namespace"
    ) != BCV2_G0_GENERATION_NAMESPACE:
        raise BCV2G0ContractError("invalid_bcv2_g0_index")
    if index.get("manifest_sha256") != manifest_sha256(manifest):
        raise BCV2G0ContractError("generation_manifest_sha_mismatch")
    if index.get("contract_fingerprint") != manifest.get("contract_fingerprint"):
        raise BCV2G0ContractError("bcv2_g0_index_contract_mismatch")
    generation = manifest["generation"]
    if index.get("latest_generation") != generation["id"] or index.get(
        "best_generation"
    ) != generation["id"] or index.get("rollback_generation") != generation[
        "rollback"
    ]["rollback_target"]:
        raise BCV2G0ContractError("bcv2_g0_index_generation_mismatch")


def verify_bcv2_g0_sidecar(
    sidecar: Mapping[str, Any], manifest: Mapping[str, Any], index: Mapping[str, Any],
    *, expected_public_commit: str | None = None,
    expected_implementation_fingerprint: str | None = None,
) -> None:
    verify_bcv2_g0_manifest(manifest)
    verify_bcv2_g0_index(index, manifest)
    if not isinstance(sidecar, Mapping) or set(sidecar) != {
        "schema",
        "contract_fingerprint",
        "manifest_sha256",
        "generation_index_sha256",
        "public_commit",
        "implementation_fingerprint",
        "asset_mode",
        "holdout_open_attempts",
        "private_asset_paths",
    }:
        raise BCV2G0ContractError("invalid_bcv2_g0_sidecar")
    if sidecar.get("schema") != BCV2_G0_SIDECAR_SCHEMA:
        raise BCV2G0ContractError("unsupported_bcv2_g0_sidecar")
    if sidecar.get("contract_fingerprint") != manifest.get("contract_fingerprint"):
        raise BCV2G0ContractError("bcv2_g0_sidecar_contract_mismatch")
    if sidecar.get("manifest_sha256") != manifest_sha256(manifest):
        raise BCV2G0ContractError("bcv2_g0_sidecar_manifest_mismatch")
    if sidecar.get("generation_index_sha256") != index_sha256(index):
        raise BCV2G0ContractError("bcv2_g0_sidecar_index_mismatch")
    _require_commit(sidecar.get("public_commit"), "invalid_public_commit")
    _require_sha(sidecar.get("implementation_fingerprint"), "invalid_implementation_fingerprint")
    if expected_public_commit is not None and sidecar.get("public_commit") != expected_public_commit:
        raise BCV2G0ContractError("public_commit_mismatch")
    if expected_implementation_fingerprint is not None and sidecar.get(
        "implementation_fingerprint"
    ) != expected_implementation_fingerprint:
        raise BCV2G0ContractError("implementation_fingerprint_mismatch")
    if sidecar.get("asset_mode") != "synthetic_fixture_only" or sidecar.get(
        "holdout_open_attempts"
    ) != 0 or sidecar.get("private_asset_paths") != []:
        raise BCV2G0ContractError("bcv2_g0_sidecar_asset_forbidden")


def _read_canonical(path: Path, reason: str) -> dict[str, Any]:
    try:
        raw = path.read_bytes()
        value = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise BCV2G0ContractError(reason) from exc
    if not isinstance(value, dict) or raw != _canonical_bytes(value):
        raise BCV2G0ContractError(reason)
    return value


def write_bcv2_g0_bundle(
    root: str | Path,
    *,
    public_commit: str,
    implementation_fingerprint: str,
    sequence: int = 0,
    parent_generation: str | None = None,
) -> tuple[Path, Path, Path]:
    """Write only synthetic G0 metadata atomically to an ignored fixture dir."""

    base = Path(root)
    if base.exists():
        try:
            if any(base.iterdir()):
                raise BCV2G0ContractError("nonempty_bcv2_g0_bundle")
        except OSError as exc:
            raise BCV2G0ContractError("invalid_bcv2_g0_bundle") from exc
    base.mkdir(parents=True, exist_ok=True)
    manifest = build_bcv2_g0_manifest(
        sequence=sequence, parent_generation=parent_generation
    )
    index = build_bcv2_g0_index(manifest)
    sidecar = build_bcv2_g0_sidecar(
        manifest,
        index,
        public_commit=public_commit,
        implementation_fingerprint=implementation_fingerprint,
    )
    paths = {
        "manifest": base / "manifest.json",
        "index": base / "generation-index.json",
        "sidecar": base / "attestation.json",
    }
    for key, value in (("manifest", manifest), ("index", index), ("sidecar", sidecar)):
        fd, temporary_name = tempfile.mkstemp(
            prefix=f".{paths[key].name}-", suffix=".tmp", dir=str(base)
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(_canonical_bytes(value))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, paths[key])
        finally:
            if temporary.exists():
                temporary.unlink()
    verify_bcv2_g0_bundle(base)
    return paths["manifest"], paths["index"], paths["sidecar"]


def verify_bcv2_g0_bundle(
    root: str | Path,
    *,
    expected_public_commit: str | None = None,
    expected_implementation_fingerprint: str | None = None,
) -> None:
    base = Path(root)
    try:
        entries = {item.name for item in base.iterdir()}
    except OSError as exc:
        raise BCV2G0ContractError("invalid_bcv2_g0_bundle") from exc
    if entries != {"manifest.json", "generation-index.json", "attestation.json"}:
        raise BCV2G0ContractError("bcv2_g0_unexpected_asset")
    manifest = _read_canonical(base / "manifest.json", "invalid_bcv2_g0_manifest")
    index = _read_canonical(base / "generation-index.json", "invalid_bcv2_g0_index")
    sidecar = _read_canonical(base / "attestation.json", "invalid_bcv2_g0_sidecar")
    verify_bcv2_g0_sidecar(
        sidecar,
        manifest,
        index,
        expected_public_commit=expected_public_commit,
        expected_implementation_fingerprint=expected_implementation_fingerprint,
    )


__all__ = [
    "BCV2G0ContractError",
    "BCV2_G0_CONTRACT_SCHEMA",
    "BCV2_G0_MANIFEST_SCHEMA",
    "BCV2_G0_SIDECAR_SCHEMA",
    "BCV2_G0_INDEX_SCHEMA",
    "BCV2_G0_PROTOCOL_ID",
    "BCV2_G0_CHANNEL_SCHEMA",
    "BCV2_G0_MODEL_SCHEMA",
    "BCV2_G0_GENERATION_NAMESPACE",
    "bcv2_g0_contract",
    "bcv2_g0_contract_fingerprint",
    "verify_bcv2_g0_contract",
    "generation_id",
    "build_bcv2_g0_manifest",
    "manifest_sha256",
    "build_bcv2_g0_index",
    "index_sha256",
    "build_bcv2_g0_sidecar",
    "verify_bcv2_g0_manifest",
    "verify_bcv2_g0_index",
    "verify_bcv2_g0_sidecar",
    "write_bcv2_g0_bundle",
    "verify_bcv2_g0_bundle",
]
