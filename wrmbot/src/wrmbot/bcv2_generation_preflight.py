"""Metadata-only BC-v2 real-generation preflight.

This module is the last safe preparation step before a real BC-v2
generation.  It deliberately accepts *metadata records*, not replay or label
paths, and never opens a payload.  The resulting document is a draft plan
that cannot authorize generation or training.  A later private runner must
bind the same contracts and repeat the checks while opening only an approved
train/validation slice.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Iterable, Mapping, Sequence


BCV2_GENERATION_PREFLIGHT_SCHEMA = "wrmbot.bcv2.generation-preflight.v1"
BCV2_GENERATION_PREFLIGHT_PROTOCOL = "bcv2-generation-preflight-v1"
BCV2_GENERATION_PREFLIGHT_VERSION = 1

BCV2_GENERATION_SPLITS = (
    "train",
    "validation",
    "test",
    "player_holdout",
    "version_holdout_v19",
)
BCV2_GENERATION_STATUSES = ("eligible", "excluded", "censored")
BCV2_GENERATION_POLICIES = ("include", "exclude", "mask_future")
BCV2_GENERATION_CONTRACT_NAMES = (
    "g0",
    "g1_features",
    "g2_targets",
    "candidate_runtime",
    "materialization",
    "model_training",
    "closed_loop",
    "streaming",
    "recovery",
)

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_COMMIT = re.compile(r"^[0-9a-f]{40}$")
_OPAQUE_KEY = _SHA256
_SOURCE_ID = re.compile(r"^[a-z0-9][a-z0-9_.:-]{0,63}$")
_GENERATION_ID = re.compile(r"^bcv2-draft-generation-[0-9]{4}-[0-9a-f]{16}$")


class BCV2GenerationPreflightError(ValueError):
    """Raised when a draft would weaken a BC-v2 generation boundary."""


def _canonical_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode("ascii")


def _sha(value: Any) -> str:
    return sha256(_canonical_bytes(value)).hexdigest()


def _require_sha(value: Any, name: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise BCV2GenerationPreflightError(f"invalid_{name}")
    return value


def _require_commit(value: Any) -> str:
    if not isinstance(value, str) or _COMMIT.fullmatch(value) is None:
        raise BCV2GenerationPreflightError("invalid_public_commit")
    return value


def _require_opaque(value: Any, name: str) -> str:
    # Requiring a digest rather than an arbitrary ID keeps this public helper
    # from becoming a place where private replay/player identifiers leak.
    if not isinstance(value, str) or _OPAQUE_KEY.fullmatch(value) is None:
        raise BCV2GenerationPreflightError(f"invalid_{name}")
    return value


@dataclass(frozen=True, slots=True)
class BCV2ContractBinding:
    """One immutable contract identity used by a future real generation."""

    name: str
    contract_id: str
    sha256: str

    def __post_init__(self) -> None:
        if self.name not in BCV2_GENERATION_CONTRACT_NAMES:
            raise BCV2GenerationPreflightError("unknown_contract_binding")
        if not isinstance(self.contract_id, str) or not self.contract_id:
            raise BCV2GenerationPreflightError("invalid_contract_id")
        _require_sha(self.sha256, f"{self.name}_contract_sha256")

    def as_dict(self) -> dict[str, str]:
        return {"contract_id": self.contract_id, "sha256": self.sha256}


@dataclass(frozen=True, slots=True)
class BCV2SourceRecord:
    """A payload-free source catalog row.

    ``replay_key``, ``perspective_key`` and ``identity_key`` are required to
    be caller-generated SHA-256 digests.  No path, raw replay ID, username,
    label, or future target is accepted here.
    """

    replay_key: str
    perspective_key: str
    split: str
    version: int
    status: str = "eligible"
    identity_key: str | None = None
    source_id: str = "unknown"
    failure_code: str | None = None
    supervision_policy: str = "include"

    def __post_init__(self) -> None:
        _require_opaque(self.replay_key, "replay_key")
        _require_opaque(self.perspective_key, "perspective_key")
        if self.identity_key is not None:
            _require_opaque(self.identity_key, "identity_key")
        if self.split not in BCV2_GENERATION_SPLITS:
            raise BCV2GenerationPreflightError("unknown_generation_split")
        if type(self.version) is not int or self.version < 1:
            raise BCV2GenerationPreflightError("invalid_replay_version")
        if self.status not in BCV2_GENERATION_STATUSES:
            raise BCV2GenerationPreflightError("invalid_source_status")
        if not isinstance(self.source_id, str) or _SOURCE_ID.fullmatch(self.source_id) is None:
            raise BCV2GenerationPreflightError("invalid_source_id")
        if self.supervision_policy not in BCV2_GENERATION_POLICIES:
            raise BCV2GenerationPreflightError("invalid_supervision_policy")
        if self.status == "eligible":
            if self.failure_code is not None:
                raise BCV2GenerationPreflightError("eligible_record_has_failure")
            if self.supervision_policy != "include":
                raise BCV2GenerationPreflightError("eligible_record_policy_mismatch")
        else:
            if (
                not isinstance(self.failure_code, str)
                or not self.failure_code
                or len(self.failure_code) > 80
            ):
                raise BCV2GenerationPreflightError("noneligible_record_missing_failure")
            expected = "exclude" if self.status == "excluded" else "mask_future"
            if self.supervision_policy != expected:
                raise BCV2GenerationPreflightError("noneligible_record_policy_mismatch")
        if self.version == 19 and self.split != "version_holdout_v19":
            raise BCV2GenerationPreflightError("v19_outside_version_holdout")
        if self.split in ("test", "player_holdout", "version_holdout_v19"):
            if self.status != "excluded" or self.supervision_policy != "exclude":
                raise BCV2GenerationPreflightError("holdout_record_must_be_excluded")
        if self.split == "player_holdout" and self.identity_key is None:
            raise BCV2GenerationPreflightError("player_holdout_identity_required")

    def as_dict(self) -> dict[str, Any]:
        return {
            "replay_key": self.replay_key,
            "perspective_key": self.perspective_key,
            "split": self.split,
            "version": self.version,
            "status": self.status,
            "identity_key": self.identity_key,
            "source_id": self.source_id,
            "failure_code": self.failure_code,
            "supervision_policy": self.supervision_policy,
        }


def _normalise_bindings(
    bindings: Mapping[str, BCV2ContractBinding | Mapping[str, Any]] | Sequence[BCV2ContractBinding],
) -> dict[str, BCV2ContractBinding]:
    if isinstance(bindings, Mapping):
        items = tuple(bindings.items())
        result: dict[str, BCV2ContractBinding] = {}
        for name, value in items:
            if isinstance(value, BCV2ContractBinding):
                binding = value
                if binding.name != name:
                    raise BCV2GenerationPreflightError("contract_binding_name_mismatch")
            elif isinstance(value, Mapping):
                try:
                    binding = BCV2ContractBinding(
                        name=name,
                        contract_id=value["contract_id"],
                        sha256=value["sha256"],
                    )
                except (KeyError, TypeError) as exc:
                    raise BCV2GenerationPreflightError("invalid_contract_binding") from exc
            else:
                raise BCV2GenerationPreflightError("invalid_contract_binding")
            if name in result:
                raise BCV2GenerationPreflightError("duplicate_contract_binding")
            result[name] = binding
    else:
        result = {}
        for binding in bindings:
            if not isinstance(binding, BCV2ContractBinding) or binding.name in result:
                raise BCV2GenerationPreflightError("invalid_contract_binding")
            result[binding.name] = binding
    if set(result) != set(BCV2_GENERATION_CONTRACT_NAMES):
        raise BCV2GenerationPreflightError("contract_binding_set_mismatch")
    return {name: result[name] for name in BCV2_GENERATION_CONTRACT_NAMES}


def current_bcv2_contract_bindings() -> dict[str, BCV2ContractBinding]:
    """Load the currently implemented contract IDs/fingerprints lazily.

    The imports are intentionally local so the metadata validator remains
    usable in a dependency-light process.  Calling this helper is still only
    a code/protocol operation; it does not read a replay or label asset.
    """

    from wrmbot.evaluation.closed_loop import (
        BCV2_CLOSED_LOOP_CONTRACT_SHA256,
        BCV2_CLOSED_LOOP_PROTOCOL,
    )
    from wrmbot.ml.bcv2 import BCV2_G0_PROTOCOL_ID, bcv2_g0_contract_fingerprint
    from wrmbot.ml.bcv2_g1_features import (
        BCV2_G1_FEATURE_CONTRACT_ID,
        BCV2_G1_FEATURE_CONTRACT_SHA256,
    )
    from wrmbot.ml.bcv2_g2 import (
        BCV2_G2_TARGET_SCHEMA,
        DEFAULT_BCV2_G2_TARGET_SCHEMA,
    )
    from wrmbot.ml.bcv2_materialize import (
        BCV2_MATERIALIZATION_CONTRACT_SHA256,
        BCV2_MATERIALIZATION_PROTOCOL,
    )
    from wrmbot.ml.bcv2_model import BCV2_MODEL_CONTRACT_SHA256, BCV2_MODEL_PROTOCOL
    from wrmbot.ml.bcv2_recovery import BCV2_RECOVERY_PROTOCOL_VERSION, BCV2_RECOVERY_SCHEMA
    from wrmbot.ml.bcv2_streaming import (
        BCV2_STREAMING_CONTRACT_SHA256,
        BCV2_STREAMING_PROTOCOL,
    )
    from wrmbot.rules import (
        CANDIDATE_RUNTIME_CONTRACT_V2_ID,
        CANDIDATE_RUNTIME_CONTRACT_V2_SHA256,
    )

    recovery_id = BCV2_RECOVERY_SCHEMA
    recovery_sha = _sha(
        {"schema": recovery_id, "version": BCV2_RECOVERY_PROTOCOL_VERSION}
    )
    return {
        "g0": BCV2ContractBinding(
            "g0", BCV2_G0_PROTOCOL_ID, bcv2_g0_contract_fingerprint()
        ),
        "g1_features": BCV2ContractBinding(
            "g1_features", BCV2_G1_FEATURE_CONTRACT_ID, BCV2_G1_FEATURE_CONTRACT_SHA256
        ),
        "g2_targets": BCV2ContractBinding(
            "g2_targets", BCV2_G2_TARGET_SCHEMA, DEFAULT_BCV2_G2_TARGET_SCHEMA.fingerprint
        ),
        "candidate_runtime": BCV2ContractBinding(
            "candidate_runtime",
            CANDIDATE_RUNTIME_CONTRACT_V2_ID,
            CANDIDATE_RUNTIME_CONTRACT_V2_SHA256,
        ),
        "materialization": BCV2ContractBinding(
            "materialization", BCV2_MATERIALIZATION_PROTOCOL, BCV2_MATERIALIZATION_CONTRACT_SHA256
        ),
        "model_training": BCV2ContractBinding(
            "model_training", BCV2_MODEL_PROTOCOL, BCV2_MODEL_CONTRACT_SHA256
        ),
        "closed_loop": BCV2ContractBinding(
            "closed_loop", BCV2_CLOSED_LOOP_PROTOCOL, BCV2_CLOSED_LOOP_CONTRACT_SHA256
        ),
        "streaming": BCV2ContractBinding(
            "streaming", BCV2_STREAMING_PROTOCOL, BCV2_STREAMING_CONTRACT_SHA256
        ),
        "recovery": BCV2ContractBinding("recovery", recovery_id, recovery_sha),
    }


def _validate_generation_parent(sequence: int, parent: str | None) -> None:
    if sequence == 0:
        if parent is not None:
            raise BCV2GenerationPreflightError("root_generation_has_parent")
    elif not isinstance(parent, str) or _GENERATION_ID.fullmatch(parent) is None:
        raise BCV2GenerationPreflightError("nonroot_generation_missing_parent")


def _generation_id(sequence: int, parent: str | None, source_sha: str, contracts: Mapping[str, Any]) -> str:
    identity = {
        "namespace": "bcv2-draft",
        "sequence": sequence,
        "parent_generation": parent,
        "source_catalog_sha256": source_sha,
        "contracts": contracts,
    }
    return f"bcv2-draft-generation-{sequence:04d}-{_sha(identity)[:16]}"


def _record_catalog_sha(records: Sequence[BCV2SourceRecord]) -> str:
    encoded = sorted(
        (record.as_dict() for record in records),
        key=lambda item: (
            item["replay_key"],
            item["perspective_key"],
            item["split"],
        ),
    )
    return _sha(encoded)


def _audit_records(records: Sequence[BCV2SourceRecord]) -> dict[str, Any]:
    seen_perspectives: set[tuple[str, str]] = set()
    replay_splits: dict[str, set[str]] = defaultdict(set)
    non_holdout_identities: set[str] = set()
    holdout_identities: set[str] = set()
    duplicate_perspective_count = 0
    version19_train_validation_count = 0
    censored_negative_assignments = 0

    for record in records:
        pair = (record.replay_key, record.perspective_key)
        if pair in seen_perspectives:
            duplicate_perspective_count += 1
        seen_perspectives.add(pair)
        replay_splits[record.replay_key].add(record.split)
        if record.split in ("train", "validation"):
            if record.identity_key is not None:
                non_holdout_identities.add(record.identity_key)
        if record.split == "player_holdout" and record.identity_key is not None:
            holdout_identities.add(record.identity_key)
        if record.version == 19 and record.split in ("train", "validation"):
            version19_train_validation_count += 1
        if record.status == "censored" and record.supervision_policy == "include":
            # This is unreachable through BCV2SourceRecord validation, but is
            # retained as an explicit audit field for future callers.
            censored_negative_assignments += 1

    replay_overlap_count = sum(
        1 for splits in replay_splits.values() if len(splits) > 1
    )
    identity_overlap_count = len(non_holdout_identities & holdout_identities)
    return {
        "duplicate_perspective_count": duplicate_perspective_count,
        "replay_overlap_count": replay_overlap_count,
        "player_holdout_identity_overlap_count": identity_overlap_count,
        "version19_train_validation_count": version19_train_validation_count,
        "censored_negative_assignments": censored_negative_assignments,
        "payload_open_attempts": 0,
        "holdout_open_attempts": 0,
        "real_assets_opened": 0,
        "future_label_input_fields": [],
    }


def _validate_audit(audit: Mapping[str, Any]) -> None:
    if set(audit) != {
        "duplicate_perspective_count",
        "replay_overlap_count",
        "player_holdout_identity_overlap_count",
        "version19_train_validation_count",
        "censored_negative_assignments",
        "payload_open_attempts",
        "holdout_open_attempts",
        "real_assets_opened",
        "future_label_input_fields",
    }:
        raise BCV2GenerationPreflightError("invalid_generation_audit")
    for key in set(audit) - {"future_label_input_fields"}:
        if type(audit[key]) is not int or audit[key] < 0:
            raise BCV2GenerationPreflightError("invalid_generation_audit_count")
    if audit["future_label_input_fields"] != []:
        raise BCV2GenerationPreflightError("future_labels_in_model_input")
    if any(audit[key] != 0 for key in set(audit) - {"future_label_input_fields"}):
        raise BCV2GenerationPreflightError("generation_preflight_audit_failed")


def _split_summary(records: Sequence[BCV2SourceRecord]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for split in BCV2_GENERATION_SPLITS:
        rows = [record for record in records if record.split == split]
        eligible = [record for record in rows if record.status == "eligible"]
        result[split] = {
            "catalog_records": len(rows),
            "eligible_records": len(eligible),
            "replay_count": len({record.replay_key for record in eligible}),
            "perspective_count": len({record.perspective_key for record in eligible}),
            "excluded_records": sum(record.status == "excluded" for record in rows),
            "censored_records": sum(record.status == "censored" for record in rows),
            "supervision_policy": "include" if split in ("train", "validation") else "never_open",
        }
    return result


def _failure_summary(records: Sequence[BCV2SourceRecord]) -> dict[str, Any]:
    excluded = Counter(
        record.failure_code
        for record in records
        if record.status == "excluded" and record.failure_code is not None
    )
    censored = Counter(
        record.failure_code
        for record in records
        if record.status == "censored" and record.failure_code is not None
    )
    return {
        "excluded_by_reason": dict(sorted(excluded.items())),
        "censored_by_reason": dict(sorted(censored.items())),
        "censored_policy": "mask_future_targets; never_invent_negative",
    }


def build_bcv2_generation_draft(
    records: Iterable[BCV2SourceRecord],
    *,
    contracts: Mapping[str, BCV2ContractBinding | Mapping[str, Any]] | Sequence[BCV2ContractBinding],
    public_commit: str,
    implementation_fingerprint: str,
    sequence: int = 0,
    parent_generation: str | None = None,
    sampling_protocol: str = "bcv2-causal-scheduled-sampling-v1",
    sampling_protocol_sha256: str | None = None,
) -> dict[str, Any]:
    """Build a draft-only generation plan from payload-free metadata.

    All checks happen before any potential future reader is involved.  The
    function raises on overlap or unsafe status rather than returning a
    partially acceptable plan.
    """

    rows = tuple(records)
    if not rows:
        raise BCV2GenerationPreflightError("empty_source_catalog")
    if any(not isinstance(record, BCV2SourceRecord) for record in rows):
        raise BCV2GenerationPreflightError("invalid_source_catalog_record")
    if type(sequence) is not int or sequence < 0:
        raise BCV2GenerationPreflightError("invalid_generation_sequence")
    _validate_generation_parent(sequence, parent_generation)
    public_commit = _require_commit(public_commit)
    implementation_fingerprint = _require_sha(
        implementation_fingerprint, "implementation_fingerprint"
    )
    if not isinstance(sampling_protocol, str) or not sampling_protocol:
        raise BCV2GenerationPreflightError("invalid_sampling_protocol")
    if sampling_protocol_sha256 is None:
        sampling_protocol_sha256 = _sha({"protocol": sampling_protocol})
    _require_sha(sampling_protocol_sha256, "sampling_protocol_sha256")
    binding_map = _normalise_bindings(contracts)
    contract_dict = {
        name: binding_map[name].as_dict() for name in BCV2_GENERATION_CONTRACT_NAMES
    }

    # These are explicit errors rather than merely audit counts: a caller
    # cannot accidentally proceed with an overlapping catalog.
    if len({record.perspective_key for record in rows}) != len(rows):
        raise BCV2GenerationPreflightError("duplicate_perspective_key")
    audit = _audit_records(rows)
    _validate_audit(audit)
    for record in rows:
        if record.status == "eligible" and record.split not in ("train", "validation"):
            raise BCV2GenerationPreflightError("eligible_holdout_record")

    source_sha = _record_catalog_sha(rows)
    generation = {
        "namespace": "bcv2-draft",
        "id": _generation_id(sequence, parent_generation, source_sha, contract_dict),
        "sequence": sequence,
        "parent_generation": parent_generation,
        "status": "draft_only",
        "rollback": {
            "target": parent_generation,
            "cross_namespace_allowed": False,
            "bcv1_fallback": "forbidden",
        },
    }
    draft = {
        "schema": BCV2_GENERATION_PREFLIGHT_SCHEMA,
        "protocol": BCV2_GENERATION_PREFLIGHT_PROTOCOL,
        "version": BCV2_GENERATION_PREFLIGHT_VERSION,
        "status": "draft_only",
        "authorization": {
            "real_generation_authorized": False,
            "formal_training_authorized": False,
            "generation_created": False,
            "does_not_authorize_generation": True,
        },
        "generation": generation,
        "contracts": contract_dict,
        "sampling": {
            "protocol": sampling_protocol,
            "protocol_sha256": sampling_protocol_sha256,
            "future_labels_in_inputs": False,
        },
        "splits": _split_summary(rows),
        "exclusions": _failure_summary(rows),
        "audit": audit,
        "provenance": {
            "public_commit": public_commit,
            "implementation_fingerprint": implementation_fingerprint,
            "source_catalog_sha256": source_sha,
            "source_catalog_contains_payloads": False,
            "real_assets_opened": 0,
            "holdout_open_attempts": 0,
            "formal_generation_created": False,
            "formal_training_started": False,
        },
    }
    verify_bcv2_generation_draft(draft)
    return draft


def verify_bcv2_generation_draft(draft: Mapping[str, Any]) -> None:
    """Validate the structure and immutable no-authorization boundary."""

    if not isinstance(draft, Mapping):
        raise BCV2GenerationPreflightError("invalid_generation_draft")
    expected_keys = {
        "schema",
        "protocol",
        "version",
        "status",
        "authorization",
        "generation",
        "contracts",
        "sampling",
        "splits",
        "exclusions",
        "audit",
        "provenance",
    }
    if set(draft) != expected_keys:
        raise BCV2GenerationPreflightError("generation_draft_keys_mismatch")
    if draft["schema"] != BCV2_GENERATION_PREFLIGHT_SCHEMA:
        raise BCV2GenerationPreflightError("generation_draft_schema_mismatch")
    if draft["protocol"] != BCV2_GENERATION_PREFLIGHT_PROTOCOL or draft["version"] != 1:
        raise BCV2GenerationPreflightError("generation_draft_protocol_mismatch")
    if draft["status"] != "draft_only":
        raise BCV2GenerationPreflightError("generation_draft_not_draft_only")
    authorization = draft["authorization"]
    if not isinstance(authorization, Mapping) or authorization != {
        "real_generation_authorized": False,
        "formal_training_authorized": False,
        "generation_created": False,
        "does_not_authorize_generation": True,
    }:
        raise BCV2GenerationPreflightError("generation_authorization_boundary_failed")
    generation = draft["generation"]
    if not isinstance(generation, Mapping) or set(generation) != {
        "namespace",
        "id",
        "sequence",
        "parent_generation",
        "status",
        "rollback",
    }:
        raise BCV2GenerationPreflightError("invalid_generation_metadata")
    if generation["namespace"] != "bcv2-draft" or _GENERATION_ID.fullmatch(str(generation["id"])) is None:
        raise BCV2GenerationPreflightError("invalid_generation_metadata")
    if type(generation["sequence"]) is not int or generation["sequence"] < 0:
        raise BCV2GenerationPreflightError("invalid_generation_sequence")
    _validate_generation_parent(generation["sequence"], generation["parent_generation"])
    if generation["status"] != "draft_only":
        raise BCV2GenerationPreflightError("invalid_generation_status")
    rollback = generation["rollback"]
    if not isinstance(rollback, Mapping) or rollback != {
        "target": generation["parent_generation"],
        "cross_namespace_allowed": False,
        "bcv1_fallback": "forbidden",
    }:
        raise BCV2GenerationPreflightError("invalid_generation_rollback")
    contracts = draft["contracts"]
    if not isinstance(contracts, Mapping) or set(contracts) != set(BCV2_GENERATION_CONTRACT_NAMES):
        raise BCV2GenerationPreflightError("generation_contract_set_mismatch")
    for name in BCV2_GENERATION_CONTRACT_NAMES:
        value = contracts[name]
        if not isinstance(value, Mapping) or set(value) != {"contract_id", "sha256"}:
            raise BCV2GenerationPreflightError("invalid_generation_contract_binding")
        if not isinstance(value["contract_id"], str) or not value["contract_id"]:
            raise BCV2GenerationPreflightError("invalid_generation_contract_id")
        _require_sha(value["sha256"], f"{name}_contract_sha256")
    sampling = draft["sampling"]
    if not isinstance(sampling, Mapping) or set(sampling) != {
        "protocol",
        "protocol_sha256",
        "future_labels_in_inputs",
    }:
        raise BCV2GenerationPreflightError("invalid_generation_sampling")
    if not isinstance(sampling["protocol"], str) or not sampling["protocol"]:
        raise BCV2GenerationPreflightError("invalid_sampling_protocol")
    _require_sha(sampling["protocol_sha256"], "sampling_protocol_sha256")
    if sampling["future_labels_in_inputs"] is not False:
        raise BCV2GenerationPreflightError("future_labels_in_model_input")
    splits = draft["splits"]
    if not isinstance(splits, Mapping) or set(splits) != set(BCV2_GENERATION_SPLITS):
        raise BCV2GenerationPreflightError("generation_split_set_mismatch")
    split_keys = {
        "catalog_records",
        "eligible_records",
        "replay_count",
        "perspective_count",
        "excluded_records",
        "censored_records",
        "supervision_policy",
    }
    for name in BCV2_GENERATION_SPLITS:
        value = splits[name]
        if not isinstance(value, Mapping) or set(value) != split_keys:
            raise BCV2GenerationPreflightError("invalid_generation_split_summary")
        for key in split_keys - {"supervision_policy"}:
            if type(value[key]) is not int or value[key] < 0:
                raise BCV2GenerationPreflightError("invalid_generation_split_count")
        expected_policy = "include" if name in ("train", "validation") else "never_open"
        if value["supervision_policy"] != expected_policy:
            raise BCV2GenerationPreflightError("invalid_generation_split_policy")
    exclusions = draft["exclusions"]
    if not isinstance(exclusions, Mapping) or set(exclusions) != {
        "excluded_by_reason",
        "censored_by_reason",
        "censored_policy",
    }:
        raise BCV2GenerationPreflightError("invalid_generation_exclusions")
    if exclusions["censored_policy"] != "mask_future_targets; never_invent_negative":
        raise BCV2GenerationPreflightError("invalid_censoring_policy")
    if not isinstance(exclusions["excluded_by_reason"], Mapping) or not isinstance(
        exclusions["censored_by_reason"], Mapping
    ):
        raise BCV2GenerationPreflightError("invalid_generation_exclusion_counts")
    _validate_audit(draft["audit"])
    provenance = draft["provenance"]
    if not isinstance(provenance, Mapping) or set(provenance) != {
        "public_commit",
        "implementation_fingerprint",
        "source_catalog_sha256",
        "source_catalog_contains_payloads",
        "real_assets_opened",
        "holdout_open_attempts",
        "formal_generation_created",
        "formal_training_started",
    }:
        raise BCV2GenerationPreflightError("invalid_generation_provenance")
    _require_commit(provenance["public_commit"])
    _require_sha(provenance["implementation_fingerprint"], "implementation_fingerprint")
    _require_sha(provenance["source_catalog_sha256"], "source_catalog_sha256")
    if provenance["source_catalog_contains_payloads"] is not False:
        raise BCV2GenerationPreflightError("payloads_in_source_catalog")
    for key in ("real_assets_opened", "holdout_open_attempts"):
        if provenance[key] != 0:
            raise BCV2GenerationPreflightError("generation_provenance_asset_access")
    if provenance["formal_generation_created"] is not False or provenance["formal_training_started"] is not False:
        raise BCV2GenerationPreflightError("generation_draft_authorization_failed")


def draft_sha256(draft: Mapping[str, Any]) -> str:
    verify_bcv2_generation_draft(draft)
    return _sha(dict(draft))


def write_bcv2_generation_draft(path: str | Path, draft: Mapping[str, Any]) -> str:
    """Atomically write a draft JSON under a ``.codex-tmp`` fence."""

    verify_bcv2_generation_draft(draft)
    destination = Path(path).resolve()
    if ".codex-tmp" not in {part.lower() for part in destination.parts}:
        raise BCV2GenerationPreflightError("generation_draft_output_must_be_under_codex_tmp")
    if destination.exists():
        raise BCV2GenerationPreflightError("generation_draft_output_exists")
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = _canonical_bytes(dict(draft))
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}-", suffix=".tmp", dir=str(destination.parent)
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return sha256(payload).hexdigest()


def synthetic_source_records() -> tuple[BCV2SourceRecord, ...]:
    """Return a tiny, payload-free catalog for tests and documentation."""

    def key(label: str) -> str:
        return sha256(label.encode("ascii")).hexdigest()

    return (
        BCV2SourceRecord(key("replay-a"), key("perspective-a"), "train", 16),
        BCV2SourceRecord(key("replay-a"), key("perspective-b"), "train", 16),
        BCV2SourceRecord(key("replay-b"), key("perspective-c"), "validation", 18),
        BCV2SourceRecord(
            key("replay-c"),
            key("perspective-d"),
            "test",
            18,
            status="excluded",
            failure_code="reserved_test",
            supervision_policy="exclude",
        ),
        BCV2SourceRecord(
            key("replay-d"),
            key("perspective-e"),
            "player_holdout",
            18,
            status="excluded",
            identity_key=key("player-hidden"),
            failure_code="player_holdout",
            supervision_policy="exclude",
        ),
        BCV2SourceRecord(
            key("replay-e"),
            key("perspective-f"),
            "version_holdout_v19",
            19,
            status="excluded",
            failure_code="version_holdout_v19",
            supervision_policy="exclude",
        ),
        BCV2SourceRecord(
            key("replay-f"),
            key("perspective-g"),
            "train",
            16,
            status="censored",
            failure_code="future_window_censored",
            supervision_policy="mask_future",
        ),
    )


__all__ = [
    "BCV2ContractBinding",
    "BCV2GenerationPreflightError",
    "BCV2SourceRecord",
    "BCV2_GENERATION_CONTRACT_NAMES",
    "BCV2_GENERATION_PREFLIGHT_PROTOCOL",
    "BCV2_GENERATION_PREFLIGHT_SCHEMA",
    "BCV2_GENERATION_PREFLIGHT_VERSION",
    "BCV2_GENERATION_SPLITS",
    "build_bcv2_generation_draft",
    "current_bcv2_contract_bindings",
    "draft_sha256",
    "synthetic_source_records",
    "verify_bcv2_generation_draft",
    "write_bcv2_generation_draft",
]
