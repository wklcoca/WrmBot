"""Versioned deterministic candidate domain shared by labels and runtime."""

from __future__ import annotations

from hashlib import sha256
import json
from typing import Any, Mapping


CANDIDATE_RUNTIME_CONTRACT_VERSION = 1
CANDIDATE_RUNTIME_CONTRACT_ID = "candidate-runtime-contract-v1"
CANDIDATE_RUNTIME_PER_GENERATOR_LIMIT = 16


def candidate_runtime_contract() -> dict[str, Any]:
    """Return the canonical Top-16 runtime candidate contract."""

    return {
        "contract_id": CANDIDATE_RUNTIME_CONTRACT_ID,
        "contract_version": CANDIDATE_RUNTIME_CONTRACT_VERSION,
        "deduplication": "generator_local_best_per_primitive_action",
        "generator_order": [
            "defend_general",
            "intercept",
            "capture_city",
            "expand",
            "gather",
        ],
        "generators": [
            {"id": "wrmbot.r1.defend_general", "version": 1},
            {"id": "wrmbot.r1.intercept", "version": 1},
            {"id": "wrmbot.r1.capture_city", "version": 1},
            {"id": "wrmbot.r1.expand", "version": 1},
            {"id": "wrmbot.r1.gather", "version": 1},
        ],
        "membership_must_not_depend_on_wall_clock": True,
        "per_generator_limit": CANDIDATE_RUNTIME_PER_GENERATOR_LIMIT,
        "plan_id": "sha256_of_candidate_plan_contract_identity",
        "sentinel_order": ["FREE_ACTION", "PASS"],
        "truncation": "stable_generator_rank_prefix",
    }


def _canonical_bytes(value: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(
            dict(value),
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    ).encode("ascii")


CANDIDATE_RUNTIME_CONTRACT_SHA256 = sha256(
    _canonical_bytes(candidate_runtime_contract())
).hexdigest()


def require_candidate_runtime_contract(
    contract_id: object,
    contract_sha256: object,
) -> None:
    """Fail closed when persisted provenance names another candidate domain."""

    if (
        contract_id != CANDIDATE_RUNTIME_CONTRACT_ID
        or contract_sha256 != CANDIDATE_RUNTIME_CONTRACT_SHA256
    ):
        raise ValueError("candidate_runtime_contract_mismatch")


__all__ = [
    "CANDIDATE_RUNTIME_CONTRACT_ID",
    "CANDIDATE_RUNTIME_CONTRACT_SHA256",
    "CANDIDATE_RUNTIME_CONTRACT_VERSION",
    "CANDIDATE_RUNTIME_PER_GENERATOR_LIMIT",
    "candidate_runtime_contract",
    "require_candidate_runtime_contract",
]
