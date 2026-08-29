"""Draft BC-v2 candidate runtime contract for coverage-only evaluation.

This module is intentionally separate from the BC-v1 runtime contract.  It is
an evaluation skeleton, not a training sampler or a policy entry point.  The
runtime enumerates the same observable generator outputs without applying a
strategic filter, records their source and rank, and fails closed on malformed
or illegal candidates.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Any, Mapping, Sequence

from .candidates import CandidatePipeline
from .contracts import (
    CandidatePlan,
    PlanGenerator,
    PlanType,
    PrimitiveAction,
    RuleInput,
)


CANDIDATE_RUNTIME_CONTRACT_V2_VERSION = 2
CANDIDATE_RUNTIME_CONTRACT_V2_ID = "candidate-runtime-contract-v2"
CANDIDATE_RUNTIME_CONTRACT_V2_PER_GENERATOR_LIMIT = 16

_GENERATOR_ORDER = (
    "wrmbot.r1.defend_general",
    "wrmbot.r1.intercept",
    "wrmbot.r1.capture_city",
    "wrmbot.r1.expand",
    "wrmbot.r1.gather",
)


class CandidateRuntimeV2Error(ValueError):
    """A candidate contract violation that must not be silently recovered."""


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


def candidate_runtime_contract_v2() -> dict[str, Any]:
    """Return the immutable draft contract description.

    ``status`` and the explicit non-training/non-online flags are deliberate:
    this generation can measure candidate coverage before a future protocol
    authorizes it for labels or policy inference.
    """

    return {
        "contract_id": CANDIDATE_RUNTIME_CONTRACT_V2_ID,
        "contract_version": CANDIDATE_RUNTIME_CONTRACT_V2_VERSION,
        "status": "draft",
        "purpose": "coverage_evaluation_only",
        "not_for_training": True,
        "not_for_online_policy": True,
        "strategic_filtering": "none",
        "generator_order": list(_GENERATOR_ORDER),
        "generators": [
            {
                "id": generator_id,
                "version": 1,
                "per_generator_limit":
                    CANDIDATE_RUNTIME_CONTRACT_V2_PER_GENERATOR_LIMIT,
            }
            for generator_id in _GENERATOR_ORDER
        ],
        "deduplication": "stable_first_by_plan_id",
        "ordering": "generator_order_then_generator_rank_then_plan_id",
        "membership_must_not_depend_on_wall_clock": True,
        "truncation": "stable_generator_rank_prefix",
        "sentinel_order": ["FREE_ACTION", "PASS"],
        "plan_id": "sha256_of_candidate_plan_contract_identity",
        "error_policy": "fail_closed",
    }


CANDIDATE_RUNTIME_CONTRACT_V2_SHA256 = sha256(
    _canonical_bytes(candidate_runtime_contract_v2())
).hexdigest()


def require_candidate_runtime_contract_v2(
    contract_id: object,
    contract_sha256: object,
) -> None:
    """Reject a persisted or caller-provided contract binding mismatch."""

    if (
        contract_id != CANDIDATE_RUNTIME_CONTRACT_V2_ID
        or contract_sha256 != CANDIDATE_RUNTIME_CONTRACT_V2_SHA256
    ):
        raise CandidateRuntimeV2Error("candidate_runtime_contract_v2_mismatch")


@dataclass(frozen=True, slots=True)
class CandidateGeneratorSpec:
    """One versioned generator slot in the v2 evaluation contract."""

    generator_id: str
    version: int
    generator: PlanGenerator

    def __post_init__(self) -> None:
        if self.generator_id not in _GENERATOR_ORDER:
            raise CandidateRuntimeV2Error("unknown_candidate_generator")
        if type(self.version) is not int or self.version != 1:
            raise CandidateRuntimeV2Error("candidate_generator_version_mismatch")
        if not callable(getattr(self.generator, "generate", None)):
            raise CandidateRuntimeV2Error("invalid_candidate_generator")


def default_candidate_generator_specs(
    pipeline: CandidatePipeline | None = None,
) -> tuple[CandidateGeneratorSpec, ...]:
    """Build the fixed generator order without mutating the BC-v1 pipeline."""

    value = pipeline if pipeline is not None else CandidatePipeline()
    return (
        CandidateGeneratorSpec(
            "wrmbot.r1.defend_general", 1, value.defend_general
        ),
        CandidateGeneratorSpec("wrmbot.r1.intercept", 1, value.intercept),
        CandidateGeneratorSpec(
            "wrmbot.r1.capture_city", 1, value.capture_city
        ),
        CandidateGeneratorSpec("wrmbot.r1.expand", 1, value.expand),
        CandidateGeneratorSpec("wrmbot.r1.gather", 1, value.gather),
    )


@dataclass(frozen=True, slots=True)
class CandidateEntry:
    """A kept candidate together with its stable source and local rank."""

    plan: CandidatePlan
    source_id: str
    generator_rank: int


@dataclass(frozen=True, slots=True)
class CandidateRuntimeV2Result:
    """Deterministic candidate output plus coverage/provenance metadata."""

    entries: tuple[CandidateEntry, ...]
    generated_counts: tuple[tuple[str, int], ...]
    kept_counts: tuple[tuple[str, int], ...]
    duplicate_plan_ids: tuple[str, ...]
    contract_id: str = CANDIDATE_RUNTIME_CONTRACT_V2_ID
    contract_sha256: str = CANDIDATE_RUNTIME_CONTRACT_V2_SHA256

    @property
    def candidates(self) -> tuple[CandidatePlan, ...]:
        return tuple(entry.plan for entry in self.entries)

    @property
    def plan_ids(self) -> tuple[str, ...]:
        return tuple(entry.plan.plan_id for entry in self.entries)

    @property
    def candidate_count(self) -> int:
        return len(self.entries)

    @property
    def candidate_sha256(self) -> str:
        payload = {
            "contract_id": self.contract_id,
            "contract_sha256": self.contract_sha256,
            "entries": [
                {
                    "plan_id": entry.plan.plan_id,
                    "source_id": entry.source_id,
                    "generator_rank": entry.generator_rank,
                }
                for entry in self.entries
            ],
        }
        return sha256(_canonical_bytes(payload)).hexdigest()

    def contains_action(self, action: PrimitiveAction) -> bool:
        """Return whether a legal action can be executed on this frame.

        A plan is executed one step at a time by ``PlanExecutor``.  Therefore
        coverage is defined by ``first_action`` rather than by an action that
        merely appears later in a multi-step plan.
        """

        if action.is_pass:
            return any(
                entry.plan.plan_type is PlanType.PASS for entry in self.entries
            )
        return any(
            entry.plan.first_action == action
            for entry in self.entries
            if entry.plan.plan_type is not PlanType.FREE_ACTION
        )

    def source_manifest(self) -> dict[str, Any]:
        """Return JSON-safe source/coverage metadata without observations."""

        return {
            "candidate_runtime_contract": self.contract_id,
            "candidate_runtime_contract_sha256": self.contract_sha256,
            "candidate_sha256": self.candidate_sha256,
            "candidate_count": self.candidate_count,
            "generated_counts": dict(self.generated_counts),
            "kept_counts": dict(self.kept_counts),
            "duplicate_plan_ids": list(self.duplicate_plan_ids),
            "plan_ids": list(self.plan_ids),
        }


@dataclass(frozen=True, slots=True)
class CandidateRuntimeV2:
    """Coverage-only v2 candidate enumerator.

    The class never consults a clock and never removes candidates based on a
    threat, phase, or strategic preference.  It only applies the versioned
    generator quota, stable plan-id de-duplication, and sentinel ordering.
    """

    generators: tuple[CandidateGeneratorSpec, ...] = ()
    expected_contract_id: str = CANDIDATE_RUNTIME_CONTRACT_V2_ID
    expected_contract_sha256: str = CANDIDATE_RUNTIME_CONTRACT_V2_SHA256

    def __post_init__(self) -> None:
        require_candidate_runtime_contract_v2(
            self.expected_contract_id, self.expected_contract_sha256
        )
        specs = self.generators or default_candidate_generator_specs()
        ids = tuple(spec.generator_id for spec in specs)
        if ids != _GENERATOR_ORDER:
            raise CandidateRuntimeV2Error("candidate_generator_order_mismatch")
        if len(set(ids)) != len(ids):
            raise CandidateRuntimeV2Error("duplicate_candidate_generator")
        object.__setattr__(self, "generators", tuple(specs))

    def evaluate(self, state: RuleInput, /) -> CandidateRuntimeV2Result:
        """Generate and validate one deterministic observable candidate set."""

        if not isinstance(state, RuleInput):
            raise CandidateRuntimeV2Error("invalid_rule_input")
        seen: dict[str, CandidateEntry] = {}
        duplicate_ids: list[str] = []
        generated_counts: list[tuple[str, int]] = []
        kept_counts: list[tuple[str, int]] = []
        for source_index, spec in enumerate(self.generators):
            try:
                generated = spec.generator.generate(state)
            except Exception as exc:  # pragma: no cover - exercised by test
                raise CandidateRuntimeV2Error(
                    f"candidate_generator_error:{spec.generator_id}"
                ) from exc
            if type(generated) is not tuple:
                raise CandidateRuntimeV2Error(
                    f"candidate_generator_output_type:{spec.generator_id}"
                )
            generated_counts.append((spec.generator_id, len(generated)))
            kept = 0
            for rank, plan in enumerate(
                generated[:CANDIDATE_RUNTIME_CONTRACT_V2_PER_GENERATOR_LIMIT]
            ):
                if not isinstance(plan, CandidatePlan):
                    raise CandidateRuntimeV2Error("invalid_candidate_plan")
                self._validate_plan(state, plan)
                existing = seen.get(plan.plan_id)
                if existing is not None:
                    if existing.plan != plan:
                        raise CandidateRuntimeV2Error(
                            "candidate_plan_id_collision"
                        )
                    duplicate_ids.append(plan.plan_id)
                    continue
                entry = CandidateEntry(plan, spec.generator_id, rank)
                seen[plan.plan_id] = entry
                kept += 1
            kept_counts.append((spec.generator_id, kept))

        sentinel_source = "wrmbot.r1.sentinel"
        sentinels = (
            CandidatePlan(
                PlanType.FREE_ACTION, (), sentinel_source, state.turn
            ),
            CandidatePlan(
                PlanType.PASS,
                (PrimitiveAction.pass_turn(),),
                sentinel_source,
                state.turn,
            ),
        )
        for rank, plan in enumerate(sentinels):
            self._validate_plan(state, plan)
            if plan.plan_id in seen:
                raise CandidateRuntimeV2Error("sentinel_plan_id_collision")
            seen[plan.plan_id] = CandidateEntry(plan, sentinel_source, rank)

        # Entries were inserted in canonical source order.  Sorting again makes
        # the order explicit and protects callers that construct custom specs.
        ordered = tuple(
            sorted(
                seen.values(),
                key=lambda item: (
                    _GENERATOR_ORDER.index(item.source_id)
                    if item.source_id in _GENERATOR_ORDER
                    else len(_GENERATOR_ORDER),
                    item.generator_rank,
                    item.plan.plan_id,
                ),
            )
        )
        return CandidateRuntimeV2Result(
            entries=ordered,
            generated_counts=tuple(generated_counts),
            kept_counts=tuple(kept_counts),
            duplicate_plan_ids=tuple(duplicate_ids),
        )

    @staticmethod
    def _validate_plan(state: RuleInput, plan: CandidatePlan) -> None:
        if plan.created_turn != state.turn:
            raise CandidateRuntimeV2Error("candidate_stale_turn")
        for action in plan.actions:
            if action not in state.observable_actions:
                raise CandidateRuntimeV2Error("candidate_illegal_action")


__all__ = [
    "CANDIDATE_RUNTIME_CONTRACT_V2_ID",
    "CANDIDATE_RUNTIME_CONTRACT_V2_PER_GENERATOR_LIMIT",
    "CANDIDATE_RUNTIME_CONTRACT_V2_SHA256",
    "CANDIDATE_RUNTIME_CONTRACT_V2_VERSION",
    "CandidateEntry",
    "CandidateGeneratorSpec",
    "CandidateRuntimeV2",
    "CandidateRuntimeV2Error",
    "CandidateRuntimeV2Result",
    "candidate_runtime_contract_v2",
    "default_candidate_generator_specs",
    "require_candidate_runtime_contract_v2",
]
