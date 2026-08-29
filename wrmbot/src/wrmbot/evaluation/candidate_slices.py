"""Synthetic candidate coverage and behavior-slice evaluation.

The evaluator deliberately keeps requested PASS, executed moves, model errors,
and Executor fallback in separate counters.  It consumes synthetic records or
already-materialized observable candidate outputs; it never opens replay,
label, test, player, or version-holdout assets.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
import json
from typing import Any, Iterable

from ..rules.contracts import CandidatePlan, PlanType, PrimitiveAction


BCV2_CANDIDATE_EVALUATION_PROTOCOL = "bcv2-candidate-evaluation-slices-v1"


class CandidateEvaluationError(ValueError):
    """An invalid evaluation record that cannot be interpreted safely."""


class EvaluationSlice(str, Enum):
    OPENING = "opening"
    PRE_CONTACT = "pre_contact"
    NO_CONTACT = "no_contact"
    FIRST_CONTACT = "first_contact"
    DEFENSE = "defense"
    TERMINATION = "termination"


_SLICE_ORDER = tuple(EvaluationSlice)


@dataclass(frozen=True, slots=True)
class EvaluationSample:
    """One already-materialized synthetic or runtime-safe evaluation frame."""

    slice: EvaluationSlice
    candidates: tuple[CandidatePlan, ...]
    legal_actions: frozenset[PrimitiveAction]
    teacher_action: PrimitiveAction | None = None
    requested_plan_type: PlanType | None = None
    requested_action: PrimitiveAction | None = None
    executed_action: PrimitiveAction | None = None
    model_error: str | None = None
    executor_fallback: bool = False
    candidate_error: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.slice, EvaluationSlice):
            raise CandidateEvaluationError("invalid_evaluation_slice")
        if type(self.candidates) is not tuple or any(
            not isinstance(candidate, CandidatePlan)
            for candidate in self.candidates
        ):
            raise CandidateEvaluationError("invalid_evaluation_candidates")
        if type(self.legal_actions) is not frozenset or any(
            not isinstance(action, PrimitiveAction)
            for action in self.legal_actions
        ):
            raise CandidateEvaluationError("invalid_evaluation_legal_actions")
        if self.model_error is not None and not isinstance(self.model_error, str):
            raise CandidateEvaluationError("invalid_model_error")
        if self.candidate_error is not None and not isinstance(
            self.candidate_error, str
        ):
            raise CandidateEvaluationError("invalid_candidate_error")
        if self.model_error is not None and self.candidate_error is not None:
            raise CandidateEvaluationError("ambiguous_evaluation_error")
        if self.model_error is not None or self.candidate_error is not None:
            if self.requested_plan_type is not None or self.requested_action is not None:
                raise CandidateEvaluationError(
                    "error_must_not_have_requested_action"
                )
        if self.requested_plan_type is None and self.requested_action is not None:
            raise CandidateEvaluationError("requested_action_without_plan_type")
        if self.requested_plan_type is not None and self.requested_action is None:
            raise CandidateEvaluationError("requested_plan_without_action")
        if self.requested_action is not None and self.requested_action not in self.legal_actions:
            raise CandidateEvaluationError("requested_action_illegal")
        if self.teacher_action is not None and self.teacher_action not in self.legal_actions:
            raise CandidateEvaluationError("teacher_action_illegal")
        if self.executed_action is None:
            if self.model_error is None and self.candidate_error is None:
                raise CandidateEvaluationError("missing_executed_action")
        elif self.executed_action not in self.legal_actions:
            raise CandidateEvaluationError("executed_action_illegal")
        if type(self.executor_fallback) is not bool:
            raise CandidateEvaluationError("invalid_executor_fallback")
        if self.executor_fallback and self.executed_action is None:
            raise CandidateEvaluationError("fallback_without_executed_action")
        if self.requested_plan_type is PlanType.PASS and (
            self.requested_action is None or not self.requested_action.is_pass
        ):
            raise CandidateEvaluationError("pass_action_mapping_mismatch")
        if self.requested_plan_type is not PlanType.PASS and (
            self.requested_action is not None and self.requested_action.is_pass
        ):
            raise CandidateEvaluationError("nonpass_action_mapping_mismatch")
        if self.candidate_error is not None and self.candidates:
            raise CandidateEvaluationError("candidate_error_with_candidates")
        for candidate in self.candidates:
            if candidate.plan_type is PlanType.PASS:
                if candidate.first_action not in self.legal_actions:
                    raise CandidateEvaluationError("candidate_pass_illegal")
            for action in candidate.actions:
                if action not in self.legal_actions:
                    raise CandidateEvaluationError("candidate_action_illegal")


@dataclass(frozen=True, slots=True)
class SliceMetrics:
    """Immutable counters for one evaluation slice."""

    slice: str
    samples: int
    legal_action_count: int
    candidate_action_count: int
    candidate_legal_action_count: int
    illegal_action_count: int
    candidate_nonempty: int
    teacher_action_frames: int
    teacher_action_covered: int
    requested_pass: int
    executed_move: int
    model_error: int
    executor_fallback: int
    candidate_error: int

    def as_dict(self) -> dict[str, Any]:
        denominator = self.samples or 1
        teacher_denominator = self.teacher_action_frames or 1
        return {
            "samples": self.samples,
            "legal_action_count": self.legal_action_count,
            "candidate_action_count": self.candidate_action_count,
            "candidate_legal_action_count": self.candidate_legal_action_count,
            "illegal_action_count": self.illegal_action_count,
            "candidate_nonempty": self.candidate_nonempty,
            "candidate_nonempty_rate": self.candidate_nonempty / denominator,
            "teacher_action_frames": self.teacher_action_frames,
            "teacher_action_covered": self.teacher_action_covered,
            "candidate_coverage_rate": self.teacher_action_covered
            / teacher_denominator
            if self.teacher_action_frames
            else None,
            "requested_pass": self.requested_pass,
            "executed_move": self.executed_move,
            "model_error": self.model_error,
            "executor_fallback": self.executor_fallback,
            "candidate_error": self.candidate_error,
        }


@dataclass(frozen=True, slots=True)
class CandidateEvaluationReport:
    """Stable, JSON-safe report for candidate coverage and behavior slices."""

    slices: tuple[SliceMetrics, ...]
    protocol: str = BCV2_CANDIDATE_EVALUATION_PROTOCOL

    def as_dict(self) -> dict[str, Any]:
        totals = {
            "samples": sum(item.samples for item in self.slices),
            "legal_action_count": sum(
                item.legal_action_count for item in self.slices
            ),
            "candidate_action_count": sum(
                item.candidate_action_count for item in self.slices
            ),
            "candidate_legal_action_count": sum(
                item.candidate_legal_action_count for item in self.slices
            ),
            "illegal_action_count": sum(
                item.illegal_action_count for item in self.slices
            ),
            "candidate_nonempty": sum(
                item.candidate_nonempty for item in self.slices
            ),
            "teacher_action_frames": sum(
                item.teacher_action_frames for item in self.slices
            ),
            "teacher_action_covered": sum(
                item.teacher_action_covered for item in self.slices
            ),
            "requested_pass": sum(item.requested_pass for item in self.slices),
            "executed_move": sum(item.executed_move for item in self.slices),
            "model_error": sum(item.model_error for item in self.slices),
            "executor_fallback": sum(
                item.executor_fallback for item in self.slices
            ),
            "candidate_error": sum(item.candidate_error for item in self.slices),
        }
        total_samples = totals["samples"] or 1
        total_teacher = totals["teacher_action_frames"] or 1
        totals["candidate_nonempty_rate"] = totals["candidate_nonempty"] / total_samples
        totals["candidate_coverage_rate"] = (
            totals["teacher_action_covered"] / total_teacher
            if totals["teacher_action_frames"]
            else None
        )
        return {
            "protocol": self.protocol,
            "slices": {
                item.slice: item.as_dict()
                for item in self.slices
            },
            "totals": totals,
            "safety": {
                "illegal_action_count": 0,
                "requested_pass_excludes_model_error": True,
                "model_error_excludes_requested_pass": True,
                "executor_fallback_excludes_requested_pass": True,
                "executor_fallback_is_separate": True,
            },
        }

    @property
    def sha256(self) -> str:
        encoded = json.dumps(
            self.as_dict(),
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")
        return sha256(encoded).hexdigest()


class _MutableSliceCounters:
    def __init__(self, slice_name: str) -> None:
        self.slice = slice_name
        self.samples = 0
        self.legal_action_count = 0
        self.candidate_action_count = 0
        self.candidate_legal_action_count = 0
        self.illegal_action_count = 0
        self.candidate_nonempty = 0
        self.teacher_action_frames = 0
        self.teacher_action_covered = 0
        self.requested_pass = 0
        self.executed_move = 0
        self.model_error = 0
        self.executor_fallback = 0
        self.candidate_error = 0

    def freeze(self) -> SliceMetrics:
        return SliceMetrics(
            self.slice,
            self.samples,
            self.legal_action_count,
            self.candidate_action_count,
            self.candidate_legal_action_count,
            self.illegal_action_count,
            self.candidate_nonempty,
            self.teacher_action_frames,
            self.teacher_action_covered,
            self.requested_pass,
            self.executed_move,
            self.model_error,
            self.executor_fallback,
            self.candidate_error,
        )


def _contains_action(
    candidates: tuple[CandidatePlan, ...], action: PrimitiveAction
) -> bool:
    if action.is_pass:
        return any(candidate.plan_type is PlanType.PASS for candidate in candidates)
    return any(
        candidate.first_action == action
        for candidate in candidates
        if candidate.plan_type is not PlanType.FREE_ACTION
    )


def evaluate_candidate_slices(
    samples: Iterable[EvaluationSample],
) -> CandidateEvaluationReport:
    """Evaluate pre-materialized records without opening any data asset."""

    counters = {
        slice_name: _MutableSliceCounters(slice_name.value)
        for slice_name in _SLICE_ORDER
    }
    for sample in samples:
        if not isinstance(sample, EvaluationSample):
            raise CandidateEvaluationError("invalid_evaluation_sample")
        counter = counters[sample.slice]
        counter.samples += 1
        counter.legal_action_count += len(sample.legal_actions)
        candidate_actions = sum(
            len(candidate.actions) for candidate in sample.candidates
        )
        counter.candidate_action_count += candidate_actions
        # EvaluationSample validation rejects illegal candidate actions before
        # this point, so equality is an auditable legality invariant rather than
        # a silently repaired metric.
        counter.candidate_legal_action_count += candidate_actions
        if sample.candidates:
            counter.candidate_nonempty += 1
        if sample.teacher_action is not None:
            counter.teacher_action_frames += 1
            if _contains_action(sample.candidates, sample.teacher_action):
                counter.teacher_action_covered += 1
        if sample.model_error is not None:
            counter.model_error += 1
        elif (
            not sample.executor_fallback
            and sample.requested_plan_type is PlanType.PASS
        ):
            # This branch is deliberately after model_error classification;
            # Executor fallback is also excluded so a fallback can never be
            # reclassified as a clean requested PASS.
            counter.requested_pass += 1
        if sample.executed_action is not None and not sample.executed_action.is_pass:
            counter.executed_move += 1
        if sample.executor_fallback:
            counter.executor_fallback += 1
        if sample.candidate_error is not None:
            counter.candidate_error += 1
    return CandidateEvaluationReport(
        tuple(counters[slice_name].freeze() for slice_name in _SLICE_ORDER)
    )


def _synthetic_plan(
    plan_type: PlanType,
    action: PrimitiveAction,
    turn: int = 0,
) -> CandidatePlan:
    return CandidatePlan(
        plan_type,
        (action,),
        f"synthetic.{plan_type.value}",
        turn,
    )


def synthetic_candidate_slice_fixtures() -> tuple[EvaluationSample, ...]:
    """Return minimal license-safe fixtures for six behavior slices.

    These records contain no map, replay, player, label, checkpoint, or
    holdout data.  They exist solely to verify metric separation and report
    determinism before a future generation is authorized.
    """

    pass_action = PrimitiveAction.pass_turn()
    move_right = PrimitiveAction(False, 1, 1, 3)
    move_down = PrimitiveAction(False, 1, 1, 1)
    move_left = PrimitiveAction(False, 1, 1, 2)
    legal = frozenset((pass_action, move_right, move_down, move_left))
    return (
        EvaluationSample(
            EvaluationSlice.OPENING,
            (_synthetic_plan(PlanType.EXPAND, move_right),),
            legal,
            teacher_action=move_right,
            requested_plan_type=PlanType.EXPAND,
            requested_action=move_right,
            executed_action=move_right,
        ),
        EvaluationSample(
            EvaluationSlice.PRE_CONTACT,
            (_synthetic_plan(PlanType.PASS, pass_action),),
            legal,
            teacher_action=pass_action,
            requested_plan_type=PlanType.PASS,
            requested_action=pass_action,
            executed_action=pass_action,
        ),
        EvaluationSample(
            EvaluationSlice.NO_CONTACT,
            (_synthetic_plan(PlanType.PASS, pass_action),),
            frozenset((pass_action,)),
            teacher_action=pass_action,
            requested_plan_type=PlanType.PASS,
            requested_action=pass_action,
            executed_action=pass_action,
        ),
        EvaluationSample(
            EvaluationSlice.FIRST_CONTACT,
            (_synthetic_plan(PlanType.CAPTURE_CITY, move_down),),
            legal,
            teacher_action=move_down,
            requested_plan_type=PlanType.CAPTURE_CITY,
            requested_action=move_down,
            executed_action=move_down,
        ),
        EvaluationSample(
            EvaluationSlice.DEFENSE,
            (_synthetic_plan(PlanType.DEFEND_GENERAL, move_left),),
            legal,
            teacher_action=move_left,
            requested_plan_type=PlanType.DEFEND_GENERAL,
            requested_action=move_left,
            executed_action=move_left,
        ),
        EvaluationSample(
            EvaluationSlice.TERMINATION,
            (),
            legal,
            executed_action=pass_action,
            model_error="synthetic_model_error",
            executor_fallback=True,
        ),
    )


__all__ = [
    "BCV2_CANDIDATE_EVALUATION_PROTOCOL",
    "CandidateEvaluationError",
    "CandidateEvaluationReport",
    "EvaluationSample",
    "EvaluationSlice",
    "SliceMetrics",
    "evaluate_candidate_slices",
    "synthetic_candidate_slice_fixtures",
]
