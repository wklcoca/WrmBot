"""Fixed R0 selection and fail-closed single-step execution."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Protocol, runtime_checkable

from .contracts import CandidatePlan, PlanType, PrimitiveAction, RuleInput


@dataclass(frozen=True, slots=True)
class PlanSelection:
    candidate: CandidatePlan
    turn: int
    player_id: int
    raw_action: PrimitiveAction | None = None

    def __post_init__(self) -> None:
        if type(self.turn) is not int or self.turn < 0:
            raise ValueError("turn must be a non-negative integer")
        if type(self.player_id) is not int or self.player_id < 0:
            raise ValueError("player_id must be a non-negative integer")
        if self.candidate.plan_type is PlanType.FREE_ACTION:
            if not isinstance(self.raw_action, PrimitiveAction):
                raise ValueError("FREE_ACTION selection requires a raw action")
        elif self.raw_action is not None:
            raise ValueError("only FREE_ACTION selection may carry a raw action")

    @property
    def action(self) -> PrimitiveAction:
        if self.raw_action is not None:
            return self.raw_action
        return self.candidate.first_action


@runtime_checkable
class PlanSelector(Protocol):
    def select(
        self,
        state: RuleInput,
        candidates: tuple[CandidatePlan, ...],
        excluded: frozenset[str] = frozenset(),
        /,
    ) -> PlanSelection:
        """Select one candidate for this state."""


@dataclass(frozen=True, slots=True)
class FixedSelector:
    """Deterministic R1 baseline; learned selection replaces this later."""

    priorities: tuple[PlanType, ...] = (
        PlanType.DEFEND_GENERAL,
        PlanType.INTERCEPT,
        PlanType.CAPTURE_CITY,
        PlanType.EXPAND,
        PlanType.GATHER,
        PlanType.PASS,
    )

    def select(
        self,
        state: RuleInput,
        candidates: tuple[CandidatePlan, ...],
        excluded: frozenset[str] = frozenset(),
        /,
    ) -> PlanSelection:
        for plan_type in self.priorities:
            for candidate in candidates:
                if (
                    candidate.plan_id not in excluded
                    and candidate.plan_type is plan_type
                ):
                    return PlanSelection(
                        candidate=candidate,
                        turn=state.turn,
                        player_id=state.player_id,
                    )
        raise ValueError("no selectable candidate remains")


class ExecutionStatus(str, Enum):
    EXECUTED = "executed"
    FALLBACK_PASS = "fallback_pass"


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    action: PrimitiveAction
    selection: PlanSelection
    status: ExecutionStatus
    rejected: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class PlanExecutor:
    """Execute only the first action, excluding invalid choices in-turn."""

    def execute(
        self,
        state: RuleInput,
        candidates: tuple[CandidatePlan, ...],
        selector: PlanSelector,
        /,
    ) -> ExecutionResult:
        excluded: set[str] = set()
        rejected: list[tuple[str, str]] = []
        while True:
            selection = selector.select(
                state, candidates, frozenset(excluded)
            )
            candidate = selection.candidate
            reason = self._rejection_reason(state, selection)
            if reason is None:
                status = (
                    ExecutionStatus.FALLBACK_PASS
                    if candidate.plan_type is PlanType.PASS and rejected
                    else ExecutionStatus.EXECUTED
                )
                return ExecutionResult(
                    selection.action,
                    selection,
                    status,
                    tuple(rejected),
                )
            if candidate.plan_type is PlanType.PASS:
                raise ValueError(f"canonical PASS was rejected: {reason}")
            excluded.add(candidate.plan_id)
            rejected.append((candidate.plan_id, reason))

    @staticmethod
    def _rejection_reason(
        state: RuleInput, selection: PlanSelection
    ) -> str | None:
        candidate = selection.candidate
        if selection.turn != state.turn or candidate.created_turn != state.turn:
            return "stale_turn"
        if selection.player_id != state.player_id:
            return "wrong_player"
        if selection.action not in state.observable_actions:
            return "not_observably_legal"
        return None
