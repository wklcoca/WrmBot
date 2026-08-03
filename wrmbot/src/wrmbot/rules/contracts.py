"""Stable, dependency-free WrmBot rule and decision contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from hashlib import sha256
import json
from math import isfinite
from typing import Protocol, Sequence, runtime_checkable


CONTRACT_SCHEMA_VERSION = 3

FEATURE_ORDER = (
    "source_armies",
    "movable_armies",
    "capture_margin",
    "fog_type",
    "frontier_gain",
    "source_risk",
    "anchor_distance",
    "is_leaf",
    "target_armies",
    "target_value",
    "route_length",
    "threat_distance",
    "defense_margin",
)


class Direction(IntEnum):
    """Direction values used by the simulator action protocol."""

    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3

    @property
    def delta(self) -> tuple[int, int]:
        return {
            Direction.UP: (-1, 0),
            Direction.DOWN: (1, 0),
            Direction.LEFT: (0, -1),
            Direction.RIGHT: (0, 1),
        }[self]


@dataclass(frozen=True, slots=True)
class PrimitiveAction:
    """One simulator action, encoded as ``[pass,row,col,direction,split]``."""

    is_pass: bool
    row: int = 0
    col: int = 0
    direction: Direction = Direction.UP
    split: bool = False

    def __post_init__(self) -> None:
        if type(self.is_pass) is not bool or type(self.split) is not bool:
            raise TypeError("is_pass and split must be bool")
        if type(self.row) is not int or type(self.col) is not int:
            raise TypeError("row and col must be int")
        if self.row < 0 or self.col < 0:
            raise ValueError("row and col must be non-negative")
        try:
            direction = Direction(self.direction)
        except (TypeError, ValueError) as exc:
            raise ValueError("direction must be an integer from 0 to 3") from exc
        object.__setattr__(self, "direction", direction)
        if self.is_pass and (
            self.row != 0
            or self.col != 0
            or self.direction is not Direction.UP
            or self.split
        ):
            raise ValueError("pass must use canonical form [1,0,0,0,0]")

    @classmethod
    def pass_turn(cls) -> PrimitiveAction:
        return cls(is_pass=True)

    @classmethod
    def from_vector(cls, values: Sequence[int]) -> PrimitiveAction:
        if len(values) != 5:
            raise ValueError("an action vector must contain exactly five integers")
        if any(type(value) is not int for value in values):
            raise TypeError("action vector values must be int")
        is_pass, row, col, direction, split = values
        if is_pass not in (0, 1) or split not in (0, 1):
            raise ValueError("pass and split values must be 0 or 1")
        return cls(bool(is_pass), row, col, Direction(direction), bool(split))

    def as_vector(self) -> tuple[int, int, int, int, int]:
        return (
            int(self.is_pass),
            self.row,
            self.col,
            int(self.direction),
            int(self.split),
        )

    @property
    def destination(self) -> tuple[int, int] | None:
        if self.is_pass:
            return None
        row_delta, col_delta = self.direction.delta
        return self.row + row_delta, self.col + col_delta


class PlanType(str, Enum):
    PASS = "pass"
    FREE_ACTION = "free_action"
    EXPAND = "expand"
    GATHER = "gather"
    CAPTURE_CITY = "capture_city"
    DEFEND_GENERAL = "defend_general"
    INTERCEPT = "intercept"
    SCOUT = "scout"
    RUSH = "rush"


def feature_vector(**values: float) -> tuple[tuple[str, float], ...]:
    """Build a complete feature vector in the schema-defined order."""

    unknown = set(values).difference(FEATURE_ORDER)
    if unknown:
        raise ValueError(f"unknown candidate features: {sorted(unknown)}")
    return tuple((name, float(values.get(name, 0.0))) for name in FEATURE_ORDER)


@dataclass(frozen=True, slots=True)
class CandidatePlan:
    """One immutable, deterministically identified candidate."""

    plan_type: PlanType
    actions: tuple[PrimitiveAction, ...]
    generator: str
    created_turn: int
    target: tuple[int, int] | None = None
    rule_score: float = 0.0
    confidence: float = 1.0
    features: tuple[tuple[str, float], ...] = field(
        default_factory=feature_vector
    )
    plan_id: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.plan_type, PlanType):
            raise TypeError("plan_type must be PlanType")
        if type(self.actions) is not tuple:
            raise TypeError("actions must be a tuple")
        if any(not isinstance(action, PrimitiveAction) for action in self.actions):
            raise TypeError("actions must contain only PrimitiveAction values")
        if self.plan_type is PlanType.FREE_ACTION:
            if self.actions:
                raise ValueError("FREE_ACTION is the only plan with actions=()")
        elif not self.actions:
            raise ValueError("only FREE_ACTION may have actions=()")
        if self.plan_type is PlanType.PASS:
            if self.actions != (PrimitiveAction.pass_turn(),):
                raise ValueError("PASS must contain only canonical [1,0,0,0,0]")
        elif any(action.is_pass for action in self.actions):
            raise ValueError("only PASS may contain a pass action")
        if not isinstance(self.generator, str) or not self.generator.strip():
            raise ValueError("generator must be a non-empty string")
        if type(self.created_turn) is not int or self.created_turn < 0:
            raise ValueError("created_turn must be a non-negative integer")
        if self.target is not None and (
            type(self.target) is not tuple
            or len(self.target) != 2
            or any(type(value) is not int or value < 0 for value in self.target)
        ):
            raise ValueError("target must be None or a non-negative coordinate")
        if not isfinite(self.rule_score):
            raise ValueError("rule_score must be finite")
        if not isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be finite and in [0, 1]")
        if type(self.features) is not tuple:
            raise TypeError("features must be a tuple")
        if tuple(name for name, _ in self.features) != FEATURE_ORDER:
            raise ValueError("features must use the fixed schema feature order")
        for name, value in self.features:
            if type(value) not in (int, float) or not isfinite(value):
                raise ValueError(f"feature {name!r} must be finite and numeric")

        identity = {
            "schema_version": CONTRACT_SCHEMA_VERSION,
            "plan_type": self.plan_type.value,
            "actions": [action.as_vector() for action in self.actions],
            "generator": self.generator,
            "created_turn": self.created_turn,
            "target": self.target,
            "rule_score": self.rule_score,
            "confidence": self.confidence,
            "features": self.features,
        }
        encoded = json.dumps(
            identity,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")
        object.__setattr__(self, "plan_id", sha256(encoded).hexdigest())

    @property
    def first_action(self) -> PrimitiveAction:
        if not self.actions:
            raise ValueError("FREE_ACTION requires a raw action at selection time")
        return self.actions[0]


class Terrain(str, Enum):
    UNKNOWN = "unknown"
    UNKNOWN_STRUCTURE = "unknown_structure"
    LAND = "land"
    MOUNTAIN = "mountain"
    CITY = "city"
    GENERAL = "general"


@dataclass(frozen=True, slots=True)
class CellView:
    """Current observable value of one cell."""

    terrain: Terrain = Terrain.UNKNOWN
    owner: int | None = None
    armies: int | None = None
    visible: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.terrain, Terrain):
            raise TypeError("terrain must be Terrain")
        if self.owner is not None and (
            type(self.owner) is not int or self.owner < -1
        ):
            raise ValueError("owner must be None, -1 (neutral), or a player id")
        if self.armies is not None and (
            type(self.armies) is not int or self.armies < 0
        ):
            raise ValueError("armies must be None or a non-negative integer")
        if type(self.visible) is not bool:
            raise TypeError("visible must be bool")
        if self.visible and self.armies is None:
            raise ValueError("a visible cell must have known armies")
        if (
            self.visible
            and self.terrain is not Terrain.MOUNTAIN
            and self.owner is None
        ):
            raise ValueError(
                "a visible non-mountain cell must have a known owner"
            )


@dataclass(frozen=True, slots=True)
class RuleInput:
    """One immutable player observation and its observable action set."""

    turn: int
    player_id: int
    board: tuple[tuple[CellView, ...], ...]
    observable_actions: frozenset[PrimitiveAction]
    schema_version: int = CONTRACT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != CONTRACT_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported schema_version: {self.schema_version}"
            )
        if type(self.turn) is not int or self.turn < 0:
            raise ValueError("turn must be a non-negative integer")
        if type(self.player_id) is not int or self.player_id < 0:
            raise ValueError("player_id must be a non-negative integer")
        if type(self.board) is not tuple or not self.board:
            raise ValueError("board must be a non-empty tuple of rows")
        width = len(self.board[0]) if type(self.board[0]) is tuple else 0
        if width == 0:
            raise ValueError("board rows must be non-empty tuples")
        for row in self.board:
            if type(row) is not tuple or len(row) != width:
                raise ValueError("board must be rectangular and deeply immutable")
            if any(not isinstance(cell, CellView) for cell in row):
                raise TypeError("board rows must contain only CellView values")
        if type(self.observable_actions) is not frozenset:
            raise TypeError("observable_actions must be a frozenset")
        for action in self.observable_actions:
            if not isinstance(action, PrimitiveAction):
                raise TypeError(
                    "observable_actions must contain PrimitiveAction values"
                )
            if action.is_pass:
                continue
            destination = action.destination
            assert destination is not None
            if not (
                0 <= action.row < self.height
                and 0 <= action.col < self.width
                and 0 <= destination[0] < self.height
                and 0 <= destination[1] < self.width
            ):
                raise ValueError("observable actions must stay inside the board")
        if PrimitiveAction.pass_turn() not in self.observable_actions:
            raise ValueError("observable_actions must include canonical pass")

    @property
    def height(self) -> int:
        return len(self.board)

    @property
    def width(self) -> int:
        return len(self.board[0])

    def is_observably_legal(self, action: PrimitiveAction) -> bool:
        return action in self.observable_actions


@dataclass(frozen=True, slots=True)
class RuleOutput:
    candidates: tuple[CandidatePlan, ...]
    diagnostics: tuple[str, ...] = ()
    schema_version: int = CONTRACT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != CONTRACT_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported schema_version: {self.schema_version}"
            )
        if type(self.candidates) is not tuple:
            raise TypeError("candidates must be a tuple")
        if any(not isinstance(plan, CandidatePlan) for plan in self.candidates):
            raise TypeError("candidates must contain only CandidatePlan values")
        identifiers = [plan.plan_id for plan in self.candidates]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("candidate plan ids must be unique")
        if type(self.diagnostics) is not tuple or any(
            not isinstance(item, str) for item in self.diagnostics
        ):
            raise TypeError("diagnostics must be a tuple of strings")


@runtime_checkable
class PlanGenerator(Protocol):
    def generate(self, state: RuleInput, /) -> tuple[CandidatePlan, ...]:
        """Generate deterministic candidates from one observation."""


@runtime_checkable
class RuleEngine(Protocol):
    def evaluate(self, state: RuleInput, /) -> RuleOutput:
        """Generate candidates without mutating ``state``."""
