"""Causal, synthetic-only derived features for BC-v2 Generation 1.

This module is deliberately independent of the BC-v1 model and trainer.  It
defines a small, versioned feature contract that can be exercised with
``RuleInput`` fixtures before any v2 data generation is authorized.

Every feature at turn ``t`` is a function of observations ``0..t`` and the
explicit :class:`BCV2G1MapRules` value.  Hidden cells are never inspected for
owner, armies, or terrain.  The two derived channels that can have values on
known cells only (threat pressure and path distance) use visible, traversable
terrain as their graph; unknown cells and mountains are never traversed.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
from typing import Any, Iterable, Sequence

from wrmbot.rules import RuleInput, Terrain


BCV2_G1_FEATURE_CONTRACT_ID = "bcv2-g1-feature-contract-v1"
BCV2_G1_FEATURE_CONTRACT_VERSION = 1
BCV2_G1_FEATURE_NAMES = (
    "threat_pressure",
    "army_delta",
    "ownership_freshness",
    "distance_to_own_general",
    "distance_to_known_enemy",
)
BCV2_G1_FEATURE_CHANNELS = len(BCV2_G1_FEATURE_NAMES)


def _canonical_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("ascii")


def bcv2_g1_feature_contract() -> dict[str, Any]:
    """Return the public, immutable G1 feature contract description."""

    return {
        "contract_id": BCV2_G1_FEATURE_CONTRACT_ID,
        "contract_version": BCV2_G1_FEATURE_CONTRACT_VERSION,
        "causal_input": "observation_0_through_t_and_map_rules_only",
        "hidden_information": "never_read_hidden_cell_fields",
        "unknown_cells": "zero_for_threat; distance_uses_unreachable_one; freshness_is_one",
        "mountains": "static_blocked_cells; never_traversed",
        "channels": [
            {
                "name": "threat_pressure",
                "dtype": "float32",
                "range": [0.0, 1.0],
                "definition": "visible_enemy_armies_over_visible_traversable_paths_only",
            },
            {
                "name": "army_delta",
                "dtype": "float32",
                "range": [-1.0, 1.0],
                "definition": "current_minus_previous_armies_when_both_frames_are_visible_and_owner_matches",
            },
            {
                "name": "ownership_freshness",
                "dtype": "float32",
                "range": [0.0, 1.0],
                "definition": "turns_since_last_visible_owner_fact_clipped_by_map_rules_horizon",
            },
            {
                "name": "distance_to_own_general",
                "dtype": "float32",
                "range": [0.0, 1.0],
                "definition": "visible_traversable_path_distance_to_visible_own_general",
            },
            {
                "name": "distance_to_known_enemy",
                "dtype": "float32",
                "range": [0.0, 1.0],
                "definition": "visible_traversable_path_distance_to_visible_enemy_cell",
            },
        ],
        "normalization": {
            "army_delta_scale": "map_rules.max_army_delta",
            "threat_army_scale": "map_rules.max_army_scale",
            "distance_scale": "max(1, height + width - 2)",
            "freshness_scale": "map_rules.freshness_horizon_turns",
        },
        "protocol_boundary": "synthetic_only_no_bc_v1_or_real_generation_changes",
    }


BCV2_G1_FEATURE_CONTRACT_SHA256 = sha256(
    _canonical_bytes(bcv2_g1_feature_contract())
).hexdigest()


@dataclass(frozen=True, slots=True)
class BCV2G1MapRules:
    """Explicit numeric rules used by the causal feature projection.

    These are normalization constants, not strategic rules.  A future map
    ruleset must use a new feature contract or a separately bound rules
    fingerprint rather than silently changing these values.
    """

    max_army_delta: float = 128.0
    max_army_scale: float = 128.0
    freshness_horizon_turns: int = 128

    def __post_init__(self) -> None:
        for name in ("max_army_delta", "max_army_scale"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not isfinite(float(value)):
                raise ValueError(f"{name}_must_be_finite")
            if float(value) <= 0.0:
                raise ValueError(f"{name}_must_be_positive")
        if type(self.freshness_horizon_turns) is not int or self.freshness_horizon_turns < 1:
            raise ValueError("freshness_horizon_turns_must_be_positive")

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_army_delta": float(self.max_army_delta),
            "max_army_scale": float(self.max_army_scale),
            "freshness_horizon_turns": self.freshness_horizon_turns,
        }

    @property
    def sha256(self) -> str:
        return sha256(_canonical_bytes(self.to_dict())).hexdigest()


def _freeze_grid(values: Iterable[Iterable[float]]) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(float(item) for item in row) for row in values)


@dataclass(frozen=True, slots=True)
class BCV2G1FeatureFrame:
    """One causal frame, represented as channel-major immutable tuples."""

    turn: int
    player_id: int
    channel_names: tuple[str, ...]
    values: tuple[tuple[tuple[float, ...], ...], ...]
    contract_id: str = BCV2_G1_FEATURE_CONTRACT_ID
    contract_sha256: str = BCV2_G1_FEATURE_CONTRACT_SHA256
    map_rules_sha256: str = ""

    def __post_init__(self) -> None:
        if type(self.turn) is not int or self.turn < 0:
            raise ValueError("invalid_feature_turn")
        if type(self.player_id) is not int or self.player_id < 0:
            raise ValueError("invalid_feature_player")
        if self.channel_names != BCV2_G1_FEATURE_NAMES:
            raise ValueError("feature_channel_order_mismatch")
        if self.contract_id != BCV2_G1_FEATURE_CONTRACT_ID:
            raise ValueError("feature_contract_id_mismatch")
        if self.contract_sha256 != BCV2_G1_FEATURE_CONTRACT_SHA256:
            raise ValueError("feature_contract_sha256_mismatch")
        if not self.map_rules_sha256:
            raise ValueError("missing_map_rules_sha256")
        if len(self.values) != BCV2_G1_FEATURE_CHANNELS or not self.values:
            raise ValueError("invalid_feature_channel_count")
        height = len(self.values[0])
        width = len(self.values[0][0]) if height else 0
        if height < 1 or width < 1:
            raise ValueError("invalid_feature_grid_shape")
        for channel in self.values:
            if len(channel) != height or any(len(row) != width for row in channel):
                raise ValueError("feature_grid_shape_mismatch")
            for row in channel:
                for value in row:
                    if type(value) not in (int, float) or not isfinite(float(value)):
                        raise ValueError("non_finite_feature")

    @property
    def shape(self) -> tuple[int, int, int]:
        return (len(self.values), len(self.values[0]), len(self.values[0][0]))

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract_id": self.contract_id,
            "contract_sha256": self.contract_sha256,
            "map_rules_sha256": self.map_rules_sha256,
            "turn": self.turn,
            "player_id": self.player_id,
            "channel_names": list(self.channel_names),
            "values": [
                [list(row) for row in channel]
                for channel in self.values
            ],
        }

    @property
    def sha256(self) -> str:
        return sha256(_canonical_bytes(self.to_dict())).hexdigest()


def _validate_history(
    history: Sequence[RuleInput], upto_turn: int | None
) -> tuple[tuple[RuleInput, ...], RuleInput]:
    values = tuple(history)
    if not values:
        raise ValueError("empty_feature_history")
    if any(not isinstance(item, RuleInput) for item in values):
        raise TypeError("feature_history_requires_rule_inputs")
    if upto_turn is None:
        stop = len(values)
    else:
        if type(upto_turn) is not int or not 0 <= upto_turn < len(values):
            raise ValueError("invalid_feature_upto_turn")
        stop = upto_turn + 1
    prefix = values[:stop]
    first = prefix[0]
    if first.turn != 0:
        raise ValueError("feature_history_must_start_at_turn_zero")
    height, width = first.height, first.width
    for index, item in enumerate(prefix):
        if item.turn != index:
            raise ValueError("feature_history_turn_discontinuity")
        if item.player_id != first.player_id:
            raise ValueError("feature_history_player_changed")
        if (item.height, item.width) != (height, width):
            raise ValueError("feature_history_board_shape_changed")
    return prefix, prefix[-1]


def _visible_owner(cell: Any) -> bool:
    return bool(
        cell.visible
        and cell.terrain is not Terrain.MOUNTAIN
        and cell.owner is not None
    )


def _pathable(cell: Any) -> bool:
    return bool(
        cell.visible
        and cell.terrain
        in (Terrain.LAND, Terrain.CITY, Terrain.GENERAL)
    )


def _neighbors(row: int, col: int, height: int, width: int) -> Iterable[tuple[int, int]]:
    if row > 0:
        yield row - 1, col
    if row + 1 < height:
        yield row + 1, col
    if col > 0:
        yield row, col - 1
    if col + 1 < width:
        yield row, col + 1


def _distance_map(
    board: tuple[tuple[Any, ...], ...], targets: set[tuple[int, int]]
) -> list[list[int | None]]:
    height, width = len(board), len(board[0])
    distances: list[list[int | None]] = [
        [None for _ in range(width)] for _ in range(height)
    ]
    queue: deque[tuple[int, int]] = deque()
    for row, col in sorted(targets):
        if _pathable(board[row][col]):
            distances[row][col] = 0
            queue.append((row, col))
    while queue:
        row, col = queue.popleft()
        current = distances[row][col]
        assert current is not None
        for next_row, next_col in _neighbors(row, col, height, width):
            if not _pathable(board[next_row][next_col]):
                continue
            if distances[next_row][next_col] is None:
                distances[next_row][next_col] = current + 1
                queue.append((next_row, next_col))
    return distances


def _normalize_distance(distance: int | None, height: int, width: int) -> float:
    if distance is None:
        return 1.0
    scale = max(1, height + width - 2)
    return min(1.0, float(distance) / float(scale))


def _threat_pressure(
    observation: RuleInput, rules: BCV2G1MapRules
) -> list[list[float]]:
    board = observation.board
    height, width = observation.height, observation.width
    sources: list[tuple[int, int, int]] = []
    for row, cells in enumerate(board):
        for col, cell in enumerate(cells):
            if (
                _pathable(cell)
                and cell.owner is not None
                and cell.owner not in (observation.player_id, -1)
            ):
                assert cell.armies is not None
                sources.append((row, col, cell.armies))
    result = [[0.0 for _ in range(width)] for _ in range(height)]
    for source_row, source_col, armies in sources:
        distances = _distance_map(board, {(source_row, source_col)})
        pressure = min(1.0, max(0.0, float(armies) / rules.max_army_scale))
        for row in range(height):
            for col in range(width):
                distance = distances[row][col]
                if distance is None:
                    continue
                result[row][col] += pressure / float(distance + 1)
    for row in range(height):
        for col in range(width):
            result[row][col] = min(1.0, result[row][col]) if _pathable(board[row][col]) else 0.0
    return result


def _army_delta(
    previous: RuleInput | None,
    current: RuleInput,
    rules: BCV2G1MapRules,
) -> list[list[float]]:
    result = [[0.0 for _ in range(current.width)] for _ in range(current.height)]
    if previous is None:
        return result
    for row in range(current.height):
        for col in range(current.width):
            now, before = current.board[row][col], previous.board[row][col]
            if not (_visible_owner(now) and _visible_owner(before)):
                continue
            if now.owner != before.owner or now.armies is None or before.armies is None:
                continue
            value = (float(now.armies) - float(before.armies)) / rules.max_army_delta
            result[row][col] = max(-1.0, min(1.0, value))
    return result


def _ownership_freshness(
    history: tuple[RuleInput, ...], current: RuleInput, rules: BCV2G1MapRules
) -> list[list[float]]:
    result = [[1.0 for _ in range(current.width)] for _ in range(current.height)]
    for row in range(current.height):
        for col in range(current.width):
            cell = current.board[row][col]
            if cell.terrain is Terrain.MOUNTAIN:
                result[row][col] = 0.0
                continue
            last_seen: int | None = None
            for item in reversed(history):
                if _visible_owner(item.board[row][col]):
                    last_seen = item.turn
                    break
            if last_seen is not None:
                result[row][col] = min(
                    1.0,
                    float(current.turn - last_seen)
                    / float(rules.freshness_horizon_turns),
                )
    return result


def _distance_feature(
    observation: RuleInput, targets: set[tuple[int, int]]
) -> list[list[float]]:
    distances = _distance_map(observation.board, targets)
    return [
        [
            _normalize_distance(distances[row][col], observation.height, observation.width)
            if _pathable(observation.board[row][col])
            else 1.0
            for col in range(observation.width)
        ]
        for row in range(observation.height)
    ]


def compute_bcv2_g1_features(
    history: Sequence[RuleInput],
    *,
    map_rules: BCV2G1MapRules | None = None,
    upto_turn: int | None = None,
) -> BCV2G1FeatureFrame:
    """Compute the feature frame at ``upto_turn`` using only its causal prefix.

    ``upto_turn`` is intentionally explicit so an offline caller can pass a
    longer episode while proving that future frames do not affect the current
    result.  Online callers can use :class:`BCV2G1FeatureState`, which enforces
    turn-zero initialization and contiguous observations.
    """

    rules = map_rules or BCV2G1MapRules()
    prefix, current = _validate_history(history, upto_turn)
    previous = prefix[-2] if len(prefix) > 1 else None
    own_general = {
        (row, col)
        for row, cells in enumerate(current.board)
        for col, cell in enumerate(cells)
        if _pathable(cell)
        and cell.terrain is Terrain.GENERAL
        and cell.owner == current.player_id
    }
    known_enemy = {
        (row, col)
        for row, cells in enumerate(current.board)
        for col, cell in enumerate(cells)
        if _pathable(cell)
        and cell.owner is not None
        and cell.owner not in (current.player_id, -1)
    }
    channels = (
        _threat_pressure(current, rules),
        _army_delta(previous, current, rules),
        _ownership_freshness(prefix, current, rules),
        _distance_feature(current, own_general),
        _distance_feature(current, known_enemy),
    )
    frozen = tuple(_freeze_grid(channel) for channel in channels)
    return BCV2G1FeatureFrame(
        turn=current.turn,
        player_id=current.player_id,
        channel_names=BCV2_G1_FEATURE_NAMES,
        values=frozen,
        map_rules_sha256=rules.sha256,
    )


class BCV2G1FeatureState:
    """Small online adapter sharing the exact offline feature implementation."""

    def __init__(self, *, map_rules: BCV2G1MapRules | None = None) -> None:
        self.map_rules = map_rules or BCV2G1MapRules()
        self._history: list[RuleInput] = []

    def reset(self) -> None:
        self._history.clear()

    def advance(self, observation: RuleInput) -> BCV2G1FeatureFrame:
        if not isinstance(observation, RuleInput):
            raise TypeError("feature_state_requires_rule_input")
        if self._history:
            previous = self._history[-1]
            if observation.turn != previous.turn + 1:
                raise ValueError("feature_state_turn_discontinuity")
            if observation.player_id != previous.player_id:
                raise ValueError("feature_state_player_changed")
            if (observation.height, observation.width) != (previous.height, previous.width):
                raise ValueError("feature_state_board_shape_changed")
        elif observation.turn != 0:
            raise ValueError("feature_state_requires_turn_zero")
        self._history.append(observation)
        return compute_bcv2_g1_features(self._history, map_rules=self.map_rules)

    @property
    def turn(self) -> int | None:
        return self._history[-1].turn if self._history else None


__all__ = [
    "BCV2_G1_FEATURE_CHANNELS",
    "BCV2_G1_FEATURE_CONTRACT_ID",
    "BCV2_G1_FEATURE_CONTRACT_SHA256",
    "BCV2_G1_FEATURE_CONTRACT_VERSION",
    "BCV2_G1_FEATURE_NAMES",
    "BCV2G1FeatureFrame",
    "BCV2G1FeatureState",
    "BCV2G1MapRules",
    "bcv2_g1_feature_contract",
    "compute_bcv2_g1_features",
]
