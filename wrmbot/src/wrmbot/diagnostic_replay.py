"""Information-complete, private diagnostic replays for simulator games.

The recorder is optional and observes immutable simulator values. It does not
participate in policy selection or environment stepping. Replay payloads are
intended for ignored local ``wrmbot/runs`` directories, not the public repo.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from generals import get_observation

from wrmbot.dataset import (
    REPLAY_TRAIN,
    load_dataset_lock,
    verify_dataset_lock,
)
from wrmbot.rules import PrimitiveAction


REPLAY_SCHEMA = "wrmbot-private-diagnostic-replay-v1"
_DIMENSION_PREFIX_LIMIT = 16_384
_WIDTH_RE = re.compile(rb'"mapWidth"\s*:\s*(\d+)')
_HEIGHT_RE = re.compile(rb'"mapHeight"\s*:\s*(\d+)')
BEHAVIOR_KINDS = (
    "sustained_passivity",
    "back_and_forth",
    "repeated_exploration",
    "enemy_left_view",
    "target_switch",
    "idle_armies",
    "failed_concentration",
    "advantage_not_converted",
)


def _ints(value: Any) -> list[Any] | int:
    raw = value.tolist() if hasattr(value, "tolist") else value
    if isinstance(raw, list):
        return [_ints(item) for item in raw]
    return int(raw)


def _bools(value: Any) -> list[Any] | bool:
    raw = value.tolist() if hasattr(value, "tolist") else value
    if isinstance(raw, list):
        return [_bools(item) for item in raw]
    return bool(raw)


def _owner_grid(state: Any) -> list[int]:
    height, width = state.armies.shape
    result: list[int] = []
    for row in range(height):
        for col in range(width):
            result.append(
                -2
                if bool(state.mountains[row, col])
                else 0
                if bool(state.ownership[0, row, col])
                else 1
                if bool(state.ownership[1, row, col])
                else -1
            )
    return result


def _owner_at(state: Any, row: int, col: int) -> int:
    if bool(state.mountains[row, col]):
        return -2
    if bool(state.ownership[0, row, col]):
        return 0
    if bool(state.ownership[1, row, col]):
        return 1
    return -1


def serialize_full_state(state: Any) -> dict[str, Any]:
    """Serialize every board value needed to reproduce one displayed frame."""

    height, width = state.armies.shape
    army_totals = [
        sum(
            int(state.armies[row, col])
            for row in range(height)
            for col in range(width)
            if bool(state.ownership[player, row, col])
        )
        for player in (0, 1)
    ]
    land_totals = [
        sum(
            bool(state.ownership[player, row, col])
            for row in range(height)
            for col in range(width)
        )
        for player in (0, 1)
    ]
    general_positions = [
        [int(value) for value in state.general_positions[player].tolist()]
        for player in (0, 1)
    ]
    generals = []
    for player, (row, col) in enumerate(general_positions):
        generals.append({
            "player": player,
            "index": row * width + col,
            "owner": _owner_at(state, row, col),
            "alive": bool(state.ownership[player, row, col]),
        })
    cities = []
    mountains = []
    for row in range(height):
        for col in range(width):
            index = row * width + col
            if bool(state.castles[row, col]):
                cities.append({
                    "index": index,
                    "owner": _owner_at(state, row, col),
                    "army": int(state.armies[row, col]),
                })
            if bool(state.mountains[row, col]):
                mountains.append(index)
    return {
        "turn": int(state.time),
        "winner": int(state.winner),
        "height": int(height),
        "width": int(width),
        "armies": [int(item) for row in state.armies.tolist() for item in row],
        "owners": _owner_grid(state),
        "land": land_totals,
        "army": army_totals,
        "generals": generals,
        "cities": cities,
        "mountains": mountains,
    }


def serialize_observation(observation: Any, player_id: int) -> dict[str, Any]:
    """Serialize the exact fogged observation supplied to BC-v0."""

    height, width = observation.armies.shape
    visible: list[int] = []
    armies: list[int | None] = []
    owners: list[int | None] = []
    terrain: list[str] = []
    for row in range(height):
        for col in range(width):
            hidden_structure = bool(observation.structures_in_fog[row, col])
            fog = bool(observation.fog_cells[row, col]) or hidden_structure
            is_visible = not fog
            visible.append(int(is_visible))
            armies.append(int(observation.armies[row, col]) if is_visible else None)
            if not is_visible:
                owners.append(None)
            elif bool(observation.owned_cells[row, col]):
                owners.append(player_id)
            elif bool(observation.opponent_cells[row, col]):
                owners.append(1 - player_id)
            elif bool(observation.neutral_cells[row, col]):
                owners.append(-1)
            else:
                owners.append(-2)
            terrain.append(
                "unknown_structure"
                if hidden_structure
                else "fog"
                if bool(observation.fog_cells[row, col])
                else "mountain"
                if bool(observation.mountains[row, col])
                else "general"
                if bool(observation.generals[row, col])
                else "city"
                if bool(observation.castles[row, col])
                else "land"
            )
    return {
        "player": player_id,
        "turn": int(observation.timestep),
        "height": int(height),
        "width": int(width),
        "visible": visible,
        "armies": armies,
        "owners": owners,
        "terrain": terrain,
        "land": [
            int(observation.owned_land_count),
            int(observation.opponent_land_count),
        ],
        "army": [
            int(observation.owned_army_count),
            int(observation.opponent_army_count),
        ],
    }


def serialize_action(action: PrimitiveAction, *, executed: bool = True) -> dict[str, Any]:
    destination = action.destination
    return {
        "vector": list(action.as_vector()),
        "kind": "pass" if action.is_pass else "half" if action.split else "full",
        "source": None if action.is_pass else [action.row, action.col],
        "destination": None if destination is None else list(destination),
        "executed": executed,
    }


def serialize_policy_decision(decision: Any) -> dict[str, Any] | None:
    rule_decision = decision.rule_decision
    if rule_decision is None:
        return None
    selection = rule_decision.result.selection
    candidate = selection.candidate
    return {
        "plan_id": candidate.plan_id,
        "plan_type": candidate.plan_type.value,
        "target": list(candidate.target) if candidate.target is not None else None,
        "execution_status": rule_decision.result.status.value,
        "diagnostics": list(decision.diagnostics),
    }


@dataclass(frozen=True, slots=True)
class ActionTrace:
    order: tuple[int, int]
    requested: tuple[PrimitiveAction, PrimitiveAction]
    actual: tuple[PrimitiveAction, PrimitiveAction]


class DiagnosticReplayRecorder:
    """In-memory recorder attached to exactly one ``run_policy_game`` call."""

    def __init__(
        self,
        *,
        perspective_player: int,
        classification: str,
        provenance: Mapping[str, Any] | None = None,
    ) -> None:
        if perspective_player not in (0, 1):
            raise ValueError("perspective_player must be 0 or 1")
        if not classification:
            raise ValueError("classification must not be empty")
        self.perspective_player = perspective_player
        self.classification = classification
        self.provenance = dict(provenance or {})
        self._document: dict[str, Any] | None = None
        self._terminal_state: Any | None = None
        self._frames: list[dict[str, Any]] = []

    def start_game(
        self,
        *,
        game_id: str,
        seed: int,
        policy_ids: tuple[str, str],
        config: Any,
        state: Any,
    ) -> None:
        if self._document is not None:
            raise RuntimeError("recorder_already_started")
        height, width = state.armies.shape
        self._document = {
            "schema": REPLAY_SCHEMA,
            "classification": self.classification,
            "game_id": game_id,
            "seed": seed,
            "policy_ids": list(policy_ids),
            "bc_player": self.perspective_player,
            "map": {"height": int(height), "width": int(width)},
            "config": {
                "grid_dims": list(config.grid_dims),
                "truncation": config.truncation,
                "pool_size": config.pool_size,
            },
            "provenance": self.provenance,
            "frames": self._frames,
        }

    def record_turn(
        self,
        *,
        state: Any,
        observations: tuple[Any, Any],
        decisions: tuple[Any, Any],
        trace: ActionTrace,
        terminal_state: Any,
    ) -> None:
        if self._document is None:
            raise RuntimeError("recorder_not_started")
        actions = []
        for player in (0, 1):
            requested = serialize_action(trace.requested[player])
            actual_action = trace.actual[player]
            actual = serialize_action(
                actual_action,
                executed=actual_action == trace.requested[player],
            )
            actions.append({
                "player": player,
                "policy_id": self._document["policy_ids"][player],
                "requested": requested,
                "actual": actual,
                "order": trace.order.index(player),
                "decision": serialize_policy_decision(decisions[player]),
            })
        self._frames.append({
            "turn": int(state.time),
            "state": serialize_full_state(state),
            "bc_view": serialize_observation(
                observations[self.perspective_player], self.perspective_player
            ),
            "actions": actions,
            "events": [],
        })
        self._terminal_state = terminal_state

    def finish_game(self, result: Any) -> None:
        if self._document is None or self._terminal_state is None:
            raise RuntimeError("recorder_has_no_frames")
        terminal_observation = get_observation(
            self._terminal_state, self.perspective_player
        )
        self._frames.append({
            "turn": int(self._terminal_state.time),
            "state": serialize_full_state(self._terminal_state),
            "bc_view": serialize_observation(
                terminal_observation, self.perspective_player
            ),
            "actions": [],
            "events": [],
        })
        self._document["result"] = {
            "winner": result.winner,
            "turns": result.turns,
            "terminated": result.terminated,
            "truncated": result.truncated,
            "termination_reason": result.termination_reason,
            "action_trajectory_sha256": result.trajectory_sha256,
            "illegal_actions": list(result.illegal_actions),
            "mask_mismatches": result.mask_mismatches,
            "executor_fallbacks": list(result.executor_fallbacks),
        }
        annotate_bc_behavior(self._document)

    @property
    def document(self) -> dict[str, Any]:
        if self._document is None or "result" not in self._document:
            raise RuntimeError("recorder_not_finished")
        return self._document


def _manhattan(left: Sequence[int], right: Sequence[int]) -> int:
    return abs(int(left[0]) - int(right[0])) + abs(int(left[1]) - int(right[1]))


def _event(
    turn: int,
    kind: str,
    title: str,
    detail: str,
    *,
    severity: str = "warning",
    cells: Sequence[int] = (),
) -> dict[str, Any]:
    return {
        "turn": turn,
        "kind": kind,
        "title": title,
        "detail": detail,
        "severity": severity,
        "cells": list(cells),
    }


def annotate_bc_behavior(document: dict[str, Any]) -> None:
    """Attach deterministic, review-oriented BC-v0 behavior markers."""

    frames = document["frames"]
    bc_player = int(document["bc_player"])
    width = int(document["map"]["width"])
    events: list[dict[str, Any]] = []
    prior_move: tuple[list[int], list[int]] | None = None
    explored: Counter[int] = Counter()
    recent_sources: list[tuple[int, int]] = []
    prior_enemies: set[int] = set()
    prior_target: list[int] | None = None
    advantage_start: int | None = None
    requested_passes = 0
    actual_passes = 0
    rejected_requests = 0
    movement_actions = 0

    for frame_index, frame in enumerate(frames[:-1]):
        turn = int(frame["turn"])
        state = frame["state"]
        view = frame["bc_view"]
        bc_action = frame["actions"][bc_player]
        action = bc_action["actual"]
        requested = bc_action["requested"]
        requested_passes += int(requested["kind"] == "pass")
        actual_passes += int(action["kind"] == "pass")
        rejected_requests += int(not action["executed"])
        source = action["source"]
        destination = action["destination"]
        if source is not None and destination is not None and action["executed"]:
            movement_actions += 1
            source_index = int(source[0]) * width + int(source[1])
            destination_index = int(destination[0]) * width + int(destination[1])
            if prior_move is not None and source == prior_move[1] and destination == prior_move[0]:
                events.append(_event(
                    turn,
                    "back_and_forth",
                    "Immediate backtrack",
                    "BC-v0 reversed its preceding move instead of preserving progress.",
                    cells=(source_index, destination_index),
                ))
            if not bool(view["visible"][destination_index]):
                explored[destination_index] += 1
                if explored[destination_index] >= 2:
                    events.append(_event(
                        turn,
                        "repeated_exploration",
                        "Repeated blind exploration",
                        "BC-v0 moved toward the same hidden tile more than once.",
                        cells=(destination_index,),
                    ))
            prior_move = (source, destination)
            recent_sources.append((turn, source_index))

        visible_enemies = {
            index
            for index, owner in enumerate(view["owners"])
            if owner == 1 - bc_player
        }
        lost = prior_enemies - visible_enemies
        for cell in sorted(lost):
            row, col = divmod(cell, width)
            reacted = False
            for future in frames[frame_index: min(len(frames) - 1, frame_index + 4)]:
                future_action = future["actions"][bc_player]["actual"]
                future_destination = future_action["destination"]
                if future_destination is not None and _manhattan(
                    future_destination, (row, col)
                ) <= 2:
                    reacted = True
                    break
            events.append(_event(
                turn,
                "enemy_left_view",
                "Enemy left vision",
                (
                    "BC-v0 reacted within three turns."
                    if reacted
                    else "No move approached the last seen enemy location within three turns."
                ),
                severity="info" if reacted else "warning",
                cells=(cell,),
            ))
        prior_enemies = visible_enemies

        decision = bc_action.get("decision")
        target = decision.get("target") if isinstance(decision, dict) else None
        if target is not None and prior_target is not None and target != prior_target:
            distance = _manhattan(target, prior_target)
            if distance >= 4:
                events.append(_event(
                    turn,
                    "target_switch",
                    "Abrupt target switch",
                    f"Selected target moved {distance} cells between consecutive turns.",
                    cells=(target[0] * width + target[1],),
                    severity="info",
                ))
        if target is not None:
            prior_target = target

        if turn > 0 and turn % 25 == 0:
            cutoff = turn - 25
            active_sources = {index for seen_turn, index in recent_sources if seen_turn >= cutoff}
            recent_sources = [item for item in recent_sources if item[0] >= cutoff]
            armies = state["armies"]
            owners = state["owners"]
            total = int(state["army"][bc_player])
            idle = sum(
                army
                for index, (army, owner) in enumerate(zip(armies, owners))
                if owner == bc_player and index not in active_sources
            )
            if total >= 20 and idle >= 15 and idle / max(total, 1) >= 0.5:
                events.append(_event(
                    turn,
                    "idle_armies",
                    "Large idle army share",
                    f"{idle}/{total} armies sat on sources unused for 25 turns.",
                ))

        if turn > 0 and turn % 50 == 0:
            owned_armies = [
                army for army, owner in zip(state["armies"], state["owners"])
                if owner == bc_player
            ]
            total = sum(owned_armies)
            largest = max(owned_armies, default=0)
            if total >= 30 and largest / total < 0.35:
                events.append(_event(
                    turn,
                    "failed_concentration",
                    "Forces remain dispersed",
                    f"Largest stack held only {largest}/{total} armies.",
                ))

        opponent = 1 - bc_player
        advantage = (
            state["land"][opponent] > 0
            and state["land"][bc_player] >= state["land"][opponent] * 1.25
            and state["army"][bc_player] >= state["army"][opponent] * 1.25
        )
        if advantage and advantage_start is None:
            advantage_start = turn
        elif not advantage and advantage_start is not None:
            if turn - advantage_start >= 50:
                events.append(_event(
                    advantage_start,
                    "advantage_not_converted",
                    "Advantage not converted",
                    (
                        "Land and army advantage persisted for "
                        f"{turn - advantage_start} turns without a finish."
                    ),
                    severity="critical",
                ))
            advantage_start = None

    terminal_turn = int(frames[-1]["turn"])
    action_turns = max(0, len(frames) - 1)
    if action_turns >= 25 and actual_passes == action_turns:
        events.append(_event(
            0,
            "sustained_passivity",
            "No moves for the entire game",
            (
                f"BC-v0 requested and executed PASS on all {action_turns} turns; "
                "it never expanded, explored, gathered, or attacked."
            ),
            severity="critical",
        ))
    if advantage_start is not None and terminal_turn - advantage_start >= 50:
        events.append(_event(
            advantage_start,
            "advantage_not_converted",
            "Advantage not converted",
            f"Land and army advantage persisted through turn {terminal_turn} without a finish.",
            severity="critical",
        ))

    events.sort(key=lambda item: (item["turn"], item["kind"], item["cells"]))
    events_by_turn: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for item in events:
        events_by_turn[int(item["turn"])].append(item)
    for frame in frames:
        frame["events"] = events_by_turn.get(int(frame["turn"]), [])
    observed_counts = Counter(item["kind"] for item in events)
    counts = {kind: observed_counts.get(kind, 0) for kind in BEHAVIOR_KINDS}
    document["behavior_diagnostics"] = {
        "method": "deterministic_heuristic_markers_for_human_review",
        "action_summary": {
            "turns": action_turns,
            "requested_passes": requested_passes,
            "actual_passes": actual_passes,
            "rejected_requests": rejected_requests,
            "movement_actions": movement_actions,
        },
        "event_counts": counts,
        "events": events,
    }


def canonical_replay_bytes(document: Mapping[str, Any]) -> bytes:
    return json.dumps(
        document,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")


def write_replay(path: str | Path, document: Mapping[str, Any]) -> str:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical_replay_bytes(document)
    destination.write_bytes(payload + b"\n")
    return sha256(payload + b"\n").hexdigest()


def read_replay_dimensions_prefix(path: str | Path) -> tuple[int, int]:
    """Read only the bounded top-level metadata prefix, never replay moves."""

    with Path(path).open("rb") as handle:
        prefix = handle.read(_DIMENSION_PREFIX_LIMIT)
    width = _WIDTH_RE.search(prefix)
    height = _HEIGHT_RE.search(prefix)
    if width is None or height is None:
        raise ValueError("replay_dimension_metadata_missing_from_prefix")
    return int(height.group(1)), int(width.group(1))


def audit_training_map_dimensions(
    label_root: str | Path,
    dataset_lock_path: str | Path,
    decoded_root: str | Path,
) -> dict[str, Any]:
    """Count train-only dimensions without opening label shards or holdouts."""

    lock = load_dataset_lock(dataset_lock_path)
    assignments = verify_dataset_lock(label_root, lock)
    training = [item for item in assignments if item.evaluation_slice == REPLAY_TRAIN]
    training_ids = {item.replay_id for item in training}
    by_id: dict[str, list[Path]] = defaultdict(list)
    for path in Path(decoded_root).rglob("*.gioreplay"):
        if path.stem in training_ids:
            by_id[path.stem].append(path)
    replay_counts: Counter[tuple[int, int]] = Counter()
    perspective_counts: Counter[tuple[int, int]] = Counter()
    perspective_per_replay = Counter(item.replay_id for item in training)
    for replay_id in sorted(training_ids):
        paths = sorted(by_id.get(replay_id, ()))
        if not paths:
            raise ValueError("missing_training_replay_metadata")
        dimensions = {read_replay_dimensions_prefix(path) for path in paths}
        if len(dimensions) != 1:
            raise ValueError("duplicate_training_replay_dimension_mismatch")
        dimension = next(iter(dimensions))
        replay_counts[dimension] += 1
        perspective_counts[dimension] += perspective_per_replay[replay_id]
    minimum_common = max(20, (len(training_ids) + 49) // 50)
    eligible_squares = [
        (height, count)
        for (height, width), count in replay_counts.items()
        if height == width and height <= 24 and count >= minimum_common
    ]
    if not eligible_squares:
        raise ValueError("no_common_training_square_within_bcv0_limit")
    selected = max(eligible_squares)[0]
    return {
        "dataset_lock_sha256": sha256(Path(dataset_lock_path).read_bytes()).hexdigest(),
        "label_manifest_sha256": sha256(
            (Path(label_root) / "manifest.json").read_bytes()
        ).hexdigest(),
        "opened_label_shards": 0,
        "opened_non_train_replays": 0,
        "training_perspectives": len(training),
        "training_unique_replays": len(training_ids),
        "minimum_common_replays": minimum_common,
        "selected_dimensions": [selected, selected],
        "replay_dimension_counts": {
            f"{height}x{width}": count
            for (height, width), count in sorted(replay_counts.items())
        },
        "perspective_dimension_counts": {
            f"{height}x{width}": count
            for (height, width), count in sorted(perspective_counts.items())
        },
    }


__all__ = [
    "ActionTrace",
    "BEHAVIOR_KINDS",
    "DiagnosticReplayRecorder",
    "REPLAY_SCHEMA",
    "annotate_bc_behavior",
    "audit_training_map_dimensions",
    "canonical_replay_bytes",
    "read_replay_dimensions_prefix",
    "serialize_full_state",
    "serialize_observation",
    "write_replay",
]
