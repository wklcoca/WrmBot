"""Classify AverageJoe unmatched actions for the conditional R2 decision.

This is an offline diagnostic.  It never feeds future trajectory data into
candidate generation.  The classifier deliberately uses a fixed, mutually
exclusive order so the reported proportions are byte-for-byte reproducible.
"""

from __future__ import annotations

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
from typing import Any

from wrmbot import CellView, PrimitiveAction, RuleInput, Terrain
from wrmbot.labels import _is_visible_defense_or_intercept
from wrmbot.replay import moves_by_turn


CATEGORIES = (
    "split",
    "defense_intercept",
    "transfer",
    "scout",
    "expand_visible_neutral",
    "attack_visible_enemy",
    "rush",
    "uncategorized",
)


def _state(record: dict[str, Any]) -> RuleInput:
    observation = record.get("observation")
    if not isinstance(observation, list) or not observation:
        raise ValueError("invalid_observation")
    rows = []
    for row in observation:
        if not isinstance(row, list) or not row:
            raise ValueError("invalid_observation")
        cells = []
        for value in row:
            if not isinstance(value, list) or len(value) != 4:
                raise ValueError("invalid_observation")
            terrain, owner, armies, visible = value
            try:
                cells.append(CellView(Terrain(terrain), owner, armies, visible))
            except (TypeError, ValueError) as exc:
                raise ValueError("invalid_observation") from exc
        rows.append(tuple(cells))
    try:
        actions = frozenset(
            PrimitiveAction.from_vector(item)
            for item in record.get("observable_actions", ())
        )
        return RuleInput(
            int(record.get("turn", 0)), int(record.get("player", 0)),
            tuple(rows), actions,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid_rule_input") from exc


def classify_record(
    record: dict[str, Any],
    future_actions: dict[int, PrimitiveAction] | None = None,
) -> tuple[str | None, str]:
    """Return ``(category, reason)`` for one label record.

    ``None`` is returned for pass actions, non-AJ records, and rule-covered
    records.  The caller decides which frames belong in the denominator.
    """

    if record.get("teacher_role") != "averagejoe":
        return None, "not_averagejoe"
    if record.get("free_action_target") is not True:
        return None, "not_free_action"
    action_values = record.get("teacher_action")
    try:
        action = PrimitiveAction.from_vector(action_values)
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid_teacher_action") from exc
    if action.is_pass:
        return None, "pass"
    if action.split:
        return "split", "split_action"

    state = _state(record)
    destination = action.destination
    if destination is None:
        return None, "pass"
    source = state.board[action.row][action.col]
    target = state.board[destination[0]][destination[1]]

    # The order is part of the diagnostic contract.
    if _is_visible_defense_or_intercept(state, action):
        return "defense_intercept", "visible_threat_path"
    if (
        source.visible and source.owner == state.player_id
        and target.visible and target.owner == state.player_id
    ):
        return "transfer", "own_land_transfer"
    if not target.visible or target.terrain in (Terrain.UNKNOWN, Terrain.UNKNOWN_STRUCTURE):
        return "scout", "unknown_destination"
    if target.visible and target.owner == -1 and target.terrain is Terrain.LAND:
        return "expand_visible_neutral", "visible_neutral_land"
    if (
        target.visible and target.owner is not None
        and target.owner not in (-1, state.player_id)
    ):
        if future_actions is not None:
            current_turn = int(record.get("turn", 0))
            current_destination = destination
            for offset in range(1, 5):
                next_action = future_actions.get(current_turn + offset)
                if next_action is None or next_action.is_pass or next_action.split:
                    continue
                if (next_action.row, next_action.col) == current_destination:
                    return "rush", "future_confirmed_continuation"
        return "attack_visible_enemy", "visible_enemy_target"
    return "uncategorized", "no_stable_current_observation_cause"


def _iter_records(root: Path):
    manifest_path = root / "manifest.json"
    if manifest_path.is_file():
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        paths = [root / name for name in payload.get("shards", ())]
    else:
        paths = sorted(root.glob("teacher-*.jsonl.gz"))
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid_label_json:{path.name}:{line_number}") from exc


def _future_index(decoded_root: Path) -> dict[str, dict[int, PrimitiveAction]]:
    """Load only serialized teacher actions needed for offline chain checks."""

    result: dict[str, dict[int, PrimitiveAction]] = {}
    for path in sorted(decoded_root.glob("**/*.gioreplay")):
        try:
            replay = json.loads(path.read_text(encoding="utf-8"))
            replay_id = replay.get("id")
            if not isinstance(replay_id, str):
                continue
            moves = moves_by_turn(replay)
            by_turn: dict[int, PrimitiveAction] = {}
            for turn, players in moves.items():
                # The label record identifies the teacher player; retain both
                # streams here and select the matching one at classification.
                for player, action in players.items():
                    by_turn[(int(turn) << 1) | int(player)] = action
            result[replay_id] = by_turn
        except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError):
            continue
    return result


def classify(labels: str | Path, *, decoded_root: str | Path | None = None) -> dict[str, Any]:
    counts = {category: 0 for category in CATEGORIES}
    replay_ids = {category: set() for category in CATEGORIES}
    action_kinds = {"full": 0, "split": 0, "pass": 0}
    total_aj_frames = 0
    free_frames = 0
    non_split_free = 0
    exclusions: dict[str, int] = {}
    records_for_hash: list[dict[str, Any]] = []
    future_index = _future_index(Path(decoded_root)) if decoded_root is not None else {}

    for record in _iter_records(Path(labels)):
        if record.get("teacher_role") != "averagejoe":
            continue
        total_aj_frames += 1
        action = record.get("teacher_action")
        if action == [1, 0, 0, 0, 0]:
            action_kinds["pass"] += 1
        elif isinstance(action, list) and len(action) == 5 and action[4] == 1:
            action_kinds["split"] += 1
        else:
            action_kinds["full"] += 1
        replay_future = future_index.get(record.get("replay_id"))
        player = int(record.get("player", 0))
        future_actions = (
            {key >> 1: action for key, action in replay_future.items() if (key & 1) == player}
            if replay_future is not None else None
        )
        category, reason = classify_record(record, future_actions)
        if category is None:
            if reason == "not_free_action":
                continue
            exclusions[reason] = exclusions.get(reason, 0) + 1
            continue
        free_frames += 1
        if category != "split":
            non_split_free += 1
        counts[category] += 1
        replay_id = record.get("replay_id")
        if isinstance(replay_id, str):
            replay_ids[category].add(replay_id)
        records_for_hash.append({
            "replay_id": replay_id,
            "turn": record.get("turn"),
            "player": record.get("player"),
            "category": category,
            "reason": reason,
            "action": action,
        })

    canonical = json.dumps(records_for_hash, ensure_ascii=True,
                           separators=(",", ":"), sort_keys=True).encode("ascii")
    denominator = max(non_split_free, 1)
    categories = {
        category: {
            "frames": counts[category],
            "replays": len(replay_ids[category]),
            "proportion_of_aj_non_split_free_action": (
                counts[category] / denominator if category != "split" else None
            ),
            "replay_ids": sorted(replay_ids[category]),
        }
        for category in CATEGORIES
    }
    return {
        "schema": 1,
        "teacher_role": "averagejoe",
        "total_aj_frames": total_aj_frames,
        "action_kinds": action_kinds,
        "free_action_frames": free_frames,
        "non_split_free_action_frames": non_split_free,
        "categories": categories,
        "excluded": exclusions,
        "classification_sha256": sha256(canonical).hexdigest(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--decoded-root", type=Path,
                        help="Optional decoded replay root for offline rush confirmation.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = classify(args.labels, decoded_root=args.decoded_root)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps({
            "free_action_frames": report["free_action_frames"],
            "non_split_free_action_frames": report["non_split_free_action_frames"],
            "categories": {key: value["frames"] for key, value in report["categories"].items()},
            "classification_sha256": report["classification_sha256"],
        }, ensure_ascii=True, sort_keys=True))
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
