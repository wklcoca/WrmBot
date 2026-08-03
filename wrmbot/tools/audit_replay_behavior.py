"""Extract auditable same-turn behavior fingerprints from decoded replays.

The tool is deliberately descriptive: it never infers a ruleset epoch or
changes teacher eligibility. It reports serialized action pairs and simple
state-transition facts so an independent audit can compare windows around a
suspected rules change.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import jax.numpy as jnp
import numpy as np
from generals.core import game

from wrmbot.replay import (
    _resolve_serialized_terminal,
    _step_replay,
    initial_state,
    move_order_by_turn,
    moves_by_turn,
)
from wrmbot.rules import PrimitiveAction


def _action_kind(action: PrimitiveAction) -> str:
    if action.is_pass:
        return "pass"
    if action.split:
        return "split"
    return "full"


_COMPARATORS = ("legacy_alternating", "modern_largest", "modern_smallest")
_EVIDENCE_CATEGORIES = (
    "chase",
    "friendly_defense",
    "source_army_priority",
    "general_attack_last",
    "legacy_fallback",
    "non_discriminative",
)


def _in_bounds(state: Any, coordinate: tuple[int, int] | None) -> bool:
    if coordinate is None:
        return False
    row, col = coordinate
    height, width = state.armies.shape
    return 0 <= row < int(height) and 0 <= col < int(width)


def _action_flags(
    state: Any,
    player: int,
    action: PrimitiveAction,
    other: PrimitiveAction,
) -> dict[str, Any]:
    """Return only the public priority facts needed by the boundary audit."""

    if action.is_pass or action.destination is None or not _in_bounds(state, action.destination):
        return {
            "chase": False,
            "friendly_defense": False,
            "general_attack": False,
            "source_armies": 0,
        }
    source = (action.row, action.col)
    target = action.destination
    other_source = None if other.is_pass else (other.row, other.col)
    other_player = 1 - player
    return {
        "chase": other_source == target,
        "friendly_defense": bool(state.ownership[player, target[0], target[1]]),
        "general_attack": bool(
            state.generals[target[0], target[1]]
            and state.ownership[other_player, target[0], target[1]]
        ),
        "source_armies": int(state.armies[source]) if _in_bounds(state, source) else 0,
    }


def _priority_order(
    state: Any,
    actions: Sequence[PrimitiveAction],
    *,
    comparator: str,
    turn: int,
    legacy_start_player: int,
    fallback_order: tuple[int, ...],
) -> tuple[int, ...]:
    """Predict the order under an explicit, auditable comparator hypothesis.

    ``legacy_alternating`` is an explicit historical protocol hypothesis: the
    first player alternates with the turn parity.  Its starting player is a
    required report parameter and remains a hypothesis until an old official
    client or protocol implementation confirms it.  The two modern variants
    retain both possible interpretations of the 30.6.15 army direction until
    an official implementation asset resolves it.
    """

    if comparator == "legacy_alternating":
        if legacy_start_player not in (0, 1):
            raise ValueError("legacy_start_player must be 0 or 1")
        first = legacy_start_player if int(turn) % 2 == 0 else 1 - legacy_start_player
        return (first, 1 - first)
    if comparator not in ("modern_largest", "modern_smallest"):
        raise ValueError(f"unknown comparator: {comparator}")
    flags = [
        _action_flags(state, player, actions[player], actions[1 - player])
        for player in (0, 1)
    ]
    fallback_rank = {player: index for index, player in enumerate(fallback_order)}

    def key(player: int) -> tuple[int, int, int, int, int]:
        item = flags[player]
        # Chase first, friendly reinforcement second, ordinary moves third,
        # and general attacks last.  Army size breaks the ordinary/general
        # ties; both directions are reported as separate hypotheses.
        phase = (
            0 if item["chase"] else
            1 if item["friendly_defense"] else
            3 if item["general_attack"] else 2
        )
        army = int(item["source_armies"])
        army_key = -army if comparator == "modern_largest" else army
        return (phase, 0, 0, army_key, fallback_rank.get(player, player))

    return tuple(sorted((0, 1), key=key))


def _state_digest(state: Any) -> str:
    """Hash a transition state without serializing the hidden board."""

    digest = hashlib.sha256()
    for value in (
        np.asarray(state.armies),
        np.asarray(state.ownership),
        np.asarray(state.ownership_neutral),
    ):
        digest.update(str(value.shape).encode("ascii"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(value.tobytes(order="C"))
    digest.update(str(int(state.time)).encode("ascii"))
    digest.update(str(int(state.winner)).encode("ascii"))
    return digest.hexdigest()


def _apply_order(
    state: Any,
    actions: Sequence[PrimitiveAction],
    order: tuple[int, ...],
) -> Any:
    """Apply a same-turn order using the serialized replay terminal rules."""

    prior = state
    result = state
    complete_order = tuple(order) + tuple(
        player for player in (0, 1) if player not in order
    )
    for player in complete_order:
        before = result
        result = game.execute_action(
            result,
            player,
            jnp.asarray(actions[player].as_vector(), dtype=jnp.int32),
        )
        result = _resolve_serialized_terminal(before, result)
    if int(prior.winner) < 0:
        result = result._replace(time=result.time + 1)
    return game.global_update(result)


def _semantic_category(
    flags: Sequence[dict[str, Any]],
) -> str:
    if any(item["chase"] for item in flags):
        return "chase"
    if any(item["friendly_defense"] for item in flags):
        return "friendly_defense"
    if any(item["general_attack"] for item in flags):
        return "general_attack_last"
    if len({item["source_armies"] for item in flags}) > 1:
        return "source_army_priority"
    return "legacy_fallback"


def audit_same_turn_frame(
    state: Any,
    *,
    turn: int,
    actions: Sequence[PrimitiveAction],
    actual_order: tuple[int, ...],
    legacy_start_player: int = 0,
) -> dict[str, Any] | None:
    """Audit one two-player same-turn conflict without exposing board state."""

    if len(actions) != 2 or any(action.is_pass for action in actions):
        return None
    flags = [
        _action_flags(state, player, actions[player], actions[1 - player])
        for player in (0, 1)
    ]
    semantic_category = _semantic_category(flags)
    actual_order_tuple = tuple(actual_order) + tuple(
        player for player in (0, 1) if player not in actual_order
    )
    predicted_orders = {
        comparator: _priority_order(
            state,
            actions,
            comparator=comparator,
            turn=turn,
            legacy_start_player=legacy_start_player,
            fallback_order=actual_order,
        )
        for comparator in _COMPARATORS
    }
    distinct_orders = tuple(dict.fromkeys(predicted_orders.values()))
    if not any(order != actual_order_tuple for order in distinct_orders):
        return {
            "turn": int(turn),
            "actions": [list(action.as_vector()) for action in actions],
            "actual_order": list(actual_order),
            "predicted_orders": {comparator: list(order) for comparator, order in predicted_orders.items()},
            "semantic_category": semantic_category,
            "category": "non_discriminative",
            "evidence": "none",
            "discriminative": False,
            "resolved": False,
            "legacy_start_player": int(legacy_start_player),
            "discriminative_comparators": [],
            "matching_comparators": list(_COMPARATORS),
            "matched_hypotheses": list(_COMPARATORS),
            "state_hashes": {},
        }
    actual_hash = _state_digest(_apply_order(state, actions, actual_order_tuple))
    hashes = {"observed_order": actual_hash}
    for order in distinct_orders:
        if order == actual_order_tuple:
            continue
        digest = _state_digest(_apply_order(state, actions, order))
        for comparator, predicted in predicted_orders.items():
            if predicted == order:
                hashes[comparator] = digest
    for comparator in _COMPARATORS:
        hashes.setdefault(comparator, actual_hash)
    matching = tuple(
        comparator for comparator in _COMPARATORS
        if hashes[comparator] == actual_hash
        and predicted_orders[comparator] == actual_order_tuple
    )
    discriminative_comparators = tuple(
        comparator for comparator in _COMPARATORS
        if predicted_orders[comparator] != actual_order_tuple
        and hashes[comparator] != actual_hash
    )
    discriminative = bool(discriminative_comparators)
    matched_hypotheses = tuple(
        comparator for comparator in _COMPARATORS
        if predicted_orders[comparator] == actual_order_tuple
    )
    modern_matches = tuple(
        comparator for comparator in ("modern_largest", "modern_smallest")
        if comparator in matched_hypotheses
    )
    legacy_matches = tuple(
        comparator for comparator in ("legacy_alternating",)
        if comparator in matched_hypotheses
    )
    if not discriminative:
        category = "non_discriminative"
        evidence = "none"
    elif len(modern_matches) > 1:
        category = semantic_category
        evidence = "modern_ambiguous"
    elif modern_matches and legacy_matches:
        category = semantic_category
        evidence = "multiple_hypotheses"
    elif legacy_matches:
        category = semantic_category
        evidence = "legacy_alternating_only"
    elif "modern_largest" in modern_matches:
        category = semantic_category
        evidence = "modern_largest_only"
    elif "modern_smallest" in modern_matches:
        category = semantic_category
        evidence = "modern_smallest_only"
    else:
        category = "non_discriminative"
        evidence = "unmatched"
    return {
        "turn": int(turn),
        "actions": [list(action.as_vector()) for action in actions],
        "actual_order": list(actual_order),
        "predicted_orders": {comparator: list(order) for comparator, order in predicted_orders.items()},
        "semantic_category": semantic_category,
        "category": category,
        "evidence": evidence,
        "discriminative": discriminative,
        "resolved": evidence in (
            "legacy_alternating_only", "modern_largest_only", "modern_smallest_only"
        ),
        "legacy_start_player": int(legacy_start_player),
        "discriminative_comparators": list(discriminative_comparators),
        "matching_comparators": list(matching),
        "matched_hypotheses": list(matched_hypotheses),
        "state_hashes": hashes,
    }


def _same_turn_fingerprint(replay: dict[str, Any]) -> list[dict[str, Any]]:
    moves = moves_by_turn(replay)
    orders = move_order_by_turn(replay)
    result: list[dict[str, Any]] = []
    for turn in sorted(moves):
        by_player = moves[turn]
        if len(by_player) < 2:
            continue
        ordered = orders.get(turn, tuple(sorted(by_player)))
        actions = [by_player[player] for player in ordered]
        result.append({
            "turn": turn,
            "order": list(ordered),
            "kinds": [_action_kind(action) for action in actions],
            "same_destination": len({action.destination for action in actions}) < len(actions),
            "same_source": len({(action.row, action.col) for action in actions}) < len(actions),
        })
    return result


def _owner_at(state: Any, coordinate: tuple[int, int]) -> int:
    row, col = coordinate
    for player in (0, 1):
        if bool(state.ownership[player, row, col]):
            return player
    if bool(state.mountains[row, col]):
        return -2
    return -1


def _action_fact(state: Any, player: int, action: PrimitiveAction) -> dict[str, Any]:
    fact: dict[str, Any] = {
        "player": player,
        "action": list(action.as_vector()),
        "kind": _action_kind(action),
        "source_armies_before": None,
        "target_armies_before": None,
        "moved_armies": 0,
        "source_owner_before": None,
        "target_owner_before": None,
        "target_owner_after": None,
        "general_capture": False,
    }
    if action.is_pass or action.destination is None:
        return fact
    source = (action.row, action.col)
    target = action.destination
    fact["source_armies_before"] = int(state.armies[source])
    fact["target_armies_before"] = int(state.armies[target])
    fact["source_owner_before"] = _owner_at(state, source)
    fact["target_owner_before"] = _owner_at(state, target)
    return fact


def _complete_action_fact(
    fact: dict[str, Any],
    before: Any,
    after: Any,
    action: PrimitiveAction,
) -> None:
    if action.is_pass or action.destination is None:
        return
    source = (action.row, action.col)
    target = action.destination
    fact["moved_armies"] = max(
        0, int(before.armies[source]) - int(after.armies[source])
    )
    fact["target_owner_after"] = _owner_at(after, target)
    fact["general_capture"] = int(before.winner) < 0 and int(after.winner) >= 0


def _growth_fact(before: Any, after: Any) -> dict[str, int]:
    delta = after.armies - before.armies
    positive = delta > 0
    structures = before.generals | before.castles
    return {
        "total_armies": int(delta.sum()),
        "positive_cells": int(positive.sum()),
        "structure_armies": int((delta * structures.astype(delta.dtype)).sum()),
        "land_armies": int((delta * (~structures).astype(delta.dtype)).sum()),
    }


def audit_replay(
    path: str | Path,
    *,
    legacy_start_player: int = 0,
) -> dict[str, Any]:
    replay_path = Path(path)
    replay = json.loads(replay_path.read_text(encoding="utf-8"))
    fingerprints = _same_turn_fingerprint(replay)
    kind_counts = Counter(
        kind for item in fingerprints for kind in item["kinds"]
    )
    conflict_counts = Counter(
        "same_destination" if item["same_destination"] else
        "same_source" if item["same_source"] else "other"
        for item in fingerprints
    )
    # Keep the state replay in the report as a validity check. The report does
    # not expose hidden board state; it only exposes aggregate transition facts.
    state = initial_state(replay)
    moves = moves_by_turn(replay)
    orders = move_order_by_turn(replay)
    action_facts: list[dict[str, Any]] = []
    growth_facts: list[dict[str, Any]] = []
    priority_frames: list[dict[str, Any]] = []
    capture_count = 0
    split_transfers = Counter()
    while int(state.winner) < 0 and int(state.time) <= 2000:
        turn = int(state.time)
        prior_tick = state
        by_player = moves.get(turn, {})
        ordered = orders.get(turn, tuple(sorted(by_player)))
        actions = [by_player.get(player, PrimitiveAction.pass_turn()) for player in (0, 1)]
        priority_frame = audit_same_turn_frame(
            state,
            turn=turn,
            actions=actions,
            actual_order=ordered,
            legacy_start_player=legacy_start_player,
        )
        if priority_frame is not None:
            priority_frames.append(priority_frame)
        for player in ordered:
            action = actions[player]
            before = state
            fact = _action_fact(before, player, action)
            state = game.execute_action(state, player, jnp.asarray(action.as_vector(), dtype=jnp.int32))
            _complete_action_fact(fact, before, state, action)
            state = _resolve_serialized_terminal(before, state)
            fact["turn"] = turn
            action_facts.append(fact)
            if action.split and fact["moved_armies"]:
                split_transfers[str(fact["moved_armies"])] += 1
            if fact["general_capture"]:
                capture_count += 1
        if int(prior_tick.winner) < 0:
            state = state._replace(time=state.time + 1)
        before_growth = state
        state = game.global_update(state)
        growth = _growth_fact(before_growth, state)
        if growth["total_armies"]:
            growth["turn"] = turn + 1
            growth_facts.append(growth)
    summary = {
        "replay_id": replay.get("id"),
        "version": replay.get("version"),
        "same_turn_frames": len(fingerprints),
        "same_turn_kind_counts": dict(sorted(kind_counts.items())),
        "same_turn_conflict_counts": dict(sorted(conflict_counts.items())),
        "action_fact_count": len(action_facts),
        "general_capture_count": capture_count,
        "split_transfer_counts": dict(sorted(split_transfers.items())),
        "growth_event_count": len(growth_facts),
        "growth_total_armies": sum(item["total_armies"] for item in growth_facts),
        "priority_frame_count": len(priority_frames),
        "legacy_start_player": int(legacy_start_player),
        "priority_category_counts": dict(sorted(
            Counter(item["category"] for item in priority_frames).items()
        )),
        "priority_evidence_counts": dict(sorted(
            Counter(item["evidence"] for item in priority_frames).items()
        )),
        "priority_frames_sha256": hashlib.sha256(
            json.dumps(
                priority_frames,
                ensure_ascii=True,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("ascii")
        ).hexdigest(),
        "serialized_order_hash": hashlib.sha256(
            json.dumps(fingerprints, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("ascii")
        ).hexdigest(),
        "behavior_fingerprint_sha256": hashlib.sha256(
            json.dumps(
                {"actions": action_facts, "growth": growth_facts},
                ensure_ascii=True,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("ascii")
        ).hexdigest(),
        "terminated": int(state.winner) >= 0,
        "winner": int(state.winner),
        "frames": fingerprints,
        "priority_frames": priority_frames,
    }
    return summary


def _catalog_rows(
    catalog_path: str | Path,
    *,
    version: int | None = None,
    effective_from_ms: int | None = None,
    effective_to_ms: int | None = None,
) -> list[dict[str, Any]]:
    payload = json.loads(Path(catalog_path).read_text(encoding="utf-8"))
    rows = payload.get("replays") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise ValueError("invalid_provenance_catalog")
    selected: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        if version is not None and row.get("format_version") != version:
            continue
        if row.get("decode_reason") is not None or row.get("eligibility_reason") is not None:
            continue
        started = row.get("started_ms")
        if effective_from_ms is not None and (type(started) is not int or started < effective_from_ms):
            continue
        if effective_to_ms is not None and (type(started) is not int or started >= effective_to_ms):
            continue
        selected.append(row)
    return sorted(selected, key=lambda row: (row.get("started_ms") is None, row.get("started_ms") or 0, row["replay_id"]))


def _resolve_catalog_replay(decoded_root: Path, row: dict[str, Any]) -> Path:
    replay_id = row.get("replay_id")
    for source in sorted(row.get("source_tags", ())):
        direct = decoded_root / str(source) / f"{replay_id}.gioreplay"
        if direct.is_file():
            return direct
    matches = sorted(decoded_root.rglob(f"{replay_id}.gioreplay"))
    if matches:
        return matches[0]
    raise FileNotFoundError(str(replay_id))


def _audit_cache_path(cache_root: Path, row: dict[str, Any], legacy_start_player: int) -> Path:
    key = json.dumps(
        {
            "replay_id": row.get("replay_id"),
            "content_sha256": row.get("content_sha256"),
            "format_version": row.get("format_version"),
            "legacy_start_player": legacy_start_player,
        },
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return cache_root / f"{hashlib.sha256(key).hexdigest()}.json"


def _load_cached_audit(
    path: Path,
    row: dict[str, Any],
    legacy_start_player: int,
) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    if (
        payload.get("schema_version") != 1
        or payload.get("replay_id") != row.get("replay_id")
        or payload.get("content_sha256") != row.get("content_sha256")
        or payload.get("format_version") != row.get("format_version")
        or payload.get("legacy_start_player") != legacy_start_player
        or not isinstance(payload.get("report"), dict)
    ):
        return None
    return payload["report"]


def _write_cached_audit(
    path: Path,
    row: dict[str, Any],
    legacy_start_player: int,
    report: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "replay_id": row.get("replay_id"),
        "content_sha256": row.get("content_sha256"),
        "format_version": row.get("format_version"),
        "legacy_start_player": legacy_start_player,
        "report": report,
    }
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _aggregate_priority(reports: Iterable[dict[str, Any]]) -> dict[str, Any]:
    reports = tuple(reports)
    frames = [frame for report in reports for frame in report.get("priority_frames", ())]
    category_counts = Counter(frame.get("category") for frame in frames)
    evidence_counts = Counter(frame.get("evidence") for frame in frames)
    discriminative = [frame for frame in frames if frame.get("discriminative")]
    modern_evidence = Counter(
        frame.get("evidence")
        for frame in discriminative
        if frame.get("evidence") in (
            "modern_largest_only", "modern_smallest_only", "modern_ambiguous"
        )
    )
    return {
        "replays": len(reports),
        "priority_frames": len(frames),
        "discriminative_frames": len(discriminative),
        "category_counts": dict(sorted(category_counts.items())),
        "evidence_counts": dict(sorted(evidence_counts.items())),
        "modern_evidence_counts": dict(sorted(modern_evidence.items())),
        "replays_with_discriminative_frames": sum(
            any(frame.get("discriminative") for frame in report.get("priority_frames", ()))
            for report in reports
        ),
        "resolved_frames": sum(
            frame.get("resolved") is True
            for frame in frames
        ),
        "old_semantic_frames": sum(
            frame.get("resolved") is True and frame.get("evidence") == "legacy_alternating_only"
            for frame in frames
        ),
        "modern_semantic_frames": sum(
            frame.get("resolved") is True and frame.get("evidence") in (
                "modern_largest_only", "modern_smallest_only"
            )
            for frame in frames
        ),
        "ambiguous_semantic_frames": sum(
            frame.get("discriminative") and frame.get("evidence") in (
                "modern_ambiguous", "multiple_hypotheses", "unmatched"
            )
            for frame in frames
        ),
    }


def audit_catalog(
    catalog_path: str | Path,
    decoded_root: str | Path,
    *,
    version: int,
    effective_from_ms: int | None = None,
    effective_to_ms: int | None = None,
    limit: int | None = None,
    legacy_start_player: int = 0,
    cache_root: str | Path | None = None,
) -> dict[str, Any]:
    """Audit a deterministic catalog slice without exposing replay contents."""

    rows = _catalog_rows(
        catalog_path,
        version=version,
        effective_from_ms=effective_from_ms,
        effective_to_ms=effective_to_ms,
    )
    if limit is not None:
        if limit < 0:
            raise ValueError("limit must be non-negative")
        rows = rows[:limit]
    decoded = Path(decoded_root)
    reports: list[dict[str, Any]] = []
    selection: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    cache = Path(cache_root) if cache_root is not None else None
    cache_hits = 0
    cache_misses = 0
    for row in rows:
        replay_id = str(row["replay_id"])
        selection.append({
            "replay_id": replay_id,
            "format_version": row.get("format_version"),
            "started_ms": row.get("started_ms"),
            "content_sha256": row.get("content_sha256"),
        })
        report = _load_cached_audit(
            _audit_cache_path(cache, row, legacy_start_player),
            row,
            legacy_start_player,
        ) if cache is not None else None
        if report is not None:
            cache_hits += 1
        else:
            cache_misses += 1
        try:
            if report is None:
                report = audit_replay(
                    _resolve_catalog_replay(decoded, row),
                    legacy_start_player=legacy_start_player,
                )
                if cache is not None:
                    _write_cached_audit(
                        _audit_cache_path(cache, row, legacy_start_player),
                        row,
                        legacy_start_player,
                        report,
                    )
        except (OSError, ValueError, KeyError) as exc:
            failures.append({"replay_id": replay_id, "reason": type(exc).__name__})
            continue
        reports.append({
            "replay_id": replay_id,
            "format_version": row.get("format_version"),
            "started_ms": row.get("started_ms"),
            "priority_frame_count": report["priority_frame_count"],
            "priority_frames_sha256": report["priority_frames_sha256"],
            "priority_category_counts": report["priority_category_counts"],
            "priority_evidence_counts": report["priority_evidence_counts"],
            "priority_frames": report["priority_frames"],
        })
    selection_bytes = json.dumps(
        selection,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    report_bytes = json.dumps(
        reports,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    aggregate = _aggregate_priority(reports)
    minimum_replays_met = aggregate["replays"] >= 10
    minimum_frames_met = aggregate["resolved_frames"] >= 20
    return {
        "schema_version": 2,
        "audit_mode": "same_turn_priority_counterfactual",
        "format_version": version,
        "effective_from_ms": effective_from_ms,
        "effective_to_ms": effective_to_ms,
        "selection": selection,
        "selection_sha256": hashlib.sha256(selection_bytes).hexdigest(),
        "catalog_sha256": json.loads(Path(catalog_path).read_text(encoding="utf-8")).get("catalog_sha256"),
        "comparators": list(_COMPARATORS),
        "category_order": list(_EVIDENCE_CATEGORIES),
        "requirements": {
            "minimum_replays": 10,
            "minimum_discriminative_frames": 20,
        },
        # Cache hit/miss counters are intentionally omitted from the report:
        # they describe the runner, not the evidence, and would make repeated
        # exports byte-different.
        "cache_enabled": cache is not None,
        "minimum_replays_met": minimum_replays_met,
        "minimum_discriminative_frames_met": minimum_frames_met,
        "decision": "evidence_sufficient" if minimum_replays_met and minimum_frames_met else "boundary_evidence_insufficient",
        "aggregate": aggregate,
        "reports_sha256": hashlib.sha256(report_bytes).hexdigest(),
        "replays": reports,
        "failures": failures,
    }


def merge_boundary_reports(
    old_report: dict[str, Any],
    new_report: dict[str, Any],
) -> dict[str, Any]:
    """Combine two adjacent windows into a fail-closed boundary decision."""

    if old_report.get("format_version") != new_report.get("format_version"):
        raise ValueError("boundary_reports_must_use_same_format")
    old_start = old_report.get("effective_from_ms")
    old_end = old_report.get("effective_to_ms")
    new_start = new_report.get("effective_from_ms")
    new_end = new_report.get("effective_to_ms")
    if type(old_end) is not int or type(new_start) is not int or old_end > new_start:
        raise ValueError("boundary_windows_not_ordered")
    old_aggregate = old_report.get("aggregate", {})
    new_aggregate = new_report.get("aggregate", {})
    old_ready = (
        old_aggregate.get("replays", 0) >= 10
        and old_aggregate.get("resolved_frames", 0) >= 20
    )
    new_ready = (
        new_aggregate.get("replays", 0) >= 10
        and new_aggregate.get("resolved_frames", 0) >= 20
    )
    old_resolved = int(old_aggregate.get("resolved_frames", 0))
    new_resolved = int(new_aggregate.get("resolved_frames", 0))
    old_modern = int(old_aggregate.get("modern_semantic_frames", 0))
    new_modern = int(new_aggregate.get("modern_semantic_frames", 0))
    old_legacy = int(old_aggregate.get("old_semantic_frames", 0))
    new_legacy = int(new_aggregate.get("old_semantic_frames", 0))
    no_counterexample = (
        old_report.get("failures") == []
        and new_report.get("failures") == []
        and int(old_report.get("aggregate", {}).get("evidence_counts", {}).get("unmatched", 0)) == 0
        and int(new_report.get("aggregate", {}).get("evidence_counts", {}).get("unmatched", 0)) == 0
    )
    if old_ready and new_ready and no_counterexample and old_legacy > old_modern and new_modern > new_legacy:
        decision = "boundary_candidate"
    elif old_ready and new_ready and no_counterexample:
        decision = "boundary_evidence_conflicting"
    else:
        decision = "boundary_evidence_insufficient"
    return {
        "schema_version": 1,
        "audit_mode": "same_turn_priority_boundary",
        "format_version": old_report.get("format_version"),
        "old_window": {
            "effective_from_ms": old_start,
            "effective_to_ms": old_end,
            "selection_sha256": old_report.get("selection_sha256"),
            "replays": old_aggregate.get("replays", 0),
            "discriminative_frames": old_aggregate.get("discriminative_frames", 0),
            "resolved_frames": old_resolved,
            "legacy_frames": old_legacy,
            "modern_frames": old_modern,
        },
        "new_window": {
            "effective_from_ms": new_start,
            "effective_to_ms": new_end,
            "selection_sha256": new_report.get("selection_sha256"),
            "replays": new_aggregate.get("replays", 0),
            "discriminative_frames": new_aggregate.get("discriminative_frames", 0),
            "resolved_frames": new_resolved,
            "legacy_frames": new_legacy,
            "modern_frames": new_modern,
        },
        "requirements": {
            "minimum_replays_per_side": 10,
            "minimum_resolved_frames_per_side": 20,
        },
        "decision": decision,
        "quarantine": (
            {
                "effective_from_ms": old_end,
                "effective_to_ms": new_start,
                "reason": decision,
            }
            if decision != "boundary_candidate" else None
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path, nargs="?")
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--decoded-root", type=Path)
    parser.add_argument("--version", type=int)
    parser.add_argument("--from-ms", type=int, dest="effective_from_ms")
    parser.add_argument("--to-ms", type=int, dest="effective_to_ms")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--legacy-start-player", type=int, choices=(0, 1), default=0)
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--merge-old", type=Path)
    parser.add_argument("--merge-new", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.merge_old is not None or args.merge_new is not None:
        if args.merge_old is None or args.merge_new is None:
            parser.error("--merge-old and --merge-new are required together")
        result = merge_boundary_reports(
            json.loads(args.merge_old.read_text(encoding="utf-8")),
            json.loads(args.merge_new.read_text(encoding="utf-8")),
        )
    elif args.catalog is not None or args.decoded_root is not None:
        if args.catalog is None or args.decoded_root is None or args.version is None:
            parser.error("--catalog, --decoded-root, and --version are required together")
        result = audit_catalog(
            args.catalog,
            args.decoded_root,
            version=args.version,
            effective_from_ms=args.effective_from_ms,
            effective_to_ms=args.effective_to_ms,
            limit=args.limit,
            legacy_start_player=args.legacy_start_player,
            cache_root=args.cache_root,
        )
    elif args.replay is not None:
        result = audit_replay(args.replay, legacy_start_player=args.legacy_start_player)
    else:
        parser.error("a replay path or catalog mode is required")
    encoded = json.dumps(result, ensure_ascii=True, sort_keys=True, separators=(",", ":")) + "\n"
    if args.output:
        args.output.write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
