"""Generate deterministic BC-v0 diagnostic replays and a mobile viewer."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from typing import Any, Callable

from wrmbot.diagnostic_replay import (
    BEHAVIOR_KINDS,
    DiagnosticReplayRecorder,
    audit_training_map_dimensions,
    canonical_replay_bytes,
    write_replay,
)
from wrmbot.diagnostic_viewer import write_viewer
from wrmbot.ml import BCPolicy
from wrmbot.simulator import (
    ExpanderPolicy,
    FixedRulePolicy,
    HunterPolicy,
    SimulatorConfig,
    run_policy_game,
)


FROZEN_CODE_SHA = "03bb1099708bce61de494b21deedaea9a765e722"
OpponentFactory = Callable[[], object]
OPPONENTS: dict[str, OpponentFactory] = {
    "FixedRule": FixedRulePolicy,
    "Hunter": HunterPolicy,
    "Expander": ExpanderPolicy,
}


@dataclass(frozen=True, slots=True)
class GameSpec:
    game_id: str
    classification: str
    opponent: str
    seed: int
    bc_player: int
    grid_dims: tuple[int, int]
    truncation: int


def _sha256_file(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _code_sha() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _audit_old_report(path: Path) -> dict[str, Any]:
    report = json.loads(path.read_text(encoding="utf-8"))
    protocol = report.get("protocol")
    results = report.get("results")
    if not isinstance(protocol, dict) or not isinstance(results, dict):
        raise ValueError("invalid_frozen_diagnostic_report")
    if sorted(results) != sorted(OPPONENTS):
        raise ValueError("frozen_diagnostic_opponent_mismatch")
    aggregate_hashes: dict[str, str] = {}
    for opponent, result in results.items():
        if not isinstance(result, dict) or result.get("games") != 200:
            raise ValueError("invalid_frozen_diagnostic_result")
        digest = result.get("trajectory_sha256")
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError("missing_frozen_aggregate_trajectory_sha256")
        aggregate_hashes[opponent] = digest
    serialized = json.dumps(report, sort_keys=True)
    per_game_tokens = ('"pairs"', '"games_detail"', '"per_game"', '"turns_detail"')
    has_per_game = any(token in serialized for token in per_game_tokens)
    return {
        "report_sha256": _sha256_file(path),
        "protocol": protocol,
        "aggregate_trajectory_sha256": aggregate_hashes,
        "contains_per_game_records": has_per_game,
        "contains_per_turn_records": '"frames"' in serialized,
        "old_per_game_hash_verification_available": False,
        "replay_claim": (
            "double-run deterministic reenactment from frozen code, checkpoint, "
            "configuration, and seeds; not a per-game verification of the old run"
        ),
    }


def _gioreplay_v7_audit() -> dict[str, Any]:
    checks = [
        (
            "map_encoding",
            True,
            "row-major dimensions and tile indices can be represented",
        ),
        (
            "player_encoding",
            True,
            "two zero-based player indices can be represented",
        ),
        ("half_move", True, "both leave ceil(source/2) behind"),
        (
            "growth",
            True,
            "structure growth every 2 and land growth every 50 after turn increment",
        ),
        (
            "cities",
            False,
            "v7 turns a captured general into a city; frozen masks stay static",
        ),
        (
            "general_capture",
            False,
            "v7 halves transferred loser armies; the frozen simulator does not",
        ),
        (
            "action_timing",
            False,
            "v7 serializes sparse moves; this simulator requests both each turn",
        ),
        (
            "move_order",
            False,
            "v7 order differs from chase/reinforce/army priority",
        ),
    ]
    return {
        "reference": "vzhou842/generals.io-Replay-Utils@552664d7c65a2fe8c8162f51236af1962eb75dbd",
        "license": "MIT",
        "checks": [
            {"item": item, "compatible": compatible, "detail": detail}
            for item, compatible, detail in checks
        ],
        "compatible": all(item[1] for item in checks),
        "selected_format": "wrmbot-private-diagnostic-replay-v1",
    }


def _specs(large_size: int) -> tuple[GameSpec, ...]:
    formal = tuple(
        GameSpec(
            f"frozen-{opponent.lower()}-seed000-p0",
            "frozen_600_game_diagnostic_reenactment",
            opponent,
            0,
            0,
            (10, 10),
            500,
        )
        for opponent in OPPONENTS
    )
    exploratory = []
    for opponent, seed in zip(OPPONENTS, (100, 101, 102)):
        for bc_player in (0, 1):
            exploratory.append(GameSpec(
                f"exploratory-{opponent.lower()}-seed{seed:03d}-p{bc_player}",
                "post-hoc exploratory diagnostic",
                opponent,
                seed,
                bc_player,
                (large_size, large_size),
                1000,
            ))
    return formal + tuple(exploratory)


def _run_once(
    spec: GameSpec,
    *,
    checkpoint: Path,
    checkpoint_manifest: Path,
    provenance: dict[str, Any],
) -> tuple[Any, dict[str, Any]]:
    bc = BCPolicy.from_checkpoint(
        checkpoint,
        manifest=checkpoint_manifest,
        policy_id="bc-v0",
    )
    opponent = OPPONENTS[spec.opponent]()
    policies = (bc, opponent) if spec.bc_player == 0 else (opponent, bc)
    recorder = DiagnosticReplayRecorder(
        perspective_player=spec.bc_player,
        classification=spec.classification,
        provenance=provenance,
    )
    result = run_policy_game(
        spec.seed,
        policies,  # type: ignore[arg-type]
        config=SimulatorConfig(
            grid_dims=spec.grid_dims,
            truncation=spec.truncation,
            pool_size=1,
        ),
        game_id=spec.game_id,
        recorder=recorder,
    )
    document = recorder.document
    document["opponent"] = spec.opponent
    return result, document


def _assert_repeat(
    first_result: Any,
    first: dict[str, Any],
    second_result: Any,
    second: dict[str, Any],
) -> None:
    comparisons = {
        "replay_json": (
            canonical_replay_bytes(first) == canonical_replay_bytes(second)
        ),
        "action_trajectory": (
            first_result.trajectory_sha256 == second_result.trajectory_sha256
        ),
        "winner": first_result.winner == second_result.winner,
        "turns": first_result.turns == second_result.turns,
        "termination_reason": (
            first_result.termination_reason == second_result.termination_reason
        ),
    }
    if not all(comparisons.values()):
        failed = ",".join(name for name, passed in comparisons.items() if not passed)
        raise RuntimeError(f"double_run_determinism_failure:{failed}")


def _markdown_report(report: dict[str, Any]) -> str:
    total_turns = sum(game["action_summary"]["turns"] for game in report["games"])
    requested_passes = sum(
        game["action_summary"]["requested_passes"] for game in report["games"]
    )
    movement_actions = sum(
        game["action_summary"]["movement_actions"] for game in report["games"]
    )
    rejected_requests = sum(
        game["action_summary"]["rejected_requests"] for game in report["games"]
    )
    lines = [
        "# BC-v0 Replay and Defect Diagnostic",
        "",
        "The frozen 600-game artifact contains aggregate results and one aggregate",
        "trajectory SHA per opponent. It contains no per-game or per-turn records.",
        "The three 10x10 games below are therefore deterministic double-run",
        "reenactments, not per-game verification against the old run.",
        "",
        "The six 20x20 games are **post-hoc exploratory diagnostic** results and",
        "do not modify or mix with the frozen 600-game conclusion.",
        "",
        "## Games",
        "",
        "| Classification | Opponent | Seed | BC side | Winner | Turns | End | Replay SHA |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for game in report["games"]:
        lines.append(
            "| {classification} | {opponent} | {seed} | P{bc_player} | {winner} | "
            "{turns} | {termination_reason} | `{replay_sha256}` |".format(**game)
        )
    lines.extend([
        "",
        "## Compatibility",
        "",
        "`.gioreplay v7` was not emitted. Map/player encoding, growth, and half",
        "moves align, but action ordering and general-capture transfer semantics do",
        "not. Claiming v7 compatibility would therefore be incorrect.",
        "",
        "## Behavior Markers",
        "",
        (
            f"Across {total_turns:,} recorded turns, BC-v0 requested PASS on "
            f"{requested_passes:,} ({requested_passes / max(total_turns, 1):.2%}) "
            f"and executed {movement_actions:,} movement actions "
            f"({movement_actions / max(total_turns, 1):.2%}). The executor "
            f"rejected {rejected_requests:,} requests."
        ),
        "",
    ])
    for kind, count in report["behavior_event_counts"].items():
        lines.append(f"- `{kind}`: {count}")
    lines.extend([
        "",
        "Zero-count movement categories were not observed in these trajectories;",
        "because BC-v0 never moved, they are not evidence that those defects are",
        "absent from other games. Markers are deterministic review aids, not labels",
        "or causal proof.",
        "",
    ])
    return "\n".join(lines)


def run(args: argparse.Namespace) -> dict[str, Any]:
    checkpoint = args.checkpoint.resolve()
    checkpoint_manifest = args.manifest.resolve()
    output = args.output.resolve()
    manifest_value = json.loads(checkpoint_manifest.read_text(encoding="utf-8"))
    checkpoint_sha = _sha256_file(checkpoint)
    if checkpoint_sha != manifest_value.get("checkpoint_sha256"):
        raise ValueError("checkpoint_manifest_sha256_mismatch")
    old_audit = _audit_old_report(args.source_report.resolve())
    map_audit = audit_training_map_dimensions(
        args.label_root.resolve(),
        args.dataset_lock.resolve(),
        args.decoded_root.resolve(),
    )
    selected = tuple(map_audit["selected_dimensions"])
    if selected[0] != selected[1]:
        raise ValueError("selected_exploratory_map_must_be_square")
    code_sha = _code_sha()
    provenance = {
        "code_sha": code_sha,
        "frozen_simulator_code_sha": FROZEN_CODE_SHA,
        "checkpoint_sha256": checkpoint_sha,
        "checkpoint_manifest_sha256": _sha256_file(checkpoint_manifest),
        "dataset_lock_sha256": map_audit["dataset_lock_sha256"],
        "source_600_game_report_sha256": old_audit["report_sha256"],
        "old_per_game_hash_verification_available": False,
    }
    run_a = output / "replays" / "run-a"
    run_b = output / "replays" / "run-b"
    documents: list[dict[str, Any]] = []
    games: list[dict[str, Any]] = []
    behavior_counts: Counter[str] = Counter({kind: 0 for kind in BEHAVIOR_KINDS})
    for spec in _specs(selected[0]):
        first_result, first = _run_once(
            spec,
            checkpoint=checkpoint,
            checkpoint_manifest=checkpoint_manifest,
            provenance=provenance,
        )
        second_result, second = _run_once(
            spec,
            checkpoint=checkpoint,
            checkpoint_manifest=checkpoint_manifest,
            provenance=provenance,
        )
        _assert_repeat(first_result, first, second_result, second)
        first_sha = write_replay(run_a / f"{spec.game_id}.json", first)
        second_sha = write_replay(run_b / f"{spec.game_id}.json", second)
        if first_sha != second_sha:
            raise RuntimeError("written_replay_sha256_mismatch")
        behavior_counts.update(first["behavior_diagnostics"]["event_counts"])
        documents.append(first)
        games.append({
            "game_id": spec.game_id,
            "classification": spec.classification,
            "opponent": spec.opponent,
            "seed": spec.seed,
            "bc_player": spec.bc_player,
            "map": list(spec.grid_dims),
            "winner": first_result.winner,
            "turns": first_result.turns,
            "termination_reason": first_result.termination_reason,
            "action_trajectory_sha256": first_result.trajectory_sha256,
            "replay_sha256": first_sha,
            "run_b_replay_sha256": second_sha,
            "behavior_event_counts": first["behavior_diagnostics"]["event_counts"],
            "action_summary": first["behavior_diagnostics"]["action_summary"],
            "double_run_identical": True,
        })
        print(json.dumps({
            "completed": spec.game_id,
            "turns": first_result.turns,
            "winner": first_result.winner,
            "replay_sha256": first_sha,
        }, sort_keys=True), flush=True)
    viewer_path = output / "bcv0-replay-viewer.html"
    write_viewer(viewer_path, documents)
    report: dict[str, Any] = {
        "schema": "wrmbot-bcv0-replay-diagnostic-report-v1",
        "provenance": provenance,
        "old_artifact_audit": old_audit,
        "training_map_metadata_audit": map_audit,
        "gioreplay_v7_compatibility": _gioreplay_v7_audit(),
        "protocol": {
            "formal_reenactments": 3,
            "formal_map": [10, 10],
            "formal_seed": 0,
            "formal_truncation": 500,
            "exploratory_games": 6,
            "exploratory_map": list(selected),
            "exploratory_seeds": {
                "FixedRule": 100, "Hunter": 101, "Expander": 102,
            },
            "exploratory_truncation": 1000,
            "positions_swapped": True,
            "independent_runs_per_game": 2,
        },
        "games": games,
        "behavior_event_counts": dict(sorted(behavior_counts.items())),
        "artifacts": {
            "viewer": "bcv0-replay-viewer.html",
            "viewer_sha256": _sha256_file(viewer_path),
            "run_a": "replays/run-a",
            "run_b": "replays/run-b",
        },
    }
    report_json = output / "diagnostic-report.json"
    report_json.write_text(
        json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="ascii",
    )
    (output / "diagnostic-report.md").write_text(
        _markdown_report(report), encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-report", type=Path, required=True)
    parser.add_argument("--label-root", type=Path, required=True)
    parser.add_argument("--dataset-lock", type=Path, required=True)
    parser.add_argument("--decoded-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args)
    print(json.dumps({
        "games": len(report["games"]),
        "viewer_sha256": report["artifacts"]["viewer_sha256"],
        "all_double_runs_identical": all(
            game["double_run_identical"] for game in report["games"]
        ),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
