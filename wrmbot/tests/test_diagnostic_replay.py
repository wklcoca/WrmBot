from __future__ import annotations

from pathlib import Path

from wrmbot.diagnostic_replay import (
    BEHAVIOR_KINDS,
    DiagnosticReplayRecorder,
    canonical_replay_bytes,
    read_replay_dimensions_prefix,
    write_replay,
)
from wrmbot.diagnostic_viewer import render_viewer, write_viewer
from wrmbot.rules import PrimitiveAction
from wrmbot.simulator import (
    FixedRulePolicy,
    PolicyDecision,
    SimulatorConfig,
    run_policy_game,
)


class _PassPolicy:
    policy_id = "pass"

    def decide(self, observation, player_id, key) -> PolicyDecision:
        del observation, player_id, key
        return PolicyDecision(PrimitiveAction.pass_turn(), 0.0)


def _recorded_game(
    perspective_player: int = 0,
    truncation: int = 4,
) -> tuple[object, DiagnosticReplayRecorder]:
    recorder = DiagnosticReplayRecorder(
        perspective_player=perspective_player,
        classification="synthetic_test",
        provenance={"checkpoint_sha256": "a" * 64},
    )
    result = run_policy_game(
        7,
        (FixedRulePolicy(), _PassPolicy()),
        config=SimulatorConfig(
            grid_dims=(6, 6), truncation=truncation, pool_size=1
        ),
        game_id="recorder-test",
        recorder=recorder,
    )
    return result, recorder


def test_recorder_does_not_change_action_trajectory() -> None:
    config = SimulatorConfig(grid_dims=(6, 6), truncation=4, pool_size=1)
    baseline = run_policy_game(
        7,
        (FixedRulePolicy(), _PassPolicy()),
        config=config,
        game_id="recorder-test",
    )
    recorded, recorder = _recorded_game()

    assert recorded.trajectory_sha256 == baseline.trajectory_sha256
    assert recorded.winner == baseline.winner
    assert recorded.turns == baseline.turns
    assert recorded.termination_reason == baseline.termination_reason
    assert recorder.document["result"]["action_trajectory_sha256"] == (
        baseline.trajectory_sha256
    )


def test_recorded_replay_is_byte_deterministic_and_complete(tmp_path: Path) -> None:
    first_result, first = _recorded_game()
    second_result, second = _recorded_game()

    assert first_result.trajectory_sha256 == second_result.trajectory_sha256
    assert canonical_replay_bytes(first.document) == canonical_replay_bytes(
        second.document
    )
    document = first.document
    assert len(document["frames"]) == first_result.turns + 1
    assert document["frames"][-1]["actions"] == []
    assert document["frames"][-1]["state"]["turn"] == first_result.turns
    assert len(document["frames"][0]["state"]["armies"]) == 36
    assert len(document["frames"][0]["state"]["owners"]) == 36
    assert len(document["frames"][0]["bc_view"]["visible"]) == 36
    assert len(document["frames"][0]["actions"]) == 2
    assert set(document["frames"][0]["actions"][0]) == {
        "player", "policy_id", "requested", "actual", "order", "decision",
    }
    diagnostics = document["behavior_diagnostics"]
    assert tuple(diagnostics["event_counts"]) == BEHAVIOR_KINDS
    assert (
        diagnostics["action_summary"]["actual_passes"]
        + diagnostics["action_summary"]["movement_actions"]
        == first_result.turns
    )
    destination = tmp_path / "replay.json"
    digest = write_replay(destination, document)
    assert len(digest) == 64
    assert destination.read_bytes().endswith(b"\n")


def test_passive_policy_is_marked_once_with_complete_action_summary() -> None:
    result, recorder = _recorded_game(perspective_player=1, truncation=25)
    diagnostics = recorder.document["behavior_diagnostics"]

    assert diagnostics["action_summary"] == {
        "turns": result.turns,
        "requested_passes": result.turns,
        "actual_passes": result.turns,
        "rejected_requests": 0,
        "movement_actions": 0,
    }
    assert diagnostics["event_counts"]["sustained_passivity"] == 1
    assert [
        event["kind"] for event in diagnostics["events"]
        if event["kind"] == "sustained_passivity"
    ] == ["sustained_passivity"]


def test_dimension_reader_never_needs_move_payload(tmp_path: Path) -> None:
    path = tmp_path / "metadata.gioreplay"
    path.write_bytes(
        b'{"version":19,"id":"fixture","mapWidth":20,"mapHeight":21,'
        b'"moves":"' + b"x" * 20_000 + b'"}'
    )

    assert read_replay_dimensions_prefix(path) == (21, 20)


def test_viewer_is_single_file_and_does_not_embed_local_paths(tmp_path: Path) -> None:
    _result, recorder = _recorded_game()
    document = recorder.document
    document["replay_sha256"] = "b" * 64
    html = render_viewer([document])

    assert '<script id="replays" type="application/json">' in html
    assert "https://" not in html
    assert "file://" not in html
    assert "C:\\" not in html
    assert "BC-v0" in html
    assert "requested ${requested} | actual ${actual}" in html
    assert 'id="behaviorSummary"' in html
    destination = tmp_path / "viewer.html"
    write_viewer(destination, [document])
    assert destination.read_text(encoding="utf-8") == html
