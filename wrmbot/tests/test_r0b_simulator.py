from __future__ import annotations

import json
import subprocess
import sys

import jax.random as jrandom
import pytest
from generals import GeneralsEnv, get_observation

from wrmbot import CandidatePipeline
from wrmbot.simulator import (
    FixedRulePolicy,
    JsonlDecisionLogger,
    PolicyDecision,
    SimulatorConfig,
    decide,
    run_game,
    run_paired_tournament,
    run_policy_game,
    summarize,
)
from wrmbot.rules import PlanType, PrimitiveAction


class _PassPolicy:
    def __init__(self, policy_id: str) -> None:
        self.policy_id = policy_id

    def decide(self, observation, player_id, key) -> PolicyDecision:
        del observation, player_id, key
        return PolicyDecision(
            PrimitiveAction.pass_turn(),
            0.0,
            requested_plan_type=PlanType.PASS.value,
        )


class _ModelErrorPolicy:
    policy_id = "model-error"

    def decide(self, observation, player_id, key) -> PolicyDecision:
        del observation, player_id, key
        return PolicyDecision(
            PrimitiveAction.pass_turn(),
            0.0,
            diagnostics=("model_fallback:forced",),
            model_error="model_fallback:forced",
        )


def test_timed_pipeline_does_not_change_candidates() -> None:
    env = GeneralsEnv(grid_dims=(6, 6), truncation=5, pool_size=1)
    state = env.init_state(jrandom.PRNGKey(3))
    observation = get_observation(state, 0)
    decision = decide(observation, 0)
    pipeline = CandidatePipeline()

    assert decision.candidates == pipeline.evaluate(decision.state).candidates
    assert tuple(name for name, _ in decision.generator_ms) == (
        "expand",
        "gather",
        "capture_city",
        "defend_general",
        "intercept",
        "assemble",
        "total",
    )


@pytest.mark.parametrize("opponent", ("Hunter", "Expander"))
@pytest.mark.parametrize("player", (0, 1))
def test_standard_env_game_closes_without_illegal_actions(
    opponent: str,
    player: int,
) -> None:
    result = run_game(
        2,
        opponent,
        player,
        config=SimulatorConfig(
            grid_dims=(6, 6), truncation=8, pool_size=1
        ),
    )

    assert result.turns <= 8
    assert result.terminated or result.truncated
    assert result.illegal_actions == 0
    assert result.mask_mismatches == 0
    assert result.observation_frames == result.turns * 2
    assert len(result.trajectory_sha256) == 64


def test_game_trajectory_is_deterministic() -> None:
    config = SimulatorConfig(grid_dims=(6, 6), truncation=8, pool_size=1)
    first = run_game(4, "Hunter", 0, config=config)
    second = run_game(4, "Hunter", 0, config=config)

    assert first.trajectory_sha256 == second.trajectory_sha256
    assert first.winner == second.winner
    assert first.turns == second.turns


def test_generic_runner_injects_both_policies() -> None:
    result = run_policy_game(
        3,
        (_PassPolicy("left"), _PassPolicy("right")),
        config=SimulatorConfig(grid_dims=(6, 6), truncation=3, pool_size=1),
    )
    assert result.policy_ids == ("left", "right")
    assert result.decision_frames == (3, 3)
    assert result.illegal_actions == (0, 0)
    assert result.mask_mismatches == 0
    assert result.termination_reason == "truncated"
    assert result.executor_fallbacks == (0, 0)
    assert result.no_legal_action_frames == (0, 0)
    assert result.requested_passes == (3, 3)
    assert result.executed_moves == (0, 0)
    assert result.model_errors == (0, 0)


def test_model_errors_are_not_counted_as_requested_passes() -> None:
    result = run_policy_game(
        3,
        (_ModelErrorPolicy(), _PassPolicy("pass")),
        config=SimulatorConfig(grid_dims=(6, 6), truncation=3, pool_size=1),
    )
    assert result.requested_passes == (0, 3)
    assert result.executed_moves == (0, 0)
    assert result.model_errors == (3, 0)
    assert result.executor_fallbacks == (0, 0)


def test_paired_tournament_swaps_sides_and_is_deterministic() -> None:
    config = SimulatorConfig(grid_dims=(6, 6), truncation=3, pool_size=1)
    first = run_paired_tournament(
        (2, 4),
        lambda: FixedRulePolicy(policy_id="rule"),
        lambda: _PassPolicy("pass"),
        config=config,
        bootstrap_samples=100,
    )
    second = run_paired_tournament(
        (2, 4),
        lambda: FixedRulePolicy(policy_id="rule"),
        lambda: _PassPolicy("pass"),
        config=config,
        bootstrap_samples=100,
    )
    assert first.games == 4
    assert first.policy_a == "rule"
    assert first.policy_b == "pass"
    assert first.trajectory_sha256 == second.trajectory_sha256
    assert first.policy_a_score == second.policy_a_score
    assert first.confidence_95 == second.confidence_95
    assert first.illegal_actions == 0
    assert first.termination_reasons == second.termination_reasons
    assert first.termination_reasons == (("truncated", 4),)


def test_paired_diagnostics_are_kept_separate_by_policy() -> None:
    result = run_paired_tournament(
        (2, 4),
        _ModelErrorPolicy,
        lambda: _PassPolicy("pass"),
        config=SimulatorConfig(grid_dims=(6, 6), truncation=3, pool_size=1),
        bootstrap_samples=10,
    )
    assert result.requested_passes == (0, 12)
    assert result.executed_moves == (0, 0)
    assert result.model_errors == (12, 0)
    assert result.executor_fallbacks == 0


def test_jsonl_log_contains_no_full_hidden_map(tmp_path) -> None:
    log_path = tmp_path / "decisions.jsonl"
    config = SimulatorConfig(grid_dims=(6, 6), truncation=3, pool_size=1)
    with JsonlDecisionLogger(log_path) as logger:
        result = run_game(
            1, "Expander", 0, config=config, logger=logger
        )

    records = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == result.decision_frames
    assert set(records[0]["observation"]) == {
        "height",
        "width",
        "visible_cells",
        "owned_cells",
        "visible_enemy_cells",
        "owned_armies",
        "observable_actions",
    }
    serialized = log_path.read_text(encoding="utf-8")
    assert '"armies":[' not in serialized
    assert '"ownership":[' not in serialized
    assert records[0]["final_action"]
    assert records[0]["generator_ms"]["total"] >= 0


def test_summary_reports_latency_and_failures() -> None:
    result = run_game(
        5,
        "Hunter",
        1,
        config=SimulatorConfig(
            grid_dims=(6, 6), truncation=4, pool_size=1
        ),
    )
    report = summarize((result,))

    assert report["games"] == 1
    assert report["decision_frames"] == result.turns
    assert report["observation_frames"] == result.turns * 2
    assert report["illegal_actions"] == 0
    assert report["termination_reasons"] == {result.termination_reason: 1}
    assert report["executor_fallbacks"] == 0
    assert report["no_legal_action_frames"] == 0
    assert report["generation_ms"]["p95"] >= 0


def test_competition_env_is_rejected() -> None:
    env = GeneralsEnv(mode="competition", pool_size=16)
    with pytest.raises(ValueError, match="standard GeneralsEnv"):
        run_game(1, "Hunter", 0, env=env, pool=object())


def test_core_package_does_not_import_jax_or_generals() -> None:
    script = (
        "import sys, wrmbot; "
        "assert 'jax' not in sys.modules; "
        "assert 'generals' not in sys.modules"
    )
    subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
    )
