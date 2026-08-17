"""JAX simulator runner for the R0B decision loop.

This module is intentionally not imported by :mod:`wrmbot`; importing the core
package therefore continues to require only the Python standard library.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter
from typing import Any, Callable, Protocol, runtime_checkable

import jax.numpy as jnp
import jax.random as jrandom
from generals import GeneralsEnv, get_observation
from generals.agents import ExpanderAgent, HunterAgent
from generals.core.action import compute_valid_move_mask

from wrmbot.adapters import rule_input_from_observation
from wrmbot.rules import (
    CandidatePipeline,
    Direction,
    ExecutionResult,
    FixedSelector,
    PlanExecutor,
    PlanType,
    PlanSelector,
    PrimitiveAction,
    RuleInput,
    Terrain,
    ExecutionStatus,
)


@dataclass(frozen=True, slots=True)
class SimulatorConfig:
    grid_dims: tuple[int, int] = (10, 10)
    truncation: int = 500
    pool_size: int = 1


@dataclass(frozen=True, slots=True)
class Decision:
    state: RuleInput
    result: ExecutionResult
    candidates: tuple[Any, ...]
    generator_ms: tuple[tuple[str, float], ...]


@dataclass(frozen=True, slots=True)
class GameResult:
    game_id: str
    seed: int
    wrmbot_player: int
    opponent: str
    turns: int
    winner: int
    terminated: bool
    truncated: bool
    trajectory_sha256: str
    decision_frames: int
    observation_frames: int
    mask_mismatches: int
    illegal_actions: int
    hidden_mountain_noops: int
    plan_counts: tuple[tuple[str, int], ...]
    generation_ms: tuple[float, ...]
    termination_reason: str = "unknown"
    executor_fallbacks: int = 0
    no_legal_action_frames: int = 0


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    """One policy action plus optional WrmBot decision diagnostics."""

    action: PrimitiveAction
    decision_ms: float
    rule_decision: Decision | None = None
    diagnostics: tuple[str, ...] = ()
    requested_plan_type: str | None = None
    model_error: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.action, PrimitiveAction):
            raise TypeError("action must be PrimitiveAction")
        if self.decision_ms < 0:
            raise ValueError("decision_ms must be non-negative")
        if type(self.diagnostics) is not tuple or any(
            not isinstance(item, str) for item in self.diagnostics
        ):
            raise TypeError("diagnostics must be a tuple of strings")
        if self.requested_plan_type is not None and not isinstance(
            self.requested_plan_type, str
        ):
            raise TypeError("requested_plan_type must be a string or None")
        if self.requested_plan_type is not None and self.requested_plan_type not in {
            item.value for item in PlanType
        }:
            raise ValueError("requested_plan_type must be a canonical plan type")
        if self.model_error is not None and not isinstance(self.model_error, str):
            raise TypeError("model_error must be a string or None")
        if self.model_error == "":
            raise ValueError("model_error must be non-empty")


@runtime_checkable
class SimulatorPolicy(Protocol):
    policy_id: str

    def decide(
        self, observation: object, player_id: int, key: object
    ) -> PolicyDecision:
        ...


@runtime_checkable
class EpisodeAwarePolicy(Protocol):
    """Optional lifecycle for policies that retain per-game state."""

    def begin_episode(self, episode_id: str, player_id: int) -> None:
        ...

    def end_episode(self, episode_id: str) -> None:
        ...


@dataclass(frozen=True, slots=True)
class FixedRulePolicy:
    policy_id: str = "fixed-rule-v1"
    pipeline: CandidatePipeline = CandidatePipeline()
    selector: PlanSelector = FixedSelector()
    executor: PlanExecutor = PlanExecutor()

    def decide(
        self, observation: object, player_id: int, key: object
    ) -> PolicyDecision:
        del key
        started = perf_counter()
        rule_decision = decide(
            observation,
            player_id,
            pipeline=self.pipeline,
            selector=self.selector,
            executor=self.executor,
        )
        return PolicyDecision(
            action=rule_decision.result.action,
            decision_ms=(perf_counter() - started) * 1000.0,
            rule_decision=rule_decision,
            requested_plan_type=(
                rule_decision.result.selection.candidate.plan_type.value
            ),
        )


class _BotAgent(Protocol):
    id: str

    def act(self, observation: Any, key: Any) -> Any:
        ...


@dataclass(frozen=True, slots=True)
class ReferenceBotPolicy:
    policy_id: str
    agent: _BotAgent

    def decide(
        self, observation: object, player_id: int, key: object
    ) -> PolicyDecision:
        del player_id
        started = perf_counter()
        vector = self.agent.act(observation, key)
        serialized = tuple(int(item) for item in vector)
        action = (
            PrimitiveAction.pass_turn()
            if serialized[0]
            else PrimitiveAction.from_vector(serialized)
        )
        return PolicyDecision(
            action,
            (perf_counter() - started) * 1000.0,
            diagnostics=(f"reference_agent:{self.policy_id}",),
        )


def HunterPolicy() -> ReferenceBotPolicy:
    return ReferenceBotPolicy("hunter", HunterAgent())


def ExpanderPolicy() -> ReferenceBotPolicy:
    return ReferenceBotPolicy("expander", ExpanderAgent())


@dataclass(frozen=True, slots=True)
class PolicyGameResult:
    game_id: str
    seed: int
    policy_ids: tuple[str, str]
    turns: int
    winner: int
    terminated: bool
    truncated: bool
    trajectory_sha256: str
    observation_frames: int
    mask_mismatches: int
    illegal_actions: tuple[int, int]
    hidden_mountain_noops: tuple[int, int]
    decision_frames: tuple[int, int]
    decision_ms: tuple[tuple[float, ...], tuple[float, ...]]
    generation_ms: tuple[tuple[float, ...], tuple[float, ...]]
    plan_counts: tuple[tuple[str, str, int], ...]
    termination_reason: str = "unknown"
    executor_fallbacks: tuple[int, int] = (0, 0)
    no_legal_action_frames: tuple[int, int] = (0, 0)
    requested_passes: tuple[int, int] = (0, 0)
    executed_moves: tuple[int, int] = (0, 0)
    model_errors: tuple[int, int] = (0, 0)


@dataclass(frozen=True, slots=True)
class PairedSeedResult:
    seed: int
    games: tuple[PolicyGameResult, PolicyGameResult]
    policy_a_score: float


@dataclass(frozen=True, slots=True)
class PairedTournamentResult:
    policy_a: str
    policy_b: str
    seeds: int
    games: int
    policy_a_wins: int
    policy_b_wins: int
    draws: int
    policy_a_score: float
    confidence_95: tuple[float, float]
    truncated: int
    mask_mismatches: int
    illegal_actions: int
    trajectory_sha256: str
    pairs: tuple[PairedSeedResult, ...]
    termination_reasons: tuple[tuple[str, int], ...] = ()
    executor_fallbacks: int = 0
    no_legal_action_frames: int = 0
    requested_passes: tuple[int, int] = (0, 0)
    executed_moves: tuple[int, int] = (0, 0)
    model_errors: tuple[int, int] = (0, 0)


class JsonlDecisionLogger:
    """Append decision records without serializing full observation maps."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("w", encoding="utf-8", newline="\n")

    def close(self) -> None:
        self._handle.close()

    def __enter__(self) -> JsonlDecisionLogger:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def write(self, *, game_id: str, decision: Decision) -> None:
        state = decision.state
        selected_id = decision.result.selection.candidate.plan_id
        record = {
            "schema_version": state.schema_version,
            "game": game_id,
            "turn": state.turn,
            "player": state.player_id,
            "observation": _observation_summary(state),
            "candidates": [
                {
                    "rank": rank,
                    "id": plan.plan_id,
                    "type": plan.plan_type.value,
                    "generator": plan.generator,
                    "created_turn": plan.created_turn,
                    "target": plan.target,
                    "actions": [
                        list(action.as_vector()) for action in plan.actions
                    ],
                    "rule_score": plan.rule_score,
                    "confidence": plan.confidence,
                    "features": dict(plan.features),
                    "selected": plan.plan_id == selected_id,
                }
                for rank, plan in enumerate(decision.candidates)
            ],
            "rejected": [
                {"candidate_id": plan_id, "reason": reason}
                for plan_id, reason in decision.result.rejected
            ],
            "final_action": list(decision.result.action.as_vector()),
            "execution_status": decision.result.status.value,
            "generator_ms": dict(decision.generator_ms),
        }
        self._handle.write(
            json.dumps(
                record,
                ensure_ascii=True,
                separators=(",", ":"),
                sort_keys=True,
            )
            + "\n"
        )


def decide(
    observation: Any,
    player_id: int,
    *,
    pipeline: CandidatePipeline | None = None,
    selector: PlanSelector | None = None,
    executor: PlanExecutor | None = None,
) -> Decision:
    state = rule_input_from_observation(observation, player_id)
    pipeline = pipeline or CandidatePipeline()
    selector = selector or FixedSelector()
    executor = executor or PlanExecutor()
    generation = pipeline.evaluate_timed(state)
    result = executor.execute(state, generation.output.candidates, selector)
    return Decision(
        state,
        result,
        generation.output.candidates,
        generation.generator_ms,
    )


def run_policy_game(
    seed: int,
    policies: tuple[SimulatorPolicy, SimulatorPolicy],
    *,
    config: SimulatorConfig = SimulatorConfig(),
    logger: JsonlDecisionLogger | None = None,
    env: GeneralsEnv | None = None,
    pool: Any | None = None,
    game_id: str | None = None,
) -> PolicyGameResult:
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if (
        type(policies) is not tuple
        or len(policies) != 2
        or any(not isinstance(policy, SimulatorPolicy) for policy in policies)
    ):
        raise TypeError("policies must contain two SimulatorPolicy values")
    policy_ids = tuple(policy.policy_id for policy in policies)
    if any(not isinstance(policy_id, str) or not policy_id for policy_id in policy_ids):
        raise ValueError("policy_id must be a non-empty string")
    if env is None:
        env = GeneralsEnv(
            grid_dims=config.grid_dims,
            truncation=config.truncation,
            pool_size=config.pool_size,
        )
    if env.mode is not None or env.build_castles or env.deathtouch_turn is not None:
        raise ValueError("R0B requires the standard GeneralsEnv ruleset")
    if pool is None:
        pool, _ = env.reset(jrandom.PRNGKey(0))
    state = env.init_state(jrandom.PRNGKey(seed))
    key = jrandom.PRNGKey(seed ^ 0x57524D)
    game_id = game_id or (
        f"policy-{seed:03d}-{policy_ids[0]}-vs-{policy_ids[1]}"
    )
    for player_id, policy in enumerate(policies):
        if isinstance(policy, EpisodeAwarePolicy):
            policy.begin_episode(game_id, player_id)
    trajectory = sha256()
    plan_counts: Counter[tuple[str, str]] = Counter()
    decision_ms: tuple[list[float], list[float]] = ([], [])
    generation_ms: tuple[list[float], list[float]] = ([], [])
    decision_frames = [0, 0]
    mask_mismatches = 0
    illegal_actions = [0, 0]
    hidden_mountain_noops = [0, 0]
    executor_fallbacks = [0, 0]
    no_legal_action_frames = [0, 0]
    requested_passes = [0, 0]
    executed_moves = [0, 0]
    model_errors = [0, 0]
    turns = 0
    terminated = truncated = False
    winner = -1

    while not (terminated or truncated):
        observations = (
            get_observation(state, 0),
            get_observation(state, 1),
        )
        rule_states: list[RuleInput] = []
        for player_id, observation in enumerate(observations):
            rule_state = rule_input_from_observation(observation, player_id)
            rule_states.append(rule_state)
            if rule_state.observable_actions != _simulator_observable_actions(
                observation
            ):
                mask_mismatches += 1
        key, key0, key1 = jrandom.split(key, 3)
        decisions = (
            policies[0].decide(observations[0], 0, key0),
            policies[1].decide(observations[1], 1, key1),
        )
        actions = []
        hidden_attempts = []
        for player_id, policy_decision in enumerate(decisions):
            action = policy_decision.action
            decision_frames[player_id] += 1
            decision_ms[player_id].append(policy_decision.decision_ms)
            if not rule_states[player_id].observable_actions:
                no_legal_action_frames[player_id] += 1
            if action not in rule_states[player_id].observable_actions:
                illegal_actions[player_id] += 1
            if policy_decision.requested_plan_type == PlanType.PASS.value:
                requested_passes[player_id] += 1
            if not action.is_pass:
                executed_moves[player_id] += 1
            if policy_decision.model_error is not None:
                model_errors[player_id] += 1
            if policy_decision.rule_decision is not None:
                if (
                    policy_decision.rule_decision.result.status
                    is ExecutionStatus.FALLBACK_PASS
                ):
                    executor_fallbacks[player_id] += 1
                selected_type = (
                    policy_decision.rule_decision.result.selection.candidate.plan_type.value
                )
                plan_counts[(policy_ids[player_id], selected_type)] += 1
                generation_ms[player_id].append(dict(
                    policy_decision.rule_decision.generator_ms
                )["total"])
                if logger is not None:
                    logger.write(
                        game_id=game_id,
                        decision=policy_decision.rule_decision,
                    )
            hidden_attempts.append(_targets_hidden_mountain(
                state, rule_states[player_id], action
            ))
            actions.append(jnp.asarray(action.as_vector(), dtype=jnp.int32))
        action_batch = jnp.stack(actions)
        trajectory.update(action_batch.tobytes())
        timestep, state = env.step(state, action_batch, pool)
        turns += 1
        terminated = bool(timestep.terminated)
        truncated = bool(timestep.truncated)
        winner = int(timestep.info.winner)
        for player_id, attempted in enumerate(hidden_attempts):
            if attempted:
                hidden_mountain_noops[player_id] += 1

    if no_legal_action_frames[0] or no_legal_action_frames[1]:
        termination_reason = "no_legal_action"
    elif terminated and winner in (0, 1):
        termination_reason = "normal_win"
    elif truncated:
        termination_reason = "truncated"
    else:
        termination_reason = "simulator_error"

    for policy in policies:
        if isinstance(policy, EpisodeAwarePolicy):
            policy.end_episode(game_id)

    return PolicyGameResult(
        game_id,
        seed,
        policy_ids,  # type: ignore[arg-type]
        turns,
        winner,
        terminated,
        truncated,
        trajectory.hexdigest(),
        turns * 2,
        mask_mismatches,
        tuple(illegal_actions),  # type: ignore[arg-type]
        tuple(hidden_mountain_noops),  # type: ignore[arg-type]
        tuple(decision_frames),  # type: ignore[arg-type]
        (tuple(decision_ms[0]), tuple(decision_ms[1])),
        (tuple(generation_ms[0]), tuple(generation_ms[1])),
        tuple(
            (policy_id, plan_type, count)
            for (policy_id, plan_type), count in sorted(plan_counts.items())
        ),
        termination_reason,
        tuple(executor_fallbacks),  # type: ignore[arg-type]
        tuple(no_legal_action_frames),  # type: ignore[arg-type]
        tuple(requested_passes),  # type: ignore[arg-type]
        tuple(executed_moves),  # type: ignore[arg-type]
        tuple(model_errors),  # type: ignore[arg-type]
    )


def run_game(
    seed: int,
    opponent_name: str,
    wrmbot_player: int,
    *,
    config: SimulatorConfig = SimulatorConfig(),
    logger: JsonlDecisionLogger | None = None,
    env: GeneralsEnv | None = None,
    pool: Any | None = None,
) -> GameResult:
    """Compatibility wrapper for the original fixed-rule R0B suite."""

    if wrmbot_player not in (0, 1):
        raise ValueError("wrmbot_player must be 0 or 1")
    if opponent_name not in ("Hunter", "Expander"):
        raise ValueError("opponent_name must be Hunter or Expander")
    opponent = HunterPolicy() if opponent_name == "Hunter" else ExpanderPolicy()
    wrmbot = FixedRulePolicy()
    policies: tuple[SimulatorPolicy, SimulatorPolicy] = (
        (wrmbot, opponent) if wrmbot_player == 0 else (opponent, wrmbot)
    )
    generic = run_policy_game(
        seed,
        policies,
        config=config,
        logger=logger,
        env=env,
        pool=pool,
        game_id=f"r0b-{seed:03d}-{opponent_name.lower()}-p{wrmbot_player}",
    )
    counts = tuple(
        (plan_type, count)
        for policy_id, plan_type, count in generic.plan_counts
        if policy_id == wrmbot.policy_id
    )
    generation_ms = generic.generation_ms[wrmbot_player]
    return GameResult(
        generic.game_id,
        generic.seed,
        wrmbot_player,
        opponent_name,
        generic.turns,
        generic.winner,
        generic.terminated,
        generic.truncated,
        generic.trajectory_sha256,
        generic.decision_frames[wrmbot_player],
        generic.observation_frames,
        generic.mask_mismatches,
        generic.illegal_actions[wrmbot_player],
        generic.hidden_mountain_noops[wrmbot_player],
        counts,
        generation_ms,
        generic.termination_reason,
        generic.executor_fallbacks[wrmbot_player],
        generic.no_legal_action_frames[wrmbot_player],
    )


PolicyFactory = Callable[[], SimulatorPolicy]


def _game_score(result: PolicyGameResult, player_id: int) -> float:
    if result.winner == player_id:
        return 1.0
    if result.winner in (0, 1):
        return 0.0
    return 0.5


def _bootstrap_confidence(
    values: tuple[float, ...], *, samples: int, seed: int
) -> tuple[float, float]:
    if not values:
        raise ValueError("values must not be empty")
    if samples < 1:
        raise ValueError("bootstrap samples must be positive")
    rng = random.Random(seed)
    estimates = sorted(
        sum(values[rng.randrange(len(values))] for _ in values) / len(values)
        for _ in range(samples)
    )
    low = estimates[int((samples - 1) * 0.025)]
    high = estimates[int((samples - 1) * 0.975)]
    return low, high


def run_paired_tournament(
    seeds: range | tuple[int, ...],
    policy_a_factory: PolicyFactory,
    policy_b_factory: PolicyFactory,
    *,
    config: SimulatorConfig = SimulatorConfig(),
    bootstrap_samples: int = 10000,
    bootstrap_seed: int = 0,
) -> PairedTournamentResult:
    """Run the same map twice with policies exchanging player positions."""

    seed_values = tuple(seeds)
    if not seed_values or any(type(seed) is not int or seed < 0 for seed in seed_values):
        raise ValueError("seeds must contain non-negative integers")
    if len(seed_values) != len(set(seed_values)):
        raise ValueError("seeds must be unique")
    env = GeneralsEnv(
        grid_dims=config.grid_dims,
        truncation=config.truncation,
        pool_size=config.pool_size,
    )
    pool, _ = env.reset(jrandom.PRNGKey(0))
    probe_a = policy_a_factory()
    probe_b = policy_b_factory()
    policy_a = probe_a.policy_id
    policy_b = probe_b.policy_id
    if not policy_a or not policy_b:
        raise ValueError("policy ids must be non-empty")

    pairs: list[PairedSeedResult] = []
    wins_a = wins_b = draws = 0
    trajectory = sha256()
    termination_reasons: Counter[str] = Counter()
    for seed in seed_values:
        first_a = policy_a_factory()
        first_b = policy_b_factory()
        second_a = policy_a_factory()
        second_b = policy_b_factory()
        if (
            first_a.policy_id != policy_a
            or second_a.policy_id != policy_a
            or first_b.policy_id != policy_b
            or second_b.policy_id != policy_b
        ):
            raise ValueError("policy factory returned an unstable policy_id")
        first = run_policy_game(
            seed,
            (first_a, first_b),
            config=config,
            env=env,
            pool=pool,
            game_id=f"paired-{seed:04d}-a-p0",
        )
        second = run_policy_game(
            seed,
            (second_b, second_a),
            config=config,
            env=env,
            pool=pool,
            game_id=f"paired-{seed:04d}-a-p1",
        )
        score = (_game_score(first, 0) + _game_score(second, 1)) / 2.0
        pairs.append(PairedSeedResult(seed, (first, second), score))
        for result, a_player in ((first, 0), (second, 1)):
            if result.winner == a_player:
                wins_a += 1
            elif result.winner in (0, 1):
                wins_b += 1
            else:
                draws += 1
            trajectory.update(result.trajectory_sha256.encode("ascii"))
            termination_reasons[result.termination_reason] += 1
    scores = tuple(pair.policy_a_score for pair in pairs)
    return PairedTournamentResult(
        policy_a,
        policy_b,
        len(pairs),
        len(pairs) * 2,
        wins_a,
        wins_b,
        draws,
        sum(scores) / len(scores),
        _bootstrap_confidence(
            scores, samples=bootstrap_samples, seed=bootstrap_seed
        ),
        sum(game.truncated for pair in pairs for game in pair.games),
        sum(game.mask_mismatches for pair in pairs for game in pair.games),
        sum(sum(game.illegal_actions) for pair in pairs for game in pair.games),
        trajectory.hexdigest(),
        tuple(pairs),
        tuple(sorted(termination_reasons.items())),
        sum(
            sum(game.executor_fallbacks)
            for pair in pairs
            for game in pair.games
        ),
        sum(
            sum(game.no_legal_action_frames)
            for pair in pairs
            for game in pair.games
        ),
        (
            sum(
                pair.games[0].requested_passes[0]
                + pair.games[1].requested_passes[1]
                for pair in pairs
            ),
            sum(
                pair.games[0].requested_passes[1]
                + pair.games[1].requested_passes[0]
                for pair in pairs
            ),
        ),
        (
            sum(
                pair.games[0].executed_moves[0]
                + pair.games[1].executed_moves[1]
                for pair in pairs
            ),
            sum(
                pair.games[0].executed_moves[1]
                + pair.games[1].executed_moves[0]
                for pair in pairs
            ),
        ),
        (
            sum(
                pair.games[0].model_errors[0]
                + pair.games[1].model_errors[1]
                for pair in pairs
            ),
            sum(
                pair.games[0].model_errors[1]
                + pair.games[1].model_errors[0]
                for pair in pairs
            ),
        ),
    )


def run_determinism_suite(
    *,
    seeds: range = range(25),
    config: SimulatorConfig = SimulatorConfig(),
    log_path: str | Path | None = None,
) -> tuple[GameResult, ...]:
    env = GeneralsEnv(
        grid_dims=config.grid_dims,
        truncation=config.truncation,
        pool_size=config.pool_size,
    )
    pool, _ = env.reset(jrandom.PRNGKey(0))
    logger = JsonlDecisionLogger(log_path) if log_path is not None else None
    results: list[GameResult] = []
    try:
        for seed in seeds:
            for opponent in ("Hunter", "Expander"):
                for player in (0, 1):
                    results.append(
                        run_game(
                            seed,
                            opponent,
                            player,
                            config=config,
                            logger=logger,
                            env=env,
                            pool=pool,
                        )
                    )
    finally:
        if logger is not None:
            logger.close()
    return tuple(results)


def summarize(results: tuple[GameResult, ...]) -> dict[str, Any]:
    latencies = sorted(
        latency for result in results for latency in result.generation_ms
    )
    if not latencies:
        raise ValueError("results must contain at least one decision frame")

    def percentile(value: float) -> float:
        index = min(len(latencies) - 1, int(len(latencies) * value))
        return latencies[index]

    counts: Counter[str] = Counter()
    termination_reasons: Counter[str] = Counter()
    for result in results:
        counts.update(dict(result.plan_counts))
        termination_reasons[result.termination_reason] += 1
    return {
        "games": len(results),
        "decision_frames": sum(result.decision_frames for result in results),
        "observation_frames": sum(
            result.observation_frames for result in results
        ),
        "terminated": sum(result.terminated for result in results),
        "truncated": sum(result.truncated for result in results),
        "mask_mismatches": sum(result.mask_mismatches for result in results),
        "illegal_actions": sum(result.illegal_actions for result in results),
        "termination_reasons": dict(sorted(termination_reasons.items())),
        "executor_fallbacks": sum(
            result.executor_fallbacks for result in results
        ),
        "no_legal_action_frames": sum(
            result.no_legal_action_frames for result in results
        ),
        "hidden_mountain_noops": sum(
            result.hidden_mountain_noops for result in results
        ),
        "plan_counts": dict(sorted(counts.items())),
        "generation_ms": {
            "p50": percentile(0.50),
            "p95": percentile(0.95),
            "p99": percentile(0.99),
            "max": max(latencies),
        },
    }


def _observation_summary(state: RuleInput) -> dict[str, int]:
    visible = [cell for row in state.board for cell in row if cell.visible]
    owned = [cell for cell in visible if cell.owner == state.player_id]
    enemies = [
        cell
        for cell in visible
        if cell.owner is not None and cell.owner not in (-1, state.player_id)
    ]
    return {
        "height": state.height,
        "width": state.width,
        "visible_cells": len(visible),
        "owned_cells": len(owned),
        "visible_enemy_cells": len(enemies),
        "owned_armies": sum(cell.armies or 0 for cell in owned),
        "observable_actions": len(state.observable_actions),
    }


def _simulator_observable_actions(
    observation: Any,
) -> frozenset[PrimitiveAction]:
    mask_array = compute_valid_move_mask(
        observation.armies,
        observation.owned_cells,
        observation.mountains,
    )
    height, width, _ = mask_array.shape
    mask = mask_array.tolist()
    actions = {PrimitiveAction.pass_turn()}
    for row in range(height):
        for col in range(width):
            for direction in Direction:
                if bool(mask[row][col][int(direction)]):
                    actions.add(
                        PrimitiveAction(False, row, col, direction, False)
                    )
                    actions.add(
                        PrimitiveAction(False, row, col, direction, True)
                    )
    return frozenset(actions)


def _targets_hidden_mountain(
    full_state: Any,
    rule_state: RuleInput,
    action: PrimitiveAction,
) -> bool:
    if action.is_pass or action.destination is None:
        return False
    row, col = action.destination
    return (
        rule_state.board[row][col].terrain is Terrain.UNKNOWN_STRUCTURE
        and bool(full_state.mountains[row, col])
    )
