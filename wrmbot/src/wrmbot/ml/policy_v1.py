"""Stateful, fail-closed BC-v1 simulator policy."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp

from wrmbot.adapters import rule_input_from_observation
from wrmbot.rules import (
    CANDIDATE_RUNTIME_CONTRACT_ID,
    CANDIDATE_RUNTIME_CONTRACT_SHA256,
    CandidatePipeline,
    CandidatePlan,
    PlanExecutor,
    PlanSelection,
    PlanType,
    PrimitiveAction,
    RuleInput,
    require_candidate_runtime_contract,
)
from wrmbot.simulator import Decision, PolicyDecision

from .bc import TensorizationError, select_plan, tensorize_rule_input
from .bcv1 import (
    BCV1Model,
    bcv1_step_batched,
    bcv1_parameter_sha256,
    encode_previous_action,
    initial_belief_grid,
    load_bcv1_checkpoint,
    update_belief_grid,
)


class _PassSelector:
    def select(
        self,
        state: RuleInput,
        candidates: tuple[CandidatePlan, ...],
        excluded: frozenset[str] = frozenset(),
        /,
    ) -> PlanSelection:
        for candidate in candidates:
            if (
                candidate.plan_type is PlanType.PASS
                and candidate.plan_id not in excluded
            ):
                return PlanSelection(candidate, state.turn, state.player_id)
        raise ValueError("missing_pass_candidate")


class _ModelThenPassSelector:
    def __init__(self, selection: PlanSelection) -> None:
        self.selection = selection
        self.pass_selector = _PassSelector()

    def select(
        self,
        state: RuleInput,
        candidates: tuple[CandidatePlan, ...],
        excluded: frozenset[str] = frozenset(),
        /,
    ) -> PlanSelection:
        if self.selection.candidate.plan_id not in excluded:
            return self.selection
        return self.pass_selector.select(state, candidates, excluded)


class BCV1Policy:
    """Episode-aware policy with causal belief and recurrent hidden state."""

    def __init__(
        self,
        model: BCV1Model,
        *,
        policy_id: str = "bc-v1",
        pipeline: CandidatePipeline | None = None,
        executor: PlanExecutor | None = None,
        expected_candidate_contract_sha256: str = (
            CANDIDATE_RUNTIME_CONTRACT_SHA256
        ),
    ) -> None:
        if not isinstance(model, BCV1Model):
            raise TypeError("model must be BCV1Model")
        if not isinstance(policy_id, str) or not policy_id:
            raise ValueError("policy_id must be a non-empty string")
        require_candidate_runtime_contract(
            CANDIDATE_RUNTIME_CONTRACT_ID,
            expected_candidate_contract_sha256,
        )
        self.model = model
        self.policy_id = policy_id
        self.pipeline = pipeline or CandidatePipeline()
        self.executor = executor or PlanExecutor()
        self.episode_id: str | None = None
        self.episode_player: int | None = None
        self.last_turn: int | None = None
        self.belief = initial_belief_grid()
        self.hidden = jnp.zeros((model.hidden,), dtype=jnp.float32)
        self.previous_action = encode_previous_action(None)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: str | Path,
        *,
        expected_sha256: str | None = None,
        pipeline: CandidatePipeline | None = None,
        executor: PlanExecutor | None = None,
        policy_id: str = "bc-v1",
        manifest: str | Path,
    ) -> "BCV1Policy":
        template = BCV1Model(hidden=32, key=jax.random.PRNGKey(0))
        loaded = load_bcv1_checkpoint(template, checkpoint)
        if expected_sha256 is not None and bcv1_parameter_sha256(loaded) != expected_sha256:
            raise ValueError("checkpoint_parameter_sha256_mismatch")
        import json

        metadata = json.loads(Path(manifest).read_text(encoding="utf-8"))
        require_candidate_runtime_contract(
            metadata.get("candidate_runtime_contract"),
            metadata.get("candidate_runtime_contract_sha256"),
        )
        return cls(
            loaded,
            policy_id=policy_id,
            pipeline=pipeline,
            executor=executor,
        )

    def begin_episode(self, episode_id: str, player_id: int) -> None:
        if not isinstance(episode_id, str) or not episode_id:
            raise ValueError("episode_id must be a non-empty string")
        if type(player_id) is not int or player_id < 0:
            raise ValueError("player_id must be a non-negative integer")
        self.episode_id = episode_id
        self.episode_player = player_id
        self.last_turn = None
        self.belief = initial_belief_grid()
        self.hidden = jnp.zeros((self.model.hidden,), dtype=jnp.float32)
        self.previous_action = encode_previous_action(None)

    def end_episode(self, episode_id: str) -> None:
        if self.episode_id != episode_id:
            raise ValueError("episode_id_mismatch")
        self.episode_id = None
        self.episode_player = None
        self.last_turn = None
        self.belief = initial_belief_grid()
        self.hidden = jnp.zeros((self.model.hidden,), dtype=jnp.float32)
        self.previous_action = encode_previous_action(None)

    def _pass_decision(
        self,
        state: RuleInput,
        candidates: tuple[CandidatePlan, ...],
        generator_ms: tuple[tuple[str, float], ...],
        started: float,
        reason: str,
        *,
        is_model_error: bool = False,
    ) -> PolicyDecision:
        result = self.executor.execute(state, candidates, _PassSelector())
        decision = Decision(state, result, candidates, generator_ms)
        return PolicyDecision(
            action=result.action,
            decision_ms=(perf_counter() - started) * 1000.0,
            rule_decision=decision,
            diagnostics=(reason,),
            model_error=reason if is_model_error else None,
        )

    def _check_history_input(self, state: RuleInput, player_id: int) -> None:
        if self.episode_id is None:
            raise RuntimeError("bcv1_history_episode_not_started")
        if self.episode_player != player_id:
            raise RuntimeError("bcv1_history_episode_player_mismatch")
        expected_turn = 0 if self.last_turn is None else self.last_turn + 1
        if state.turn != expected_turn:
            raise RuntimeError(
                "bcv1_visible_history_turn_discontinuity:"
                f"expected_{expected_turn}:got_{state.turn}"
            )

    def _forward_visible(
        self,
        state: RuleInput,
        candidates: tuple[CandidatePlan, ...],
    ) -> tuple[Any, Any, Any, Any, Any]:
        """Run one visible frame without selecting or executing an action."""

        current = tensorize_rule_input(state, candidates)
        if current.board.shape[0] != 1:
            raise TensorizationError("invalid_bcv1_online_batch_shape")
        belief = update_belief_grid(
            self.belief,
            current.board[0],
            turn_delta=0 if self.last_turn is None else 1,
            reset=self.last_turn is None,
        )
        candidate_logits, action_logits, value, hidden = bcv1_step_batched(
            self.model,
            current,
            belief[None, ...],
            self.hidden[None, ...],
            self.previous_action[None, ...],
        )
        if not all(
            bool(jnp.all(jnp.isfinite(item)))
            for item in (candidate_logits, action_logits, value, hidden)
        ):
            raise TensorizationError("non_finite_model_output")
        return candidate_logits, action_logits, value, hidden, belief

    def _commit_visible_history(self, state: RuleInput, hidden: Any, belief: Any) -> None:
        self.belief = belief
        self.hidden = hidden[0]
        self.last_turn = state.turn

    def observe_visible(self, observation: object, player_id: int, key: object) -> None:
        """Consume an inactive relay frame using visible information only.

        No action is selected here. The actual action from the environment is
        supplied later through ``record_executed_action``.
        """

        del key
        state = rule_input_from_observation(observation, player_id)
        self._check_history_input(state, player_id)
        generation = self.pipeline.evaluate_timed(state)
        try:
            _candidate, _action, _value, hidden, belief = self._forward_visible(
                state, generation.output.candidates
            )
        except (TensorizationError, TypeError, ValueError, IndexError) as exc:
            raise RuntimeError(f"bcv1_history_model_error:{exc}") from exc
        self._commit_visible_history(state, hidden, belief)

    def record_executed_action(self, actual_action: PrimitiveAction) -> None:
        """Bind the previous-action feature to the Executor's actual result."""

        if not isinstance(actual_action, PrimitiveAction):
            raise TypeError("bcv1_executed_action_invalid")
        self.previous_action = encode_previous_action(actual_action)

    def decide(
        self,
        observation: object,
        player_id: int,
        key: object,
    ) -> PolicyDecision:
        del key
        started = perf_counter()
        state = rule_input_from_observation(observation, player_id)
        generation = self.pipeline.evaluate_timed(state)
        candidates = generation.output.candidates
        if self.episode_id is None:
            return self._pass_decision(
                state,
                candidates,
                generation.generator_ms,
                started,
                "model_fallback:episode_not_started",
            )
        if self.episode_player != player_id:
            return self._pass_decision(
                state,
                candidates,
                generation.generator_ms,
                started,
                "model_fallback:episode_player_mismatch",
            )
        expected_turn = 0 if self.last_turn is None else self.last_turn + 1
        if state.turn != expected_turn:
            return self._pass_decision(
                state,
                candidates,
                generation.generator_ms,
                started,
                "model_fallback:sequence_turn_discontinuity",
            )
        try:
            candidate_logits, action_logits, _value, hidden, belief = self._forward_visible(
                state, candidates
            )
            selection = select_plan(
                state, candidates, candidate_logits[0], action_logits[0]
            )
            result = self.executor.execute(
                state,
                candidates,
                _ModelThenPassSelector(selection),
            )
        except (TensorizationError, TypeError, ValueError, IndexError) as exc:
            return self._pass_decision(
                state,
                candidates,
                generation.generator_ms,
                started,
                f"model_fallback:{exc}",
                is_model_error=True,
            )

        self.belief = belief
        self.hidden = hidden[0]
        self.previous_action = encode_previous_action(result.action)
        self.last_turn = state.turn
        decision = Decision(state, result, candidates, generation.generator_ms)
        return PolicyDecision(
            action=result.action,
            decision_ms=(perf_counter() - started) * 1000.0,
            rule_decision=decision,
            requested_plan_type=selection.candidate.plan_type.value,
        )


__all__ = ["BCV1Policy"]
