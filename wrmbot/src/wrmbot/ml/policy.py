"""Optional BC-v0 policy adapter for the generic simulator.

The adapter is intentionally outside the dependency-free core package.  It
converts one current observation into the checked schema-v3 tensor shape,
selects a masked candidate, and sends that selection through the existing
executor.  A malformed or non-finite model result fails closed to canonical
``PASS`` and is reported in diagnostics.
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

import equinox as eqx
import jax.numpy as jnp

from wrmbot.adapters import rule_input_from_observation
from wrmbot.rules import (
    CandidatePipeline,
    CandidatePlan,
    PlanExecutor,
    PlanSelection,
    PlanType,
    RuleInput,
    require_candidate_runtime_contract,
)
from wrmbot.simulator import Decision, PolicyDecision

from .bc import (
    TensorizationError,
    select_plan,
    tensorize_rule_input,
)
from .bcv0 import BCV0Model


class _PassSelector:
    """Select the canonical PASS candidate when the model is rejected."""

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
    """Use the model once, then return PASS after an executor rejection."""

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


def _finite_outputs(outputs: tuple[Any, Any, Any]) -> bool:
    return all(bool(jnp.all(jnp.isfinite(value))) for value in outputs)


class BCPolicy:
    """Single-frame BC-v0 policy implementing ``SimulatorPolicy``.

    ``BCPolicy`` is a diagnostic adapter, not a claim of strategic strength.
    The model sees only the current ``RuleInput`` and generated candidates;
    execution and legality remain owned by :class:`PlanExecutor`.
    """

    def __init__(
        self,
        model: BCV0Model,
        *,
        policy_id: str = "bc-v0",
        pipeline: CandidatePipeline | None = None,
        executor: PlanExecutor | None = None,
    ) -> None:
        if not isinstance(policy_id, str) or not policy_id:
            raise ValueError("policy_id must be a non-empty string")
        if not isinstance(model, BCV0Model):
            raise TypeError("model must be BCV0Model")
        self.model = model
        self.policy_id = policy_id
        self.pipeline = pipeline or CandidatePipeline()
        self.executor = executor or PlanExecutor()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: str | Path,
        *,
        manifest: str | Path | None = None,
        pipeline: CandidatePipeline | None = None,
        executor: PlanExecutor | None = None,
        policy_id: str = "bc-v0",
    ) -> "BCPolicy":
        """Load a BC-v0 checkpoint and validate its basic model metadata."""

        checkpoint_path = Path(checkpoint)
        manifest_path = Path(manifest) if manifest is not None else checkpoint_path.with_name(
            "checkpoint-manifest.json"
        )
        hidden = 32
        seed = 0
        if manifest_path.is_file():
            import json

            metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
            if metadata.get("model") != "BC-v0":
                raise ValueError("unsupported_checkpoint_model")
            hidden = int(metadata.get("hidden", hidden))
            seed = int(metadata.get("seed", seed))
            expected = metadata.get("checkpoint_sha256")
            if isinstance(expected, str):
                import hashlib

                actual = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
                if actual != expected:
                    raise ValueError("checkpoint_sha256_mismatch")
            contract_id = metadata.get("candidate_runtime_contract")
            contract_sha = metadata.get("candidate_runtime_contract_sha256")
            if contract_id is not None or contract_sha is not None:
                require_candidate_runtime_contract(contract_id, contract_sha)
        import jax

        template = BCV0Model(hidden=hidden, key=jax.random.PRNGKey(seed))
        loaded = eqx.tree_deserialise_leaves(str(checkpoint_path), template)
        return cls(
            loaded,
            policy_id=policy_id,
            pipeline=pipeline,
            executor=executor,
        )

    def _pass_decision(
        self,
        state: RuleInput,
        candidates: tuple[CandidatePlan, ...],
        generator_ms: tuple[tuple[str, float], ...],
        started: float,
        reason: str,
    ) -> PolicyDecision:
        result = self.executor.execute(state, candidates, _PassSelector())
        decision = Decision(state, result, candidates, generator_ms)
        return PolicyDecision(
            action=result.action,
            decision_ms=(perf_counter() - started) * 1000.0,
            rule_decision=decision,
            diagnostics=(reason,),
            model_error=reason,
        )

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
        try:
            batch = tensorize_rule_input(state, candidates)
            outputs = self.model(batch)
            if not _finite_outputs(outputs):
                raise TensorizationError("non_finite_model_output")
            candidate_logits, action_logits, _value = outputs
            if candidate_logits.shape[0] != 1 or action_logits.shape[0] != 1:
                raise TensorizationError("invalid_model_batch_shape")
            selection = select_plan(
                state,
                candidates,
                candidate_logits[0],
                action_logits[0],
            )
            result = self.executor.execute(
                state,
                candidates,
                _ModelThenPassSelector(selection),
            )
            diagnostics: tuple[str, ...] = ()
        except (TensorizationError, TypeError, ValueError, IndexError) as exc:
            return self._pass_decision(
                state,
                candidates,
                generation.generator_ms,
                started,
                f"model_fallback:{exc}",
            )
        decision = Decision(state, result, candidates, generation.generator_ms)
        return PolicyDecision(
            action=result.action,
            decision_ms=(perf_counter() - started) * 1000.0,
            rule_decision=decision,
            diagnostics=diagnostics,
            requested_plan_type=selection.candidate.plan_type.value,
        )


__all__ = ["BCPolicy"]
