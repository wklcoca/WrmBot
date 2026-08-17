from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest
from generals import GeneralsEnv, get_observation

from wrmbot.adapters import rule_input_from_observation
from wrmbot.ml import (
    BCBatch,
    BCPolicy,
    BCV0Model,
    BCV1Model,
    BCV1Policy,
    BCV1SequenceBatch,
)
from wrmbot.ml.bc import select_plan, tensorize_rule_input
from wrmbot.ml.bcv1 import (
    bcv1_forward,
    bcv1_step_batched,
    encode_previous_action,
    initial_belief_grid,
    update_belief_grid,
)
from wrmbot.rules import (
    CANDIDATE_RUNTIME_CONTRACT_ID,
    CANDIDATE_RUNTIME_CONTRACT_SHA256,
    CandidatePipeline,
    CellView,
    PlanType,
    PrimitiveAction,
    RuleInput,
    Terrain,
    candidate_runtime_contract,
    compute_observable_actions,
    require_candidate_runtime_contract,
)


def _live_state():
    env = GeneralsEnv(grid_dims=(6, 6), truncation=2, pool_size=1)
    state = env.init_state(jax.random.PRNGKey(17))
    observation = get_observation(state, 0)
    return observation, rule_input_from_observation(observation, 0)


def test_runtime_contract_is_top16_stable_and_fail_closed() -> None:
    contract = candidate_runtime_contract()
    assert contract["per_generator_limit"] == 16
    assert contract["membership_must_not_depend_on_wall_clock"] is True
    assert len(CANDIDATE_RUNTIME_CONTRACT_SHA256) == 64
    require_candidate_runtime_contract(
        CANDIDATE_RUNTIME_CONTRACT_ID,
        CANDIDATE_RUNTIME_CONTRACT_SHA256,
    )
    with pytest.raises(ValueError, match="candidate_runtime_contract_mismatch"):
        require_candidate_runtime_contract(
            CANDIDATE_RUNTIME_CONTRACT_ID,
            "0" * 64,
        )


def test_offline_and_timed_candidate_domains_are_identical() -> None:
    _observation, state = _live_state()
    pipeline = CandidatePipeline()
    offline = pipeline.evaluate_offline(state).candidates
    online = pipeline.evaluate_timed(state).output.candidates
    repeated = pipeline.evaluate_timed(state).output.candidates
    assert tuple(item.plan_id for item in offline) == tuple(
        item.plan_id for item in online
    )
    assert tuple(item.plan_id for item in online) == tuple(
        item.plan_id for item in repeated
    )


def test_single_live_state_is_batched_before_bcv0_forward() -> None:
    _observation, state = _live_state()
    candidates = CandidatePipeline().evaluate_timed(state).output.candidates
    batch = tensorize_rule_input(state, candidates)
    assert batch.board.shape == (1, 10, 24, 24)
    assert batch.candidate_features.shape[0] == 1
    logits, action_logits, value = BCV0Model(
        hidden=8, key=jax.random.PRNGKey(0)
    )(batch)
    assert logits.shape == (1, 82)
    assert action_logits.shape == (1, 9, 24, 24)
    assert value.shape == (1,)


def test_bcv1_online_step_requires_and_preserves_batch_dimension() -> None:
    _observation, state = _live_state()
    candidates = CandidatePipeline().evaluate_timed(state).output.candidates
    batch = tensorize_rule_input(state, candidates)
    model = BCV1Model(hidden=32, key=jax.random.PRNGKey(0))
    outputs = bcv1_step_batched(
        model,
        batch,
        initial_belief_grid()[None, ...],
        jnp.zeros((1, 32), dtype=jnp.float32),
        encode_previous_action(None)[None, ...],
    )
    assert tuple(item.shape[0] for item in outputs) == (1, 1, 1, 1)
    unbatched = replace(batch, board=batch.board[0])
    with pytest.raises(
        ValueError, match="invalid_bcv1_online_board_shape"
    ):
        bcv1_step_batched(
            model,
            unbatched,
            initial_belief_grid()[None, ...],
            jnp.zeros((1, 32), dtype=jnp.float32),
            encode_previous_action(None)[None, ...],
        )


def test_nonpass_training_and_online_forward_contracts_are_identical() -> None:
    def cell(
        owner: int = -1,
        armies: int = 0,
        terrain: Terrain = Terrain.LAND,
    ) -> CellView:
        return CellView(terrain, owner=owner, armies=armies, visible=True)

    board = (
        (cell(), cell(), cell()),
        (cell(), cell(0, 10, Terrain.GENERAL), cell()),
        (cell(), cell(), cell()),
    )
    state = RuleInput(9, 0, board, compute_observable_actions(board, 0))
    pipeline = CandidatePipeline()
    candidates = pipeline.evaluate_timed(state).output.candidates
    assert tuple(item.plan_id for item in candidates) == tuple(
        item.plan_id for item in pipeline.evaluate_offline(state).candidates
    )
    current = tensorize_rule_input(state, candidates)
    belief = update_belief_grid(
        initial_belief_grid(), current.board[0], turn_delta=0, reset=True
    )
    previous = encode_previous_action(None)
    hidden = jnp.zeros((1, 32), dtype=jnp.float32)
    model = BCV1Model(hidden=32, key=jax.random.PRNGKey(2))
    online = bcv1_step_batched(
        model,
        current,
        belief[None, ...],
        hidden,
        previous[None, ...],
    )
    sequence = BCV1SequenceBatch(
        BCBatch(
            *(
                getattr(current, field)[:, None, ...]
                for field in BCBatch.__dataclass_fields__
            )
        ),
        belief[None, None, ...],
        previous[None, None, ...],
        jnp.ones((1, 1), dtype=jnp.float32),
        jnp.ones((1, 1), dtype=jnp.float32),
        jnp.ones((1, 1), dtype=jnp.float32),
    )
    training = bcv1_forward(model, sequence, initial_hidden=hidden)
    for online_value, training_value in zip(online[:3], training[:3]):
        assert float(
            jnp.max(jnp.abs(online_value - training_value[:, 0, ...]))
        ) <= 1e-6
    online_selection = select_plan(
        state, candidates, online[0][0], online[1][0]
    )
    training_selection = select_plan(
        state, candidates, training[0][0, 0], training[1][0, 0]
    )
    assert online_selection.candidate.plan_id == (
        training_selection.candidate.plan_id
    )
    assert online_selection.action == training_selection.action
    assert online_selection.candidate.plan_type is not PlanType.PASS


def test_model_exception_is_not_reported_as_requested_pass() -> None:
    observation, _state = _live_state()
    policy = BCPolicy(BCV0Model(hidden=8, key=jax.random.PRNGKey(0)))

    class ExplodingModel:
        def __call__(self, batch):
            assert batch.board.shape[0] == 1
            raise ValueError("forced_model_error")

    policy.model = ExplodingModel()
    decision = policy.decide(observation, 0, jax.random.PRNGKey(1))
    assert decision.action == PrimitiveAction.pass_turn()
    assert decision.requested_plan_type is None
    assert decision.model_error == "model_fallback:forced_model_error"
    assert decision.diagnostics == ("model_fallback:forced_model_error",)


def test_bcv1_rejects_a_mismatched_candidate_contract() -> None:
    with pytest.raises(ValueError, match="candidate_runtime_contract_mismatch"):
        BCV1Policy(
            BCV1Model(hidden=32, key=jax.random.PRNGKey(0)),
            expected_candidate_contract_sha256="0" * 64,
        )
