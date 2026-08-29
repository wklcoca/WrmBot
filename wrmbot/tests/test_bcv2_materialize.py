from __future__ import annotations

from dataclasses import fields
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from wrmbot.rules import (
    CandidateGeneratorSpec,
    CandidatePlan,
    CandidateRuntimeV2,
    CandidateRuntimeV2Result,
    CellView,
    PlanType,
    PrimitiveAction,
    RuleInput,
    Terrain,
    compute_observable_actions,
    feature_vector,
)
from wrmbot.ml import (
    BCV2_CANDIDATE_FEATURE_DIM,
    BCV2_CANDIDATE_FEATURE_NAMES,
    BCV2_MATERIALIZATION_CONTRACT_SHA256,
    BCV2MaterializationError,
    BCV2G1FeatureState,
    BCV2G1MapRules,
    bcv2_forward,
    bcv2_loss,
    bcv2_materialization_contract,
    collate_bcv2_materialized_sequences,
    materialize_bcv2_frame,
    materialize_bcv2_sequence,
    positive_bcv2_plan_ids_for_action,
    select_bcv2_materialized_frame,
)


ROOT = Path(__file__).resolve().parents[1]


def _state(turn: int = 0) -> RuleInput:
    board = tuple(
        tuple(
            CellView(
                Terrain.GENERAL if (row, col) == (1, 1) else Terrain.LAND,
                owner=1 if (row, col) == (0, 3) else 0,
                armies=8 if (row, col) == (0, 3) else 5,
                visible=True,
            )
            for col in range(4)
        )
        for row in range(4)
    )
    return RuleInput(turn, 0, board, compute_observable_actions(board, 0))


def _runtime_and_frame(turn: int = 0):
    state = _state(turn)
    runtime = CandidateRuntimeV2()
    result = runtime.evaluate(state)
    feature_state = BCV2G1FeatureState(map_rules=BCV2G1MapRules())
    if turn:
        feature_state.advance(_state(0))
    frame = feature_state.advance(state)
    return state, result, frame


def test_materialization_contract_and_candidate_layout_are_bound() -> None:
    contract = bcv2_materialization_contract()
    encoded = json.dumps(
        contract,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("ascii") + b"\n"
    assert hashlib.sha256(encoded).hexdigest() == BCV2_MATERIALIZATION_CONTRACT_SHA256
    assert tuple(contract["candidate_features"]["names"]) == BCV2_CANDIDATE_FEATURE_NAMES
    assert contract["candidate_features"]["dimension"] == BCV2_CANDIDATE_FEATURE_DIM
    schema = json.loads(
        (ROOT / "schemas" / "bcv2-model-training-v1.json").read_text(
            encoding="utf-8"
        )
    )
    input_schema = schema["properties"]["input"]["properties"]
    assert input_schema["candidate_feature_contract"]["const"] == "bcv2-materialization-v1"
    assert input_schema["candidate_feature_contract_sha256"]["const"] == BCV2_MATERIALIZATION_CONTRACT_SHA256
    materialization_schema = json.loads(
        (ROOT / "schemas" / "bcv2-materialization-v1.json").read_text(
            encoding="utf-8"
        )
    )
    assert materialization_schema["properties"]["protocol"]["const"] == "bcv2-materialization-v1"


def test_materialize_is_deterministic_and_normalizes_rule_candidates() -> None:
    state, result, g1 = _runtime_and_frame()
    first = materialize_bcv2_frame(
        state,
        g1,
        result,
        teacher_action=PrimitiveAction.pass_turn(),
        positive_plan_ids=(result.candidates[-1].plan_id,),
        loss_mask=True,
        value_target=0.5,
        value_mask=True,
    )
    second = materialize_bcv2_frame(
        state,
        g1,
        result,
        teacher_action=PrimitiveAction.pass_turn(),
        positive_plan_ids=(result.candidates[-1].plan_id,),
        loss_mask=True,
        value_target=0.5,
        value_mask=True,
    )
    assert np.array_equal(first.candidate_features, second.candidate_features)
    assert first.candidate_features.shape == (result.candidate_count, 16)
    assert np.all(np.isfinite(first.candidate_features))
    assert np.all(first.candidate_features >= -1.0)
    assert np.all(first.candidate_features <= 1.0)
    assert first.positive_mask[-1] == 1.0
    assert first.episode_start == 1.0
    assert first.teacher_previous_action[0] == 1.0
    assert first.action_target[0, 0, 0] == 1.0


def test_teacher_action_mapping_never_labels_free_action_with_semantic_match() -> None:
    state, result, _g1 = _runtime_and_frame()
    pass_entry = next(
        entry for entry in result.entries if entry.plan.plan_type is PlanType.PASS
    )
    assert positive_bcv2_plan_ids_for_action(
        state, result, PrimitiveAction.pass_turn()
    ) == (pass_entry.plan.plan_id,)

    semantic_entry = next(
        entry
        for entry in result.entries
        if entry.plan.plan_type not in (PlanType.PASS, PlanType.FREE_ACTION)
    )
    semantic_action = semantic_entry.plan.actions[0]
    semantic_ids = positive_bcv2_plan_ids_for_action(
        state, result, semantic_action
    )
    assert semantic_entry.plan.plan_id in semantic_ids
    assert all(
        entry.plan.plan_type is not PlanType.FREE_ACTION
        for entry in result.entries
        if entry.plan.plan_id in semantic_ids
    )
    free_id_in_result = next(
        entry.plan.plan_id
        for entry in result.entries
        if entry.plan.plan_type is PlanType.FREE_ACTION
    )
    _, _, semantic_g1 = _runtime_and_frame()
    with pytest.raises(
        BCV2MaterializationError,
        match="positive_plan_id_action_mismatch",
    ):
        materialize_bcv2_frame(
            state,
            semantic_g1,
            result,
            teacher_action=semantic_action,
            positive_plan_ids=(free_id_in_result,),
            loss_mask=True,
        )

    class _EmptyGenerator:
        def generate(self, _state):
            return ()

    generator_ids = (
        "wrmbot.r1.defend_general",
        "wrmbot.r1.intercept",
        "wrmbot.r1.capture_city",
        "wrmbot.r1.expand",
        "wrmbot.r1.gather",
    )
    empty_result = CandidateRuntimeV2(
        generators=tuple(
            CandidateGeneratorSpec(name, 1, _EmptyGenerator())
            for name in generator_ids
        )
    ).evaluate(state)
    fallback_action = next(
        action for action in state.observable_actions if not action.is_pass
    )
    free_entry = next(
        entry
        for entry in empty_result.entries
        if entry.plan.plan_type is PlanType.FREE_ACTION
    )
    assert positive_bcv2_plan_ids_for_action(
        state, empty_result, fallback_action
    ) == (free_entry.plan.plan_id,)

    with pytest.raises(
        BCV2MaterializationError,
        match="teacher_action_outside_observable_actions",
    ):
        positive_bcv2_plan_ids_for_action(
            state,
            result,
            PrimitiveAction(False, 0, 0, 0),
        )

    malformed = CandidateRuntimeV2Result(
        entries=tuple(
            entry
            for entry in result.entries
            if entry.plan.plan_type is not PlanType.FREE_ACTION
        ),
        generated_counts=result.generated_counts,
        kept_counts=result.kept_counts,
        duplicate_plan_ids=(),
    )
    with pytest.raises(
        BCV2MaterializationError,
        match="free_action_candidate_missing_or_duplicated",
    ):
        positive_bcv2_plan_ids_for_action(
            state,
            malformed,
            semantic_action,
        )

    duplicate_free = CandidateRuntimeV2Result(
        entries=result.entries + (free_entry,),
        generated_counts=result.generated_counts,
        kept_counts=result.kept_counts,
        duplicate_plan_ids=(),
    )
    with pytest.raises(
        BCV2MaterializationError,
        match="free_action_candidate_missing_or_duplicated",
    ):
        positive_bcv2_plan_ids_for_action(
            state,
            duplicate_free,
            semantic_action,
        )

    _, _, g1 = _runtime_and_frame()
    with pytest.raises(
        BCV2MaterializationError,
        match="pass_free_action_sentinel_missing_or_duplicated",
    ):
        materialize_bcv2_frame(state, g1, malformed)

    with pytest.raises(
        BCV2MaterializationError,
        match="duplicate_candidate_plan_id",
    ):
        materialize_bcv2_frame(state, g1, duplicate_free)


def test_teacher_action_mapping_uses_executed_first_step_only() -> None:
    state, _result, _g1 = _runtime_and_frame()
    first_action = next(
        action for action in state.observable_actions if not action.is_pass
    )
    later_action = next(
        action
        for action in state.observable_actions
        if not action.is_pass and action != first_action
    )
    multi_step = CandidatePlan(
        plan_type=PlanType.EXPAND,
        actions=(first_action, later_action),
        generator="synthetic.multistep",
        created_turn=state.turn,
    )

    class _EmptyGenerator:
        def generate(self, _state):
            return ()

    class _MultiStepGenerator:
        def generate(self, _state):
            return (multi_step,)

    generator_ids = (
        "wrmbot.r1.defend_general",
        "wrmbot.r1.intercept",
        "wrmbot.r1.capture_city",
        "wrmbot.r1.expand",
        "wrmbot.r1.gather",
    )
    runtime = CandidateRuntimeV2(
        generators=tuple(
            CandidateGeneratorSpec(
                name,
                1,
                _MultiStepGenerator()
                if name == "wrmbot.r1.expand"
                else _EmptyGenerator(),
            )
            for name in generator_ids
        )
    )
    result = runtime.evaluate(state)
    positives_for_first = positive_bcv2_plan_ids_for_action(
        state, result, first_action
    )
    assert positives_for_first == (multi_step.plan_id,)
    positives_for_later = positive_bcv2_plan_ids_for_action(
        state, result, later_action
    )
    free_id = next(
        entry.plan.plan_id
        for entry in result.entries
        if entry.plan.plan_type is PlanType.FREE_ACTION
    )
    assert positives_for_later == (free_id,)


def test_supervised_materialization_derives_positive_ids_when_omitted() -> None:
    state, result, g1 = _runtime_and_frame()
    semantic_entry = next(
        entry
        for entry in result.entries
        if entry.plan.plan_type not in (PlanType.PASS, PlanType.FREE_ACTION)
    )
    frame = materialize_bcv2_frame(
        state,
        g1,
        result,
        teacher_action=semantic_entry.plan.actions[0],
        loss_mask=True,
    )
    positive_ids = {
        plan.plan_id
        for plan, value in zip(frame.candidate_plans, frame.positive_mask)
        if value == 1.0
    }
    assert semantic_entry.plan.plan_id in positive_ids
    assert all(
        plan.plan_type is not PlanType.FREE_ACTION
        for plan in frame.candidate_plans
        if plan.plan_id in positive_ids
    )


def test_supervised_materialization_rejects_empty_positive_ids() -> None:
    state, result, g1 = _runtime_and_frame()
    with pytest.raises(
        BCV2MaterializationError, match="supervised_positive_plan_required"
    ):
        materialize_bcv2_frame(
            state,
            g1,
            result,
            teacher_action=PrimitiveAction.pass_turn(),
            positive_plan_ids=(),
            loss_mask=True,
        )


def test_collate_pads_only_the_tail_and_preserves_model_hidden_state() -> None:
    state0, result0, g10 = _runtime_and_frame(0)
    state1, result1, g11 = _runtime_and_frame(1)
    action0 = next(action for action in state0.observable_actions if not action.is_pass)
    frame0 = materialize_bcv2_frame(
        state0,
        g10,
        result0,
        teacher_action=action0,
        loss_mask=True,
    )
    frame1 = materialize_bcv2_frame(
        state1,
        g11,
        result1,
        teacher_action=PrimitiveAction.pass_turn(),
        teacher_previous_action=action0,
        loss_mask=True,
    )
    batch = collate_bcv2_materialized_sequences(((frame0, frame1), (frame0,)))
    assert batch.feature_grid.shape == (2, 2, 5, 4, 4)
    assert batch.candidate_features.shape[3] == BCV2_CANDIDATE_FEATURE_DIM
    assert np.all(np.asarray(batch.step_mask[1, 1]) == 0.0)
    assert np.all(np.asarray(batch.loss_mask[1, 1]) == 0.0)
    assert np.all(np.asarray(batch.candidate_mask[1, 1]) == 0.0)
    assert np.all(np.asarray(batch.action_mask[1, 1]) == 0.0)
    assert np.all(np.asarray(batch.teacher_previous_action[1, 1, 0]) == 1.0)
    # A padded row must not change the hidden result of the shorter sequence.
    from wrmbot.ml import BCV2Model
    import jax

    model = BCV2Model(hidden=8, candidate_features=16, key=jax.random.PRNGKey(10))
    losses = bcv2_loss(model, batch, chunk_size=2)
    assert np.isfinite(float(losses.total))
    padded = bcv2_forward(model, batch, chunk_size=2)
    short = collate_bcv2_materialized_sequences(((frame0,),))
    unpadded = bcv2_forward(model, short, chunk_size=2)
    assert np.allclose(np.asarray(padded.hidden[1]), np.asarray(unpadded.hidden[0]), atol=0.0)


def test_materialization_requires_explicit_causal_history_and_masks() -> None:
    state0, result0, g10 = _runtime_and_frame(0)
    with pytest.raises(BCV2MaterializationError, match="missing_teacher_previous_action"):
        state1, result1, g11 = _runtime_and_frame(1)
        materialize_bcv2_frame(state1, g11, result1)
    with pytest.raises(BCV2MaterializationError, match="turn_zero_model_history_forbidden"):
        materialize_bcv2_frame(
            state0,
            g10,
            result0,
            history_source=__import__("wrmbot.evaluation", fromlist=["FeedbackSource"]).FeedbackSource.MODEL,
        )
    with pytest.raises(BCV2MaterializationError, match="supervised_teacher_action_required"):
        materialize_bcv2_frame(state0, g10, result0, loss_mask=True)


class _StaticGenerator:
    def __init__(self, plan: CandidatePlan):
        self.plan = plan

    def generate(self, _state: RuleInput):
        return (self.plan,)


def test_candidate_values_are_rejected_instead_of_clipped() -> None:
    state = _state(0)
    action = next(action for action in state.observable_actions if not action.is_pass)
    oversized = CandidatePlan(
        PlanType.EXPAND,
        (action,),
        "synthetic.oversized",
        state.turn,
        features=feature_vector(source_armies=129.0),
    )
    ids = (
        "wrmbot.r1.defend_general",
        "wrmbot.r1.intercept",
        "wrmbot.r1.capture_city",
        "wrmbot.r1.expand",
        "wrmbot.r1.gather",
    )
    empty = _StaticGenerator(
        CandidatePlan(PlanType.EXPAND, (action,), "synthetic.empty", state.turn)
    )
    specs = tuple(
        CandidateGeneratorSpec(source, 1, _StaticGenerator(oversized) if i == 0 else empty)
        for i, source in enumerate(ids)
    )
    result = CandidateRuntimeV2(generators=specs).evaluate(state)
    g1 = BCV2G1FeatureState().advance(state)
    with pytest.raises(BCV2MaterializationError, match="out_of_range_candidate_source_armies"):
        materialize_bcv2_frame(state, g1, result)


def test_sequence_helper_advances_causal_state_and_requires_contiguous_turns() -> None:
    state0 = _state(0)
    state1 = _state(1)
    action0 = next(action for action in state0.observable_actions if not action.is_pass)
    runtime = CandidateRuntimeV2()
    result0 = runtime.evaluate(state0)
    result1 = runtime.evaluate(state1)
    frames = materialize_bcv2_sequence(
        (state0, state1),
        runtime,
        teacher_actions=(action0, PrimitiveAction.pass_turn()),
        loss_masks=(True, True),
    )
    assert tuple(frame.turn for frame in frames) == (0, 1)
    assert frames[1].teacher_previous_action[0] == 0.0
    assert frames[1].teacher_previous_action[1 + int(action0.split) * 4 + int(action0.direction)] == 1.0
    with pytest.raises(BCV2MaterializationError, match="turn_discontinuity"):
        materialize_bcv2_sequence((state0, _state(2)), runtime)


def test_materialized_arrays_are_read_only_and_contract_shape_is_stable() -> None:
    state, result, g1 = _runtime_and_frame()
    frame = materialize_bcv2_frame(state, g1, result)
    assert not frame.feature_grid.flags.writeable
    with pytest.raises(ValueError):
        frame.feature_grid[0, 0, 0] = 1.0
    assert len(fields(frame)) >= 20


def test_synthetic_selection_uses_frame_masks_and_deterministic_ties() -> None:
    state, result, g1 = _runtime_and_frame()
    frame = materialize_bcv2_frame(state, g1, result)
    candidate_logits = np.zeros((len(frame.candidate_plans),), dtype=np.float32)
    # Equal logits resolve by immutable plan id, rather than generator timing.
    semantic = select_bcv2_materialized_frame(
        state,
        frame,
        candidate_logits,
        np.zeros((9, state.height, state.width), dtype=np.float32),
    )
    assert semantic.candidate.plan_id == min(plan.plan_id for plan in frame.candidate_plans)

    free_index = next(
        index
        for index, plan in enumerate(frame.candidate_plans)
        if plan.plan_type is PlanType.FREE_ACTION
    )
    candidate_logits[free_index] = 10.0
    raw = next(action for action in state.observable_actions if not action.is_pass)
    action_logits = np.zeros((9, state.height, state.width), dtype=np.float32)
    action_class = 1 + int(raw.split) * 4 + int(raw.direction)
    action_logits[action_class, raw.row, raw.col] = 5.0
    selected = select_bcv2_materialized_frame(
        state, frame, candidate_logits, action_logits
    )
    assert selected.candidate.plan_type is PlanType.FREE_ACTION
    assert selected.raw_action == raw
    with pytest.raises(BCV2MaterializationError, match="candidate_logits_shape_mismatch"):
        select_bcv2_materialized_frame(
            state,
            frame,
            candidate_logits[:-1],
            action_logits,
        )
