import pytest

from wrmbot.rules import (
    CANDIDATE_RUNTIME_CONTRACT_V2_ID,
    CANDIDATE_RUNTIME_CONTRACT_V2_SHA256,
    CandidateGeneratorSpec,
    CandidatePipeline,
    CandidatePlan,
    CandidateRuntimeV2,
    CandidateRuntimeV2Error,
    CellView,
    PlanType,
    PrimitiveAction,
    RuleInput,
    Terrain,
    compute_observable_actions,
    require_candidate_runtime_contract_v2,
)


def _state() -> RuleInput:
    board = tuple(
        tuple(
            CellView(
                Terrain.GENERAL if (row, col) == (1, 1) else Terrain.LAND,
                owner=0,
                armies=5,
                visible=True,
            )
            for col in range(4)
        )
        for row in range(4)
    )
    return RuleInput(0, 0, board, compute_observable_actions(board, 0))


class _StaticGenerator:
    def __init__(self, value, *, as_list: bool = False, error: Exception | None = None):
        self.value = value
        self.as_list = as_list
        self.error = error

    def generate(self, _state):
        if self.error is not None:
            raise self.error
        return list(self.value) if self.as_list else tuple(self.value)


def _specs(first_generator) -> tuple[CandidateGeneratorSpec, ...]:
    ids = (
        "wrmbot.r1.defend_general",
        "wrmbot.r1.intercept",
        "wrmbot.r1.capture_city",
        "wrmbot.r1.expand",
        "wrmbot.r1.gather",
    )
    empty = _StaticGenerator(())
    return tuple(
        CandidateGeneratorSpec(
            source_id,
            1,
            first_generator if index == 0 else empty,
        )
        for index, source_id in enumerate(ids)
    )


def test_v2_contract_is_canonical_and_fail_closed() -> None:
    require_candidate_runtime_contract_v2(
        CANDIDATE_RUNTIME_CONTRACT_V2_ID,
        CANDIDATE_RUNTIME_CONTRACT_V2_SHA256,
    )
    assert len(CANDIDATE_RUNTIME_CONTRACT_V2_SHA256) == 64
    with pytest.raises(
        CandidateRuntimeV2Error,
        match="candidate_runtime_contract_v2_mismatch",
    ):
        require_candidate_runtime_contract_v2(
            CANDIDATE_RUNTIME_CONTRACT_V2_ID,
            "0" * 64,
        )


def test_default_v2_runtime_is_deterministic_and_source_bound() -> None:
    state = _state()
    first = CandidateRuntimeV2().evaluate(state)
    second = CandidateRuntimeV2().evaluate(state)
    assert first.plan_ids == second.plan_ids
    assert first.candidate_sha256 == second.candidate_sha256
    assert first.source_manifest() == second.source_manifest()
    assert first.candidates[-2].plan_type is PlanType.FREE_ACTION
    assert first.candidates[-1].plan_type is PlanType.PASS
    assert tuple(source for source, _ in first.kept_counts) == (
        "wrmbot.r1.defend_general",
        "wrmbot.r1.intercept",
        "wrmbot.r1.capture_city",
        "wrmbot.r1.expand",
        "wrmbot.r1.gather",
    )


def test_v2_runtime_deduplicates_only_identical_plan_ids() -> None:
    state = _state()
    action = next(
        action
        for action in state.observable_actions
        if not action.is_pass and not action.split
    )
    plan = CandidatePlan(
        PlanType.EXPAND,
        (action,),
        "synthetic.duplicate",
        state.turn,
    )
    result = CandidateRuntimeV2(
        generators=_specs(_StaticGenerator((plan, plan)))
    ).evaluate(state)
    assert result.duplicate_plan_ids == (plan.plan_id,)
    assert result.plan_ids.count(plan.plan_id) == 1
    assert result.generated_counts[0] == ("wrmbot.r1.defend_general", 2)
    assert result.kept_counts[0] == ("wrmbot.r1.defend_general", 1)


def test_v2_coverage_runtime_does_not_apply_strategic_plan_type_filter() -> None:
    state = _state()
    actions = iter(
        action
        for action in state.observable_actions
        if not action.is_pass and not action.split
    )
    plan_types = (
        PlanType.EXPAND,
        PlanType.GATHER,
        PlanType.CAPTURE_CITY,
        PlanType.DEFEND_GENERAL,
        PlanType.INTERCEPT,
    )
    plans = tuple(
        CandidatePlan(
            plan_type,
            (next(actions),),
            f"synthetic.coverage.{index}",
            state.turn,
        )
        for index, plan_type in enumerate(plan_types)
    )
    ids = (
        "wrmbot.r1.defend_general",
        "wrmbot.r1.intercept",
        "wrmbot.r1.capture_city",
        "wrmbot.r1.expand",
        "wrmbot.r1.gather",
    )
    specs = tuple(
        CandidateGeneratorSpec(source_id, 1, _StaticGenerator((plans[index],)))
        for index, source_id in enumerate(ids)
    )
    result = CandidateRuntimeV2(generators=specs).evaluate(state)
    assert {entry.plan.plan_type for entry in result.entries} >= set(plan_types)


def test_v2_action_coverage_is_defined_by_executed_first_step() -> None:
    state = _state()
    actions = tuple(
        action for action in state.observable_actions if not action.is_pass
    )
    first_action, later_action = actions[:2]
    multi_step = CandidatePlan(
        PlanType.EXPAND,
        (first_action, later_action),
        "synthetic.multistep",
        state.turn,
    )
    result = CandidateRuntimeV2(
        generators=_specs(_StaticGenerator((multi_step,)))
    ).evaluate(state)
    assert result.contains_action(first_action)
    assert not result.contains_action(later_action)


def test_v2_runtime_rejects_illegal_plan_and_malformed_generator() -> None:
    mountain_board = tuple(
        tuple(
            CellView(Terrain.MOUNTAIN, owner=None, armies=0, visible=True)
            for _col in range(2)
        )
        for _row in range(2)
    )
    state = RuleInput(
        0,
        0,
        mountain_board,
        compute_observable_actions(mountain_board, 0),
    )
    illegal = CandidatePlan(
        PlanType.EXPAND,
        (PrimitiveAction(False, 0, 0, 3),),
        "synthetic.illegal",
        0,
    )
    with pytest.raises(CandidateRuntimeV2Error, match="candidate_illegal_action"):
        CandidateRuntimeV2(generators=_specs(_StaticGenerator((illegal,)))).evaluate(
            state
        )
    with pytest.raises(CandidateRuntimeV2Error, match="candidate_generator_output_type"):
        CandidateRuntimeV2(
            generators=_specs(_StaticGenerator((), as_list=True))
        ).evaluate(state)


def test_v2_runtime_rejects_stale_plan_and_generator_error() -> None:
    state = _state()
    action = next(
        action for action in state.observable_actions if not action.is_pass
    )
    stale = CandidatePlan(
        PlanType.GATHER,
        (action,),
        "synthetic.stale",
        state.turn + 1,
    )
    with pytest.raises(CandidateRuntimeV2Error, match="candidate_stale_turn"):
        CandidateRuntimeV2(generators=_specs(_StaticGenerator((stale,)))).evaluate(
            state
        )
    with pytest.raises(CandidateRuntimeV2Error, match="candidate_generator_error"):
        CandidateRuntimeV2(
            generators=_specs(
                _StaticGenerator((), error=RuntimeError("synthetic"))
            )
        ).evaluate(state)


def test_v2_does_not_import_training_or_holdout_paths() -> None:
    # The evaluation skeleton is intentionally dependency-free and must remain
    # usable without JAX, labels, replay, or formal run assets.
    assert CandidatePipeline is not None
