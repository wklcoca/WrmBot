import pytest

from wrmbot.evaluation import (
    CandidateEvaluationError,
    EvaluationSample,
    EvaluationSlice,
    evaluate_candidate_slices,
    synthetic_candidate_slice_fixtures,
)
from wrmbot.rules import PlanType, PrimitiveAction


def test_synthetic_slices_cover_all_behavior_phases_and_are_deterministic() -> None:
    fixtures = synthetic_candidate_slice_fixtures()
    first = evaluate_candidate_slices(fixtures)
    second = evaluate_candidate_slices(tuple(fixtures))
    report = first.as_dict()
    assert set(report["slices"]) == {
        "opening",
        "pre_contact",
        "no_contact",
        "first_contact",
        "defense",
        "termination",
    }
    assert first.sha256 == second.sha256
    assert report["totals"]["requested_pass"] == 2
    assert report["totals"]["executed_move"] == 3
    assert report["totals"]["model_error"] == 1
    assert report["totals"]["executor_fallback"] == 1
    assert report["totals"]["candidate_coverage_rate"] == 1.0


def test_model_error_is_never_counted_as_requested_pass() -> None:
    pass_action = PrimitiveAction.pass_turn()
    legal = frozenset((pass_action,))
    with pytest.raises(
        CandidateEvaluationError,
        match="error_must_not_have_requested_action",
    ):
        EvaluationSample(
            EvaluationSlice.TERMINATION,
            (),
            legal,
            requested_plan_type=PlanType.PASS,
            requested_action=pass_action,
            executed_action=pass_action,
            model_error="synthetic_model_error",
            executor_fallback=True,
        )


def test_illegal_requested_or_executed_actions_fail_closed() -> None:
    legal = frozenset((PrimitiveAction.pass_turn(),))
    move = PrimitiveAction(False, 0, 0, 3)
    with pytest.raises(CandidateEvaluationError, match="requested_action_illegal"):
        EvaluationSample(
            EvaluationSlice.OPENING,
            (),
            legal,
            requested_plan_type=PlanType.EXPAND,
            requested_action=move,
            executed_action=PrimitiveAction.pass_turn(),
        )
    with pytest.raises(CandidateEvaluationError, match="executed_action_illegal"):
        EvaluationSample(
            EvaluationSlice.OPENING,
            (),
            legal,
            executed_action=move,
        )


def test_candidate_error_is_separate_from_model_error_and_pass() -> None:
    pass_action = PrimitiveAction.pass_turn()
    sample = EvaluationSample(
        EvaluationSlice.FIRST_CONTACT,
        (),
        frozenset((pass_action,)),
        executed_action=pass_action,
        executor_fallback=True,
        candidate_error="candidate_runtime_contract_mismatch",
    )
    report = evaluate_candidate_slices((sample,)).as_dict()
    assert report["totals"]["candidate_error"] == 1
    assert report["totals"]["model_error"] == 0
    assert report["totals"]["requested_pass"] == 0
    assert report["totals"]["executor_fallback"] == 1


def test_executor_fallback_is_never_counted_as_requested_pass() -> None:
    pass_action = PrimitiveAction.pass_turn()
    sample = EvaluationSample(
        EvaluationSlice.TERMINATION,
        (),
        frozenset((pass_action,)),
        requested_plan_type=PlanType.PASS,
        requested_action=pass_action,
        executed_action=pass_action,
        executor_fallback=True,
    )
    report = evaluate_candidate_slices((sample,)).as_dict()
    assert report["totals"]["requested_pass"] == 0
    assert report["totals"]["executor_fallback"] == 1
