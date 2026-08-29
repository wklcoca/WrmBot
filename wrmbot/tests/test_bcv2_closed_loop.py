from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest

from wrmbot.evaluation import (
    BCV2_CLOSED_LOOP_CONTRACT_SHA256,
    BCV2_CLOSED_LOOP_PROTOCOL,
    BCV2ClosedLoopFrame,
    BCV2ClosedLoopTrace,
    BCV2ScheduledSamplingSchedule,
    ClosedLoopError,
    FeedbackSource,
    bcv2_closed_loop_contract,
    compare_closed_loop_traces,
    evaluate_closed_loop,
    require_closed_loop_gate,
    synthetic_closed_loop_fixtures,
)


def test_contract_and_schema_are_versioned_and_stable() -> None:
    contract = bcv2_closed_loop_contract()
    assert contract["protocol"] == BCV2_CLOSED_LOOP_PROTOCOL
    assert contract["version"] == 1
    assert len(BCV2_CLOSED_LOOP_CONTRACT_SHA256) == 64
    assert BCV2_CLOSED_LOOP_CONTRACT_SHA256 == __import__(
        "hashlib"
    ).sha256(
        json.dumps(
            contract,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("ascii")
    ).hexdigest()

    schema = json.loads(
        (
            Path(__file__).resolve().parents[1]
            / "schemas"
            / "bcv2-closed-loop-stability-v1.json"
        ).read_text(encoding="utf-8")
    )
    assert schema["properties"]["protocol"]["const"] == BCV2_CLOSED_LOOP_PROTOCOL
    assert schema["properties"]["version"]["const"] == 1


def test_teacher_and_self_feedback_fixtures_share_envelope_and_are_deterministic() -> None:
    teacher, self_feedback = synthetic_closed_loop_fixtures()
    first = compare_closed_loop_traces(
        teacher, self_feedback, max_allowed_legal_pass_streak=4
    )
    second = compare_closed_loop_traces(
        teacher, self_feedback, max_allowed_legal_pass_streak=4
    )
    assert first.sha256 == second.sha256
    assert first.frame_count == 6
    assert first.as_dict()["deltas"] == {
        "requested_pass": 4,
        "executed_moves": -4,
        "max_legal_pass_streak": 4,
        "first_move_turn": None,
    }
    assert first.left.gate_pass is True
    assert first.right.gate_pass is False
    assert first.right.failure_reasons == ("pass_collapse",)


def test_gate_keeps_pass_collapse_separate_from_execution_and_errors() -> None:
    teacher, self_feedback = synthetic_closed_loop_fixtures()
    teacher_report = require_closed_loop_gate(
        teacher, max_allowed_legal_pass_streak=1
    )
    assert teacher_report.metrics.executed_moves == 4

    with pytest.raises(ClosedLoopError, match="pass_collapse"):
        require_closed_loop_gate(self_feedback, max_allowed_legal_pass_streak=4)

    error_frame = BCV2ClosedLoopFrame(
        turn=0,
        legal_nonpass_actions=2,
        history_source=FeedbackSource.TEACHER,
        teacher_pass=False,
        executed_pass=True,
        model_error="synthetic_model_error",
        executor_fallback=True,
    )
    report = evaluate_closed_loop(
        BCV2ClosedLoopTrace((error_frame,), name="error")
    )
    assert report.metrics.model_errors == 1
    assert report.metrics.executor_fallbacks == 1
    assert report.metrics.requested_pass == 0
    assert report.metrics.max_legal_pass_streak == 0
    assert report.failure_reasons == ("model_error", "executor_fallback")


def test_trace_turns_and_frame_decisions_fail_closed() -> None:
    base = BCV2ClosedLoopFrame(
        turn=0,
        legal_nonpass_actions=0,
        history_source=FeedbackSource.TEACHER,
        teacher_pass=True,
        requested_pass=True,
        executed_pass=True,
    )
    with pytest.raises(ClosedLoopError, match="turn_discontinuity"):
        BCV2ClosedLoopTrace((base, replace(base, turn=2)))
    with pytest.raises(ClosedLoopError, match="missing_requested"):
        BCV2ClosedLoopFrame(
            turn=0,
            legal_nonpass_actions=0,
            history_source=FeedbackSource.MODEL,
            executed_pass=True,
        )
    with pytest.raises(ClosedLoopError, match="error_has_requested"):
        BCV2ClosedLoopFrame(
            turn=0,
            legal_nonpass_actions=1,
            history_source=FeedbackSource.MODEL,
            requested_pass=True,
            executed_pass=True,
            model_error="bad",
        )

    with pytest.raises(ClosedLoopError, match="turn_zero_model_history_forbidden"):
        BCV2ClosedLoopTrace(
            (
                BCV2ClosedLoopFrame(
                    turn=0,
                    legal_nonpass_actions=1,
                    history_source=FeedbackSource.MODEL,
                    requested_pass=False,
                    executed_pass=False,
                ),
            ),
            name="invalid_turn_zero_history",
        )

    with pytest.raises(ClosedLoopError, match="error_execution_without_fallback"):
        BCV2ClosedLoopFrame(
            turn=0,
            legal_nonpass_actions=1,
            history_source=FeedbackSource.TEACHER,
            executed_pass=True,
            model_error="synthetic_model_error",
        )


def _phase_trace(
    name: str,
    legal_nonpass_actions: tuple[int, ...],
    requested_pass: tuple[bool, ...],
    *,
    teacher_pass: tuple[bool, ...] | None = None,
) -> BCV2ClosedLoopTrace:
    """Build a named synthetic phase trace with explicit causal history."""

    assert len(legal_nonpass_actions) == len(requested_pass)
    labels = teacher_pass or requested_pass
    assert len(labels) == len(requested_pass)
    frames = tuple(
        BCV2ClosedLoopFrame(
            turn=turn,
            legal_nonpass_actions=legal,
            history_source=(
                FeedbackSource.TEACHER
                if turn == 0
                else FeedbackSource.MODEL
            ),
            teacher_pass=labels[turn],
            requested_pass=requested_pass[turn],
            executed_pass=requested_pass[turn],
        )
        for turn, (legal, _label, _request) in enumerate(
            zip(legal_nonpass_actions, labels, requested_pass)
        )
    )
    return BCV2ClosedLoopTrace(frames, name=name)


def test_opening_precontact_first_contact_and_no_contact_slices_are_auditable() -> None:
    # The evaluator intentionally does not infer enemy visibility.  These
    # named envelopes stand in for the phase slices supplied by a future
    # materializer, while keeping the current metric boundary observable.
    opening = _phase_trace("opening", (2, 2, 2), (False, False, False))
    precontact = _phase_trace(
        "pre_contact", (2, 2, 2, 2), (False, False, False, False)
    )
    first_contact = _phase_trace(
        "first_contact", (1, 1, 5), (False, False, False)
    )
    no_contact = _phase_trace(
        "no_contact", (3, 3, 3, 3, 3), (False, False, False, False, False)
    )

    for trace in (opening, precontact, first_contact, no_contact):
        report = require_closed_loop_gate(trace, max_allowed_legal_pass_streak=0)
        assert report.gate_pass
        assert report.metrics.requested_pass == 0
        assert report.metrics.requested_nonpass == len(trace.frames)
        assert report.metrics.max_legal_pass_streak == 0
        assert report.metrics.first_executed_move_turn == 0
        assert report.metrics.history_teacher_frames == 1
        assert report.metrics.history_model_frames == len(trace.frames) - 1


def test_legal_pass_without_legal_nonpass_is_not_classified_as_collapse() -> None:
    trace = _phase_trace("legal_pass", (0, 0, 0), (True, True, True))
    report = require_closed_loop_gate(trace, max_allowed_legal_pass_streak=0)
    assert report.metrics.requested_pass == 3
    assert report.metrics.requested_pass_with_legal_nonpass == 0
    assert report.metrics.max_legal_pass_streak == 0
    assert report.metrics.executed_moves == 0


def test_pass_streak_threshold_is_inclusive_and_counts_only_clean_requests() -> None:
    at_limit = _phase_trace("pass_at_limit", (1, 1, 1, 1), (True, True, True, True))
    report = evaluate_closed_loop(at_limit, max_allowed_legal_pass_streak=4)
    assert report.gate_pass
    assert report.metrics.requested_pass_with_legal_nonpass == 4
    assert report.metrics.max_legal_pass_streak == 4

    over_limit = _phase_trace(
        "pass_over_limit", (1, 1, 1, 1, 1), (True, True, True, True, True)
    )
    report = evaluate_closed_loop(over_limit, max_allowed_legal_pass_streak=4)
    assert not report.gate_pass
    assert report.failure_reasons == ("pass_collapse",)
    assert report.metrics.requested_pass == 5
    assert report.metrics.requested_pass_with_legal_nonpass == 5
    assert report.metrics.max_legal_pass_streak == 5


def test_model_error_and_executor_fallback_never_enter_clean_pass_metrics() -> None:
    error = BCV2ClosedLoopTrace(
        (
            BCV2ClosedLoopFrame(
                turn=0,
                legal_nonpass_actions=2,
                history_source=FeedbackSource.TEACHER,
                teacher_pass=False,
                model_error="synthetic_model_error",
            ),
        ),
        name="model_error",
    )
    error_report = evaluate_closed_loop(error)
    assert error_report.metrics.model_errors == 1
    assert error_report.metrics.requested_decisions == 0
    assert error_report.metrics.requested_pass == 0
    assert error_report.metrics.executed_frames == 0
    assert error_report.failure_reasons == ("model_error",)

    fallback = BCV2ClosedLoopTrace(
        (
            BCV2ClosedLoopFrame(
                turn=0,
                legal_nonpass_actions=2,
                history_source=FeedbackSource.TEACHER,
                teacher_pass=False,
                requested_pass=False,
                executed_pass=True,
                executor_fallback=True,
            ),
        ),
        name="executor_fallback",
    )
    fallback_report = evaluate_closed_loop(fallback)
    assert fallback_report.metrics.executor_fallbacks == 1
    assert fallback_report.metrics.requested_decisions == 1
    assert fallback_report.metrics.clean_requested_decisions == 0
    assert fallback_report.metrics.requested_pass == 0
    assert fallback_report.metrics.requested_nonpass == 0
    assert fallback_report.metrics.executed_frames == 1
    assert fallback_report.metrics.executed_moves == 0
    assert fallback_report.failure_reasons == ("executor_fallback",)


def test_comparison_rejects_different_observable_envelopes() -> None:
    left, right = synthetic_closed_loop_fixtures()
    changed = replace(
        right.frames[2], legal_nonpass_actions=right.frames[2].legal_nonpass_actions + 1
    )
    changed_trace = replace(right, frames=right.frames[:2] + (changed,) + right.frames[3:])
    with pytest.raises(ClosedLoopError, match="observable_envelope"):
        compare_closed_loop_traces(left, changed_trace)


def test_scheduled_sampling_is_counter_deterministic_and_turn_zero_is_teacher() -> None:
    schedule = BCV2ScheduledSamplingSchedule(
        warmup_steps=2,
        ramp_steps=4,
        max_model_probability=0.8,
        seed=17,
    )
    assert schedule.model_probability(0) == 0.0
    assert schedule.model_probability(1) == 0.0
    assert schedule.model_probability(2) == 0.0
    assert schedule.model_probability(4) == pytest.approx(0.4)
    assert schedule.model_probability(6) == pytest.approx(0.8)
    assert schedule.model_probability(100) == pytest.approx(0.8)
    assert schedule.source_for(100, 0) is FeedbackSource.TEACHER
    first = schedule.sources_for(6, 32)
    second = schedule.sources_for(6, 32)
    assert first == second
    assert first[0] is FeedbackSource.TEACHER
    assert any(source is FeedbackSource.MODEL for source in first[1:])
    assert schedule.sha256 == replace(schedule).sha256


def test_scheduled_sampling_parameters_are_strictly_validated() -> None:
    with pytest.raises(ClosedLoopError, match="max_model_probability"):
        BCV2ScheduledSamplingSchedule(max_model_probability=1.1)
    with pytest.raises(ClosedLoopError, match="warmup_steps"):
        BCV2ScheduledSamplingSchedule(warmup_steps=-1)
    with pytest.raises(ClosedLoopError, match="optimizer_step"):
        BCV2ScheduledSamplingSchedule().model_probability(-1)
    with pytest.raises(ClosedLoopError, match="frame_index"):
        BCV2ScheduledSamplingSchedule().source_for(0, -1)


def test_comparison_first_move_delta_distinguishes_never_moved_sides_by_metrics() -> None:
    # Invariant: first_move_turn_delta is None whenever either side has no
    # first executed non-pass move; the per-side reports still expose which
    # side actually moved, so a silent one-sided mismatch is detectable.
    def _trace(name: str, *, executed_pass: bool) -> BCV2ClosedLoopTrace:
        # teacher_pass is part of the shared observable envelope, so both
        # traces declare the same teacher label and differ only in what the
        # policy requested and executed.
        frames = tuple(
            BCV2ClosedLoopFrame(
                turn=turn,
                legal_nonpass_actions=1,
                history_source=FeedbackSource.TEACHER,
                teacher_pass=False,
                requested_pass=executed_pass,
                executed_pass=executed_pass,
            )
            for turn in range(2)
        )
        return BCV2ClosedLoopTrace(frames, name=name)

    both_moved = compare_closed_loop_traces(
        _trace("left", executed_pass=False),
        _trace("right", executed_pass=False),
    )
    assert both_moved.as_dict()["deltas"]["first_move_turn"] == 0

    both_passed = compare_closed_loop_traces(
        _trace("left", executed_pass=True),
        _trace("right", executed_pass=True),
    )
    assert both_passed.as_dict()["deltas"]["first_move_turn"] is None

    moved_left = _trace("left", executed_pass=False)
    passed_right = _trace("right", executed_pass=True)
    mixed = compare_closed_loop_traces(moved_left, passed_right)
    assert mixed.as_dict()["deltas"]["first_move_turn"] is None
    assert mixed.left.metrics.first_executed_move_turn == 0
    assert mixed.right.metrics.first_executed_move_turn is None
