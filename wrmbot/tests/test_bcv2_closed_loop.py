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
        history_source=FeedbackSource.MODEL,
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
