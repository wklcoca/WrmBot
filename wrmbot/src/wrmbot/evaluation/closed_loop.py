"""Synthetic-only BC-v2 closed-loop stability contracts.

The first BC-v2 preparation tracks define protocol metadata (G0), causal
features (G1), auxiliary targets (G2), and candidate coverage.  This module
adds the smallest useful diagnostic for the failure mode observed in BC-v1:
the recurrent policy behaves differently when its own previous action is fed
back instead of the teacher action.

It deliberately consumes only already-materialized frame summaries.  It does
not open replays, labels, checkpoints, or holdouts, and it is not a trainer or
an online policy adapter.  A future training implementation must bind this
contract and its fingerprint before using scheduled sampling on real data.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
import json
from math import isfinite
from typing import Any, Iterable


BCV2_CLOSED_LOOP_PROTOCOL = "bcv2-closed-loop-stability-v1"
BCV2_CLOSED_LOOP_CONTRACT_VERSION = 1


class ClosedLoopError(ValueError):
    """Raised when a closed-loop trace or schedule is unsafe to interpret."""


class FeedbackSource(str, Enum):
    """Source of the previous action fed into the recurrent history."""

    TEACHER = "teacher"
    MODEL = "model"


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("ascii")


def bcv2_closed_loop_contract() -> dict[str, Any]:
    """Return the immutable, public description of this diagnostic contract."""

    return {
        "protocol": BCV2_CLOSED_LOOP_PROTOCOL,
        "version": BCV2_CLOSED_LOOP_CONTRACT_VERSION,
        "frame_order": "contiguous_turns_starting_at_zero",
        "causal_history": "previous_action_source_is_explicit_teacher_or_model",
        "metrics": {
            "requested_pass": "count_only_valid_nonfallback_model_requests",
            "executed_move": "count_actual_nonpass_executions",
            "model_error": "separate_counter_never_reclassified_as_pass",
            "executor_fallback": "separate_counter_never_reclassified_as_pass",
            "legal_pass_streak": "consecutive_valid_pass_requests_when_nonpass_is_legal",
        },
        "frame_invariants": {
            "turn_zero_history_source": "teacher_required",
            "error_with_execution": "executor_fallback_required",
        },
        "gate": {
            "default_max_legal_pass_streak": 8,
            "errors_and_fallbacks": "fail_closed",
        },
        "scheduled_sampling": {
            "probability": "teacher_warmup_then_linear_model_ramp",
            "draw": "sha256_counter_seed_optimizer_step_frame_index",
            "turn_zero": "teacher_source_required",
        },
        "boundary": "synthetic_only_no_real_generation_or_bc_v1_changes",
    }


BCV2_CLOSED_LOOP_CONTRACT_SHA256 = sha256(
    _canonical_bytes(bcv2_closed_loop_contract())
).hexdigest()


def _optional_bool(value: bool | None, name: str) -> None:
    if value is not None and type(value) is not bool:
        raise ClosedLoopError(f"{name}_must_be_bool_or_none")


def _is_sha256(value: str) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


@dataclass(frozen=True, slots=True)
class BCV2ClosedLoopFrame:
    """One already-materialized frame summary.

    ``teacher_pass`` is optional because an online diagnostic may not have a
    teacher label.  ``requested_pass`` and ``executed_pass`` are required for
    a normal frame and are absent only when ``model_error`` records that no
    policy decision was produced.  A fallback remains separately visible and
    is excluded from clean requested-PASS metrics.
    """

    turn: int
    legal_nonpass_actions: int
    history_source: FeedbackSource
    teacher_pass: bool | None = None
    requested_pass: bool | None = None
    executed_pass: bool | None = None
    model_error: str | None = None
    executor_fallback: bool = False

    def __post_init__(self) -> None:
        if type(self.turn) is not int or self.turn < 0:
            raise ClosedLoopError("invalid_closed_loop_turn")
        if type(self.legal_nonpass_actions) is not int or self.legal_nonpass_actions < 0:
            raise ClosedLoopError("invalid_legal_nonpass_action_count")
        if not isinstance(self.history_source, FeedbackSource):
            raise ClosedLoopError("invalid_history_source")
        _optional_bool(self.teacher_pass, "teacher_pass")
        _optional_bool(self.requested_pass, "requested_pass")
        _optional_bool(self.executed_pass, "executed_pass")
        if type(self.executor_fallback) is not bool:
            raise ClosedLoopError("invalid_executor_fallback")
        if self.model_error is not None:
            if not isinstance(self.model_error, str) or not self.model_error:
                raise ClosedLoopError("invalid_model_error")
            if self.requested_pass is not None:
                raise ClosedLoopError("error_has_requested_decision")
            if self.executed_pass is not None and not self.executor_fallback:
                raise ClosedLoopError("error_execution_without_fallback")
            # An error may leave execution absent, but if a fallback happened
            # the actual fallback result must still be recorded.
            if self.executor_fallback and self.executed_pass is None:
                raise ClosedLoopError("fallback_without_execution")
        else:
            if self.requested_pass is None:
                raise ClosedLoopError("missing_requested_decision")
            if self.executed_pass is None:
                raise ClosedLoopError("missing_executed_decision")

    def as_dict(self) -> dict[str, Any]:
        return {
            "turn": self.turn,
            "legal_nonpass_actions": self.legal_nonpass_actions,
            "history_source": self.history_source.value,
            "teacher_pass": self.teacher_pass,
            "requested_pass": self.requested_pass,
            "executed_pass": self.executed_pass,
            "model_error": self.model_error,
            "executor_fallback": self.executor_fallback,
        }


@dataclass(frozen=True, slots=True)
class BCV2ClosedLoopTrace:
    """A contiguous, immutable trace used by the diagnostic evaluator."""

    frames: tuple[BCV2ClosedLoopFrame, ...]
    name: str = "trace"
    protocol: str = BCV2_CLOSED_LOOP_PROTOCOL

    def __post_init__(self) -> None:
        if type(self.frames) is not tuple or not self.frames:
            raise ClosedLoopError("closed_loop_trace_must_be_nonempty_tuple")
        if not isinstance(self.name, str) or not self.name:
            raise ClosedLoopError("invalid_closed_loop_trace_name")
        if self.protocol != BCV2_CLOSED_LOOP_PROTOCOL:
            raise ClosedLoopError("closed_loop_protocol_mismatch")
        for index, frame in enumerate(self.frames):
            if not isinstance(frame, BCV2ClosedLoopFrame):
                raise ClosedLoopError("invalid_closed_loop_frame")
            if frame.turn != index:
                raise ClosedLoopError("closed_loop_turn_discontinuity")
        if self.frames[0].history_source is not FeedbackSource.TEACHER:
            raise ClosedLoopError("turn_zero_model_history_forbidden")

    @classmethod
    def from_frames(
        cls,
        frames: Iterable[BCV2ClosedLoopFrame],
        *,
        name: str = "trace",
    ) -> "BCV2ClosedLoopTrace":
        return cls(tuple(frames), name=name)

    def as_dict(self) -> dict[str, Any]:
        return {
            "protocol": self.protocol,
            "version": BCV2_CLOSED_LOOP_CONTRACT_VERSION,
            "contract_sha256": BCV2_CLOSED_LOOP_CONTRACT_SHA256,
            "name": self.name,
            "frames": [frame.as_dict() for frame in self.frames],
        }

    @property
    def sha256(self) -> str:
        return sha256(_canonical_bytes(self.as_dict())).hexdigest()


@dataclass(frozen=True, slots=True)
class BCV2ClosedLoopMetrics:
    """Auditable counters derived from one closed-loop trace."""

    trace_name: str
    trace_sha256: str
    frames: int
    legal_nonpass_frames: int
    teacher_action_frames: int
    teacher_pass_frames: int
    requested_decisions: int
    clean_requested_decisions: int
    requested_pass: int
    requested_pass_with_legal_nonpass: int
    requested_nonpass: int
    executed_frames: int
    executed_moves: int
    model_errors: int
    executor_fallbacks: int
    history_teacher_frames: int
    history_model_frames: int
    max_legal_pass_streak: int
    first_executed_move_turn: int | None

    def __post_init__(self) -> None:
        if not isinstance(self.trace_name, str) or not self.trace_name:
            raise ClosedLoopError("invalid_closed_loop_trace_name")
        if not _is_sha256(self.trace_sha256):
            raise ClosedLoopError("invalid_closed_loop_trace_sha256")
        count_fields = (
            "frames",
            "legal_nonpass_frames",
            "teacher_action_frames",
            "teacher_pass_frames",
            "requested_decisions",
            "clean_requested_decisions",
            "requested_pass",
            "requested_pass_with_legal_nonpass",
            "requested_nonpass",
            "executed_frames",
            "executed_moves",
            "model_errors",
            "executor_fallbacks",
            "history_teacher_frames",
            "history_model_frames",
            "max_legal_pass_streak",
        )
        if any(type(getattr(self, field)) is not int or getattr(self, field) < 0 for field in count_fields):
            raise ClosedLoopError("invalid_closed_loop_metric_count")
        if self.frames < 1:
            raise ClosedLoopError("closed_loop_metrics_must_be_nonempty")
        if self.clean_requested_decisions > self.requested_decisions:
            raise ClosedLoopError("clean_requests_exceed_requests")
        if self.requested_pass + self.requested_nonpass != self.clean_requested_decisions:
            raise ClosedLoopError("clean_request_count_mismatch")
        if self.requested_pass_with_legal_nonpass > self.requested_pass:
            raise ClosedLoopError("legal_pass_count_exceeds_pass_count")
        if self.teacher_pass_frames > self.teacher_action_frames:
            raise ClosedLoopError("teacher_pass_count_exceeds_labels")
        if self.executed_moves > self.executed_frames:
            raise ClosedLoopError("executed_moves_exceed_frames")
        if self.history_teacher_frames + self.history_model_frames != self.frames:
            raise ClosedLoopError("history_source_count_mismatch")
        if self.first_executed_move_turn is not None and (
            type(self.first_executed_move_turn) is not int
            or not 0 <= self.first_executed_move_turn < self.frames
        ):
            raise ClosedLoopError("invalid_first_executed_move_turn")

    def as_dict(self) -> dict[str, Any]:
        requested_denominator = self.clean_requested_decisions or 1
        # This is intentionally a separate denominator: errors/fallbacks can
        # occur on frames where no non-pass action was legal.
        legal_requested_denominator = (
            self.requested_pass_with_legal_nonpass + self.requested_nonpass
        ) or 1
        executed_denominator = self.executed_frames or 1
        return {
            "trace_name": self.trace_name,
            "trace_sha256": self.trace_sha256,
            "frames": self.frames,
            "legal_nonpass_frames": self.legal_nonpass_frames,
            "teacher_action_frames": self.teacher_action_frames,
            "teacher_pass_frames": self.teacher_pass_frames,
            "requested_decisions": self.requested_decisions,
            "clean_requested_decisions": self.clean_requested_decisions,
            "requested_pass": self.requested_pass,
            "requested_pass_rate": self.requested_pass / requested_denominator
            if self.clean_requested_decisions
            else None,
            "requested_pass_with_legal_nonpass": self.requested_pass_with_legal_nonpass,
            "legal_requested_pass_rate": self.requested_pass_with_legal_nonpass
            / legal_requested_denominator
            if self.requested_pass_with_legal_nonpass or self.requested_nonpass
            else None,
            "requested_nonpass": self.requested_nonpass,
            "executed_frames": self.executed_frames,
            "executed_moves": self.executed_moves,
            "executed_move_rate": self.executed_moves / executed_denominator
            if self.executed_frames
            else None,
            "model_errors": self.model_errors,
            "executor_fallbacks": self.executor_fallbacks,
            "history_teacher_frames": self.history_teacher_frames,
            "history_model_frames": self.history_model_frames,
            "max_legal_pass_streak": self.max_legal_pass_streak,
            "first_executed_move_turn": self.first_executed_move_turn,
        }


def _metrics(trace: BCV2ClosedLoopTrace) -> BCV2ClosedLoopMetrics:
    requested_decisions = 0
    requested_pass = 0
    requested_pass_with_legal_nonpass = 0
    requested_nonpass = 0
    executed_frames = 0
    executed_moves = 0
    model_errors = 0
    executor_fallbacks = 0
    legal_nonpass_frames = 0
    teacher_action_frames = 0
    teacher_pass_frames = 0
    history_teacher_frames = 0
    history_model_frames = 0
    first_executed_move_turn: int | None = None
    current_streak = 0
    max_streak = 0

    for frame in trace.frames:
        if frame.legal_nonpass_actions > 0:
            legal_nonpass_frames += 1
        if frame.teacher_pass is not None:
            teacher_action_frames += 1
            if frame.teacher_pass:
                teacher_pass_frames += 1
        if frame.history_source is FeedbackSource.TEACHER:
            history_teacher_frames += 1
        else:
            history_model_frames += 1
        if frame.model_error is not None:
            model_errors += 1
        else:
            requested_decisions += 1
        if frame.executor_fallback:
            executor_fallbacks += 1
        clean_request = frame.model_error is None and not frame.executor_fallback
        if clean_request and frame.requested_pass is True:
            requested_pass += 1
            if frame.legal_nonpass_actions > 0:
                requested_pass_with_legal_nonpass += 1
        elif clean_request and frame.requested_pass is False:
            requested_nonpass += 1
        if frame.executed_pass is not None:
            executed_frames += 1
            if not frame.executed_pass:
                executed_moves += 1
                if first_executed_move_turn is None:
                    first_executed_move_turn = frame.turn
        if clean_request and frame.requested_pass is True and frame.legal_nonpass_actions > 0:
            current_streak += 1
            max_streak = max(max_streak, current_streak)
        else:
            current_streak = 0

    return BCV2ClosedLoopMetrics(
        trace_name=trace.name,
        trace_sha256=trace.sha256,
        frames=len(trace.frames),
        legal_nonpass_frames=legal_nonpass_frames,
        teacher_action_frames=teacher_action_frames,
        teacher_pass_frames=teacher_pass_frames,
        requested_decisions=requested_decisions,
        clean_requested_decisions=(
            requested_pass + requested_nonpass
        ),
        requested_pass=requested_pass,
        requested_pass_with_legal_nonpass=requested_pass_with_legal_nonpass,
        requested_nonpass=requested_nonpass,
        executed_frames=executed_frames,
        executed_moves=executed_moves,
        model_errors=model_errors,
        executor_fallbacks=executor_fallbacks,
        history_teacher_frames=history_teacher_frames,
        history_model_frames=history_model_frames,
        max_legal_pass_streak=max_streak,
        first_executed_move_turn=first_executed_move_turn,
    )


@dataclass(frozen=True, slots=True)
class BCV2ClosedLoopReport:
    """A gate result that keeps diagnostics separate from the pass/fail bit."""

    metrics: BCV2ClosedLoopMetrics
    max_allowed_legal_pass_streak: int
    gate_pass: bool
    failure_reasons: tuple[str, ...]
    protocol: str = BCV2_CLOSED_LOOP_PROTOCOL

    def __post_init__(self) -> None:
        if not isinstance(self.metrics, BCV2ClosedLoopMetrics):
            raise ClosedLoopError("invalid_closed_loop_metrics")
        if type(self.max_allowed_legal_pass_streak) is not int or self.max_allowed_legal_pass_streak < 0:
            raise ClosedLoopError("invalid_max_legal_pass_streak")
        if type(self.gate_pass) is not bool:
            raise ClosedLoopError("invalid_closed_loop_gate_result")
        if type(self.failure_reasons) is not tuple or any(
            not isinstance(reason, str) or not reason for reason in self.failure_reasons
        ):
            raise ClosedLoopError("invalid_closed_loop_failure_reasons")
        if self.gate_pass != (not self.failure_reasons):
            raise ClosedLoopError("closed_loop_gate_reason_mismatch")
        if self.protocol != BCV2_CLOSED_LOOP_PROTOCOL:
            raise ClosedLoopError("closed_loop_protocol_mismatch")

    def as_dict(self) -> dict[str, Any]:
        return {
            "protocol": self.protocol,
            "version": BCV2_CLOSED_LOOP_CONTRACT_VERSION,
            "contract_sha256": BCV2_CLOSED_LOOP_CONTRACT_SHA256,
            "metrics": self.metrics.as_dict(),
            "gate": {
                "pass": self.gate_pass,
                "max_allowed_legal_pass_streak": self.max_allowed_legal_pass_streak,
                "failure_reasons": list(self.failure_reasons),
            },
            "safety": {
                "model_errors_separate": True,
                "executor_fallbacks_separate": True,
                "real_assets_opened": False,
                "holdout_open_attempts": 0,
            },
        }

    @property
    def sha256(self) -> str:
        return sha256(_canonical_bytes(self.as_dict())).hexdigest()


def evaluate_closed_loop(
    trace: BCV2ClosedLoopTrace,
    *,
    max_allowed_legal_pass_streak: int = 8,
) -> BCV2ClosedLoopReport:
    """Evaluate one trace without opening any external asset."""

    if not isinstance(trace, BCV2ClosedLoopTrace):
        raise ClosedLoopError("invalid_closed_loop_trace")
    if type(max_allowed_legal_pass_streak) is not int or max_allowed_legal_pass_streak < 0:
        raise ClosedLoopError("invalid_max_legal_pass_streak")
    metrics = _metrics(trace)
    reasons: list[str] = []
    if metrics.model_errors:
        reasons.append("model_error")
    if metrics.executor_fallbacks:
        reasons.append("executor_fallback")
    if metrics.max_legal_pass_streak > max_allowed_legal_pass_streak:
        reasons.append("pass_collapse")
    return BCV2ClosedLoopReport(
        metrics=metrics,
        max_allowed_legal_pass_streak=max_allowed_legal_pass_streak,
        gate_pass=not reasons,
        failure_reasons=tuple(reasons),
    )


def require_closed_loop_gate(
    trace: BCV2ClosedLoopTrace,
    *,
    max_allowed_legal_pass_streak: int = 8,
) -> BCV2ClosedLoopReport:
    """Return a passing report or fail closed with a stable reason."""

    report = evaluate_closed_loop(
        trace,
        max_allowed_legal_pass_streak=max_allowed_legal_pass_streak,
    )
    if not report.gate_pass:
        raise ClosedLoopError(
            "closed_loop_gate_failed:" + ",".join(report.failure_reasons)
        )
    return report


@dataclass(frozen=True, slots=True)
class BCV2ClosedLoopComparison:
    """Comparison of two traces over the same causal observable envelope."""

    left: BCV2ClosedLoopReport
    right: BCV2ClosedLoopReport
    frame_count: int
    requested_pass_delta: int
    executed_move_delta: int
    max_legal_pass_streak_delta: int
    first_move_turn_delta: int | None
    protocol: str = BCV2_CLOSED_LOOP_PROTOCOL

    def __post_init__(self) -> None:
        if not isinstance(self.left, BCV2ClosedLoopReport) or not isinstance(
            self.right, BCV2ClosedLoopReport
        ):
            raise ClosedLoopError("invalid_closed_loop_comparison_report")
        if type(self.frame_count) is not int or self.frame_count < 1:
            raise ClosedLoopError("invalid_comparison_frame_count")
        if (
            self.frame_count != self.left.metrics.frames
            or self.frame_count != self.right.metrics.frames
        ):
            raise ClosedLoopError("comparison_metric_frame_count_mismatch")
        for value in (
            self.requested_pass_delta,
            self.executed_move_delta,
            self.max_legal_pass_streak_delta,
        ):
            if type(value) is not int:
                raise ClosedLoopError("invalid_comparison_delta")
        if self.first_move_turn_delta is not None and type(self.first_move_turn_delta) is not int:
            raise ClosedLoopError("invalid_first_move_delta")
        if self.protocol != BCV2_CLOSED_LOOP_PROTOCOL:
            raise ClosedLoopError("closed_loop_protocol_mismatch")

    def as_dict(self) -> dict[str, Any]:
        return {
            "protocol": self.protocol,
            "version": BCV2_CLOSED_LOOP_CONTRACT_VERSION,
            "contract_sha256": BCV2_CLOSED_LOOP_CONTRACT_SHA256,
            "frame_count": self.frame_count,
            "left": self.left.as_dict(),
            "right": self.right.as_dict(),
            "deltas": {
                "requested_pass": self.requested_pass_delta,
                "executed_moves": self.executed_move_delta,
                "max_legal_pass_streak": self.max_legal_pass_streak_delta,
                "first_move_turn": self.first_move_turn_delta,
            },
        }

    @property
    def sha256(self) -> str:
        return sha256(_canonical_bytes(self.as_dict())).hexdigest()


def _first_move_delta(left: int | None, right: int | None) -> int | None:
    # A side that never executed a non-pass move has no first-move turn, so
    # the delta is undefined rather than zero.  The per-side metrics in the
    # returned reports expose which side moved.
    if left is None or right is None:
        return None
    return right - left


def compare_closed_loop_traces(
    left: BCV2ClosedLoopTrace,
    right: BCV2ClosedLoopTrace,
    *,
    max_allowed_legal_pass_streak: int = 8,
) -> BCV2ClosedLoopComparison:
    """Compare teacher-forced/self-feedback traces with identical envelopes."""

    if not isinstance(left, BCV2ClosedLoopTrace) or not isinstance(
        right, BCV2ClosedLoopTrace
    ):
        raise ClosedLoopError("invalid_closed_loop_comparison_trace")
    if len(left.frames) != len(right.frames):
        raise ClosedLoopError("comparison_frame_count_mismatch")
    for left_frame, right_frame in zip(left.frames, right.frames):
        if (
            left_frame.turn != right_frame.turn
            or left_frame.legal_nonpass_actions != right_frame.legal_nonpass_actions
            or left_frame.teacher_pass != right_frame.teacher_pass
        ):
            raise ClosedLoopError("comparison_observable_envelope_mismatch")
    left_report = evaluate_closed_loop(
        left,
        max_allowed_legal_pass_streak=max_allowed_legal_pass_streak,
    )
    right_report = evaluate_closed_loop(
        right,
        max_allowed_legal_pass_streak=max_allowed_legal_pass_streak,
    )
    return BCV2ClosedLoopComparison(
        left=left_report,
        right=right_report,
        frame_count=len(left.frames),
        requested_pass_delta=right_report.metrics.requested_pass
        - left_report.metrics.requested_pass,
        executed_move_delta=right_report.metrics.executed_moves
        - left_report.metrics.executed_moves,
        max_legal_pass_streak_delta=right_report.metrics.max_legal_pass_streak
        - left_report.metrics.max_legal_pass_streak,
        first_move_turn_delta=_first_move_delta(
            left_report.metrics.first_executed_move_turn,
            right_report.metrics.first_executed_move_turn,
        ),
    )


@dataclass(frozen=True, slots=True)
class BCV2ScheduledSamplingSchedule:
    """Deterministic teacher-to-model history-source schedule.

    ``warmup_steps`` use teacher history.  The model-history probability then
    ramps linearly to ``max_model_probability`` over ``ramp_steps`` optimizer
    steps.  Counter-based SHA-256 draws avoid process-global RNG state and
    make a future distributed implementation auditable.
    """

    warmup_steps: int = 0
    ramp_steps: int = 0
    max_model_probability: float = 0.0
    seed: int = 0
    protocol: str = BCV2_CLOSED_LOOP_PROTOCOL

    def __post_init__(self) -> None:
        for name in ("warmup_steps", "ramp_steps", "seed"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ClosedLoopError(f"invalid_schedule_{name}")
        if (
            type(self.max_model_probability) not in (int, float)
            or not isfinite(float(self.max_model_probability))
            or not 0.0 <= float(self.max_model_probability) <= 1.0
        ):
            raise ClosedLoopError("invalid_max_model_probability")
        if self.protocol != BCV2_CLOSED_LOOP_PROTOCOL:
            raise ClosedLoopError("closed_loop_protocol_mismatch")

    def model_probability(self, optimizer_step: int) -> float:
        if type(optimizer_step) is not int or optimizer_step < 0:
            raise ClosedLoopError("invalid_optimizer_step")
        if optimizer_step < self.warmup_steps:
            return 0.0
        if self.ramp_steps == 0:
            return float(self.max_model_probability)
        progress = min(
            1.0,
            max(0.0, float(optimizer_step - self.warmup_steps) / self.ramp_steps),
        )
        return float(self.max_model_probability) * progress

    def source_for(self, optimizer_step: int, frame_index: int) -> FeedbackSource:
        if type(frame_index) is not int or frame_index < 0:
            raise ClosedLoopError("invalid_frame_index")
        # There is no previous action at turn 0.  Keep this source explicit so
        # a caller cannot accidentally feed an uninitialised model action.
        if frame_index == 0:
            return FeedbackSource.TEACHER
        probability = self.model_probability(optimizer_step)
        token = _canonical_bytes(
            {
                "protocol": self.protocol,
                "seed": self.seed,
                "optimizer_step": optimizer_step,
                "frame_index": frame_index,
            }
        )
        unit = int.from_bytes(sha256(token).digest()[:8], "big") / float(1 << 64)
        return (
            FeedbackSource.MODEL
            if unit < probability
            else FeedbackSource.TEACHER
        )

    def sources_for(self, optimizer_step: int, frame_count: int) -> tuple[FeedbackSource, ...]:
        if type(frame_count) is not int or frame_count < 1:
            raise ClosedLoopError("invalid_frame_count")
        return tuple(
            self.source_for(optimizer_step, frame_index)
            for frame_index in range(frame_count)
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "protocol": self.protocol,
            "version": BCV2_CLOSED_LOOP_CONTRACT_VERSION,
            "contract_sha256": BCV2_CLOSED_LOOP_CONTRACT_SHA256,
            "warmup_steps": self.warmup_steps,
            "ramp_steps": self.ramp_steps,
            "max_model_probability": float(self.max_model_probability),
            "seed": self.seed,
        }

    @property
    def sha256(self) -> str:
        return sha256(_canonical_bytes(self.as_dict())).hexdigest()


def synthetic_closed_loop_fixtures() -> tuple[
    BCV2ClosedLoopTrace, BCV2ClosedLoopTrace
]:
    """Return teacher-forced and self-feedback traces with one shared envelope."""

    envelope = (
        (0, 0, True),
        (1, 2, True),
        (2, 2, False),
        (3, 2, False),
        (4, 2, False),
        (5, 2, False),
    )
    teacher_frames = tuple(
        BCV2ClosedLoopFrame(
            turn=turn,
            legal_nonpass_actions=legal,
            history_source=FeedbackSource.TEACHER,
            teacher_pass=teacher_pass,
            requested_pass=teacher_pass,
            executed_pass=teacher_pass,
        )
        for turn, legal, teacher_pass in envelope
    )
    self_requests = (True, True, True, True, True, True)
    self_frames = tuple(
        BCV2ClosedLoopFrame(
            turn=turn,
            legal_nonpass_actions=legal,
            # Turn zero has no prior model action; later frames exercise the
            # self-feedback path explicitly.
            history_source=(
                FeedbackSource.TEACHER
                if turn == 0
                else FeedbackSource.MODEL
            ),
            teacher_pass=teacher_pass,
            requested_pass=requested_pass,
            executed_pass=requested_pass,
        )
        for (turn, legal, teacher_pass), requested_pass in zip(
            envelope, self_requests
        )
    )
    return (
        BCV2ClosedLoopTrace(teacher_frames, name="teacher_forced"),
        BCV2ClosedLoopTrace(self_frames, name="self_feedback"),
    )


__all__ = [
    "BCV2_CLOSED_LOOP_CONTRACT_SHA256",
    "BCV2_CLOSED_LOOP_CONTRACT_VERSION",
    "BCV2_CLOSED_LOOP_PROTOCOL",
    "BCV2ClosedLoopComparison",
    "BCV2ClosedLoopFrame",
    "BCV2ClosedLoopMetrics",
    "BCV2ClosedLoopReport",
    "BCV2ClosedLoopTrace",
    "BCV2ScheduledSamplingSchedule",
    "ClosedLoopError",
    "FeedbackSource",
    "bcv2_closed_loop_contract",
    "compare_closed_loop_traces",
    "evaluate_closed_loop",
    "require_closed_loop_gate",
    "synthetic_closed_loop_fixtures",
]
