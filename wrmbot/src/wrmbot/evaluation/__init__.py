"""Coverage-only evaluation helpers for experimental WrmBot generations."""

from .candidate_slices import (
    BCV2_CANDIDATE_EVALUATION_PROTOCOL,
    CandidateEvaluationError,
    CandidateEvaluationReport,
    EvaluationSample,
    EvaluationSlice,
    SliceMetrics,
    evaluate_candidate_slices,
    synthetic_candidate_slice_fixtures,
)

__all__ = [
    "BCV2_CANDIDATE_EVALUATION_PROTOCOL",
    "CandidateEvaluationError",
    "CandidateEvaluationReport",
    "EvaluationSample",
    "EvaluationSlice",
    "SliceMetrics",
    "evaluate_candidate_slices",
    "synthetic_candidate_slice_fixtures",
]
