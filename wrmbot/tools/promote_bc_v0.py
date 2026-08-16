"""Make a deterministic, read-only BC-v0 promotion decision."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Mapping

from wrmbot.dataset import DatasetLockError


REQUIRED_BOOTSTRAP_SAMPLES = 10_000
REQUIRED_BOOTSTRAP_SEED = 0
MAX_RELOAD_ABS_DIFF = 1e-6
MIN_VALUE_RELATIVE_IMPROVEMENT = 0.02


def _sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path, reason: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DatasetLockError(reason) from exc
    if not isinstance(value, dict):
        raise DatasetLockError(reason)
    return value


def _metric(
    evaluation: Mapping[str, Any], name: str
) -> tuple[float | None, tuple[float, float] | None]:
    try:
        value = evaluation["slices"]["replay_test"][
            "paired_cluster_bootstrap"
        ]["metrics"][name]
    except (KeyError, TypeError) as exc:
        raise DatasetLockError("missing_promotion_metric") from exc
    if not isinstance(value, Mapping):
        raise DatasetLockError("invalid_promotion_metric")
    point = value.get("point_estimate")
    interval = value.get("confidence_interval_95")
    if point is None and interval is None:
        return None, None
    if not isinstance(point, (int, float)) or not math.isfinite(float(point)):
        raise DatasetLockError("invalid_promotion_point_estimate")
    if (
        not isinstance(interval, list)
        or len(interval) != 2
        or any(
            not isinstance(item, (int, float)) or not math.isfinite(float(item))
            for item in interval
        )
    ):
        raise DatasetLockError("invalid_promotion_confidence_interval")
    lower, upper = float(interval[0]), float(interval[1])
    if lower > upper:
        raise DatasetLockError("invalid_promotion_confidence_interval")
    return float(point), (lower, upper)


def promotion_decision(
    evaluation: Mapping[str, Any], checkpoint_manifest: Mapping[str, Any]
) -> dict[str, Any]:
    if evaluation.get("schema") != 2:
        raise DatasetLockError("unsupported_evaluation_schema")
    bootstrap = evaluation.get("bootstrap")
    if not isinstance(bootstrap, Mapping):
        raise DatasetLockError("missing_evaluation_bootstrap")
    if (
        bootstrap.get("samples") != REQUIRED_BOOTSTRAP_SAMPLES
        or bootstrap.get("seed") != REQUIRED_BOOTSTRAP_SEED
        or bootstrap.get("cluster_unit") != "replay_id"
    ):
        raise DatasetLockError("nonformal_evaluation_bootstrap")
    if evaluation.get("checkpoint_sha256") != checkpoint_manifest.get(
        "checkpoint_sha256"
    ):
        raise DatasetLockError("promotion_checkpoint_mismatch")
    if evaluation.get("dataset_lock_sha256") != checkpoint_manifest.get(
        "dataset_lock_sha256"
    ):
        raise DatasetLockError("promotion_dataset_lock_mismatch")

    candidate_point, candidate_ci = _metric(
        evaluation, "candidate_top1_vs_role_frequency"
    )
    free_point, free_ci = _metric(
        evaluation, "free_action_accuracy_vs_role_frequency"
    )
    value_point, value_ci = _metric(
        evaluation, "value_mse_relative_improvement"
    )
    del candidate_point, free_point

    reasons: list[str] = []
    finite = checkpoint_manifest.get("finite_checks")
    if not isinstance(finite, Mapping):
        reasons.append("checkpoint_finite_checks_missing")
    else:
        for name in ("losses", "gradients", "parameters"):
            if finite.get(name) is not True:
                reasons.append(f"checkpoint_{name}_not_finite")
    reload_diff = checkpoint_manifest.get("reload_max_abs_diff")
    if (
        not isinstance(reload_diff, (int, float))
        or not math.isfinite(float(reload_diff))
        or float(reload_diff) > MAX_RELOAD_ABS_DIFF
    ):
        reasons.append("checkpoint_reload_difference_exceeds_threshold")
    if candidate_ci is None:
        reasons.append("candidate_top1_metric_unavailable")
    elif candidate_ci[0] <= 0:
        reasons.append("candidate_top1_ci_not_positive")
    if free_ci is None:
        reasons.append("free_action_accuracy_metric_unavailable")
    elif free_ci[0] <= 0:
        reasons.append("free_action_accuracy_ci_not_positive")
    if value_point is None or value_ci is None:
        reasons.append("value_mse_improvement_metric_unavailable")
    else:
        if value_point < MIN_VALUE_RELATIVE_IMPROVEMENT:
            reasons.append("value_mse_improvement_below_2_percent")
        if value_ci[0] <= 0:
            reasons.append("value_mse_improvement_ci_not_positive")

    return {
        "schema": 1,
        "model": "BC-v0",
        "decision": "promoted" if not reasons else "rejected",
        "promoted": not reasons,
        "reasons": reasons,
        "checkpoint_sha256": evaluation.get("checkpoint_sha256"),
        "dataset_lock_sha256": evaluation.get("dataset_lock_sha256"),
        "evaluator_fingerprint": evaluation.get("evaluator_fingerprint"),
        "replay_test_sample_keys_sha256": evaluation.get("slices", {})
        .get("replay_test", {})
        .get("evaluated_sample_keys_sha256"),
        "thresholds": {
            "bootstrap_samples": REQUIRED_BOOTSTRAP_SAMPLES,
            "bootstrap_seed": REQUIRED_BOOTSTRAP_SEED,
            "cluster_unit": "replay_id",
            "max_reload_abs_diff": MAX_RELOAD_ABS_DIFF,
            "candidate_top1_ci_lower_strictly_greater_than": 0.0,
            "free_action_accuracy_ci_lower_strictly_greater_than": 0.0,
            "minimum_value_mse_relative_improvement": (
                MIN_VALUE_RELATIVE_IMPROVEMENT
            ),
            "value_mse_improvement_ci_lower_strictly_greater_than": 0.0,
        },
    }


def run_promotion(evaluation_path: Path, checkpoint_dir: Path) -> dict[str, Any]:
    evaluation = _load_json(evaluation_path, "invalid_evaluation_report")
    manifest_path = checkpoint_dir / "checkpoint-manifest.json"
    manifest = _load_json(manifest_path, "invalid_checkpoint_manifest")
    checkpoint_name = manifest.get("checkpoint_filename", "bcv0.eqx")
    if not isinstance(checkpoint_name, str) or Path(checkpoint_name).name != checkpoint_name:
        raise DatasetLockError("invalid_checkpoint_filename")
    checkpoint = checkpoint_dir / checkpoint_name
    if manifest.get("checkpoint_sha256") != _sha(checkpoint):
        raise DatasetLockError("checkpoint_sha256_mismatch")
    result = promotion_decision(evaluation, manifest)
    result["evaluation_sha256"] = _sha(evaluation_path)
    result["checkpoint_manifest_sha256"] = _sha(manifest_path)
    return result


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("checkpoint_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        result = run_promotion(args.evaluation, args.checkpoint_dir)
        _write_json(args.output, result)
    except (DatasetLockError, OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
