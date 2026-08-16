"""Evaluate a BC-v0 checkpoint on the locked, mutually exclusive slices."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp

from wrmbot.dataset import (
    REPLAY_TRAIN,
    DatasetLockError,
    iter_locked_teacher_examples,
    load_dataset_lock,
)
from wrmbot.ml import BCBatch, BCV0Model, collate_examples, load_checkpoint
from wrmbot.ml import TensorizationError, tensorize_record


EVAL_SLICES = ("replay_test", "player_holdout", "version_holdout_v19")
FIXED_PRIORITY = (
    "defend_general",
    "intercept",
    "capture_city",
    "expand",
    "gather",
    "pass",
)
TYPE_RANK = {name: index for index, name in enumerate((*FIXED_PRIORITY, "free_action"))}


@eqx.filter_jit
def _inference_step(model: BCV0Model, *arrays: object) -> tuple[object, ...]:
    batch = BCBatch(*arrays)
    logits, action_logits, values = model(batch)
    masked = jnp.where(batch.candidate_mask > 0, logits, -1e9)
    chosen = jnp.argmax(masked, axis=-1)
    positive = jnp.take_along_axis(
        batch.positive_mask, chosen[:, None], axis=1
    ).squeeze(1)
    legal_action_logits = jnp.where(
        batch.action_mask > 0, action_logits, -1e9
    )
    action_pred = jnp.argmax(
        legal_action_logits.reshape(legal_action_logits.shape[0], -1),
        axis=-1,
    )
    slots = jnp.sum(batch.candidate_mask, axis=-1)
    return chosen, action_pred, positive, values, slots


def _sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _fingerprint(root: Path) -> str:
    paths = (
        root / "tools" / "evaluate_bc_v0.py",
        root / "src" / "wrmbot" / "ml" / "bc.py",
        root / "src" / "wrmbot" / "ml" / "bcv0.py",
        root / "src" / "wrmbot" / "ml" / "data.py",
        root / "src" / "wrmbot" / "dataset.py",
    )
    return sha256("\n".join(_sha(path) for path in paths).encode()).hexdigest()


def _target_type(record: dict[str, Any]) -> str:
    if record.get("free_action_target") is True:
        return "free_action"
    by_id = {
        candidate["id"]: candidate["type"]
        for candidate in record.get("candidates", [])
        if isinstance(candidate, dict)
        and isinstance(candidate.get("id"), str)
        and isinstance(candidate.get("type"), str)
    }
    matches = record.get("matched_candidate_ids", [])
    for match in matches:
        if match in by_id:
            return by_id[match]
    return "pass"


def _action_key(record: dict[str, Any]) -> tuple[int, int, int, int, int]:
    action = record.get("teacher_action")
    if not isinstance(action, list) or len(action) != 5:
        raise DatasetLockError("invalid_teacher_action")
    return tuple(int(value) for value in action)  # type: ignore[return-value]


def _training_baselines(
    labels: Path, lock: Any
) -> tuple[dict[str, dict[str, Counter]], float]:
    by_role: dict[str, dict[str, Counter]] = defaultdict(
        lambda: {"types": Counter(), "actions": Counter()}
    )
    global_stats = {"types": Counter(), "actions": Counter()}
    value_sum = 0.0
    frame_count = 0
    for record, assignment in iter_locked_teacher_examples(
        labels, lock, evaluation_slice=REPLAY_TRAIN
    ):
        role = assignment.teacher_role
        target_type = _target_type(record)
        action = _action_key(record)
        by_role[role]["types"][target_type] += 1
        global_stats["types"][target_type] += 1
        if target_type == "free_action":
            by_role[role]["actions"][action] += 1
            global_stats["actions"][action] += 1
        outcome = record.get("outcome")
        if type(outcome) is not int or outcome not in (0, 1):
            raise DatasetLockError("invalid_label_outcome")
        value_sum += float(outcome * 2 - 1)
        frame_count += 1
    if not frame_count:
        raise DatasetLockError("empty_training_slice")
    by_role["__global__"] = global_stats
    return by_role, value_sum / frame_count


def _fixed_index(candidates: list[dict[str, Any]]) -> int:
    for plan_type in FIXED_PRIORITY:
        for index, candidate in enumerate(candidates):
            if candidate.get("type") == plan_type:
                return index
    return 0


def _frequency_index(
    candidates: list[dict[str, Any]], stats: dict[str, Counter]
) -> int:
    available = {
        str(candidate.get("type")): index
        for index, candidate in enumerate(candidates)
    }
    if not available:
        raise DatasetLockError("empty_candidate_list")
    plan_type = min(
        available,
        key=lambda name: (
            -stats["types"].get(name, 0),
            TYPE_RANK.get(name, len(TYPE_RANK)),
            available[name],
        ),
    )
    return available[plan_type]


def _frequency_action(
    record: dict[str, Any], stats: dict[str, Counter]
) -> tuple[int, int, int, int, int]:
    legal = {
        tuple(int(value) for value in action)
        for action in record.get("observable_actions", [])
    }
    if not legal:
        raise DatasetLockError("empty_observable_action_mask")
    candidates = [action for action in stats["actions"] if action in legal]
    if candidates:
        return min(candidates, key=lambda action: (-stats["actions"][action], action))
    return min(legal)


class _Metrics:
    def __init__(self, value_constant: float) -> None:
        self.frames = 0
        self.perspectives: set[tuple[str, int, str]] = set()
        self.candidate_hits = 0
        self.sentinel_hits = 0
        self.free_frames = 0
        self.free_action_hits = 0
        self.value_squared_error = 0.0
        self.value_constant_squared_error = 0.0
        self.value_constant = value_constant
        self.candidate_slots = 0.0
        self.rule_frames = 0
        self.fixed_candidate_hits = 0
        self.fixed_sentinel_hits = 0
        self.frequency_candidate_hits = 0
        self.frequency_sentinel_hits = 0
        self.frequency_action_hits = 0
        self.clusters: dict[str, Counter[str]] = defaultdict(Counter)

    def add(
        self,
        record: dict[str, Any],
        assignment: Any,
        batch: Any,
        index: int,
        model_stats: tuple[Any, ...],
        stats: dict[str, Counter],
    ) -> None:
        chosen_values, action_predictions, positive_values, value_values, slots = model_stats
        chosen = int(chosen_values[index])
        candidates = record.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise DatasetLockError("empty_candidate_list")
        if chosen >= len(candidates):
            raise DatasetLockError("model_selected_masked_candidate")
        selected_type = candidates[chosen].get("type")
        free_target = record.get("free_action_target") is True
        positive = bool(positive_values[index])
        self.frames += 1
        self.perspectives.add(assignment.key)
        self.candidate_hits += int(positive)
        self.sentinel_hits += int((selected_type == "free_action") == free_target)
        self.free_frames += int(free_target)
        if free_target:
            action_pred = int(action_predictions[index])
            action_target = int(jnp.argmax(batch.action_target[index].reshape(-1)))
            self.free_action_hits += int(action_pred == action_target)
        self.value_squared_error += float(
            (value_values[index] - batch.value_target[index]) ** 2
        )
        self.value_constant_squared_error += float(
            (self.value_constant - batch.value_target[index]) ** 2
        )
        self.candidate_slots += float(slots[index])
        self.rule_frames += int(not free_target)

        fixed = _fixed_index(candidates)
        self.fixed_candidate_hits += int(
            bool(batch.positive_mask[index, fixed])
        )
        self.fixed_sentinel_hits += int(
            (candidates[fixed].get("type") == "free_action") == free_target
        )
        frequency = _frequency_index(candidates, stats)
        self.frequency_candidate_hits += int(
            bool(batch.positive_mask[index, frequency])
        )
        self.frequency_sentinel_hits += int(
            (candidates[frequency].get("type") == "free_action") == free_target
        )
        cluster = self.clusters[assignment.replay_id]
        cluster["frames"] += 1
        cluster["candidate_model"] += int(positive)
        cluster["candidate_fixed"] += int(bool(batch.positive_mask[index, fixed]))
        cluster["candidate_frequency"] += int(
            bool(batch.positive_mask[index, frequency])
        )
        cluster["sentinel_model"] += int(
            (selected_type == "free_action") == free_target
        )
        cluster["sentinel_fixed"] += int(
            (candidates[fixed].get("type") == "free_action") == free_target
        )
        cluster["sentinel_frequency"] += int(
            (candidates[frequency].get("type") == "free_action") == free_target
        )
        cluster["value_model_squared_error"] += float(
            (value_values[index] - batch.value_target[index]) ** 2
        )
        cluster["value_constant_squared_error"] += float(
            (self.value_constant - batch.value_target[index]) ** 2
        )
        if free_target:
            frequency_action_hit = int(
                _frequency_action(record, stats) == _action_key(record)
            )
            model_action_hit = int(action_pred == action_target)
            self.frequency_action_hits += frequency_action_hit
            cluster["free_frames"] += 1
            cluster["free_action_model"] += model_action_hit
            cluster["free_action_frequency"] += frequency_action_hit

    def finish(self) -> dict[str, Any]:
        if not self.frames:
            return {"frames": 0, "perspectives": 0}
        divisor = float(self.frames)
        return {
            "frames": self.frames,
            "perspectives": len(self.perspectives),
            "candidate_top1": self.candidate_hits / divisor,
            "free_action_sentinel_accuracy": self.sentinel_hits / divisor,
            "free_action_frames": self.free_frames,
            "free_action_accuracy": (
                self.free_action_hits / self.free_frames
                if self.free_frames else None
            ),
            "value_mse": self.value_squared_error / divisor,
            "value_constant_mse": self.value_constant_squared_error / divisor,
            "candidate_coverage": self.rule_frames / divisor,
            "effective_candidate_slots": self.candidate_slots / divisor,
            "baselines": {
                "fixed_rule": {
                    "candidate_top1": self.fixed_candidate_hits / divisor,
                    "free_action_sentinel_accuracy": self.fixed_sentinel_hits / divisor,
                },
                "role_frequency": {
                    "candidate_top1": self.frequency_candidate_hits / divisor,
                    "free_action_sentinel_accuracy": self.frequency_sentinel_hits / divisor,
                    "free_action_accuracy": (
                        self.frequency_action_hits / self.free_frames
                        if self.free_frames else None
                    ),
                },
            },
        }


def _metric_delta(
    totals: Counter[str], numerator: str, baseline: str, denominator: str
) -> float | None:
    count = totals[denominator]
    if count <= 0:
        return None
    return (totals[numerator] - totals[baseline]) / count


def _value_relative_improvement(totals: Counter[str]) -> float | None:
    baseline = totals["value_constant_squared_error"]
    if baseline <= 0:
        return None
    return (baseline - totals["value_model_squared_error"]) / baseline


def _percentile(sorted_values: list[float], fraction: float) -> float:
    if not sorted_values:
        raise ValueError("empty_bootstrap_values")
    position = (len(sorted_values) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def _paired_cluster_bootstrap(
    clusters: dict[str, Counter[str]], *, samples: int, seed: int
) -> dict[str, Any]:
    if type(samples) is not int or samples < 1:
        raise ValueError("invalid_bootstrap_samples")
    if type(seed) is not int or seed < 0:
        raise ValueError("invalid_bootstrap_seed")
    ordered = [clusters[key] for key in sorted(clusters)]
    metrics = {
        "candidate_top1_vs_role_frequency": (
            lambda value: _metric_delta(
                value, "candidate_model", "candidate_frequency", "frames"
            )
        ),
        "candidate_top1_vs_fixed_rule": (
            lambda value: _metric_delta(
                value, "candidate_model", "candidate_fixed", "frames"
            )
        ),
        "free_action_sentinel_vs_role_frequency": (
            lambda value: _metric_delta(
                value, "sentinel_model", "sentinel_frequency", "frames"
            )
        ),
        "free_action_sentinel_vs_fixed_rule": (
            lambda value: _metric_delta(
                value, "sentinel_model", "sentinel_fixed", "frames"
            )
        ),
        "free_action_accuracy_vs_role_frequency": (
            lambda value: _metric_delta(
                value, "free_action_model", "free_action_frequency", "free_frames"
            )
        ),
        "value_mse_relative_improvement": _value_relative_improvement,
    }
    totals: Counter[str] = Counter()
    for cluster in ordered:
        totals.update(cluster)
    result: dict[str, Any] = {
        "seed": seed,
        "samples": samples,
        "cluster_unit": "replay_id",
        "clusters": len(ordered),
        "metrics": {},
    }
    if not ordered:
        for name in metrics:
            result["metrics"][name] = {
                "point_estimate": None,
                "confidence_interval_95": None,
            }
        return result
    rng = random.Random(seed)
    draws: dict[str, list[float]] = {name: [] for name in metrics}
    for _ in range(samples):
        sampled: Counter[str] = Counter()
        for _cluster in ordered:
            sampled.update(ordered[rng.randrange(len(ordered))])
        for name, calculate in metrics.items():
            value = calculate(sampled)
            if value is not None:
                draws[name].append(value)
    for name, calculate in metrics.items():
        point = calculate(totals)
        values = sorted(draws[name])
        result["metrics"][name] = {
            "point_estimate": point,
            "confidence_interval_95": (
                [_percentile(values, 0.025), _percentile(values, 0.975)]
                if point is not None and values else None
            ),
        }
    return result


def _round(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 12)
    if isinstance(value, dict):
        return {key: _round(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_round(item) for item in value]
    return value


def run_evaluation(
    labels: Path,
    dataset_lock: Path,
    checkpoint_dir: Path,
    *,
    batch_size: int = 512,
    bootstrap_samples: int = 10_000,
    bootstrap_seed: int = 0,
) -> dict[str, Any]:
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("invalid_batch_size")
    if type(bootstrap_samples) is not int or bootstrap_samples < 1:
        raise ValueError("invalid_bootstrap_samples")
    if type(bootstrap_seed) is not int or bootstrap_seed < 0:
        raise ValueError("invalid_bootstrap_seed")
    lock = load_dataset_lock(dataset_lock)
    checkpoint_manifest_path = checkpoint_dir / "checkpoint-manifest.json"
    try:
        checkpoint_manifest = json.loads(
            checkpoint_manifest_path.read_text(encoding="utf-8")
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DatasetLockError("missing_checkpoint_manifest") from exc
    lock_sha = _sha(dataset_lock)
    if checkpoint_manifest.get("dataset_lock_sha256") != lock_sha:
        raise DatasetLockError("checkpoint_dataset_lock_mismatch")
    checkpoint_name = checkpoint_manifest.get("checkpoint_filename", "bcv0.eqx")
    if not isinstance(checkpoint_name, str) or Path(checkpoint_name).name != checkpoint_name:
        raise DatasetLockError("invalid_checkpoint_filename")
    checkpoint = checkpoint_dir / checkpoint_name
    checkpoint_sha = _sha(checkpoint)
    if checkpoint_manifest.get("checkpoint_sha256") != checkpoint_sha:
        raise DatasetLockError("checkpoint_sha256_mismatch")
    hidden = checkpoint_manifest.get("hidden")
    seed = checkpoint_manifest.get("seed")
    if type(hidden) is not int or hidden < 8 or type(seed) is not int or seed < 0:
        raise DatasetLockError("invalid_checkpoint_model_config")
    model = load_checkpoint(
        BCV0Model(hidden=hidden, key=jax.random.PRNGKey(seed)), checkpoint
    )
    baseline_stats, value_mean = _training_baselines(labels, lock)
    root = Path(__file__).resolve().parents[1]
    result: dict[str, Any] = {
        "schema": 2,
        "model": "BC-v0",
        "checkpoint_sha256": checkpoint_sha,
        "dataset_lock_sha256": lock_sha,
        "evaluator_fingerprint": _fingerprint(root),
        "batch_size": batch_size,
        "bootstrap": {
            "samples": bootstrap_samples,
            "seed": bootstrap_seed,
            "cluster_unit": "replay_id",
        },
        "value_constant": value_mean,
        "slices": {},
    }
    for evaluation_slice in EVAL_SLICES:
        total = _Metrics(value_mean)
        by_role: dict[str, _Metrics] = {}
        sample_digest = sha256()
        evaluated_digest = sha256()
        excluded_digest = sha256()
        source_frames = 0
        excluded_reasons: Counter[str] = Counter()
        batch_records: list[dict[str, Any]] = []
        batch_assignments: list[Any] = []

        def consume(records: list[dict[str, Any]], assignments: list[Any]) -> None:
            if not records:
                return
            batch = collate_examples(records)
            model_stats = _inference_step(
                model,
                *(getattr(batch, field) for field in BCBatch.__dataclass_fields__),
            )
            for index, (record, assignment) in enumerate(
                zip(records, assignments)
            ):
                total.add(
                    record, assignment, batch, index, model_stats,
                    baseline_stats.get(assignment.teacher_role, baseline_stats["__global__"]),
                )
                role_metrics = by_role.setdefault(
                    assignment.teacher_role, _Metrics(value_mean)
                )
                role_metrics.add(
                    record, assignment, batch, index, model_stats,
                    baseline_stats.get(assignment.teacher_role, baseline_stats["__global__"]),
                )
        for record, assignment in iter_locked_teacher_examples(
            labels, lock, evaluation_slice=evaluation_slice
        ):
            source_frames += 1
            sample_digest.update(
                json.dumps(
                    [record["replay_id"], record["teacher_player_id"], record["teacher_role"], record["turn"], record["player"]],
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode("utf-8") + b"\n"
            )
            batch_records.append(record)
            batch_assignments.append(assignment)
            if len(batch_records) >= batch_size:
                try:
                    consume(batch_records, batch_assignments)
                except TensorizationError:
                    valid_records: list[dict[str, Any]] = []
                    valid_assignments: list[Any] = []
                    for candidate_record, candidate_assignment in zip(
                        batch_records, batch_assignments
                    ):
                        try:
                            tensorize_record(candidate_record)
                        except TensorizationError as exc:
                            reason = str(exc)
                            excluded_reasons[reason] += 1
                            excluded_key = [
                                candidate_record["replay_id"],
                                candidate_record["teacher_player_id"],
                                candidate_record["teacher_role"],
                                candidate_record["turn"],
                                candidate_record["player"],
                            ]
                            excluded_digest.update(
                                json.dumps(
                                    excluded_key,
                                    ensure_ascii=False,
                                    separators=(",", ":"),
                                ).encode("utf-8") + b"\n"
                            )
                        else:
                            valid_records.append(candidate_record)
                            valid_assignments.append(candidate_assignment)
                    if valid_records:
                        consume(valid_records, valid_assignments)
                        for candidate_record in valid_records:
                            evaluated_digest.update(
                                json.dumps(
                                    [candidate_record["replay_id"], candidate_record["teacher_player_id"], candidate_record["teacher_role"], candidate_record["turn"], candidate_record["player"]],
                                    ensure_ascii=False,
                                    separators=(",", ":"),
                                ).encode("utf-8") + b"\n"
                            )
                else:
                    for candidate_record in batch_records:
                        evaluated_digest.update(
                            json.dumps(
                                [candidate_record["replay_id"], candidate_record["teacher_player_id"], candidate_record["teacher_role"], candidate_record["turn"], candidate_record["player"]],
                                ensure_ascii=False,
                                separators=(",", ":"),
                            ).encode("utf-8") + b"\n"
                        )
                batch_records.clear()
                batch_assignments.clear()
        if batch_records:
            try:
                consume(batch_records, batch_assignments)
            except TensorizationError:
                valid_records = []
                valid_assignments = []
                for candidate_record, candidate_assignment in zip(
                    batch_records, batch_assignments
                ):
                    try:
                        tensorize_record(candidate_record)
                    except TensorizationError as exc:
                        reason = str(exc)
                        excluded_reasons[reason] += 1
                        excluded_key = [
                            candidate_record["replay_id"],
                            candidate_record["teacher_player_id"],
                            candidate_record["teacher_role"],
                            candidate_record["turn"],
                            candidate_record["player"],
                        ]
                        excluded_digest.update(
                            json.dumps(
                                excluded_key,
                                ensure_ascii=False,
                                separators=(",", ":"),
                            ).encode("utf-8") + b"\n"
                        )
                    else:
                        valid_records.append(candidate_record)
                        valid_assignments.append(candidate_assignment)
                if valid_records:
                    consume(valid_records, valid_assignments)
                    for candidate_record in valid_records:
                        evaluated_digest.update(
                            json.dumps(
                                [candidate_record["replay_id"], candidate_record["teacher_player_id"], candidate_record["teacher_role"], candidate_record["turn"], candidate_record["player"]],
                                ensure_ascii=False,
                                separators=(",", ":"),
                            ).encode("utf-8") + b"\n"
                        )
            else:
                for candidate_record in batch_records:
                    evaluated_digest.update(
                        json.dumps(
                            [candidate_record["replay_id"], candidate_record["teacher_player_id"], candidate_record["teacher_role"], candidate_record["turn"], candidate_record["player"]],
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ).encode("utf-8") + b"\n"
                    )
        slice_result = {
            "sample_keys_sha256": sample_digest.hexdigest(),
            "evaluated_sample_keys_sha256": evaluated_digest.hexdigest(),
            "source_frames": source_frames,
            "excluded_frames": sum(excluded_reasons.values()),
            "exclusion_reasons": dict(sorted(excluded_reasons.items())),
            "excluded_sample_keys_sha256": excluded_digest.hexdigest(),
            **total.finish(),
            "by_teacher_role": {
                role: metrics.finish()
                for role, metrics in sorted(by_role.items())
            },
        }
        if evaluation_slice == "replay_test":
            slice_result["paired_cluster_bootstrap"] = _paired_cluster_bootstrap(
                total.clusters,
                samples=bootstrap_samples,
                seed=bootstrap_seed,
            )
        result["slices"][evaluation_slice] = slice_result
    return _round(result)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("dataset_lock", type=Path)
    parser.add_argument("checkpoint_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    args = parser.parse_args()
    try:
        result = run_evaluation(
            args.labels,
            args.dataset_lock,
            args.checkpoint_dir,
            batch_size=args.batch_size,
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_seed=0,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    except (DatasetLockError, OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
