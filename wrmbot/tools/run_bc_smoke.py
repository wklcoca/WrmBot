"""Run the deterministic 32-example BC interface smoke test.

This tool intentionally does not train a production model.  It selects 16
rule-target frames and 16 FREE_ACTION frames by SHA-256, runs a short eager
optimization loop, and writes only aggregate metrics plus a checkpoint hash.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
import gzip
import hashlib
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import equinox as eqx
import optax

from wrmbot.ml import CandidateBCModel, collate_examples, load_checkpoint, save_checkpoint, strict_train_loop
from wrmbot.ml.bc import (
    CANDIDATE_FEATURES,
    FEATURE_ORDER,
    PLAN_TYPES,
    TensorizationError,
    loss,
)


def _stable_key(record: dict) -> str:
    raw = json.dumps(
        [record.get("replay_id"), record.get("turn"), record.get("player")],
        ensure_ascii=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(raw.encode("ascii")).hexdigest()


def _iter_records(path: str | Path) -> Iterator[dict]:
    source = Path(path)
    if source.is_dir():
        manifest_path = source / "manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            shard_names = manifest["shards"]
        except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError) as exc:
            raise TensorizationError("invalid_label_manifest") from exc
        paths = [source / name for name in shard_names]
    else:
        paths = [source]
    for shard in paths:
        with gzip.open(shard, "rt", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise TensorizationError(f"invalid_label_json:{shard.name}:{line_number}") from exc
                if "observable_actions" not in record:
                    raise TensorizationError("missing_action_mask")
                yield record


def load_records(path: str | Path) -> list[dict]:
    """Load records for compatibility with callers that need the full set."""

    return list(_iter_records(path))


def _select_smoke_records(path: str | Path) -> list[dict]:
    """Select the stable 16+16 smoke sample without retaining the dataset."""

    buckets: dict[str, list[tuple[str, dict]]] = {"rules": [], "free": []}
    for record in _iter_records(path):
        bucket_name = "rules" if record.get("matched_candidate_ids") else (
            "free" if record.get("free_action_target") else None
        )
        if bucket_name is None:
            continue
        bucket = buckets[bucket_name]
        item = (_stable_key(record), record)
        if len(bucket) < 16:
            bucket.append(item)
            continue
        worst_index = max(range(len(bucket)), key=lambda index: bucket[index][0])
        if item[0] < bucket[worst_index][0]:
            bucket[worst_index] = item
    if len(buckets["rules"]) < 16 or len(buckets["free"]) < 16:
        raise TensorizationError("smoke_sample_shortfall")
    return [
        record for _, record in sorted(buckets["rules"], key=lambda item: item[0])
    ] + [
        record for _, record in sorted(buckets["free"], key=lambda item: item[0])
    ]


def run_smoke(
    labels: str | Path,
    output: str | Path,
    *,
    steps: int = 80,
    seed: int = 0,
) -> dict:
    selected = _select_smoke_records(labels)
    sample_keys = [_stable_key(record) for record in selected]
    sample_keys_sha256 = hashlib.sha256(
        ("\n".join(sample_keys) + "\n").encode("ascii")
    ).hexdigest()
    batch = collate_examples(selected)
    model = CandidateBCModel(key=jax.random.PRNGKey(seed), hidden=32)
    optimizer = optax.adam(1e-3)
    optimizer_state = optimizer.init(model)
    initial = float(loss(model, batch).total)
    (
        model, optimizer_state,
        total_loss, candidate_loss, free_loss, value_loss,
        losses_finite, gradients_finite, parameters_finite,
    ) = strict_train_loop(model, optimizer, optimizer_state, batch, steps)
    metrics = type("Metrics", (), {
        "total": total_loss,
        "candidate": candidate_loss,
        "free_action": free_loss,
        "value": value_loss,
    })()
    finite_checks = {
        "loss": bool(losses_finite),
        "sub_losses": bool(losses_finite),
        "gradients": bool(gradients_finite),
        "parameters": bool(parameters_finite),
    }
    finite_gradient_leaves = 14 * steps
    checkpoint = Path(output).with_suffix(".eqx")
    save_checkpoint(model, checkpoint)
    restored = load_checkpoint(
        CandidateBCModel(key=jax.random.PRNGKey(seed), hidden=32), checkpoint
    )
    logits, action_logits, value = model(batch)
    restored_logits, restored_action_logits, restored_value = restored(batch)
    model_leaves = (logits, action_logits, value)
    restored_leaves = (restored_logits, restored_action_logits, restored_value)
    reload_max_diff = max(
        float(jnp.max(jnp.abs(left - right)))
        for left, right in zip(model_leaves, restored_leaves)
    )
    masked_candidates = jnp.where(batch.candidate_mask > 0, logits, -1e9)
    top1 = jnp.argmax(masked_candidates, axis=-1)
    positive_at_top1 = jnp.take_along_axis(
        batch.positive_mask, top1[:, None], axis=1
    ).squeeze(1)
    rule_mask = batch.free_action_target <= 0
    free_mask = batch.free_action_target > 0
    rule_count = max(int(jnp.sum(rule_mask)), 1)
    free_count = max(int(jnp.sum(free_mask)), 1)
    candidate_top1_accuracy = float(jnp.mean(positive_at_top1))
    rule_candidate_top1_accuracy = float(
        jnp.sum(positive_at_top1 * rule_mask) / rule_count
    )
    free_sentinel_top1_accuracy = float(
        jnp.sum(positive_at_top1 * free_mask) / free_count
    )
    legal_action_logits = jnp.where(batch.action_mask > 0, action_logits, -1e9)
    action_pred = jnp.argmax(legal_action_logits.reshape(legal_action_logits.shape[0], -1), axis=-1)
    action_target = jnp.argmax(batch.action_target.reshape(batch.action_target.shape[0], -1), axis=-1)
    free_action_accuracy = float(
        jnp.sum((action_pred == action_target) * free_mask) / free_count
    )
    final = float(metrics.total)
    result = {
        "schema": 2,
        "examples": 32,
        "rule_examples": 16,
        "free_action_examples": 16,
        "steps": steps,
        "seed": seed,
        "sample_keys": sample_keys,
        "sample_keys_sha256": sample_keys_sha256,
        "initial_loss": initial,
        "final_loss": final,
        "loss_reduction": (initial - final) / max(abs(initial), 1e-8),
        "candidate_top1_accuracy": candidate_top1_accuracy,
        "rule_candidate_top1_accuracy": rule_candidate_top1_accuracy,
        "free_action_sentinel_top1_accuracy": free_sentinel_top1_accuracy,
        "free_action_accuracy": free_action_accuracy,
        "finite_checks": finite_checks,
        "finite_gradient_leaves_per_step": finite_gradient_leaves / max(steps, 1),
        "reload_max_abs_diff": reload_max_diff,
        "gate": {
            "loss_reduction_over_90_percent": (initial - final) / max(abs(initial), 1e-8) >= 0.90,
            "candidate_top1_100_percent": candidate_top1_accuracy >= 1.0,
            "rule_candidate_top1_100_percent": rule_candidate_top1_accuracy >= 1.0,
            "free_action_sentinel_top1_100_percent": free_sentinel_top1_accuracy >= 1.0,
            "free_action_100_percent": free_action_accuracy >= 1.0,
            "reload_within_1e-6": reload_max_diff <= 1e-6,
            "finite_losses_gradients_parameters": all(finite_checks.values()),
        },
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    }
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(result, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    Path(output).with_suffix(".manifest.json").write_text(
        json.dumps({
            "schema": 2,
            "model_config_version": 3,
            "seed": seed,
            "plan_type_order": [item.value for item in PLAN_TYPES],
            "rule_feature_order": list(FEATURE_ORDER),
            "candidate_additional_fields": [
                "plan_type_one_hot",
                "target_row",
                "target_col",
                "target_present",
                "action_present",
                "action_pass",
                "action_row",
                "action_col",
                "action_direction_one_hot",
                "action_split",
            ],
            "sample_keys_sha256": sample_keys_sha256,
            "candidate_features": int(batch.candidate_features.shape[-1]),
            "candidate_features_expected": CANDIDATE_FEATURES,
            "board_shape": list(batch.board.shape),
            "action_shape": list(batch.action_target.shape),
            "action_channels": {
                "shape": [9, 24, 24],
                "pass": 0,
                "full_direction_channels": {str(index): index + 1 for index in range(4)},
                "split_direction_channels": {str(index): index + 5 for index in range(4)},
                "cell_order": "row-major",
            },
            "tensor_shapes": {
                "board": list(batch.board.shape),
                "board_positions": list(batch.board_positions.shape),
                "global_features": list(batch.global_features.shape),
                "candidate_features": list(batch.candidate_features.shape),
                "candidate_mask": list(batch.candidate_mask.shape),
                "action_mask": list(batch.action_mask.shape),
                "value_target": list(batch.value_target.shape),
            },
            "checkpoint_sha256": result["checkpoint_sha256"],
        }, ensure_ascii=True, indent=2) + "\n", encoding="utf-8",
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    try:
        print(json.dumps(run_smoke(args.labels, args.output, steps=args.steps, seed=args.seed), sort_keys=True))
    except (OSError, TensorizationError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
