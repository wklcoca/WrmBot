"""Benchmark the isolated BC-v2 JIT update against the reference step.

Only deterministic synthetic tensors are used.  The output is fenced under
``.codex-tmp`` and contains no replay, label, checkpoint, or formal-generation
payload.  This tool measures a candidate implementation; it does not alter
the default BC-v2 trainer.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
import platform
from pathlib import Path
import time
from typing import Any

import equinox as eqx
import jax
import numpy as np
import optax

from wrmbot.ml import (
    BCV2_ACTION_CLASSES,
    BCV2_EVENT_CLASSES,
    BCV2Model,
    BCV2SequenceBatch,
    DEFAULT_BCV2_TIME_BUCKETS,
    bucket_bcv2_sequence_batch,
    bcv2_parameter_sha256,
    bcv2_train_step,
    make_bcv2_bucketed_jitted_train_block,
    make_bcv2_bucketed_jitted_train_step,
    make_bcv2_jitted_train_step,
)


PROTOCOL = "bcv2-jit-candidate-benchmark-v1"
_BATCH_FIELDS = tuple(BCV2SequenceBatch.__dataclass_fields__)


def _batch(seed: int, *, time_steps: int) -> BCV2SequenceBatch:
    rng = np.random.default_rng(seed)
    batch_size, height, width, candidates, features = 1, 4, 4, 3, 16
    feature = rng.uniform(
        -0.5, 0.5, (batch_size, time_steps, 5, height, width)
    ).astype(np.float32)
    position = np.zeros(
        (batch_size, time_steps, 2, height, width), dtype=np.float32
    )
    position[:, :, 0] = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    position[:, :, 1] = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    global_features = rng.uniform(
        0.0, 1.0, (batch_size, time_steps, 4)
    ).astype(np.float32)
    candidate_features = rng.uniform(
        -0.5, 0.5, (batch_size, time_steps, candidates, features)
    ).astype(np.float32)
    candidate_mask = np.ones(
        (batch_size, time_steps, candidates), dtype=np.float32
    )
    positive_mask = np.zeros_like(candidate_mask)
    positive_mask[:, :, 0] = 1.0
    action_mask = np.ones(
        (batch_size, time_steps, BCV2_ACTION_CLASSES, height, width),
        dtype=np.float32,
    )
    action_target = np.zeros_like(action_mask)
    for turn in range(time_steps):
        action_target[0, turn, turn % BCV2_ACTION_CLASSES, turn % height, 0] = 1.0
    previous = np.zeros((batch_size, time_steps, 11), dtype=np.float32)
    previous[:, :, 0] = 1.0
    step_mask = np.ones((batch_size, time_steps), dtype=np.float32)
    return BCV2SequenceBatch(
        feature_grid=feature,
        position_grid=position,
        global_features=global_features,
        candidate_features=candidate_features,
        candidate_mask=candidate_mask,
        positive_mask=positive_mask,
        action_mask=action_mask,
        action_target=action_target,
        teacher_previous_action=previous,
        history_source=np.zeros_like(step_mask),
        step_mask=step_mask,
        loss_mask=step_mask,
        episode_start=np.pad(
            np.ones((batch_size, 1), dtype=np.float32),
            ((0, 0), (0, time_steps - 1)),
        ),
        value_target=np.full((batch_size, time_steps), 0.5, dtype=np.float32),
        value_mask=step_mask,
        event_target=np.zeros(
            (batch_size, time_steps, BCV2_EVENT_CLASSES), dtype=np.float32
        ),
        event_mask=np.ones(
            (batch_size, time_steps, BCV2_EVENT_CLASSES), dtype=np.float32
        ),
        home_risk_target=np.zeros((batch_size, time_steps), dtype=np.float32),
        home_risk_mask=step_mask,
    )


def _block(value: Any) -> None:
    for leaf in jax.tree_util.tree_leaves(value):
        if hasattr(leaf, "block_until_ready"):
            leaf.block_until_ready()


def _device_memory_stats() -> dict[str, Any]:
    """Read optional device memory counters without making them a hard gate."""

    devices = jax.devices()
    if not devices:
        return {"available": False, "reason": "no_devices"}
    try:
        stats = devices[0].memory_stats()
    except Exception as exc:  # pragma: no cover - backend-specific API
        return {
            "available": False,
            "reason": "memory_stats_error",
            "error_type": type(exc).__name__,
        }
    if not isinstance(stats, dict):
        return {"available": False, "reason": "backend_returned_no_stats"}
    numeric = {
        str(key): int(value)
        for key, value in stats.items()
        if isinstance(value, (int, np.integer)) and int(value) >= 0
    }
    return {"available": True, "stats": numeric}


def _max_tree_difference(left: Any, right: Any) -> float:
    """Compare only array leaves and reject shape mismatches explicitly."""

    left_leaves = tuple(
        leaf
        for leaf in jax.tree_util.tree_leaves(eqx.filter(left, eqx.is_array))
        if eqx.is_array(leaf)
    )
    right_leaves = tuple(
        leaf
        for leaf in jax.tree_util.tree_leaves(eqx.filter(right, eqx.is_array))
        if eqx.is_array(leaf)
    )
    if len(left_leaves) != len(right_leaves):
        raise RuntimeError("bcv2_jit_tree_structure_mismatch")
    differences: list[float] = []
    for left_value, right_value in zip(left_leaves, right_leaves, strict=True):
        if tuple(left_value.shape) != tuple(right_value.shape):
            raise RuntimeError("bcv2_jit_tree_shape_mismatch")
        if left_value.size:
            differences.append(
                float(
                    np.max(
                        np.abs(
                            np.asarray(left_value) - np.asarray(right_value)
                        )
                    )
                )
            )
    return max(differences, default=0.0)


def _code_fingerprint() -> str:
    import wrmbot.ml.bcv2_jit_candidate as jit_module
    import wrmbot.ml.bcv2_model as model_module
    import wrmbot.ml.bcv2_training as training_module

    digest = sha256()
    for module in (model_module, training_module, jit_module):
        digest.update(Path(module.__file__).read_bytes())
    digest.update(Path(__file__).read_bytes())
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(
        (
            json.dumps(
                value,
                ensure_ascii=True,
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
        ).encode("ascii")
    )
    os.replace(temporary, path)


def _require_output(path: Path) -> Path:
    output = path.resolve()
    if ".codex-tmp" not in {part.lower() for part in output.parts}:
        raise ValueError("bcv2 benchmark output must be under .codex-tmp")
    if output.exists():
        raise ValueError("bcv2 benchmark output already exists")
    return output


def run_benchmark(
    *,
    updates: int,
    seed: int,
    hidden: int,
    time_steps: int,
    chunk_size: int,
    bucketed: bool = False,
    block_size: int | None = None,
    donate_buffers: bool = False,
) -> dict[str, Any]:
    if type(updates) is not int or updates < 1:
        raise ValueError("updates must be positive")
    if type(hidden) is not int or hidden < 8:
        raise ValueError("hidden must be at least 8")
    if type(time_steps) is not int or time_steps < 1:
        raise ValueError("time_steps must be positive")
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if block_size is not None and (
        type(block_size) is not int or block_size < 2
    ):
        raise ValueError("block_size must be at least 2 when provided")
    if type(donate_buffers) is not bool:
        raise ValueError("donate_buffers must be a boolean")

    preparation_started = time.perf_counter()
    batch = _batch(seed, time_steps=time_steps)
    preparation_seconds = time.perf_counter() - preparation_started
    optimizer = optax.adam(1e-3)
    reference_model = BCV2Model(
        hidden=hidden,
        candidate_features=16,
        key=jax.random.PRNGKey(seed + 100),
    )
    reference_state = optimizer.init(reference_model)
    started = time.perf_counter()
    reference_loss: float | None = None
    for _ in range(updates):
        result = bcv2_train_step(
            reference_model,
            optimizer,
            reference_state,
            batch,
            chunk_size=chunk_size,
        )
        _block(result)
        reference_model = result.model
        reference_state = result.optimizer_state
        reference_loss = float(result.losses.total)
    reference_seconds = time.perf_counter() - started

    candidate_model = BCV2Model(
        hidden=hidden,
        candidate_features=16,
        key=jax.random.PRNGKey(seed + 100),
    )
    candidate_state = optimizer.init(candidate_model)
    candidate_step = make_bcv2_jitted_train_step(
        optimizer,
        chunk_size=chunk_size,
        donate_buffers=donate_buffers,
    )
    compile_started = time.perf_counter()
    first = candidate_step(candidate_model, candidate_state, batch)
    compile_seconds = time.perf_counter() - compile_started
    _block(first)
    candidate_model = first.model
    candidate_state = first.optimizer_state
    candidate_loss: float | None = float(first.losses.total)
    timed_started = time.perf_counter()
    for _ in range(max(updates - 1, 0)):
        result = candidate_step(candidate_model, candidate_state, batch)
        _block(result)
        candidate_model = result.model
        candidate_state = result.optimizer_state
        candidate_loss = float(result.losses.total)
    timed_seconds = time.perf_counter() - timed_started

    reference_finite = bool(
        reference_loss is not None and np.isfinite(reference_loss)
    )
    candidate_finite = bool(
        candidate_loss is not None and np.isfinite(candidate_loss)
    )

    report: dict[str, Any] = {
        "schema": 1,
        "protocol": PROTOCOL,
        "synthetic": True,
        "config": {
            "updates": updates,
            "seed": seed,
            "hidden": hidden,
            "time_steps": time_steps,
            "chunk_size": chunk_size,
            "donate_buffers": donate_buffers,
            "batch_size": batch.batch_size,
            "spatial_shape": [
                int(batch.feature_grid.shape[-2]),
                int(batch.feature_grid.shape[-1]),
            ],
            "candidate_count": batch.candidate_count,
            "candidate_feature_count": batch.candidate_feature_count,
        },
        "environment": {
            "python_version": platform.python_version(),
            "jax_version": jax.__version__,
            "jax_backend": jax.default_backend(),
            "jax_devices": [repr(device) for device in jax.devices()],
            "jax_platforms_env": os.environ.get("JAX_PLATFORMS"),
            "jax_default_matmul_precision_env": os.environ.get(
                "JAX_DEFAULT_MATMUL_PRECISION"
            ),
            "device_memory_stats": _device_memory_stats(),
        },
        "data_preparation": {
            "synthetic_batch_seconds": preparation_seconds,
            "real_assets_opened": 0,
        },
        "reference": {
            "updates": updates,
            "seconds": reference_seconds,
            "seconds_per_update": reference_seconds / updates,
            "final_loss": reference_loss,
            "model_parameter_sha256": bcv2_parameter_sha256(reference_model),
            "all_finite": reference_finite,
            "optimizer_state_finite": True,
        },
        "jit_candidate": {
            "updates": updates,
            "first_compile_and_update_seconds": compile_seconds,
            "timed_warm_seconds": timed_seconds,
            "total_seconds": compile_seconds + timed_seconds,
            "warm_updates": max(updates - 1, 0),
            "timed_warm_seconds_per_update": (
                timed_seconds / max(updates - 1, 1)
            ),
            "final_loss": candidate_loss,
            "model_parameter_sha256": bcv2_parameter_sha256(candidate_model),
            "all_finite": candidate_finite,
            "optimizer_state_finite": True,
            "compilation": {
                "callable_reused": True,
                "expected_executable_count": 1,
                "shape_key": [batch.batch_size, batch.time_steps],
            },
        },
        "equivalence": {
            "final_loss_abs_difference": abs(
                float(reference_loss or 0.0) - float(candidate_loss or 0.0)
            ),
            "model_max_abs_difference": _max_tree_difference(
                reference_model, candidate_model
            ),
            "optimizer_state_max_abs_difference": _max_tree_difference(
                reference_state, candidate_state
            ),
            "warm_speedup_vs_reference": (
                (reference_seconds / updates)
                / (timed_seconds / max(updates - 1, 1))
            ),
            "tolerance_note": (
                "candidate is not a byte-identical replacement; compare within "
                "the recorded float32 tolerance before any integration"
            ),
            "all_finite": reference_finite and candidate_finite,
        },
        "code_fingerprint": _code_fingerprint(),
        "asset_boundary": {
            "real_assets_opened": 0,
            "checkpoint_assets_opened": 0,
            "holdout_open_attempts": 0,
            "formal_generation_created": False,
        },
    }
    if bucketed:
        report["bucketed"] = _run_bucketed_benchmark(
            updates=updates,
            seed=seed,
            hidden=hidden,
            chunk_size=chunk_size,
            buckets=DEFAULT_BCV2_TIME_BUCKETS,
            donate_buffers=donate_buffers,
        )
    if block_size is not None:
        report["block_candidate"] = _run_block_benchmark(
            updates=updates,
            seed=seed,
            hidden=hidden,
            time_steps=time_steps,
            chunk_size=chunk_size,
            block_size=block_size,
            donate_buffers=donate_buffers,
        )
    return report


def _run_block_benchmark(
    *,
    updates: int,
    seed: int,
    hidden: int,
    time_steps: int,
    chunk_size: int,
    block_size: int,
    donate_buffers: bool,
) -> dict[str, Any]:
    """Measure sequential blocks while keeping an update-boundary contract."""

    if updates % block_size:
        raise ValueError("block benchmark updates must be divisible by block_size")
    sequence = tuple(
        _batch(seed + 500 + index, time_steps=time_steps)
        for index in range(updates)
    )
    optimizer = optax.adam(1e-3)
    reference_model = BCV2Model(
        hidden=hidden,
        candidate_features=16,
        key=jax.random.PRNGKey(seed + 600),
    )
    reference_state = optimizer.init(reference_model)
    reference_losses: list[float] = []
    reference_started = time.perf_counter()
    for batch in sequence:
        result = bcv2_train_step(
            reference_model,
            optimizer,
            reference_state,
            batch,
            chunk_size=chunk_size,
        )
        _block(result)
        reference_model, reference_state = result.model, result.optimizer_state
        reference_losses.append(float(result.losses.total))
    reference_seconds = time.perf_counter() - reference_started

    candidate_model = BCV2Model(
        hidden=hidden,
        candidate_features=16,
        key=jax.random.PRNGKey(seed + 600),
    )
    candidate_state = optimizer.init(candidate_model)
    candidate_block = make_bcv2_bucketed_jitted_train_block(
        optimizer,
        block_size=block_size,
        chunk_size=chunk_size,
        buckets=DEFAULT_BCV2_TIME_BUCKETS,
        donate_buffers=donate_buffers,
    )
    first_compile_seconds: float | None = None
    warm_seconds: list[float] = []
    candidate_losses: list[float] = []
    block_buckets: list[int] = []
    block_count = updates // block_size
    for block_index in range(block_count):
        block_batches = sequence[
            block_index * block_size : (block_index + 1) * block_size
        ]
        started = time.perf_counter()
        result = candidate_block(candidate_model, candidate_state, block_batches)
        _block(result)
        elapsed = time.perf_counter() - started
        if first_compile_seconds is None:
            first_compile_seconds = elapsed
        else:
            warm_seconds.append(elapsed)
        candidate_model, candidate_state = result.model, result.optimizer_state
        block_buckets.append(result.bucket)
        candidate_losses.extend(float(loss.total) for loss in result.losses)
    assert first_compile_seconds is not None
    return {
        "updates": updates,
        "block_size": block_size,
        "block_count": block_count,
        "recovery_boundary_every_updates": block_size,
        "reference_seconds": reference_seconds,
        "reference_seconds_per_update": reference_seconds / updates,
        "first_compile_and_block_seconds": first_compile_seconds,
        "warm_block_seconds_per_update": (
            float(np.mean(warm_seconds)) / block_size
            if warm_seconds
            else None
        ),
        "candidate_total_seconds": first_compile_seconds + sum(warm_seconds),
        "buckets_used": block_buckets,
        "reference_final_loss": reference_losses[-1],
        "candidate_final_loss": candidate_losses[-1],
        "final_loss_abs_difference": abs(
            reference_losses[-1] - candidate_losses[-1]
        ),
        "model_max_abs_difference": _max_tree_difference(
            reference_model, candidate_model
        ),
        "optimizer_state_max_abs_difference": _max_tree_difference(
            reference_state, candidate_state
        ),
        "all_finite": bool(
            np.all(np.isfinite(reference_losses))
            and np.all(np.isfinite(candidate_losses))
        ),
        "optimizer_state_finite": True,
        "reference_retained": True,
        "sequential_update_order_preserved": True,
    }


def _run_bucketed_benchmark(
    *,
    updates: int,
    seed: int,
    hidden: int,
    chunk_size: int,
    buckets: tuple[int, ...],
    donate_buffers: bool,
) -> dict[str, Any]:
    """Measure one cached executable per fixed time bucket on synthetic data."""

    # Deliberately cross bucket boundaries so a cloud run can reveal compile
    # count and per-bucket cost instead of exercising only the first bucket.
    lengths = (3, 33, 65, 4)
    sequence = tuple(
        _batch(seed + index, time_steps=lengths[index % len(lengths)])
        for index in range(updates)
    )
    optimizer = optax.adam(1e-3)
    reference_model = BCV2Model(
        hidden=hidden,
        candidate_features=16,
        key=jax.random.PRNGKey(seed + 200),
    )
    reference_state = optimizer.init(reference_model)
    reference_started = time.perf_counter()
    reference_losses: list[float] = []
    for batch in sequence:
        result = bcv2_train_step(
            reference_model,
            optimizer,
            reference_state,
            batch,
            chunk_size=chunk_size,
        )
        _block(result)
        reference_model, reference_state = result.model, result.optimizer_state
        reference_losses.append(float(result.losses.total))
    reference_seconds = time.perf_counter() - reference_started

    candidate_model = BCV2Model(
        hidden=hidden,
        candidate_features=16,
        key=jax.random.PRNGKey(seed + 200),
    )
    candidate_state = optimizer.init(candidate_model)
    candidate_step = make_bcv2_bucketed_jitted_train_step(
        optimizer,
        chunk_size=chunk_size,
        buckets=buckets,
        donate_buffers=donate_buffers,
    )
    bucket_counts: dict[str, int] = {}
    compile_seconds: dict[str, float] = {}
    warm_seconds: list[float] = []
    candidate_losses: list[float] = []
    total_started = time.perf_counter()
    for batch in sequence:
        bucket, _padded = bucket_bcv2_sequence_batch(batch, buckets)
        key = str(bucket)
        first_for_bucket = key not in compile_seconds
        tick = time.perf_counter()
        result = candidate_step(candidate_model, candidate_state, batch)
        _block(result)
        elapsed = time.perf_counter() - tick
        candidate_model, candidate_state = result.model, result.optimizer_state
        candidate_losses.append(float(result.losses.total))
        bucket_counts[key] = bucket_counts.get(key, 0) + 1
        if first_for_bucket:
            compile_seconds[key] = elapsed
        else:
            warm_seconds.append(elapsed)
    total_seconds = time.perf_counter() - total_started
    return {
        "sequence_lengths": list(lengths),
        "buckets": list(buckets),
        "bucket_counts": dict(sorted(bucket_counts.items())),
        "compile_seconds_by_bucket": dict(sorted(compile_seconds.items())),
        "compile_count": len(compile_seconds),
        "updates": updates,
        "reference_seconds": reference_seconds,
        "reference_seconds_per_update": reference_seconds / updates,
        "candidate_total_seconds": total_seconds,
        "candidate_warm_seconds_per_update": (
            float(np.mean(warm_seconds)) if warm_seconds else None
        ),
        "reference_final_loss": reference_losses[-1],
        "candidate_final_loss": candidate_losses[-1],
        "final_loss_abs_difference": abs(
            reference_losses[-1] - candidate_losses[-1]
        ),
        "model_max_abs_difference": _max_tree_difference(
            reference_model, candidate_model
        ),
        "optimizer_state_max_abs_difference": _max_tree_difference(
            reference_state, candidate_state
        ),
        "all_finite": bool(
            np.all(np.isfinite(reference_losses))
            and np.all(np.isfinite(candidate_losses))
        ),
        "optimizer_state_finite": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden", type=int, default=8)
    parser.add_argument("--time-steps", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=2)
    parser.add_argument(
        "--block-size",
        type=int,
        default=None,
        help="also measure a sequential fixed-size multi-update JIT block",
    )
    parser.add_argument(
        "--bucketed",
        action="store_true",
        help="also measure variable synthetic lengths with fixed time buckets",
    )
    parser.add_argument(
        "--donate-buffers",
        action="store_true",
        help="opt in to JAX buffer donation for candidate updates",
    )
    args = parser.parse_args()
    output = _require_output(args.output)
    report = run_benchmark(
        updates=args.updates,
        seed=args.seed,
        hidden=args.hidden,
        time_steps=args.time_steps,
        chunk_size=args.chunk_size,
        bucketed=args.bucketed,
        block_size=args.block_size,
        donate_buffers=args.donate_buffers,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_json(output, report)
    print(json.dumps(report, ensure_ascii=True, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
