"""Run the BC-v2 synthetic training harness.

This command is deliberately fenced to ``.codex-tmp``.  It is useful for
checking a JAX/Optax installation and the complete G1/history/G2 training
interface, but it cannot read or create a real-data generation.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from typing import Any

import jax
import numpy as np
import optax

from wrmbot.evaluation import BCV2ScheduledSamplingSchedule
from wrmbot.ml import (
    BCV2SyntheticTrainingConfig,
    BCV2SequenceBatch,
    BCV2Model,
    bcv2_parameter_sha256,
    run_bcv2_synthetic_training,
    save_bcv2_checkpoint,
)


def _batch(seed: int, *, time_steps: int = 4) -> BCV2SequenceBatch:
    rng = np.random.default_rng(seed)
    batch_size, height, width, candidate_count, feature_count = 1, 4, 4, 3, 16
    feature = rng.uniform(
        -0.5, 0.5, (batch_size, time_steps, 5, height, width)
    ).astype(np.float32)
    position = np.zeros((batch_size, time_steps, 2, height, width), np.float32)
    position[:, :, 0] = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    position[:, :, 1] = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    global_features = rng.uniform(
        0.0, 1.0, (batch_size, time_steps, 4)
    ).astype(np.float32)
    candidate = rng.uniform(
        -0.5, 0.5, (batch_size, time_steps, candidate_count, feature_count)
    ).astype(np.float32)
    candidate_mask = np.ones((batch_size, time_steps, candidate_count), np.float32)
    positive_mask = np.zeros_like(candidate_mask)
    positive_mask[:, :, 0] = 1.0
    action_mask = np.ones(
        (batch_size, time_steps, 9, height, width), np.float32
    )
    action_target = np.zeros_like(action_mask)
    for turn in range(time_steps):
        action_target[0, turn, turn % 9, turn % height, (turn + 1) % width] = 1.0
    previous = np.zeros((batch_size, time_steps, 11), np.float32)
    previous[:, :, 0] = 1.0
    step_mask = np.ones((batch_size, time_steps), np.float32)
    return BCV2SequenceBatch(
        feature_grid=feature,
        position_grid=position,
        global_features=global_features,
        candidate_features=candidate,
        candidate_mask=candidate_mask,
        positive_mask=positive_mask,
        action_mask=action_mask,
        action_target=action_target,
        teacher_previous_action=previous,
        history_source=np.zeros_like(step_mask),
        step_mask=step_mask,
        loss_mask=step_mask,
        episode_start=np.pad(
            np.ones((batch_size, 1), np.float32),
            ((0, 0), (0, time_steps - 1)),
        ),
        value_target=np.full((batch_size, time_steps), 0.5, np.float32),
        value_mask=step_mask,
        event_target=np.zeros((batch_size, time_steps, 3), np.float32),
        event_mask=np.ones((batch_size, time_steps, 3), np.float32),
        home_risk_target=np.zeros((batch_size, time_steps), np.float32),
        home_risk_mask=step_mask,
    )


def _code_fingerprint() -> str:
    import wrmbot.ml.bcv2_model as model_module
    import wrmbot.ml.bcv2_training as training_module

    digest = sha256()
    for module in (model_module, training_module):
        digest.update(Path(module.__file__).read_bytes())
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--chunk-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden", type=int, default=8)
    args = parser.parse_args()
    output = args.output.resolve()
    if ".codex-tmp" not in {part.lower() for part in output.parts}:
        raise SystemExit("bcv2 synthetic output must be under .codex-tmp")
    if output.exists():
        raise SystemExit("synthetic output already exists")
    if args.epochs < 1 or args.chunk_size < 1 or args.hidden < 8:
        raise SystemExit("epochs, chunk-size, and hidden must be positive (hidden >= 8)")

    model = BCV2Model(
        hidden=args.hidden,
        candidate_features=16,
        key=jax.random.PRNGKey(args.seed),
    )
    optimizer = optax.adam(1e-3)
    config = BCV2SyntheticTrainingConfig(
        epochs=args.epochs,
        chunk_size=args.chunk_size,
        schedule=BCV2ScheduledSamplingSchedule(
            warmup_steps=1,
            ramp_steps=4,
            max_model_probability=0.5,
            seed=args.seed,
        ),
    )
    result = run_bcv2_synthetic_training(
        model,
        optimizer,
        optimizer.init(model),
        (_batch(args.seed), _batch(args.seed + 1)),
        (_batch(args.seed + 2),),
        config=config,
    )
    output.mkdir(parents=True)
    model_path = output / "model.eqx"
    report_path = output / "report.json"
    save_bcv2_checkpoint(result.model, model_path)
    report = result.as_dict()
    report.update(
        {
            "code_fingerprint": _code_fingerprint(),
            "model_parameter_sha256": bcv2_parameter_sha256(result.model),
            "model_file_sha256": sha256(model_path.read_bytes()).hexdigest(),
            "config": config.as_dict(),
            "input_batch_count": 2,
            "validation_batch_count": 1,
            "asset_boundary": {
                "synthetic": True,
                "real_assets_opened": 0,
                "holdout_open_attempts": 0,
            },
        }
    )
    _write_json(report_path, report)
    print(json.dumps(report, ensure_ascii=True, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
