"""Run a synthetic BC-v2 materialization-to-selection smoke test.

This command exercises the complete in-memory bridge used before real G0/G1
generation is authorized: observable ``RuleInput`` values are converted to
causal G1/candidate tensors, collated with tail padding, used for one checked
optimizer update, and decoded back through the same candidate/action masks.
It deliberately has no replay reader, label reader, holdout path, simulator
server, or formal-generation writer.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import equinox as eqx
import jax
import numpy as np
import optax

from wrmbot.rules import (
    CandidateRuntimeV2,
    CellView,
    PlanType,
    PrimitiveAction,
    RuleInput,
    Terrain,
    compute_observable_actions,
)
from wrmbot.ml import (
    BCV2_CANDIDATE_FEATURE_DIM,
    BCV2_MATERIALIZATION_CONTRACT_SHA256,
    BCV2_MODEL_CONTRACT_SHA256,
    BCV2_STREAMING_CONTRACT_SHA256,
    BCV2Model,
    bcv2_forward,
    bcv2_loss,
    bcv2_parameter_sha256,
    bcv2_train_step,
    collate_bcv2_materialized_sequences,
    load_bcv2_recovery,
    materialize_bcv2_sequence,
    save_bcv2_checkpoint,
    select_bcv2_materialized_frame,
    evaluate_bcv2_streaming_equivalence,
    write_bcv2_recovery,
)


SMOKE_PROTOCOL = "bcv2-materialization-smoke-v1"


def _state(turn: int, variant: int) -> RuleInput:
    """Build a small observable board with city, enemy, fog, and mountain."""

    if type(turn) is not int or turn < 0:
        raise ValueError("turn must be a non-negative integer")
    if type(variant) is not int or variant < 0:
        raise ValueError("variant must be a non-negative integer")
    cells: list[tuple[CellView, ...]] = []
    for row in range(4):
        current: list[CellView] = []
        for col in range(4):
            if (row, col) == (1, 1):
                cell = CellView(
                    Terrain.GENERAL,
                    owner=0,
                    armies=12 + turn + variant,
                    visible=True,
                )
            elif (row, col) == (1, 2):
                cell = CellView(
                    Terrain.CITY, owner=-1, armies=3 + variant, visible=True
                )
            elif (row, col) == (0, 1):
                cell = CellView(
                    Terrain.LAND,
                    owner=0,
                    armies=8 + turn,
                    visible=True,
                )
            elif (row, col) == (2, 1):
                cell = CellView(
                    Terrain.LAND,
                    owner=0,
                    armies=7 + variant,
                    visible=True,
                )
            elif (row, col) == (0, 2):
                cell = CellView(
                    Terrain.LAND, owner=1, armies=6 + turn, visible=True
                )
            elif (row, col) == (3, 3):
                # The observable contract carries a known sentinel army count
                # even for a visible mountain; it is ignored by move guards.
                cell = CellView(Terrain.MOUNTAIN, armies=0, visible=True)
            elif (row, col) == (3, 0):
                cell = CellView(Terrain.UNKNOWN, visible=False)
            else:
                cell = CellView(
                    Terrain.LAND, owner=-1, armies=1, visible=True
                )
            current.append(cell)
        cells.append(tuple(current))
    board = tuple(cells)
    return RuleInput(
        turn=turn,
        player_id=0,
        board=board,
        observable_actions=compute_observable_actions(board, 0),
    )


def _sequence(
    length: int, variant: int, runtime: CandidateRuntimeV2
) -> tuple[tuple[RuleInput, ...], tuple[Any, ...]]:
    if type(length) is not int or length < 1:
        raise ValueError("length must be positive")
    observations = tuple(_state(turn, variant) for turn in range(length))
    results = tuple(runtime.evaluate(observation) for observation in observations)
    pass_ids = tuple(
        next(
            plan.plan_id
            for plan in result.candidates
            if plan.plan_type is PlanType.PASS
        )
        for result in results
    )
    frames = materialize_bcv2_sequence(
        observations,
        runtime,
        teacher_actions=(PrimitiveAction.pass_turn(),) * length,
        positive_plan_ids=tuple((plan_id,) for plan_id in pass_ids),
        loss_masks=(True,) * length,
    )
    return observations, frames


def _finite_output(output: Any) -> bool:
    arrays = (
        output.candidate_logits,
        output.action_logits,
        output.value,
        output.event_logits,
        output.home_risk_logits,
        output.hidden,
    )
    return all(bool(np.all(np.isfinite(np.asarray(value)))) for value in arrays)


def _block_tree(value: Any) -> Any:
    """Wait for all device values before comparing or serializing them."""

    return jax.tree_util.tree_map(
        lambda item: item.block_until_ready()
        if hasattr(item, "block_until_ready")
        else item,
        value,
    )


def _tree_max_abs_difference(left: Any, right: Any) -> float:
    left_leaves = jax.tree_util.tree_leaves(left)
    right_leaves = jax.tree_util.tree_leaves(right)
    if len(left_leaves) != len(right_leaves):
        raise RuntimeError("synthetic_recovery_tree_structure_mismatch")
    differences: list[float] = []
    for left_leaf, right_leaf in zip(left_leaves, right_leaves):
        left_array = np.asarray(left_leaf)
        right_array = np.asarray(right_leaf)
        if left_array.shape != right_array.shape:
            raise RuntimeError("synthetic_recovery_tree_shape_mismatch")
        differences.append(
            float(np.max(np.abs(left_array.astype(np.float64) - right_array.astype(np.float64))))
            if left_array.size
            else 0.0
        )
    return max(differences, default=0.0)


def _tree_equal(left: Any, right: Any) -> bool:
    left_leaves = jax.tree_util.tree_leaves(left)
    right_leaves = jax.tree_util.tree_leaves(right)
    if len(left_leaves) != len(right_leaves):
        return False
    return all(
        np.array_equal(np.asarray(left_leaf), np.asarray(right_leaf))
        for left_leaf, right_leaf in zip(left_leaves, right_leaves)
    )


def _recovery_probe(
    *,
    model: BCV2Model,
    optimizer: Any,
    batch: Any,
    seed: int,
    hidden: int,
    chunk_size: int,
) -> dict[str, Any]:
    """Compare an update after an atomic snapshot with uninterrupted control."""

    initial_state = optimizer.init(model)
    first = bcv2_train_step(
        model, optimizer, initial_state, batch, chunk_size=chunk_size
    )
    _block_tree(first.model)
    _block_tree(first.optimizer_state)
    _block_tree(first.losses)
    second = bcv2_train_step(
        first.model,
        optimizer,
        first.optimizer_state,
        batch,
        chunk_size=chunk_size,
    )
    _block_tree(second.model)
    _block_tree(second.optimizer_state)
    _block_tree(second.losses)
    if not (
        first.losses_finite
        and first.gradients_finite
        and first.updates_finite
        and first.parameters_finite
        and second.losses_finite
        and second.gradients_finite
        and second.updates_finite
        and second.parameters_finite
    ):
        raise RuntimeError("synthetic_recovery_finite_gate_failed")

    config_sha256 = sha256(
        f"{SMOKE_PROTOCOL}:{seed}:{hidden}:{chunk_size}".encode("ascii")
    ).hexdigest()
    with tempfile.TemporaryDirectory(prefix="bcv2-materialization-recovery-") as temp_root:
        destination = Path(temp_root) / "snapshot"
        active = np.asarray(batch.step_mask) > 0.5
        source = np.asarray(batch.history_source)
        metadata = write_bcv2_recovery(
            destination,
            model=first.model,
            optimizer_state=first.optimizer_state,
            epoch=0,
            next_update=1,
            total_updates=2,
            global_step=1,
            config_sha256=config_sha256,
            accumulator={
                "candidate_numerator": float(first.losses.candidate_numerator),
                "candidate_denominator": float(first.losses.candidate_denominator),
                "action_numerator": float(first.losses.action_numerator),
                "action_denominator": float(first.losses.action_denominator),
                "value_numerator": float(first.losses.value_numerator),
                "value_denominator": float(first.losses.value_denominator),
                "event_numerator": float(first.losses.event_numerator),
                "event_denominator": float(first.losses.event_denominator),
                "home_risk_numerator": float(first.losses.home_risk_numerator),
                "home_risk_denominator": float(first.losses.home_risk_denominator),
                "optimizer_updates": 1,
                "history_teacher_frames": int(np.sum((source <= 0.5) & active)),
                "history_model_frames": int(np.sum((source > 0.5) & active)),
            },
        )
        template_model = BCV2Model(
            hidden=hidden,
            candidate_features=BCV2_CANDIDATE_FEATURE_DIM,
            key=jax.random.PRNGKey(seed),
        )
        restored = load_bcv2_recovery(
            destination,
            model_template=template_model,
            optimizer_template=optimizer.init(template_model),
            expected_epoch=0,
            expected_next_update=1,
            expected_total_updates=2,
            expected_global_step=1,
            expected_config_sha256=config_sha256,
        )
        _block_tree(restored.model)
        _block_tree(restored.optimizer_state)
        resumed = bcv2_train_step(
            restored.model,
            optimizer,
            restored.optimizer_state,
            batch,
            chunk_size=chunk_size,
        )
        _block_tree(resumed.model)
        _block_tree(resumed.optimizer_state)
        _block_tree(resumed.losses)
        if not (
            resumed.losses_finite
            and resumed.gradients_finite
            and resumed.updates_finite
            and resumed.parameters_finite
        ):
            raise RuntimeError("synthetic_recovery_resume_finite_gate_failed")

        restored_model_difference = _tree_max_abs_difference(
            eqx.filter(restored.model, eqx.is_array),
            eqx.filter(first.model, eqx.is_array),
        )
        restored_optimizer_difference = _tree_max_abs_difference(
            restored.optimizer_state, first.optimizer_state
        )
        resumed_model_difference = _tree_max_abs_difference(
            eqx.filter(resumed.model, eqx.is_array),
            eqx.filter(second.model, eqx.is_array),
        )
        resumed_optimizer_difference = _tree_max_abs_difference(
            resumed.optimizer_state, second.optimizer_state
        )
        return {
            "schema": "bcv2-synthetic-recovery-v1",
            "snapshot": {
                "epoch": 0,
                "next_update": 1,
                "total_updates": 2,
                "global_step": 1,
                "config_sha256": config_sha256,
                "model_parameter_sha256": metadata["model_parameter_sha256"],
                "asset_boundary": metadata["asset_boundary"],
            },
            "roundtrip": {
                "loaded": True,
                "model_max_abs_difference": restored_model_difference,
                "optimizer_max_abs_difference": restored_optimizer_difference,
                "model_equal": restored_model_difference == 0.0,
                "optimizer_equal": _tree_equal(
                    restored.optimizer_state, first.optimizer_state
                ),
            },
            "resumed_update": {
                "finite": True,
                "model_max_abs_difference": resumed_model_difference,
                "optimizer_max_abs_difference": resumed_optimizer_difference,
                "model_equal_atol_1e-6": resumed_model_difference <= 1e-6,
                "optimizer_equal": _tree_equal(
                    resumed.optimizer_state, second.optimizer_state
                ),
                "optimizer_equal_atol_1e-6": (
                    resumed_optimizer_difference <= 1e-6
                ),
                "control_model_parameter_sha256": bcv2_parameter_sha256(second.model),
                "resumed_model_parameter_sha256": bcv2_parameter_sha256(
                    resumed.model
                ),
                "control_total_loss": float(second.losses.total),
                "resumed_total_loss": float(resumed.losses.total),
            },
        }


def _selection_summary(
    observations: tuple[tuple[RuleInput, ...], ...],
    frames: tuple[tuple[Any, ...], ...],
    output: Any,
) -> dict[str, Any]:
    selected_types: Counter[str] = Counter()
    legal_actions = 0
    total = 0
    for batch_index, sequence in enumerate(frames):
        for turn, frame in enumerate(sequence):
            state = observations[batch_index][turn]
            count = len(frame.candidate_plans)
            selection = select_bcv2_materialized_frame(
                state,
                frame,
                np.asarray(output.candidate_logits[batch_index, turn, :count]),
                np.asarray(output.action_logits[batch_index, turn]),
            )
            if selection.action not in state.observable_actions:
                raise RuntimeError("synthetic_selection_not_observably_legal")
            selected_types[selection.candidate.plan_type.value] += 1
            legal_actions += 1
            total += 1
    return {
        "frames": total,
        "observably_legal_actions": legal_actions,
        "selected_plan_types": dict(sorted(selected_types.items())),
    }


def _code_fingerprint() -> str:
    import wrmbot.ml.bcv2_materialize as materialize_module
    import wrmbot.ml.bcv2_model as model_module
    import wrmbot.ml.bcv2_streaming as streaming_module
    import wrmbot.ml.bcv2_training as training_module

    digest = sha256()
    for path in (
        Path(__file__),
        Path(materialize_module.__file__),
        Path(model_module.__file__),
        Path(streaming_module.__file__),
        Path(training_module.__file__),
    ):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _run(seed: int, hidden: int, chunk_size: int) -> tuple[BCV2Model, dict[str, Any]]:
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if type(hidden) is not int or hidden < 8:
        raise ValueError("hidden must be at least 8")
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size must be positive")

    runtime = CandidateRuntimeV2()
    first_observations, first_frames = _sequence(3, 0, runtime)
    second_observations, second_frames = _sequence(2, 1, runtime)
    observations = (first_observations, second_observations)
    materialized = (first_frames, second_frames)
    batch = collate_bcv2_materialized_sequences(
        materialized, pad_to_steps=3
    )
    model = BCV2Model(
        hidden=hidden,
        candidate_features=BCV2_CANDIDATE_FEATURE_DIM,
        key=jax.random.PRNGKey(seed),
    )
    optimizer = optax.adam(1e-3)
    optimizer_state = optimizer.init(model)
    before = bcv2_loss(model, batch, chunk_size=chunk_size)
    before.total.block_until_ready()
    result = bcv2_train_step(
        model,
        optimizer,
        optimizer_state,
        batch,
        chunk_size=chunk_size,
    )
    result.losses.total.block_until_ready()
    after = bcv2_forward(result.model, batch, chunk_size=chunk_size)
    after.hidden.block_until_ready()
    finite = (
        bool(np.isfinite(float(before.total)))
        and bool(np.isfinite(float(result.losses.total)))
        and result.losses_finite
        and result.gradients_finite
        and result.updates_finite
        and result.parameters_finite
        and _finite_output(after)
    )
    if not finite:
        raise RuntimeError("bcv2_materialization_smoke_finite_gate_failed")
    recovery = _recovery_probe(
        model=model,
        optimizer=optimizer,
        batch=batch,
        seed=seed,
        hidden=hidden,
        chunk_size=chunk_size,
    )
    # Reuse the materialized observations, but mark only turn zero as
    # teacher-history.  Later frames intentionally declare model feedback so
    # the streaming gate checks the same recurrence an eventual online
    # adapter will use.  The teacher action payload remains present only as a
    # training-side field and is ignored by the streaming helper.
    streaming_frames = tuple(
        replace(frame, history_source=float(turn > 0))
        for turn, frame in enumerate(first_frames)
    )
    streaming = evaluate_bcv2_streaming_equivalence(
        result.model,
        streaming_frames,
        chunk_size=chunk_size,
    )
    if not streaming.equivalent:
        raise RuntimeError("bcv2_materialization_streaming_equivalence_failed")
    report = {
        "schema": 1,
        "protocol": SMOKE_PROTOCOL,
        "synthetic": True,
        "seed": seed,
        "hidden": hidden,
        "chunk_size": chunk_size,
        "contracts": {
            "model_sha256": BCV2_MODEL_CONTRACT_SHA256,
            "materialization_sha256": BCV2_MATERIALIZATION_CONTRACT_SHA256,
            "streaming_sha256": BCV2_STREAMING_CONTRACT_SHA256,
        },
        "materialization": {
            "sequence_lengths": [len(sequence) for sequence in materialized],
            "batch_shape": {
                "feature_grid": list(batch.feature_grid.shape),
                "candidate_features": list(batch.candidate_features.shape),
                "action_target": list(batch.action_target.shape),
            },
            "candidate_counts": [
                [len(frame.candidate_plans) for frame in sequence]
                for sequence in materialized
            ],
            "supervised_frames": int(np.sum(np.asarray(batch.loss_mask))),
            "padded_steps": int(
                np.prod(batch.step_mask.shape)
                - np.sum(np.asarray(batch.step_mask))
            ),
        },
        "training": {
            "optimizer_updates": 1,
            "pre_update_total_loss": float(before.total),
            "post_update_total_loss": float(result.losses.total),
            "losses_finite": result.losses_finite,
            "gradients_finite": result.gradients_finite,
            "updates_finite": result.updates_finite,
            "parameters_finite": result.parameters_finite,
            "forward_outputs_finite": _finite_output(after),
        },
        "selection": _selection_summary(observations, materialized, after),
        "streaming_equivalence": streaming.as_dict(),
        "recovery": recovery,
        "model_parameter_sha256": bcv2_parameter_sha256(result.model),
        "code_fingerprint": _code_fingerprint(),
        "asset_boundary": {
            "real_assets_opened": 0,
            "holdout_open_attempts": 0,
            "formal_generation_written": False,
        },
    }
    return result.model, report


def run_synthetic_materialization_smoke(
    *, seed: int = 0, hidden: int = 8, chunk_size: int = 2
) -> dict[str, Any]:
    """Return a report from the fenced synthetic end-to-end smoke test."""

    return _run(seed, hidden, chunk_size)[1]


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(
        (
            json.dumps(
                value,
                ensure_ascii=True,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            + "\n"
        ).encode("ascii")
    )
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=2)
    args = parser.parse_args()
    output = args.output.resolve()
    if ".codex-tmp" not in {part.lower() for part in output.parts}:
        raise SystemExit("bcv2 synthetic output must be under .codex-tmp")
    if output.exists():
        raise SystemExit("synthetic output already exists")
    model, report = _run(args.seed, args.hidden, args.chunk_size)
    output.mkdir(parents=True)
    model_path = output / "model.eqx"
    report_path = output / "report.json"
    save_bcv2_checkpoint(model, model_path)
    report["model_file_sha256"] = sha256(model_path.read_bytes()).hexdigest()
    _write_json(report_path, report)
    print(json.dumps(report, ensure_ascii=True, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
