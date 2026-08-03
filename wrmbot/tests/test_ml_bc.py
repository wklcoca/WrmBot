from __future__ import annotations

import gzip
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

from wrmbot.ml import (
    CandidateBCModel,
    TensorizationError,
    collate_examples,
    load_checkpoint,
    save_checkpoint,
    tensorize_record,
    train_step,
)
from wrmbot.ml.bc import CANDIDATE_FEATURES, PLAN_TYPES, loss, select_plan
from wrmbot import CandidatePlan, Direction, PlanType, PrimitiveAction, RuleInput, CellView, Terrain


def _record(*, free: bool = False) -> dict:
    action = [1, 0, 0, 0, 0] if free else [0, 0, 0, 3, 0]
    return {
        "schema_version": 3,
        "ruleset_epoch": "modern-standard-1v1",
        "map_generation_epoch": "unknown_map_epoch",
        "replay_started_ms": None,
        "version_audit_sha256": "a" * 64,
        "exporter_fingerprint": "b" * 64,
        "replay_version": 19,
        "observation": [[["land", 0, 3, True], ["land", -1, 1, True]]],
        "observable_actions": [[1, 0, 0, 0, 0], [0, 0, 0, 3, 0]],
        "turn": 4,
        "player": 0,
        "candidates": [{
            "id": "candidate-1",
            "type": "free_action" if free else "expand",
            "target": [0, 1],
            "actions": [] if free else [action],
            "features": [[name, 0.0] for name in (
                "source_armies", "movable_armies", "capture_margin", "fog_type",
                "frontier_gain", "source_risk", "anchor_distance", "is_leaf",
                "target_armies", "target_value", "route_length", "threat_distance",
                "defense_margin",
            )],
        }],
        "matched_candidate_ids": [] if free else ["candidate-1"],
        "free_action_target": free,
        "teacher_action": action,
        "outcome": 1,
    }


def test_tensorization_uses_serialized_observable_mask_and_fixed_shapes() -> None:
    batch = tensorize_record(_record())
    assert batch.board.shape == (10, 24, 24)
    assert batch.candidate_features.shape[0] == 82
    assert batch.action_mask.shape == (9, 24, 24)
    assert batch.action_mask[4, 0, 0] == 1.0
    assert batch.action_mask[0].sum() == 1.0
    assert batch.action_target[4, 0, 0] == 1.0
    assert batch.candidate_features.shape[-1] == CANDIDATE_FEATURES
    # The first candidate is EXPAND: its one-hot plan slot and action presence
    # are explicit rather than inferred from the rule feature vector.
    assert batch.candidate_features[0, len(batch.candidate_features[0]) - 1] == 0.0
    assert sum(float(batch.candidate_features[0, 13 + i]) for i in range(len(PLAN_TYPES))) == 1.0


def test_tensorization_rejects_teacher_action_outside_mask() -> None:
    record = _record()
    record["teacher_action"] = [0, 0, 0, 0, 0]
    with pytest.raises(TensorizationError, match="teacher_action_outside_mask"):
        tensorize_record(record)


def test_model_loss_supports_free_action_and_multiple_examples(tmp_path: Path) -> None:
    batch = collate_examples([_record(), _record(free=True)])
    model = CandidateBCModel(key=jax.random.PRNGKey(0), hidden=16)
    values = loss(model, batch)
    assert all(bool(jnp.isfinite(value)) for value in (values.total, values.candidate, values.free_action, values.value))
    path = tmp_path / "bc.eqx"
    save_checkpoint(model, path)
    restored = load_checkpoint(CandidateBCModel(key=jax.random.PRNGKey(0), hidden=16), path)
    left = model(batch)
    right = restored(batch)
    assert max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(left, right)) <= 1e-6


def test_train_step_returns_finite_metrics() -> None:
    import optax

    batch = collate_examples([_record(), _record(free=True)])
    model = CandidateBCModel(key=jax.random.PRNGKey(0), hidden=16)
    optimizer = optax.adam(1e-3)
    state = optimizer.init(model)
    model, state, metrics = train_step(model, optimizer, state, batch)
    assert state is not None
    assert bool(jnp.isfinite(metrics.total))


def test_tensorization_rejects_oversized_board() -> None:
    record = _record()
    record["observation"] = [[['land', 0, 1, True]] * 25 for _ in range(25)]
    with pytest.raises(TensorizationError, match="unsupported_board_size"):
        tensorize_record(record)


def test_free_action_and_pass_sentinel_targets_are_positive() -> None:
    record = _record(free=True)
    record["candidates"].append({
        "id": "free-sentinel", "type": "free_action", "target": None,
        "actions": [], "features": [[name, 0.0] for name in (
            "source_armies", "movable_armies", "capture_margin", "fog_type",
            "frontier_gain", "source_risk", "anchor_distance", "is_leaf",
            "target_armies", "target_value", "route_length", "threat_distance",
        "defense_margin",
        )],
    })
    assert tensorize_record(record).positive_mask[1] == 1.0


def test_tensorization_uses_current_player_for_relative_owner() -> None:
    record = _record()
    record["player"] = 1
    batch = tensorize_record(record)
    # The serialized owner 0 is the opponent from player 1's view.
    assert batch.board[7, 0, 0] == -1.0


def test_tensorization_is_player_swap_equivariant() -> None:
    left = _record()
    right = _record()
    right["player"] = 1
    right["observation"] = [[
        ["land", 1, 3, True], ["land", -1, 1, True]
    ]]
    assert jnp.array_equal(
        tensorize_record(left).board, tensorize_record(right).board
    )
    assert jnp.array_equal(
        tensorize_record(left).global_features, tensorize_record(right).global_features
    )


def test_model_context_changes_candidate_logits() -> None:
    first = _record()
    second = _record()
    second["observation"] = [[
        ["land", 0, 30, True], ["land", -1, 1, True]
    ]]
    batch = collate_examples([first, second])
    model = CandidateBCModel(key=jax.random.PRNGKey(9), hidden=16)
    logits, _, _ = model(batch)
    assert not jnp.array_equal(logits[0], logits[1])


def test_tensorization_preserves_non_pass_action_target() -> None:
    record = _record(free=True)
    record["teacher_action"] = [0, 0, 0, 3, 0]
    record["observable_actions"] = [[1, 0, 0, 0, 0], [0, 0, 0, 3, 0]]
    batch = tensorize_record(record)
    assert batch.action_target[4, 0, 0] == 1.0
    assert batch.action_target[0, 0, 0] == 0.0


def test_select_plan_free_action_only_scores_observable_actions() -> None:
    board = ((CellView(Terrain.LAND, 0, 3, True),),)
    state = RuleInput(0, 0, board, frozenset({PrimitiveAction.pass_turn()}))
    free = CandidatePlan(PlanType.FREE_ACTION, (), "test", 0)
    action_logits = jnp.zeros((9, 24, 24)).at[4, 0, 0].set(100.0)
    selection = select_plan(state, (free,), jnp.asarray([1.0]), action_logits)
    assert selection.raw_action == PrimitiveAction.pass_turn()


def test_strict_smoke_step_reports_finite_gradients_and_parameters() -> None:
    import optax
    from wrmbot.ml import strict_train_step

    batch = collate_examples([_record(), _record(free=True)])
    model = CandidateBCModel(key=jax.random.PRNGKey(2), hidden=8)
    optimizer = optax.adam(1e-3)
    state = optimizer.init(model)
    result = strict_train_step(model, optimizer, state, batch)
    assert len(result) == 9
    assert all(bool(value) for value in result[-3:])
