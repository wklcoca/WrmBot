"""Small deterministic JAX/Equinox BC interface for candidate selection.

This is an offline interface smoke-test model, not the production strategy
network.  It consumes only serialized current observations and candidates.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any, Iterable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from wrmbot.rules import (
    CandidatePlan,
    Direction,
    FEATURE_ORDER,
    PlanSelection,
    PlanType,
    PrimitiveAction,
    RuleInput,
)

MAX_GRID = 24
MAX_OFFLINE_CANDIDATES = 82
CELL_CHANNELS = 10
# Keep the legacy board tensor shape for consumers of the v1 smoke interface.
# Spatial row/column channels live in ``board_positions`` below and are part of
# the model input, so position is no longer discarded by pooling.
POSITION_CHANNELS = 2
GLOBAL_FEATURES = 7
PLAN_TYPES = tuple(PlanType)
CANDIDATE_FEATURES = len(FEATURE_ORDER) + len(PLAN_TYPES) + 2 + 2 + 8


class TensorizationError(ValueError):
    """Stable fail-closed error for unsupported serialized examples."""


@dataclass(frozen=True, slots=True)
class BCBatch:
    board: Any
    board_positions: Any
    global_features: Any
    candidate_features: Any
    candidate_mask: Any
    positive_mask: Any
    free_action_target: Any
    action_mask: Any
    action_target: Any
    value_target: Any


def _finite(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise TensorizationError(f"invalid_{name}") from exc
    if not isfinite(result):
        raise TensorizationError(f"invalid_{name}")
    return result


def _action_index(action: list[int] | tuple[int, ...]) -> int:
    try:
        parsed = PrimitiveAction.from_vector(action)
    except (TypeError, ValueError) as exc:
        raise TensorizationError("invalid_action") from exc
    if parsed.is_pass:
        return 0
    # 1..8 are the eight full/split directional actions per cell.  The
    # action head remains 9x24x24 compatible with AverageJoe's protocol.
    return 1 + int(parsed.split) * 4 + int(parsed.direction)


def tensorize_record(record: dict[str, Any]) -> BCBatch:
    """Convert one schema-v3 label record into fixed-shape JAX arrays."""

    if record.get("schema_version") != 3:
        raise TensorizationError("unsupported_label_schema")
    for key in ("ruleset_epoch", "map_generation_epoch", "version_audit_sha256", "exporter_fingerprint"):
        value = record.get(key)
        if not isinstance(value, str) or not value:
            raise TensorizationError(f"invalid_{key}")
    for key in ("version_audit_sha256", "exporter_fingerprint"):
        if len(record[key]) != 64:
            raise TensorizationError(f"invalid_{key}")
    started_ms = record.get("replay_started_ms")
    if started_ms is not None and type(started_ms) is not int:
        raise TensorizationError("invalid_replay_started_ms")
    observation = record.get("observation")
    if not isinstance(observation, list) or not observation or len(observation) > MAX_GRID:
        raise TensorizationError("unsupported_board_size")
    height, width = len(observation), len(observation[0])
    if width == 0 or width > MAX_GRID or any(not isinstance(row, list) or len(row) != width for row in observation):
        raise TensorizationError("unsupported_board_size")

    board_np = np.zeros((CELL_CHANNELS, MAX_GRID, MAX_GRID), dtype=np.float32)
    positions_np = np.zeros((POSITION_CHANNELS, MAX_GRID, MAX_GRID), dtype=np.float32)
    player = record.get("player", 0)
    if type(player) is not int or player < 0:
        raise TensorizationError("invalid_player")
    for row, cells in enumerate(observation):
        for col, cell in enumerate(cells):
            if not isinstance(cell, list) or len(cell) != 4:
                raise TensorizationError("invalid_observation")
            terrain, owner, armies, visible = cell
            if type(visible) is not bool:
                raise TensorizationError("invalid_visibility")
            terrain_index = {"unknown": 0, "unknown_structure": 1, "land": 2, "mountain": 3, "city": 4, "general": 5}.get(terrain)
            if terrain_index is None:
                raise TensorizationError("invalid_terrain")
            if owner is not None and type(owner) is not int:
                raise TensorizationError("invalid_owner")
            if armies is not None and (type(armies) is not int or armies < 0):
                raise TensorizationError("invalid_armies")
            board_np[terrain_index, row, col] = 1.0
            board_np[6, row, col] = float(visible)
            relative_owner = (
                1.0 if owner == player else -1.0 if owner is not None and owner >= 0 else 0.0
            ) if visible else 0.0
            board_np[7, row, col] = relative_owner
            board_np[8, row, col] = min(float(armies or 0), 100.0) / 100.0
            board_np[9, row, col] = (row / MAX_GRID) + (col / MAX_GRID) / 2.0
            positions_np[0, row, col] = row / max(height - 1, 1)
            positions_np[1, row, col] = col / max(width - 1, 1)
    board = jnp.asarray(board_np)
    board_positions = jnp.asarray(positions_np)

    visible_cells = [c for row in observation for c in row if c[3]]
    own = sum(c[1] == player for c in visible_cells)
    armies_sum = sum(c[2] or 0 for c in visible_cells if c[1] == player)
    general = next((c for c in visible_cells if c[0] == "general" and c[1] == player), None)
    global_features = jnp.asarray([
        float(record.get("turn", 0)) / 2000.0,
        height / MAX_GRID, width / MAX_GRID,
        len(visible_cells) / (MAX_GRID * MAX_GRID),
        own / (MAX_GRID * MAX_GRID), min(armies_sum, 1000) / 1000.0,
        float(general[2] if general else 0) / 100.0,
    ], dtype=jnp.float32)

    candidates = record.get("candidates")
    if not isinstance(candidates, list) or len(candidates) > MAX_OFFLINE_CANDIDATES:
        raise TensorizationError("invalid_candidates")
    candidate_features_np = np.zeros(
        (MAX_OFFLINE_CANDIDATES, CANDIDATE_FEATURES), dtype=np.float32
    )
    candidate_mask_np = np.zeros((MAX_OFFLINE_CANDIDATES,), dtype=np.float32)
    positive_mask_np = np.zeros((MAX_OFFLINE_CANDIDATES,), dtype=np.float32)
    positive = set(record.get("matched_candidate_ids", []))
    for index, candidate in enumerate(candidates):
        if not isinstance(candidate, dict) or not isinstance(candidate.get("id"), str):
            raise TensorizationError("invalid_candidate")
        features = candidate.get("features")
        if not isinstance(features, list) or tuple(name for name, _ in features) != FEATURE_ORDER:
            raise TensorizationError("invalid_candidate_features")
        values = [_finite(value, "feature") for _, value in features]
        target = candidate.get("target") or [0, 0]
        if not isinstance(target, list) or len(target) != 2:
            raise TensorizationError("invalid_candidate_target")
        try:
            plan_type = PlanType(candidate.get("type"))
        except (TypeError, ValueError) as exc:
            raise TensorizationError("invalid_candidate_type") from exc
        actions = candidate.get("actions")
        if not isinstance(actions, list) or len(actions) > 1:
            raise TensorizationError("invalid_candidate_actions")
        action_present = bool(actions)
        action = actions[0] if actions else [1, 0, 0, 0, 0]
        target_present = candidate.get("target") is not None
        extra = [
            *[float(plan_type is item) for item in PLAN_TYPES],
            float(target[0]) / MAX_GRID, float(target[1]) / MAX_GRID,
            float(target_present), float(action_present),
            *_action_vector(action),
        ]
        candidate_features_np[index] = np.asarray(values + extra, dtype=np.float32)
        candidate_mask_np[index] = 1.0
        is_pass_target = (
            record.get("teacher_action") == [1, 0, 0, 0, 0]
            and candidate.get("type") == PlanType.PASS.value
        )
        positive_mask_np[index] = float(
            candidate["id"] in positive
            or is_pass_target
            or (
                bool(record.get("free_action_target"))
                and candidate.get("type") == PlanType.FREE_ACTION.value
            )
        )
    action = record.get("teacher_action")
    if not isinstance(action, list):
        raise TensorizationError("invalid_action")
    serialized_mask = record.get("observable_actions")
    if not isinstance(serialized_mask, list):
        raise TensorizationError("missing_action_mask")
    action_mask_np = np.zeros((9, MAX_GRID, MAX_GRID), dtype=np.float32)
    for candidate_action in serialized_mask:
        parsed_mask_action = PrimitiveAction.from_vector(candidate_action)
        if parsed_mask_action.is_pass:
            action_mask_np[0, 0, 0] = 1.0
        elif 0 <= parsed_mask_action.row < height and 0 <= parsed_mask_action.col < width:
            action_mask_np[
                _action_index(candidate_action), parsed_mask_action.row, parsed_mask_action.col
            ] = 1.0
    if float(action_mask_np[0].sum()) < 1.0:
        raise TensorizationError("action_mask_missing_pass")
    parsed = PrimitiveAction.from_vector(action)
    target_index = 0 if parsed.is_pass else _action_index(action)
    target_row, target_col = (0, 0) if parsed.is_pass else (parsed.row, parsed.col)
    if not (0 <= target_row < height and 0 <= target_col < width) or action_mask_np[target_index, target_row, target_col] != 1.0:
        raise TensorizationError("teacher_action_outside_mask")
    action_target_np = np.zeros((9, MAX_GRID, MAX_GRID), dtype=np.float32)
    action_target_np[target_index, target_row, target_col] = 1.0
    return BCBatch(board, board_positions, global_features,
                   jnp.asarray(candidate_features_np), jnp.asarray(candidate_mask_np),
                   jnp.asarray(positive_mask_np), jnp.asarray(float(record.get("free_action_target", False))),
                   jnp.asarray(action_mask_np), jnp.asarray(action_target_np),
                   jnp.asarray(float(record.get("outcome", 0) * 2 - 1)))


def rule_input_record(
    state: RuleInput,
    candidates: tuple[CandidatePlan, ...],
) -> dict[str, Any]:
    """Serialize one live :class:`RuleInput` for model inference.

    This is deliberately a teacher-free adapter.  It only materializes the
    current immutable observation, the candidates generated from it, and the
    observable action mask.  The placeholder teacher fields exist solely to
    reuse the checked schema-v3 tensorizer; they are never used by inference.
    """

    if not isinstance(state, RuleInput):
        raise TypeError("state must be RuleInput")
    if type(candidates) is not tuple:
        raise TypeError("candidates must be a tuple")
    observation = [
        [
            [
                cell.terrain.value,
                cell.owner if cell.visible else None,
                cell.armies if cell.visible else None,
                cell.visible,
            ]
            for cell in row
        ]
        for row in state.board
    ]
    serialized_candidates: list[dict[str, Any]] = []
    for candidate in candidates:
        if not isinstance(candidate, CandidatePlan):
            raise TypeError("candidates must contain CandidatePlan values")
        serialized_candidates.append({
            "id": candidate.plan_id,
            "type": candidate.plan_type.value,
            "target": list(candidate.target) if candidate.target is not None else None,
            "actions": [list(action.as_vector()) for action in candidate.actions],
            "features": [[name, value] for name, value in candidate.features],
        })
    pass_id = next(
        (candidate.plan_id for candidate in candidates
         if candidate.plan_type is PlanType.PASS),
        None,
    )
    return {
        "schema_version": 3,
        "ruleset_epoch": "online-observation",
        "map_generation_epoch": "unknown_map_epoch",
        "replay_started_ms": None,
        "version_audit_sha256": "0" * 64,
        "exporter_fingerprint": "0" * 64,
        "observation": observation,
        "observable_actions": [
            list(action.as_vector())
            for action in sorted(state.observable_actions, key=PrimitiveAction.as_vector)
        ],
        "turn": state.turn,
        "player": state.player_id,
        "candidates": serialized_candidates,
        "matched_candidate_ids": [pass_id] if pass_id is not None else [],
        "free_action_target": False,
        "teacher_action": list(PrimitiveAction.pass_turn().as_vector()),
        "outcome": 1,
    }


def tensorize_rule_input(
    state: RuleInput,
    candidates: tuple[CandidatePlan, ...],
) -> BCBatch:
    """Build a single-example batch for online policy inference."""

    return collate_examples((rule_input_record(state, candidates),))


def _action_vector(action: list[int]) -> list[float]:
    parsed = PrimitiveAction.from_vector(action)
    if parsed.is_pass:
        return [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    direction = [float(parsed.direction is item) for item in Direction]
    return [0.0, parsed.row / MAX_GRID, parsed.col / MAX_GRID, *direction, float(parsed.split)]


def collate_examples(records: Iterable[dict[str, Any]]) -> BCBatch:
    batches = [tensorize_record(record) for record in records]
    if not batches:
        raise TensorizationError("empty_batch")
    return BCBatch(*(jnp.stack([getattr(item, field) for item in batches]) for field in BCBatch.__dataclass_fields__))


class CandidateBCModel(eqx.Module):
    board_proj: eqx.nn.Linear
    global_proj: eqx.nn.Linear
    candidate_proj: eqx.nn.Linear
    interaction: eqx.nn.Linear
    candidate_head: eqx.nn.Linear
    action_head: eqx.nn.Linear
    value_head: eqx.nn.Linear
    hidden: int = eqx.field(static=True)

    def __init__(self, *, hidden: int = 32, key: Any):
        k1, k2, k3, k4, k5, k6, k7 = jax.random.split(key, 7)
        self.hidden = hidden
        self.board_proj = eqx.nn.Linear(
            CELL_CHANNELS * MAX_GRID * MAX_GRID + POSITION_CHANNELS * MAX_GRID * MAX_GRID,
            hidden,
            key=k1,
        )
        self.global_proj = eqx.nn.Linear(GLOBAL_FEATURES, hidden, key=k2)
        self.candidate_proj = eqx.nn.Linear(CANDIDATE_FEATURES, hidden, key=k3)
        self.interaction = eqx.nn.Linear(hidden * 2, hidden, key=k4)
        self.candidate_head = eqx.nn.Linear(hidden, 1, key=k5)
        self.action_head = eqx.nn.Linear(hidden, 9 * MAX_GRID * MAX_GRID, key=k6)
        self.value_head = eqx.nn.Linear(hidden, 1, key=k7)

    def __call__(self, batch: BCBatch) -> tuple[Any, Any, Any]:
        board = jnp.concatenate(
            [batch.board.reshape(batch.board.shape[0], -1),
             batch.board_positions.reshape(batch.board_positions.shape[0], -1)],
            axis=-1,
        )
        trunk = jax.nn.tanh(
            jax.vmap(self.board_proj)(board)
            + jax.vmap(self.global_proj)(batch.global_features)
        )
        candidates = jax.vmap(jax.vmap(self.candidate_proj))(batch.candidate_features)
        context = jnp.broadcast_to(
            trunk[:, None, :], candidates.shape[:-1] + (trunk.shape[-1],)
        )
        interactions = jax.vmap(jax.vmap(self.interaction))(
            jnp.concatenate([candidates, context], axis=-1)
        )
        logits = jax.vmap(jax.vmap(self.candidate_head))(
            jax.nn.tanh(interactions)
        ).squeeze(-1)
        action_logits = jax.vmap(self.action_head)(trunk).reshape(
            -1, 9, MAX_GRID, MAX_GRID
        )
        value = jax.vmap(self.value_head)(trunk).squeeze(-1)
        return logits, action_logits, value


@dataclass(frozen=True, slots=True)
class BCLoss:
    total: Any
    candidate: Any
    free_action: Any
    value: Any


def loss(model: CandidateBCModel, batch: BCBatch) -> BCLoss:
    logits, action_logits, values = model(batch)
    masked = jnp.where(batch.candidate_mask > 0, logits, -1e9)
    log_probs = jax.nn.log_softmax(masked)
    positive_mass = jnp.sum(jnp.where(batch.positive_mask > 0, jnp.exp(log_probs), 0.0), axis=-1)
    candidate_loss = -jnp.mean(jnp.log(jnp.maximum(positive_mass, 1e-8)))
    action_log_probs = jax.nn.log_softmax(jnp.where(batch.action_mask > 0, action_logits, -1e9).reshape(action_logits.shape[0], -1))
    action_targets = jnp.argmax(batch.action_target.reshape(batch.action_target.shape[0], -1), axis=-1)
    selected_action_log_probs = action_log_probs[jnp.arange(action_targets.shape[0]), action_targets]
    free_weights = batch.free_action_target
    free_loss = -jnp.sum(free_weights * selected_action_log_probs) / jnp.maximum(jnp.sum(free_weights), 1.0)
    value_loss = jnp.mean((values - batch.value_target) ** 2)
    return BCLoss(candidate_loss + free_loss + value_loss, candidate_loss, free_loss, value_loss)


def save_checkpoint(model: CandidateBCModel, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    eqx.tree_serialise_leaves(str(path), model)


def load_checkpoint(model: CandidateBCModel, path: str | Path) -> CandidateBCModel:
    return eqx.tree_deserialise_leaves(str(path), model)


def train_step(model: CandidateBCModel, optimizer: Any, optimizer_state: Any, batch: BCBatch):
    """Run one deterministic eager BC update for offline smoke tests."""

    def objective(current: CandidateBCModel):
        return loss(current, batch).total

    _, gradients = eqx.filter_value_and_grad(objective)(model)
    updates, optimizer_state = optimizer.update(
        gradients, optimizer_state, eqx.filter(model, eqx.is_array)
    )
    model = eqx.apply_updates(model, updates)
    return model, optimizer_state, loss(model, batch)


def strict_train_step(model: CandidateBCModel, optimizer: Any, optimizer_state: Any, batch: BCBatch):
    """JIT-compiled smoke step with finite-value evidence."""

    @eqx.filter_jit
    def _step(current: CandidateBCModel, state: Any, *arrays: Any):
        current_batch = BCBatch(*arrays)

        def objective(value: CandidateBCModel):
            return loss(value, current_batch).total

        before = loss(current, current_batch)
        _, gradients = eqx.filter_value_and_grad(objective)(current)
        gradient_leaves = jax.tree_util.tree_leaves(eqx.filter(gradients, eqx.is_array))
        gradient_finite = jnp.all(jnp.stack([jnp.all(jnp.isfinite(item)) for item in gradient_leaves]))
        updates, new_state = optimizer.update(
            gradients, state, eqx.filter(current, eqx.is_array)
        )
        updated = eqx.apply_updates(current, updates)
        parameter_leaves = jax.tree_util.tree_leaves(eqx.filter(updated, eqx.is_array))
        parameter_finite = jnp.all(jnp.stack([jnp.all(jnp.isfinite(item)) for item in parameter_leaves]))
        after = loss(updated, current_batch)
        losses_finite = jnp.all(jnp.stack([
            jnp.isfinite(before.total),
            jnp.isfinite(before.candidate),
            jnp.isfinite(before.free_action),
            jnp.isfinite(before.value),
            jnp.isfinite(after.total),
            jnp.isfinite(after.candidate),
            jnp.isfinite(after.free_action),
            jnp.isfinite(after.value),
        ]))
        return (
            updated, new_state,
            after.total, after.candidate, after.free_action, after.value,
            losses_finite, gradient_finite, parameter_finite,
        )

    return _step(model, optimizer_state, *(getattr(batch, field) for field in BCBatch.__dataclass_fields__))


def strict_train_loop(
    model: CandidateBCModel,
    optimizer: Any,
    optimizer_state: Any,
    batch: BCBatch,
    steps: int,
):
    """Run a deterministic strict smoke loop inside one JAX scan."""

    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    arrays = tuple(getattr(batch, field) for field in BCBatch.__dataclass_fields__)

    @eqx.filter_jit
    def _loop(current: CandidateBCModel, state: Any, *values: Any):
        current_batch = BCBatch(*values)

        def body(carry, _):
            current_model, current_state = carry

            def objective(value: CandidateBCModel):
                return loss(value, current_batch).total

            before = loss(current_model, current_batch)
            _, gradients = eqx.filter_value_and_grad(objective)(current_model)
            gradient_leaves = jax.tree_util.tree_leaves(eqx.filter(gradients, eqx.is_array))
            gradient_finite = jnp.all(jnp.stack([jnp.all(jnp.isfinite(item)) for item in gradient_leaves]))
            updates, next_state = optimizer.update(
                gradients, current_state, eqx.filter(current_model, eqx.is_array)
            )
            updated = eqx.apply_updates(current_model, updates)
            parameter_leaves = jax.tree_util.tree_leaves(eqx.filter(updated, eqx.is_array))
            parameter_finite = jnp.all(jnp.stack([jnp.all(jnp.isfinite(item)) for item in parameter_leaves]))
            after = loss(updated, current_batch)
            losses_finite = jnp.all(jnp.stack([
                jnp.isfinite(before.total), jnp.isfinite(before.candidate),
                jnp.isfinite(before.free_action), jnp.isfinite(before.value),
                jnp.isfinite(after.total), jnp.isfinite(after.candidate),
                jnp.isfinite(after.free_action), jnp.isfinite(after.value),
            ]))
            return (updated, next_state), jnp.asarray(
                [losses_finite, gradient_finite, parameter_finite], dtype=jnp.bool_
            )

        (final_model, final_state), finite_history = jax.lax.scan(
            body, (current, state), xs=None, length=steps
        )
        finite = jnp.all(finite_history, axis=0)
        final_loss = loss(final_model, current_batch)
        return (
            final_model, final_state,
            final_loss.total, final_loss.candidate, final_loss.free_action, final_loss.value,
            finite[0], finite[1], finite[2],
        )

    return _loop(model, optimizer_state, *arrays)


def select_plan(
    state: RuleInput,
    candidates: tuple[CandidatePlan, ...],
    candidate_logits: Any,
    action_logits: Any,
) -> PlanSelection:
    """Turn masked model outputs into the existing execution contract.

    Ties are resolved by candidate order and action vector order.  The caller
    still passes the result through :class:`PlanExecutor` for final checks.
    """

    if len(candidates) == 0 or len(candidate_logits) < len(candidates):
        raise TensorizationError("invalid_model_candidate_output")
    ranked = sorted(
        range(len(candidates)),
        key=lambda index: (-float(candidate_logits[index]), candidates[index].plan_id),
    )
    candidate = candidates[ranked[0]]
    if candidate.plan_type is not PlanType.FREE_ACTION:
        return PlanSelection(candidate, state.turn, state.player_id)
    if tuple(action_logits.shape) != (9, MAX_GRID, MAX_GRID):
        raise TensorizationError("invalid_model_action_output")
    legal = sorted(state.observable_actions, key=PrimitiveAction.as_vector)
    if not legal:
        raise TensorizationError("empty_observable_action_mask")
    scored = []
    for action in legal:
        if action.is_pass:
            score = float(action_logits[0, 0, 0])
        else:
            channel = _action_index(action.as_vector())
            if action.row >= MAX_GRID or action.col >= MAX_GRID:
                continue
            score = float(action_logits[channel, action.row, action.col])
        scored.append((-score, action.as_vector(), action))
    if not scored:
        raise TensorizationError("no_model_legal_action")
    return PlanSelection(
        candidate, state.turn, state.player_id,
        min(scored, key=lambda item: (item[0], item[1]))[2],
    )
