"""Causal belief and recurrent BC-v1 building blocks.

BC-v1 consumes only the current observation, the previous executed action,
and a deterministic cache of previously visible facts. It deliberately does
not predict hidden movement, growth, ownership, or armies.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, Iterable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from wrmbot.rules import Direction, PrimitiveAction

from .bc import (
    BCBatch,
    BCLoss,
    CANDIDATE_FEATURES,
    CELL_CHANNELS,
    GLOBAL_FEATURES,
    MAX_GRID,
    MAX_OFFLINE_CANDIDATES,
    POSITION_CHANNELS,
    TensorizationError,
    tensorize_record,
)
from .bcv0 import LOSS_WEIGHTS


BCV1_MODEL_CONFIG_VERSION = 1
BELIEF_CHANNELS = 14
PREVIOUS_ACTION_FEATURES = 9
TBPTT_STEPS = 32


@dataclass(frozen=True, slots=True)
class BCV1Sequence:
    """One chronological teacher perspective, including any burn-in prefix."""

    batch: BCBatch
    belief_grid: Any
    previous_action: Any
    step_mask: Any
    loss_mask: Any
    episode_start: Any
    key: tuple[str, int, str]
    target_start: int

    @property
    def length(self) -> int:
        return int(self.step_mask.shape[0])


@dataclass(frozen=True, slots=True)
class BCV1SequenceBatch:
    """Padded batch-major recurrent training tensors."""

    batch: BCBatch
    belief_grid: Any
    previous_action: Any
    step_mask: Any
    loss_mask: Any
    episode_start: Any


# Runtime-only padding keeps the number of JAX/XLA temporal shapes bounded.
# It is applied after the frozen sampler has produced a batch, so it is not
# serialized into a sequence plan and cannot change sample selection or loss
# denominators.
BCV1_COMPILE_TIME_BUCKET = 256


def compile_time_bucket(length: int) -> int:
    """Return the stable runtime padding bucket for one sequence length."""

    if type(length) is not int or length < 1:
        raise ValueError("sequence length must be positive")
    bucket = max(BCV1_COMPILE_TIME_BUCKET, TBPTT_STEPS)
    return ((max(length, bucket) + bucket - 1) // bucket) * bucket


def initial_belief_grid() -> Any:
    """Return an empty 14-channel belief before the first observation."""

    return jnp.zeros(
        (BELIEF_CHANNELS, MAX_GRID, MAX_GRID), dtype=jnp.float32
    )


def _validate_board_tensor(board: Any) -> None:
    if getattr(board, "shape", None) != (
        CELL_CHANNELS,
        MAX_GRID,
        MAX_GRID,
    ):
        raise TensorizationError("invalid_belief_board_shape")


def update_belief_grid(
    previous: Any,
    board: Any,
    *,
    turn_delta: int,
    reset: bool = False,
) -> Any:
    """Update last-visible facts using a tensorized current observation only."""

    if getattr(previous, "shape", None) != (
        BELIEF_CHANNELS,
        MAX_GRID,
        MAX_GRID,
    ):
        raise TensorizationError("invalid_belief_shape")
    _validate_board_tensor(board)
    if type(turn_delta) is not int or turn_delta < 0:
        raise TensorizationError("invalid_belief_turn_delta")
    if type(reset) is not bool:
        raise TypeError("reset must be bool")

    board = jnp.asarray(board, dtype=jnp.float32)
    prior = (
        initial_belief_grid()
        if reset
        else jnp.asarray(previous, dtype=jnp.float32)
    )
    if not bool(jnp.all(jnp.isfinite(board))) or not bool(
        jnp.all(jnp.isfinite(prior))
    ):
        raise TensorizationError("non_finite_belief_input")
    valid = jnp.sum(board[:6], axis=0) > 0.5
    visible = jnp.logical_and(valid, board[6] > 0.5)
    if bool(
        jnp.any(
            jnp.logical_and(
                visible, jnp.sum(board[2:6], axis=0) < 0.5
            )
        )
    ):
        raise TensorizationError("visible_cell_has_unknown_terrain")
    was_seen = prior[1] > 0.5
    seen = jnp.logical_or(was_seen, visible)

    result = jnp.zeros_like(prior)
    result = result.at[0].set(valid.astype(jnp.float32))
    result = result.at[1].set(seen.astype(jnp.float32))
    result = result.at[2].set(visible.astype(jnp.float32))

    exact_terrain = board[2:6]
    prior_exact = prior[3:7]
    retained_exact = jnp.where(visible[None, ...], exact_terrain, prior_exact)
    retained_exact = retained_exact * valid[None, ...]
    result = result.at[3:7].set(retained_exact)
    exact_known = jnp.sum(retained_exact, axis=0) > 0.5
    observed_unknown_structure = board[1] > 0.5
    retained_unknown_structure = jnp.where(
        visible,
        False,
        jnp.logical_or(
            prior[7] > 0.5,
            jnp.logical_and(observed_unknown_structure, ~exact_known),
        ),
    )
    result = result.at[7].set(
        jnp.logical_and(valid, retained_unknown_structure).astype(jnp.float32)
    )

    mountain = board[3] > 0.5
    owner_known_now = jnp.logical_and(visible, ~mountain)
    relative_owner = board[7]
    owner_now = jnp.stack(
        [
            jnp.logical_and(owner_known_now, relative_owner > 0.5),
            jnp.logical_and(owner_known_now, relative_owner < -0.5),
            jnp.logical_and(owner_known_now, jnp.abs(relative_owner) <= 0.5),
        ]
    ).astype(jnp.float32)
    retained_owner = jnp.where(
        visible[None, ...], owner_now, prior[8:11]
    ) * valid[None, ...]
    retained_owner_known = jnp.where(
        visible, owner_known_now, prior[11] > 0.5
    )
    result = result.at[8:11].set(retained_owner)
    result = result.at[11].set(
        jnp.logical_and(valid, retained_owner_known).astype(jnp.float32)
    )

    retained_armies = jnp.where(visible, board[8], prior[12])
    result = result.at[12].set(retained_armies * valid)
    age_increment = float(turn_delta) / 128.0
    age = jnp.where(
        visible,
        0.0,
        jnp.where(
            was_seen,
            jnp.minimum(prior[13] + age_increment, 1.0),
            1.0,
        ),
    )
    result = result.at[13].set(age * valid)
    return result


def encode_previous_action(action: PrimitiveAction | None) -> Any:
    """Encode the action executed before the current observation."""

    value = np.zeros((PREVIOUS_ACTION_FEATURES,), dtype=np.float32)
    if action is None:
        value[8] = 1.0
    elif not isinstance(action, PrimitiveAction):
        raise TypeError("action must be PrimitiveAction or None")
    elif action.is_pass:
        value[0] = 1.0
    else:
        value[1] = action.row / MAX_GRID
        value[2] = action.col / MAX_GRID
        value[3 + int(action.direction)] = 1.0
        value[7] = float(action.split)
    return jnp.asarray(value)


def _input_only_record(record: dict[str, Any]) -> dict[str, Any]:
    """Whitelist observable fields and neutralize every current target."""

    if not isinstance(record, dict):
        raise TensorizationError("invalid_sequence_record")
    observation = record.get("observation")
    if not isinstance(observation, list):
        raise TensorizationError("invalid_observation")
    sanitized_observation: list[list[list[Any]]] = []
    for row in observation:
        if not isinstance(row, list):
            raise TensorizationError("invalid_observation")
        sanitized_row: list[list[Any]] = []
        for cell in row:
            if not isinstance(cell, list) or len(cell) != 4:
                raise TensorizationError("invalid_observation")
            terrain, owner, armies, visible = cell
            if type(visible) is not bool:
                raise TensorizationError("invalid_visibility")
            sanitized_row.append(
                [terrain, owner if visible else None, armies if visible else None, visible]
            )
        sanitized_observation.append(sanitized_row)
    safe = {
        key: record.get(key)
        for key in (
            "schema_version",
            "ruleset_epoch",
            "map_generation_epoch",
            "replay_started_ms",
            "version_audit_sha256",
            "exporter_fingerprint",
            "turn",
            "player",
            "observable_actions",
            "candidates",
        )
    }
    safe.update(
        {
            "observation": sanitized_observation,
            "matched_candidate_ids": [],
            "free_action_target": False,
            "teacher_action": [1, 0, 0, 0, 0],
            "outcome": 1,
        }
    )
    return safe


def tensorize_observation_record(record: dict[str, Any]) -> BCBatch:
    """Tensorize an input without reading current supervision fields."""

    return tensorize_record(_input_only_record(record))


def _stack_batches(items: list[BCBatch]) -> BCBatch:
    return BCBatch(
        *(
            jnp.stack([getattr(item, field) for item in items])
            for field in BCBatch.__dataclass_fields__
        )
    )


def build_bcv1_sequence(
    records: Iterable[dict[str, Any]],
    *,
    target_start: int = 0,
    target_stop: int | None = None,
    excluded_indices: frozenset[int] = frozenset(),
    supervised_intervals: tuple[tuple[int, int], ...] | None = None,
) -> BCV1Sequence:
    """Build one causal sequence, retaining turn-zero burn-in."""

    values = tuple(records)
    if not values:
        raise TensorizationError("empty_sequence")
    if type(target_start) is not int or target_start < 0:
        raise TensorizationError("invalid_sequence_target_start")
    if target_stop is None:
        target_stop = len(values)
    if type(target_stop) is not int or not target_start < target_stop <= len(values):
        raise TensorizationError("invalid_sequence_target_stop")
    if type(excluded_indices) is not frozenset or any(
        type(index) is not int or index < 0 or index >= target_stop
        for index in excluded_indices
    ):
        raise TensorizationError("invalid_sequence_exclusions")
    if supervised_intervals is not None:
        previous_stop = -1
        for interval in supervised_intervals:
            if (
                not isinstance(interval, tuple)
                or len(interval) != 2
                or type(interval[0]) is not int
                or type(interval[1]) is not int
                or not 0 <= interval[0] < interval[1] <= target_stop
                or interval[0] < previous_stop
            ):
                raise TensorizationError("invalid_supervised_intervals")
            previous_stop = interval[1]
        selected = frozenset(
            index
            for start, stop in supervised_intervals
            for index in range(start, stop)
        )
        if selected & excluded_indices:
            raise TensorizationError("supervised_interval_contains_excluded_frame")
    else:
        selected = frozenset(
            index for index in range(target_start, target_stop)
            if index not in excluded_indices
        )

    first = values[0]
    key = (
        first.get("replay_id"),
        first.get("teacher_player_id"),
        first.get("teacher_role"),
    )
    if (
        not isinstance(key[0], str)
        or type(key[1]) is not int
        or not isinstance(key[2], str)
    ):
        raise TensorizationError("invalid_sequence_identity")
    if first.get("turn") != 0:
        raise TensorizationError("sequence_missing_turn_zero")

    batches: list[BCBatch] = []
    beliefs: list[Any] = []
    previous_actions: list[Any] = []
    belief = initial_belief_grid()
    previous_action: PrimitiveAction | None = None
    last_turn = -1
    for index, record in enumerate(values[:target_stop]):
        record_key = (
            record.get("replay_id"),
            record.get("teacher_player_id"),
            record.get("teacher_role"),
        )
        if record_key != key:
            raise TensorizationError("sequence_identity_changed")
        turn = record.get("turn")
        if type(turn) is not int or turn != last_turn + 1:
            raise TensorizationError("sequence_turn_discontinuity")
        observable = tensorize_observation_record(record)
        supervised = (
            observable if index in excluded_indices else tensorize_record(record)
        )
        # Labels outside the selected supervision union still need to be
        # materialized for causal history, but are not valid loss targets.
        # Keep the original target on selected, non-excluded frames only so
        # the batch invariant free_action_target <= step_mask * loss_mask is
        # true before the compiled training path sees the sequence.
        free_action_target = (
            supervised.free_action_target
            if index in selected and index not in excluded_indices
            else jnp.asarray(0.0, dtype=jnp.float32)
        )
        batch = BCBatch(
            observable.board,
            observable.board_positions,
            observable.global_features,
            observable.candidate_features,
            observable.candidate_mask,
            supervised.positive_mask,
            free_action_target,
            observable.action_mask,
            supervised.action_target,
            supervised.value_target,
        )
        belief = update_belief_grid(
            belief,
            batch.board,
            turn_delta=0 if last_turn < 0 else turn - last_turn,
            reset=index == 0,
        )
        batches.append(batch)
        beliefs.append(belief)
        previous_actions.append(encode_previous_action(previous_action))
        try:
            previous_action = PrimitiveAction.from_vector(record["teacher_action"])
        except (KeyError, TypeError, ValueError) as exc:
            raise TensorizationError("invalid_sequence_teacher_action") from exc
        last_turn = turn

    length = len(batches)
    loss_mask = np.zeros((length,), dtype=np.float32)
    for index in selected:
        if index < length and index not in excluded_indices:
            loss_mask[index] = 1.0
    episode_start = np.zeros((length,), dtype=np.float32)
    episode_start[0] = 1.0
    return BCV1Sequence(
        _stack_batches(batches),
        jnp.stack(beliefs),
        jnp.stack(previous_actions),
        jnp.ones((length,), dtype=jnp.float32),
        jnp.asarray(loss_mask),
        jnp.asarray(episode_start),
        key,  # type: ignore[arg-type]
        target_start,
    )


def _pad(value: Any, target: int) -> Any:
    amount = target - int(value.shape[0])
    if amount < 0:
        raise TensorizationError("invalid_sequence_padding")
    return jnp.pad(value, ((0, amount),) + ((0, 0),) * (value.ndim - 1))


def collate_bcv1_sequences(
    sequences: Iterable[BCV1Sequence],
    *,
    pad_to_multiple: int = 1,
    batch_size: int | None = None,
) -> BCV1SequenceBatch:
    values = tuple(sequences)
    if not values:
        raise TensorizationError("empty_sequence_batch")
    if type(pad_to_multiple) is not int or pad_to_multiple < 1:
        raise TensorizationError("invalid_sequence_padding_multiple")
    if batch_size is None:
        batch_size = len(values)
    if type(batch_size) is not int or batch_size < len(values):
        raise TensorizationError("invalid_sequence_batch_size")
    maximum = max(item.length for item in values)
    maximum = ((maximum + pad_to_multiple - 1) // pad_to_multiple) * pad_to_multiple

    def padded_rows(field: str, *, parent: str | None = None) -> Any:
        rows = [
            _pad(
                getattr(item.batch, field) if parent == "batch" else getattr(item, field),
                maximum,
            )
            for item in values
        ]
        empty = jnp.zeros_like(rows[0])
        rows.extend(empty for _ in range(batch_size - len(rows)))
        return jnp.stack(rows)

    batch = BCBatch(
        *(
            padded_rows(field, parent="batch")
            for field in BCBatch.__dataclass_fields__
        )
    )
    return BCV1SequenceBatch(
        batch,
        padded_rows("belief_grid"),
        padded_rows("previous_action"),
        padded_rows("step_mask"),
        padded_rows("loss_mask"),
        padded_rows("episode_start"),
    )


def pad_bcv1_sequence_batch(
    batch: BCV1SequenceBatch,
    *,
    pad_to_length: int,
) -> BCV1SequenceBatch:
    """Pad only the runtime time axis while preserving every mask and target."""

    if type(pad_to_length) is not int or pad_to_length < 1:
        raise TensorizationError("invalid_runtime_padding_length")
    current = int(batch.step_mask.shape[1])
    if pad_to_length < current:
        raise TensorizationError("runtime_padding_length_too_small")

    def pad(value: Any) -> Any:
        if getattr(value, "ndim", 0) < 2 or int(value.shape[1]) != current:
            raise TensorizationError("runtime_batch_time_axis_mismatch")
        amount = pad_to_length - current
        return jnp.pad(
            value,
            ((0, 0), (0, amount)) + ((0, 0),) * (value.ndim - 2),
        )

    return BCV1SequenceBatch(
        BCBatch(
            *(pad(getattr(batch.batch, field)) for field in BCBatch.__dataclass_fields__)
        ),
        pad(batch.belief_grid),
        pad(batch.previous_action),
        pad(batch.step_mask),
        pad(batch.loss_mask),
        pad(batch.episode_start),
    )


class BCV1Model(eqx.Module):
    """A 32-wide spatial encoder with one causal 32-wide GRU."""

    current_in: eqx.nn.Conv2d
    current_res: eqx.nn.Conv2d
    belief_in: eqx.nn.Conv2d
    belief_res: eqx.nn.Conv2d
    global_proj: eqx.nn.Linear
    previous_action_proj: eqx.nn.Linear
    frame_proj: eqx.nn.Linear
    gru: eqx.nn.GRUCell
    candidate_proj: eqx.nn.Linear
    interaction: eqx.nn.Linear
    candidate_head: eqx.nn.Linear
    action_context: eqx.nn.Linear
    action_head: eqx.nn.Conv2d
    value_head: eqx.nn.Linear
    hidden: int = eqx.field(static=True)

    def __init__(self, *, hidden: int = 32, key: Any):
        if hidden != 32:
            raise ValueError("BC-v1 spatial and GRU hidden size must be 32")
        keys = jax.random.split(key, 14)
        self.hidden = hidden
        self.current_in = eqx.nn.Conv2d(
            CELL_CHANNELS + POSITION_CHANNELS,
            hidden,
            kernel_size=3,
            padding=1,
            key=keys[0],
        )
        self.current_res = eqx.nn.Conv2d(
            hidden, hidden, kernel_size=3, padding=1, key=keys[1]
        )
        self.belief_in = eqx.nn.Conv2d(
            BELIEF_CHANNELS,
            hidden,
            kernel_size=3,
            padding=1,
            key=keys[2],
        )
        self.belief_res = eqx.nn.Conv2d(
            hidden, hidden, kernel_size=3, padding=1, key=keys[3]
        )
        self.global_proj = eqx.nn.Linear(GLOBAL_FEATURES, hidden, key=keys[4])
        self.previous_action_proj = eqx.nn.Linear(
            PREVIOUS_ACTION_FEATURES, hidden, key=keys[5]
        )
        self.frame_proj = eqx.nn.Linear(hidden * 4, hidden, key=keys[6])
        self.gru = eqx.nn.GRUCell(hidden, hidden, key=keys[7])
        self.candidate_proj = eqx.nn.Linear(
            CANDIDATE_FEATURES, hidden, key=keys[8]
        )
        self.interaction = eqx.nn.Linear(hidden * 2, hidden, key=keys[9])
        self.candidate_head = eqx.nn.Linear(hidden, 1, key=keys[10])
        self.action_context = eqx.nn.Linear(hidden, hidden, key=keys[11])
        self.action_head = eqx.nn.Conv2d(
            hidden, 9, kernel_size=1, key=keys[12]
        )
        self.value_head = eqx.nn.Linear(hidden, 1, key=keys[13])

    def step(
        self,
        batch: BCBatch,
        belief_grid: Any,
        hidden: Any,
        previous_action: Any,
    ) -> tuple[Any, Any, Any, Any]:
        current_input = jnp.concatenate([batch.board, batch.board_positions])
        current = jax.nn.tanh(self.current_in(current_input))
        current = jax.nn.tanh(current + self.current_res(current))
        belief = jax.nn.tanh(self.belief_in(belief_grid))
        belief = jax.nn.tanh(belief + self.belief_res(belief))
        spatial = jax.nn.tanh(current + belief)
        frame = jax.nn.tanh(
            self.frame_proj(
                jnp.concatenate(
                    [
                        jnp.mean(current, axis=(1, 2)),
                        jnp.mean(belief, axis=(1, 2)),
                        self.global_proj(batch.global_features),
                        self.previous_action_proj(previous_action),
                    ]
                )
            )
        )
        next_hidden = self.gru(frame, hidden)
        candidates = jax.vmap(self.candidate_proj)(batch.candidate_features)
        context = jnp.broadcast_to(next_hidden, candidates.shape)
        interactions = jax.vmap(self.interaction)(
            jnp.concatenate([candidates, context], axis=-1)
        )
        candidate_logits = jax.vmap(self.candidate_head)(
            jax.nn.tanh(interactions)
        ).squeeze(-1)
        action_features = jax.nn.tanh(
            spatial + self.action_context(next_hidden)[:, None, None]
        )
        action_logits = self.action_head(action_features)
        value = self.value_head(next_hidden).squeeze()
        return candidate_logits, action_logits, value, next_hidden


def bcv1_step_batched(
    model: BCV1Model,
    batch: BCBatch,
    belief_grid: Any,
    hidden: Any,
    previous_action: Any,
) -> tuple[Any, Any, Any, Any]:
    """Run one recurrent step with an explicit leading batch dimension."""

    expected_ndim = {
        "board": 4,
        "board_positions": 4,
        "global_features": 2,
        "candidate_features": 3,
        "candidate_mask": 2,
        "positive_mask": 2,
        "free_action_target": 1,
        "action_mask": 4,
        "action_target": 4,
        "value_target": 1,
    }
    sizes: set[int] = set()
    for field, ndim in expected_ndim.items():
        value = getattr(batch, field)
        if getattr(value, "ndim", None) != ndim:
            raise TensorizationError(f"invalid_bcv1_online_{field}_shape")
        sizes.add(int(value.shape[0]))
    if len(sizes) != 1 or not sizes or next(iter(sizes)) < 1:
        raise TensorizationError("invalid_bcv1_online_batch_shape")
    batch_size = next(iter(sizes))
    if getattr(belief_grid, "shape", None) != (
        batch_size,
        BELIEF_CHANNELS,
        MAX_GRID,
        MAX_GRID,
    ):
        raise TensorizationError("invalid_bcv1_online_belief_shape")
    if getattr(hidden, "shape", None) != (batch_size, model.hidden):
        raise TensorizationError("invalid_bcv1_online_hidden_shape")
    if getattr(previous_action, "shape", None) != (
        batch_size,
        PREVIOUS_ACTION_FEATURES,
    ):
        raise TensorizationError("invalid_bcv1_online_previous_action_shape")

    def run_one(*values: Any) -> tuple[Any, Any, Any, Any]:
        current = BCBatch(*values[: len(BCBatch.__dataclass_fields__)])
        belief, recurrent, previous = values[-3:]
        return model.step(current, belief, recurrent, previous)

    return jax.vmap(run_one)(
        *(getattr(batch, field) for field in BCBatch.__dataclass_fields__),
        belief_grid,
        hidden,
        previous_action,
    )


def _slice_batch(batch: BCBatch, start: int, stop: int) -> BCBatch:
    return BCBatch(
        *(getattr(batch, field)[:, start:stop] for field in BCBatch.__dataclass_fields__)
    )


def _slice_sequence_batch(
    batch: BCV1SequenceBatch, start: int, stop: int
) -> BCV1SequenceBatch:
    return BCV1SequenceBatch(
        _slice_batch(batch.batch, start, stop),
        batch.belief_grid[:, start:stop],
        batch.previous_action[:, start:stop],
        batch.step_mask[:, start:stop],
        batch.loss_mask[:, start:stop],
        batch.episode_start[:, start:stop],
    )


def _burn_in_detach_mask(batch: BCV1SequenceBatch) -> Any:
    """Mark the first supervised step after a non-empty burn-in prefix."""

    supervised = jnp.logical_and(batch.loss_mask > 0.5, batch.step_mask > 0.5)
    first_supervised = jnp.logical_and(
        supervised,
        jnp.cumsum(supervised.astype(jnp.int32), axis=1) == 1,
    )
    after_first_step = jnp.arange(supervised.shape[1])[None, :] > 0
    return jnp.logical_and(first_supervised, after_first_step).astype(jnp.float32)


def bcv1_forward(
    model: BCV1Model,
    batch: BCV1SequenceBatch,
    *,
    initial_hidden: Any | None = None,
    _detach_before: Any | None = None,
) -> tuple[Any, Any, Any, Any]:
    """Run one padded chronological segment without truncating gradients."""

    batch_size = int(batch.step_mask.shape[0])
    if initial_hidden is None:
        initial_hidden = jnp.zeros((batch_size, model.hidden), dtype=jnp.float32)
    if getattr(initial_hidden, "shape", None) != (batch_size, model.hidden):
        raise TensorizationError("invalid_bcv1_hidden_shape")
    if _detach_before is None:
        _detach_before = _burn_in_detach_mask(batch)
    if getattr(_detach_before, "shape", None) != batch.step_mask.shape:
        raise TensorizationError("invalid_bcv1_burn_in_boundary_shape")

    fields = tuple(getattr(batch.batch, field) for field in BCBatch.__dataclass_fields__)

    def run_one(
        hidden: Any,
        *values: Any,
    ) -> tuple[Any, Any, Any, Any]:
        count = len(BCBatch.__dataclass_fields__)
        batch_fields = values[:count]
        beliefs, previous_actions, step_masks, starts, detach_before = values[count:]

        def body(carry: Any, item: tuple[Any, ...]):
            step_fields = item[:count]
            belief, previous_action, step_mask, episode_start, detach = item[count:]
            reset_hidden = jnp.where(
                episode_start > 0.5, jnp.zeros_like(carry), carry
            )
            model_hidden = jnp.where(
                detach > 0.5,
                jax.lax.stop_gradient(reset_hidden),
                reset_hidden,
            )
            outputs = model.step(
                BCBatch(*step_fields), belief, model_hidden, previous_action
            )
            candidate, action, value, proposed_hidden = outputs
            active = step_mask > 0.5
            next_hidden = jnp.where(active, proposed_hidden, reset_hidden)
            candidate = jnp.where(active, candidate, jnp.zeros_like(candidate))
            action = jnp.where(active, action, jnp.zeros_like(action))
            value = jnp.where(active, value, jnp.zeros_like(value))
            return next_hidden, (candidate, action, value)

        xs = tuple(jnp.swapaxes(value, 0, 0) for value in (
            *batch_fields,
            beliefs,
            previous_actions,
            step_masks,
            starts,
            detach_before,
        ))
        final_hidden, outputs = jax.lax.scan(body, hidden, xs)
        return outputs[0], outputs[1], outputs[2], final_hidden

    outputs = jax.vmap(run_one)(
        initial_hidden,
        *fields,
        batch.belief_grid,
        batch.previous_action,
        batch.step_mask,
        batch.episode_start,
        _detach_before,
    )
    return outputs


def bcv1_forward_chunked(
    model: BCV1Model,
    batch: BCV1SequenceBatch,
    *,
    chunk_size: int = TBPTT_STEPS,
    initial_hidden: Any | None = None,
    detach_between_chunks: bool = True,
) -> tuple[Any, Any, Any, Any]:
    """Run TBPTT chunks, carrying hidden while optionally detaching gradients."""

    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if type(detach_between_chunks) is not bool:
        raise TypeError("detach_between_chunks must be bool")
    total = int(batch.step_mask.shape[1])
    hidden = initial_hidden
    burn_in_detach = _burn_in_detach_mask(batch)
    candidate_parts: list[Any] = []
    action_parts: list[Any] = []
    value_parts: list[Any] = []
    for start in range(0, total, chunk_size):
        stop = min(total, start + chunk_size)
        candidate, action, value, hidden = bcv1_forward(
            model,
            _slice_sequence_batch(batch, start, stop),
            initial_hidden=hidden,
            _detach_before=burn_in_detach[:, start:stop],
        )
        candidate_parts.append(candidate)
        action_parts.append(action)
        value_parts.append(value)
        if detach_between_chunks and stop < total:
            hidden = jax.lax.stop_gradient(hidden)
    return (
        jnp.concatenate(candidate_parts, axis=1),
        jnp.concatenate(action_parts, axis=1),
        jnp.concatenate(value_parts, axis=1),
        hidden,
    )


def bcv1_loss(model: BCV1Model, batch: BCV1SequenceBatch) -> BCLoss:
    candidate_logits, action_logits, values, _hidden = bcv1_forward_chunked(
        model, batch
    )
    loss_mask = batch.loss_mask * batch.step_mask
    denominator = jnp.maximum(jnp.sum(loss_mask), 1.0)
    masked_candidates = jnp.where(
        batch.batch.candidate_mask > 0, candidate_logits, -1e9
    )
    candidate_log_probs = jax.nn.log_softmax(masked_candidates, axis=-1)
    positive_mass = jnp.sum(
        jnp.where(
            batch.batch.positive_mask > 0,
            jnp.exp(candidate_log_probs),
            0.0,
        ),
        axis=-1,
    )
    candidate = jnp.sum(
        loss_mask * -jnp.log(jnp.maximum(positive_mass, 1e-8))
    ) / denominator

    flat_action_logits = jnp.where(
        batch.batch.action_mask > 0, action_logits, -1e9
    ).reshape(action_logits.shape[0], action_logits.shape[1], -1)
    action_log_probs = jax.nn.log_softmax(flat_action_logits, axis=-1)
    action_targets = jnp.argmax(
        batch.batch.action_target.reshape(
            batch.batch.action_target.shape[0],
            batch.batch.action_target.shape[1],
            -1,
        ),
        axis=-1,
    )
    selected = jnp.take_along_axis(
        action_log_probs, action_targets[..., None], axis=-1
    ).squeeze(-1)
    free_weights = loss_mask * batch.batch.free_action_target
    free_action = -jnp.sum(free_weights * selected) / jnp.maximum(
        jnp.sum(free_weights), 1.0
    )
    value = jnp.sum(
        loss_mask * (values - batch.batch.value_target) ** 2
    ) / denominator
    total = (
        LOSS_WEIGHTS["candidate"] * candidate
        + LOSS_WEIGHTS["free_action"] * free_action
        + LOSS_WEIGHTS["value"] * value
    )
    return BCLoss(total, candidate, free_action, value)


@dataclass(frozen=True, slots=True)
class BCV1StepResult:
    model: BCV1Model
    optimizer_state: Any
    losses: BCLoss
    losses_finite: bool
    gradients_finite: bool
    parameters_finite: bool


def bcv1_train_step(
    model: BCV1Model,
    optimizer: Any,
    optimizer_state: Any,
    batch: BCV1SequenceBatch,
) -> BCV1StepResult:
    def objective(value: BCV1Model):
        return bcv1_loss(value, batch).total

    before, gradients = eqx.filter_value_and_grad(objective)(model)
    gradient_leaves = jax.tree_util.tree_leaves(
        eqx.filter(gradients, eqx.is_array)
    )
    gradients_finite = all(
        bool(jnp.all(jnp.isfinite(item))) for item in gradient_leaves
    )
    updates, optimizer_state = optimizer.update(
        gradients, optimizer_state, eqx.filter(model, eqx.is_array)
    )
    model = eqx.apply_updates(model, updates)
    parameter_leaves = jax.tree_util.tree_leaves(
        eqx.filter(model, eqx.is_array)
    )
    parameters_finite = all(
        bool(jnp.all(jnp.isfinite(item))) for item in parameter_leaves
    )
    losses = bcv1_loss(model, batch)
    losses_finite = all(
        bool(jnp.isfinite(item))
        for item in (
            before,
            losses.total,
            losses.candidate,
            losses.free_action,
            losses.value,
        )
    )
    return BCV1StepResult(
        model,
        optimizer_state,
        losses,
        losses_finite,
        gradients_finite,
        parameters_finite,
    )


def save_bcv1_checkpoint(model: BCV1Model, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    eqx.tree_serialise_leaves(str(path), model)


def load_bcv1_checkpoint(model: BCV1Model, path: str | Path) -> BCV1Model:
    return eqx.tree_deserialise_leaves(str(path), model)


def bcv1_parameter_sha256(model: BCV1Model) -> str:
    digest = sha256()
    for leaf in jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array)):
        value = np.asarray(leaf)
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(value.shape).encode("ascii"))
        digest.update(value.tobytes())
    return digest.hexdigest()


__all__ = [
    "BCV1_MODEL_CONFIG_VERSION",
    "BELIEF_CHANNELS",
    "PREVIOUS_ACTION_FEATURES",
    "TBPTT_STEPS",
    "BCV1Model",
    "BCV1Sequence",
    "BCV1SequenceBatch",
    "BCV1StepResult",
    "bcv1_forward",
    "bcv1_forward_chunked",
    "bcv1_step_batched",
    "bcv1_loss",
    "bcv1_parameter_sha256",
    "bcv1_train_step",
    "build_bcv1_sequence",
    "collate_bcv1_sequences",
    "encode_previous_action",
    "initial_belief_grid",
    "load_bcv1_checkpoint",
    "save_bcv1_checkpoint",
    "tensorize_observation_record",
    "update_belief_grid",
]
