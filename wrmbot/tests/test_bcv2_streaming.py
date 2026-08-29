from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from wrmbot.evaluation import FeedbackSource
from wrmbot.ml import (
    BCV2_STREAMING_CONTRACT_SHA256,
    BCV2Model,
    BCV2StreamingError,
    bcv2_stream_step,
    bcv2_streaming_contract,
    begin_bcv2_stream,
    evaluate_bcv2_streaming_equivalence,
    materialize_bcv2_sequence,
    select_bcv2_materialized_frame,
)
from wrmbot.rules import (
    CandidateRuntimeV2,
    CellView,
    PrimitiveAction,
    RuleInput,
    Terrain,
    compute_observable_actions,
)


ROOT = Path(__file__).resolve().parents[1]


def _state(turn: int) -> RuleInput:
    board = tuple(
        tuple(
            CellView(
                Terrain.GENERAL,
                owner=0,
                armies=12 + turn,
                visible=True,
            )
            if (row, col) == (1, 1)
            else CellView(Terrain.CITY, owner=-1, armies=3, visible=True)
            if (row, col) == (1, 2)
            else CellView(Terrain.LAND, owner=0, armies=8 + turn, visible=True)
            if (row, col) == (0, 1)
            else CellView(Terrain.LAND, owner=1, armies=6, visible=True)
            if (row, col) == (0, 2)
            else CellView(Terrain.MOUNTAIN, armies=0, visible=True)
            if (row, col) == (3, 3)
            else CellView(Terrain.UNKNOWN, visible=False)
            if (row, col) == (3, 0)
            else CellView(Terrain.LAND, owner=-1, armies=1, visible=True)
            for col in range(4)
        )
        for row in range(4)
    )
    return RuleInput(
        turn=turn,
        player_id=0,
        board=board,
        observable_actions=compute_observable_actions(board, 0),
    )


def _frames(
    teacher_actions: tuple[PrimitiveAction, ...] | None = None,
) -> tuple[tuple[RuleInput, ...], tuple[object, ...]]:
    states = tuple(_state(turn) for turn in range(4))
    actions = teacher_actions or (PrimitiveAction.pass_turn(),) * len(states)
    frames = materialize_bcv2_sequence(
        states,
        CandidateRuntimeV2(),
        teacher_actions=actions,
        history_sources=(
            FeedbackSource.TEACHER,
            FeedbackSource.MODEL,
            FeedbackSource.MODEL,
            FeedbackSource.MODEL,
        ),
    )
    return states, frames


def _stream(model: BCV2Model, frames: tuple[object, ...]):
    state = begin_bcv2_stream(model, player_id=0, spatial_shape=(4, 4))
    outputs = []
    for frame in frames:
        step = bcv2_stream_step(model, frame, state)
        outputs.append(step)
        state = step.state
    return tuple(outputs)


def test_streaming_contract_is_bound_and_matches_offline_model_history() -> None:
    contract = bcv2_streaming_contract()
    encoded = json.dumps(
        contract,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("ascii")
    assert hashlib.sha256(encoded).hexdigest() == BCV2_STREAMING_CONTRACT_SHA256
    assert contract["history"]["later_turns"] == "previous_model_action_feedback_only"
    schema = json.loads(
        (ROOT / "schemas" / "bcv2-streaming-inference-v1.json").read_text(
            encoding="utf-8"
        )
    )
    assert schema["properties"]["protocol"]["const"] == contract["protocol"]
    assert schema["properties"]["model_contract_sha256"]["const"] == contract[
        "model_contract_sha256"
    ]

    states, frames = _frames()
    model = BCV2Model(hidden=8, candidate_features=16, key=jax.random.PRNGKey(91))
    report = evaluate_bcv2_streaming_equivalence(
        model, frames, chunk_size=2
    )
    assert report.equivalent is True
    assert report.frames == 4
    assert report.final_hidden_max_abs_difference <= 1e-6
    assert report.as_dict()["asset_boundary"] == {
        "real_assets_opened": 0,
        "holdout_open_attempts": 0,
        "executor_or_network_calls": 0,
    }

    streamed = _stream(model, frames)
    for state, frame, step in zip(states, frames, streamed):
        selection = select_bcv2_materialized_frame(
            state,
            frame,
            np.asarray(step.candidate_logits),
            np.asarray(step.action_logits),
        )
        assert selection.action in state.observable_actions


def test_streaming_ignores_teacher_history_after_turn_zero() -> None:
    states, baseline = _frames()
    first_move = next(
        action for action in states[0].observable_actions if not action.is_pass
    )
    _, altered = _frames(
        (first_move, PrimitiveAction.pass_turn(), PrimitiveAction.pass_turn(), PrimitiveAction.pass_turn())
    )
    assert not np.array_equal(
        baseline[1].teacher_previous_action, altered[1].teacher_previous_action
    )
    model = BCV2Model(hidden=8, candidate_features=16, key=jax.random.PRNGKey(92))
    baseline_steps = _stream(model, baseline)
    altered_steps = _stream(model, altered)
    for left, right in zip(baseline_steps, altered_steps):
        assert np.array_equal(
            np.asarray(left.candidate_logits), np.asarray(right.candidate_logits)
        )
        assert np.array_equal(
            np.asarray(left.action_logits), np.asarray(right.action_logits)
        )
        assert np.array_equal(np.asarray(left.state.hidden), np.asarray(right.state.hidden))


def test_streaming_rejects_turn_and_episode_mismatch() -> None:
    _, frames = _frames()
    model = BCV2Model(hidden=8, candidate_features=16, key=jax.random.PRNGKey(93))
    state = begin_bcv2_stream(model, player_id=0, spatial_shape=(4, 4))
    with pytest.raises(BCV2StreamingError, match="turn_discontinuity"):
        bcv2_stream_step(model, frames[1], state)
    wrong_player = begin_bcv2_stream(model, player_id=1, spatial_shape=(4, 4))
    with pytest.raises(BCV2StreamingError, match="player_mismatch"):
        bcv2_stream_step(model, frames[0], wrong_player)
    bad_history = replace(frames[1], history_source=0.0)
    with pytest.raises(BCV2StreamingError, match="requires_model_history"):
        evaluate_bcv2_streaming_equivalence(model, (frames[0], bad_history))


def test_streaming_rejects_hidden_state_for_wrong_model_dimension() -> None:
    _, frames = _frames()
    model = BCV2Model(hidden=8, candidate_features=16, key=jax.random.PRNGKey(94))
    state = begin_bcv2_stream(model, player_id=0, spatial_shape=(4, 4))
    bad_state = replace(
        state, hidden=jnp.zeros((model.hidden + 1,), dtype=jnp.float32)
    )
    with pytest.raises(BCV2StreamingError, match="hidden_model_mismatch"):
        bcv2_stream_step(model, frames[0], bad_state)
