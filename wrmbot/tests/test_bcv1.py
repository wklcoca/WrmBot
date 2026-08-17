from __future__ import annotations

from dataclasses import replace
from hashlib import sha256

import jax
import jax.numpy as jnp
import optax
import pytest
from generals import GeneralsEnv, get_observation

from wrmbot.ml import (
    BCV1Model,
    BCV1Policy,
    bcv1_forward,
    bcv1_forward_chunked,
    bcv1_loss,
    bcv1_parameter_sha256,
    bcv1_train_step,
    build_bcv1_sequence,
    collate_bcv1_sequences,
    initial_belief_grid,
    load_bcv1_checkpoint,
    save_bcv1_checkpoint,
    tensorize_observation_record,
    update_belief_grid,
)
from wrmbot.rules import PrimitiveAction
from wrmbot.simulator import (
    PolicyDecision,
    SimulatorConfig,
    run_policy_game,
)


FEATURES = (
    "source_armies",
    "movable_armies",
    "capture_margin",
    "fog_type",
    "frontier_gain",
    "source_risk",
    "anchor_distance",
    "is_leaf",
    "target_armies",
    "target_value",
    "route_length",
    "threat_distance",
    "defense_margin",
)


def _record(turn: int, replay_id: str = "sequence-r") -> dict:
    return {
        "schema_version": 3,
        "ruleset_epoch": "modern-standard-1v1-v3",
        "map_generation_epoch": "unknown_map_epoch",
        "replay_started_ms": None,
        "version_audit_sha256": "a" * 64,
        "exporter_fingerprint": "b" * 64,
        "replay_id": replay_id,
        "teacher_player_id": 0,
        "teacher_role": "averagejoe",
        "replay_version": 18,
        "observation": [
            [["general", 0, 5 + turn, True], ["land", -1, 1, True]],
            [["unknown", None, None, False], ["mountain", None, 0, True]],
        ],
        "observable_actions": [
            [1, 0, 0, 0, 0],
            [0, 0, 0, 3, 0],
        ],
        "turn": turn,
        "player": 0,
        "candidates": [
            {
                "id": "expand-1",
                "type": "expand",
                "target": [0, 1],
                "actions": [[0, 0, 0, 3, 0]],
                "features": [[name, 0.0] for name in FEATURES],
            },
            {
                "id": "pass-1",
                "type": "pass",
                "target": None,
                "actions": [],
                "features": [[name, 0.0] for name in FEATURES],
            },
        ],
        "matched_candidate_ids": ["expand-1"],
        "free_action_target": False,
        "teacher_action": [0, 0, 0, 3, 0],
        "outcome": 1,
    }


def _sequence(length: int = 5, *, target_start: int = 0):
    return build_bcv1_sequence(
        [_record(turn) for turn in range(length)],
        target_start=target_start,
    )


def test_belief_retains_last_visible_facts_without_hidden_prediction() -> None:
    visible = _record(0)
    visible["observation"][1][0] = ["city", 1, 9, True]
    first = tensorize_observation_record(visible)
    belief = update_belief_grid(
        initial_belief_grid(), first.board, turn_delta=0, reset=True
    )
    assert belief[5, 1, 0] == 1
    assert belief[9, 1, 0] == 1
    assert belief[12, 1, 0] == pytest.approx(0.09)

    hidden_a = _record(1)
    hidden_a["observation"][1][0] = ["city", 0, 99, False]
    hidden_b = _record(1)
    hidden_b["observation"][1][0] = ["city", 1, 10, False]
    board_a = tensorize_observation_record(hidden_a).board
    board_b = tensorize_observation_record(hidden_b).board
    assert jnp.array_equal(board_a, board_b)
    belief_a = update_belief_grid(belief, board_a, turn_delta=1)
    belief_b = update_belief_grid(belief, board_b, turn_delta=1)
    assert jnp.array_equal(belief_a, belief_b)
    assert belief_a[9, 1, 0] == 1
    assert belief_a[12, 1, 0] == pytest.approx(0.09)
    assert belief_a[13, 1, 0] == pytest.approx(1 / 128)

    visible_again = _record(2)
    visible_again["observation"][1][0] = ["land", 0, 4, True]
    updated = update_belief_grid(
        belief_a,
        tensorize_observation_record(visible_again).board,
        turn_delta=1,
    )
    assert updated[3, 1, 0] == 1
    assert updated[5, 1, 0] == 0
    assert updated[8, 1, 0] == 1
    assert updated[12, 1, 0] == pytest.approx(0.04)
    assert updated[13, 1, 0] == 0


def test_unknown_structure_is_not_guessed() -> None:
    record = _record(0)
    record["observation"][1][0] = ["unknown_structure", None, None, False]
    belief = update_belief_grid(
        initial_belief_grid(),
        tensorize_observation_record(record).board,
        turn_delta=0,
        reset=True,
    )
    assert belief[7, 1, 0] == 1
    assert float(jnp.sum(belief[3:7, 1, 0])) == 0
    assert belief[1, 1, 0] == 0


def test_current_targets_do_not_change_observation_inputs() -> None:
    original = _record(0)
    changed = _record(0)
    changed["teacher_action"] = [1, 0, 0, 0, 0]
    changed["matched_candidate_ids"] = []
    changed["outcome"] = 0
    left = tensorize_observation_record(original)
    right = tensorize_observation_record(changed)
    for field in left.__dataclass_fields__:
        assert jnp.array_equal(getattr(left, field), getattr(right, field))


def test_sequence_burns_in_from_turn_zero_and_shifts_previous_action() -> None:
    sequence = _sequence(5, target_start=3)
    assert sequence.length == 5
    assert sequence.target_start == 3
    assert sequence.loss_mask.tolist() == [0.0, 0.0, 0.0, 1.0, 1.0]
    assert sequence.episode_start.tolist() == [1.0, 0.0, 0.0, 0.0, 0.0]
    assert sequence.previous_action[0, 8] == 1
    assert sequence.previous_action[1, 6] == 1


def test_sequence_rejects_missing_turn_zero_discontinuity_and_identity_change() -> None:
    with pytest.raises(ValueError, match="sequence_missing_turn_zero"):
        build_bcv1_sequence([_record(1), _record(2)])
    with pytest.raises(ValueError, match="sequence_turn_discontinuity"):
        build_bcv1_sequence([_record(0), _record(2)])
    changed = _record(1, "other")
    with pytest.raises(ValueError, match="sequence_identity_changed"):
        build_bcv1_sequence([_record(0), changed])


def test_chunked_forward_matches_full_forward_and_padding_is_inert() -> None:
    batch = collate_bcv1_sequences([_sequence(5), _sequence(3)])
    model = BCV1Model(hidden=32, key=jax.random.PRNGKey(2))
    full = bcv1_forward(model, batch)
    chunked = bcv1_forward_chunked(model, batch, chunk_size=2)
    for left, right in zip(full, chunked):
        assert jnp.allclose(left, right, atol=1e-6)
    assert jnp.all(chunked[0][1, 3:] == 0)
    assert jnp.all(chunked[1][1, 3:] == 0)
    assert jnp.all(chunked[2][1, 3:] == 0)
    short = bcv1_forward_chunked(
        model, collate_bcv1_sequences([_sequence(3)]), chunk_size=2
    )
    assert jnp.allclose(chunked[3][1], short[3][0], atol=1e-6)


def test_chunk_boundary_detaches_hidden_gradient() -> None:
    batch = collate_bcv1_sequences([_sequence(4)])
    batch = replace(batch, episode_start=jnp.zeros_like(batch.episode_start))
    model = BCV1Model(hidden=32, key=jax.random.PRNGKey(3))

    def objective(hidden, detach):
        values = bcv1_forward_chunked(
            model,
            batch,
            chunk_size=2,
            initial_hidden=hidden,
            detach_between_chunks=detach,
        )[2]
        return values[0, -1]

    initial = jnp.ones((1, 32), dtype=jnp.float32)
    detached = jax.grad(lambda value: objective(value, True))(initial)
    connected = jax.grad(lambda value: objective(value, False))(initial)
    assert jnp.all(detached == 0)
    assert float(jnp.max(jnp.abs(connected))) > 0


def test_burn_in_updates_forward_state_but_detaches_before_supervision() -> None:
    burn_in = collate_bcv1_sequences([_sequence(4, target_start=3)])
    immediate = collate_bcv1_sequences([_sequence(4, target_start=0)])
    burn_in = replace(burn_in, episode_start=jnp.zeros_like(burn_in.episode_start))
    immediate = replace(immediate, episode_start=jnp.zeros_like(immediate.episode_start))
    model = BCV1Model(hidden=32, key=jax.random.PRNGKey(31))

    def objective(batch, hidden):
        return bcv1_forward_chunked(
            model,
            batch,
            chunk_size=4,
            initial_hidden=hidden,
            detach_between_chunks=False,
        )[2][0, -1]

    initial = jnp.ones((1, 32), dtype=jnp.float32)
    detached = jax.grad(lambda value: objective(burn_in, value))(initial)
    connected = jax.grad(lambda value: objective(immediate, value))(initial)
    assert jnp.all(detached == 0)
    assert float(jnp.max(jnp.abs(connected))) > 0


def test_loss_checkpoint_finite_and_deterministic(tmp_path) -> None:
    batch = collate_bcv1_sequences([_sequence(4), _sequence(3, target_start=1)])
    model = BCV1Model(hidden=32, key=jax.random.PRNGKey(4))
    assert bool(jnp.isfinite(bcv1_loss(model, batch).total))
    optimizer = optax.adamw(1e-3)
    state = optimizer.init(model)
    result = bcv1_train_step(model, optimizer, state, batch)
    assert result.losses_finite
    assert result.gradients_finite
    assert result.parameters_finite
    first = tmp_path / "first.eqx"
    second = tmp_path / "second.eqx"
    save_bcv1_checkpoint(result.model, first)
    save_bcv1_checkpoint(result.model, second)
    assert sha256(first.read_bytes()).hexdigest() == sha256(second.read_bytes()).hexdigest()
    restored = load_bcv1_checkpoint(
        BCV1Model(hidden=32, key=jax.random.PRNGKey(0)), first
    )
    assert bcv1_parameter_sha256(restored) == bcv1_parameter_sha256(result.model)
    left = bcv1_forward_chunked(result.model, batch)
    right = bcv1_forward_chunked(restored, batch)
    assert max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(left, right)) <= 1e-6
    duplicate = BCV1Model(hidden=32, key=jax.random.PRNGKey(4))
    assert bcv1_parameter_sha256(model) == bcv1_parameter_sha256(duplicate)


def test_policy_requires_episode_and_resets_state() -> None:
    env = GeneralsEnv(grid_dims=(4, 4), truncation=2, pool_size=1)
    state = env.init_state(jax.random.PRNGKey(5))
    observation = get_observation(state, 0)
    policy = BCV1Policy(BCV1Model(hidden=32, key=jax.random.PRNGKey(0)))
    rejected = policy.decide(observation, 0, jax.random.PRNGKey(1))
    assert rejected.action == PrimitiveAction.pass_turn()
    assert rejected.diagnostics == ("model_fallback:episode_not_started",)

    policy.begin_episode("game-a", 0)
    accepted = policy.decide(observation, 0, jax.random.PRNGKey(1))
    assert accepted.action in accepted.rule_decision.state.observable_actions
    assert accepted.model_error is None
    assert accepted.requested_plan_type is not None
    assert policy.last_turn == 0
    assert float(jnp.max(jnp.abs(policy.hidden))) > 0
    repeated = policy.decide(observation, 0, jax.random.PRNGKey(1))
    assert repeated.action == PrimitiveAction.pass_turn()
    assert repeated.diagnostics == (
        "model_fallback:sequence_turn_discontinuity",
    )
    assert repeated.requested_plan_type is None
    assert repeated.model_error is None

    policy.begin_episode("game-b", 0)
    assert policy.last_turn is None
    assert jnp.all(policy.hidden == 0)
    assert jnp.all(policy.belief == 0)
    assert policy.previous_action[8] == 1


class _LifecyclePassPolicy:
    policy_id = "lifecycle-pass"

    def __init__(self) -> None:
        self.events: list[tuple[str, str, int | None]] = []

    def begin_episode(self, episode_id: str, player_id: int) -> None:
        self.events.append(("begin", episode_id, player_id))

    def end_episode(self, episode_id: str) -> None:
        self.events.append(("end", episode_id, None))

    def decide(self, observation, player_id, key) -> PolicyDecision:
        del observation, player_id, key
        return PolicyDecision(PrimitiveAction.pass_turn(), 0.0)


def test_simulator_calls_episode_lifecycle_and_preserves_action_safety() -> None:
    left = _LifecyclePassPolicy()
    right = _LifecyclePassPolicy()
    result = run_policy_game(
        2,
        (left, right),
        config=SimulatorConfig(grid_dims=(6, 6), truncation=3, pool_size=1),
        game_id="lifecycle-test",
    )
    assert left.events == [
        ("begin", "lifecycle-test", 0),
        ("end", "lifecycle-test", None),
    ]
    assert right.events == [
        ("begin", "lifecycle-test", 1),
        ("end", "lifecycle-test", None),
    ]
    assert result.illegal_actions == (0, 0)
    assert result.mask_mismatches == 0
    assert result.executor_fallbacks == (0, 0)
    assert result.no_legal_action_frames == (0, 0)
