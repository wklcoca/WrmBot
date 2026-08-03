import jax.numpy as jnp
import jax.random as jrandom
import pytest

from generals import GeneralsEnv, get_observation
from generals.core.action import compute_valid_move_mask
from generals.core.observation import Observation
from wrmbot import (
    CandidatePipeline,
    Direction,
    FixedSelector,
    PlanExecutor,
    PrimitiveAction,
    Terrain,
)
from wrmbot.adapters import rule_input_from_observation


def simulator_observable_actions(observation) -> frozenset[PrimitiveAction]:
    mask = compute_valid_move_mask(
        observation.armies,
        observation.owned_cells,
        observation.mountains,
    )
    height, width, _ = mask.shape
    actions = {PrimitiveAction.pass_turn()}
    for row in range(height):
        for col in range(width):
            for direction in Direction:
                if bool(mask[row, col, int(direction)]):
                    actions.add(
                        PrimitiveAction(
                            False,
                            row,
                            col,
                            direction,
                            False,
                        )
                    )
                    actions.add(
                        PrimitiveAction(
                            False,
                            row,
                            col,
                            direction,
                            True,
                        )
                    )
    return frozenset(actions)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("player_id", (0, 1))
def test_adapter_matches_simulator_observable_mask(
    seed: int,
    player_id: int,
) -> None:
    env = GeneralsEnv(grid_dims=(10, 10), truncation=100)
    _, state = env.reset(jrandom.PRNGKey(seed))
    observation = get_observation(state, player_id)

    rule_input = rule_input_from_observation(observation, player_id)

    assert rule_input.observable_actions == simulator_observable_actions(
        observation
    )


def test_hidden_structure_stays_ambiguous_without_full_state() -> None:
    zeros = jnp.zeros((1, 2), dtype=jnp.int32)
    observation = Observation(
        armies=jnp.array([[3, 0]], dtype=jnp.int32),
        generals=zeros,
        castles=zeros,
        mountains=zeros,
        neutral_cells=zeros,
        owned_cells=jnp.array([[1, 0]], dtype=jnp.int32),
        opponent_cells=zeros,
        fog_cells=zeros,
        structures_in_fog=jnp.array([[0, 1]], dtype=jnp.int32),
        owned_land_count=jnp.array(1),
        owned_army_count=jnp.array(3),
        opponent_land_count=jnp.array(0),
        opponent_army_count=jnp.array(0),
        timestep=jnp.array(7),
    )

    rule_input = rule_input_from_observation(observation, 0)

    assert rule_input.board[0][1].terrain is Terrain.UNKNOWN_STRUCTURE
    assert not rule_input.board[0][1].visible
    assert (
        PrimitiveAction(False, 0, 0, Direction.RIGHT, False)
        in rule_input.observable_actions
    )


def test_hidden_state_mutation_cannot_change_candidates_or_action() -> None:
    zeros = jnp.zeros((1, 3), dtype=jnp.int32)
    public = dict(
        neutral_cells=zeros,
        owned_cells=jnp.array([[1, 0, 0]], dtype=jnp.int32),
        fog_cells=jnp.array([[0, 1, 1]], dtype=jnp.int32),
        structures_in_fog=zeros,
        owned_land_count=jnp.array(1),
        owned_army_count=jnp.array(8),
        opponent_land_count=jnp.array(0),
        opponent_army_count=jnp.array(0),
        timestep=jnp.array(11),
    )
    baseline = Observation(
        armies=jnp.array([[8, 0, 0]], dtype=jnp.int32),
        generals=zeros,
        castles=zeros,
        mountains=zeros,
        opponent_cells=zeros,
        **public,
    )
    mutated_hidden_values = Observation(
        armies=jnp.array([[8, 99, 37]], dtype=jnp.int32),
        generals=jnp.array([[0, 1, 0]], dtype=jnp.int32),
        castles=jnp.array([[0, 0, 1]], dtype=jnp.int32),
        mountains=jnp.array([[0, 1, 0]], dtype=jnp.int32),
        opponent_cells=jnp.array([[0, 1, 1]], dtype=jnp.int32),
        **public,
    )

    pipeline = CandidatePipeline()
    first_state = rule_input_from_observation(baseline, 0)
    second_state = rule_input_from_observation(mutated_hidden_values, 0)
    first_output = pipeline.evaluate(first_state)
    second_output = pipeline.evaluate(second_state)

    assert first_state == second_state
    assert first_output == second_output
    executor = PlanExecutor()
    selector = FixedSelector()
    assert executor.execute(
        first_state, first_output.candidates, selector
    ).action == executor.execute(
        second_state, second_output.candidates, selector
    ).action
