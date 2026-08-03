"""Reference adapter for ``generals-bots`` player observations.

The module deliberately uses structural, array-like access instead of
importing JAX. The core contracts therefore stay dependency-free, while tests
can exercise the adapter against the real simulator.
"""

from __future__ import annotations

from typing import Any

from wrmbot.rules import (
    CellView,
    RuleInput,
    Terrain,
    compute_observable_actions,
)


def rule_input_from_observation(
    observation: Any,
    player_id: int,
) -> RuleInput:
    """Convert one 1v1 ``generals-bots`` Observation into ``RuleInput``."""

    _validate_observation_shape(observation)
    if type(player_id) is not int or player_id not in (0, 1):
        raise ValueError("the first-stage adapter requires player_id 0 or 1")

    height, width = observation.armies.shape
    opponent_id = 1 - player_id
    arrays = {
        name: _to_nested_values(getattr(observation, name))
        for name in (
            "armies",
            "generals",
            "castles",
            "mountains",
            "neutral_cells",
            "owned_cells",
            "opponent_cells",
            "fog_cells",
            "structures_in_fog",
        )
    }
    rows: list[tuple[CellView, ...]] = []
    for row in range(height):
        cells: list[CellView] = []
        for col in range(width):
            is_owned = bool(arrays["owned_cells"][row][col])
            is_opponent = bool(arrays["opponent_cells"][row][col])
            is_neutral = bool(arrays["neutral_cells"][row][col])
            is_fog = bool(arrays["fog_cells"][row][col])
            is_hidden_structure = bool(
                arrays["structures_in_fog"][row][col]
            )
            is_mountain = bool(arrays["mountains"][row][col])
            is_castle = bool(arrays["castles"][row][col])
            is_general = bool(arrays["generals"][row][col])

            visible = not is_fog and not is_hidden_structure
            terrain = _terrain(
                is_mountain=is_mountain,
                is_castle=is_castle,
                is_general=is_general,
                is_hidden_structure=is_hidden_structure,
                is_fog=is_fog,
            )
            owner = (
                _owner(
                    is_owned=is_owned,
                    is_opponent=is_opponent,
                    is_neutral=is_neutral,
                    is_mountain=is_mountain,
                    player_id=player_id,
                    opponent_id=opponent_id,
                )
                if visible
                else None
            )
            armies = (
                int(arrays["armies"][row][col]) if visible else None
            )
            cells.append(
                CellView(
                    terrain=terrain,
                    owner=owner,
                    armies=armies,
                    visible=visible,
                )
            )
        rows.append(tuple(cells))

    board = tuple(rows)
    return RuleInput(
        turn=_as_int(observation.timestep),
        player_id=player_id,
        board=board,
        observable_actions=compute_observable_actions(board, player_id),
    )


def _terrain(
    *,
    is_mountain: bool,
    is_castle: bool,
    is_general: bool,
    is_hidden_structure: bool,
    is_fog: bool,
) -> Terrain:
    if is_hidden_structure:
        return Terrain.UNKNOWN_STRUCTURE
    if is_fog:
        return Terrain.UNKNOWN
    if is_mountain:
        return Terrain.MOUNTAIN
    if is_general:
        return Terrain.GENERAL
    if is_castle:
        return Terrain.CITY
    return Terrain.LAND


def _owner(
    *,
    is_owned: bool,
    is_opponent: bool,
    is_neutral: bool,
    is_mountain: bool,
    player_id: int,
    opponent_id: int,
) -> int | None:
    if is_owned:
        return player_id
    if is_opponent:
        return opponent_id
    if is_neutral:
        return -1
    if is_mountain:
        return None
    raise ValueError("visible passable cells must have an observable owner")


def _validate_observation_shape(observation: Any) -> None:
    field_names = (
        "armies",
        "generals",
        "castles",
        "mountains",
        "neutral_cells",
        "owned_cells",
        "opponent_cells",
        "fog_cells",
        "structures_in_fog",
    )
    if not hasattr(observation, "timestep"):
        raise TypeError("observation is missing timestep")
    if not hasattr(observation, "armies"):
        raise TypeError("observation is missing armies")
    shape = observation.armies.shape
    if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
        raise ValueError("adapter expects one non-empty 2D observation")
    for name in field_names:
        value = getattr(observation, name, None)
        if value is None:
            raise TypeError(f"observation is missing {name}")
        if value.shape != shape:
            raise ValueError(f"observation field {name} has wrong shape")


def _as_bool(value: Any) -> bool:
    return bool(value.item() if hasattr(value, "item") else value)


def _as_int(value: Any) -> int:
    return int(value.item() if hasattr(value, "item") else value)


def _to_nested_values(value: Any) -> Any:
    return value.tolist() if hasattr(value, "tolist") else value
