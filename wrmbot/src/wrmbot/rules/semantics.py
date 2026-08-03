"""Small, dependency-free local semantics used for offline human fixtures.

These are deliberately local observations, not a copy of human.exe's
strategy.  They make four useful primitives explicit: city feasibility, safe
first steps, visible threat distance, and the immediate general-defense gap.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .contracts import Direction, PrimitiveAction, RuleInput, Terrain


@dataclass(frozen=True, slots=True)
class CityFeasibility:
    target: tuple[int, int]
    route_length: int
    capturable_now: bool
    safe_first_steps: tuple[PrimitiveAction, ...]


@dataclass(frozen=True, slots=True)
class ThreatAssessment:
    source: tuple[int, int]
    distance: int
    enemy_armies: int
    defense_gap: int


def _neighbors(state: RuleInput, coordinate: tuple[int, int]):
    row, col = coordinate
    for direction in Direction:
        dr, dc = direction.delta
        neighbor = row + dr, col + dc
        if 0 <= neighbor[0] < state.height and 0 <= neighbor[1] < state.width:
            yield neighbor, direction


def _direction(source: tuple[int, int], destination: tuple[int, int]) -> Direction:
    delta = destination[0] - source[0], destination[1] - source[1]
    return next(direction for direction in Direction if direction.delta == delta)


def visible_general(state: RuleInput) -> tuple[int, int] | None:
    for row in range(state.height):
        for col in range(state.width):
            cell = state.board[row][col]
            if cell.visible and cell.owner == state.player_id and cell.terrain is Terrain.GENERAL:
                return row, col
    return None


def visible_passable_distances(
    state: RuleInput, start: tuple[int, int]
) -> dict[tuple[int, int], int]:
    distances = {start: 0}
    queue = deque((start,))
    while queue:
        coordinate = queue.popleft()
        for neighbor, _ in _neighbors(state, coordinate):
            cell = state.board[neighbor[0]][neighbor[1]]
            if neighbor in distances or not (cell.visible and cell.terrain is not Terrain.MOUNTAIN):
                continue
            distances[neighbor] = distances[coordinate] + 1
            queue.append(neighbor)
    return distances


def city_feasibility(state: RuleInput) -> tuple[CityFeasibility, ...]:
    """Evaluate visible cities through visible owned approach routes only."""
    results: list[CityFeasibility] = []
    for row in range(state.height):
        for col in range(state.width):
            city = state.board[row][col]
            if not (
                city.visible and city.terrain is Terrain.CITY
                and city.owner != state.player_id and city.armies is not None
            ):
                continue
            target = row, col
            distances = {target: 0}
            parents: dict[tuple[int, int], tuple[int, int]] = {}
            queue = deque((target,))
            while queue:
                coordinate = queue.popleft()
                for neighbor, _ in _neighbors(state, coordinate):
                    cell = state.board[neighbor[0]][neighbor[1]]
                    if neighbor in distances or not (
                        cell.visible and cell.owner == state.player_id
                    ):
                        continue
                    distances[neighbor] = distances[coordinate] + 1
                    parents[neighbor] = coordinate
                    queue.append(neighbor)
            actions: list[PrimitiveAction] = []
            capturable = False
            route_length = 0
            for source, distance in sorted(distances.items()):
                if distance == 0:
                    continue
                source_cell = state.board[source[0]][source[1]]
                assert source_cell.armies is not None
                if source_cell.armies <= 1:
                    continue
                next_step = parents[source]
                action = PrimitiveAction(False, source[0], source[1], _direction(source, next_step))
                if action not in state.observable_actions:
                    continue
                actions.append(action)
                if route_length == 0 or distance < route_length:
                    route_length = distance
                if distance == 1 and source_cell.armies - 1 > city.armies:
                    capturable = True
            results.append(CityFeasibility(target, route_length, capturable, tuple(actions)))
    return tuple(sorted(results, key=lambda item: item.target))


def visible_threats(state: RuleInput, *, radius: int = 8) -> tuple[ThreatAssessment, ...]:
    """Return visible enemy approach distances and immediate army gaps."""
    general = visible_general(state)
    if general is None:
        return ()
    general_cell = state.board[general[0]][general[1]]
    assert general_cell.armies is not None
    distances = visible_passable_distances(state, general)
    results = []
    for coordinate, distance in distances.items():
        cell = state.board[coordinate[0]][coordinate[1]]
        if not (
            0 < distance <= radius and cell.visible and cell.owner is not None
            and cell.owner not in (-1, state.player_id) and cell.armies is not None
        ):
            continue
        results.append(ThreatAssessment(
            coordinate, distance, cell.armies, max(0, cell.armies - general_cell.armies)
        ))
    return tuple(sorted(results, key=lambda item: (item.distance, -item.enemy_armies, item.source)))
