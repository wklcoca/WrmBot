"""Clean-room semantic fixtures derived from human.exe test intentions.

The fixture names point to the upstream human test families, but these compact
boards are independently authored.  They assert local semantics only, never
human.exe's global scoring or final action choice.
"""

from __future__ import annotations

from wrmbot import (
    CellView,
    Direction,
    PrimitiveAction,
    RuleInput,
    Terrain,
    city_feasibility,
    compute_observable_actions,
    visible_threats,
)


def _cell(owner: int, armies: int, terrain: Terrain = Terrain.LAND) -> CellView:
    return CellView(terrain, owner, armies, True)


def _state(rows: tuple[tuple[CellView, ...], ...]) -> RuleInput:
    return RuleInput(5, 0, rows, compute_observable_actions(rows, 0))


def test_human_city_analyzer_fixture_strict_city_feasibility_and_safe_step() -> None:
    # Mirrors the CityAnalyzer test intent: distinguish an immediately
    # affordable city from one that has only a safe visible approach route.
    state = _state((
        (_cell(0, 9), _cell(-1, 4, Terrain.CITY), _cell(0, 4), _cell(-1, 9, Terrain.CITY)),
    ))
    cities = {item.target: item for item in city_feasibility(state)}

    assert cities[(0, 1)].capturable_now is True
    assert cities[(0, 1)].route_length == 1
    assert cities[(0, 3)].capturable_now is False
    assert cities[(0, 3)].safe_first_steps == (
        PrimitiveAction(False, 0, 2, Direction.RIGHT),
    )


def test_human_danger_analyzer_fixture_threat_distance_and_defense_gap() -> None:
    # Mirrors DangerAnalyzer's short lethal-threat cases without importing its
    # runtime.  The local primitive reports the visible route and raw deficit.
    state = _state((
        (_cell(0, 5, Terrain.GENERAL), _cell(0, 1), _cell(1, 9)),
    ))
    threats = visible_threats(state)

    assert len(threats) == 1
    assert threats[0].source == (0, 2)
    assert threats[0].distance == 2
    assert threats[0].enemy_armies == 9
    assert threats[0].defense_gap == 4


def test_human_danger_fixture_respects_visible_mountain_block() -> None:
    state = _state((
        (_cell(0, 5, Terrain.GENERAL), _cell(-1, 0, Terrain.MOUNTAIN), _cell(1, 20)),
    ))
    assert visible_threats(state) == ()
