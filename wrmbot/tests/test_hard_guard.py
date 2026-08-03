import pytest

from wrmbot import (
    CellView,
    Direction,
    PrimitiveAction,
    Terrain,
    compute_observable_actions,
)


def cell(
    terrain: Terrain = Terrain.LAND,
    *,
    owner: int | None = -1,
    armies: int | None = 0,
    visible: bool = True,
) -> CellView:
    return CellView(terrain, owner=owner, armies=armies, visible=visible)


def hidden(terrain: Terrain = Terrain.UNKNOWN) -> CellView:
    return CellView(terrain, owner=None, armies=None, visible=False)


def test_observable_actions_include_full_split_and_canonical_pass() -> None:
    board = (
        (cell(Terrain.MOUNTAIN), cell(owner=0, armies=3), hidden()),
        (cell(), cell(), cell()),
    )

    actions = compute_observable_actions(board, player_id=0)

    assert PrimitiveAction.pass_turn() in actions
    assert PrimitiveAction(False, 0, 1, Direction.DOWN, False) in actions
    assert PrimitiveAction(False, 0, 1, Direction.DOWN, True) in actions
    assert PrimitiveAction(False, 0, 1, Direction.LEFT, False) not in actions
    assert len(actions) == 5  # pass + two directions, each full and split


def test_hidden_structure_remains_observably_attemptable() -> None:
    board = (
        (
            cell(owner=0, armies=4),
            hidden(Terrain.UNKNOWN_STRUCTURE),
        ),
    )

    actions = compute_observable_actions(board, player_id=0)

    assert PrimitiveAction(False, 0, 0, Direction.RIGHT, False) in actions
    assert PrimitiveAction(False, 0, 0, Direction.RIGHT, True) in actions


def test_stale_invisible_ownership_cannot_be_used_as_a_source() -> None:
    stale_owned = CellView(
        Terrain.LAND,
        owner=0,
        armies=20,
        visible=False,
    )
    board = ((stale_owned, cell()),)

    assert compute_observable_actions(board, 0) == frozenset(
        (PrimitiveAction.pass_turn(),)
    )


@pytest.mark.parametrize(
    "source",
    (
        cell(owner=0, armies=1),
        cell(owner=1, armies=20),
        cell(owner=-1, armies=20),
    ),
)
def test_non_movable_sources_only_allow_pass(source: CellView) -> None:
    board = ((source, cell()),)

    assert compute_observable_actions(board, 0) == frozenset(
        (PrimitiveAction.pass_turn(),)
    )


def test_board_validation_fails_closed() -> None:
    with pytest.raises(ValueError, match="rectangular"):
        compute_observable_actions(((cell(),), (cell(), cell())), 0)
    with pytest.raises(ValueError, match="player_id"):
        compute_observable_actions(((cell(),),), -1)
