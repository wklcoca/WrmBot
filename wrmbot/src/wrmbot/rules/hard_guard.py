"""WrmBot guards derived only from the player's observation."""

from __future__ import annotations

from collections.abc import Sequence

from .contracts import CellView, Direction, PrimitiveAction, Terrain


def compute_observable_actions(
    board: Sequence[Sequence[CellView]],
    player_id: int,
) -> frozenset[PrimitiveAction]:
    """Return actions that are legal according to currently observable facts.

    An invisible structure can be either a city or a mountain. Moving into it
    therefore remains an observable action: the real environment may reject
    the move if the structure is a hidden mountain. Removing that action with
    full simulator state would leak fog information.
    """

    height, width = _validate_board(board)
    if type(player_id) is not int or player_id < 0:
        raise ValueError("player_id must be a non-negative integer")

    actions: set[PrimitiveAction] = {PrimitiveAction.pass_turn()}
    for row_index, row in enumerate(board):
        for col_index, source in enumerate(row):
            if (
                not source.visible
                or source.owner != player_id
                or source.armies is None
                or source.armies <= 1
            ):
                continue

            for direction in Direction:
                row_delta, col_delta = direction.delta
                dest_row = row_index + row_delta
                dest_col = col_index + col_delta
                if not (0 <= dest_row < height and 0 <= dest_col < width):
                    continue
                if board[dest_row][dest_col].terrain is Terrain.MOUNTAIN:
                    continue

                actions.add(
                    PrimitiveAction(
                        False,
                        row_index,
                        col_index,
                        direction,
                        False,
                    )
                )
                actions.add(
                    PrimitiveAction(
                        False,
                        row_index,
                        col_index,
                        direction,
                        True,
                    )
                )

    return frozenset(actions)


def _validate_board(board: Sequence[Sequence[CellView]]) -> tuple[int, int]:
    if not isinstance(board, Sequence) or not board:
        raise ValueError("board must contain at least one row")
    first_row = board[0]
    if not isinstance(first_row, Sequence) or not first_row:
        raise ValueError("board rows must contain at least one cell")

    width = len(first_row)
    for row in board:
        if not isinstance(row, Sequence) or len(row) != width:
            raise ValueError("board must be rectangular")
        if any(not isinstance(cell, CellView) for cell in row):
            raise TypeError("board rows must contain only CellView values")

    return len(board), width
