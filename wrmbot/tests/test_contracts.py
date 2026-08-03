from dataclasses import FrozenInstanceError

import pytest

from wrmbot import (
    BOT_NAME,
    CONTRACT_SCHEMA_VERSION,
    CandidatePlan,
    CellView,
    Direction,
    PlanType,
    PrimitiveAction,
    RuleEngine,
    RuleInput,
    RuleOutput,
    Terrain,
    feature_vector,
)


def visible_land(owner: int = 0, armies: int = 2) -> CellView:
    return CellView(Terrain.LAND, owner=owner, armies=armies, visible=True)


def test_public_identity_is_wrmbot() -> None:
    assert BOT_NAME == "WrmBot"


def test_action_round_trip_matches_simulator_protocol() -> None:
    action = PrimitiveAction.from_vector([0, 2, 3, 1, 1])

    assert action.as_vector() == (0, 2, 3, 1, 1)
    assert action.direction is Direction.DOWN
    assert action.destination == (3, 3)
    assert PrimitiveAction.pass_turn().as_vector() == (1, 0, 0, 0, 0)


@pytest.mark.parametrize(
    "vector",
    ([0, 1, 2, 3], [2, 0, 0, 0, 0], [0, 0, 0, 4, 0]),
)
def test_invalid_action_vectors_are_rejected(vector: list[int]) -> None:
    with pytest.raises((TypeError, ValueError)):
        PrimitiveAction.from_vector(vector)


def test_pass_has_one_canonical_representation() -> None:
    with pytest.raises(ValueError, match="canonical"):
        PrimitiveAction(True, row=1)


def test_contracts_are_immutable() -> None:
    action = PrimitiveAction(False, 0, 0, Direction.RIGHT)

    with pytest.raises(FrozenInstanceError):
        action.row = 1  # type: ignore[misc]


def test_rule_input_validates_shape_and_legal_action_bounds() -> None:
    board = (
        (visible_land(), visible_land()),
        (visible_land(), visible_land()),
    )
    move = PrimitiveAction(False, 0, 0, Direction.RIGHT)
    state = RuleInput(10, 0, board, frozenset((move, PrimitiveAction.pass_turn())))

    assert (state.height, state.width) == (2, 2)
    assert state.is_observably_legal(move)
    assert state.schema_version == CONTRACT_SCHEMA_VERSION

    off_board = PrimitiveAction(False, 0, 0, Direction.UP)
    with pytest.raises(ValueError, match="inside"):
        RuleInput(
            10,
            0,
            board,
            frozenset((off_board, PrimitiveAction.pass_turn())),
        )


def test_observable_actions_require_canonical_pass() -> None:
    board = ((visible_land(),),)

    with pytest.raises(ValueError, match="canonical pass"):
        RuleInput(10, 0, board, frozenset())


def test_schema_versions_fail_closed() -> None:
    board = ((visible_land(),),)

    with pytest.raises(ValueError, match="schema_version"):
        RuleInput(
            10,
            0,
            board,
            frozenset((PrimitiveAction.pass_turn(),)),
            schema_version=999,
        )
    with pytest.raises(ValueError, match="schema_version"):
        RuleOutput((), schema_version=999)


def test_visible_cell_requires_current_values() -> None:
    with pytest.raises(ValueError, match="visible"):
        CellView(Terrain.LAND, visible=True)
    assert CellView(
        Terrain.MOUNTAIN,
        owner=None,
        armies=0,
        visible=True,
    ).owner is None


def test_candidate_and_output_invariants() -> None:
    action = PrimitiveAction(False, 0, 0, Direction.RIGHT)
    candidate = CandidatePlan(
        PlanType.EXPAND,
        (action,),
        "test.expand",
        7,
        target=(0, 1),
        rule_score=3.5,
        confidence=0.75,
        features=feature_vector(frontier_gain=2.0, source_risk=0.2),
    )

    assert candidate.first_action is action
    assert RuleOutput((candidate,)).candidates == (candidate,)

    with pytest.raises(ValueError, match="unique"):
        RuleOutput((candidate, candidate))
    with pytest.raises(ValueError, match="fixed schema"):
        CandidatePlan(
            PlanType.EXPAND,
            (action,),
            "test.expand",
            7,
            features=(("risk", 1.0), ("risk", 2.0)),
        )


def test_rule_engine_is_a_structural_protocol() -> None:
    class StubEngine:
        def evaluate(self, state: RuleInput, /) -> RuleOutput:
            return RuleOutput((), ("no rules installed",))

    assert isinstance(StubEngine(), RuleEngine)
