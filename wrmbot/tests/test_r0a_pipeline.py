from __future__ import annotations

from collections import deque
from dataclasses import replace
from hashlib import sha256

import pytest

from wrmbot import (
    CONTRACT_SCHEMA_VERSION,
    FEATURE_ORDER,
    MAX_CANDIDATES,
    MAX_PER_GENERATOR,
    OFFLINE_MAX_CANDIDATES,
    PIPELINE_PER_GENERATOR_LIMIT,
    CandidatePipeline,
    CandidatePlan,
    CaptureCityGenerator,
    CellView,
    Direction,
    DefendGeneralGenerator,
    ExecutionStatus,
    ExpandGenerator,
    FixedSelector,
    GatherGenerator,
    InterceptGenerator,
    PlanExecutor,
    PlanSelection,
    PlanType,
    PrimitiveAction,
    RuleInput,
    Terrain,
    compute_observable_actions,
    feature_vector,
)


def cell(
    owner: int = -1,
    armies: int = 0,
    terrain: Terrain = Terrain.LAND,
) -> CellView:
    return CellView(terrain, owner=owner, armies=armies, visible=True)


def hidden(terrain: Terrain = Terrain.UNKNOWN) -> CellView:
    return CellView(terrain, owner=None, armies=None, visible=False)


def make_state(
    rows: tuple[tuple[CellView, ...], ...],
    *,
    turn: int = 9,
    player_id: int = 0,
) -> RuleInput:
    return RuleInput(
        turn,
        player_id,
        rows,
        compute_observable_actions(rows, player_id),
    )


def owned_distance(
    state: RuleInput,
    start: tuple[int, int],
    target: tuple[int, int],
) -> int | None:
    """Compute an independent visible-owned BFS distance for GATHER tests."""

    distances = {start: 0}
    queue = deque((start,))
    while queue:
        row, col = queue.popleft()
        if (row, col) == target:
            return distances[(row, col)]
        for next_row, next_col in (
            (row - 1, col),
            (row + 1, col),
            (row, col - 1),
            (row, col + 1),
        ):
            coordinate = (next_row, next_col)
            if not (0 <= next_row < state.height and 0 <= next_col < state.width):
                continue
            cell = state.board[next_row][next_col]
            if coordinate in distances or not (
                cell.visible and cell.owner == state.player_id
            ):
                continue
            distances[coordinate] = distances[(row, col)] + 1
            queue.append(coordinate)
    return None


def candidate(
    plan_type: PlanType,
    action: PrimitiveAction | None = None,
    *,
    turn: int = 9,
) -> CandidatePlan:
    actions = () if action is None else (action,)
    return CandidatePlan(plan_type, actions, "test", turn)


def test_schema_v3_and_plan_type_names() -> None:
    assert CONTRACT_SCHEMA_VERSION == 3
    assert PlanType.PASS.value == "pass"
    assert PlanType.FREE_ACTION.value == "free_action"
    assert "FREE" not in PlanType.__members__


def test_candidate_id_is_stable_sha256() -> None:
    action = PrimitiveAction(False, 0, 0, Direction.RIGHT)
    first = candidate(PlanType.EXPAND, action)
    second = candidate(PlanType.EXPAND, action)

    assert first.plan_id == second.plan_id
    assert len(first.plan_id) == sha256().digest_size * 2
    int(first.plan_id, 16)


@pytest.mark.parametrize(
    "change",
    (
        {"created_turn": 10},
        {"target": (0, 1)},
        {"generator": "another"},
        {"plan_type": PlanType.GATHER},
        {"rule_score": 1.0},
        {"confidence": 0.5},
    ),
)
def test_candidate_id_changes_with_identity(change: dict[str, object]) -> None:
    action = PrimitiveAction(False, 0, 0, Direction.RIGHT)
    base = CandidatePlan(PlanType.EXPAND, (action,), "test", 9)
    changed = replace(base, **change)

    assert base.plan_id != changed.plan_id


def test_free_action_is_only_empty_candidate() -> None:
    free = candidate(PlanType.FREE_ACTION)
    assert free.actions == ()

    with pytest.raises(ValueError, match="only FREE_ACTION"):
        candidate(PlanType.EXPAND)


def test_free_action_cannot_embed_an_action() -> None:
    action = PrimitiveAction(False, 0, 0, Direction.RIGHT)
    with pytest.raises(ValueError, match="actions=\\(\\)"):
        candidate(PlanType.FREE_ACTION, action)


def test_pass_requires_one_canonical_action() -> None:
    canonical = CandidatePlan(
        PlanType.PASS, (PrimitiveAction.pass_turn(),), "test", 9
    )
    assert canonical.first_action.as_vector() == (1, 0, 0, 0, 0)

    move = PrimitiveAction(False, 0, 0, Direction.RIGHT)
    with pytest.raises(ValueError, match="canonical"):
        candidate(PlanType.PASS, move)


def test_only_pass_may_contain_pass_action() -> None:
    with pytest.raises(ValueError, match="only PASS"):
        candidate(PlanType.EXPAND, PrimitiveAction.pass_turn())


def test_feature_vector_has_fixed_order_and_zero_fill() -> None:
    features = feature_vector(source_armies=8, is_leaf=1)
    assert tuple(name for name, _ in features) == FEATURE_ORDER
    assert dict(features)["source_armies"] == 8
    assert dict(features)["capture_margin"] == 0
    assert dict(features)["defense_margin"] == 0


def test_feature_vector_rejects_unknown_names() -> None:
    with pytest.raises(ValueError, match="unknown"):
        feature_vector(land_gain=1)


def test_pipeline_always_has_exactly_two_sentinels() -> None:
    state = make_state(((cell(0, 1, Terrain.GENERAL),),))
    candidates = CandidatePipeline().evaluate(state).candidates

    assert sum(p.plan_type is PlanType.PASS for p in candidates) == 1
    assert sum(p.plan_type is PlanType.FREE_ACTION for p in candidates) == 1
    assert len(candidates) <= MAX_CANDIDATES


def test_offline_pipeline_retains_each_family_top_16_without_affecting_online_limit() -> None:
    rows = tuple(
        tuple(cell(0, 20) if (row + col) % 2 == 0 else cell(1, 1)
              for col in range(9))
        for row in range(9)
    )
    state = make_state(rows)
    pipeline = CandidatePipeline()

    assert len(pipeline.evaluate(state).candidates) <= MAX_CANDIDATES
    assert len(pipeline.evaluate_offline(state).candidates) <= OFFLINE_MAX_CANDIDATES


def test_generators_respect_per_type_limits() -> None:
    rows = tuple(
        tuple(cell(0, 20) if (row + col) % 2 == 0 else cell(1, 1)
              for col in range(9))
        for row in range(9)
    )
    state = make_state(rows)
    output = CandidatePipeline().evaluate(state)

    assert sum(p.plan_type is PlanType.EXPAND for p in output.candidates) <= (
        MAX_PER_GENERATOR
    )
    assert sum(p.plan_type is PlanType.GATHER for p in output.candidates) <= (
        MAX_PER_GENERATOR
    )
    assert sum(
        p.plan_type is PlanType.CAPTURE_CITY for p in output.candidates
    ) <= MAX_PER_GENERATOR
    assert sum(
        p.plan_type is PlanType.DEFEND_GENERAL for p in output.candidates
    ) <= MAX_PER_GENERATOR
    assert sum(p.plan_type is PlanType.INTERCEPT for p in output.candidates) <= (
        MAX_PER_GENERATOR
    )
    assert len(output.candidates) <= 5 * PIPELINE_PER_GENERATOR_LIMIT + 2


def test_expand_generates_only_full_single_step_moves() -> None:
    state = make_state(((cell(0, 5), cell(1, 1)),))
    plans = ExpandGenerator().generate(state)

    assert len(plans) == 1
    assert all(len(plan.actions) == 1 for plan in plans)
    assert all(not plan.first_action.split for plan in plans)


@pytest.mark.parametrize("defenders", (4, 5, 10))
def test_expand_rejects_known_targets_not_strictly_capturable(
    defenders: int,
) -> None:
    state = make_state(((cell(0, 5), cell(1, defenders)),))
    assert ExpandGenerator().generate(state) == ()


@pytest.mark.parametrize("terrain", (Terrain.CITY, Terrain.GENERAL))
def test_expand_leaves_visible_structures_for_r1(terrain: Terrain) -> None:
    state = make_state(((cell(0, 20), cell(1, 1, terrain)),))
    assert ExpandGenerator().generate(state) == ()


def test_capture_city_generates_only_strictly_capturable_visible_city() -> None:
    state = make_state(
        ((cell(0, 10), cell(-1, 4, Terrain.CITY), cell(1, 3, Terrain.CITY)),)
    )
    plans = CaptureCityGenerator().generate(state)

    assert [plan.target for plan in plans] == [(0, 1)]
    assert plans[0].first_action.as_vector() == (0, 0, 0, 3, 0)
    values = dict(plans[0].features)
    assert values["target_armies"] == 4
    assert values["target_value"] == 2
    assert values["route_length"] == 1


def test_capture_city_does_not_use_hidden_city_information() -> None:
    visible = make_state(((cell(0, 10), hidden(Terrain.UNKNOWN_STRUCTURE)),))
    changed_hidden = make_state(((cell(0, 10), hidden(Terrain.UNKNOWN)),))

    assert CaptureCityGenerator().generate(visible) == ()
    assert CaptureCityGenerator().generate(changed_hidden) == ()


def test_capture_city_generates_visible_owned_route_first_steps() -> None:
    state = make_state(
        ((cell(0, 9), cell(0, 3), cell(-1, 12, Terrain.CITY)),)
    )
    plans = CaptureCityGenerator().generate(state)

    assert [plan.first_action.as_vector() for plan in plans] == [(0, 0, 0, 3, 0)]
    assert all(plan.target == (0, 2) for plan in plans)
    assert [dict(plan.features)["route_length"] for plan in plans] == [2]
    assert plans[0].confidence == 0.7


def test_capture_city_route_does_not_cross_unknown_or_enemy_cells() -> None:
    state = make_state(
        ((cell(0, 9), hidden(), cell(-1, 4, Terrain.CITY)),)
    )
    assert CaptureCityGenerator().generate(state) == ()


def test_defend_general_moves_reserves_toward_general_on_visible_threat() -> None:
    state = make_state(
        ((
            cell(0, 8, Terrain.GENERAL),
            cell(0, 2),
            cell(0, 9),
            cell(1, 12),
        ),)
    )
    plans = DefendGeneralGenerator().generate(state)

    assert plans
    assert all(plan.target == (0, 0) for plan in plans)
    assert all(plan.first_action.row != 0 or plan.first_action.col != 0 for plan in plans)
    assert plans[0].first_action.as_vector() == (0, 0, 1, 2, 0)
    values = dict(plans[0].features)
    assert values["threat_distance"] == 3
    assert values["defense_margin"] == -4


def test_defend_general_ignores_hidden_enemy_and_does_not_leak() -> None:
    baseline = make_state(((cell(0, 8, Terrain.GENERAL), cell(0, 9), hidden()),))
    altered = make_state(((cell(0, 8, Terrain.GENERAL), cell(0, 9), hidden(Terrain.UNKNOWN_STRUCTURE)),))

    assert DefendGeneralGenerator().generate(baseline) == ()
    assert DefendGeneralGenerator().generate(altered) == ()


def test_defend_general_visible_threat_path_respects_mountains() -> None:
    blocked = make_state(
        ((
            cell(0, 8, Terrain.GENERAL),
            cell(0, 9),
            cell(-1, 0, Terrain.MOUNTAIN),
            cell(1, 12),
        ),)
    )
    assert DefendGeneralGenerator().generate(blocked) == ()


def test_defend_general_includes_owned_visible_route_reinforcement() -> None:
    state = make_state(
        (
            (cell(0, 8, Terrain.GENERAL), cell(-1, 0), cell(0, 4), cell(0, 9)),
            (cell(-1, 0, Terrain.MOUNTAIN), cell(1, 12), cell(-1, 0), cell(-1, 0)),
        )
    )
    plans = DefendGeneralGenerator().generate(state)

    route_plans = [plan for plan in plans if plan.generator.endswith(".visible_route")]
    assert route_plans
    assert all(plan.first_action.destination is not None for plan in route_plans)
    assert all(dict(plan.features)["threat_distance"] > 0 for plan in route_plans)


def test_intercept_proposes_immediate_visible_threat_removal() -> None:
    state = make_state(
        ((
            cell(0, 8, Terrain.GENERAL),
            cell(0, 7),
            cell(1, 4),
        ),)
    )
    plans = InterceptGenerator().generate(state)

    assert plans[0].generator.endswith(".intercept")
    assert plans[0].plan_type is PlanType.INTERCEPT
    assert plans[0].target == (0, 2)
    assert plans[0].first_action.as_vector() == (0, 0, 1, 3, 0)
    assert dict(plans[0].features)["capture_margin"] == 2


def test_intercept_never_moves_from_general() -> None:
    state = make_state(
        ((cell(0, 8, Terrain.GENERAL), cell(1, 2)),)
    )
    assert InterceptGenerator().generate(state) == ()


def test_intercept_keeps_options_for_multiple_visible_threats() -> None:
    state = make_state(
        (
            (cell(0, 8, Terrain.GENERAL), cell(0, 7), cell(1, 4)),
            (cell(0, 7), cell(0, 7), cell(1, 5)),
        )
    )
    intercepts = InterceptGenerator().generate(state)

    assert {plan.target for plan in intercepts} == {(0, 2), (1, 2)}


def test_expand_priority_is_enemy_neutral_fog_unknown_structure() -> None:
    state = make_state(
        (
            (cell(-1, 0), cell(0, 8), hidden()),
            (cell(1, 1), cell(0, 8), hidden(Terrain.UNKNOWN_STRUCTURE)),
        )
    )
    plans = ExpandGenerator().generate(state)
    targets = [plan.target for plan in plans]

    assert targets.index((1, 0)) < targets.index((0, 0))
    assert targets.index((0, 2)) < targets.index((1, 2))


def test_expand_unknown_confidence_is_lower_than_known() -> None:
    state = make_state(((cell(1, 1), cell(0, 8), hidden()),))
    plans = ExpandGenerator().generate(state)
    confidence = {plan.target: plan.confidence for plan in plans}

    assert confidence[(0, 0)] > confidence[(0, 2)]


def test_gather_ranks_leaf_moves_toward_anchor() -> None:
    state = make_state(
        (
            (cell(0, 1, Terrain.GENERAL), cell(0, 2), cell(0, 7)),
            (cell(-1, 0), cell(-1, 0), cell(1, 2)),
        )
    )
    plans = GatherGenerator().generate(state)

    leaf_plans = [plan for plan in plans if dict(plan.features)["is_leaf"] == 1]
    assert len(leaf_plans) == 1
    assert leaf_plans[0].first_action.as_vector() == (0, 0, 2, 2, 0)
    assert dict(leaf_plans[0].features)["anchor_distance"] == 2


def test_gather_can_move_internal_nodes_only_toward_anchor() -> None:
    state = make_state(
        (
            (cell(0, 1, Terrain.GENERAL), cell(0, 9), cell(0, 1)),
            (cell(-1, 0), cell(-1, 0), cell(1, 2)),
        )
    )
    plans = GatherGenerator().generate(state)

    internal = [plan for plan in plans if plan.first_action.col == 1]
    assert internal
    assert all(dict(plan.features)["is_leaf"] == 0 for plan in internal)
    assert {
        plan.first_action.destination for plan in internal
    } <= {(0, 0), (0, 2)}


def test_gather_enumerates_only_strictly_decreasing_steps() -> None:
    state = make_state(
        (
            (cell(0, 1, Terrain.GENERAL), cell(0, 8), cell(0, 8)),
            (cell(-1, 0), cell(-1, 0), cell(1, 2)),
        )
    )
    plans = GatherGenerator().generate(state)

    assert plans
    assert all(plan.target is not None for plan in plans)
    assert all(plan.first_action.destination is not None for plan in plans)
    # Verify the loop guard independently of the implementation's feature
    # value: every source-to-anchor route must shorten by exactly one step.
    for plan in plans:
        source = (plan.first_action.row, plan.first_action.col)
        destination = plan.first_action.destination
        assert destination is not None
        source_distance = owned_distance(state, source, plan.target)
        destination_distance = owned_distance(state, destination, plan.target)
        assert source_distance is not None
        assert destination_distance is not None
        assert destination_distance == source_distance - 1
        assert dict(plan.features)["anchor_distance"] == source_distance


def test_gather_uses_at_most_two_anchors() -> None:
    state = make_state(
        (
            (cell(1, 1), cell(0, 2), cell(1, 1)),
            (cell(0, 5), cell(0, 5), cell(0, 5)),
            (hidden(), cell(0, 2), cell(-1, 0)),
        )
    )
    targets = {plan.target for plan in GatherGenerator().generate(state)}
    assert len(targets) <= 2


def test_fixed_selector_prefers_defend_intercept_city_expand_gather_then_pass() -> None:
    state = make_state(((cell(0, 3), cell(1, 1)),))
    move = PrimitiveAction(False, 0, 0, Direction.RIGHT)
    plans = (
        candidate(PlanType.PASS, PrimitiveAction.pass_turn()),
        candidate(PlanType.GATHER, move),
        candidate(PlanType.EXPAND, move),
        candidate(PlanType.CAPTURE_CITY, move),
        candidate(PlanType.INTERCEPT, move),
        candidate(PlanType.DEFEND_GENERAL, move),
    )

    assert FixedSelector().select(state, plans).candidate.plan_type is (
        PlanType.DEFEND_GENERAL
    )

    without_defense = tuple(plan for plan in plans if plan.plan_type is not PlanType.DEFEND_GENERAL)
    assert FixedSelector().select(state, without_defense).candidate.plan_type is PlanType.INTERCEPT


def test_fixed_selector_skips_free_action() -> None:
    state = make_state(((cell(0, 1),),))
    plans = (
        candidate(PlanType.FREE_ACTION),
        candidate(PlanType.PASS, PrimitiveAction.pass_turn()),
    )

    assert FixedSelector().select(state, plans).candidate.plan_type is (
        PlanType.PASS
    )


def test_free_selection_requires_raw_action() -> None:
    free = candidate(PlanType.FREE_ACTION)
    with pytest.raises(ValueError, match="requires a raw action"):
        PlanSelection(free, 9, 0)


def test_non_free_selection_forbids_raw_action() -> None:
    move = PrimitiveAction(False, 0, 0, Direction.RIGHT)
    plan = candidate(PlanType.EXPAND, move)
    with pytest.raises(ValueError, match="only FREE_ACTION"):
        PlanSelection(plan, 9, 0, move)


def test_executor_returns_selected_observable_move() -> None:
    state = make_state(((cell(0, 5), cell(1, 1)),))
    plans = CandidatePipeline().evaluate(state).candidates
    result = PlanExecutor().execute(state, plans, FixedSelector())

    assert result.action.as_vector() == (0, 0, 0, 3, 0)
    assert result.status is ExecutionStatus.EXECUTED
    assert result.rejected == ()


def test_executor_reselects_after_stale_candidate() -> None:
    state = make_state(((cell(0, 5), cell(1, 1)),), turn=9)
    move = PrimitiveAction(False, 0, 0, Direction.RIGHT)
    plans = (
        candidate(PlanType.EXPAND, move, turn=8),
        candidate(PlanType.PASS, PrimitiveAction.pass_turn(), turn=9),
    )
    result = PlanExecutor().execute(state, plans, FixedSelector())

    assert result.action == PrimitiveAction.pass_turn()
    assert result.status is ExecutionStatus.FALLBACK_PASS
    assert result.rejected[0][1] == "stale_turn"


def test_executor_reselects_after_observably_illegal_candidate() -> None:
    state = make_state(((cell(0, 1), cell(-1, 0)),))
    illegal = PrimitiveAction(False, 0, 0, Direction.RIGHT)
    plans = (
        candidate(PlanType.EXPAND, illegal),
        candidate(PlanType.PASS, PrimitiveAction.pass_turn()),
    )
    result = PlanExecutor().execute(state, plans, FixedSelector())

    assert result.action.as_vector() == (1, 0, 0, 0, 0)
    assert result.rejected[0][1] == "not_observably_legal"


def test_pipeline_and_action_are_deterministic() -> None:
    state = make_state(
        ((cell(0, 7), hidden(), cell(1, 2)), (cell(0, 4), cell(-1, 0), hidden()))
    )
    pipeline = CandidatePipeline()
    first = pipeline.evaluate(state)
    second = pipeline.evaluate(state)

    assert first == second
    first_action = PlanExecutor().execute(
        state, first.candidates, FixedSelector()
    ).action
    second_action = PlanExecutor().execute(
        state, second.candidates, FixedSelector()
    ).action
    assert first_action == second_action
