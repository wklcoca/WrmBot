"""Deterministic R0 candidate generators."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from time import perf_counter_ns

from .contracts import (
    CandidatePlan,
    CellView,
    Direction,
    PlanGenerator,
    PlanType,
    PrimitiveAction,
    RuleInput,
    RuleOutput,
    Terrain,
    feature_vector,
)


MAX_PER_GENERATOR = 16
MAX_CANDIDATES = 48
OFFLINE_MAX_CANDIDATES = 5 * MAX_PER_GENERATOR + 2
# Public generators retain their 16-plan exploration cap for offline work.
# The online pipeline stays below the 48-plan budget: five families × 9 plus
# the two sentinel candidates yields an absolute maximum of 47.
PIPELINE_PER_GENERATOR_LIMIT = 9
_GENERATOR_NAME = "wrmbot.r1"


@dataclass(frozen=True, slots=True)
class GenerationResult:
    output: RuleOutput
    generator_ms: tuple[tuple[str, float], ...]


def _neighbors(
    state: RuleInput, row: int, col: int
) -> tuple[tuple[int, int, Direction], ...]:
    result = []
    for direction in Direction:
        row_delta, col_delta = direction.delta
        next_row, next_col = row + row_delta, col + col_delta
        if 0 <= next_row < state.height and 0 <= next_col < state.width:
            result.append((next_row, next_col, direction))
    return tuple(result)


def _source_risk(state: RuleInput, row: int, col: int) -> float:
    source = state.board[row][col]
    assert source.armies is not None
    strongest_enemy = 0
    exposed_edges = 0
    for next_row, next_col, _ in _neighbors(state, row, col):
        neighbor = state.board[next_row][next_col]
        if not neighbor.visible:
            exposed_edges += 1
        elif (
            neighbor.owner is not None
            and neighbor.owner not in (-1, state.player_id)
            and neighbor.armies is not None
        ):
            strongest_enemy = max(strongest_enemy, neighbor.armies)
    return float(strongest_enemy + exposed_edges) / max(source.armies, 1)


def _frontier_gain(state: RuleInput, row: int, col: int) -> float:
    gain = 0
    for next_row, next_col, _ in _neighbors(state, row, col):
        neighbor = state.board[next_row][next_col]
        if not (neighbor.visible and neighbor.owner == state.player_id):
            gain += 1
    return float(gain)


@dataclass(frozen=True, slots=True)
class ExpandGenerator:
    """Generate strictly capturable or observably attemptable full moves."""

    limit: int = MAX_PER_GENERATOR

    def generate(self, state: RuleInput, /) -> tuple[CandidatePlan, ...]:
        ranked: list[
            tuple[tuple[object, ...], CandidatePlan]
        ] = []
        for action in sorted(
            state.observable_actions, key=PrimitiveAction.as_vector
        ):
            if action.is_pass or action.split:
                continue
            destination = action.destination
            assert destination is not None
            target_row, target_col = destination
            source = state.board[action.row][action.col]
            target = state.board[target_row][target_col]
            if target.terrain in (Terrain.CITY, Terrain.GENERAL):
                continue
            if target.visible and target.owner == state.player_id:
                continue
            assert source.armies is not None

            capture_margin = 0.0
            if target.visible:
                if target.armies is None or source.armies - 1 <= target.armies:
                    continue
                capture_margin = float(source.armies - 1 - target.armies)
                if target.owner not in (-1, state.player_id):
                    category, confidence = 0, 1.0
                elif target.owner == -1:
                    category, confidence = 1, 1.0
                else:
                    continue
            elif target.terrain is Terrain.UNKNOWN:
                category, confidence = 2, 0.55
            elif target.terrain is Terrain.UNKNOWN_STRUCTURE:
                category, confidence = 3, 0.25
            else:
                continue

            risk = _source_risk(state, action.row, action.col)
            frontier = _frontier_gain(state, target_row, target_col)
            score = (
                400.0
                - 100.0 * category
                + capture_margin
                + frontier
                - risk
            )
            plan = CandidatePlan(
                plan_type=PlanType.EXPAND,
                actions=(action,),
                generator=f"{_GENERATOR_NAME}.expand",
                created_turn=state.turn,
                target=destination,
                rule_score=score,
                confidence=confidence,
                features=feature_vector(
                    source_armies=source.armies,
                    movable_armies=source.armies - 1,
                    capture_margin=capture_margin,
                    fog_type=category - 1 if category >= 2 else 0,
                    frontier_gain=frontier,
                    source_risk=risk,
                ),
            )
            rank = (
                category,
                -capture_margin,
                -frontier,
                risk,
                action.as_vector(),
                destination,
            )
            ranked.append((rank, plan))

        ranked.sort(key=lambda item: item[0])
        return tuple(plan for _, plan in ranked[: self.limit])


def _anchor_kind(state: RuleInput, row: int, col: int) -> int | None:
    cell = state.board[row][col]
    if not (cell.visible and cell.owner == state.player_id):
        return None
    kinds: list[int] = []
    for next_row, next_col, _ in _neighbors(state, row, col):
        neighbor = state.board[next_row][next_col]
        if (
            neighbor.visible
            and neighbor.owner is not None
            and neighbor.owner not in (-1, state.player_id)
        ):
            kinds.append(0)
        elif not neighbor.visible and neighbor.terrain in (
            Terrain.UNKNOWN,
            Terrain.UNKNOWN_STRUCTURE,
        ):
            kinds.append(1)
        elif neighbor.visible and neighbor.owner == -1:
            kinds.append(2)
    if kinds:
        return min(kinds)
    if cell.terrain is Terrain.GENERAL:
        return 3
    return None


def _bfs(
    state: RuleInput, anchor: tuple[int, int]
) -> tuple[dict[tuple[int, int], int], dict[tuple[int, int], tuple[int, int]]]:
    distances = {anchor: 0}
    parents: dict[tuple[int, int], tuple[int, int]] = {}
    queue = deque((anchor,))
    while queue:
        row, col = queue.popleft()
        for next_row, next_col, _ in _neighbors(state, row, col):
            coordinate = (next_row, next_col)
            neighbor = state.board[next_row][next_col]
            if coordinate in distances or not (
                neighbor.visible and neighbor.owner == state.player_id
            ):
                continue
            distances[coordinate] = distances[(row, col)] + 1
            parents[coordinate] = (row, col)
            queue.append(coordinate)
    return distances, parents


def _direction_between(
    source: tuple[int, int], destination: tuple[int, int]
) -> Direction:
    delta = destination[0] - source[0], destination[1] - source[1]
    for direction in Direction:
        if direction.delta == delta:
            return direction
    raise ValueError("source and destination must be adjacent")


def _visible_general(state: RuleInput) -> tuple[int, int] | None:
    for row in range(state.height):
        for col in range(state.width):
            cell = state.board[row][col]
            if (
                cell.visible
                and cell.owner == state.player_id
                and cell.terrain is Terrain.GENERAL
            ):
                return row, col
    return None


def _visible_passable_distances(
    state: RuleInput, start: tuple[int, int]
) -> dict[tuple[int, int], int]:
    """Shortest paths through only cells whose terrain is currently visible.

    This is a conservative threat lower bound: it deliberately does *not*
    assume that fog is land.  A visible mountain therefore blocks the route,
    while an unknown cell stops it until a future observation reveals more.
    """

    distances = {start: 0}
    queue = deque((start,))
    while queue:
        row, col = queue.popleft()
        for next_row, next_col, _ in _neighbors(state, row, col):
            coordinate = next_row, next_col
            cell = state.board[next_row][next_col]
            if coordinate in distances or not (
                cell.visible and cell.terrain is not Terrain.MOUNTAIN
            ):
                continue
            distances[coordinate] = distances[(row, col)] + 1
            queue.append(coordinate)
    return distances


@dataclass(frozen=True, slots=True)
class CaptureCityGenerator:
    """Propose safe visible first steps toward known cities.

    A candidate is not a commitment to a multi-turn route.  It is a single
    full move on a fully visible, owned path that decreases its distance to a
    city.  The selector may therefore compare several cities and several
    sources without the generator smuggling in a strategic priority chain.
    """

    limit: int = MAX_PER_GENERATOR

    def generate(self, state: RuleInput, /) -> tuple[CandidatePlan, ...]:
        ranked: list[tuple[tuple[object, ...], CandidatePlan]] = []
        for target_row in range(state.height):
            for target_col in range(state.width):
                target = state.board[target_row][target_col]
                if not (
                    target.visible
                    and target.terrain is Terrain.CITY
                    and target.owner != state.player_id
                    and target.armies is not None
                ):
                    continue
                target_coordinate = target_row, target_col
                value = 3.0 if target.owner not in (-1, state.player_id) else 2.0
                distances = {target_coordinate: 0}
                parents: dict[tuple[int, int], tuple[int, int]] = {}
                queue = deque((target_coordinate,))
                while queue:
                    row, col = queue.popleft()
                    for next_row, next_col, _ in _neighbors(state, row, col):
                        coordinate = next_row, next_col
                        cell = state.board[next_row][next_col]
                        if coordinate in distances or not (
                            cell.visible and cell.owner == state.player_id
                        ):
                            continue
                        distances[coordinate] = distances[(row, col)] + 1
                        parents[coordinate] = (row, col)
                        queue.append(coordinate)
                for source_coordinate, route_length in distances.items():
                    if route_length == 0:
                        continue
                    row, col = source_coordinate
                    source = state.board[row][col]
                    assert source.armies is not None
                    if source.armies <= 1:
                        continue
                    next_step = parents[source_coordinate]
                    action = PrimitiveAction(
                        False, row, col, _direction_between(source_coordinate, next_step)
                    )
                    if action not in state.observable_actions:
                        continue
                    margin = float(source.armies - 1 - target.armies)
                    # A route may approach a city that is not yet affordable,
                    # but a one-step route is the capture itself and must not
                    # spend armies on a known futile attack.
                    if route_length == 1 and margin <= 0:
                        continue
                    risk = _source_risk(state, row, col)
                    # A directly capturable city is high confidence; an
                    # approach is an observable route proposal, not a promise
                    # that its eventual attack will succeed after future turns.
                    confidence = 1.0 if route_length == 1 and margin > 0 else 0.7
                    score = (
                        500.0
                        + 50.0 * value
                        + max(0.0, margin)
                        - 8.0 * (route_length - 1)
                        - risk
                    )
                    plan = CandidatePlan(
                        PlanType.CAPTURE_CITY,
                        (action,),
                        f"{_GENERATOR_NAME}.capture_city",
                        state.turn,
                        target_coordinate,
                        score,
                        confidence,
                        feature_vector(
                            source_armies=source.armies,
                            movable_armies=source.armies - 1,
                            capture_margin=margin,
                            source_risk=risk,
                            target_armies=target.armies,
                            target_value=value,
                            route_length=route_length,
                        ),
                    )
                    ranked.append((
                        (-value, route_length, -max(0.0, margin), risk,
                         action.as_vector(), target_coordinate),
                        plan,
                    ))
        ranked.sort(key=lambda item: item[0])
        return tuple(plan for _, plan in ranked[: self.limit])


@dataclass(frozen=True, slots=True)
class DefendGeneralGenerator:
    """Move visible owned reserves toward the general under visible threat.

    The threat signal deliberately uses only currently visible enemy armies.
    It borrows the defensive-lock idea from established rule bots without
    preserving their mutable state or hard-coded strategic priority chains.
    """

    limit: int = MAX_PER_GENERATOR
    threat_radius: int = 8

    def generate(self, state: RuleInput, /) -> tuple[CandidatePlan, ...]:
        general = _visible_general(state)
        if general is None:
            return ()
        general_cell = state.board[general[0]][general[1]]
        assert general_cell.armies is not None
        threats: list[tuple[int, int, int, int]] = []
        visible_distances = _visible_passable_distances(state, general)
        for row in range(state.height):
            for col in range(state.width):
                cell = state.board[row][col]
                if not (
                    cell.visible
                    and cell.owner is not None
                    and cell.owner not in (-1, state.player_id)
                    and cell.armies is not None
                ):
                    continue
                distance = visible_distances.get((row, col))
                if distance is not None and distance <= self.threat_radius:
                    threats.append((distance, -cell.armies, row, col))
        if not threats:
            return ()
        threats.sort()
        threat_distance, negative_enemy_armies, threat_row, threat_col = threats[0]
        enemy_armies = -negative_enemy_armies
        defense_margin = float(general_cell.armies - enemy_armies)
        distances, parents = _bfs(state, general)
        ranked: list[tuple[tuple[object, ...], CandidatePlan]] = []

        for source, route_length in distances.items():
            if route_length == 0:
                continue
            row, col = source
            source_cell = state.board[row][col]
            if source_cell.armies is None or source_cell.armies <= 1:
                continue
            next_step = parents[source]
            action = PrimitiveAction(False, row, col, _direction_between(source, next_step))
            if action not in state.observable_actions:
                continue
            risk = _source_risk(state, row, col)
            score = (
                700.0
                + 20.0 * max(0.0, -defense_margin)
                + 10.0 * (self.threat_radius - threat_distance)
                + source_cell.armies
                - route_length
                - risk
            )
            plan = CandidatePlan(
                PlanType.DEFEND_GENERAL,
                (action,),
                f"{_GENERATOR_NAME}.defend_general",
                state.turn,
                general,
                score,
                1.0,
                feature_vector(
                    source_armies=source_cell.armies,
                    movable_armies=source_cell.armies - 1,
                    source_risk=risk,
                    anchor_distance=route_length,
                    target_armies=enemy_armies,
                    target_value=4.0,
                    route_length=route_length,
                    threat_distance=threat_distance,
                    defense_margin=defense_margin,
                ),
            )
            ranked.append((
                (threat_distance, defense_margin, route_length, -source_cell.armies, risk, action.as_vector()),
                plan,
            ))
        # Some defensive staging moves occur on a visible passable route that
        # is not yet an all-owned connected tree (for example, a reserve is
        # converging before the corridor is fully consolidated).  The move is
        # still locally safe and observable when it stays on owned tiles and
        # strictly decreases visible distance to our general.  Generate only
        # that one step; do not infer a future route through fog or enemies.
        existing_actions = {plan.first_action for _, plan in ranked}
        for action in sorted(state.observable_actions, key=PrimitiveAction.as_vector):
            if action.is_pass or action.split or action in existing_actions:
                continue
            source = action.row, action.col
            destination = action.destination
            assert destination is not None
            source_distance = visible_distances.get(source)
            destination_distance = visible_distances.get(destination)
            source_cell = state.board[source[0]][source[1]]
            destination_cell = state.board[destination[0]][destination[1]]
            if (
                source == general
                or source_distance is None
                or destination_distance is None
                or destination_distance >= source_distance
                or not (destination_cell.visible and destination_cell.owner == state.player_id)
                or source_cell.armies is None
                or source_cell.armies <= 1
            ):
                continue
            risk = _source_risk(state, source[0], source[1])
            plan = CandidatePlan(
                PlanType.DEFEND_GENERAL,
                (action,),
                f"{_GENERATOR_NAME}.defend_general.visible_route",
                state.turn,
                general,
                650.0
                + 20.0 * max(0.0, -defense_margin)
                + 10.0 * (self.threat_radius - threat_distance)
                + source_cell.armies - source_distance - risk,
                0.8,
                feature_vector(
                    source_armies=source_cell.armies,
                    movable_armies=source_cell.armies - 1,
                    source_risk=risk,
                    anchor_distance=source_distance,
                    target_armies=enemy_armies,
                    target_value=4.0,
                    route_length=source_distance,
                    threat_distance=threat_distance,
                    defense_margin=defense_margin,
                ),
            )
            ranked.append((
                (threat_distance, defense_margin, source_distance, -source_cell.armies, risk, action.as_vector()),
                plan,
            ))
        ranked.sort(key=lambda item: item[0])
        return tuple(plan for _, plan in ranked[: self.limit])


@dataclass(frozen=True, slots=True)
class InterceptGenerator:
    """Propose immediate removals of visible threats on a general route.

    Interception is intentionally distinct from general defense: it removes a
    currently visible enemy army rather than merely moving reserves toward the
    general.  Both the route and the attack are restricted to the current
    observation, so this generator cannot infer a fogged continuation.
    """

    limit: int = MAX_PER_GENERATOR
    threat_radius: int = 8

    def generate(self, state: RuleInput, /) -> tuple[CandidatePlan, ...]:
        general = _visible_general(state)
        if general is None:
            return ()
        general_cell = state.board[general[0]][general[1]]
        assert general_cell.armies is not None
        distances = _visible_passable_distances(state, general)
        ranked: list[tuple[tuple[object, ...], CandidatePlan]] = []
        for action in sorted(state.observable_actions, key=PrimitiveAction.as_vector):
            if action.is_pass or action.split or (action.row, action.col) == general:
                continue
            destination = action.destination
            assert destination is not None
            target = state.board[destination[0]][destination[1]]
            source = state.board[action.row][action.col]
            if not (
                target.visible
                and target.owner is not None
                and target.owner not in (-1, state.player_id)
                and target.armies is not None
                and source.armies is not None
            ):
                continue
            threat_distance = distances.get(destination)
            if threat_distance is None or threat_distance > self.threat_radius:
                continue
            capture_margin = float(source.armies - 1 - target.armies)
            if capture_margin <= 0.0:
                continue
            defense_margin = float(general_cell.armies - target.armies)
            risk = _source_risk(state, action.row, action.col)
            plan = CandidatePlan(
                PlanType.INTERCEPT,
                (action,),
                f"{_GENERATOR_NAME}.intercept",
                state.turn,
                destination,
                800.0 + 20.0 * max(0.0, -defense_margin)
                + 10.0 * (self.threat_radius - threat_distance)
                + source.armies - risk,
                1.0,
                feature_vector(
                    source_armies=source.armies,
                    movable_armies=source.armies - 1,
                    capture_margin=capture_margin,
                    source_risk=risk,
                    target_armies=target.armies,
                    target_value=4.0,
                    route_length=1,
                    threat_distance=threat_distance,
                    defense_margin=defense_margin,
                ),
            )
            ranked.append((
                (threat_distance, defense_margin, -source.armies, risk, action.as_vector()),
                plan,
            ))
        ranked.sort(key=lambda item: item[0])
        return tuple(plan for _, plan in ranked[: self.limit])


@dataclass(frozen=True, slots=True)
class GatherGenerator:
    """Move visible owned units toward at most two stable anchors.

    A gather move must stay on the currently visible, owned component and
    strictly reduce its BFS distance to the selected anchor.  Leaf nodes are
    ranked first, but internal nodes are also eligible: human transfer traces
    frequently move through a junction before the branch has been cleared.
    Strict distance reduction is the loop guard and keeps this generator
    limited to a single observable step.
    """

    limit: int = MAX_PER_GENERATOR
    anchor_limit: int = 2

    def generate(self, state: RuleInput, /) -> tuple[CandidatePlan, ...]:
        anchor_options: list[tuple[int, int, int]] = []
        for row in range(state.height):
            for col in range(state.width):
                kind = _anchor_kind(state, row, col)
                if kind is not None:
                    anchor_options.append((kind, row, col))
        anchor_options.sort()
        anchors = anchor_options[: self.anchor_limit]

        best_by_action: dict[
            PrimitiveAction, tuple[tuple[object, ...], CandidatePlan]
        ] = {}
        for anchor_kind, anchor_row, anchor_col in anchors:
            anchor = (anchor_row, anchor_col)
            distances, parents = _bfs(state, anchor)
            children = {coordinate: 0 for coordinate in distances}
            for parent in parents.values():
                children[parent] += 1
            for source, distance in distances.items():
                if distance == 0:
                    continue
                row, col = source
                source_cell = state.board[row][col]
                if source_cell.armies is None or source_cell.armies <= 1:
                    continue
                is_leaf = int(children[source] == 0)
                # There may be more than one shortest next step. Enumerating
                # every strictly decreasing neighbor avoids baking a hidden
                # BFS tie-break into the policy while preserving acyclicity.
                for next_row, next_col, direction in _neighbors(state, row, col):
                    if distances.get((next_row, next_col)) != distance - 1:
                        continue
                    action = PrimitiveAction(
                        False, row, col, direction, False
                    )
                    if action not in state.observable_actions:
                        continue
                    risk = _source_risk(state, row, col)
                    score = (
                        300.0
                        - 50.0 * anchor_kind
                        + 25.0 * is_leaf
                        + source_cell.armies
                        + distance
                        - risk
                    )
                    plan = CandidatePlan(
                        plan_type=PlanType.GATHER,
                        actions=(action,),
                        generator=f"{_GENERATOR_NAME}.gather",
                        created_turn=state.turn,
                        target=anchor,
                        rule_score=score,
                        confidence=1.0,
                        features=feature_vector(
                            source_armies=source_cell.armies,
                            movable_armies=source_cell.armies - 1,
                            source_risk=risk,
                            anchor_distance=distance,
                            is_leaf=is_leaf,
                        ),
                    )
                    rank = (
                        anchor_kind,
                        0 if is_leaf else 1,
                        -source_cell.armies,
                        -distance,
                        risk,
                        action.as_vector(),
                        anchor,
                    )
                    previous = best_by_action.get(action)
                    if previous is None or rank < previous[0]:
                        best_by_action[action] = (rank, plan)

        ranked = sorted(best_by_action.values(), key=lambda item: item[0])
        return tuple(plan for _, plan in ranked[: self.limit])


@dataclass(frozen=True, slots=True)
class CandidatePipeline:
    """Regenerate the complete bounded R1 candidate set for one turn."""

    expand: PlanGenerator = ExpandGenerator()
    gather: PlanGenerator = GatherGenerator()
    capture_city: PlanGenerator = CaptureCityGenerator()
    defend_general: PlanGenerator = DefendGeneralGenerator()
    intercept: PlanGenerator = InterceptGenerator()

    def evaluate(self, state: RuleInput, /) -> RuleOutput:
        expand = self.expand.generate(state)[:PIPELINE_PER_GENERATOR_LIMIT]
        gather = self.gather.generate(state)[:PIPELINE_PER_GENERATOR_LIMIT]
        cities = self.capture_city.generate(state)[:PIPELINE_PER_GENERATOR_LIMIT]
        defense = self.defend_general.generate(state)[:PIPELINE_PER_GENERATOR_LIMIT]
        intercept = self.intercept.generate(state)[:PIPELINE_PER_GENERATOR_LIMIT]
        return self._assemble(state, expand, gather, cities, defense, intercept)

    def evaluate_offline(self, state: RuleInput, /) -> RuleOutput:
        """Return all per-family Top-16 candidates for label/coverage analysis.

        This method is deliberately offline-only.  Runtime selection must use
        :meth:`evaluate`, whose 47-plan ceiling is part of the online latency
        contract.  Keeping both paths in one deterministic pipeline prevents
        the labeler from silently using another generator implementation.
        """
        return self._assemble(
            state,
            self.expand.generate(state),
            self.gather.generate(state),
            self.capture_city.generate(state),
            self.defend_general.generate(state),
            self.intercept.generate(state),
        )

    def evaluate_timed(self, state: RuleInput, /) -> GenerationResult:
        start = perf_counter_ns()
        expand = self.expand.generate(state)[:PIPELINE_PER_GENERATOR_LIMIT]
        after_expand = perf_counter_ns()
        gather = self.gather.generate(state)[:PIPELINE_PER_GENERATOR_LIMIT]
        after_gather = perf_counter_ns()
        cities = self.capture_city.generate(state)[:PIPELINE_PER_GENERATOR_LIMIT]
        after_city = perf_counter_ns()
        defense = self.defend_general.generate(state)[:PIPELINE_PER_GENERATOR_LIMIT]
        after_defense = perf_counter_ns()
        intercept = self.intercept.generate(state)[:PIPELINE_PER_GENERATOR_LIMIT]
        after_intercept = perf_counter_ns()
        output = self._assemble(state, expand, gather, cities, defense, intercept)
        after_total = perf_counter_ns()
        return GenerationResult(
            output,
            (
                ("expand", (after_expand - start) / 1_000_000),
                ("gather", (after_gather - after_expand) / 1_000_000),
                ("capture_city", (after_city - after_gather) / 1_000_000),
                ("defend_general", (after_defense - after_city) / 1_000_000),
                ("intercept", (after_intercept - after_defense) / 1_000_000),
                ("assemble", (after_total - after_intercept) / 1_000_000),
                ("total", (after_total - start) / 1_000_000),
            ),
        )

    @staticmethod
    def _assemble(
        state: RuleInput,
        expand: tuple[CandidatePlan, ...],
        gather: tuple[CandidatePlan, ...],
        cities: tuple[CandidatePlan, ...],
        defense: tuple[CandidatePlan, ...],
        intercept: tuple[CandidatePlan, ...],
    ) -> RuleOutput:
        free_action = CandidatePlan(
            PlanType.FREE_ACTION,
            (),
            f"{_GENERATOR_NAME}.sentinel",
            state.turn,
        )
        pass_plan = CandidatePlan(
            PlanType.PASS,
            (PrimitiveAction.pass_turn(),),
            f"{_GENERATOR_NAME}.sentinel",
            state.turn,
        )
        candidates = defense + intercept + cities + expand + gather + (free_action, pass_plan)
        if len(candidates) > OFFLINE_MAX_CANDIDATES:
            raise AssertionError("candidate exploration limit exceeded")
        return RuleOutput(candidates)
