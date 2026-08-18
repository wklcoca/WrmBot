from __future__ import annotations

import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import jax.random as jrandom
import pytest
from generals import GeneralsEnv, get_observation

from wrmbot.contact_eval import (
    BalanceCriteria,
    ExpertAdapterUnavailable,
    GAME_SCHEMA,
    HUMAN_EXE_ADAPTER,
    PolicyStateToken,
    PolicyStateTokenRequest,
    RELAY_CASES,
    RelayPolicy,
    SNAPSHOT_SCHEMA,
    StatefulHistoryUnsupported,
    SwitchSpec,
    UnavailableExpertAdapter,
    capability_metrics,
    deserialize_state,
    execute_relay_experiment,
    execute_snapshot_experiment,
    extract_balanced_contact_snapshots,
    run_relay_game,
    serialize_state,
    state_sha256,
)
from wrmbot.rules import ExecutionStatus, PlanType, PrimitiveAction
from wrmbot.ml import (
    BCV1Model,
    BCV1Policy,
    TensorizationError,
    encode_previous_action,
    initial_belief_grid,
)
from wrmbot.simulator import PolicyDecision, SimulatorConfig


_SCHEMA_PATH = Path(__file__).parents[1] / "schemas" / "contact-relay-game-v1.schema.json"


class _TaggedPassPolicy:
    def __init__(self, policy_id: str) -> None:
        self.policy_id = policy_id

    def decide(self, observation, player_id, key) -> PolicyDecision:
        del observation, player_id, key
        return PolicyDecision(
            PrimitiveAction.pass_turn(),
            0.0,
            requested_plan_type=PlanType.PASS.value,
        )


class _StatefulHistoryPolicy(_TaggedPassPolicy):
    def __init__(self, policy_id: str, events: list[str] | None = None) -> None:
        super().__init__(policy_id)
        self.observed_turns: list[int] = []
        self.decided_turns: list[int] = []
        self.executed_actions: list[list[int]] = []
        self.received_full_state = False
        self.events = events

    def begin_episode(self, episode_id: str, player_id: int) -> None:
        del episode_id, player_id

    def end_episode(self, episode_id: str) -> None:
        del episode_id

    def _record_input(self, observation) -> int:
        self.received_full_state |= hasattr(observation, "ownership")
        return int(observation.timestep)

    def observe_visible(self, observation, player_id, key) -> None:
        del player_id, key
        if self.events is not None:
            self.events.append("observe")
        self.observed_turns.append(self._record_input(observation))

    def decide(self, observation, player_id, key) -> PolicyDecision:
        if self.events is not None:
            self.events.append("decide")
        self.decided_turns.append(self._record_input(observation))
        return super().decide(observation, player_id, key)

    def record_executed_action(self, actual_action: PrimitiveAction) -> None:
        if self.events is not None:
            self.events.append("record")
        self.executed_actions.append(list(actual_action.as_vector()))


class _CloneRestoreHistoryPolicy(_StatefulHistoryPolicy):
    def __init__(self, policy_id: str) -> None:
        super().__init__(policy_id)
        self.restored_token: PolicyStateToken | None = None

    def restore_state(self, token: PolicyStateToken) -> None:
        payload = json.loads(token.payload.decode("ascii"))
        self.observed_turns = list(payload["observed_turns"])
        self.decided_turns = list(payload["decided_turns"])
        self.executed_actions = list(payload["executed_actions"])
        self.restored_token = token

    def clone_state(self) -> PolicyStateToken:
        if self.restored_token is None:
            raise RuntimeError("fixture_not_restored")
        return self.restored_token


class _StepRecordingEnv(GeneralsEnv):
    def __init__(self, events: list[str], **kwargs) -> None:
        super().__init__(**kwargs)
        self.events = events

    def step(self, state, action, pool):
        result = super().step(state, action, pool)
        self.events.append("step")
        return result


class _EpisodeOnlyPolicy(_TaggedPassPolicy):
    def begin_episode(self, episode_id: str, player_id: int) -> None:
        del episode_id, player_id

    def end_episode(self, episode_id: str) -> None:
        del episode_id


class _ModelErrorPassPolicy(_TaggedPassPolicy):
    def decide(self, observation, player_id, key) -> PolicyDecision:
        del observation, player_id, key
        return PolicyDecision(
            PrimitiveAction.pass_turn(),
            0.0,
            requested_plan_type=PlanType.PASS.value,
            model_error="model_fallback:fixture",
        )


class _ExecutorFallbackPolicy(_TaggedPassPolicy):
    def decide(self, observation, player_id, key) -> PolicyDecision:
        del observation, player_id, key
        rule_decision = SimpleNamespace(
            result=SimpleNamespace(status=ExecutionStatus.FALLBACK_PASS)
        )
        return PolicyDecision(
            PrimitiveAction.pass_turn(),
            0.0,
            rule_decision=rule_decision,
            requested_plan_type=PlanType.PASS.value,
        )


class _FastBCV1Policy(BCV1Policy):
    """Use the real BC-v1 relay hooks with a deterministic forward fixture."""

    def __init__(self, policy_id: str = "bc-v1-fixture") -> None:
        super().__init__(
            BCV1Model(hidden=32, key=jrandom.PRNGKey(17)),
            policy_id=policy_id,
        )

    def _forward_visible(self, state, candidates):
        del state
        return (
            jnp.zeros((1, len(candidates)), dtype=jnp.float32),
            jnp.zeros((1, 9, 24, 24), dtype=jnp.float32),
            jnp.zeros((1,), dtype=jnp.float32),
            jnp.zeros((1, 32), dtype=jnp.float32),
            initial_belief_grid(),
        )


class _BrokenHistoryBCV1Policy(_FastBCV1Policy):
    def _forward_visible(self, state, candidates):
        del state, candidates
        raise TensorizationError("fixture_visible_history_failure")


def _observation(*, turn: int, contact: bool):
    env = GeneralsEnv(grid_dims=(6, 6), truncation=8, pool_size=1)
    state = env.init_state(jrandom.PRNGKey(0))
    observation = get_observation(state, 0)
    opponent = jnp.zeros_like(observation.opponent_cells)
    if contact:
        opponent = opponent.at[0, 0].set(True)
    return observation._replace(
        timestep=jnp.asarray(turn, dtype=jnp.int32),
        opponent_cells=opponent,
    )


def test_state_serialization_round_trips_with_stable_sha() -> None:
    env = GeneralsEnv(grid_dims=(6, 6), truncation=8, pool_size=1)
    state = env.init_state(jrandom.PRNGKey(7))
    record = serialize_state(state)
    restored = deserialize_state(record)

    assert state_sha256(state) == state_sha256(record) == state_sha256(restored)
    assert serialize_state(restored) == record


def test_fixed_turn_switch_owns_the_boundary_frame() -> None:
    relay = RelayPolicy(
        _TaggedPassPolicy("opening"),
        _TaggedPassPolicy("continuation"),
        SwitchSpec(mode="fixed_turn", switch_turn=25),
        policy_id="relay",
    )

    before = relay.decide(_observation(turn=24, contact=False), 0, jrandom.PRNGKey(0))
    boundary = relay.decide(_observation(turn=25, contact=False), 0, jrandom.PRNGKey(1))

    assert "relay_policy:opening" in before.diagnostics
    assert "relay_leg:opening" in before.diagnostics
    assert "relay_policy:continuation" in boundary.diagnostics
    assert "relay_leg:continuation" in boundary.diagnostics
    assert relay.actual_switch_turn == 25


def test_bcv1_continuation_receives_turn_zero_history_before_t25() -> None:
    continuation = _FastBCV1Policy()
    relay = RelayPolicy(
        _TaggedPassPolicy("opening"),
        continuation,
        SwitchSpec(mode="fixed_turn", switch_turn=25),
        policy_id="bc-v1-t25-relay",
    )
    relay.begin_episode("bc-v1-t25", 0)
    last_action = None
    for turn in range(27):
        decision = relay.decide(
            _observation(turn=turn, contact=False), 0, jrandom.PRNGKey(turn)
        )
        last_action = decision.action
        relay.record_executed_action(decision.action)
    assert relay.actual_switch_turn == 25
    assert continuation.last_turn == 26
    assert continuation.episode_id == "bc-v1-t25"
    assert last_action is not None
    assert jnp.array_equal(
        continuation.previous_action, encode_previous_action(last_action)
    )
    relay.end_episode("bc-v1-t25")
    assert continuation.episode_id is None


def test_bcv1_continuation_switches_on_first_visible_contact() -> None:
    continuation = _FastBCV1Policy("bc-v1-first-contact")
    relay = RelayPolicy(
        _TaggedPassPolicy("opening"),
        continuation,
        SwitchSpec(mode="first_contact"),
        policy_id="bc-v1-first-contact-relay",
    )
    relay.begin_episode("bc-v1-contact", 0)
    for turn in range(6):
        decision = relay.decide(
            _observation(turn=turn, contact=turn == 3), 0, jrandom.PRNGKey(turn)
        )
        relay.record_executed_action(decision.action)
    assert relay.first_contact_turn == 3
    assert relay.actual_switch_turn == 3
    assert continuation.last_turn == 5
    relay.end_episode("bc-v1-contact")


def test_bcv1_continuation_history_faults_fail_closed() -> None:
    discontinuous = _FastBCV1Policy("bc-v1-discontinuous")
    discontinuous.begin_episode("discontinuous", 0)
    discontinuous.observe_visible(
        _observation(turn=0, contact=False), 0, jrandom.PRNGKey(0)
    )
    with pytest.raises(
        RuntimeError,
        match="bcv1_visible_history_turn_discontinuity:expected_1:got_2",
    ):
        discontinuous.observe_visible(
            _observation(turn=2, contact=False), 0, jrandom.PRNGKey(2)
        )

    broken = _BrokenHistoryBCV1Policy("bc-v1-broken-history")
    relay = RelayPolicy(
        _TaggedPassPolicy("opening"),
        broken,
        SwitchSpec(mode="fixed_turn", switch_turn=25),
        policy_id="bc-v1-broken-relay",
    )
    relay.begin_episode("broken", 0)
    with pytest.raises(
        RuntimeError,
        match="bcv1_history_model_error:fixture_visible_history_failure",
    ):
        relay.decide(
            _observation(turn=0, contact=False), 0, jrandom.PRNGKey(0)
        )


def test_t25_stateful_continuation_receives_continuous_visible_history() -> None:
    continuation = _StatefulHistoryPolicy("stateful-continuation")
    record = run_relay_game(
        0,
        focal_player=0,
        opening_policy=_TaggedPassPolicy("opening"),
        continuation_policy=continuation,
        opponent_policy=_TaggedPassPolicy("opponent"),
        switch_spec=SwitchSpec(mode="fixed_turn", switch_turn=25),
        config=SimulatorConfig(grid_dims=(6, 6), truncation=27, pool_size=1),
    )

    assert continuation.observed_turns == list(range(25))
    assert continuation.decided_turns == [25, 26]
    assert len(continuation.executed_actions) == 27
    assert record["history"]["focal_continuation_observed_turns"] == list(range(27))
    assert record["history"]["focal_continuation_executed_action_frames"] == 27
    assert continuation.received_full_state is False

    discontinuous = RelayPolicy(
        _TaggedPassPolicy("opening"),
        _StatefulHistoryPolicy("stateful-discontinuous"),
        SwitchSpec(mode="first_contact"),
        policy_id="discontinuous",
    )
    discontinuous.begin_episode("discontinuous", 0)
    discontinuous.decide(
        _observation(turn=0, contact=False), 0, jrandom.PRNGKey(0)
    )
    with pytest.raises(
        StatefulHistoryUnsupported,
        match="visible_history_turn_discontinuity:expected_1:got_2",
    ):
        discontinuous.decide(
            _observation(turn=2, contact=True), 0, jrandom.PRNGKey(2)
        )


def test_contact_switches_are_observable_and_windowed() -> None:
    immediate = RelayPolicy(
        _TaggedPassPolicy("opening"),
        _TaggedPassPolicy("continuation"),
        SwitchSpec(mode="first_contact"),
        policy_id="relay",
    )
    assert "relay_leg:opening" in immediate.decide(
        _observation(turn=9, contact=False), 0, jrandom.PRNGKey(0)
    ).diagnostics
    contact = immediate.decide(
        _observation(turn=10, contact=True), 0, jrandom.PRNGKey(1)
    )
    assert "relay_leg:continuation" in contact.diagnostics
    assert immediate.first_contact_turn == immediate.actual_switch_turn == 10

    delayed = RelayPolicy(
        _TaggedPassPolicy("opening"),
        _TaggedPassPolicy("continuation"),
        SwitchSpec(mode="post_contact_window", contact_window=5),
        policy_id="relay",
    )
    first = delayed.decide(_observation(turn=10, contact=True), 0, jrandom.PRNGKey(2))
    inside = delayed.decide(_observation(turn=14, contact=False), 0, jrandom.PRNGKey(3))
    after = delayed.decide(_observation(turn=15, contact=False), 0, jrandom.PRNGKey(4))
    assert "relay_leg:opening" in first.diagnostics
    assert "relay_leg:opening" in inside.diagnostics
    assert "relay_leg:continuation" in after.diagnostics
    assert delayed.actual_switch_turn == 15


def test_first_contact_stateful_history_is_continuous_and_missing_adapter_fails() -> None:
    continuation = _StatefulHistoryPolicy("stateful-continuation")
    relay = RelayPolicy(
        _TaggedPassPolicy("opening"),
        continuation,
        SwitchSpec(mode="first_contact"),
        policy_id="relay",
    )
    relay.begin_episode("first-contact", 0)
    for turn in range(5):
        relay.decide(
            _observation(turn=turn, contact=False),
            0,
            jrandom.PRNGKey(turn),
        )
    relay.decide(
        _observation(turn=5, contact=True),
        0,
        jrandom.PRNGKey(5),
    )
    assert continuation.observed_turns == list(range(5))
    assert continuation.decided_turns == [5]
    assert continuation.received_full_state is False

    unsupported = RelayPolicy(
        _TaggedPassPolicy("opening"),
        _EpisodeOnlyPolicy("episode-only"),
        SwitchSpec(mode="fixed_turn", switch_turn=25),
        policy_id="unsupported",
    )
    with pytest.raises(
        StatefulHistoryUnsupported,
        match="complete_history_contract_required",
    ):
        unsupported.begin_episode("unsupported", 0)


def test_both_relay_legs_receive_observations_and_actions_while_inactive() -> None:
    opening = _StatefulHistoryPolicy("stateful-opening")
    continuation = _StatefulHistoryPolicy("stateful-continuation")
    relay = RelayPolicy(
        opening,
        continuation,
        SwitchSpec(mode="first_contact"),
        policy_id="relay",
    )
    relay.begin_episode("both-legs", 0)
    for turn in range(3):
        decision = relay.decide(
            _observation(turn=turn, contact=turn == 2),
            0,
            jrandom.PRNGKey(turn),
        )
        relay.record_executed_action(decision.action)

    assert opening.decided_turns == [0, 1]
    assert opening.observed_turns == [2]
    assert continuation.observed_turns == [0, 1]
    assert continuation.decided_turns == [2]
    assert len(opening.executed_actions) == len(continuation.executed_actions) == 3


def test_executed_action_feedback_occurs_after_every_environment_step() -> None:
    events: list[str] = []
    env = _StepRecordingEnv(
        events,
        grid_dims=(6, 6),
        truncation=2,
        pool_size=1,
    )
    pool, _ = env.reset(jrandom.PRNGKey(0))
    policy = _StatefulHistoryPolicy("stateful", events)
    run_relay_game(
        0,
        focal_player=0,
        opening_policy=policy,
        continuation_policy=policy,
        opponent_policy=_TaggedPassPolicy("opponent"),
        switch_spec=SwitchSpec(mode="fixed_turn", switch_turn=0),
        config=SimulatorConfig(grid_dims=(6, 6), truncation=2, pool_size=1),
        env=env,
        pool=pool,
    )

    assert events == ["decide", "step", "record", "decide", "step", "record"]
    assert len(policy.executed_actions) == 2


def test_game_trace_is_complete_deterministic_and_contact_censored() -> None:
    kwargs = dict(
        seed=3,
        focal_player=0,
        opening_policy=_TaggedPassPolicy("opening"),
        continuation_policy=_TaggedPassPolicy("continuation"),
        opponent_policy=_TaggedPassPolicy("opponent"),
        switch_spec=SwitchSpec(mode="fixed_turn", switch_turn=2),
        config=SimulatorConfig(grid_dims=(6, 6), truncation=3, pool_size=1),
        case_id="trace-test",
    )
    first = run_relay_game(run_index=0, **kwargs)
    second = run_relay_game(run_index=1, **kwargs)

    assert first["schema"] == GAME_SCHEMA
    assert first["trajectory_sha256"] == second["trajectory_sha256"]
    assert first["contact"] == {"first_seen_turn": None, "censored": True}
    assert first["switch"]["actual_turn"] == 2
    assert len(first["trajectory"]["frames"]) == first["outcome"]["turns"] == 3
    assert all("state" in frame and len(frame["actions"]) == 2 for frame in first["trajectory"]["frames"])
    assert first["trajectory"]["initial_state_sha256"] == state_sha256(
        first["trajectory"]["initial_state"]
    )
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    assert set(schema["required"]) == set(first)
    assert schema["properties"]["schema"]["const"] == GAME_SCHEMA
    assert set(first["capabilities"]) == {
        "opening_expansion",
        "pre_contact_exploration",
        "first_contact_response",
        "disadvantage_recovery",
        "advantage_conversion",
    }
    contact_before_switch = deepcopy(first)
    contact_before_switch["contact"] = {"first_seen_turn": 1, "censored": False}
    separated = capability_metrics(contact_before_switch)
    assert separated["opening_expansion"]["frames"] == 2
    assert separated["pre_contact_exploration"]["frames"] == 1


def test_model_error_and_executor_fallback_are_not_requested_passes() -> None:
    record = run_relay_game(
        0,
        focal_player=0,
        opening_policy=_ModelErrorPassPolicy("model-error"),
        continuation_policy=_ModelErrorPassPolicy("model-error"),
        opponent_policy=_ExecutorFallbackPolicy("executor-fallback"),
        switch_spec=SwitchSpec(mode="fixed_turn", switch_turn=10),
        config=SimulatorConfig(grid_dims=(6, 6), truncation=3, pool_size=1),
    )

    assert record["diagnostics"] == {
        "decision_frames": [3, 3],
        "illegal_actions": [0, 0],
        "model_errors": [3, 0],
        "executor_fallbacks": [0, 3],
        "requested_passes": [0, 0],
        "executed_moves": [0, 0],
    }
    assert all(
        frame["decisions"][0]["model_error"] is not None
        and frame["decisions"][0]["requested_pass"] is False
        and frame["decisions"][1]["executor_fallback"] is True
        and frame["decisions"][1]["requested_pass"] is False
        for frame in record["trajectory"]["frames"]
    )


def test_four_group_experiment_swaps_sides_and_verifies_two_runs(tmp_path) -> None:
    summary = execute_relay_experiment(
        tmp_path,
        seeds=(0,),
        expert_factory=lambda: _TaggedPassPolicy("expert"),
        bc_factory=lambda: _TaggedPassPolicy("bc-v0-fixture"),
        switch_spec=SwitchSpec(mode="fixed_turn", switch_turn=2),
        config=SimulatorConfig(grid_dims=(6, 6), truncation=2, pool_size=1),
        repetitions=2,
        provenance={"fixture": True},
    )

    assert summary["determinism"] == {"matched": True, "mismatches": []}
    assert summary["controls"] == {
        "same_map_seed_spawn_across_cases": True,
        "initial_state_mismatches": [],
        "side_swap_complete": True,
    }
    diagnostics = summary["capability_summary"]["expert_to_expert"]["diagnostics"]
    assert diagnostics == {
        "requested_pass": {"frames": 8, "denominator_frames": 8, "rate": 1.0},
        "executed_move": {"frames": 0, "denominator_frames": 8, "rate": 0.0},
        "model_error": {"frames": 0, "denominator_frames": 8, "rate": 0.0},
        "executor_fallback": {"frames": 0, "denominator_frames": 8, "rate": 0.0},
    }
    assert len(summary["games"]) == len(RELAY_CASES) * 2 * 2
    assert set(summary["capability_summary"]) == {case.case_id for case in RELAY_CASES}
    assert (tmp_path / "summary.json").is_file()
    assert (tmp_path / "summary.md").is_file()
    records = [
        json.loads((tmp_path / item["path"]).read_text(encoding="utf-8"))
        for item in summary["games"]
    ]
    assert {record["focal_player"] for record in records} == {0, 1}


def test_balanced_snapshot_extraction_and_identical_branch_state(tmp_path) -> None:
    source = run_relay_game(
        0,
        focal_player=0,
        opening_policy=_TaggedPassPolicy("opening"),
        continuation_policy=_TaggedPassPolicy("continuation"),
        opponent_policy=_TaggedPassPolicy("opponent"),
        switch_spec=SwitchSpec(mode="first_contact"),
        config=SimulatorConfig(grid_dims=(6, 6), truncation=2, pool_size=1),
    )
    source["trajectory"]["frames"][1]["visible_enemy"][0] = True
    bundle = extract_balanced_contact_snapshots(
        (source,),
        criteria=BalanceCriteria(max_land_gap=0, max_army_gap=0, max_economy_ratio=1.0),
    )

    assert bundle["schema"] == SNAPSHOT_SCHEMA
    assert len(bundle["snapshots"]) == 1
    snapshot = bundle["snapshots"][0]
    assert snapshot["enemy_newly_visible"] is True
    assert snapshot["history_fingerprints"][0]["next_turn"] == 1
    assert set(snapshot["history_fingerprints"][0]) == {
        "next_turn",
        "visible_sha256",
        "executed_action_sha256",
    }

    summary = execute_snapshot_experiment(
        tmp_path / "stateless",
        bundle,
        focal_factories={"bc-v0-fixture": lambda: _TaggedPassPolicy("bc-v0-fixture")},
        opponent_factory=lambda: _TaggedPassPolicy("opponent"),
        config=SimulatorConfig(grid_dims=(6, 6), truncation=3, pool_size=1),
        repetitions=2,
    )
    assert summary["determinism"]["matched"] is True
    assert summary["controls"]["identical_initial_state_sha_per_snapshot"] is True
    assert all(":" not in item["path"] for item in summary["games"])
    initial_hashes = {
        json.loads(
            (tmp_path / "stateless" / item["path"]).read_text(encoding="utf-8")
        )["trajectory"]["initial_state_sha256"]
        for item in summary["games"]
    }
    assert initial_hashes == {snapshot["state_sha256"]}

    missing_fingerprint = deepcopy(bundle)
    missing_fingerprint["snapshots"][0].pop("history_fingerprints")
    with pytest.raises(
        StatefulHistoryUnsupported,
        match="snapshot_history_fingerprints_invalid",
    ):
        execute_snapshot_experiment(
            tmp_path / "missing-fingerprint",
            missing_fingerprint,
            focal_factories={"fixture": lambda: _TaggedPassPolicy("fixture")},
            opponent_factory=lambda: _TaggedPassPolicy("opponent"),
            config=SimulatorConfig(grid_dims=(6, 6), truncation=3, pool_size=1),
            repetitions=2,
        )


def _valid_state_token(request: PolicyStateTokenRequest) -> PolicyStateToken:
    payload = json.dumps(
        {
            "observed_turns": list(range(request.history.next_turn)),
            "decided_turns": [],
            "executed_actions": [[-1, -1, -1]] * request.history.next_turn,
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")
    return PolicyStateToken(
        policy_id=request.policy_id,
        player_id=request.player_id,
        history=request.history,
        payload=payload,
        payload_sha256=sha256(payload).hexdigest(),
    )


def test_stateful_snapshot_requires_matching_verified_clone_restore_token(tmp_path) -> None:
    source = run_relay_game(
        0,
        focal_player=0,
        opening_policy=_TaggedPassPolicy("opening"),
        continuation_policy=_TaggedPassPolicy("continuation"),
        opponent_policy=_TaggedPassPolicy("opponent"),
        switch_spec=SwitchSpec(mode="first_contact"),
        config=SimulatorConfig(grid_dims=(6, 6), truncation=2, pool_size=1),
    )
    source["trajectory"]["frames"][1]["visible_enemy"][0] = True
    bundle = extract_balanced_contact_snapshots(
        (source,),
        criteria=BalanceCriteria(max_land_gap=0, max_army_gap=0, max_economy_ratio=1.0),
    )

    with pytest.raises(
        StatefulHistoryUnsupported,
        match="snapshot_clone_restore_not_supported",
    ):
        execute_snapshot_experiment(
            tmp_path / "unsupported",
            bundle,
            focal_factories={
                "stateful": lambda: _StatefulHistoryPolicy("stateful")
            },
            opponent_factory=lambda: _TaggedPassPolicy("opponent"),
            config=SimulatorConfig(grid_dims=(6, 6), truncation=3, pool_size=1),
            repetitions=2,
        )

    with pytest.raises(
        StatefulHistoryUnsupported,
        match="snapshot_state_token_required",
    ):
        execute_snapshot_experiment(
            tmp_path / "missing-token",
            bundle,
            focal_factories={
                "stateful": lambda: _CloneRestoreHistoryPolicy("stateful")
            },
            opponent_factory=lambda: _TaggedPassPolicy("opponent"),
            config=SimulatorConfig(grid_dims=(6, 6), truncation=3, pool_size=1),
            repetitions=2,
        )

    def mismatched_token(request: PolicyStateTokenRequest) -> PolicyStateToken:
        valid = _valid_state_token(request)
        return PolicyStateToken(
            policy_id="different-policy",
            player_id=valid.player_id,
            history=valid.history,
            payload=valid.payload,
            payload_sha256=valid.payload_sha256,
        )

    with pytest.raises(
        StatefulHistoryUnsupported,
        match="snapshot_state_token_metadata_mismatch",
    ):
        execute_snapshot_experiment(
            tmp_path / "mismatched-token",
            bundle,
            focal_factories={
                "stateful": lambda: _CloneRestoreHistoryPolicy("stateful")
            },
            opponent_factory=lambda: _TaggedPassPolicy("opponent"),
            config=SimulatorConfig(grid_dims=(6, 6), truncation=3, pool_size=1),
            repetitions=2,
            policy_state_token_provider=mismatched_token,
        )


def test_stateful_snapshot_restores_verified_history_without_full_state_input(tmp_path) -> None:
    source = run_relay_game(
        0,
        focal_player=0,
        opening_policy=_TaggedPassPolicy("opening"),
        continuation_policy=_TaggedPassPolicy("continuation"),
        opponent_policy=_TaggedPassPolicy("opponent"),
        switch_spec=SwitchSpec(mode="first_contact"),
        config=SimulatorConfig(grid_dims=(6, 6), truncation=2, pool_size=1),
    )
    source["trajectory"]["frames"][1]["visible_enemy"][0] = True
    bundle = extract_balanced_contact_snapshots(
        (source,),
        criteria=BalanceCriteria(max_land_gap=0, max_army_gap=0, max_economy_ratio=1.0),
    )
    stateful_policies: list[_CloneRestoreHistoryPolicy] = []

    def stateful_factory() -> _CloneRestoreHistoryPolicy:
        policy = _CloneRestoreHistoryPolicy("stateful-fixture")
        stateful_policies.append(policy)
        return policy

    summary = execute_snapshot_experiment(
        tmp_path,
        bundle,
        focal_factories={"stateful-fixture": stateful_factory},
        opponent_factory=lambda: _TaggedPassPolicy("opponent"),
        config=SimulatorConfig(grid_dims=(6, 6), truncation=3, pool_size=1),
        repetitions=2,
        policy_state_token_provider=_valid_state_token,
    )
    assert summary["determinism"]["matched"] is True
    assert summary["controls"]["identical_initial_state_sha_per_snapshot"] is True
    assert len(stateful_policies) == 2
    assert all(policy.observed_turns == [0] for policy in stateful_policies)
    assert all(policy.decided_turns == [1, 2] for policy in stateful_policies)
    assert all(len(policy.executed_actions) == 3 for policy in stateful_policies)
    assert all(policy.received_full_state is False for policy in stateful_policies)
    game_text = next((tmp_path / "games").glob("*.json")).read_text(encoding="utf-8")
    assert "payload_sha256" not in game_text


def test_unavailable_expert_adapter_fails_closed() -> None:
    with pytest.raises(ExpertAdapterUnavailable, match="human:adapter_not_implemented"):
        UnavailableExpertAdapter("human").policy_factory()
    with pytest.raises(
        ExpertAdapterUnavailable,
        match=r"human\.exe:public_executable_adapter_not_implemented",
    ):
        HUMAN_EXE_ADAPTER.policy_factory()
