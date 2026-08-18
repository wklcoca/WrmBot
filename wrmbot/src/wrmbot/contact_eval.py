"""Controlled opening/contact relay evaluation for simulator policies.

This module is intentionally separate from the historical paired tournament
runner.  It records full simulator states for offline causal analysis while
continuing to give each policy only its fog-of-war observation.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol, runtime_checkable

import jax.numpy as jnp
import jax.random as jrandom
from generals import GeneralsEnv, get_observation
from generals.core.game import GameState

from wrmbot.adapters import rule_input_from_observation
from wrmbot.rules import ExecutionStatus, PlanType, PrimitiveAction
from wrmbot.simulator import (
    EpisodeAwarePolicy,
    PolicyDecision,
    SimulatorConfig,
    SimulatorPolicy,
)


GAME_SCHEMA = "wrmbot.contact-relay.game.v1"
SUMMARY_SCHEMA = "wrmbot.contact-relay.summary.v1"
SNAPSHOT_SCHEMA = "wrmbot.contact-relay.snapshots.v1"


PolicyFactory = Callable[[], SimulatorPolicy]


class ExpertAdapter(Protocol):
    """Boundary for an executable expert that can produce simulator policies."""

    adapter_id: str

    def policy_factory(self) -> PolicyFactory:
        ...


class ExpertAdapterUnavailable(RuntimeError):
    """Raised instead of silently substituting an unavailable expert."""


class StatefulHistoryUnsupported(RuntimeError):
    """Raised when a stateful policy cannot consume visible history safely."""


@runtime_checkable
class VisibleHistoryPolicy(Protocol):
    """Stateful policy contract for non-decision visible-observation frames.

    ``observe_visible`` is called only on frames where ``decide`` is not called.
    The policy must consume the current observation in ``decide`` itself.
    """

    def observe_visible(
        self, observation: object, player_id: int, key: object
    ) -> None:
        ...


@runtime_checkable
class ExecutedActionAwarePolicy(Protocol):
    """Policy lifecycle hook invoked after an environment step completes."""

    def record_executed_action(self, actual_action: PrimitiveAction) -> None:
        ...


@runtime_checkable
class HistoryAwarePolicy(VisibleHistoryPolicy, ExecutedActionAwarePolicy, Protocol):
    """Complete live relay history contract for a stateful policy."""


@dataclass(frozen=True, slots=True)
class PolicyHistoryFingerprint:
    """Public metadata binding a private policy token to one player's history."""

    next_turn: int
    visible_sha256: str
    executed_action_sha256: str

    def __post_init__(self) -> None:
        if type(self.next_turn) is not int or self.next_turn < 0:
            raise ValueError("policy_history_next_turn_invalid")
        for value in (self.visible_sha256, self.executed_action_sha256):
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(char not in "0123456789abcdef" for char in value)
            ):
                raise ValueError("policy_history_sha256_invalid")


@dataclass(frozen=True, slots=True)
class PolicyStateToken:
    """Opaque clone/restore token; payload bytes are never written to reports."""

    policy_id: str
    player_id: int
    history: PolicyHistoryFingerprint
    payload: bytes
    payload_sha256: str

    def __post_init__(self) -> None:
        if not self.policy_id:
            raise ValueError("policy_state_token_policy_id_required")
        if self.player_id not in (0, 1):
            raise ValueError("policy_state_token_player_id_invalid")
        if not isinstance(self.history, PolicyHistoryFingerprint):
            raise TypeError("policy_state_token_history_invalid")
        if not isinstance(self.payload, bytes):
            raise TypeError("policy_state_token_payload_must_be_bytes")
        for value in (
            self.history.visible_sha256,
            self.history.executed_action_sha256,
            self.payload_sha256,
        ):
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(char not in "0123456789abcdef" for char in value)
            ):
                raise ValueError("policy_state_token_sha256_invalid")
        if sha256(self.payload).hexdigest() != self.payload_sha256:
            raise ValueError("policy_state_token_payload_sha256_mismatch")


@runtime_checkable
class CloneRestorePolicy(Protocol):
    """Stateful snapshot contract implemented by private runtime bridges."""

    def clone_state(self) -> PolicyStateToken:
        ...

    def restore_state(self, token: PolicyStateToken) -> None:
        ...


@dataclass(frozen=True, slots=True)
class PolicyStateTokenRequest:
    snapshot_id: str
    branch_id: str
    role: str
    policy_id: str
    player_id: int
    run_index: int
    history: PolicyHistoryFingerprint


PolicyStateTokenProvider = Callable[[PolicyStateTokenRequest], PolicyStateToken | None]


@dataclass(frozen=True, slots=True)
class UnavailableExpertAdapter:
    adapter_id: str
    reason: str = "adapter_not_implemented"

    def policy_factory(self) -> PolicyFactory:
        raise ExpertAdapterUnavailable(f"{self.adapter_id}:{self.reason}")


HUMAN_EXE_ADAPTER = UnavailableExpertAdapter(
    "human.exe",
    "public_executable_adapter_not_implemented",
)


@dataclass(frozen=True, slots=True)
class SwitchSpec:
    """Observable event that transfers control from opening to continuation."""

    mode: str = "fixed_turn"
    switch_turn: int = 25
    contact_window: int = 0

    def __post_init__(self) -> None:
        if self.mode not in {"fixed_turn", "first_contact", "post_contact_window"}:
            raise ValueError("unsupported switch mode")
        if type(self.switch_turn) is not int or self.switch_turn < 0:
            raise ValueError("switch_turn must be a non-negative integer")
        if type(self.contact_window) is not int or self.contact_window < 0:
            raise ValueError("contact_window must be a non-negative integer")

    def as_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "switch_turn": self.switch_turn,
            "contact_window": self.contact_window,
        }


@dataclass(frozen=True, slots=True)
class BalanceCriteria:
    max_land_gap: int = 3
    max_army_gap: int = 10
    max_economy_ratio: float = 1.35

    def __post_init__(self) -> None:
        if self.max_land_gap < 0 or self.max_army_gap < 0:
            raise ValueError("balance gaps must be non-negative")
        if self.max_economy_ratio < 1.0:
            raise ValueError("max_economy_ratio must be at least 1")


@dataclass(frozen=True, slots=True)
class RelayCase:
    case_id: str
    opening: str
    continuation: str


RELAY_CASES = (
    RelayCase("expert_to_expert", "expert", "expert"),
    RelayCase("expert_to_bc_v0", "expert", "bc_v0"),
    RelayCase("bc_v0_to_expert", "bc_v0", "expert"),
    RelayCase("bc_v0_to_bc_v0", "bc_v0", "bc_v0"),
)


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=True, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")


def _json_value(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, tuple):
        return [_json_value(item) for item in value]
    return value


def serialize_state(state: GameState) -> dict[str, Any]:
    return {field: _json_value(getattr(state, field)) for field in state._fields}


def deserialize_state(record: dict[str, Any]) -> GameState:
    expected = set(GameState._fields)
    if set(record) != expected:
        raise ValueError("snapshot_state_fields_mismatch")
    bool_fields = {
        "ownership",
        "ownership_neutral",
        "generals",
        "castles",
        "mountains",
        "passable",
    }
    scalar_fields = {"time", "winner", "pool_idx"}
    values = {}
    for field in GameState._fields:
        dtype = jnp.bool_ if field in bool_fields else jnp.int32
        values[field] = jnp.asarray(record[field], dtype=dtype)
        if field in scalar_fields and values[field].shape != ():
            raise ValueError(f"snapshot_scalar_shape:{field}")
    return GameState(**values)


def state_sha256(state: GameState | dict[str, Any]) -> str:
    record = serialize_state(state) if isinstance(state, GameState) else state
    return sha256(_canonical_bytes(record)).hexdigest()


def _serialize_observation(observation: Any) -> dict[str, Any]:
    return {
        field: _json_value(getattr(observation, field))
        for field in observation._fields
    }


def _is_history_stateful(policy: SimulatorPolicy) -> bool:
    return any(
        isinstance(policy, protocol)
        for protocol in (
            EpisodeAwarePolicy,
            VisibleHistoryPolicy,
            ExecutedActionAwarePolicy,
        )
    )


def _require_complete_history_contract(policy: SimulatorPolicy) -> None:
    if _is_history_stateful(policy) and not isinstance(policy, HistoryAwarePolicy):
        raise StatefulHistoryUnsupported(
            f"{policy.policy_id}:complete_history_contract_required"
        )


def _token_identity(token: PolicyStateToken) -> tuple[Any, ...]:
    return (
        token.policy_id,
        token.player_id,
        token.history.next_turn,
        token.history.visible_sha256,
        token.history.executed_action_sha256,
        token.payload_sha256,
    )


def _restore_verified_policy_state(
    policy: SimulatorPolicy,
    token: PolicyStateToken | None,
    *,
    player_id: int,
    expected_history: PolicyHistoryFingerprint,
) -> bool:
    if not _is_history_stateful(policy):
        if token is not None:
            raise StatefulHistoryUnsupported(
                f"{policy.policy_id}:stateless_policy_received_state_token"
            )
        return False
    _require_complete_history_contract(policy)
    if not isinstance(policy, CloneRestorePolicy):
        raise StatefulHistoryUnsupported(
            f"{policy.policy_id}:snapshot_clone_restore_not_supported"
        )
    if token is None:
        raise StatefulHistoryUnsupported(
            f"{policy.policy_id}:snapshot_state_token_required"
        )
    if not isinstance(token, PolicyStateToken):
        raise StatefulHistoryUnsupported(
            f"{policy.policy_id}:snapshot_state_token_invalid"
        )
    if (
        token.policy_id != policy.policy_id
        or token.player_id != player_id
        or token.history != expected_history
    ):
        raise StatefulHistoryUnsupported(
            f"{policy.policy_id}:snapshot_state_token_metadata_mismatch"
        )
    policy.restore_state(token)
    restored = policy.clone_state()
    if not isinstance(restored, PolicyStateToken) or _token_identity(restored) != _token_identity(token):
        raise StatefulHistoryUnsupported(
            f"{policy.policy_id}:snapshot_state_token_roundtrip_mismatch"
        )
    return True


def _visible_enemy(observation: Any) -> bool:
    return bool(jnp.any(observation.opponent_cells))


def _active_policy_id(decision: PolicyDecision) -> str | None:
    prefix = "relay_policy:"
    return next(
        (item[len(prefix):] for item in decision.diagnostics if item.startswith(prefix)),
        None,
    )


def _active_leg(decision: PolicyDecision) -> str | None:
    prefix = "relay_leg:"
    return next(
        (item[len(prefix):] for item in decision.diagnostics if item.startswith(prefix)),
        None,
    )


class RelayPolicy:
    """Switch between two policies using only the focal player's observation."""

    def __init__(
        self,
        opening: SimulatorPolicy,
        continuation: SimulatorPolicy,
        spec: SwitchSpec,
        *,
        policy_id: str,
    ) -> None:
        self.opening = opening
        self.continuation = continuation
        self.spec = spec
        self.policy_id = policy_id
        self.first_contact_turn: int | None = None
        self.actual_switch_turn: int | None = None
        self.continuation_history_turns: list[int] = []
        self.continuation_executed_actions = 0
        self.snapshot_restore_verified = False

    def begin_episode(self, episode_id: str, player_id: int) -> None:
        self.first_contact_turn = None
        self.actual_switch_turn = None
        self.continuation_history_turns = []
        self.continuation_executed_actions = 0
        self.snapshot_restore_verified = False
        seen: set[int] = set()
        for policy in (self.opening, self.continuation):
            if id(policy) in seen:
                continue
            seen.add(id(policy))
            _require_complete_history_contract(policy)
            if isinstance(policy, EpisodeAwarePolicy):
                policy.begin_episode(episode_id, player_id)

    def end_episode(self, episode_id: str) -> None:
        seen: set[int] = set()
        for policy in (self.opening, self.continuation):
            if id(policy) in seen:
                continue
            seen.add(id(policy))
            if isinstance(policy, EpisodeAwarePolicy):
                policy.end_episode(episode_id)

    def _use_continuation(self, turn: int, contact: bool) -> bool:
        if contact and self.first_contact_turn is None:
            self.first_contact_turn = turn
        if self.spec.mode == "fixed_turn":
            use_continuation = turn >= self.spec.switch_turn
        elif self.spec.mode == "first_contact":
            use_continuation = self.first_contact_turn is not None
        else:
            use_continuation = (
                self.first_contact_turn is not None
                and turn >= self.first_contact_turn + self.spec.contact_window
            )
        if use_continuation and self.actual_switch_turn is None:
            self.actual_switch_turn = turn
        return use_continuation

    def _continuation_requires_history(self) -> bool:
        return isinstance(self.continuation, EpisodeAwarePolicy) or isinstance(
            self.continuation, VisibleHistoryPolicy
        )

    def _require_next_history_turn(self, turn: int) -> None:
        if not self._continuation_requires_history():
            return
        expected = (
            0
            if not self.continuation_history_turns
            else self.continuation_history_turns[-1] + 1
        )
        if turn != expected:
            raise StatefulHistoryUnsupported(
                f"{self.continuation.policy_id}:visible_history_turn_discontinuity:"
                f"expected_{expected}:got_{turn}"
            )

    def mark_verified_snapshot_restore(self, next_turn: int) -> None:
        if self._continuation_requires_history():
            self.continuation_history_turns = list(range(next_turn))
            self.continuation_executed_actions = next_turn
            self.snapshot_restore_verified = True

    def decide(self, observation: Any, player_id: int, key: Any) -> PolicyDecision:
        turn = int(observation.timestep)
        self._require_next_history_turn(turn)
        continuation = self._use_continuation(turn, _visible_enemy(observation))
        active = self.continuation if continuation else self.opening
        seen: set[int] = set()
        for policy in (self.opening, self.continuation):
            if id(policy) in seen:
                continue
            seen.add(id(policy))
            if policy is not active and isinstance(policy, HistoryAwarePolicy):
                policy.observe_visible(
                    observation,
                    player_id,
                    jrandom.fold_in(key, 0x48495354),
                )
        if self._continuation_requires_history():
            self.continuation_history_turns.append(turn)
        decision = active.decide(observation, player_id, key)
        return PolicyDecision(
            action=decision.action,
            decision_ms=decision.decision_ms,
            rule_decision=decision.rule_decision,
            diagnostics=decision.diagnostics
            + (
                f"relay_leg:{'continuation' if continuation else 'opening'}",
                f"relay_policy:{active.policy_id}",
            ),
            requested_plan_type=decision.requested_plan_type,
            model_error=decision.model_error,
        )

    def record_executed_action(self, actual_action: PrimitiveAction) -> None:
        seen: set[int] = set()
        for policy in (self.opening, self.continuation):
            if id(policy) in seen:
                continue
            seen.add(id(policy))
            if isinstance(policy, HistoryAwarePolicy):
                policy.record_executed_action(actual_action)
        if self._continuation_requires_history():
            self.continuation_executed_actions += 1


def _state_counts(state_record: dict[str, Any]) -> dict[str, list[int]]:
    armies = state_record["armies"]
    ownership = state_record["ownership"]
    lands = []
    owned_armies = []
    for player in (0, 1):
        cells = [
            armies[row][col]
            for row in range(len(armies))
            for col in range(len(armies[row]))
            if ownership[player][row][col]
        ]
        lands.append(len(cells))
        owned_armies.append(sum(cells))
    return {"land": lands, "army": owned_armies}


def _concentration(state_record: dict[str, Any], player: int) -> float:
    armies = state_record["armies"]
    owned = state_record["ownership"][player]
    stacks = [
        armies[row][col]
        for row in range(len(armies))
        for col in range(len(armies[row]))
        if owned[row][col]
    ]
    total = sum(stacks)
    return 0.0 if total <= 0 else max(stacks, default=0) / total


def _observation_visible_count(record: dict[str, Any]) -> int:
    return sum(
        int(not record["fog_cells"][row][col] and not record["structures_in_fog"][row][col])
        for row in range(len(record["fog_cells"]))
        for col in range(len(record["fog_cells"][row]))
    )


def _rates(pass_count: int, move_count: int) -> dict[str, float | int]:
    total = pass_count + move_count
    return {
        "frames": total,
        "passes": pass_count,
        "moves": move_count,
        "pass_rate": 0.0 if total == 0 else pass_count / total,
        "move_rate": 0.0 if total == 0 else move_count / total,
    }


def capability_metrics(record: dict[str, Any]) -> dict[str, Any]:
    """Compute separately named capability measures for one focal trajectory."""

    focal = int(record["focal_player"])
    frames = record["trajectory"]["frames"]
    final_state = record["trajectory"]["final_state"]
    contact_turn = record["contact"]["first_seen_turn"]
    switch_turn = record["switch"]["actual_turn"]

    def action(frame: dict[str, Any]) -> list[int]:
        return frame["actions"][focal]

    def before(turn: int | None, frame: dict[str, Any]) -> bool:
        return turn is None or int(frame["turn"]) < turn

    opening_frames = [frame for frame in frames if before(switch_turn, frame)]
    pre_contact_frames = [frame for frame in frames if before(contact_turn, frame)]
    first_contact_frames = [] if contact_turn is None else [
        frame for frame in frames
        if contact_turn <= int(frame["turn"]) < contact_turn + 5
    ]
    opening_pass = sum(action(frame)[0] == 1 for frame in opening_frames)
    opening_moves = len(opening_frames) - opening_pass
    contact_pass = sum(action(frame)[0] == 1 for frame in first_contact_frames)
    contact_moves = len(first_contact_frames) - contact_pass

    initial_counts = _state_counts(record["trajectory"]["initial_state"])
    final_counts = _state_counts(final_state)
    opening_end_state = (
        next(
            (frame["state"] for frame in frames if int(frame["turn"]) >= switch_turn),
            final_state,
        )
        if switch_turn is not None
        else final_state
    )
    phase_state = opening_end_state
    contact_start_state = (
        first_contact_frames[0]["state"] if first_contact_frames else final_state
    )
    contact_end_state = (
        next(
            (
                frame["state"]
                for frame in frames
                if contact_turn is not None and int(frame["turn"]) >= contact_turn + 5
            ),
            final_state,
        )
        if contact_turn is not None
        else final_state
    )
    phase_counts = _state_counts(phase_state)

    def moves_for(
        selected_frames: list[dict[str, Any]],
    ) -> list[tuple[tuple[int, int], tuple[int, int]]]:
        result = []
        for frame in selected_frames:
            vector = action(frame)
            if vector[0] == 1:
                continue
            source = (vector[1], vector[2])
            delta = ((-1, 0), (1, 0), (0, -1), (0, 1))[vector[3]]
            result.append((source, (source[0] + delta[0], source[1] + delta[1])))
        return result

    pre_contact_moves = moves_for(pre_contact_frames)
    contact_move_pairs = moves_for(first_contact_frames)
    contact_destinations = [item[1] for item in contact_move_pairs]
    target_switches = sum(
        current != previous
        for previous, current in zip(contact_destinations, contact_destinations[1:])
    )
    backtracks = sum(
        previous[0] == current[1] and previous[1] == current[0]
        for previous, current in zip(contact_move_pairs, contact_move_pairs[1:])
    )

    visibility = [bool(frame["visible_enemy"][focal]) for frame in frames]
    loss_indices = [
        index for index in range(1, len(visibility))
        if visibility[index - 1] and not visibility[index]
    ]
    after_loss_actions = [action(frames[index]) for index in loss_indices]
    phase_land_gap = phase_counts["land"][focal] - phase_counts["land"][1 - focal]
    phase_army_gap = phase_counts["army"][focal] - phase_counts["army"][1 - focal]
    final_land_gap = final_counts["land"][focal] - final_counts["land"][1 - focal]
    final_army_gap = final_counts["army"][focal] - final_counts["army"][1 - focal]
    disadvantage = phase_land_gap < 0 or phase_army_gap < 0
    advantage = phase_land_gap > 0 and phase_army_gap > 0
    winner = int(record["outcome"]["winner"])

    opening_visible = [
        _observation_visible_count(frame["observations"][focal])
        for frame in pre_contact_frames
    ]
    initial_concentration = _concentration(contact_start_state, focal)
    final_concentration = _concentration(contact_end_state, focal)
    return {
        "opening_expansion": {
            **_rates(opening_pass, opening_moves),
            "land_delta": _state_counts(opening_end_state)["land"][focal] - initial_counts["land"][focal],
        },
        "pre_contact_exploration": {
            "frames": len(pre_contact_frames),
            "unique_move_destinations": len({item[1] for item in pre_contact_moves}),
            "visible_cells_start": opening_visible[0] if opening_visible else 0,
            "visible_cells_peak": max(opening_visible, default=0),
        },
        "first_contact_response": {
            **_rates(contact_pass, contact_moves),
            "contact_turn": contact_turn,
            "censored": contact_turn is None,
            "concentration_start": initial_concentration,
            "concentration_end": final_concentration,
            "concentration_delta": final_concentration - initial_concentration,
            "target_switches": target_switches,
            "back_and_forth_moves": backtracks,
            "enemy_visibility_losses": len(loss_indices),
            "moves_after_visibility_loss": sum(item[0] == 0 for item in after_loss_actions),
            "passes_after_visibility_loss": sum(item[0] == 1 for item in after_loss_actions),
        },
        "disadvantage_recovery": {
            "applicable": disadvantage,
            "start_land_gap": phase_land_gap,
            "start_army_gap": phase_army_gap,
            "final_land_gap": final_land_gap,
            "final_army_gap": final_army_gap,
            "recovered": disadvantage and (
                winner == focal
                or final_land_gap + final_army_gap > phase_land_gap + phase_army_gap
            ),
        },
        "advantage_conversion": {
            "applicable": advantage,
            "start_land_gap": phase_land_gap,
            "start_army_gap": phase_army_gap,
            "won": advantage and winner == focal,
            "terminated": bool(record["outcome"]["terminated"]),
            "truncated": bool(record["outcome"]["truncated"]),
            "termination_reason": record["outcome"]["termination_reason"],
        },
    }


def _validate_policies(policies: tuple[SimulatorPolicy, SimulatorPolicy]) -> None:
    if len(policies) != 2 or any(not isinstance(item, SimulatorPolicy) for item in policies):
        raise TypeError("policies must contain two SimulatorPolicy values")


def _snapshot_policy_target(policy: SimulatorPolicy) -> SimulatorPolicy:
    if not isinstance(policy, RelayPolicy):
        return policy
    if policy.opening is not policy.continuation:
        raise StatefulHistoryUnsupported(
            f"{policy.policy_id}:snapshot_relay_requires_single_policy"
        )
    return policy.continuation


def run_relay_game(
    seed: int,
    *,
    focal_player: int,
    opening_policy: SimulatorPolicy,
    continuation_policy: SimulatorPolicy,
    opponent_policy: SimulatorPolicy,
    switch_spec: SwitchSpec = SwitchSpec(),
    config: SimulatorConfig = SimulatorConfig(),
    case_id: str = "custom",
    run_index: int = 0,
    initial_state: GameState | None = None,
    source_snapshot_id: str | None = None,
    initial_history_fingerprints: tuple[
        PolicyHistoryFingerprint, PolicyHistoryFingerprint
    ] | None = None,
    initial_policy_state_tokens: tuple[
        PolicyStateToken | None, PolicyStateToken | None
    ] | None = None,
    env: GeneralsEnv | None = None,
    pool: Any | None = None,
    ) -> dict[str, Any]:
    """Run one controlled game and return a complete JSON-compatible trace."""

    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if focal_player not in (0, 1):
        raise ValueError("focal_player must be 0 or 1")
    relay = RelayPolicy(
        opening_policy,
        continuation_policy,
        switch_spec,
        policy_id=f"relay:{case_id}",
    )
    policies: tuple[SimulatorPolicy, SimulatorPolicy] = (
        (relay, opponent_policy) if focal_player == 0 else (opponent_policy, relay)
    )
    _validate_policies(policies)
    for policy in policies:
        if policy is not relay:
            _require_complete_history_contract(policy)
    if env is None:
        env = GeneralsEnv(
            grid_dims=config.grid_dims,
            truncation=config.truncation,
            pool_size=config.pool_size,
        )
    if env.mode is not None or env.build_castles or env.deathtouch_turn is not None:
        raise ValueError("contact evaluation requires the standard ruleset")
    if pool is None:
        pool, _ = env.reset(jrandom.PRNGKey(0))
    state = initial_state or env.init_state(jrandom.PRNGKey(seed))
    if tuple(state.armies.shape) != tuple(config.grid_dims):
        raise ValueError("initial_state_grid_mismatch")
    game_id = f"contact-{case_id}-s{seed}-p{focal_player}-r{run_index}"
    for player, policy in enumerate(policies):
        if isinstance(policy, EpisodeAwarePolicy):
            policy.begin_episode(game_id, player)
    snapshot_restore_verified = [False, False]
    if initial_state is not None and int(state.time) > 0:
        if initial_history_fingerprints is None:
            if any(_is_history_stateful(_snapshot_policy_target(item)) for item in policies):
                raise StatefulHistoryUnsupported("snapshot_history_fingerprints_required")
        else:
            if len(initial_history_fingerprints) != 2:
                raise ValueError("initial_history_fingerprints_must_have_two_players")
            tokens = initial_policy_state_tokens or (None, None)
            if len(tokens) != 2:
                raise ValueError("initial_policy_state_tokens_must_have_two_players")
            for player, policy in enumerate(policies):
                expected = initial_history_fingerprints[player]
                if expected.next_turn != int(state.time):
                    raise StatefulHistoryUnsupported(
                        "snapshot_history_fingerprint_turn_mismatch"
                    )
                target = _snapshot_policy_target(policy)
                snapshot_restore_verified[player] = _restore_verified_policy_state(
                    target,
                    tokens[player],
                    player_id=player,
                    expected_history=expected,
                )
                if policy is relay and snapshot_restore_verified[player]:
                    relay.mark_verified_snapshot_restore(expected.next_turn)

    initial_record = serialize_state(state)
    key = jrandom.PRNGKey(seed ^ 0x434F4E54)
    frames: list[dict[str, Any]] = []
    illegal_actions = [0, 0]
    model_errors = [0, 0]
    executor_fallbacks = [0, 0]
    requested_passes = [0, 0]
    executed_moves = [0, 0]
    terminated = truncated = False
    winner = -1
    final_state = state
    while not (terminated or truncated):
        observations = (get_observation(state, 0), get_observation(state, 1))
        rule_states = (
            rule_input_from_observation(observations[0], 0),
            rule_input_from_observation(observations[1], 1),
        )
        key, key0, key1 = jrandom.split(key, 3)
        decisions = (
            policies[0].decide(observations[0], 0, key0),
            policies[1].decide(observations[1], 1, key1),
        )
        actions = []
        decision_records = []
        for player, decision in enumerate(decisions):
            executor_fallback = (
                decision.rule_decision is not None
                and decision.rule_decision.result.status
                is ExecutionStatus.FALLBACK_PASS
            )
            model_error = decision.model_error is not None
            requested_pass = (
                decision.requested_plan_type == PlanType.PASS.value
                and not model_error
                and not executor_fallback
            )
            if decision.action not in rule_states[player].observable_actions:
                illegal_actions[player] += 1
            if model_error:
                model_errors[player] += 1
            if executor_fallback:
                executor_fallbacks[player] += 1
            if requested_pass:
                requested_passes[player] += 1
            if not decision.action.is_pass:
                executed_moves[player] += 1
            actions.append(jnp.asarray(decision.action.as_vector(), dtype=jnp.int32))
            decision_records.append({
                "controller_policy_id": policies[player].policy_id,
                "active_policy_id": _active_policy_id(decision) or policies[player].policy_id,
                "relay_leg": _active_leg(decision),
                "requested_plan_type": decision.requested_plan_type,
                "model_error": decision.model_error,
                "requested_pass": requested_pass,
                "executed_move": not decision.action.is_pass,
                "executor_fallback": executor_fallback,
                "diagnostics": list(decision.diagnostics),
            })
        action_batch = jnp.stack(actions)
        state_record = serialize_state(state)
        timestep, next_state = env.step(state, action_batch, pool)
        for player, policy in enumerate(policies):
            if isinstance(policy, ExecutedActionAwarePolicy):
                policy.record_executed_action(decisions[player].action)
        final_state = timestep.last_state
        frame = {
            "turn": int(state.time),
            "state": state_record,
            "state_sha256": state_sha256(state_record),
            "observations": [
                _serialize_observation(observations[0]),
                _serialize_observation(observations[1]),
            ],
            "visible_enemy": [
                _visible_enemy(observations[0]),
                _visible_enemy(observations[1]),
            ],
            "decisions": decision_records,
            "actions": [list(map(int, item)) for item in action_batch.tolist()],
            "post_state_sha256": state_sha256(final_state),
        }
        frames.append(frame)
        state = next_state
        terminated = bool(timestep.terminated)
        truncated = bool(timestep.truncated)
        winner = int(timestep.info.winner)

    for policy in policies:
        if isinstance(policy, EpisodeAwarePolicy):
            policy.end_episode(game_id)
    if any(illegal_actions):
        termination_reason = "illegal_action"
    elif terminated and winner in (0, 1):
        termination_reason = "normal_win"
    elif truncated:
        termination_reason = "truncated"
    else:
        termination_reason = "simulator_error"
    focal_contacts = [
        int(frame["turn"]) for frame in frames if frame["visible_enemy"][focal_player]
    ]
    contact_turn = focal_contacts[0] if focal_contacts else None
    trajectory = {
        "initial_state": initial_record,
        "initial_state_sha256": state_sha256(initial_record),
        "frames": frames,
        "final_state": serialize_state(final_state),
        "final_state_sha256": state_sha256(final_state),
    }
    trajectory_identity = {
        "seed": seed,
        "focal_player": focal_player,
        "case_id": case_id,
        "switch_spec": switch_spec.as_dict(),
        "trajectory": trajectory,
    }
    record = {
        "schema": GAME_SCHEMA,
        "game_id": game_id,
        "run_index": run_index,
        "seed": seed,
        "focal_player": focal_player,
        "case_id": case_id,
        "policy_ids": {
            "opening": opening_policy.policy_id,
            "continuation": continuation_policy.policy_id,
            "opponent": opponent_policy.policy_id,
        },
        "source_snapshot_id": source_snapshot_id,
        "history": {
            "policy_input": "player_visible_observation_only",
            "focal_continuation_stateful": _is_history_stateful(continuation_policy),
            "focal_continuation_observed_turns": list(
                relay.continuation_history_turns
            ),
            "focal_continuation_executed_action_frames": (
                relay.continuation_executed_actions
            ),
            "snapshot_restore_verified": snapshot_restore_verified,
        },
        "switch": {
            **switch_spec.as_dict(),
            "actual_turn": relay.actual_switch_turn,
        },
        "contact": {
            "first_seen_turn": contact_turn,
            "censored": contact_turn is None,
        },
        "trajectory_sha256": sha256(_canonical_bytes(trajectory_identity)).hexdigest(),
        "trajectory": trajectory,
        "diagnostics": {
            "decision_frames": [len(frames), len(frames)],
            "illegal_actions": illegal_actions,
            "model_errors": model_errors,
            "executor_fallbacks": executor_fallbacks,
            "requested_passes": requested_passes,
            "executed_moves": executed_moves,
        },
        "outcome": {
            "turns": len(frames),
            "winner": winner,
            "terminated": terminated,
            "truncated": truncated,
            "termination_reason": termination_reason,
        },
    }
    record["capabilities"] = capability_metrics(record)
    return record


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_canonical_bytes(value) + b"\n")


def _filename_slug(value: str) -> str:
    slug = "".join(character if character.isalnum() else "-" for character in value)
    return "-".join(filter(None, slug.split("-"))) or "policy"


def _mean(records: list[dict[str, Any]], *path: str) -> float:
    values: list[float] = []
    for record in records:
        value: Any = record
        for key in path:
            value = value[key]
        values.append(float(value))
    return 0.0 if not values else sum(values) / len(values)


def _summary_rows(records: list[dict[str, Any]]) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for case_id in sorted({record["case_id"] for record in records}):
        items = [record for record in records if record["case_id"] == case_id]
        decision_frames = sum(
            item["diagnostics"]["decision_frames"][item["focal_player"]]
            for item in items
        )

        def diagnostic(name: str) -> dict[str, float | int]:
            frames = sum(
                item["diagnostics"][name][item["focal_player"]]
                for item in items
            )
            return {
                "frames": frames,
                "denominator_frames": decision_frames,
                "rate": 0.0 if decision_frames == 0 else frames / decision_frames,
            }

        rows[case_id] = {
            "games": len(items),
            "contact_censored": sum(item["contact"]["censored"] for item in items),
            "wins": sum(item["outcome"]["winner"] == item["focal_player"] for item in items),
            "truncated": sum(item["outcome"]["truncated"] for item in items),
            "diagnostics": {
                "requested_pass": diagnostic("requested_passes"),
                "executed_move": diagnostic("executed_moves"),
                "model_error": diagnostic("model_errors"),
                "executor_fallback": diagnostic("executor_fallbacks"),
            },
            "opening_expansion": {
                "mean_land_delta": _mean(items, "capabilities", "opening_expansion", "land_delta"),
                "mean_pass_rate": _mean(items, "capabilities", "opening_expansion", "pass_rate"),
            },
            "pre_contact_exploration": {
                "mean_visible_cells_peak": _mean(items, "capabilities", "pre_contact_exploration", "visible_cells_peak"),
            },
            "first_contact_response": {
                "mean_pass_rate": _mean(items, "capabilities", "first_contact_response", "pass_rate"),
                "mean_back_and_forth_moves": _mean(items, "capabilities", "first_contact_response", "back_and_forth_moves"),
            },
            "disadvantage_recovery": {
                "applicable": sum(item["capabilities"]["disadvantage_recovery"]["applicable"] for item in items),
                "recovered": sum(item["capabilities"]["disadvantage_recovery"]["recovered"] for item in items),
            },
            "advantage_conversion": {
                "applicable": sum(item["capabilities"]["advantage_conversion"]["applicable"] for item in items),
                "won": sum(item["capabilities"]["advantage_conversion"]["won"] for item in items),
            },
        }
    return rows


def _markdown_summary(summary: dict[str, Any]) -> str:
    lines = [
        "# BC-v0 Controlled Contact Evaluation",
        "",
        "> Exploratory controlled evaluation. Do not merge these games into the historical 600-game result.",
        "",
        f"- Switch mode: `{summary['protocol']['switch']['mode']}`",
        f"- Seeds: `{summary['protocol']['seeds']}`",
        f"- Independent runs: `{summary['protocol']['repetitions']}`",
        f"- Side swap: `true`",
        f"- Deterministic: `{str(summary['determinism']['matched']).lower()}`",
        "",
        "| Case | Games | Censored | Wins | Truncated | Opening land delta | Opening PASS | Contact PASS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for case_id, row in summary["capability_summary"].items():
        lines.append(
            f"| `{case_id}` | {row['games']} | {row['contact_censored']} | {row['wins']} | "
            f"{row['truncated']} | {row['opening_expansion']['mean_land_delta']:.3f} | "
            f"{row['opening_expansion']['mean_pass_rate']:.3f} | "
            f"{row['first_contact_response']['mean_pass_rate']:.3f} |"
        )
    lines.extend([
        "",
        "## Diagnostics",
        "",
        "| Case | Decision frames | Requested PASS | Executed move | Model error | Executor fallback |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for case_id, row in summary["capability_summary"].items():
        diagnostics = row["diagnostics"]
        lines.append(
            f"| `{case_id}` | {diagnostics['requested_pass']['denominator_frames']} | "
            f"{diagnostics['requested_pass']['frames']} | "
            f"{diagnostics['executed_move']['frames']} | "
            f"{diagnostics['model_error']['frames']} | "
            f"{diagnostics['executor_fallback']['frames']} |"
        )
    lines.extend([
        "",
        "## Interpretation Boundaries",
        "",
        "Report opening expansion, pre-contact exploration, first-contact response, disadvantage recovery, and advantage conversion separately. This smoke/evaluation does not authorize BC-v1 training or a global strength claim.",
        "",
    ])
    return "\n".join(lines)


def execute_relay_experiment(
    output_dir: str | Path,
    *,
    seeds: Iterable[int],
    expert_factory: PolicyFactory,
    bc_factory: PolicyFactory,
    switch_spec: SwitchSpec = SwitchSpec(),
    config: SimulatorConfig = SimulatorConfig(),
    repetitions: int = 2,
    provenance: dict[str, Any] | None = None,
    policy_labels: tuple[str, str] = ("expert", "bc_v0"),
    opponent_factory: PolicyFactory | None = None,
    opponent_label: str | None = None,
) -> dict[str, Any]:
    """Run the four controlled groups with side swaps and independent repeats."""

    seed_values = tuple(seeds)
    if not seed_values or len(seed_values) != len(set(seed_values)):
        raise ValueError("seeds must be non-empty and unique")
    if repetitions < 2:
        raise ValueError("controlled evaluation requires at least two independent runs")
    if (
        len(policy_labels) != 2
        or any(not isinstance(label, str) or not label for label in policy_labels)
        or policy_labels[0] == policy_labels[1]
    ):
        raise ValueError("policy_labels_must_be_two_distinct_nonempty_names")
    opponent_factory = opponent_factory or expert_factory
    opponent_label = opponent_label or policy_labels[0]
    if not isinstance(opponent_label, str) or not opponent_label:
        raise ValueError("opponent_label_must_be_nonempty")
    output = Path(output_dir)
    records: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []
    factories = {"expert": expert_factory, "bc_v0": bc_factory}
    labels = {"expert": policy_labels[0], "bc_v0": policy_labels[1]}
    env = GeneralsEnv(
        grid_dims=config.grid_dims,
        truncation=config.truncation,
        pool_size=config.pool_size,
    )
    pool, _ = env.reset(jrandom.PRNGKey(0))
    for run_index in range(repetitions):
        for case in RELAY_CASES:
            case_id = f"{labels[case.opening]}_to_{labels[case.continuation]}"
            for seed in seed_values:
                for focal_player in (0, 1):
                    opening = factories[case.opening]()
                    continuation = (
                        opening if case.opening == case.continuation
                        else factories[case.continuation]()
                    )
                    record = run_relay_game(
                        seed,
                        focal_player=focal_player,
                        opening_policy=opening,
                        continuation_policy=continuation,
                        opponent_policy=opponent_factory(),
                        switch_spec=switch_spec,
                        config=config,
                        case_id=case_id,
                        run_index=run_index,
                        env=env,
                        pool=pool,
                    )
                    relative = Path("games") / (
                        f"{case_id}-seed-{seed:06d}-p{focal_player}-run-{run_index}.json"
                    )
                    _write_json(output / relative, record)
                    records.append(record)
                    files.append({
                        "path": relative.as_posix(),
                        "trajectory_sha256": record["trajectory_sha256"],
                    })
    grouped: dict[tuple[str, int, int], list[str]] = {}
    for record in records:
        key = (record["case_id"], record["seed"], record["focal_player"])
        grouped.setdefault(key, []).append(record["trajectory_sha256"])
    mismatches = [
        {"case_id": key[0], "seed": key[1], "focal_player": key[2], "sha256": values}
        for key, values in sorted(grouped.items())
        if len(set(values)) != 1
    ]
    initial_states: dict[tuple[int, int], set[str]] = {}
    for record in records:
        key = (record["seed"], record["focal_player"])
        initial_states.setdefault(key, set()).add(
            record["trajectory"]["initial_state_sha256"]
        )
    initial_state_mismatches = [
        {"seed": key[0], "focal_player": key[1], "sha256": sorted(values)}
        for key, values in sorted(initial_states.items())
        if len(values) != 1
    ]
    summary = {
        "schema": SUMMARY_SCHEMA,
        "protocol": {
            "seeds": list(seed_values),
            "repetitions": repetitions,
            "side_swap": True,
            "switch": switch_spec.as_dict(),
            "config": {
                "grid_dims": list(config.grid_dims),
                "truncation": config.truncation,
                "pool_size": config.pool_size,
            },
            "focal_schedule": "relay_case",
            "opponent_schedule": f"{opponent_label}_for_full_game",
            "policy_labels": list(policy_labels),
        },
        "provenance": provenance or {},
        "games": files,
        "controls": {
            "same_map_seed_spawn_across_cases": not initial_state_mismatches,
            "initial_state_mismatches": initial_state_mismatches,
            "side_swap_complete": all(
                {record["focal_player"] for record in records if record["seed"] == seed}
                == {0, 1}
                for seed in seed_values
            ),
        },
        "determinism": {"matched": not mismatches, "mismatches": mismatches},
        "capability_summary": _summary_rows(records),
    }
    _write_json(output / "summary.json", summary)
    (output / "summary.md").write_text(_markdown_summary(summary), encoding="utf-8", newline="\n")
    return summary


def _ratio(left: int, right: int) -> float:
    smaller = min(left, right)
    return float("inf") if smaller <= 0 and max(left, right) > 0 else max(left, right) / max(1, smaller)


def _balanced(state_record: dict[str, Any], criteria: BalanceCriteria) -> tuple[bool, dict[str, Any]]:
    counts = _state_counts(state_record)
    land_gap = abs(counts["land"][0] - counts["land"][1])
    army_gap = abs(counts["army"][0] - counts["army"][1])
    land_ratio = _ratio(*counts["land"])
    army_ratio = _ratio(*counts["army"])
    accepted = (
        land_gap <= criteria.max_land_gap
        and army_gap <= criteria.max_army_gap
        and land_ratio <= criteria.max_economy_ratio
        and army_ratio <= criteria.max_economy_ratio
    )
    return accepted, {
        **counts,
        "land_gap": land_gap,
        "army_gap": army_gap,
        "land_ratio": land_ratio,
        "army_ratio": army_ratio,
    }


def extract_balanced_contact_snapshots(
    game_records: Iterable[dict[str, Any]],
    *,
    criteria: BalanceCriteria = BalanceCriteria(),
) -> dict[str, Any]:
    """Select newly-visible, economically balanced states from relay traces."""

    snapshots: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for record in game_records:
        if record.get("schema") != GAME_SCHEMA:
            raise ValueError("unsupported_game_schema")
        focal = int(record["focal_player"])
        previous_visible = False
        for index, frame in enumerate(record["trajectory"]["frames"]):
            visible = bool(frame["visible_enemy"][focal])
            newly_visible = visible and not previous_visible
            previous_visible = visible
            if not newly_visible:
                continue
            accepted, balance = _balanced(frame["state"], criteria)
            if not accepted:
                continue
            identity = (frame["state_sha256"], focal)
            if identity in seen:
                continue
            seen.add(identity)
            visible_histories = [
                [
                    prior["observations"][player]
                    for prior in record["trajectory"]["frames"][:index]
                ]
                for player in (0, 1)
            ]
            executed_action_histories = [
                [
                    prior["actions"][player]
                    for prior in record["trajectory"]["frames"][:index]
                ]
                for player in (0, 1)
            ]
            snapshots.append({
                "snapshot_id": f"snapshot-{len(snapshots):04d}-{frame['state_sha256'][:12]}-p{focal}",
                "state": frame["state"],
                "state_sha256": frame["state_sha256"],
                "focal_player": focal,
                "turn": frame["turn"],
                "enemy_newly_visible": True,
                "history_fingerprints": [
                    {
                        "next_turn": frame["turn"],
                        "visible_sha256": sha256(
                            _canonical_bytes(visible_histories[player])
                        ).hexdigest(),
                        "executed_action_sha256": sha256(
                            _canonical_bytes(executed_action_histories[player])
                        ).hexdigest(),
                    }
                    for player in (0, 1)
                ],
                "balance": balance,
                "source": {
                    "trajectory_sha256": record["trajectory_sha256"],
                    "frame_index": index,
                },
            })
    body = {
        "schema": SNAPSHOT_SCHEMA,
        "criteria": {
            "max_land_gap": criteria.max_land_gap,
            "max_army_gap": criteria.max_army_gap,
            "max_economy_ratio": criteria.max_economy_ratio,
        },
        "snapshots": snapshots,
    }
    body["snapshot_bundle_sha256"] = sha256(_canonical_bytes(body)).hexdigest()
    return body


def execute_snapshot_experiment(
    output_dir: str | Path,
    snapshot_bundle: dict[str, Any],
    *,
    focal_factories: dict[str, PolicyFactory],
    opponent_factory: PolicyFactory,
    config: SimulatorConfig,
    repetitions: int = 2,
    policy_state_token_provider: PolicyStateTokenProvider | None = None,
) -> dict[str, Any]:
    """Continue every candidate policy from byte-identical balanced snapshots."""

    if snapshot_bundle.get("schema") != SNAPSHOT_SCHEMA:
        raise ValueError("unsupported_snapshot_schema")
    if repetitions < 2:
        raise ValueError("snapshot evaluation requires at least two independent runs")
    if not focal_factories:
        raise ValueError("focal_factories must not be empty")
    output = Path(output_dir)
    records: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []
    env = GeneralsEnv(
        grid_dims=config.grid_dims,
        truncation=config.truncation,
        pool_size=config.pool_size,
    )
    pool, _ = env.reset(jrandom.PRNGKey(0))
    for snapshot in snapshot_bundle["snapshots"]:
        state = deserialize_state(snapshot["state"])
        if state_sha256(state) != snapshot["state_sha256"]:
            raise ValueError("snapshot_state_sha256_mismatch")
        raw_fingerprints = snapshot.get("history_fingerprints")
        if not isinstance(raw_fingerprints, list) or len(raw_fingerprints) != 2:
            raise StatefulHistoryUnsupported("snapshot_history_fingerprints_invalid")
        try:
            history_fingerprints = tuple(
                PolicyHistoryFingerprint(**item) for item in raw_fingerprints
            )
        except (TypeError, ValueError) as error:
            raise StatefulHistoryUnsupported(
                "snapshot_history_fingerprints_invalid"
            ) from error
        if any(item.next_turn != int(snapshot["turn"]) for item in history_fingerprints):
            raise StatefulHistoryUnsupported("snapshot_history_fingerprint_turn_mismatch")
        for policy_name, factory in sorted(focal_factories.items()):
            for run_index in range(repetitions):
                focal = factory()
                opponent = opponent_factory()
                focal_player = int(snapshot["focal_player"])
                opponent_player = 1 - focal_player
                tokens: list[PolicyStateToken | None] = [None, None]
                for role, branch_policy, player in (
                    ("focal", focal, focal_player),
                    ("opponent", opponent, opponent_player),
                ):
                    if not _is_history_stateful(branch_policy):
                        continue
                    if policy_state_token_provider is None:
                        continue
                    tokens[player] = policy_state_token_provider(
                        PolicyStateTokenRequest(
                            snapshot_id=snapshot["snapshot_id"],
                            branch_id=policy_name,
                            role=role,
                            policy_id=branch_policy.policy_id,
                            player_id=player,
                            run_index=run_index,
                            history=history_fingerprints[player],
                        )
                    )
                record = run_relay_game(
                    int(snapshot["turn"]),
                    focal_player=focal_player,
                    opening_policy=focal,
                    continuation_policy=focal,
                    opponent_policy=opponent,
                    switch_spec=SwitchSpec(mode="fixed_turn", switch_turn=0),
                    config=config,
                    case_id=f"snapshot:{policy_name}",
                    run_index=run_index,
                    initial_state=state,
                    source_snapshot_id=snapshot["snapshot_id"],
                    initial_history_fingerprints=history_fingerprints,
                    initial_policy_state_tokens=(tokens[0], tokens[1]),
                    env=env,
                    pool=pool,
                )
                relative = Path("games") / (
                    f"{snapshot['snapshot_id']}-{_filename_slug(policy_name)}-run-{run_index}.json"
                )
                _write_json(output / relative, record)
                records.append(record)
                files.append({"path": relative.as_posix(), "trajectory_sha256": record["trajectory_sha256"]})
    grouped: dict[tuple[str, str], list[str]] = {}
    for record in records:
        key = (record["source_snapshot_id"], record["case_id"])
        grouped.setdefault(key, []).append(record["trajectory_sha256"])
    mismatches = [
        {"snapshot_id": key[0], "case_id": key[1], "sha256": values}
        for key, values in sorted(grouped.items())
        if len(set(values)) != 1
    ]
    summary = {
        "schema": SUMMARY_SCHEMA,
        "protocol": {
            "kind": "balanced_contact_snapshot",
            "snapshot_bundle_sha256": snapshot_bundle["snapshot_bundle_sha256"],
            "repetitions": repetitions,
            "side_swap": False,
            "config": {"grid_dims": list(config.grid_dims), "truncation": config.truncation, "pool_size": config.pool_size},
        },
        "games": files,
        "controls": {
            "identical_initial_state_sha_per_snapshot": all(
                record["trajectory"]["initial_state_sha256"]
                == next(
                    item["state_sha256"]
                    for item in snapshot_bundle["snapshots"]
                    if item["snapshot_id"] == record["source_snapshot_id"]
                )
                for record in records
            ),
        },
        "determinism": {"matched": not mismatches, "mismatches": mismatches},
        "capability_summary": _summary_rows(records),
    }
    _write_json(output / "summary.json", summary)
    (output / "summary.md").write_text(_markdown_summary({
        **summary,
        "protocol": {
            **summary["protocol"],
            "switch": {"mode": "snapshot"},
            "seeds": [],
        },
    }), encoding="utf-8", newline="\n")
    return summary


__all__ = [
    "BalanceCriteria",
    "CloneRestorePolicy",
    "ExecutedActionAwarePolicy",
    "ExpertAdapter",
    "ExpertAdapterUnavailable",
    "GAME_SCHEMA",
    "HUMAN_EXE_ADAPTER",
    "HistoryAwarePolicy",
    "PolicyHistoryFingerprint",
    "PolicyStateToken",
    "PolicyStateTokenProvider",
    "PolicyStateTokenRequest",
    "RELAY_CASES",
    "SNAPSHOT_SCHEMA",
    "SUMMARY_SCHEMA",
    "StatefulHistoryUnsupported",
    "SwitchSpec",
    "UnavailableExpertAdapter",
    "VisibleHistoryPolicy",
    "capability_metrics",
    "deserialize_state",
    "execute_relay_experiment",
    "execute_snapshot_experiment",
    "extract_balanced_contact_snapshots",
    "run_relay_game",
    "serialize_state",
    "state_sha256",
]
