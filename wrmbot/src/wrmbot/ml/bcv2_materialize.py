"""Synthetic-only BC-v2 observation and candidate materialization.

The model deliberately accepts tensors rather than reading rule objects.  This
module is the narrow, explicitly versioned bridge between those two layers. It
does not read replay files or labels and it cannot authorize a real generation.

The bridge makes three otherwise easy-to-miss choices explicit:

* the 13 rule candidate features are normalized with fixed scales and are
  followed by normalized target row/column and plan-type fields;
* action classes use the existing nine-class ``pass + full/split direction``
  encoding; and
* sequences are padded only at the end, with zero step/loss masks and no
  hidden/model history on turn zero.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
from typing import Any, Iterable, Sequence

import numpy as np

from wrmbot.evaluation.closed_loop import FeedbackSource
from wrmbot.rules import (
    FEATURE_ORDER,
    CANDIDATE_RUNTIME_CONTRACT_V2_ID,
    CANDIDATE_RUNTIME_CONTRACT_V2_SHA256,
    CandidatePlan,
    CandidateRuntimeV2,
    CandidateRuntimeV2Result,
    PlanType,
    PlanSelection,
    PrimitiveAction,
    RuleInput,
    require_candidate_runtime_contract_v2,
)

from .bcv2_g1_features import (
    BCV2_G1_FEATURE_CHANNELS,
    BCV2_G1_FEATURE_CONTRACT_ID,
    BCV2_G1_FEATURE_CONTRACT_SHA256,
    BCV2G1FeatureFrame,
    BCV2G1FeatureState,
    BCV2G1MapRules,
)


BCV2_MATERIALIZATION_PROTOCOL = "bcv2-materialization-v1"
BCV2_MATERIALIZATION_VERSION = 1
BCV2_CANDIDATE_FEATURE_NAMES = tuple(
    (*FEATURE_ORDER, "target_row", "target_col", "plan_type")
)
BCV2_CANDIDATE_FEATURE_DIM = len(BCV2_CANDIDATE_FEATURE_NAMES)
BCV2_GLOBAL_FEATURE_NAMES = (
    "turn",
    "visible_fraction",
    "own_army",
    "enemy_army",
)
BCV2_GLOBAL_FEATURE_DIM = len(BCV2_GLOBAL_FEATURE_NAMES)
BCV2_GLOBAL_TURN_SCALE = 2048.0
BCV2_GLOBAL_ARMY_SCALE = 128.0

# These are scales, not clipping limits.  Values outside the declared range
# are rejected so a future generator cannot silently change model semantics.
BCV2_CANDIDATE_FEATURE_SCALES = {
    "source_armies": 128.0,
    "movable_armies": 128.0,
    "capture_margin": 128.0,
    "fog_type": 2.0,
    "frontier_gain": 4.0,
    "source_risk": 128.0,
    "anchor_distance": 64.0,
    "is_leaf": 1.0,
    "target_armies": 128.0,
    "target_value": 4.0,
    "route_length": 64.0,
    "threat_distance": 64.0,
    "defense_margin": 128.0,
}


class BCV2MaterializationError(ValueError):
    """Raised when a rule observation cannot satisfy the v2 tensor contract."""


def _canonical_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode("ascii")


def bcv2_materialization_contract() -> dict[str, Any]:
    """Return the immutable tensor-boundary description."""

    return {
        "protocol": BCV2_MATERIALIZATION_PROTOCOL,
        "version": BCV2_MATERIALIZATION_VERSION,
        "g1_contract": {
            "id": BCV2_G1_FEATURE_CONTRACT_ID,
            "sha256": BCV2_G1_FEATURE_CONTRACT_SHA256,
            "channels": BCV2_G1_FEATURE_CHANNELS,
        },
        "candidate_contract": {
            "id": CANDIDATE_RUNTIME_CONTRACT_V2_ID,
            "sha256": CANDIDATE_RUNTIME_CONTRACT_V2_SHA256,
        },
        "candidate_features": {
            "names": list(BCV2_CANDIDATE_FEATURE_NAMES),
            "dimension": BCV2_CANDIDATE_FEATURE_DIM,
            "rule_feature_scales": dict(BCV2_CANDIDATE_FEATURE_SCALES),
            "target_coordinates": "row_and_col_divided_by_max_dimension_minus_one",
            "plan_type": "enum_index_divided_by_number_of_plan_types_minus_one",
            "out_of_range": "reject_not_clip",
        },
        "global_features": {
            "names": list(BCV2_GLOBAL_FEATURE_NAMES),
            "turn_scale": BCV2_GLOBAL_TURN_SCALE,
            "army_scale": BCV2_GLOBAL_ARMY_SCALE,
            "visibility": "visible_cells_only",
        },
        "action_encoding": {
            "classes": 9,
            "class_zero": "canonical_pass",
            "classes_one_to_eight": "full_then_split_direction_order",
            "row_col": "source_cell_normalized_by_spatial_extent",
        },
        "padding": "trailing_zero_step_and_loss_masks",
        "history": {
            "turn_zero": "teacher_pass_only",
            "model_feedback": "explicit_source_flag_only",
        },
        "boundary": "synthetic_only_no_real_generation_or_checkpoint_mixing",
    }


BCV2_MATERIALIZATION_CONTRACT_SHA256 = sha256(
    _canonical_bytes(bcv2_materialization_contract())
).hexdigest()


def _finite(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise BCV2MaterializationError(f"invalid_{name}") from exc
    if not isfinite(result):
        raise BCV2MaterializationError(f"non_finite_{name}")
    return result


def _bounded(value: Any, name: str) -> float:
    result = _finite(value, name)
    if result < -1.0 or result > 1.0:
        raise BCV2MaterializationError(f"out_of_range_{name}")
    return result


def _action_class(action: PrimitiveAction) -> int:
    if action.is_pass:
        return 0
    return 1 + int(action.split) * 4 + int(action.direction)


def _encode_action(action: PrimitiveAction, height: int, width: int) -> np.ndarray:
    if not isinstance(action, PrimitiveAction):
        raise BCV2MaterializationError("invalid_action")
    if action.is_pass:
        result = np.zeros((11,), dtype=np.float32)
        result[0] = 1.0
        return result
    if not (0 <= action.row < height and 0 <= action.col < width):
        raise BCV2MaterializationError("action_source_out_of_bounds")
    result = np.zeros((11,), dtype=np.float32)
    result[_action_class(action)] = 1.0
    result[9] = action.row / float(max(height - 1, 1))
    result[10] = action.col / float(max(width - 1, 1))
    return result


def _action_tensors(
    state: RuleInput, teacher_action: PrimitiveAction | None
) -> tuple[np.ndarray, np.ndarray]:
    action_mask = np.zeros((9, state.height, state.width), dtype=np.float32)
    for action in sorted(state.observable_actions, key=PrimitiveAction.as_vector):
        if action.is_pass:
            action_mask[0, 0, 0] = 1.0
            continue
        if not (0 <= action.row < state.height and 0 <= action.col < state.width):
            raise BCV2MaterializationError("observable_action_source_out_of_bounds")
        action_mask[_action_class(action), action.row, action.col] = 1.0
    if action_mask[0, 0, 0] != 1.0:
        raise BCV2MaterializationError("action_mask_missing_pass")

    target = PrimitiveAction.pass_turn() if teacher_action is None else teacher_action
    if not isinstance(target, PrimitiveAction):
        raise BCV2MaterializationError("invalid_teacher_action")
    if target not in state.observable_actions:
        raise BCV2MaterializationError("teacher_action_outside_mask")
    action_target = np.zeros_like(action_mask)
    if target.is_pass:
        action_target[0, 0, 0] = 1.0
    else:
        action_target[_action_class(target), target.row, target.col] = 1.0
    return action_mask, action_target


def _global_features(state: RuleInput) -> np.ndarray:
    if state.turn / BCV2_GLOBAL_TURN_SCALE > 1.0:
        raise BCV2MaterializationError("turn_exceeds_global_feature_range")
    visible = [cell for row in state.board for cell in row if cell.visible]
    own_army = 0
    enemy_army = 0
    for cell in visible:
        armies = int(cell.armies or 0)
        if cell.owner == state.player_id:
            own_army += armies
        elif cell.owner is not None and cell.owner != -1:
            enemy_army += armies
    for value, name in (
        (own_army, "own_army"),
        (enemy_army, "enemy_army"),
    ):
        if value / BCV2_GLOBAL_ARMY_SCALE > 1.0:
            raise BCV2MaterializationError(f"{name}_exceeds_global_feature_range")
    return np.asarray(
        (
            state.turn / BCV2_GLOBAL_TURN_SCALE,
            len(visible) / float(state.height * state.width),
            own_army / BCV2_GLOBAL_ARMY_SCALE,
            enemy_army / BCV2_GLOBAL_ARMY_SCALE,
        ),
        dtype=np.float32,
    )


def _position_grid(height: int, width: int) -> np.ndarray:
    rows = np.linspace(0.0, 1.0, height, dtype=np.float32)
    cols = np.linspace(0.0, 1.0, width, dtype=np.float32)
    row_grid, col_grid = np.meshgrid(rows, cols, indexing="ij")
    return np.stack((row_grid, col_grid), axis=0).astype(np.float32)


def _candidate_features(
    plan: CandidatePlan, height: int, width: int
) -> np.ndarray:
    values = {name: value for name, value in plan.features}
    if tuple(values) != FEATURE_ORDER:
        raise BCV2MaterializationError("candidate_feature_order_mismatch")
    result: list[float] = []
    for name in FEATURE_ORDER:
        scale = BCV2_CANDIDATE_FEATURE_SCALES[name]
        normalized = _finite(values[name], f"candidate_{name}") / scale
        result.append(_bounded(normalized, f"candidate_{name}"))
    if plan.target is None:
        result.extend((0.0, 0.0))
    else:
        row, col = plan.target
        if not (0 <= row < height and 0 <= col < width):
            raise BCV2MaterializationError("candidate_target_out_of_bounds")
        result.extend(
            (
                row / float(max(height - 1, 1)),
                col / float(max(width - 1, 1)),
            )
        )
    plan_types = tuple(PlanType)
    type_index = plan_types.index(plan.plan_type)
    result.append(type_index / float(max(len(plan_types) - 1, 1)))
    array = np.asarray(result, dtype=np.float32)
    if array.shape != (BCV2_CANDIDATE_FEATURE_DIM,) or not np.all(
        np.isfinite(array)
    ):
        raise BCV2MaterializationError("invalid_candidate_feature_vector")
    return array


def _g1_array(frame: BCV2G1FeatureFrame) -> np.ndarray:
    if not isinstance(frame, BCV2G1FeatureFrame):
        raise BCV2MaterializationError("g1_feature_frame_required")
    if (
        frame.contract_id != BCV2_G1_FEATURE_CONTRACT_ID
        or frame.contract_sha256 != BCV2_G1_FEATURE_CONTRACT_SHA256
    ):
        raise BCV2MaterializationError("g1_feature_contract_mismatch")
    array = np.asarray(frame.values, dtype=np.float32)
    if array.shape[0] != BCV2_G1_FEATURE_CHANNELS or not np.all(np.isfinite(array)):
        raise BCV2MaterializationError("invalid_g1_feature_tensor")
    if np.any(array < -1.0) or np.any(array > 1.0):
        raise BCV2MaterializationError("g1_feature_tensor_out_of_range")
    return array


def _readonly(array: np.ndarray) -> np.ndarray:
    result = np.asarray(array, dtype=np.float32).copy()
    result.setflags(write=False)
    return result


@dataclass(frozen=True, slots=True)
class BCV2MaterializedFrame:
    """One checked, immutable-in-practice frame ready for sequence collation."""

    turn: int
    player_id: int
    feature_grid: np.ndarray
    position_grid: np.ndarray
    global_features: np.ndarray
    candidate_features: np.ndarray
    candidate_mask: np.ndarray
    positive_mask: np.ndarray
    action_mask: np.ndarray
    action_target: np.ndarray
    teacher_previous_action: np.ndarray
    history_source: float
    step_mask: float
    loss_mask: float
    episode_start: float
    value_target: float
    value_mask: float
    event_target: np.ndarray
    event_mask: np.ndarray
    home_risk_target: float
    home_risk_mask: float
    candidate_plans: tuple[CandidatePlan, ...]
    candidate_contract_id: str = CANDIDATE_RUNTIME_CONTRACT_V2_ID
    candidate_contract_sha256: str = CANDIDATE_RUNTIME_CONTRACT_V2_SHA256

    def __post_init__(self) -> None:
        if type(self.turn) is not int or self.turn < 0:
            raise BCV2MaterializationError("invalid_frame_turn")
        if type(self.player_id) is not int or self.player_id < 0:
            raise BCV2MaterializationError("invalid_frame_player")
        if not isinstance(self.candidate_plans, tuple) or not self.candidate_plans:
            raise BCV2MaterializationError("empty_candidate_plans")
        if any(not isinstance(item, CandidatePlan) for item in self.candidate_plans):
            raise BCV2MaterializationError("invalid_candidate_plan")
        plan_ids = tuple(item.plan_id for item in self.candidate_plans)
        if len(set(plan_ids)) != len(plan_ids):
            raise BCV2MaterializationError("duplicate_candidate_plan_id")
        pass_indices = tuple(
            index
            for index, plan in enumerate(self.candidate_plans)
            if plan.plan_type is PlanType.PASS
        )
        free_indices = tuple(
            index
            for index, plan in enumerate(self.candidate_plans)
            if plan.plan_type is PlanType.FREE_ACTION
        )
        if len(pass_indices) != 1 or len(free_indices) != 1:
            raise BCV2MaterializationError(
                "pass_free_action_sentinel_missing_or_duplicated"
            )
        if pass_indices[0] != len(self.candidate_plans) - 1 or free_indices[0] != len(
            self.candidate_plans
        ) - 2:
            raise BCV2MaterializationError("sentinel_order_mismatch")
        require_candidate_runtime_contract_v2(
            self.candidate_contract_id, self.candidate_contract_sha256
        )
        arrays = {
            name: np.asarray(getattr(self, name), dtype=np.float32)
            for name in (
                "feature_grid",
                "position_grid",
                "global_features",
                "candidate_features",
                "candidate_mask",
                "positive_mask",
                "action_mask",
                "action_target",
                "teacher_previous_action",
                "event_target",
                "event_mask",
            )
        }
        for name, array in arrays.items():
            if not np.all(np.isfinite(array)):
                raise BCV2MaterializationError(f"non_finite_{name}")
        if arrays["feature_grid"].ndim != 3 or arrays["feature_grid"].shape[0] != BCV2_G1_FEATURE_CHANNELS:
            raise BCV2MaterializationError("feature_grid_shape_mismatch")
        _, height, width = arrays["feature_grid"].shape
        expected = {
            "position_grid": (2, height, width),
            "global_features": (BCV2_GLOBAL_FEATURE_DIM,),
            "candidate_features": (len(self.candidate_plans), BCV2_CANDIDATE_FEATURE_DIM),
            "candidate_mask": (len(self.candidate_plans),),
            "positive_mask": (len(self.candidate_plans),),
            "action_mask": (9, height, width),
            "action_target": (9, height, width),
            "teacher_previous_action": (11,),
            "event_target": (3,),
            "event_mask": (3,),
        }
        for name, shape in expected.items():
            if arrays[name].shape != shape:
                raise BCV2MaterializationError(f"{name}_shape_mismatch")
        for name in ("candidate_mask", "positive_mask", "action_mask", "action_target", "event_mask"):
            values = arrays[name]
            if not np.all(np.logical_or(values == 0.0, values == 1.0)):
                raise BCV2MaterializationError(f"non_binary_{name}")
        if np.any(arrays["positive_mask"] > arrays["candidate_mask"]):
            raise BCV2MaterializationError("positive_mask_exceeds_candidate_mask")
        for name in ("feature_grid", "position_grid", "candidate_features", "global_features", "teacher_previous_action", "event_target"):
            if np.any(arrays[name] < -1.0) or np.any(arrays[name] > 1.0):
                raise BCV2MaterializationError(f"{name}_out_of_range")
        scalar_values = {
            name: _bounded(getattr(self, name), name)
            for name in (
                "history_source",
                "step_mask",
                "loss_mask",
                "episode_start",
                "value_target",
                "value_mask",
                "home_risk_target",
                "home_risk_mask",
            )
        }
        for name in ("history_source", "step_mask", "loss_mask", "episode_start", "value_mask", "home_risk_mask"):
            if scalar_values[name] not in (0.0, 1.0):
                raise BCV2MaterializationError(f"non_binary_{name}")
        if scalar_values["loss_mask"] > scalar_values["step_mask"]:
            raise BCV2MaterializationError("loss_mask_exceeds_step_mask")
        if self.turn == 0 and scalar_values["history_source"] != 0.0:
            raise BCV2MaterializationError("turn_zero_model_history_forbidden")
        if scalar_values["step_mask"] and np.sum(arrays["action_mask"]) < 1.0:
            raise BCV2MaterializationError("active_frame_missing_action")
        if scalar_values["step_mask"] and np.sum(arrays["candidate_mask"]) < 1.0:
            raise BCV2MaterializationError("active_frame_missing_candidate")
        if scalar_values["loss_mask"] and np.sum(arrays["positive_mask"]) < 1.0:
            raise BCV2MaterializationError("supervised_frame_missing_positive_candidate")
        if scalar_values["loss_mask"]:
            if not np.isclose(np.sum(arrays["action_target"]), 1.0):
                raise BCV2MaterializationError("supervised_action_target_not_one_hot")
            if not np.isclose(np.sum(arrays["action_target"] * arrays["action_mask"]), 1.0):
                raise BCV2MaterializationError("supervised_action_target_outside_mask")
        for name, array in arrays.items():
            object.__setattr__(self, name, _readonly(array))
        for name, value in scalar_values.items():
            object.__setattr__(self, name, value)


def materialize_bcv2_frame(
    state: RuleInput,
    g1_frame: BCV2G1FeatureFrame,
    candidate_result: CandidateRuntimeV2Result,
    *,
    teacher_action: PrimitiveAction | None = None,
    teacher_previous_action: PrimitiveAction | None = None,
    positive_plan_ids: Iterable[str] | None = None,
    history_source: FeedbackSource = FeedbackSource.TEACHER,
    loss_mask: bool = False,
    value_target: float = 0.0,
    value_mask: bool = False,
    event_target: Sequence[float] | None = None,
    event_mask: Sequence[float] | None = None,
    home_risk_target: float = 0.0,
    home_risk_mask: bool = False,
) -> BCV2MaterializedFrame:
    """Materialize one observable frame without consulting future information."""

    if not isinstance(state, RuleInput):
        raise BCV2MaterializationError("rule_input_required")
    if not isinstance(g1_frame, BCV2G1FeatureFrame) or g1_frame.turn != state.turn or g1_frame.player_id != state.player_id:
        raise BCV2MaterializationError("g1_frame_observation_mismatch")
    if (g1_frame.shape[1], g1_frame.shape[2]) != (state.height, state.width):
        raise BCV2MaterializationError("g1_frame_board_shape_mismatch")
    if not isinstance(candidate_result, CandidateRuntimeV2Result):
        raise BCV2MaterializationError("candidate_result_required")
    require_candidate_runtime_contract_v2(
        candidate_result.contract_id, candidate_result.contract_sha256
    )
    if not isinstance(history_source, FeedbackSource):
        raise BCV2MaterializationError("invalid_history_source")
    if type(loss_mask) is not bool or type(value_mask) is not bool or type(home_risk_mask) is not bool:
        raise BCV2MaterializationError("mask_must_be_bool")
    if state.turn > 0 and teacher_previous_action is None:
        raise BCV2MaterializationError("missing_teacher_previous_action")
    if (
        state.turn == 0
        and teacher_previous_action is not None
        and teacher_previous_action != PrimitiveAction.pass_turn()
    ):
        raise BCV2MaterializationError("turn_zero_previous_action_must_be_pass")
    if state.turn == 0 and history_source is FeedbackSource.MODEL:
        raise BCV2MaterializationError("turn_zero_model_history_forbidden")
    if loss_mask and teacher_action is None:
        raise BCV2MaterializationError("supervised_teacher_action_required")

    plans = tuple(entry.plan for entry in candidate_result.entries)
    plan_ids = tuple(plan.plan_id for plan in plans)
    allowed_positive_ids: tuple[str, ...] = ()
    if loss_mask:
        # Derive the checked action-compatible set even when a caller supplies
        # explicit IDs.  Otherwise an accidental semantic+FREE_ACTION pair
        # could bypass the anti-collapse label invariant.
        assert teacher_action is not None
        allowed_positive_ids = positive_bcv2_plan_ids_for_action(
            state, candidate_result, teacher_action
        )
    if positive_plan_ids is None:
        raw_positive_ids = allowed_positive_ids
    else:
        raw_positive_ids = tuple(positive_plan_ids)
    if any(not isinstance(item, str) for item in raw_positive_ids):
        raise BCV2MaterializationError("positive_plan_id_must_be_string")
    positive_ids = raw_positive_ids
    if len(set(positive_ids)) != len(positive_ids) or any(item not in plan_ids for item in positive_ids):
        raise BCV2MaterializationError("positive_plan_id_not_in_candidates")
    if loss_mask and any(item not in allowed_positive_ids for item in positive_ids):
        raise BCV2MaterializationError("positive_plan_id_action_mismatch")
    if loss_mask and not positive_ids:
        raise BCV2MaterializationError("supervised_positive_plan_required")
    positive = np.asarray([float(plan_id in positive_ids) for plan_id in plan_ids], dtype=np.float32)
    if not loss_mask:
        positive[:] = 0.0

    candidate_features = np.stack(
        [_candidate_features(plan, state.height, state.width) for plan in plans], axis=0
    ).astype(np.float32)
    action_mask, action_target = _action_tensors(state, teacher_action)
    previous = (
        PrimitiveAction.pass_turn()
        if teacher_previous_action is None
        else teacher_previous_action
    )
    events = np.zeros((3,), dtype=np.float32) if event_target is None else np.asarray(event_target, dtype=np.float32)
    event_masks = np.zeros((3,), dtype=np.float32) if event_mask is None else np.asarray(event_mask, dtype=np.float32)
    if events.shape != (3,) or event_masks.shape != (3,):
        raise BCV2MaterializationError("event_target_shape_mismatch")
    if not np.all(np.isfinite(events)) or not np.all(np.isfinite(event_masks)):
        raise BCV2MaterializationError("non_finite_event_target")
    if np.any(events < 0.0) or np.any(events > 1.0) or np.any(event_masks < 0.0) or np.any(event_masks > 1.0):
        raise BCV2MaterializationError("event_target_out_of_range")
    if not np.all(np.logical_or(event_masks == 0.0, event_masks == 1.0)):
        raise BCV2MaterializationError("event_mask_must_be_binary")
    return BCV2MaterializedFrame(
        turn=state.turn,
        player_id=state.player_id,
        feature_grid=_g1_array(g1_frame),
        position_grid=_position_grid(state.height, state.width),
        global_features=_global_features(state),
        candidate_features=candidate_features,
        candidate_mask=np.ones((len(plans),), dtype=np.float32),
        positive_mask=positive,
        action_mask=action_mask,
        action_target=action_target,
        teacher_previous_action=_encode_action(previous, state.height, state.width),
        history_source=float(history_source is FeedbackSource.MODEL),
        step_mask=1.0,
        loss_mask=float(loss_mask),
        episode_start=float(state.turn == 0),
        value_target=_bounded(value_target, "value_target"),
        value_mask=float(value_mask),
        event_target=events,
        event_mask=event_masks,
        home_risk_target=_bounded(home_risk_target, "home_risk_target"),
        home_risk_mask=float(home_risk_mask),
        candidate_plans=plans,
        candidate_contract_id=candidate_result.contract_id,
        candidate_contract_sha256=candidate_result.contract_sha256,
    )


def positive_bcv2_plan_ids_for_action(
    state: RuleInput,
    candidate_result: CandidateRuntimeV2Result,
    teacher_action: PrimitiveAction,
) -> tuple[str, ...]:
    """Derive fail-closed candidate positives from one teacher action.

    A semantic candidate is positive whenever its *first* action is the
    observed non-PASS action.  The executor commits only that first step;
    matching a later step would assign credit to a plan that cannot explain
    the teacher decision at this frame.  ``FREE_ACTION`` is positive only when no semantic
    candidate represents that action.  A canonical PASS action maps only to
    the PASS sentinel.  Keeping this mapping in one checked helper prevents a
    real-data generator from accidentally labelling both a semantic plan and
    ``FREE_ACTION`` as positives, which would recreate the BC-v1 collapse
    failure mode.
    """

    if not isinstance(state, RuleInput):
        raise BCV2MaterializationError("rule_input_required")
    if not isinstance(candidate_result, CandidateRuntimeV2Result):
        raise BCV2MaterializationError("candidate_result_required")
    require_candidate_runtime_contract_v2(
        candidate_result.contract_id, candidate_result.contract_sha256
    )
    if not isinstance(teacher_action, PrimitiveAction):
        raise BCV2MaterializationError("invalid_teacher_action")
    if teacher_action not in state.observable_actions:
        raise BCV2MaterializationError("teacher_action_outside_observable_actions")

    entries = candidate_result.entries
    pass_matches = tuple(
        entry
        for entry in entries
        if entry.plan.plan_type is PlanType.PASS
        and entry.plan.actions == (PrimitiveAction.pass_turn(),)
    )
    if len(pass_matches) != 1:
        raise BCV2MaterializationError("pass_candidate_missing_or_duplicated")
    free_matches = tuple(
        entry for entry in entries if entry.plan.plan_type is PlanType.FREE_ACTION
    )
    if len(free_matches) != 1:
        raise BCV2MaterializationError("free_action_candidate_missing_or_duplicated")
    if teacher_action.is_pass:
        return (pass_matches[0].plan.plan_id,)

    semantic_matches = tuple(
        entry
        for entry in entries
        if entry.plan.plan_type not in (PlanType.PASS, PlanType.FREE_ACTION)
        and entry.plan.first_action == teacher_action
    )
    if semantic_matches:
        return tuple(entry.plan.plan_id for entry in semantic_matches)

    return (free_matches[0].plan.plan_id,)


def select_bcv2_materialized_frame(
    state: RuleInput,
    frame: BCV2MaterializedFrame,
    candidate_logits: Any,
    action_logits: Any,
) -> PlanSelection:
    """Decode one synthetic/offline model output through the checked frame.

    This is intentionally not a live policy adapter. It is useful for
    synthetic closed-loop diagnostics because it keeps candidate selection,
    action legality, and deterministic tie breaking at the same boundary that
    materialized the model input. The caller still owns any simulator or
    executor invocation.
    """

    if not isinstance(state, RuleInput) or not isinstance(frame, BCV2MaterializedFrame):
        raise BCV2MaterializationError("state_and_materialized_frame_required")
    if state.turn != frame.turn or state.player_id != frame.player_id:
        raise BCV2MaterializationError("selection_frame_observation_mismatch")
    if (state.height, state.width) != tuple(frame.feature_grid.shape[1:]):
        raise BCV2MaterializationError("selection_frame_board_shape_mismatch")
    require_candidate_runtime_contract_v2(
        frame.candidate_contract_id, frame.candidate_contract_sha256
    )
    candidate_scores = np.asarray(candidate_logits, dtype=np.float32)
    action_scores = np.asarray(action_logits, dtype=np.float32)
    count = len(frame.candidate_plans)
    if candidate_scores.shape != (count,):
        raise BCV2MaterializationError("candidate_logits_shape_mismatch")
    if action_scores.shape != (9, state.height, state.width):
        raise BCV2MaterializationError("action_logits_shape_mismatch")
    if not np.all(np.isfinite(candidate_scores)) or not np.all(np.isfinite(action_scores)):
        raise BCV2MaterializationError("non_finite_selection_logits")
    legal_candidate_indices = tuple(
        index
        for index, value in enumerate(frame.candidate_mask)
        if value == 1.0
    )
    if not legal_candidate_indices:
        raise BCV2MaterializationError("no_masked_candidates")
    selected_index = min(
        legal_candidate_indices,
        key=lambda index: (-float(candidate_scores[index]), frame.candidate_plans[index].plan_id),
    )
    candidate = frame.candidate_plans[selected_index]
    if candidate.plan_type is not PlanType.FREE_ACTION:
        return PlanSelection(candidate, state.turn, state.player_id)

    scored_actions: list[tuple[float, tuple[int, int, int, int, int], PrimitiveAction]] = []
    for action in sorted(state.observable_actions, key=PrimitiveAction.as_vector):
        if action.is_pass:
            score = float(action_scores[0, 0, 0])
            mask = float(frame.action_mask[0, 0, 0])
        else:
            action_class = _action_class(action)
            score = float(action_scores[action_class, action.row, action.col])
            mask = float(frame.action_mask[action_class, action.row, action.col])
        if mask != 1.0:
            raise BCV2MaterializationError("observable_action_missing_from_frame_mask")
        scored_actions.append((-score, action.as_vector(), action))
    if not scored_actions:
        raise BCV2MaterializationError("no_observable_actions")
    raw_action = min(scored_actions)[2]
    return PlanSelection(candidate, state.turn, state.player_id, raw_action)


def materialize_bcv2_sequence(
    observations: Sequence[RuleInput],
    candidate_runtime: CandidateRuntimeV2,
    *,
    map_rules: BCV2G1MapRules | None = None,
    teacher_actions: Sequence[PrimitiveAction | None] | None = None,
    positive_plan_ids: Sequence[Iterable[str]] | None = None,
    history_sources: Sequence[FeedbackSource] | None = None,
    loss_masks: Sequence[bool] | None = None,
) -> tuple[BCV2MaterializedFrame, ...]:
    """Build a causal sequence by advancing G1 and candidates in lockstep.

    The helper is still an offline/synthetic bridge: it accepts in-memory
    ``RuleInput`` values only. Teacher actions are explicit so a caller cannot
    accidentally infer previous-action history from a future label. For a
    training sequence, supply one teacher action per frame; when
    ``positive_plan_ids`` is omitted, the checked action-to-candidate mapping
    derives semantic positives and keeps ``FREE_ACTION`` negative whenever a
    semantic match exists. Explicit positive IDs remain available for audited
    multi-positive labels. For an inference diagnostic, leave the current
    action and loss masks unset but provide prior actions after turn zero.
    """

    values = tuple(observations)
    if not values:
        raise BCV2MaterializationError("empty_materialized_observations")
    if any(not isinstance(item, RuleInput) for item in values):
        raise BCV2MaterializationError("invalid_materialized_observation")
    if tuple(item.turn for item in values) != tuple(range(len(values))):
        raise BCV2MaterializationError("materialized_observation_turn_discontinuity")
    first = values[0]
    if any(
        item.player_id != first.player_id
        or item.height != first.height
        or item.width != first.width
        for item in values
    ):
        raise BCV2MaterializationError("materialized_observation_envelope_mismatch")
    if not isinstance(candidate_runtime, CandidateRuntimeV2):
        raise BCV2MaterializationError("candidate_runtime_required")

    length = len(values)

    def _aligned(
        sequence: Sequence[Any] | None,
        name: str,
        default: Sequence[Any],
    ) -> tuple[Any, ...]:
        result = tuple(default if sequence is None else sequence)
        if len(result) != length:
            raise BCV2MaterializationError(f"{name}_length_mismatch")
        return result

    actions = _aligned(teacher_actions, "teacher_actions", (None,) * length)
    sources = _aligned(
        history_sources,
        "history_sources",
        (FeedbackSource.TEACHER,) * length,
    )
    masks = _aligned(loss_masks, "loss_masks", (False,) * length)
    if positive_plan_ids is None:
        positives: tuple[Iterable[str] | None, ...] = (None,) * length
    else:
        positives = _aligned(
            positive_plan_ids,
            "positive_plan_ids",
            ((),) * length,
        )
    feature_state = BCV2G1FeatureState(map_rules=map_rules)
    frames: list[BCV2MaterializedFrame] = []
    for index, observation in enumerate(values):
        g1_frame = feature_state.advance(observation)
        candidates = candidate_runtime.evaluate(observation)
        previous = None if index == 0 else actions[index - 1]
        frames.append(
            materialize_bcv2_frame(
                observation,
                g1_frame,
                candidates,
                teacher_action=actions[index],
                teacher_previous_action=previous,
                positive_plan_ids=positives[index],
                history_source=sources[index],
                loss_mask=masks[index],
            )
        )
    return tuple(frames)


def collate_bcv2_materialized_sequences(
    sequences: Iterable[Sequence[BCV2MaterializedFrame]],
    *,
    pad_to_steps: int | None = None,
    pad_to_candidates: int | None = None,
) -> Any:
    """Collate contiguous materialized sequences into ``BCV2SequenceBatch``.

    The import is local to keep the model module independent of this boundary
    helper when it computes its own contract fingerprint.
    """

    values = [tuple(sequence) for sequence in sequences]
    if not values or any(not sequence for sequence in values):
        raise BCV2MaterializationError("empty_materialized_sequences")
    if any(any(not isinstance(frame, BCV2MaterializedFrame) for frame in sequence) for sequence in values):
        raise BCV2MaterializationError("invalid_materialized_frame")
    first = values[0][0]
    height, width = first.feature_grid.shape[1:]
    candidate_dim = first.candidate_features.shape[1]
    for sequence in values:
        if tuple(frame.turn for frame in sequence) != tuple(range(len(sequence))):
            raise BCV2MaterializationError("materialized_turn_discontinuity")
        sequence_player = sequence[0].player_id
        for turn, frame in enumerate(sequence):
            if frame.player_id != sequence_player:
                raise BCV2MaterializationError("materialized_sequence_player_changed")
            if (frame.feature_grid.shape[1], frame.feature_grid.shape[2]) != (height, width):
                raise BCV2MaterializationError("materialized_sequence_envelope_mismatch")
            if frame.step_mask != 1.0 or frame.episode_start != float(turn == 0):
                raise BCV2MaterializationError("materialized_sequence_mask_mismatch")
            if frame.candidate_features.shape[1] != candidate_dim:
                raise BCV2MaterializationError("candidate_feature_dimension_mismatch")
            if (
                frame.candidate_contract_id != first.candidate_contract_id
                or frame.candidate_contract_sha256 != first.candidate_contract_sha256
            ):
                raise BCV2MaterializationError("candidate_contract_mismatch")
    max_steps = max(len(sequence) for sequence in values)
    max_candidates = max(len(frame.candidate_plans) for sequence in values for frame in sequence)
    if pad_to_steps is not None:
        if type(pad_to_steps) is not int or pad_to_steps < max_steps:
            raise BCV2MaterializationError("invalid_pad_to_steps")
        max_steps = pad_to_steps
    if pad_to_candidates is not None:
        if type(pad_to_candidates) is not int or pad_to_candidates < max_candidates:
            raise BCV2MaterializationError("invalid_pad_to_candidates")
        max_candidates = pad_to_candidates
    batch_size = len(values)
    feature = np.zeros((batch_size, max_steps, BCV2_G1_FEATURE_CHANNELS, height, width), dtype=np.float32)
    position = np.zeros((batch_size, max_steps, 2, height, width), dtype=np.float32)
    global_features = np.zeros((batch_size, max_steps, BCV2_GLOBAL_FEATURE_DIM), dtype=np.float32)
    candidate_features = np.zeros((batch_size, max_steps, max_candidates, candidate_dim), dtype=np.float32)
    candidate_mask = np.zeros((batch_size, max_steps, max_candidates), dtype=np.float32)
    positive_mask = np.zeros_like(candidate_mask)
    action_mask = np.zeros((batch_size, max_steps, 9, height, width), dtype=np.float32)
    action_target = np.zeros_like(action_mask)
    previous = np.zeros((batch_size, max_steps, 11), dtype=np.float32)
    previous[:, :, 0] = 1.0
    history_source = np.zeros((batch_size, max_steps), dtype=np.float32)
    step_mask = np.zeros((batch_size, max_steps), dtype=np.float32)
    loss_mask = np.zeros_like(step_mask)
    episode_start = np.zeros_like(step_mask)
    value_target = np.zeros_like(step_mask)
    value_mask = np.zeros_like(step_mask)
    event_target = np.zeros((batch_size, max_steps, 3), dtype=np.float32)
    event_mask = np.zeros_like(event_target)
    home_risk_target = np.zeros_like(step_mask)
    home_risk_mask = np.zeros_like(step_mask)
    for batch_index, sequence in enumerate(values):
        for turn, frame in enumerate(sequence):
            count = len(frame.candidate_plans)
            feature[batch_index, turn] = frame.feature_grid
            position[batch_index, turn] = frame.position_grid
            global_features[batch_index, turn] = frame.global_features
            candidate_features[batch_index, turn, :count] = frame.candidate_features
            candidate_mask[batch_index, turn, :count] = frame.candidate_mask
            positive_mask[batch_index, turn, :count] = frame.positive_mask
            action_mask[batch_index, turn] = frame.action_mask
            action_target[batch_index, turn] = frame.action_target
            previous[batch_index, turn] = frame.teacher_previous_action
            history_source[batch_index, turn] = frame.history_source
            step_mask[batch_index, turn] = frame.step_mask
            loss_mask[batch_index, turn] = frame.loss_mask
            episode_start[batch_index, turn] = frame.episode_start
            value_target[batch_index, turn] = frame.value_target
            value_mask[batch_index, turn] = frame.value_mask
            event_target[batch_index, turn] = frame.event_target
            event_mask[batch_index, turn] = frame.event_mask
            home_risk_target[batch_index, turn] = frame.home_risk_target
            home_risk_mask[batch_index, turn] = frame.home_risk_mask
    from .bcv2_model import BCV2SequenceBatch

    return BCV2SequenceBatch(
        feature_grid=feature,
        position_grid=position,
        global_features=global_features,
        candidate_features=candidate_features,
        candidate_mask=candidate_mask,
        positive_mask=positive_mask,
        action_mask=action_mask,
        action_target=action_target,
        teacher_previous_action=previous,
        history_source=history_source,
        step_mask=step_mask,
        loss_mask=loss_mask,
        episode_start=episode_start,
        value_target=value_target,
        value_mask=value_mask,
        event_target=event_target,
        event_mask=event_mask,
        home_risk_target=home_risk_target,
        home_risk_mask=home_risk_mask,
    )


__all__ = [
    "BCV2_CANDIDATE_FEATURE_DIM",
    "BCV2_CANDIDATE_FEATURE_NAMES",
    "BCV2_CANDIDATE_FEATURE_SCALES",
    "BCV2_GLOBAL_ARMY_SCALE",
    "BCV2_GLOBAL_FEATURE_DIM",
    "BCV2_GLOBAL_FEATURE_NAMES",
    "BCV2_GLOBAL_TURN_SCALE",
    "BCV2_MATERIALIZATION_CONTRACT_SHA256",
    "BCV2_MATERIALIZATION_PROTOCOL",
    "BCV2_MATERIALIZATION_VERSION",
    "BCV2MaterializationError",
    "BCV2MaterializedFrame",
    "bcv2_materialization_contract",
    "collate_bcv2_materialized_sequences",
    "materialize_bcv2_frame",
    "materialize_bcv2_sequence",
    "positive_bcv2_plan_ids_for_action",
    "select_bcv2_materialized_frame",
]
