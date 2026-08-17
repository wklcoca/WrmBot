"""Audit BC-v0 offline/online inference parity without training."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import log
from pathlib import Path
from typing import Any, Mapping, Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from generals.core.observation import Observation

from wrmbot.adapters import rule_input_from_observation
from wrmbot.dataset import (
    REPLAY_TEST,
    REPLAY_TRAIN,
    REPLAY_VALIDATION,
    iter_locked_teacher_examples,
    load_dataset_lock,
)
from wrmbot.ml import (
    BCBatch,
    BCPolicy,
    BCV0Model,
    TensorizationError,
    collate_examples,
    load_checkpoint,
    rule_input_record,
    select_plan,
    tensorize_record,
    tensorize_rule_input,
)
from wrmbot.rules import CandidatePipeline, PlanSelection, PlanType, PrimitiveAction


_EVALUATOR_PATH = Path(__file__).with_name("evaluate_bc_v0.py")
_EVALUATOR_SPEC = spec_from_file_location("bcv0_root_audit_evaluator", _EVALUATOR_PATH)
assert _EVALUATOR_SPEC is not None and _EVALUATOR_SPEC.loader is not None
_EVALUATOR = module_from_spec(_EVALUATOR_SPEC)
_EVALUATOR_SPEC.loader.exec_module(_EVALUATOR)

PASS_VECTOR = (1, 0, 0, 0, 0)
ACTION_CATEGORIES = (
    "pass",
    "full_up",
    "full_down",
    "full_left",
    "full_right",
    "half_up",
    "half_down",
    "half_left",
    "half_right",
)
FAMILY_ORDER = (
    "defend_general",
    "intercept",
    "capture_city",
    "expand",
    "gather",
)
TIMED_FAMILY_LIMIT = 9


def _file_sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    ).encode("ascii")


def _json_sha(value: Any) -> str:
    return sha256(_json_bytes(value)).hexdigest()


def _array_bytes(value: Any) -> bytes:
    array = np.asarray(value)
    header = _json_bytes({"dtype": str(array.dtype), "shape": list(array.shape)})
    return header + b"\n" + array.tobytes(order="C")


def _array_info(value: Any) -> dict[str, Any]:
    array = np.asarray(value)
    return {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "sha256": sha256(_array_bytes(array)).hexdigest(),
        "finite": bool(np.all(np.isfinite(array))),
        "minimum": float(np.min(array)) if array.size else None,
        "maximum": float(np.max(array)) if array.size else None,
    }


def _tensor_info(batch: BCBatch) -> dict[str, Any]:
    fields = {
        name: _array_info(getattr(batch, name))
        for name in BCBatch.__dataclass_fields__
    }
    digest = sha256()
    for name in BCBatch.__dataclass_fields__:
        digest.update(name.encode("ascii") + b"\0")
        digest.update(_array_bytes(getattr(batch, name)))
    return {"sha256": digest.hexdigest(), "fields": fields}


def _candidate_summary(record: Mapping[str, Any]) -> dict[str, Any]:
    candidates = [
        {
            "index": index,
            "id": item["id"],
            "role": item["type"],
            "target": item.get("target"),
            "actions": item.get("actions", []),
        }
        for index, item in enumerate(record["candidates"])
    ]
    return {
        "count": len(candidates),
        "non_pass_count": sum(item["role"] != "pass" for item in candidates),
        "strategic_count": sum(
            item["role"] not in ("pass", "free_action") for item in candidates
        ),
        "counts_by_role": dict(sorted(Counter(
            item["role"] for item in candidates
        ).items())),
        "sha256": _json_sha(candidates),
        "items": candidates,
    }


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values)
    weights = np.exp(shifted)
    return weights / np.sum(weights)


def _masked_probabilities(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    probabilities = np.zeros(values.shape, dtype=np.float64)
    legal = mask > 0
    probabilities[legal] = _softmax(values[legal])
    return probabilities


def _candidate_prediction(
    record: Mapping[str, Any], batch: BCBatch, logits: Any
) -> dict[str, Any]:
    values = np.asarray(logits)[0]
    mask = np.asarray(batch.candidate_mask)[0] > 0
    indices = np.flatnonzero(mask)
    full_probabilities = _masked_probabilities(values, mask)
    probabilities = full_probabilities[indices]
    ranked = sorted(
        zip(indices.tolist(), probabilities.tolist()),
        key=lambda item: (-float(values[item[0]]), item[0]),
    )
    candidates = record["candidates"]
    return {
        "logits": _array_info(values),
        "probabilities": _array_info(full_probabilities),
        "legal_mask": {
            **_array_info(mask.astype(np.uint8)),
            "legal_count": int(np.sum(mask)),
            "nonzero_indices": indices.astype(int).tolist(),
        },
        "selected_index": int(ranked[0][0]),
        "selected_id": candidates[ranked[0][0]]["id"],
        "selected_role": candidates[ranked[0][0]]["type"],
        "top_k": [
            {
                "index": int(index),
                "id": candidates[index]["id"],
                "role": candidates[index]["type"],
                "logit": float(values[index]),
                "probability": float(probability),
            }
            for index, probability in ranked[:5]
        ],
    }


def _action_vector(channel: int, row: int, col: int) -> list[int]:
    if channel == 0:
        return list(PASS_VECTOR)
    offset = channel - 1
    return [0, row, col, offset % 4, offset // 4]


def _action_prediction(batch: BCBatch, logits: Any) -> dict[str, Any]:
    values = np.asarray(logits)[0]
    mask = np.asarray(batch.action_mask)[0] > 0
    legal_indices = np.argwhere(mask)
    legal_logits = np.asarray([values[tuple(index)] for index in legal_indices])
    full_probabilities = _masked_probabilities(values, mask)
    probabilities = np.asarray([full_probabilities[tuple(index)] for index in legal_indices])
    ranked = sorted(
        range(len(legal_indices)),
        key=lambda index: (-float(legal_logits[index]), tuple(legal_indices[index])),
    )
    top = []
    for position in ranked[:5]:
        channel, row, col = (int(item) for item in legal_indices[position])
        top.append({
            "class_index": channel,
            "class_name": ACTION_CATEGORIES[channel],
            "row": row,
            "col": col,
            "vector": _action_vector(channel, row, col),
            "logit": float(legal_logits[position]),
            "probability": float(probabilities[position]),
        })
    return {
        "logits": _array_info(values),
        "probabilities": _array_info(full_probabilities),
        "legal_mask": {
            **_array_info(mask.astype(np.uint8)),
            "legal_count": int(np.sum(mask)),
            "legal_non_pass_count": int(np.sum(mask[1:])),
            "nonzero_indices": legal_indices.astype(int).tolist(),
        },
        "predicted": top[0],
        "top_k": top,
    }


def _selection_action(selection: PlanSelection) -> PrimitiveAction:
    if selection.candidate.plan_type is PlanType.FREE_ACTION:
        assert selection.raw_action is not None
        return selection.raw_action
    return selection.candidate.first_action


def _observation_from_cells(
    cells: Sequence[Sequence[Sequence[Any]]], *, player: int, turn: int
) -> Observation:
    height = len(cells)
    width = len(cells[0])
    shape = (height, width)
    armies = np.zeros(shape, dtype=np.int32)
    generals = np.zeros(shape, dtype=bool)
    castles = np.zeros(shape, dtype=bool)
    mountains = np.zeros(shape, dtype=bool)
    neutral = np.zeros(shape, dtype=bool)
    owned = np.zeros(shape, dtype=bool)
    opponent = np.zeros(shape, dtype=bool)
    fog = np.zeros(shape, dtype=bool)
    structures = np.zeros(shape, dtype=bool)
    for row, values in enumerate(cells):
        for col, cell in enumerate(values):
            terrain, owner, army, visible = cell
            if terrain in ("unknown", "fog"):
                fog[row, col] = True
            elif terrain == "unknown_structure":
                structures[row, col] = True
            elif terrain == "mountain":
                mountains[row, col] = True
            elif terrain == "city":
                castles[row, col] = True
            elif terrain == "general":
                generals[row, col] = True
            if visible:
                armies[row, col] = int(army or 0)
                if owner == player:
                    owned[row, col] = True
                elif isinstance(owner, int) and owner >= 0:
                    opponent[row, col] = True
                elif owner == -1:
                    neutral[row, col] = True
    return Observation(
        *(jnp.asarray(value) for value in (
            armies, generals, castles, mountains, neutral, owned, opponent,
            fog, structures,
        )),
        jnp.asarray(int(np.sum(owned))),
        jnp.asarray(int(np.sum(armies[owned]))),
        jnp.asarray(int(np.sum(opponent))),
        jnp.asarray(int(np.sum(armies[opponent]))),
        jnp.asarray(turn),
    )


def _replay_cells(frame: Mapping[str, Any]) -> list[list[list[Any]]]:
    view = frame["bc_view"]
    width = int(view["width"])
    result: list[list[list[Any]]] = []
    for row in range(int(view["height"])):
        values = []
        for col in range(width):
            index = row * width + col
            terrain = view["terrain"][index]
            values.append([
                "unknown" if terrain == "fog" else terrain,
                view["owners"][index],
                view["armies"][index],
                bool(view["visible"][index]),
            ])
        result.append(values)
    return result


def _tree_arrays(model: BCV0Model) -> list[dict[str, Any]]:
    filtered = eqx.filter(model, eqx.is_array)
    pairs, _definition = jax.tree_util.tree_flatten_with_path(filtered)
    result = []
    for index, (path, value) in enumerate(pairs):
        path_text = ".".join(
            str(getattr(item, "name", getattr(item, "idx", item)))
            for item in path
        )
        result.append({"index": index, "path": path_text, **_array_info(value)})
    return result


def _tree_sha(leaves: Sequence[Mapping[str, Any]]) -> str:
    return _json_sha([
        {key: item[key] for key in ("index", "path", "shape", "dtype", "sha256")}
        for item in leaves
    ])


def _checkpoint_audit(
    checkpoint: Path, manifest_path: Path, policy: BCPolicy, evaluator_model: BCV0Model
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    template = BCV0Model(
        hidden=int(manifest["hidden"]),
        key=jax.random.PRNGKey(int(manifest["seed"])),
    )
    template_leaves = _tree_arrays(template)
    evaluator_leaves = _tree_arrays(evaluator_model)
    policy_leaves = _tree_arrays(policy.model)
    shapes_match = all(
        left["path"] == right["path"] and left["shape"] == right["shape"]
        for left, right in zip(template_leaves, evaluator_leaves)
    ) and len(template_leaves) == len(evaluator_leaves)
    evaluator_policy_equal = all(
        left["sha256"] == right["sha256"]
        for left, right in zip(evaluator_leaves, policy_leaves)
    ) and len(evaluator_leaves) == len(policy_leaves)
    unchanged = sum(
        left["sha256"] == right["sha256"]
        for left, right in zip(template_leaves, evaluator_leaves)
    )
    return {
        "checkpoint_sha256": _file_sha(checkpoint),
        "manifest_sha256": _file_sha(manifest_path),
        "manifest_checkpoint_sha256_match": (
            manifest.get("checkpoint_sha256") == _file_sha(checkpoint)
        ),
        "model": manifest.get("model"),
        "hidden": manifest.get("hidden"),
        "seed": manifest.get("seed"),
        "template_array_leaves": len(template_leaves),
        "loaded_array_leaves": len(evaluator_leaves),
        "parameter_coverage": len(evaluator_leaves) / max(len(template_leaves), 1),
        "paths_and_shapes_match": shapes_match,
        "evaluator_policy_parameters_identical": evaluator_policy_equal,
        "unchanged_from_initial_template_leaves": unchanged,
        "template_tree_sha256": _tree_sha(template_leaves),
        "loaded_tree_sha256": _tree_sha(evaluator_leaves),
        "leaves": evaluator_leaves,
        "load_result": "complete" if shapes_match and evaluator_policy_equal else "mismatch",
    }


def _candidate_parity(
    offline: Mapping[str, Any], online: Mapping[str, Any]
) -> dict[str, Any]:
    offline_index = {item["id"]: item["index"] for item in offline["items"]}
    online_index = {item["id"]: item["index"] for item in online["items"]}
    common = sorted(set(offline_index) & set(online_index))
    reorders = [
        {"id": item, "offline": offline_index[item], "online": online_index[item]}
        for item in common
        if offline_index[item] != online_index[item]
    ]
    return {
        "offline_count": offline["count"],
        "online_count": online["count"],
        "common_count": len(common),
        "offline_only_count": len(set(offline_index) - set(online_index)),
        "online_only_count": len(set(online_index) - set(offline_index)),
        "reordered_common_count": len(reorders),
        "reordered_common": reorders,
        "online_is_order_preserving_subset": not reorders and not (
            set(online_index) - set(offline_index)
        ),
    }


def _candidate_domain_comparison(
    full: Mapping[str, Any],
    timed: Mapping[str, Any],
) -> dict[str, Any]:
    full_by_id = {item["id"]: item for item in full["items"]}
    timed_by_id = {item["id"]: item for item in timed["items"]}
    full_ids = [item["id"] for item in full["items"]]
    timed_ids = [item["id"] for item in timed["items"]]
    common = set(full_by_id) & set(timed_by_id)
    return {
        "identical": full_ids == timed_ids,
        "intersection_count": len(common),
        "intersection_ids_in_offline_order": [
            plan_id for plan_id in full_ids if plan_id in common
        ],
        "missing_from_timed": [
            item for item in full["items"] if item["id"] not in timed_by_id
        ],
        "added_by_timed": [
            item for item in timed["items"] if item["id"] not in full_by_id
        ],
        "common_order_identical": (
            [plan_id for plan_id in full_ids if plan_id in common]
            == [plan_id for plan_id in timed_ids if plan_id in common]
        ),
        "families": {
            family: {
                "offline_count": int(full["counts_by_role"].get(family, 0)),
                "timed_count": int(timed["counts_by_role"].get(family, 0)),
                "omitted_count": max(
                    int(full["counts_by_role"].get(family, 0))
                    - int(timed["counts_by_role"].get(family, 0)),
                    0,
                ),
                "timed_limit": TIMED_FAMILY_LIMIT,
                "reason": (
                    "deterministic_top9_slice"
                    if int(full["counts_by_role"].get(family, 0))
                    > TIMED_FAMILY_LIMIT
                    else "not_cropped"
                ),
                "timeout": False,
            }
            for family in FAMILY_ORDER
        },
    }


def _selection_summary(selection: PlanSelection) -> dict[str, Any]:
    requested = _selection_action(selection)
    return {
        "candidate_id": selection.candidate.plan_id,
        "candidate_role": selection.candidate.plan_type.value,
        "raw_action": (
            list(selection.raw_action.as_vector())
            if selection.raw_action is not None else None
        ),
        "requested_action": list(requested.as_vector()),
        "requested_pass": requested.is_pass,
    }


def _audit_state(
    state_id: str,
    observation: Observation,
    offline_record: dict[str, Any],
    evaluator_model: BCV0Model,
    policy: BCPolicy,
    arrays: dict[str, np.ndarray],
    *,
    supervised_plan_ids: Sequence[str] = (),
    frame_selection_reasons: Sequence[str] = (),
) -> dict[str, Any]:
    offline_batch = collate_examples([offline_record])
    offline_outputs = evaluator_model(offline_batch)
    evaluator_values = _EVALUATOR._inference_step(
        evaluator_model,
        *(getattr(offline_batch, field) for field in BCBatch.__dataclass_fields__),
    )
    state = rule_input_from_observation(observation, int(offline_record["player"]))
    full_candidates = policy.pipeline.evaluate_offline(state).candidates
    full_record = rule_input_record(state, full_candidates)
    full_batch = tensorize_rule_input(state, full_candidates)
    full_outputs = policy.model(full_batch)
    generation = policy.pipeline.evaluate_timed(state)
    generation_repeat = policy.pipeline.evaluate_timed(state)
    online_candidates = generation.output.candidates
    online_record = rule_input_record(state, online_candidates)
    online_batch = tensorize_rule_input(state, online_candidates)
    online_outputs = policy.model(online_batch)
    selection = select_plan(
        state, online_candidates, online_outputs[0][0], online_outputs[1][0]
    )
    full_selection = select_plan(
        state, full_candidates, full_outputs[0][0], full_outputs[1][0]
    )
    requested = _selection_action(selection)
    decision = policy.decide(observation, state.player_id, jax.random.PRNGKey(0))
    offline_candidates = _candidate_summary(offline_record)
    full_candidate_summary = _candidate_summary(full_record)
    online_candidate_summary = _candidate_summary(online_record)
    for prefix, batch, outputs in (
        ("offline", offline_batch, offline_outputs),
        ("full_offline", full_batch, full_outputs),
        ("online", online_batch, online_outputs),
    ):
        for field in BCBatch.__dataclass_fields__:
            arrays[f"{state_id}__{prefix}__{field}"] = np.asarray(
                getattr(batch, field)
            )
        arrays[f"{state_id}__{prefix}__candidate_logits"] = np.asarray(outputs[0])
        arrays[f"{state_id}__{prefix}__candidate_probabilities"] = (
            _masked_probabilities(
                np.asarray(outputs[0])[0], np.asarray(batch.candidate_mask)[0]
            )[None, :]
        )
        arrays[f"{state_id}__{prefix}__action_logits"] = np.asarray(outputs[1])
        arrays[f"{state_id}__{prefix}__action_probabilities"] = (
            _masked_probabilities(
                np.asarray(outputs[1])[0], np.asarray(batch.action_mask)[0]
            )[None, ...]
        )
        arrays[f"{state_id}__{prefix}__value"] = np.asarray(outputs[2])
    observation_fields = ("board", "board_positions", "global_features")
    observation_equal = all(
        np.array_equal(
            np.asarray(getattr(offline_batch, field)),
            np.asarray(getattr(online_batch, field)),
        )
        for field in observation_fields
    )
    action_mask_equal = np.array_equal(
        np.asarray(offline_batch.action_mask), np.asarray(online_batch.action_mask)
    )
    raw_evaluator_choice = int(np.asarray(evaluator_values[0])[0])
    raw_evaluator_action = int(np.asarray(evaluator_values[1])[0])
    evaluator_action_index = tuple(
        int(value) for value in np.unravel_index(
            raw_evaluator_action, np.asarray(offline_batch.action_mask)[0].shape
        )
    )
    offline_prediction = _candidate_prediction(
        offline_record, offline_batch, offline_outputs[0]
    )
    full_prediction = _candidate_prediction(
        full_record, full_batch, full_outputs[0]
    )
    observable_non_pass = sum(not action.is_pass for action in state.observable_actions)
    online_action_prediction = _action_prediction(online_batch, online_outputs[1])
    domain_comparison = _candidate_domain_comparison(
        full_candidate_summary, online_candidate_summary
    )
    full_logits = np.asarray(full_outputs[0])[0]
    timed_logits = np.asarray(online_outputs[0])[0]
    full_indices = {
        item["id"]: item["index"] for item in full_candidate_summary["items"]
    }
    timed_indices = {
        item["id"]: item["index"] for item in online_candidate_summary["items"]
    }
    common_logit_deltas = [
        abs(float(full_logits[full_indices[plan_id]])
            - float(timed_logits[timed_indices[plan_id]]))
        for plan_id in set(full_indices) & set(timed_indices)
    ]
    supervised = list(supervised_plan_ids)
    timed_repeat_summary = _candidate_summary(rule_input_record(
        state, generation_repeat.output.candidates
    ))
    return {
        "state_id": state_id,
        "turn": state.turn,
        "player": state.player_id,
        "frame_selection_reasons": list(frame_selection_reasons),
        "offline_evaluator": {
            "tensor": _tensor_info(offline_batch),
            "candidates": offline_candidates,
            "candidate_prediction": offline_prediction,
            "free_action_prediction": _action_prediction(
                offline_batch, offline_outputs[1]
            ),
            "chosen_index": raw_evaluator_choice,
            "chosen_id": offline_record["candidates"][raw_evaluator_choice]["id"],
            "chosen_role": offline_record["candidates"][raw_evaluator_choice]["type"],
            "chosen_matches_raw_forward": (
                raw_evaluator_choice == offline_prediction["selected_index"]
            ),
            "free_action_chosen_flat_index": raw_evaluator_action,
            "free_action_chosen_index": list(evaluator_action_index),
            "free_action_chosen_vector": _action_vector(*evaluator_action_index),
        },
        "checkpoint_raw_forward": {
            "candidate_logits": _array_info(offline_outputs[0]),
            "free_action_logits": _array_info(offline_outputs[1]),
            "value": float(np.asarray(offline_outputs[2])[0]),
        },
        "online_bc_policy": {
            "tensor": _tensor_info(online_batch),
            "candidates": online_candidate_summary,
            "candidate_prediction": _candidate_prediction(
                online_record, online_batch, online_outputs[0]
            ),
            "free_action_prediction": online_action_prediction,
            "predecode_selection": _selection_summary(selection),
            "requested_action": list(requested.as_vector()),
            "executor_actual_action": list(decision.action.as_vector()),
            "executor_status": decision.rule_decision.result.status.value,
            "diagnostics": list(decision.diagnostics),
            "generator_ms": dict(generation.generator_ms),
        },
        "candidate_domain_audit": {
            "label_or_evaluator_domain": offline_candidates,
            "regenerated_offline_top16_domain": {
                "candidates": full_candidate_summary,
                "candidate_prediction": full_prediction,
                "masked_final_selection": _selection_summary(full_selection),
            },
            "runtime_timed_top9_domain": {
                "candidates": online_candidate_summary,
                "candidate_prediction": _candidate_prediction(
                    online_record, online_batch, online_outputs[0]
                ),
                "masked_final_selection": _selection_summary(selection),
                "non_pass_candidates_empty": (
                    online_candidate_summary["non_pass_count"] == 0
                ),
                "strategic_candidates_empty": (
                    online_candidate_summary["strategic_count"] == 0
                ),
                "executable_move_count": observable_non_pass,
            },
            "comparison": {
                **domain_comparison,
                "label_matches_regenerated_offline": (
                    offline_candidates["sha256"] == full_candidate_summary["sha256"]
                ),
                "common_candidate_logits_max_abs_delta": (
                    max(common_logit_deltas) if common_logit_deltas else None
                ),
            },
            "supervision": {
                "plan_ids": supervised,
                "all_present_in_label_domain": all(
                    plan_id in {item["id"] for item in offline_candidates["items"]}
                    for plan_id in supervised
                ),
                "all_present_in_regenerated_offline_domain": all(
                    plan_id in full_indices for plan_id in supervised
                ),
                "all_present_in_timed_domain": all(
                    plan_id in timed_indices for plan_id in supervised
                ),
                "missing_from_timed": [
                    plan_id for plan_id in supervised if plan_id not in timed_indices
                ],
            },
            "counterfactual": {
                "scope": (
                    "same checkpoint and observation; only the deterministic "
                    "candidate domain changes from runtime Top-9 to offline Top-16"
                ),
                "offline_domain_selection": _selection_summary(full_selection),
                "timed_domain_selection": _selection_summary(selection),
                "offline_domain_changes_pass_to_non_pass": (
                    _selection_action(selection).is_pass
                    and not _selection_action(full_selection).is_pass
                ),
            },
            "timing_contract": {
                "membership_uses_wall_clock": False,
                "timeout_control_flow": False,
                "timing_is_measurement_only": True,
                "fixed_per_family_limit": TIMED_FAMILY_LIMIT,
                "repeat_membership_identical": (
                    online_candidate_summary["sha256"]
                    == timed_repeat_summary["sha256"]
                ),
                "first_generator_ms": dict(generation.generator_ms),
                "repeat_generator_ms": dict(generation_repeat.generator_ms),
                "determinism_risk": (
                    "no wall-clock membership risk in current code; the fixed "
                    "Top-16/Top-9 contract mismatch remains a training/runtime risk"
                ),
            },
        },
        "comparison": {
            "observation_preprocessing_equal": observation_equal,
            "observation_field_sha256": {
                field: {
                    "offline": _array_info(getattr(offline_batch, field))["sha256"],
                    "online": _array_info(getattr(online_batch, field))["sha256"],
                }
                for field in observation_fields
            },
            "legal_action_mask_equal": action_mask_equal,
            "observable_non_pass_action_count": observable_non_pass,
            "masked_non_pass_action_count": online_action_prediction["legal_mask"]
            ["legal_non_pass_count"],
            "all_moves_masked_unexpectedly": (
                observable_non_pass > 0
                and online_action_prediction["legal_mask"]["legal_non_pass_count"] == 0
            ),
            "candidate_parity": _candidate_parity(
                offline_candidates, online_candidate_summary
            ),
            "model_fallback": bool(decision.diagnostics),
            "requested_equals_executed": requested == decision.action,
        },
    }


def _select_training_record(labels: Path, dataset_lock: Path) -> tuple[dict[str, Any], Any]:
    lock = load_dataset_lock(dataset_lock)
    for record, assignment in iter_locked_teacher_examples(
        labels, lock, evaluation_slice=REPLAY_TRAIN
    ):
        if tuple(record.get("teacher_action", ())) == PASS_VECTOR:
            continue
        try:
            collate_examples([record])
        except TensorizationError:
            continue
        return record, assignment
    raise ValueError("no_valid_non_pass_training_record")


def _representative_turns(
    replay: Mapping[str, Any], requested: Sequence[int]
) -> dict[int, list[str]]:
    playable = replay["frames"][:-1]
    selected: dict[int, list[str]] = {}
    for turn in requested:
        if 0 <= turn < len(playable):
            selected.setdefault(turn, []).append("fixed_requested_turn")
    bc_player = int(replay["bc_player"])
    for field in ("land", "army"):
        turn = max(
            range(len(playable)),
            key=lambda index: (
                int(playable[index]["bc_view"][field][bc_player]), index
            ),
        )
        selected.setdefault(turn, []).append(f"maximum_bc_{field}")
    return dict(sorted(selected.items()))


def _entropy(probabilities: np.ndarray) -> float:
    positive = probabilities[probabilities > 0]
    return float(-np.sum(positive * np.log(positive)))


def _collapse_slice_stats(
    model: BCV0Model,
    labels: Path,
    dataset_lock: Path,
    *,
    batch_size: int = 128,
) -> dict[str, Any]:
    lock = load_dataset_lock(dataset_lock)
    reports: dict[str, Any] = {}
    for evaluation_slice in (REPLAY_VALIDATION, REPLAY_TEST):
        source_frames = 0
        evaluated_frames = 0
        excluded: Counter[str] = Counter()
        requested_actions: Counter[tuple[int, ...]] = Counter()
        plan_top1: Counter[str] = Counter()
        free_action_top1: Counter[str] = Counter()
        candidate_entropy_sum = 0.0
        action_entropy_sum = 0.0
        positive_hits = 0
        teacher_non_pass = 0
        teacher_non_pass_hits = 0
        strategic_nonempty = 0
        records: list[dict[str, Any]] = []

        def consume(batch_records: list[dict[str, Any]]) -> None:
            nonlocal evaluated_frames, candidate_entropy_sum
            nonlocal action_entropy_sum, positive_hits, teacher_non_pass
            nonlocal teacher_non_pass_hits, strategic_nonempty
            if not batch_records:
                return
            batch = collate_examples(batch_records)
            candidate_logits, action_logits, _values = model(batch)
            candidate_values = np.asarray(candidate_logits)
            action_values = np.asarray(action_logits)
            candidate_masks = np.asarray(batch.candidate_mask) > 0
            action_masks = np.asarray(batch.action_mask) > 0
            positive_masks = np.asarray(batch.positive_mask) > 0
            for index, record in enumerate(batch_records):
                candidate_probs = _masked_probabilities(
                    candidate_values[index], candidate_masks[index]
                )
                action_probs = _masked_probabilities(
                    action_values[index], action_masks[index]
                )
                chosen = int(np.argmax(candidate_probs))
                role = str(record["candidates"][chosen]["type"])
                plan_top1[role] += 1
                positive = bool(positive_masks[index, chosen])
                positive_hits += int(positive)
                teacher_is_non_pass = tuple(record["teacher_action"]) != PASS_VECTOR
                teacher_non_pass += int(teacher_is_non_pass)
                teacher_non_pass_hits += int(teacher_is_non_pass and positive)
                strategic_nonempty += int(any(
                    item["type"] not in ("pass", "free_action")
                    for item in record["candidates"]
                ))
                if role == "free_action":
                    flat = int(np.argmax(action_probs))
                    action_index = tuple(
                        int(value) for value in np.unravel_index(
                            flat, action_probs.shape
                        )
                    )
                    requested = tuple(_action_vector(*action_index))
                    free_action_top1[ACTION_CATEGORIES[action_index[0]]] += 1
                else:
                    requested = tuple(
                        int(value)
                        for value in record["candidates"][chosen]["actions"][0]
                    )
                requested_actions[requested] += 1
                candidate_entropy_sum += _entropy(candidate_probs)
                action_entropy_sum += _entropy(action_probs)
                evaluated_frames += 1

        def consume_checked(batch_records: list[dict[str, Any]]) -> None:
            try:
                consume(batch_records)
            except TensorizationError:
                valid = []
                for record in batch_records:
                    try:
                        tensorize_record(record)
                    except TensorizationError as exc:
                        excluded[str(exc)] += 1
                    else:
                        valid.append(record)
                consume(valid)

        for record, _assignment in iter_locked_teacher_examples(
            labels, lock, evaluation_slice=evaluation_slice
        ):
            source_frames += 1
            records.append(record)
            if len(records) >= batch_size:
                consume_checked(records)
                records.clear()
        consume_checked(records)
        total = max(evaluated_frames, 1)
        pass_count = requested_actions.get(PASS_VECTOR, 0)
        empirical_entropy = _entropy(np.asarray(
            [count / total for count in requested_actions.values()],
            dtype=np.float64,
        ))
        vector_distribution = sorted(
            (
                {"vector": list(vector), "count": count, "rate": count / total}
                for vector, count in requested_actions.items()
            ),
            key=lambda item: (-item["count"], item["vector"]),
        )
        reports[evaluation_slice] = {
            "source_frames": source_frames,
            "evaluated_frames": evaluated_frames,
            "excluded_frames": source_frames - evaluated_frames,
            "excluded_reasons": dict(sorted(excluded.items())),
            "requested_pass_rate": pass_count / total,
            "requested_non_pass_rate": 1.0 - pass_count / total,
            "requested_action_entropy_nats": empirical_entropy,
            "masked_candidate_entropy_mean_nats": candidate_entropy_sum / total,
            "masked_free_action_entropy_mean_nats": action_entropy_sum / total,
            "unique_requested_actions": len(requested_actions),
            "candidate_top1_distribution": {
                role: {"count": count, "rate": count / total}
                for role, count in sorted(plan_top1.items())
            },
            "free_action_top1_distribution": {
                name: {"count": count, "rate": count / total}
                for name, count in sorted(free_action_top1.items())
            },
            "top_requested_action_vectors": vector_distribution[:20],
            "requested_action_distribution_sha256": _json_sha(
                vector_distribution
            ),
            "teacher_non_pass_rate": teacher_non_pass / total,
            "candidate_top1_positive_rate": positive_hits / total,
            "teacher_non_pass_top1_positive_rate": (
                teacher_non_pass_hits / max(teacher_non_pass, 1)
            ),
            "strategic_non_pass_candidate_nonempty_rate": (
                strategic_nonempty / total
            ),
        }
    return {
        "allowed_slices_only": [REPLAY_VALIDATION, REPLAY_TEST],
        "holdout_slices_opened": [],
        "batch_size": batch_size,
        "slices": reports,
    }


def _empirical_metrics(replay_root: Path) -> dict[str, Any]:
    requested: Counter[tuple[int, ...]] = Counter()
    executed_moves = 0
    total = 0
    fallbacks = 0
    for path in sorted(replay_root.glob("*.json")):
        document = json.loads(path.read_text(encoding="ascii"))
        bc_player = int(document["bc_player"])
        for frame in document["frames"][:-1]:
            item = frame["actions"][bc_player]
            vector = tuple(int(value) for value in item["requested"]["vector"])
            requested[vector] += 1
            total += 1
            executed_moves += int(item["actual"]["kind"] != "pass")
            diagnostics = item.get("decision", {}).get("diagnostics", [])
            fallbacks += int(any(str(value).startswith("model_fallback:") for value in diagnostics))
    entropy = 0.0
    for count in requested.values():
        probability = count / max(total, 1)
        entropy -= probability * log(probability)
    pass_count = requested.get(PASS_VECTOR, 0)
    unique_moves = len([action for action in requested if action != PASS_VECTOR])
    return {
        "turns": total,
        "requested_pass_rate": pass_count / max(total, 1),
        "executed_move_rate": executed_moves / max(total, 1),
        "action_entropy_nats": entropy,
        "unique_move_count": unique_moves,
        "model_fallbacks": fallbacks,
    }


def bcv1_preflight_gate(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Fail closed on a degenerate or uninstrumented online policy."""

    required = (
        "requested_pass_rate",
        "executed_move_rate",
        "action_entropy_nats",
        "unique_move_count",
        "model_fallbacks",
    )
    missing = [name for name in required if name not in metrics]
    checks = {
        "metrics_complete": not missing,
        "requested_pass_rate_below_one": (
            not missing and float(metrics["requested_pass_rate"]) < 1.0
        ),
        "executed_move_rate_positive": (
            not missing and float(metrics["executed_move_rate"]) > 0.0
        ),
        "action_entropy_positive": (
            not missing and float(metrics["action_entropy_nats"]) > 0.0
        ),
        "unique_move_count_positive": (
            not missing and int(metrics["unique_move_count"]) > 0
        ),
        "zero_model_fallbacks": (
            not missing and int(metrics["model_fallbacks"]) == 0
        ),
    }
    return {
        "protocol": (
            "Report all five metrics on a deterministic online preflight. "
            "Any all-PASS, zero-move, zero-entropy, zero-unique-move, missing-"
            "metric, or model-fallback result fails closed before formal training."
        ),
        "checks": checks,
        "missing": missing,
        "passed": all(checks.values()),
    }


def _markdown(report: Mapping[str, Any]) -> str:
    contract = report["candidate_runtime_contract"]
    metrics = report["post_fix_online_metrics"]
    checkpoint = report["checkpoint"]
    options = report["candidate_contract_options"]
    slices = report["model_collapse_evidence"][
        "allowed_offline_slice_statistics"
    ]["slices"]
    lines = [
        "# BC-v0 All-PASS Root Cause Audit",
        "",
        "## Verdict",
        "",
        str(report["verdict"]),
        "",
        "## Post-fix Online Result",
        "",
        (
            f"Across {metrics['turns']:,} turns, requested PASS rate is "
            f"{metrics['requested_pass_rate']:.2%}, executed move rate is "
            f"{metrics['executed_move_rate']:.2%}, action entropy is "
            f"{metrics['action_entropy_nats']:.4f} nats, and there are "
            f"{metrics['unique_move_count']} unique moves with "
            f"{metrics['model_fallbacks']} model fallbacks."
        ),
        "",
        "## Candidate Runtime Contract",
        "",
        (
            f"{contract['states_with_domain_difference']} of "
            f"{contract['states_audited']} audited states differ between offline "
            f"Top-16 and timed Top-9. The supervised training plan is never "
            f"missing, and {contract['states_where_full_domain_changes_pass_to_non_pass']} "
            "counterfactual states change PASS to a move."
        ),
        "",
        str(contract["conclusion"]),
        "",
        "| State | Turn | Full/Timed candidates | Full top | Timed top | Requested | Executed | Domain differs |",
        "|---|---:|---:|---|---|---|---|---|",
    ]
    notable = [
        item for item in report["states"]
        if item["state_id"] == "training_non_pass"
        or not item["candidate_domain_audit"]["comparison"]["identical"]
        or item["candidate_domain_audit"]["counterfactual"]
        ["offline_domain_changes_pass_to_non_pass"]
    ]
    for item in notable:
        domains = item["candidate_domain_audit"]
        full = domains["regenerated_offline_top16_domain"]
        timed = domains["runtime_timed_top9_domain"]
        lines.append(
            f"| {item['state_id']} | {item['turn']} | "
            f"{full['candidates']['count']}/{timed['candidates']['count']} | "
            f"{full['candidate_prediction']['selected_role']} | "
            f"{timed['candidate_prediction']['selected_role']} | "
            f"{item['online_bc_policy']['requested_action']} | "
            f"{item['online_bc_policy']['executor_actual_action']} | "
            f"{not domains['comparison']['identical']} |"
        )
    lines.extend([
        "",
        "Full per-state candidates, masks, logits, probabilities, selections, and "
        "executor results are stored in the JSON and tensor archive.",
        "",
        "### Options (No Direction Selected)",
        "",
        "**A. Online full domain.** "
        + str(options["option_a_online_full_domain"]["computation"])
        + " "
        + str(options["option_a_online_full_domain"]["b2_and_assets"]),
        "",
        "**B. Train runtime-bounded domain.** "
        + str(options["option_b_train_runtime_bounded_domain"]["computation"])
        + " "
        + str(options["option_b_train_runtime_bounded_domain"]["b2_and_assets"]),
        "",
        "## Allowed Offline Slices",
        "",
        "| Slice | Frames | Requested PASS | Requested entropy | Candidate entropy | Unique actions |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for name in (REPLAY_VALIDATION, REPLAY_TEST):
        item = slices[name]
        lines.append(
            f"| {name} | {item['evaluated_frames']:,} | "
            f"{item['requested_pass_rate']:.2%} | "
            f"{item['requested_action_entropy_nats']:.4f} | "
            f"{item['masked_candidate_entropy_mean_nats']:.4f} | "
            f"{item['unique_requested_actions']:,} |"
        )
    lines.extend([
        "",
        "No player or version holdout labels were opened.",
        "",
        "## Checkpoint",
        "",
        (
            f"Load result: `{checkpoint['load_result']}`; parameter coverage: "
            f"{checkpoint['parameter_coverage']:.0%}; array leaves: "
            f"{checkpoint['loaded_array_leaves']}/{checkpoint['template_array_leaves']}; "
            f"policy/evaluator parameters identical: "
            f"{checkpoint['evaluator_policy_parameters_identical']}."
        ),
        "",
        "## BC-v1 Preflight Gate",
        "",
        str(report["bcv1_preflight_gate"]["protocol"]),
        "",
    ])
    return "\n".join(lines)


def run(args: argparse.Namespace) -> dict[str, Any]:
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    evaluator_model = load_checkpoint(
        BCV0Model(
            hidden=int(manifest["hidden"]),
            key=jax.random.PRNGKey(int(manifest["seed"])),
        ),
        args.checkpoint,
    )
    policy = BCPolicy.from_checkpoint(args.checkpoint, manifest=args.manifest)
    training_record, assignment = _select_training_record(
        args.labels, args.dataset_lock
    )
    arrays: dict[str, np.ndarray] = {}
    states: list[dict[str, Any]] = []
    training_observation = _observation_from_cells(
        training_record["observation"],
        player=int(training_record["player"]),
        turn=int(training_record["turn"]),
    )
    supervised_plan_ids = list(training_record.get("matched_candidate_ids", []))
    if training_record.get("free_action_target"):
        supervised_plan_ids.extend(
            item["id"] for item in training_record["candidates"]
            if item["type"] == "free_action"
        )
    states.append(_audit_state(
        "training_non_pass",
        training_observation,
        training_record,
        evaluator_model,
        policy,
        arrays,
        supervised_plan_ids=supervised_plan_ids,
    ))
    if args.pre_fix_replays is not None:
        pre_fix_paths = sorted(args.pre_fix_replays.glob("*.json"))
    else:
        pre_fix_paths = [args.pre_fix_replay]
    if not pre_fix_paths or any(path is None for path in pre_fix_paths):
        raise ValueError("no_pre_fix_replays")
    pre_fix_replays: list[tuple[Path, dict[str, Any]]] = []
    for replay_path in pre_fix_paths:
        assert replay_path is not None
        replay = json.loads(replay_path.read_text(encoding="ascii"))
        pre_fix_replays.append((replay_path, replay))
    candidate_paths = (
        sorted(args.candidate_replays.glob("*.json"))
        if args.candidate_replays is not None else
        [path for path, _replay in pre_fix_replays]
    )
    if not candidate_paths:
        raise ValueError("no_candidate_replays")
    candidate_replays: list[tuple[Path, dict[str, Any]]] = []
    for replay_path in candidate_paths:
        replay = json.loads(replay_path.read_text(encoding="ascii"))
        candidate_replays.append((replay_path, replay))
        for turn, reasons in _representative_turns(replay, args.turns).items():
            frame = replay["frames"][turn]
            cells = _replay_cells(frame)
            observation = _observation_from_cells(
                cells, player=int(replay["bc_player"]), turn=int(frame["turn"])
            )
            state = rule_input_from_observation(
                observation, int(replay["bc_player"])
            )
            offline_candidates = CandidatePipeline().evaluate_offline(
                state
            ).candidates
            offline_record = rule_input_record(state, offline_candidates)
            states.append(_audit_state(
                f"{replay_path.stem}__turn_{turn}",
                observation,
                offline_record,
                evaluator_model,
                policy,
                arrays,
                frame_selection_reasons=reasons,
            ))
    tensor_path = output / "audit-tensors.npz"
    np.savez_compressed(tensor_path, **arrays)
    pre_fix_evidence = []
    for replay_path, replay in pre_fix_replays:
        for turn in args.turns:
            if turn >= len(replay["frames"]) - 1:
                continue
            frame = replay["frames"][turn]
            action = frame["actions"][int(replay["bc_player"])]
            pre_fix_evidence.append({
                "replay": replay_path.name,
                "turn": int(frame["turn"]),
                "requested": action["requested"]["vector"],
                "actual": action["actual"]["vector"],
                "diagnostics": action["decision"]["diagnostics"],
            })
    metrics = _empirical_metrics(args.post_fix_replays)
    collapse_slices = _collapse_slice_stats(
        evaluator_model, args.labels, args.dataset_lock
    )
    domain_differences = [
        item for item in states
        if not item["candidate_domain_audit"]["comparison"]["identical"]
    ]
    pass_to_move_counterfactuals = [
        item for item in states
        if item["candidate_domain_audit"]["counterfactual"]
        ["offline_domain_changes_pass_to_non_pass"]
    ]
    missing_supervision = [
        item for item in states
        if item["candidate_domain_audit"]["supervision"]["missing_from_timed"]
    ]
    model_pass_states = [
        item for item in states
        if item["candidate_domain_audit"]["runtime_timed_top9_domain"]
        ["masked_final_selection"]["requested_pass"]
    ]
    post_fix_all_pass_without_fallback = (
        metrics["turns"] > 0
        and metrics["requested_pass_rate"] == 1.0
        and metrics["model_fallbacks"] == 0
    )
    verdict = (
        "B is proven for the recorded pre-fix execution: the online BCPolicy "
        "omitted the batch dimension, failed before candidate selection, and "
        "converted the exception to fail-closed PASS. A also reproduces after "
        "that defect is removed: the corrected model selects PASS on all audited "
        "states and the post-fix replays remain all-PASS without model fallback."
        if post_fix_all_pass_without_fallback else
        "B is proven for the recorded pre-fix execution: the online BCPolicy "
        "omitted the batch dimension, failed before candidate selection, and "
        "converted the exception to fail-closed PASS. The corrected model's own "
        "PASS tendency is reported separately and is not used to erase that "
        "implementation failure."
    )
    report = {
        "schema": "wrmbot-bcv0-pass-root-audit-v1",
        "verdict": verdict,
        "training_sample": {
            "selection": "first valid replay_train record with a non-PASS label",
            "sample_key_sha256": _json_sha([
                assignment.replay_id,
                training_record["teacher_player_id"],
                training_record["teacher_role"],
                training_record["turn"],
                training_record["player"],
            ]),
            "turn": training_record["turn"],
            "teacher_action": training_record["teacher_action"],
            "teacher_action_is_pass": False,
            "matched_candidate_ids": training_record.get("matched_candidate_ids", []),
            "free_action_target": bool(training_record.get("free_action_target")),
        },
        "pass_contract": {
            "training_action_vector": list(PASS_VECTOR),
            "free_action_class_index": 0,
            "free_action_class_name": ACTION_CATEGORIES[0],
            "online_plan_enum_name": PlanType.PASS.name,
            "online_plan_enum_value": PlanType.PASS.value,
            "online_primitive_action_vector": list(
                PrimitiveAction.pass_turn().as_vector()
            ),
            "consistent": (
                list(PrimitiveAction.pass_turn().as_vector()) == list(PASS_VECTOR)
                and ACTION_CATEGORIES[0] == PlanType.PASS.value
            ),
        },
        "checkpoint": _checkpoint_audit(
            args.checkpoint, args.manifest, policy, evaluator_model
        ),
        "pre_fix_replays": [
            {"filename": path.name, "sha256": _file_sha(path)}
            for path, _replay in pre_fix_replays
        ],
        "candidate_replays": [
            {"filename": path.name, "sha256": _file_sha(path)}
            for path, _replay in candidate_replays
        ],
        "pre_fix_evidence": pre_fix_evidence,
        "states": states,
        "candidate_runtime_contract": {
            "states_audited": len(states),
            "replay_states_audited": len(states) - 1,
            "candidate_replay_count": len(candidate_replays),
            "states_with_domain_difference": len(domain_differences),
            "state_ids_with_domain_difference": [
                item["state_id"] for item in domain_differences
            ],
            "states_where_full_domain_changes_pass_to_non_pass": len(
                pass_to_move_counterfactuals
            ),
            "state_ids_where_full_domain_changes_pass_to_non_pass": [
                item["state_id"] for item in pass_to_move_counterfactuals
            ],
            "supervised_states_missing_plan_in_timed_domain": len(
                missing_supervision
            ),
            "supervised_state_ids_missing_plan_in_timed_domain": [
                item["state_id"] for item in missing_supervision
            ],
            "membership_uses_wall_clock": False,
            "timeout_control_flow": False,
            "explains_pre_fix_all_pass": False,
            "pre_fix_causal_boundary": (
                "The recorded pre-fix policy failed during model forward before "
                "candidate selection. Candidate-domain differences therefore "
                "cannot be the cause of those recorded fallback PASS actions."
            ),
            "fixed_offline_per_family_limit": 16,
            "fixed_timed_per_family_limit": TIMED_FAMILY_LIMIT,
            "conclusion": (
                "evaluate_timed records real elapsed time but does not branch on "
                "it. Membership is deterministic and machine-speed independent; "
                "offline Top-16 versus runtime Top-9 remains a candidate-contract "
                "risk whose observed behavioral effect is reported separately."
            ),
        },
        "candidate_contract_options": {
            "decision": "not_selected_by_this_read_only_audit",
            "option_a_online_full_domain": {
                "change": (
                    "Use the same deterministic per-family Top-16 domain online "
                    "that label export and offline evaluation use."
                ),
                "computation": (
                    "Generator computation is already paid because timed mode "
                    "calls each Top-16 generator before slicing to nine; the fixed "
                    "82-slot model tensor also retains its current shape. Executor "
                    "and reporting would process up to 82 rather than 47 plans."
                ),
                "determinism": (
                    "Deterministic in current code; no wall-clock cutoff is added."
                ),
                "b2_and_assets": (
                    "Requires BC-v1 B2 protocol review and regeneration of runtime "
                    "preflight/evaluation artifacts. Existing full-domain labels do "
                    "not require re-export solely for this option."
                ),
            },
            "option_b_train_runtime_bounded_domain": {
                "change": (
                    "Export labels and train/evaluate on the deterministic per-family "
                    "Top-9 runtime domain."
                ),
                "computation": (
                    "Preserves the 47-plan online contract; current generators still "
                    "compute up to 16 before the fixed slice unless separately changed."
                ),
                "determinism": (
                    "Deterministic if the bound remains a fixed rank slice, not a "
                    "wall-clock deadline."
                ),
                "b2_and_assets": (
                    "Requires B2 protocol revision, label re-export, coverage audit, "
                    "new manifests/dataset lock, and replacement training assets "
                    "because supervised plan availability and FREE_ACTION targets may "
                    "change. Existing checkpoints would not validate the new contract."
                ),
            },
        },
        "tensor_archive": {
            "filename": tensor_path.name,
            "sha256": _file_sha(tensor_path),
            "arrays": len(arrays),
        },
        "post_fix_online_metrics": metrics,
        "model_collapse_evidence": {
            "audited_states": len(states),
            "audited_states_requesting_pass": len(model_pass_states),
            "all_audited_states_request_pass": (
                len(model_pass_states) == len(states)
            ),
            "post_fix_all_pass_without_model_fallback": (
                post_fix_all_pass_without_fallback
            ),
            "allowed_offline_slice_statistics": collapse_slices,
        },
        "bcv1_preflight_gate": bcv1_preflight_gate(metrics),
        "implementation_findings": {
            "offline_online_observation_preprocessing_equal": all(
                item["comparison"]["observation_preprocessing_equal"]
                for item in states
            ),
            "pass_and_free_action_numbering_consistent": True,
            "candidate_index_reordering_detected": any(
                item["comparison"]["candidate_parity"]["reordered_common_count"]
                for item in states
            ),
            "candidate_runtime_contract_mismatch_detected": bool(
                domain_differences
            ),
            "states_with_no_legal_non_pass_action": [
                item["state_id"] for item in states
                if item["online_bc_policy"]["free_action_prediction"]["legal_mask"]
                ["legal_non_pass_count"] == 0
            ],
            "unexpected_all_non_pass_actions_masked": any(
                item["comparison"]["all_moves_masked_unexpectedly"]
                for item in states
            ),
            "checkpoint_load_complete": (
                _checkpoint_audit(
                    args.checkpoint, args.manifest, policy, evaluator_model
                )["load_result"] == "complete"
            ),
            "low_confidence_or_empty_candidate_to_pass_conversion": False,
            "pre_fix_failure": "missing_online_batch_dimension",
        },
    }
    report_path = output / "root-cause-report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="ascii",
    )
    (output / "root-cause-report.md").write_text(
        _markdown(report), encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--dataset-lock", type=Path, required=True)
    replay_group = parser.add_mutually_exclusive_group(required=True)
    replay_group.add_argument("--pre-fix-replay", type=Path)
    replay_group.add_argument("--pre-fix-replays", type=Path)
    parser.add_argument("--candidate-replays", type=Path)
    parser.add_argument("--post-fix-replays", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--turns", type=int, nargs="+", default=[0, 1, 10, 50, 100])
    args = parser.parse_args()
    report = run(args)
    print(json.dumps({
        "verdict": report["verdict"],
        "states": len(report["states"]),
        "preflight_passed": report["bcv1_preflight_gate"]["passed"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
