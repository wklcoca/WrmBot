from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import jax.numpy as jnp

from generals.core.game import create_initial_state
from wrmbot import PrimitiveAction


_TOOL_PATH = Path(__file__).parents[1] / "tools" / "audit_replay_behavior.py"
_SPEC = importlib.util.spec_from_file_location("audit_replay_behavior", _TOOL_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_TOOL = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_TOOL)


def _contested_state(army_0: int, army_1: int):
    state = create_initial_state(jnp.asarray([[1, 0, 2]], dtype=jnp.int32))
    ownership = jnp.asarray(
        [[[True, False, False]], [[False, False, True]]], dtype=bool
    )
    return state._replace(
        armies=jnp.asarray([[army_0, 3, army_1]], dtype=jnp.int32),
        ownership=ownership,
        ownership_neutral=jnp.asarray([[False, True, False]], dtype=bool),
    )


def test_priority_audit_classifies_largest_army_hypothesis_without_leaking_board():
    state = _contested_state(5, 8)
    actions = (
        PrimitiveAction(False, 0, 0, 3),
        PrimitiveAction(False, 0, 2, 2),
    )
    result = _TOOL.audit_same_turn_frame(
        state, turn=16, actions=actions, actual_order=(1, 0)
    )
    assert result is not None
    assert result["category"] == "source_army_priority"
    assert result["semantic_category"] == "source_army_priority"
    assert result["evidence"] == "modern_largest_only"
    assert result["discriminative"] is True
    assert result["matching_comparators"] == ["modern_largest"]
    assert "armies" not in result
    assert "ownership" not in result


def test_priority_audit_marks_equal_priority_as_non_discriminative():
    state = _contested_state(5, 5)
    actions = (
        PrimitiveAction(False, 0, 0, 3),
        PrimitiveAction(False, 0, 2, 2),
    )
    result = _TOOL.audit_same_turn_frame(
        state, turn=17, actions=actions, actual_order=(1, 0)
    )
    assert result is not None
    assert result["category"] == "non_discriminative"
    assert result["discriminative"] is False


def _replay(replay_id: str) -> dict[str, object]:
    return {
        "version": 16,
        "id": replay_id,
        "generals": [0, 2],
        "usernames": ["a", "b"],
        "teams": None,
        "afks": [],
        "mapWidth": 3,
        "mapHeight": 1,
        "mountains": [],
        "cities": [],
        "cityArmies": [],
        "moves": [
            {"index": 1, "start": 2, "end": 1, "is50": 0, "turn": 0},
            {"index": 0, "start": 0, "end": 1, "is50": 0, "turn": 0},
        ],
    }


def test_catalog_boundary_audit_is_byte_deterministic(tmp_path):
    decoded = tmp_path / "decoded"
    source = decoded / "source"
    source.mkdir(parents=True)
    replay_path = source / "sample.gioreplay"
    replay_path.write_text(json.dumps(_replay("sample")), encoding="utf-8")
    catalog = {
        "catalog_sha256": "c" * 64,
        "replays": [{
            "replay_id": "sample",
            "content_sha256": "d" * 64,
            "format_version": 16,
            "started_ms": 1772000000000,
            "source_tags": ["source"],
            "decode_reason": None,
            "eligibility_reason": None,
        }],
    }
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
    cache = tmp_path / "cache"
    first = _TOOL.audit_catalog(catalog_path, decoded, version=16, cache_root=cache)
    second = _TOOL.audit_catalog(catalog_path, decoded, version=16, cache_root=cache)
    assert first == second
    assert first["selection_sha256"]
    assert first["reports_sha256"]
    assert first["aggregate"]["replays"] == 1
    assert first["failures"] == []
    assert first["cache_enabled"] is True
    assert second["cache_enabled"] is True
    assert second["decision"] == "boundary_evidence_insufficient"


def test_boundary_merge_fails_closed_until_both_sides_are_ready():
    old = {
        "format_version": 16,
        "effective_from_ms": 100,
        "effective_to_ms": 200,
        "selection_sha256": "a" * 64,
        "aggregate": {"replays": 70, "discriminative_frames": 78, "resolved_frames": 4,
                       "old_semantic_frames": 0, "modern_semantic_frames": 4},
        "failures": [],
        "decision": "boundary_evidence_insufficient",
    }
    new = {
        "format_version": 16,
        "effective_from_ms": 300,
        "effective_to_ms": 400,
        "selection_sha256": "b" * 64,
        "aggregate": {"replays": 253, "discriminative_frames": 301, "resolved_frames": 0,
                       "old_semantic_frames": 0, "modern_semantic_frames": 0},
        "failures": [],
        "decision": "boundary_evidence_insufficient",
    }
    result = _TOOL.merge_boundary_reports(old, new)
    assert result["decision"] == "boundary_evidence_insufficient"
    assert result["quarantine"]["effective_from_ms"] == 200
    assert result["quarantine"]["effective_to_ms"] == 300
