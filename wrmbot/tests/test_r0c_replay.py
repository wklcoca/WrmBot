from __future__ import annotations

import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import jax.numpy as jnp
import pytest
from generals.core import game
from generals.core.game import create_initial_state

from wrmbot import Direction, PrimitiveAction
from wrmbot.replay import (
    DatasetShortfall,
    ReplayError,
    eligibility_reason,
    moves_by_turn,
    move_order_by_turn,
    resolve_move_order,
    replay_action,
    select_replays,
    select_versioned_replays,
    teacher_eligibility_reason,
    _normalize_v19_terminal,
    _step_replay,
    ReplayResult,
    FrameTiming,
    VERSION_AUDIT,
    replay_version_epochs,
    load_version_audit,
    summarize_replays,
    performance_gate,
)


_SEMANTIC_TOOL_PATH = Path(__file__).parents[1] / "tools" / "run_versioned_replay_semantics.py"
_SEMANTIC_TOOL_SPEC = spec_from_file_location("run_versioned_replay_semantics", _SEMANTIC_TOOL_PATH)
assert _SEMANTIC_TOOL_SPEC is not None and _SEMANTIC_TOOL_SPEC.loader is not None
_SEMANTIC_TOOL = module_from_spec(_SEMANTIC_TOOL_SPEC)
_SEMANTIC_TOOL_SPEC.loader.exec_module(_SEMANTIC_TOOL)
_AUDIT_TOOL_PATH = Path(__file__).parents[1] / "tools" / "validate_version_audit.py"
_AUDIT_TOOL_SPEC = spec_from_file_location("validate_version_audit", _AUDIT_TOOL_PATH)
assert _AUDIT_TOOL_SPEC is not None and _AUDIT_TOOL_SPEC.loader is not None
_AUDIT_TOOL = module_from_spec(_AUDIT_TOOL_SPEC)
_AUDIT_TOOL_SPEC.loader.exec_module(_AUDIT_TOOL)
_MERGE_TOOL_PATH = Path(__file__).parents[1] / "tools" / "merge_versioned_semantic_reports.py"
_MERGE_TOOL_SPEC = spec_from_file_location("merge_versioned_semantic_reports", _MERGE_TOOL_PATH)
assert _MERGE_TOOL_SPEC is not None and _MERGE_TOOL_SPEC.loader is not None
_MERGE_TOOL = module_from_spec(_MERGE_TOOL_SPEC)
_MERGE_TOOL_SPEC.loader.exec_module(_MERGE_TOOL)


def replay(**overrides):
    value = {
        "version": 19,
        "id": "abc",
        "generals": [0, 3],
        "usernames": ["a", "b"],
        "teams": None,
        "afks": [],
        "mapWidth": 2,
        "mapHeight": 2,
        "moves": [],
    }
    value.update(overrides)
    return value


@pytest.mark.parametrize(
    ("change", "reason"),
    (
        ({"version": 12}, "unsupported_version"),
        ({"generals": [0]}, "not_two_player"),
        ({"teams": [0, 0]}, "teams_not_supported"),
        ({"afks": [{"index": 0, "turn": 3}]}, "afk_not_supported"),
        ({"id": ""}, "missing_replay_id"),
    ),
)
def test_eligibility_has_stable_reasons(change, reason) -> None:
    assert eligibility_reason(replay(**change)) == reason


def test_distinct_legacy_team_ids_remain_standard_1v1() -> None:
    assert eligibility_reason(replay(teams=[1, 5])) is None
    assert eligibility_reason(replay(teams=[1, 1])) == "teams_not_supported"


@pytest.mark.parametrize("version", (11, 13, 14))
def test_legacy_versions_are_semantically_supported_but_not_modern_teachers(
    version: int,
) -> None:
    legacy = replay(version=version)
    assert eligibility_reason(legacy) is None
    assert teacher_eligibility_reason(legacy) == "unaudited_legacy_version_not_teacher"


def test_current_version_is_eligible_for_modern_teacher_data() -> None:
    assert teacher_eligibility_reason(replay(version=19)) is None


def test_modern_formats_keep_map_epoch_separate_from_ruleset_epoch() -> None:
    assert replay_version_epochs(15)[0] == "modern-standard-1v1-v3"
    assert replay_version_epochs(15)[1] == "unknown_map_epoch"


@pytest.mark.parametrize("version", (15, 16, 18))
def test_modern_versions_require_an_explicit_audit_snapshot(version: int) -> None:
    assert teacher_eligibility_reason(replay(version=version)) == "version_audit_pending"


def test_ruleset_epoch_can_authorize_only_a_timestamped_format_window(tmp_path) -> None:
    source = Path(__file__).parents[2] / "docs" / "replay-version-audit.example.json"
    audit = json.loads(source.read_text(encoding="utf-8"))
    evidence_name = audit["snapshot"]["historical_evidence_file"]
    evidence_source = Path(__file__).parents[2] / "docs" / evidence_name
    (tmp_path / evidence_name).write_bytes(evidence_source.read_bytes())
    audit["ruleset_epochs"] = [{
        "epoch": "modern-rule-epoch",
        "effective_from_ms": 1000,
        "effective_to_ms": 2000,
        "semantic_compatibility": "confirmed_semantically_compatible",
        "teacher_eligible": True,
        "teacher_versions": [15],
    }]
    audit["boundary_quarantines"] = [{
        "epoch": "uncertain-boundary",
        "effective_from_ms": 1500,
        "effective_to_ms": 1600,
        "reason": "insufficient_boundary_evidence",
    }]
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(audit), encoding="utf-8")
    loaded = load_version_audit(path)
    assert teacher_eligibility_reason(replay(version=15), started_ms=1200, audit=loaded) is None
    assert teacher_eligibility_reason(replay(version=15), started_ms=1550, audit=loaded) == "ruleset_boundary_uncertain"
    assert teacher_eligibility_reason(replay(version=15), started_ms=2500, audit=loaded) == "version_audit_pending"
    assert teacher_eligibility_reason(replay(version=15), audit=loaded) == "version_audit_pending"


def test_format_fully_inside_confirmed_epoch_can_inherit_missing_timestamp(tmp_path) -> None:
    source = Path(__file__).parents[2] / "docs" / "replay-version-audit.example.json"
    audit = json.loads(source.read_text(encoding="utf-8"))
    evidence_name = audit["snapshot"]["historical_evidence_file"]
    evidence_source = Path(__file__).parents[2] / "docs" / evidence_name
    (tmp_path / evidence_name).write_bytes(evidence_source.read_bytes())
    audit["format_windows"] = [{
        "version": 15,
        "effective_from_ms": 1000,
        "effective_to_ms": 2000,
        "epoch": "modern-rule-epoch",
    }]
    audit["ruleset_epochs"] = [{
        "epoch": "modern-rule-epoch",
        "effective_from_ms": 900,
        "effective_to_ms": 2100,
        "semantic_compatibility": "confirmed_semantically_compatible",
        "teacher_eligible": True,
        "teacher_versions": [15],
    }]
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(audit), encoding="utf-8")
    loaded = load_version_audit(path)
    assert teacher_eligibility_reason(replay(version=15), audit=loaded) is None
    assert replay_version_epochs(15, audit=loaded) == (
        "modern-rule-epoch", "unknown_map_epoch"
    )


def test_timestamped_epoch_overrides_static_version_epoch(tmp_path) -> None:
    source = Path(__file__).parents[2] / "docs" / "replay-version-audit.example.json"
    audit = json.loads(source.read_text(encoding="utf-8"))
    evidence_name = audit["snapshot"]["historical_evidence_file"]
    evidence_source = Path(__file__).parents[2] / "docs" / evidence_name
    (tmp_path / evidence_name).write_bytes(evidence_source.read_bytes())
    audit["ruleset_epochs"] = [{
        "epoch": "timestamped-epoch",
        "effective_from_ms": 1000,
        "effective_to_ms": 2000,
        "semantic_compatibility": "confirmed_semantically_compatible",
        "teacher_eligible": True,
        "teacher_versions": [15],
    }]
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(audit), encoding="utf-8")
    loaded = load_version_audit(path)
    assert replay_version_epochs(15, started_ms=1200, audit=loaded)[0] == "timestamped-epoch"


def test_invalid_ruleset_epoch_without_timestamp_is_rejected(tmp_path) -> None:
    source = Path(__file__).parents[2] / "docs" / "replay-version-audit.example.json"
    audit = json.loads(source.read_text(encoding="utf-8"))
    evidence_name = audit["snapshot"]["historical_evidence_file"]
    evidence_source = Path(__file__).parents[2] / "docs" / evidence_name
    (tmp_path / evidence_name).write_bytes(evidence_source.read_bytes())
    audit["ruleset_epochs"] = [{
        "epoch": "bad",
        "effective_from_ms": None,
        "semantic_compatibility": "confirmed_semantically_compatible",
        "teacher_eligible": True,
        "teacher_versions": [15],
    }]
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(audit), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid_ruleset_epochs"):
        _AUDIT_TOOL.validate(path)


def test_current_version_is_teacher_eligible() -> None:
    assert teacher_eligibility_reason(replay(version=19)) is None


def test_version_audit_registry_covers_every_semantically_supported_format() -> None:
    assert set(VERSION_AUDIT) == {11, 13, 14, 15, 16, 18, 19}
    assert VERSION_AUDIT[14] == "historical_serialized_action_order"
    assert VERSION_AUDIT[15] == "current_teacher_format"
    assert VERSION_AUDIT[16] == "current_teacher_format"
    assert VERSION_AUDIT[18] == "current_teacher_format"
    assert VERSION_AUDIT[19] == "current_teacher_format"


def test_legacy_formats_keep_historical_ruleset_epoch() -> None:
    audit = load_version_audit(
        Path(__file__).parents[2] / "docs" / "replay-version-audit.example.json"
    )
    assert [replay_version_epochs(version, audit=audit)[0] for version in (11, 13, 14)] == [
        "historical",
        "historical",
        "historical",
    ]


def test_version_audit_evidence_is_fail_closed_and_cannot_promote_teacher(tmp_path) -> None:
    source = Path(__file__).parents[2] / "docs" / "replay-version-audit.example.json"
    audit = json.loads(source.read_text(encoding="utf-8"))
    evidence_name = audit["snapshot"]["historical_evidence_file"]
    evidence_source = Path(__file__).parents[2] / "docs" / evidence_name
    (tmp_path / evidence_name).write_bytes(evidence_source.read_bytes())
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(audit), encoding="utf-8")
    assert _AUDIT_TOOL.validate(path)["teacher_versions"] == [15, 16, 18, 19]
    audit["sources"]["official_homepage_2026-07-31"]["sha256"] = "bad"
    path.write_text(json.dumps(audit), encoding="utf-8")
    with pytest.raises(ValueError, match="official_source_hash_mismatch"):
        _AUDIT_TOOL.validate(path)


def test_official_history_schema_v2_records_distinct_epochs_and_superseded_scan() -> None:
    history = json.loads(
        (Path(__file__).parents[2] / "docs" / "replay-version-official-history.json")
        .read_text(encoding="utf-8")
    )
    assert history["schema_version"] == 2
    assert history["serialization_epoch"]["legacy_formats"] == [11, 13, 14]
    assert history["serialization_epoch"]["v3_priority_formats"] == [15, 16, 18, 19]
    assert history["ruleset_epoch"]["status"] == "confirmed"
    assert history["map_generation_epoch"]["status"] == "separate_from_ruleset"
    assert history["superseded_reports"][0]["status"] == (
        "superseded_wrong_year_and_circular_observation"
    )


def test_historical_primary_evidence_is_hashed_and_still_pending(tmp_path) -> None:
    source = Path(__file__).parents[2] / "docs" / "replay-version-audit.example.json"
    audit = json.loads(source.read_text(encoding="utf-8"))
    evidence_name = audit["snapshot"]["historical_evidence_file"]
    evidence = Path(__file__).parents[2] / "docs" / evidence_name
    (tmp_path / evidence_name).write_bytes(evidence.read_bytes())
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(audit), encoding="utf-8")
    loaded = load_version_audit(path)
    assert loaded["teacher_versions"] == (15, 16, 18, 19)
    assert loaded["raw"]["snapshot"]["historical_evidence_status"] == {
        "primary_text_available": True,
        "official_dates_available": False,
        "replay_format_mapping_available": False,
    }


def test_schema_v2_historical_evidence_requires_epoch_sections(tmp_path) -> None:
    source = Path(__file__).parents[2] / "docs" / "replay-version-audit.example.json"
    audit = json.loads(source.read_text(encoding="utf-8"))
    evidence_name = audit["snapshot"]["historical_evidence_file"]
    evidence_source = Path(__file__).parents[2] / "docs" / evidence_name
    evidence = json.loads(evidence_source.read_text(encoding="utf-8"))
    evidence["schema_version"] = 2
    evidence.pop("serialization_epoch", None)
    altered = tmp_path / evidence_name
    altered.write_text(json.dumps(evidence), encoding="utf-8")
    audit["snapshot"]["historical_evidence_sha256"] = __import__("hashlib").sha256(
        altered.read_bytes()
    ).hexdigest()
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(audit), encoding="utf-8")
    with pytest.raises(ReplayError, match="invalid_historical_epoch_evidence"):
        load_version_audit(path)


def test_historical_primary_evidence_hash_mismatch_fails_closed(tmp_path) -> None:
    source = Path(__file__).parents[2] / "docs" / "replay-version-audit.example.json"
    evidence_source = Path(__file__).parents[2] / "docs" / "replay-version-official-history.json"
    audit = json.loads(source.read_text(encoding="utf-8"))
    evidence_name = audit["snapshot"]["historical_evidence_file"]
    evidence = json.loads(evidence_source.read_text(encoding="utf-8"))
    evidence["client_asset"]["asset_sha256"] = "0" * 64
    (tmp_path / evidence_name).write_text(json.dumps(evidence), encoding="utf-8")
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(audit), encoding="utf-8")
    with pytest.raises(ReplayError, match="historical_evidence_hash_mismatch"):
        load_version_audit(path)


def test_unmapped_replay_format_boundary_cannot_promote_teacher(tmp_path) -> None:
    source = Path(__file__).parents[2] / "docs" / "replay-version-audit.example.json"
    audit = json.loads(source.read_text(encoding="utf-8"))
    evidence_name = audit["snapshot"]["historical_evidence_file"]
    evidence_source = Path(__file__).parents[2] / "docs" / evidence_name
    (tmp_path / evidence_name).write_bytes(evidence_source.read_bytes())
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(audit), encoding="utf-8")
    loaded = load_version_audit(path)
    assert loaded["teacher_versions"] == (15, 16, 18, 19)
    assert all(item["status"] == "unmapped" for item in loaded["raw"]["replay_format_boundaries"])
    assert teacher_eligibility_reason(replay(version=15), audit=loaded) is None


def test_map_generation_epoch_uses_audited_time_boundaries_only(tmp_path) -> None:
    source = Path(__file__).parents[2] / "docs" / "replay-version-audit.example.json"
    audit = json.loads(source.read_text(encoding="utf-8"))
    evidence_name = audit["snapshot"]["historical_evidence_file"]
    evidence_source = Path(__file__).parents[2] / "docs" / evidence_name
    (tmp_path / evidence_name).write_bytes(evidence_source.read_bytes())
    audit["map_generation_boundaries"] = [
        {"epoch": "early-map", "effective_from_ms": 1000, "effective_to_ms": 2000},
        {"epoch": "late-map", "effective_from_ms": 2000},
    ]
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(audit), encoding="utf-8")
    loaded = load_version_audit(path)
    assert replay_version_epochs(19, started_ms=1500, audit=loaded) == (
        "modern-standard-1v1-v3", "early-map"
    )
    assert replay_version_epochs(19, started_ms=2500, audit=loaded) == (
        "modern-standard-1v1-v3", "late-map"
    )
    assert replay_version_epochs(19, audit=loaded)[1] == "unknown_map_epoch"


def test_invalid_map_generation_boundary_is_rejected(tmp_path) -> None:
    source = Path(__file__).parents[2] / "docs" / "replay-version-audit.example.json"
    audit = json.loads(source.read_text(encoding="utf-8"))
    evidence_name = audit["snapshot"]["historical_evidence_file"]
    evidence_source = Path(__file__).parents[2] / "docs" / evidence_name
    (tmp_path / evidence_name).write_bytes(evidence_source.read_bytes())
    audit["map_generation_boundaries"] = [
        {"epoch": "bad", "effective_from_ms": 2000, "effective_to_ms": 1000},
    ]
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(audit), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid_map_generation_boundary"):
        _AUDIT_TOOL.validate(path)


def test_replay_action_maps_direction_and_split() -> None:
    action = replay_action(
        {"index": 0, "start": 0, "end": 1, "is50": 1}, 2, 2
    )
    assert action == PrimitiveAction(False, 0, 0, Direction.RIGHT, True)


def test_replay_action_rejects_non_adjacent_move() -> None:
    with pytest.raises(ReplayError) as error:
        replay_action(
            {"index": 0, "start": 0, "end": 3, "is50": 0}, 2, 2
        )
    assert error.value.reason == "non_adjacent_move"


def test_missing_actions_are_not_inserted_into_move_index() -> None:
    data = replay(
        moves=[
            {"index": 0, "start": 0, "end": 1, "is50": 0, "turn": 2}
        ]
    )
    indexed = moves_by_turn(data)
    assert indexed[2][0].as_vector() == (0, 0, 0, 3, 0)
    assert 1 not in indexed[2]


def test_multiple_actions_same_turn_are_rejected() -> None:
    move = {"index": 0, "start": 0, "end": 1, "is50": 0, "turn": 2}
    with pytest.raises(ReplayError) as error:
        moves_by_turn(replay(moves=[move, move]))
    assert error.value.reason == "multiple_actions_same_turn"


def test_v14_preserves_serialized_move_order() -> None:
    data = replay(
        version=14,
        moves=[
            {"index": 1, "start": 2, "end": 3, "is50": 0, "turn": 9},
            {"index": 0, "start": 0, "end": 1, "is50": 0, "turn": 9},
        ],
    )
    assert move_order_by_turn(data) == {9: (1, 0)}


def test_resolved_order_is_distinct_from_serialized_order() -> None:
    state = create_initial_state(jnp.asarray([[1, 0, 2]], dtype=jnp.int32))
    state = state._replace(
        armies=jnp.asarray([[5, 3, 8]], dtype=jnp.int32),
        ownership=jnp.asarray([[[True, False, False]], [[False, False, True]]]),
        ownership_neutral=jnp.asarray([[False, True, False]]),
    )
    actions = [
        PrimitiveAction(False, 0, 0, Direction.RIGHT),
        PrimitiveAction(False, 0, 2, Direction.LEFT),
    ]
    assert resolve_move_order(
        state, actions, version=19, turn=16, serialized_order=(0, 1)
    ) == (1, 0)
    assert resolve_move_order(
        state, actions, version=14, turn=16, serialized_order=(1, 0)
    ) == (0, 1)


def test_replay_preserves_serialized_order_for_every_version() -> None:
    state = create_initial_state(jnp.asarray([[1, 4, 0, 4, 2]], dtype=jnp.int32))
    state = state._replace(
        armies=jnp.asarray([[1, 6, 0, 6, 1]], dtype=jnp.int32),
        ownership=jnp.asarray(
            [[[True, True, False, False, False]], [[False, False, False, True, True]]]
        ),
        ownership_neutral=jnp.asarray([[False, False, True, False, False]]),
    )
    actions = [
        PrimitiveAction(False, 0, 1, 3),
        PrimitiveAction(False, 0, 3, 2),
    ]
    player_one_first = _step_replay(
        state, actions, version=19, move_order=(1, 0)
    )
    player_zero_first = _step_replay(
        state, actions, version=16, move_order=(0, 1)
    )
    assert player_one_first.ownership[1, 0, 2]
    assert player_zero_first.ownership[0, 0, 2]


def test_serialized_general_capture_invalidates_later_counter_capture() -> None:
    state = create_initial_state(jnp.asarray([[1, 2]], dtype=jnp.int32))
    state = state._replace(
        armies=jnp.asarray([[5, 7]], dtype=jnp.int32),
        ownership=jnp.asarray(
            [[[True, False]], [[False, True]]]
        ),
        ownership_neutral=jnp.asarray([[False, False]]),
    )
    actions = [
        PrimitiveAction(False, 0, 0, 3),
        PrimitiveAction(False, 0, 1, 2),
    ]
    result = _step_replay(state, actions, version=18, move_order=(1, 0))
    assert int(result.winner) == 1
    assert result.ownership[1, 0, 0]


def test_selection_sorts_by_hash_deduplicates_and_reports_shortfall(
    tmp_path,
) -> None:
    decoded = tmp_path / "decoded"
    metadata = tmp_path / "meta"
    decoded.mkdir()
    metadata.mkdir()
    for source_name in ("a", "b"):
        source = decoded / source_name
        source.mkdir()
        ids = ("same", f"{source_name}-one", f"{source_name}-two")
        for replay_id in ids:
            (source / f"{replay_id}.gioreplay").write_text(
                json.dumps(replay(id=replay_id)), encoding="utf-8"
            )
        (metadata / f"queue_{source_name}.json").write_text(
            json.dumps(
                [{"id": replay_id, "done": True} for replay_id in reversed(ids)]
            ),
            encoding="utf-8",
        )

    report = select_replays(
        decoded, meta_root=metadata, quota=2, strict=False
    )
    assert len({ref.replay_id for ref in report.selected}) == 4
    assert report.duplicate_ids == 1
    expected = sorted(
        ("same", "a-one", "a-two"),
        key=lambda value: __import__("hashlib").sha256(value.encode()).hexdigest(),
    )[:2]
    assert [ref.replay_id for ref in report.selected[:2]] == expected

    with pytest.raises(DatasetShortfall):
        select_replays(decoded, meta_root=metadata, quota=3)


def test_selection_quarantines_missing_decoded_queue_item(tmp_path) -> None:
    decoded = tmp_path / "decoded"
    metadata = tmp_path / "meta"
    (decoded / "source").mkdir(parents=True)
    metadata.mkdir()
    (metadata / "queue_source.json").write_text(
        json.dumps([{"id": "missing", "done": True}]),
        encoding="utf-8",
    )

    report = select_replays(
        decoded, meta_root=metadata, quota=1, strict=False
    )
    assert dict(report.quarantined)["missing_decoded_file"] == 1
    assert report.shortages == (("source", 1),)


def test_versioned_selection_has_exact_stable_quota_per_version(tmp_path) -> None:
    decoded = tmp_path / "decoded"
    metadata = tmp_path / "meta"
    decoded.mkdir()
    metadata.mkdir()
    sources = ("a", "b")
    versions = (11, 13, 14, 15, 16, 18, 19)
    for source in sources:
        (decoded / source).mkdir()
        queue = []
        for version in versions:
            for ordinal in range(3):
                replay_id = f"{source}-{version}-{ordinal}"
                (decoded / source / f"{replay_id}.gioreplay").write_text(
                    json.dumps(replay(id=replay_id, version=version)),
                    encoding="utf-8",
                )
                queue.append({"id": replay_id, "done": True})
        (metadata / f"queue_{source}.json").write_text(
            json.dumps(list(reversed(queue))), encoding="utf-8"
        )

    first = select_versioned_replays(decoded, meta_root=metadata, quota=4)
    second = select_versioned_replays(decoded, meta_root=metadata, quota=4)
    assert first == second
    assert first.selected_per_version == tuple((version, 4) for version in versions)
    assert len(first.selected) == len(versions) * 4
    assert {ref.version for ref in first.selected} == set(versions)


def test_versioned_selection_reports_per_version_shortfall(tmp_path) -> None:
    decoded = tmp_path / "decoded"
    metadata = tmp_path / "meta"
    (decoded / "source").mkdir(parents=True)
    metadata.mkdir()
    (decoded / "source" / "v14.gioreplay").write_text(
        json.dumps(replay(id="v14", version=14)), encoding="utf-8"
    )
    (metadata / "queue_source.json").write_text(
        json.dumps([{"id": "v14", "done": True}]), encoding="utf-8"
    )
    report = select_versioned_replays(
        decoded, meta_root=metadata, quota=2, versions=(14, 19), strict=False
    )
    assert report.selected_per_version == ((14, 1), (19, 0))
    assert report.shortages == ((14, 1), (19, 2))


def test_semantic_set_fails_closed_on_version_quota_shortfall(tmp_path) -> None:
    decoded = tmp_path / "decoded"
    metadata = tmp_path / "meta"
    (decoded / "source").mkdir(parents=True)
    metadata.mkdir()
    (metadata / "queue_source.json").write_text("[]", encoding="utf-8")
    with pytest.raises(DatasetShortfall):
        _SEMANTIC_TOOL.run_semantic_set(
            decoded, metadata, node_executable="node", oracle_script="oracle",
            game_js="game", quota=1,
        )


def test_semantic_report_merger_requires_exactly_one_report_per_version(tmp_path) -> None:
    reports = []
    for version in VERSION_AUDIT:
        path = tmp_path / f"v{version}.json"
        path.write_text(json.dumps({
            "quota_per_version": 1,
            "by_version": {str(version): {
                "replays": 1, "decision_frames": 3,
                "semantic_divergences": 0,
            }},
            "replay_diagnostics": [{"version": version, "replay_id": str(version)}],
        }), encoding="utf-8")
        reports.append(path)
    merged = _MERGE_TOOL.merge(reports)
    assert merged["decision_frames"] == 3 * len(VERSION_AUDIT)
    assert merged["semantic_divergences"] == 0
    with pytest.raises(ValueError, match="duplicate_version_report"):
        _MERGE_TOOL.merge(reports + [reports[0]])


def test_replay_summary_reports_candidates_per_frame_percentiles() -> None:
    result = ReplayResult(
        "id", "source", 19, 2, 3, 0, None, 0, 0, (), (), (), 0,
        (1.0, 2.0, 3.0), (4, 12, 8),
    )
    assert summarize_replays((result,))["candidates_per_frame"] == {
        "p50": 8, "p95": 12, "p99": 12, "max": 12,
    }


def test_replay_summary_splits_warmed_timing_and_sanitizes_slow_frames() -> None:
    timings = (
        FrameTiming(1, 0, 4, 5, 12, 1.0, (("expand", 1.0), ("gather", 1.0), ("capture_city", 1.0), ("defend_general", 1.0), ("intercept", 1.0), ("assemble", 1.0), ("total", 5.0)), 0.5, 7.0),
        FrameTiming(2, 1, 4, 5, 14, 2.0, (("expand", 2.0), ("gather", 3.0), ("capture_city", 4.0), ("defend_general", 5.0), ("intercept", 6.0), ("assemble", 7.0), ("total", 120.0)), 1.5, 124.0, (8.0, 9.0)),
    )
    result = ReplayResult(
        "id", "source", 19, 2, 2, 0, None, 0, 0, (), (), (), 0,
        (5.0, 120.0), (12, 14), timings, 1,
    )
    performance = summarize_replays((result,))["performance"]
    assert performance["warmup_frames_per_replay"] == 1
    assert performance["warmed_decision_frames"] == 1
    assert performance["core_generation_ms"]["max"] == 120.0
    assert performance["slow_frame_diagnostics"] == [{
        "turn": 2, "player_id": 1, "height": 4, "width": 5,
        "candidate_count": 14, "core_generation_ms": 120.0,
        "repeat_core_generation_ms": [8.0, 9.0],
    }]


def test_performance_gate_uses_quantiles_and_reports_raw_maximum() -> None:
    summary = summarize_replays((ReplayResult(
        "id", "source", 19, 2, 2, 0, None, 0, 0, (), (), (), 0,
        (5.0, 20.0), (12, 14), (
            FrameTiming(1, 0, 4, 5, 12, 1.0, (("expand", 1.0), ("gather", 1.0), ("capture_city", 1.0), ("defend_general", 1.0), ("intercept", 1.0), ("assemble", 1.0), ("total", 5.0)), 0.5, 7.0),
            FrameTiming(2, 1, 4, 5, 14, 2.0, (("expand", 2.0), ("gather", 3.0), ("capture_city", 4.0), ("defend_general", 5.0), ("intercept", 6.0), ("assemble", 7.0), ("total", 120.0)), 1.5, 124.0, (8.0, 9.0)),
        ), 1,
    ),))
    gate = performance_gate(summary)
    assert gate["passed"] is False
    assert gate["raw_max_ms"] == 120.0
    assert gate["checks"]["core_p95_under_15ms"] is False


def test_performance_gate_rejects_any_stable_repeat_failure() -> None:
    summary = {
        "performance": {
            "core_generation_ms": {"p95": 1.0, "p99": 2.0, "max": 120.0},
            "slow_frame_rate": 0.00001,
            "stable_slow_frame_count": 1,
        }
    }
    gate = performance_gate(summary)
    assert gate["passed"] is False
    assert gate["checks"]["stable_slow_frames_zero"] is False


def test_semantic_tool_exposes_top_level_performance_gate(monkeypatch, tmp_path) -> None:
    class Selection:
        selected = ()
        selected_per_version = ()
        quarantined = ()
        duplicate_ids = 0

    monkeypatch.setattr(_SEMANTIC_TOOL, "select_versioned_replays", lambda *args, **kwargs: Selection())
    monkeypatch.setattr(_SEMANTIC_TOOL, "summarize_replays", lambda results: {
        "performance": {"core_generation_ms": {"p95": 1.0, "p99": 2.0, "max": 3.0}, "slow_frame_rate": 0.0, "stable_slow_frame_rate": 0.0},
        "semantic_divergences": 0,
    })
    monkeypatch.setattr(_SEMANTIC_TOOL, "run_replay", lambda *args, **kwargs: ())
    report = _SEMANTIC_TOOL.run_semantic_set(tmp_path, tmp_path, node_executable="node", oracle_script="oracle", game_js="game")
    assert report["performance_gate"]["passed"] is True


def test_semantic_cache_selection_and_fingerprint_are_written(monkeypatch, tmp_path) -> None:
    class Selection:
        selected = ()
        selected_per_version = ()
        quarantined = ()
        duplicate_ids = 0

    monkeypatch.setattr(_SEMANTIC_TOOL, "select_versioned_replays", lambda *args, **kwargs: Selection())
    monkeypatch.setattr(_SEMANTIC_TOOL, "summarize_replays", lambda results: {
        "performance": {"core_generation_ms": {"p95": 1.0, "p99": 2.0, "max": 3.0}, "slow_frame_rate": 0.0, "stable_slow_frame_rate": 0.0},
        "semantic_divergences": 0,
    })
    monkeypatch.setattr(_SEMANTIC_TOOL, "run_replay", lambda *args, **kwargs: ())
    report = _SEMANTIC_TOOL.run_semantic_set(
        tmp_path, tmp_path, node_executable="node", oracle_script="oracle", game_js="game",
        cache_root=tmp_path / "parts",
    )
    selection = json.loads((tmp_path / "parts" / "selection.json").read_text(encoding="utf-8"))
    assert selection["selection_sha256"] == report["selection_sha256"]
    assert report["cache_fingerprint"]["sha256"]
    assert all(
        not str(value).startswith("missing:")
        for key, value in report["cache_fingerprint"]["files"].items()
        if key.startswith("code:")
    )


def test_semantic_cache_rejects_selection_drift(monkeypatch, tmp_path) -> None:
    class Selection:
        selected = ()
        selected_per_version = ()
        quarantined = ()
        duplicate_ids = 0

    monkeypatch.setattr(_SEMANTIC_TOOL, "select_versioned_replays", lambda *args, **kwargs: Selection())
    monkeypatch.setattr(_SEMANTIC_TOOL, "summarize_replays", lambda results: {"performance": {"core_generation_ms": {"p95": 1.0, "p99": 2.0, "max": 3.0}, "slow_frame_rate": 0.0, "stable_slow_frame_rate": 0.0}, "semantic_divergences": 0})
    monkeypatch.setattr(_SEMANTIC_TOOL, "run_replay", lambda *args, **kwargs: ())
    cache = tmp_path / "parts"
    _SEMANTIC_TOOL.run_semantic_set(tmp_path, tmp_path, node_executable="node", oracle_script="oracle", game_js="game", cache_root=cache)
    (cache / "selection.json").write_text('{"schema":2,"items":[{"replay_id":"changed"}],"selection_sha256":"bad"}', encoding="utf-8")
    with pytest.raises(ReplayError, match="selection_drift"):
        _SEMANTIC_TOOL.run_semantic_set(tmp_path, tmp_path, node_executable="node", oracle_script="oracle", game_js="game", cache_root=cache)


def test_terminal_normalization_scales_loser_land_not_captured_general() -> None:
    prior = create_initial_state(jnp.asarray([[1, 0, 2]], dtype=jnp.int32))
    prior = prior._replace(
        armies=jnp.asarray([[8, 5, 2]], dtype=jnp.int32),
        ownership=jnp.asarray(
            [[[True, True, False]], [[False, False, True]]]
        ),
        ownership_neutral=jnp.asarray([[False, False, False]]),
    )
    terminal = prior._replace(
        winner=jnp.int32(1),
        time=jnp.int32(1),
        armies=jnp.asarray([[3, 5, 1]], dtype=jnp.int32),
        ownership=jnp.asarray(
            [[[False, False, False]], [[True, True, True]]]
        ),
    )

    normalized = _normalize_v19_terminal(
        prior,
        terminal,
        [PrimitiveAction.pass_turn(), PrimitiveAction.pass_turn()],
    )
    assert normalized.armies.tolist() == [[3, 3, 1]]
    assert int(game.get_info(normalized).winner) == 1


def test_terminal_normalization_applies_even_turn_recruitment() -> None:
    prior = create_initial_state(jnp.asarray([[1, 2]], dtype=jnp.int32))
    terminal = prior._replace(
        winner=jnp.int32(1),
        time=jnp.int32(2),
        ownership=jnp.asarray(
            [[[False, False]], [[True, True]]]
        ),
        armies=jnp.asarray([[4, 7]], dtype=jnp.int32),
    )

    normalized = _normalize_v19_terminal(
        prior,
        terminal,
        [PrimitiveAction.pass_turn(), PrimitiveAction.pass_turn()],
    )
    assert normalized.armies.tolist() == [[5, 8]]


def test_terminal_normalization_scales_loser_same_turn_capture() -> None:
    prior = create_initial_state(jnp.asarray([[1, 0, 0, 2]], dtype=jnp.int32))
    prior = prior._replace(
        time=jnp.int32(1),
        armies=jnp.asarray([[2, 60, 2, 1]], dtype=jnp.int32),
        ownership=jnp.asarray(
            [
                [[True, True, False, False]],
                [[False, False, False, True]],
            ]
        ),
        ownership_neutral=jnp.asarray([[False, False, True, False]]),
    )
    terminal = prior._replace(
        winner=jnp.int32(1),
        armies=jnp.asarray([[1, 1, 57, 1]], dtype=jnp.int32),
        ownership=jnp.asarray(
            [
                [[False, False, False, False]],
                [[True, True, True, True]],
            ]
        ),
    )
    actions = [
        PrimitiveAction(False, 0, 1, Direction.RIGHT),
        PrimitiveAction.pass_turn(),
    ]

    normalized = _normalize_v19_terminal(prior, terminal, actions)
    assert normalized.armies.tolist()[0][2] == 29
