from __future__ import annotations

import gzip
from hashlib import sha256
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from wrmbot.labels import (
    collect_teacher_replays,
    export_teacher_labels,
    iter_teacher_examples,
    summarize_teacher_coverage,
    TeacherReplay,
)
from wrmbot import CellView, Direction, PrimitiveAction, RuleInput, Terrain, compute_observable_actions
from wrmbot.labels import _is_visible_defense_or_intercept
from wrmbot.replay import ReplayError


_TOOL_PATH = Path(__file__).parents[1] / "tools" / "verify_aj_checkpoint.py"
_TOOL_SPEC = spec_from_file_location("verify_aj_checkpoint", _TOOL_PATH)
assert _TOOL_SPEC is not None and _TOOL_SPEC.loader is not None
_TOOL = module_from_spec(_TOOL_SPEC)
_TOOL_SPEC.loader.exec_module(_TOOL)


def replay(replay_id: str, names: list[str], version: int = 19) -> dict[str, object]:
    return {
        "version": version,
        "id": replay_id,
        "generals": [0, 3],
        "usernames": names,
        "teams": None,
        "afks": [],
        "mapWidth": 2,
        "mapHeight": 2,
        "moves": [],
    }


def v3_fields() -> dict[str, object]:
    return {
        "ruleset_epoch": "modern-standard-1v1",
        "map_generation_epoch": "unknown_map_epoch",
        "replay_started_ms": None,
        "version_audit_sha256": "a" * 64,
        "exporter_fingerprint": "b" * 64,
        "teacher_provenance_sha256": "c" * 64,
        "teacher_registry_sha256": "d" * 64,
    }


def test_collect_teacher_replays_tags_deduplicates_and_identity_splits(tmp_path) -> None:
    decoded, meta = tmp_path / "decoded", tmp_path / "meta"
    decoded.mkdir(); meta.mkdir()
    for source, payload in (
        ("antiaj_human", replay("same", ["Human", "Average Joe"])),
        ("averagejoe", replay("same", ["Human", "Average Joe"])),
        ("imsrry_S40", replay("s40", ["im srry..", "other"])),
    ):
        folder = decoded / source; folder.mkdir()
        (folder / f"{payload['id']}.gioreplay").write_text(json.dumps(payload), encoding="utf-8")
        (meta / f"queue_{source}.json").write_text(json.dumps([{"id": payload["id"], "done": True}]), encoding="utf-8")
    (meta / "antiaj_whitelist.json").write_text(json.dumps([{"id": "same", "winner": "Human"}]), encoding="utf-8")
    (meta / "verified_pool.json").write_text("{}", encoding="utf-8")

    teachers, skipped = collect_teacher_replays(decoded, meta_root=meta)
    assert [(item.replay_id, item.teacher_role, item.source_tags) for item in teachers] == [
        ("s40", "im_srry", ("imsrry_S40",)),
        ("same", "anti_aj_human", ("antiaj_human", "averagejoe")),
    ]
    assert dict(skipped) == {}
    assert teachers[1].split == collect_teacher_replays(decoded, meta_root=meta)[0][1].split


def test_collect_teacher_replays_accepts_audited_modern_version(tmp_path) -> None:
    decoded, meta = tmp_path / "decoded", tmp_path / "meta"
    folder = decoded / "averagejoe"
    folder.mkdir(parents=True); meta.mkdir()
    payload = replay("legacy", ["Average Joe", "other"], version=18)
    (folder / "legacy.gioreplay").write_text(json.dumps(payload), encoding="utf-8")
    (meta / "queue_averagejoe.json").write_text(
        json.dumps([{"id": "legacy", "done": True}]), encoding="utf-8"
    )
    (meta / "antiaj_whitelist.json").write_text("[]", encoding="utf-8")
    (meta / "verified_pool.json").write_text("{}", encoding="utf-8")

    teachers, skipped = collect_teacher_replays(decoded, meta_root=meta)
    assert [(item.replay_id, item.teacher_role, item.teacher_player) for item in teachers] == [
        ("legacy", "averagejoe", 0),
    ]
    assert dict(skipped) == {}


def test_collect_teacher_replays_accepts_discovery_only_championship_queue(tmp_path) -> None:
    decoded, meta = tmp_path / "decoded", tmp_path / "meta"
    folder = decoded / "champions_锦标赛"
    folder.mkdir(parents=True); meta.mkdir(parents=True)
    payload = replay("champ", ["verified-champion-fixture", "other"], version=19)
    (folder / "champ.gioreplay").write_text(json.dumps(payload), encoding="utf-8")
    (meta / "queue_champions_锦标赛.json").write_text(
        json.dumps([{"id": "champ", "done": True}]), encoding="utf-8"
    )
    (meta / "verified_pool.json").write_text(
        json.dumps({"verified-champion-fixture": {}}), encoding="utf-8"
    )
    teachers, skipped = collect_teacher_replays(decoded, meta_root=meta)
    assert [(item.replay_id, item.teacher_role, item.teacher_player) for item in teachers] == [
        ("champ", "champion_human", 0),
    ]
    assert teachers[0].championship_evidence_status == "discovery_only"
    assert dict(skipped) == {}


def test_championship_queue_preserves_verified_and_discovery_evidence(tmp_path) -> None:
    decoded, meta = tmp_path / "decoded", tmp_path / "meta"
    folder = decoded / "champions_锦标赛"
    folder.mkdir(parents=True); meta.mkdir(parents=True)
    for replay_id in ("verified", "discovery"):
        payload = replay(replay_id, ["verified-champion-fixture", "other"])
        (folder / f"{replay_id}.gioreplay").write_text(json.dumps(payload), encoding="utf-8")
    (meta / "queue_champions_锦标赛.json").write_text(
        json.dumps([
            {"id": "verified", "done": True},
            {"id": "discovery", "done": True},
        ]), encoding="utf-8"
    )
    (meta / "official_championship_replays.json").write_text(
        json.dumps({"schema_version": 1, "events": {"S44": {"replay_ids": ["verified"]}}}),
        encoding="utf-8",
    )
    (meta / "verified_pool.json").write_text(
        json.dumps({"verified-champion-fixture": {}}), encoding="utf-8"
    )
    teachers, skipped = collect_teacher_replays(decoded, meta_root=meta)
    evidence = {
        item.replay_id: item.championship_evidence_status for item in teachers
    }
    assert evidence == {
        "discovery": "discovery_only",
        "verified": "official_replay_id_verified",
    }
    assert dict(skipped) == {}


def test_anonymous_championship_exports_both_player_views(tmp_path) -> None:
    decoded, meta = tmp_path / "decoded", tmp_path / "meta"
    folder = decoded / "champions_쏩깃힙"
    folder.mkdir(parents=True); meta.mkdir(parents=True)
    payload = replay("anonymous", ["unknown-a", "unknown-b"])
    (folder / "anonymous.gioreplay").write_text(json.dumps(payload), encoding="utf-8")
    (meta / "queue_champions_쏩깃힙.json").write_text(
        json.dumps([{"id": "anonymous", "done": True}]), encoding="utf-8"
    )
    (meta / "verified_pool.json").write_text("{}", encoding="utf-8")
    teachers, skipped = collect_teacher_replays(decoded, meta_root=meta)
    assert [(item.teacher_role, item.teacher_player) for item in teachers] == [
        ("championship_anonymous", 0), ("championship_anonymous", 1)
    ]
    assert teachers[0].teacher_provenance_sha256 != teachers[1].teacher_provenance_sha256
    assert dict(skipped) == {}


def test_label_export_isolates_failure_and_resumes_sidecars(tmp_path, monkeypatch) -> None:
    import wrmbot.labels as labels_module

    decoded = tmp_path / "decoded"
    meta = tmp_path / "meta"
    decoded.mkdir()
    meta.mkdir()
    bad_path = decoded / "bad.gioreplay"
    good_path = decoded / "good.gioreplay"
    bad_path.write_bytes(b"bad-input")
    good_path.write_bytes(b"good-input")

    def make_teacher(replay_id: str, path: Path, provenance: str) -> TeacherReplay:
        return TeacherReplay(
            replay_id=replay_id,
            path=path,
            source_tags=("averagejoe",),
            teacher_role="averagejoe",
            teacher_player=0,
            teacher_name="Average Joe",
            split="train",
            version=19,
            teacher_provenance_sha256=provenance,
        )

    teachers = (
        make_teacher("bad", bad_path, "1" * 64),
        make_teacher("good", good_path, "2" * 64),
    )
    monkeypatch.setattr(
        labels_module,
        "collect_teacher_replays",
        lambda *args, **kwargs: (teachers, ()),
    )
    monkeypatch.setattr(
        labels_module,
        "load_version_audit",
        lambda path: {"sha256": "a" * 64},
    )
    monkeypatch.setattr(labels_module, "_exporter_fingerprint", lambda *args: "b" * 64)
    monkeypatch.setattr(labels_module, "_teacher_registry_sha256", lambda *args: "c" * 64)
    build_calls: list[str] = []
    fail_bad = True

    def build(teacher, raw_input, **kwargs):
        build_calls.append(teacher.replay_id)
        if teacher.replay_id == "bad" and fail_bad:
            raise ReplayError("replay_did_not_terminate", teacher.replay_id)
        payload = b"good-shard"
        metadata = {
            "replay_id": teacher.replay_id,
            "replay_version": teacher.version,
            "ruleset_epoch": "modern-standard-1v1-v3",
            "map_generation_epoch": "unknown_map_epoch",
            "replay_started_ms": None,
            "version_audit_sha256": kwargs["audit"]["sha256"],
            "exporter_fingerprint": kwargs["exporter_fingerprint"],
            "teacher_provenance_sha256": teacher.teacher_provenance_sha256,
            "teacher_registry_sha256": kwargs["teacher_registry_sha256"],
            "source_tags": teacher.source_tags,
            "teacher_role": teacher.teacher_role,
            "teacher_name": teacher.teacher_name,
            "teacher_player_id": teacher.teacher_player,
            "championship_evidence_status": teacher.championship_evidence_status,
            "split": teacher.split,
            "input_sha256": sha256(raw_input).hexdigest(),
            "content_sha256": sha256(payload).hexdigest(),
            "frames": 1,
        }
        return payload, metadata

    monkeypatch.setattr(labels_module, "_build_teacher_shard", build)
    output = tmp_path / "labels"
    first = export_teacher_labels(decoded, output, meta_root=meta)
    assert first.replays == 2
    assert first.frames == 1
    assert build_calls == ["bad", "good"]
    first_manifest_bytes = (output / "manifest.json").read_bytes()
    first_manifest = json.loads(first_manifest_bytes)
    assert first_manifest["failure_counts"] == {"replay_did_not_terminate": 1}
    assert [item["replay_id"] for item in first_manifest["failed_replays"]] == ["bad"]
    failure_sidecar = output / first_manifest["failed_replays"][0]["failure_sidecar"]
    assert failure_sidecar.is_file()
    labels_module._label_shards(output)

    build_calls.clear()
    monkeypatch.setattr(
        labels_module,
        "_build_teacher_shard",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("cache miss")),
    )
    second = export_teacher_labels(decoded, output, meta_root=meta)
    assert build_calls == []
    assert (output / "manifest.json").read_bytes() == first_manifest_bytes
    assert second.manifest_sha256 == first.manifest_sha256

    fail_bad = False
    monkeypatch.setattr(labels_module, "_exporter_fingerprint", lambda *args: "d" * 64)
    monkeypatch.setattr(labels_module, "_build_teacher_shard", build)
    export_teacher_labels(decoded, output, meta_root=meta)
    final_manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert final_manifest["failed_replays"] == []
    assert final_manifest["failure_counts"] == {}
    assert not failure_sidecar.exists()


def test_coverage_report_separates_roles_and_preserves_zero_counts(tmp_path) -> None:
    records = (
        {
            "schema_version": 3, **v3_fields(), "teacher_role": "averagejoe",
            "teacher_action": [0, 0, 0, 3, 0],
            "candidates": [
                {"id": "expand", "type": "expand"},
                {"id": "gather", "type": "gather"},
            ],
            "matched_candidate_ids": ["expand"], "free_action_target": False,
            "high_confidence": {
                "capture_city": {"qualified": False, "reason": "teacher_not_direct_city_capture", "candidate_match": False},
                "defense_intercept": {"qualified": False, "reason": "teacher_not_visible_defense_or_intercept", "candidate_match": False},
            },
        },
        {
            "schema_version": 3, **v3_fields(), "teacher_role": "anti_aj_human",
            "teacher_action": [0, 1, 0, 3, 1],
            "candidates": [{"id": "defend", "type": "defend_general"}],
            "matched_candidate_ids": [], "free_action_target": True,
            "high_confidence": {
                "capture_city": {"qualified": False, "reason": "teacher_not_direct_city_capture", "candidate_match": False},
                "defense_intercept": {"qualified": False, "reason": "teacher_not_visible_defense_or_intercept", "candidate_match": False},
            },
        },
    )
    with gzip.open(tmp_path / "teacher-00000.jsonl.gz", "wt", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")

    report = summarize_teacher_coverage(tmp_path)
    assert report["averagejoe"]["action_kinds"] == {"full": 1, "split": 0, "pass": 0}
    assert report["averagejoe"]["candidate_counts"] == {
        "expand": 1, "gather": 1, "capture_city": 0, "defend_general": 0,
        "intercept": 0,
    }
    assert report["averagejoe"]["matched_frames"]["expand"] == 1
    assert report["anti_aj_human"]["free_action_targets"] == 1
    assert report["anti_aj_human"]["matched_frames"]["defend_general"] == 0


def test_coverage_report_fails_closed_for_bad_records(tmp_path) -> None:
    with gzip.open(tmp_path / "teacher-00000.jsonl.gz", "wt", encoding="utf-8") as handle:
        handle.write(json.dumps({"schema_version": 999}) + "\n")
    try:
        summarize_teacher_coverage(tmp_path)
    except ReplayError as error:
        assert error.reason == "unsupported_label_schema"
    else:
        raise AssertionError("invalid label schema must fail closed")


def test_manifest_shard_hash_mismatch_fails_closed(tmp_path) -> None:
    shard = tmp_path / "teacher-a.jsonl.gz"
    shard.write_bytes(b"not-a-valid-shard")
    (tmp_path / "manifest.json").write_text(json.dumps({
        "schema_version": 3,
        "manifest_schema_version": 1,
        "version_audit_sha256": "a" * 64,
        "exporter_fingerprint": "b" * 64,
        "teacher_registry_sha256": "d" * 64,
        "contract_schema_version": 3,
        "frames": 0,
        "shards": [shard.name],
        "replays": [{
            "shard": shard.name, "replay_id": "a", "input_sha256": "c" * 64,
            "content_sha256": "d" * 64, "version_audit_sha256": "a" * 64,
            "exporter_fingerprint": "b" * 64, "teacher_provenance_sha256": "c" * 64,
            "teacher_registry_sha256": "d" * 64, "frames": 0,
        }],
    }), encoding="utf-8")
    try:
        tuple(iter_teacher_examples(tmp_path))
    except ReplayError as error:
        assert error.reason == "label_shard_hash_mismatch"
    else:
        raise AssertionError("manifest hash mismatch must fail closed")


def test_manifest_provenance_mismatch_fails_closed(tmp_path) -> None:
    shard = tmp_path / "teacher-a.jsonl.gz"
    shard.write_bytes(b"payload")
    content_sha = sha256(shard.read_bytes()).hexdigest()
    (tmp_path / "teacher-a.meta.json").write_text(json.dumps({
        "replay_id": "a", "input_sha256": "c" * 64,
        "content_sha256": content_sha, "version_audit_sha256": "a" * 64,
        "exporter_fingerprint": "b" * 64, "teacher_provenance_sha256": "c" * 64,
        "teacher_registry_sha256": "d" * 64, "frames": 0,
    }), encoding="utf-8")
    (tmp_path / "manifest.json").write_text(json.dumps({
        "schema_version": 3, "manifest_schema_version": 1, "version_audit_sha256": "a" * 64,
        "exporter_fingerprint": "b" * 64, "teacher_registry_sha256": "d" * 64, "contract_schema_version": 3,
        "frames": 0, "shards": [shard.name], "replays": [{
            "shard": shard.name, "replay_id": "a", "input_sha256": "c" * 64,
            "content_sha256": content_sha, "version_audit_sha256": "e" * 64,
            "exporter_fingerprint": "b" * 64, "teacher_provenance_sha256": "c" * 64,
            "teacher_registry_sha256": "d" * 64, "frames": 0,
        }],
    }), encoding="utf-8")
    try:
        tuple(iter_teacher_examples(tmp_path))
    except ReplayError as error:
        assert error.reason == "manifest_audit_mismatch"
    else:
        raise AssertionError("manifest provenance mismatch must fail closed")


def test_legacy_manifest_schema_is_rejected(tmp_path) -> None:
    (tmp_path / "manifest.json").write_text(json.dumps({
        "schema_version": 2, "shards": [], "replays": [], "frames": 0,
    }), encoding="utf-8")
    try:
        tuple(iter_teacher_examples(tmp_path))
    except ReplayError as error:
        assert error.reason == "unsupported_label_manifest_schema"
    else:
        raise AssertionError("legacy label manifest must fail closed")


def test_high_confidence_defense_requires_near_general_corridor() -> None:
    board = ((
        CellView(Terrain.GENERAL, 0, 9, True),
        CellView(Terrain.LAND, 0, 3, True),
        CellView(Terrain.LAND, 0, 3, True),
        CellView(Terrain.LAND, 0, 3, True),
        CellView(Terrain.LAND, 0, 3, True),
        CellView(Terrain.LAND, 0, 3, True),
        CellView(Terrain.LAND, 0, 3, True),
        CellView(Terrain.LAND, 1, 12, True),
    ),)
    state = RuleInput(5, 0, board, compute_observable_actions(board, 0))
    assert _is_visible_defense_or_intercept(
        state, PrimitiveAction(False, 0, 2, Direction.LEFT)
    )
    assert not _is_visible_defense_or_intercept(
        state, PrimitiveAction(False, 0, 6, Direction.LEFT)
    )


def test_averagejoe_checkpoint_manifest_requires_reproducible_provenance(tmp_path) -> None:
    root = tmp_path / "AverageJoe"
    config = root / "configs" / "custom" / "L_7d_gae90.yaml"
    config.parent.mkdir(parents=True); config.write_text("network: test\n", encoding="utf-8")
    checkpoint = tmp_path / "official.eqx"; checkpoint.write_bytes(b"approved-model")
    manifest = tmp_path / "official.manifest.json"
    manifest.write_text(json.dumps({
        "schema_version": "1", "source_url": "https://example.com/release",
        "license": "author permission", "config_path": "configs/custom/L_7d_gae90.yaml",
        "checkpoint_sha256": sha256(b"approved-model").hexdigest(),
    }), encoding="utf-8")

    result = _TOOL.validate_checkpoint_manifest(checkpoint, manifest, root)
    assert result["config_path"] == str(config.resolve())

    manifest.write_text(json.dumps({"schema_version": "1"}), encoding="utf-8")
    try:
        _TOOL.validate_checkpoint_manifest(checkpoint, manifest, root)
    except ValueError as error:
        assert str(error) == "manifest_missing_required_field"
    else:
        raise AssertionError("checkpoint provenance must fail closed")


def test_teacher_example_loader_preserves_multi_positive_and_free_action(tmp_path) -> None:
    records = (
        {
            "schema_version": 3, **v3_fields(), "replay_id": "a", "teacher_role": "averagejoe",
            "split": "train", "turn": 4, "player": 0, "outcome": 1,
            "teacher_action": [0, 0, 0, 3, 0],
            "candidates": [{"id": "one"}, {"id": "two"}],
            "matched_candidate_ids": ["one", "two"], "free_action_target": False,
            "high_confidence": {"capture_city": {"qualified": False, "reason": "teacher_not_direct_city_capture", "candidate_match": False}, "defense_intercept": {"qualified": False, "reason": "teacher_not_visible_defense_or_intercept", "candidate_match": False}},
        },
        {
            "schema_version": 3, **v3_fields(), "replay_id": "b", "teacher_role": "anti_aj_human",
            "split": "test", "turn": 5, "player": 1, "outcome": 0,
            "teacher_action": [0, 1, 0, 2, 1],
            "candidates": [{"id": "one"}],
            "matched_candidate_ids": [], "free_action_target": True,
            "high_confidence": {"capture_city": {"qualified": False, "reason": "teacher_not_direct_city_capture", "candidate_match": False}, "defense_intercept": {"qualified": False, "reason": "teacher_not_visible_defense_or_intercept", "candidate_match": False}},
        },
    )
    with gzip.open(tmp_path / "teacher-00000.jsonl.gz", "wt", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")

    examples = tuple(iter_teacher_examples(tmp_path))
    assert examples[0].positive_candidate_ids == ("one", "two")
    assert examples[0].free_action_target is False
    assert examples[1].teacher_action == (0, 1, 0, 2, 1)
    assert examples[1].free_action_target is True
    assert tuple(iter_teacher_examples(tmp_path, split="test")) == (examples[1],)


def test_teacher_registry_provenance_is_required_per_record(tmp_path) -> None:
    record = {
        "schema_version": 3, **v3_fields(), "replay_id": "a", "teacher_role": "averagejoe",
        "split": "train", "turn": 4, "player": 0, "outcome": 1,
        "teacher_action": [1, 0, 0, 0, 0], "candidates": [],
        "matched_candidate_ids": [], "free_action_target": False,
        "high_confidence": {
            "capture_city": {"qualified": False, "reason": "x", "candidate_match": False},
            "defense_intercept": {"qualified": False, "reason": "x", "candidate_match": False},
        },
    }
    record.pop("teacher_registry_sha256")
    with gzip.open(tmp_path / "teacher-00000.jsonl.gz", "wt", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    try:
        tuple(iter_teacher_examples(tmp_path))
    except ReplayError as error:
        assert error.reason == "invalid_teacher_registry_sha256"
    else:
        raise AssertionError("missing teacher registry provenance must fail closed")


def test_teacher_example_loader_rejects_unmarked_free_action(tmp_path) -> None:
    record = {
        "schema_version": 3, **v3_fields(), "replay_id": "a", "teacher_role": "averagejoe",
        "split": "train", "turn": 4, "player": 0, "outcome": 1,
        "teacher_action": [0, 0, 0, 3, 0], "candidates": [{"id": "one"}],
        "matched_candidate_ids": [], "free_action_target": False,
        "high_confidence": {"capture_city": {"qualified": False, "reason": "teacher_not_direct_city_capture", "candidate_match": False}, "defense_intercept": {"qualified": False, "reason": "teacher_not_visible_defense_or_intercept", "candidate_match": False}},
    }
    with gzip.open(tmp_path / "teacher-00000.jsonl.gz", "wt", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    try:
        tuple(iter_teacher_examples(tmp_path))
    except ReplayError as error:
        assert error.reason == "invalid_free_action_target"
    else:
        raise AssertionError("unmarked unmatched action must fail closed")
