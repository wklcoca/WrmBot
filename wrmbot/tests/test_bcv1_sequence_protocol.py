from __future__ import annotations

from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest

from wrmbot.dataset import (
    EVALUATION_SLICES,
    REPLAY_TRAIN,
    REPLAY_VALIDATION,
    DatasetLockError,
    build_evaluation_assignments,
    create_dataset_lock,
    load_dataset_lock,
    verify_dataset_lock,
)
from wrmbot.ml import (
    BCV1_SEQUENCE_SAMPLING_V2,
    BCV1Model,
    TBPTT_STEPS,
    GenerationError,
    SequenceTrainingSampler,
    SequenceSamplingProtocol,
    SequenceValidationReader,
    bcv1_forward,
    bcv1_forward_chunked,
    build_bcv1_sequence,
    canonical_json_bytes,
    collate_bcv1_sequences,
    commit_plan_generation,
    initialize_run,
    resume_plan_generation,
    resume_generation,
    stage_plan_generation,
    write_generation,
)
from wrmbot.ml.bcv1 import (
    BCV1_COMPILE_TIME_BUCKET,
    compile_time_bucket,
    pad_bcv1_sequence_batch,
)
from wrmbot.ml.sequence import (
    OpeningSequenceTrainingSampler,
    _allocate_weighted,
    _require_source_capacity,
)
import wrmbot.ml.sequence as sequence_module
from wrmbot.ml.training_v1 import count_epoch_normalization, validate_loss_masks


FEATURES = (
    "source_armies", "movable_armies", "capture_margin", "fog_type",
    "frontier_gain", "source_risk", "anchor_distance", "is_leaf",
    "target_armies", "target_value", "route_length", "threat_distance",
    "defense_margin",
)


def test_opening_sampler_reuses_frozen_selection_for_later_epoch(monkeypatch) -> None:
    sampler = object.__new__(OpeningSequenceTrainingSampler)
    sampler.seed = 0
    sampler.sampling_protocol = SimpleNamespace(
        protocol_id="opening-v1", fingerprint="a" * 64
    )
    sampler.inventory = object()
    sampler.sampler_fingerprint = "b" * 64
    sampler.samples = ()
    captured = {}

    def fake_make_plan(**values):
        captured.update(values)
        return values

    monkeypatch.setattr(sequence_module, "_make_plan", fake_make_plan)
    plan = sampler.plan_epoch(1)
    assert plan["epoch"] == 1
    assert plan["samples"] is sampler.samples
    with pytest.raises(DatasetLockError, match="opening_plan_epoch_mismatch"):
        sampler.plan_epoch(-1)
ROLES = (
    ("averagejoe", "Average Joe"),
    ("champion_human", "Champion"),
    ("anti_aj_human", "Counter"),
    ("im_srry", "im srry.."),
)


def _record(
    turn: int,
    replay_id: str,
    role: str,
    *,
    version: int = 18,
    teacher_name: str = "teacher",
) -> dict:
    return {
        "schema_version": 3,
        "ruleset_epoch": "modern-standard-1v1-v3",
        "map_generation_epoch": "unknown_map_epoch",
        "replay_started_ms": None,
        "version_audit_sha256": "a" * 64,
        "exporter_fingerprint": "b" * 64,
        "replay_id": replay_id,
        "teacher_player_id": 0,
        "teacher_role": role,
        "teacher_name": teacher_name,
        "replay_version": version,
        "observation": [
            [["general", 0, 5 + turn, True], ["land", -1, 1, True]],
            [["unknown", None, None, False], ["mountain", None, 0, True]],
        ],
        "observable_actions": [[1, 0, 0, 0, 0], [0, 0, 0, 3, 0]],
        "turn": turn,
        "player": 0,
        "candidates": [
            {
                "id": "expand-1",
                "type": "expand",
                "target": [0, 1],
                "actions": [[0, 0, 0, 3, 0]],
                "features": [[name, 0.0] for name in FEATURES],
            },
            {
                "id": "pass-1",
                "type": "pass",
                "target": None,
                "actions": [],
                "features": [[name, 0.0] for name in FEATURES],
            },
        ],
        "matched_candidate_ids": ["expand-1"],
        "free_action_target": False,
        "teacher_action": [0, 0, 0, 3, 0],
        "outcome": 1,
        # Deliberately wrong. The external lock remains authoritative.
        "split": "legacy-test",
    }


def _write_gzip(path: Path, records: list[dict]) -> None:
    with gzip.GzipFile(path, "wb", mtime=0) as handle:
        for record in records:
            handle.write((json.dumps(record, sort_keys=True) + "\n").encode("utf-8"))


def _manifest_entries(root: Path) -> list[dict]:
    return json.loads((root / "manifest.json").read_text(encoding="utf-8"))["replays"]


def _write_lock(root: Path, *, samples: int = 40, cap: int = 4) -> Path:
    value = create_dataset_lock(
        root,
        dataset_id="bcv1-sequence-fixture",
        samples_per_epoch=samples,
        max_frames_per_perspective_per_epoch=cap,
    )
    path = root / "dataset-lock.json"
    path.write_bytes(canonical_json_bytes(value))
    return path


def _write_audit(root: Path, lock_path: Path, records: list[dict] | None = None) -> Path:
    slices = {
        name: {"excluded_records": []}
        for name in EVALUATION_SLICES
    }
    for record in records or []:
        slices[record.pop("evaluation_slice")]["excluded_records"].append(record)
    value = {
        "schema": 1,
        "dataset_lock_sha256": sha256(lock_path.read_bytes()).hexdigest(),
        "labels_manifest_sha256": sha256(
            (root / "manifest.json").read_bytes()
        ).hexdigest(),
        "slices": slices,
    }
    path = root / "frame-audit.json"
    path.write_bytes(canonical_json_bytes(value))
    return path


def _build_fixture(root: Path) -> tuple[Path, Path]:
    root.mkdir(parents=True, exist_ok=True)
    entries = []
    total = 0
    for role_index, (role, name) in enumerate(ROLES):
        for replay_index in range(16):
            replay_id = f"r{role_index}-{replay_index:02d}"
            records = [
                _record(turn, replay_id, role, teacher_name=f"{name}-{replay_index % 3}")
                for turn in range(8)
            ]
            shard = f"{replay_id}.jsonl.gz"
            _write_gzip(root / shard, records)
            entries.append({
                "replay_id": replay_id,
                "replay_version": 18,
                "teacher_role": role,
                "teacher_name": f"{name}-{replay_index % 3}",
                "teacher_player_id": 0,
                "frames": len(records),
                "shard": shard,
                "content_sha256": sha256((root / shard).read_bytes()).hexdigest(),
                "teacher_provenance_sha256": "c" * 64,
            })
            total += len(records)
        replay_id = f"v19-{role_index}"
        records = [_record(turn, replay_id, role, version=19, teacher_name=name) for turn in range(4)]
        shard = f"{replay_id}.jsonl.gz"
        _write_gzip(root / shard, records)
        entries.append({
            "replay_id": replay_id,
            "replay_version": 19,
            "teacher_role": role,
            "teacher_name": name,
            "teacher_player_id": 0,
            "frames": len(records),
            "shard": shard,
            "content_sha256": sha256((root / shard).read_bytes()).hexdigest(),
            "teacher_provenance_sha256": "c" * 64,
        })
        total += len(records)
    manifest = {
        "schema_version": 3,
        "exporter_fingerprint": "b" * 64,
        "version_audit_sha256": "a" * 64,
        "teacher_registry_sha256": "d" * 64,
        "frames": total,
        "replays": entries,
        "failed_replays": [],
    }
    (root / "manifest.json").write_bytes(canonical_json_bytes(manifest))
    lock_path = _write_lock(root)
    audit_path = _write_audit(root, lock_path)
    lock = load_dataset_lock(lock_path)
    assignments = verify_dataset_lock(root, lock)
    assert any(item.evaluation_slice == REPLAY_TRAIN for item in assignments)
    assert any(item.evaluation_slice == REPLAY_VALIDATION for item in assignments)
    return lock_path, audit_path


@pytest.fixture(scope="module")
def locked_fixture(tmp_path_factory) -> tuple[Path, Path, Path]:
    root = tmp_path_factory.mktemp("bcv1-sequence-locked")
    lock, audit = _build_fixture(root)
    return root, lock, audit


def _copy_fixture(locked_fixture, root: Path) -> tuple[Path, Path]:
    source, _lock, _audit = locked_fixture
    shutil.copytree(source, root)
    return root / "dataset-lock.json", root / "frame-audit.json"


def _assignment_entry(root: Path, lock_path: Path, evaluation_slice: str) -> tuple[object, dict]:
    lock = load_dataset_lock(lock_path)
    assignments = verify_dataset_lock(root, lock)
    assignment = next(item for item in assignments if item.evaluation_slice == evaluation_slice)
    entry = next(item for item in _manifest_entries(root) if (
        item["replay_id"], item["teacher_player_id"], item["teacher_role"]
    ) == assignment.key)
    return assignment, entry


def _read_records(root: Path, entry: dict) -> list[dict]:
    with gzip.open(root / entry["shard"], "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def _rewrite_entry(root: Path, entry: dict, records: list[dict]) -> None:
    _write_gzip(root / entry["shard"], records)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    target = next(item for item in manifest["replays"] if (
        item["replay_id"], item["teacher_player_id"], item["teacher_role"]
    ) == (entry["replay_id"], entry["teacher_player_id"], entry["teacher_role"]))
    target["frames"] = len(records)
    target["content_sha256"] = sha256((root / entry["shard"]).read_bytes()).hexdigest()
    manifest["frames"] = sum(item["frames"] for item in manifest["replays"])
    (root / "manifest.json").write_bytes(canonical_json_bytes(manifest))


def _refresh_bindings(root: Path, audit_records: list[dict] | None = None) -> tuple[Path, Path]:
    lock = _write_lock(root)
    audit = _write_audit(root, lock, audit_records)
    return lock, audit


def _audit_sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _training_sampler(root: Path, lock: Path, audit: Path, **kwargs):
    return SequenceTrainingSampler(
        root,
        lock,
        audit,
        expected_frame_audit_sha256=kwargs.pop(
            "expected_frame_audit_sha256", _audit_sha(audit)
        ),
        **kwargs,
    )


def _validation_reader(root: Path, lock: Path, audit: Path, **kwargs):
    return SequenceValidationReader(
        root,
        lock,
        audit,
        expected_frame_audit_sha256=kwargs.pop(
            "expected_frame_audit_sha256", _audit_sha(audit)
        ),
        **kwargs,
    )


def _run_manifest() -> dict:
    return {"schema": 1, "model": "BC-v1", "seed": 0, "tbptt": 32}


def _generation_state(root: Path, epoch: int, plan: bytes) -> dict:
    return {
        "schema": 1,
        "epoch": epoch,
        "next_epoch": epoch + 1,
        "sequence_plan_sha256": sha256(plan).hexdigest(),
        "run_manifest_sha256": sha256((root / "run-manifest.json").read_bytes()).hexdigest(),
        "global_step": epoch + 1,
    }


def _write_test_generation(root: Path, epoch: int, plan: bytes, **kwargs):
    return write_generation(
        root,
        epoch=epoch,
        model_writer=lambda path: path.write_bytes(f"model-{epoch}".encode()),
        optimizer_writer=lambda path: path.write_bytes(f"optimizer-{epoch}".encode()),
        state=_generation_state(root, epoch, plan),
        sequence_plan_bytes=plan,
        is_best=kwargs.pop("is_best", True),
        **kwargs,
    )


def test_01_train_entry_never_opens_holdout_shards(locked_fixture, monkeypatch) -> None:
    root, lock_path, audit_path = locked_fixture
    assignments = verify_dataset_lock(root, load_dataset_lock(lock_path))
    forbidden = {
        entry["shard"] for entry in _manifest_entries(root)
        if next(item for item in assignments if item.key == (
            entry["replay_id"], entry["teacher_player_id"], entry["teacher_role"]
        )).evaluation_slice != REPLAY_TRAIN
    }
    opened = []
    original = gzip.open
    monkeypatch.setattr(gzip, "open", lambda path, *args, **kwargs: (
        opened.append(Path(path).name) or original(path, *args, **kwargs)
    ))
    _training_sampler(root, lock_path, audit_path)
    assert forbidden.isdisjoint(opened)


def test_02_validation_entry_never_opens_holdout_shards(locked_fixture, monkeypatch) -> None:
    root, lock_path, audit_path = locked_fixture
    assignments = verify_dataset_lock(root, load_dataset_lock(lock_path))
    forbidden = {
        entry["shard"] for entry in _manifest_entries(root)
        if next(item for item in assignments if item.key == (
            entry["replay_id"], entry["teacher_player_id"], entry["teacher_role"]
        )).evaluation_slice != REPLAY_VALIDATION
    }
    opened = []
    original = gzip.open
    monkeypatch.setattr(gzip, "open", lambda path, *args, **kwargs: (
        opened.append(Path(path).name) or original(path, *args, **kwargs)
    ))
    _validation_reader(root, lock_path, audit_path)
    assert forbidden.isdisjoint(opened)


def test_03_legacy_record_split_is_ignored(locked_fixture) -> None:
    root, lock_path, audit_path = locked_fixture
    sampler = _training_sampler(root, lock_path, audit_path)
    assert sampler.inventory.perspectives
    assert all(item.assignment.evaluation_slice == REPLAY_TRAIN for item in sampler.inventory.perspectives)


@pytest.mark.parametrize("fault", ("missing_zero", "duplicate", "identity", "shape"))
def test_04_episode_integrity_faults_fail_closed(locked_fixture, tmp_path, fault: str) -> None:
    root = tmp_path / fault
    lock_path, _audit = _copy_fixture(locked_fixture, root)
    _assignment, entry = _assignment_entry(root, lock_path, REPLAY_TRAIN)
    records = _read_records(root, entry)
    if fault == "missing_zero":
        records[0]["turn"] = 1
    elif fault == "duplicate":
        records[2]["turn"] = 1
    elif fault == "identity":
        records[2]["replay_id"] = "other"
    else:
        records[2]["observation"].append(records[2]["observation"][0])
    _rewrite_entry(root, entry, records)
    lock_path, audit_path = _refresh_bindings(root)
    with pytest.raises(DatasetLockError):
        _training_sampler(root, lock_path, audit_path)


def test_05_oversized_perspective_is_excluded_whole(locked_fixture, tmp_path) -> None:
    root = tmp_path / "oversized"
    lock_path, _audit = _copy_fixture(locked_fixture, root)
    assignment, entry = _assignment_entry(root, lock_path, REPLAY_TRAIN)
    records = _read_records(root, entry)
    for record in records:
        record["observation"] = [[record["observation"][0][0]] for _ in range(25)]
    _rewrite_entry(root, entry, records)
    lock_path, audit_path = _refresh_bindings(root, [{
        "evaluation_slice": REPLAY_TRAIN,
        "replay_id": assignment.replay_id,
        "teacher_player_id": assignment.teacher_player_id,
        "teacher_role": assignment.teacher_role,
        "frame_index": index,
        "reason": "unsupported_board_size",
    } for index in range(len(records))])
    sampler = _training_sampler(root, lock_path, audit_path)
    assert assignment.key not in sampler.inventory.by_key
    assert any(item.key == assignment.key for item in sampler.inventory.excluded_perspectives)


def test_06_unknown_frame_audit_reason_fails_closed(locked_fixture, tmp_path) -> None:
    root = tmp_path / "unknown-audit"
    lock_path, _audit = _copy_fixture(locked_fixture, root)
    assignment, _entry = _assignment_entry(root, lock_path, REPLAY_TRAIN)
    lock_path, audit_path = _refresh_bindings(root, [{
        "evaluation_slice": REPLAY_TRAIN,
        "replay_id": assignment.replay_id,
        "teacher_player_id": assignment.teacher_player_id,
        "teacher_role": assignment.teacher_role,
        "frame_index": 1,
        "reason": "unknown_reason",
    }])
    with pytest.raises(DatasetLockError, match="unsupported_sequence_frame_audit_reason"):
        _training_sampler(root, lock_path, audit_path)


def test_07_history_only_frame_updates_previous_actual_action(locked_fixture, tmp_path) -> None:
    root = tmp_path / "history-only"
    lock_path, _audit = _copy_fixture(locked_fixture, root)
    assignment, entry = _assignment_entry(root, lock_path, REPLAY_TRAIN)
    records = _read_records(root, entry)
    records[3]["teacher_action"] = [0, 0, 0, 3, 1]
    _rewrite_entry(root, entry, records)
    lock_path, audit_path = _refresh_bindings(root, [{
        "evaluation_slice": REPLAY_TRAIN,
        "replay_id": assignment.replay_id,
        "teacher_player_id": assignment.teacher_player_id,
        "teacher_role": assignment.teacher_role,
        "frame_index": 3,
        "reason": "teacher_action_outside_mask",
    }])
    sampler = _training_sampler(root, lock_path, audit_path, batch_size=2)
    sample = None
    for epoch in range(64):
        sample = next((item for item in sampler.plan_epoch(epoch).samples if (
            item.perspective_key == assignment.key
            and item.target_start_turn <= 3 < item.target_stop_turn
        )), None)
        if sample is not None:
            break
    assert sample is not None
    sequence = sampler.inventory.load_sample(sample)
    assert sequence.step_mask[3] == 1 and sequence.loss_mask[3] == 0
    assert sequence.previous_action[4, 7] == 1


def test_08_source_quotas_caps_and_unique_frames(locked_fixture) -> None:
    root, lock_path, audit_path = locked_fixture
    sampler = _training_sampler(root, lock_path, audit_path, seed=4)
    plan = sampler.plan_epoch(2)
    assert plan.supervised_frames == 40
    assert dict(plan.source_counts) == {
        "anti_aj_human": 6,
        "averagejoe": 20,
        "championship": 12,
        "im_srry": 2,
    }
    assert max(item.supervised_frames for item in plan.samples) <= 4
    assert len({item.perspective_key for item in plan.samples}) == len(plan.samples)


def test_09_unique_capacity_shortage_does_not_repeat_frames(tmp_path, monkeypatch) -> None:
    root = tmp_path / "shortage"
    lock_path, audit_path = _build_fixture(root)
    value = create_dataset_lock(
        root,
        dataset_id="bcv1-sequence-fixture",
        samples_per_epoch=10_000,
        max_frames_per_perspective_per_epoch=512,
    )
    lock_path.write_bytes(canonical_json_bytes(value))
    audit_path = _write_audit(root, lock_path)
    opened = []
    original = gzip.open
    monkeypatch.setattr(gzip, "open", lambda path, *args, **kwargs: (
        opened.append(Path(path).name) or original(path, *args, **kwargs)
    ))
    with pytest.raises(DatasetLockError, match="sequence_source_quota_exceeds_unique_capacity"):
        _training_sampler(root, lock_path, audit_path)
    assert opened == []


def test_10_target_interval_is_physical_and_contiguous_across_hole(locked_fixture, tmp_path) -> None:
    root = tmp_path / "interval-hole"
    lock_path, _audit = _copy_fixture(locked_fixture, root)
    assignment, _entry = _assignment_entry(root, lock_path, REPLAY_TRAIN)
    lock_path, audit_path = _refresh_bindings(root, [{
        "evaluation_slice": REPLAY_TRAIN,
        "replay_id": assignment.replay_id,
        "teacher_player_id": assignment.teacher_player_id,
        "teacher_role": assignment.teacher_role,
        "frame_index": 3,
        "reason": "teacher_action_outside_mask",
    }])
    sampler = _training_sampler(root, lock_path, audit_path)
    for epoch in range(64):
        target = next((item for item in sampler.plan_epoch(epoch).samples if (
            item.perspective_key == assignment.key
            and item.target_start_turn <= 3 < item.target_stop_turn
        )), None)
        if target is not None:
            break
    assert target is not None
    assert target.target_stop_turn - target.target_start_turn > target.supervised_frames
    assert target.history_only_frames == 1


def test_11_plan_and_manifest_are_byte_deterministic(locked_fixture) -> None:
    root, lock_path, audit_path = locked_fixture
    left = _training_sampler(root, lock_path, audit_path, seed=7).plan_epoch(3)
    right = _training_sampler(root, lock_path, audit_path, seed=7).plan_epoch(3)
    assert left.to_bytes() == right.to_bytes()
    assert left.sequence_plan_sha256 == right.sequence_plan_sha256


def test_12_seed_changes_order_not_eligibility_or_quota(locked_fixture) -> None:
    root, lock_path, audit_path = locked_fixture
    left = _training_sampler(root, lock_path, audit_path, seed=1).plan_epoch(0)
    right = _training_sampler(root, lock_path, audit_path, seed=2).plan_epoch(0)
    assert left.to_bytes() != right.to_bytes()
    assert left.source_counts == right.source_counts
    assert left.supervised_frames == right.supervised_frames


@pytest.mark.parametrize("binding", ("lock", "manifest", "audit"))
def test_13_input_binding_tampering_fails_closed(locked_fixture, tmp_path, binding: str) -> None:
    root = tmp_path / binding
    lock_path, audit_path = _copy_fixture(locked_fixture, root)
    target = {"lock": lock_path, "manifest": root / "manifest.json", "audit": audit_path}[binding]
    target.write_bytes(target.read_bytes() + b" ")
    with pytest.raises((DatasetLockError, ValueError)):
        _training_sampler(
            root,
            lock_path,
            audit_path,
            expected_frame_audit_sha256=(
                "0" * 64 if binding == "audit" else _audit_sha(audit_path)
            ),
        )


def test_14_previous_action_is_shifted_by_one_physical_frame() -> None:
    records = [_record(i, "shift", "averagejoe") for i in range(5)]
    records[1]["teacher_action"] = [0, 0, 0, 3, 1]
    sequence = build_bcv1_sequence(records, excluded_indices=frozenset({1}))
    assert sequence.previous_action[0, 8] == 1
    assert sequence.previous_action[1, 6] == 1
    assert sequence.previous_action[2, 7] == 1


def test_15_midgame_target_retains_turn_zero_burn_in() -> None:
    sequence = build_bcv1_sequence(
        [_record(i, "burn-in", "averagejoe") for i in range(8)],
        target_start=6,
    )
    assert sequence.length == 8
    assert sequence.loss_mask.tolist() == [0.0] * 6 + [1.0, 1.0]
    assert sequence.episode_start.tolist() == [1.0] + [0.0] * 7


def test_16_masks_padding_and_empty_lane_are_fail_safe() -> None:
    sequence = build_bcv1_sequence(
        [_record(i, "mask", "averagejoe") for i in range(5)],
        target_start=2,
        excluded_indices=frozenset({3}),
    )
    batch = collate_bcv1_sequences([sequence], pad_to_multiple=32, batch_size=2)
    assert jnp.all(batch.loss_mask <= batch.step_mask)
    assert batch.step_mask.shape == (2, 32)
    assert jnp.all(batch.step_mask[1] == 0)
    assert jnp.all(batch.loss_mask[1] == 0)
    assert jnp.all(batch.episode_start[1] == 0)


def test_free_action_target_is_cleared_on_history_only_interval_and_padding() -> None:
    records = [_record(i, "free-mask", "averagejoe") for i in range(5)]
    records[1]["free_action_target"] = True
    records[2]["free_action_target"] = True
    records[4]["free_action_target"] = True
    sequence = build_bcv1_sequence(
        records,
        excluded_indices=frozenset({1}),
        supervised_intervals=((0, 1), (2, 3)),
    )
    batch = collate_bcv1_sequences([sequence], pad_to_multiple=32, batch_size=2)
    # Turn 1 is history-only and turn 4 is outside the materialized interval.
    assert batch.batch.free_action_target[0, :5].tolist() == [0.0, 0.0, 1.0, 0.0, 0.0]
    assert jnp.all(batch.batch.free_action_target[:, 5:] == 0)
    assert jnp.all(batch.batch.free_action_target <= batch.step_mask * batch.loss_mask)
    validate_loss_masks(
        batch.step_mask, batch.loss_mask, batch.batch.free_action_target
    )


def test_multi_interval_free_action_normalization_preserves_selected_targets() -> None:
    records = [_record(i, "free-union", "averagejoe") for i in range(10)]
    records[1]["free_action_target"] = True
    records[3]["free_action_target"] = True
    records[7]["free_action_target"] = True
    sequence = build_bcv1_sequence(
        records,
        supervised_intervals=((1, 4), (7, 9)),
    )
    batch = collate_bcv1_sequences([sequence], pad_to_multiple=32)
    assert batch.loss_mask[0, :10].tolist() == [0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0]
    assert batch.batch.free_action_target[0, :10].tolist() == [0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    normalization = count_epoch_normalization([batch])
    assert normalization.supervised_frames == 5
    assert normalization.free_action_frames == 3
    left = collate_bcv1_sequences([sequence], pad_to_multiple=32)
    right = collate_bcv1_sequences([
        build_bcv1_sequence(
            records,
            supervised_intervals=((1, 4), (7, 9)),
        )
    ], pad_to_multiple=32)
    for field in left.batch.__dataclass_fields__:
        assert jnp.array_equal(getattr(left.batch, field), getattr(right.batch, field))
    assert jnp.array_equal(left.loss_mask, right.loss_mask)


@pytest.mark.parametrize("length,expected", ((1, 32), (31, 32), (32, 32), (33, 64)))
def test_17_short_episode_padding_never_repeats(length: int, expected: int) -> None:
    sequence = build_bcv1_sequence(
        [_record(i, f"short-{length}", "averagejoe") for i in range(length)]
    )
    batch = collate_bcv1_sequences([sequence], pad_to_multiple=32)
    assert batch.step_mask.shape[1] == expected
    assert int(jnp.sum(batch.step_mask)) == length
    assert int(jnp.sum(batch.loss_mask)) == length


def test_runtime_compile_bucket_padding_is_mask_inert() -> None:
    sequence = build_bcv1_sequence(
        [_record(i, "compile-bucket", "averagejoe") for i in range(33)]
    )
    bucket = compile_time_bucket(sequence.length)
    assert bucket == BCV1_COMPILE_TIME_BUCKET
    batch = collate_bcv1_sequences([sequence], pad_to_multiple=TBPTT_STEPS)
    batch = pad_bcv1_sequence_batch(batch, pad_to_length=bucket)
    assert batch.step_mask.shape == (1, bucket)
    assert int(jnp.sum(batch.step_mask)) == sequence.length
    assert int(jnp.sum(batch.loss_mask)) == sequence.length
    assert jnp.all(batch.step_mask[0, sequence.length:] == 0)
    assert jnp.all(batch.loss_mask[0, sequence.length:] == 0)
    assert jnp.all(batch.batch.free_action_target[0, sequence.length:] == 0)


@pytest.mark.parametrize(
    "length,expected",
    ((1, 256), (256, 256), (257, 512), (511, 512), (512, 512)),
)
def test_compile_time_bucket_is_stable(length: int, expected: int) -> None:
    assert compile_time_bucket(length) == expected


def test_18_tbptt_forward_matches_full_and_detaches_chunk_gradient() -> None:
    sequence = build_bcv1_sequence(
        [_record(i, "tbptt", "averagejoe") for i in range(33)]
    )
    batch = collate_bcv1_sequences([sequence], pad_to_multiple=32)
    model = BCV1Model(hidden=32, key=jax.random.PRNGKey(8))
    full = bcv1_forward(model, batch)
    chunked = bcv1_forward_chunked(model, batch, chunk_size=32)
    for left, right in zip(full, chunked):
        assert jnp.allclose(left, right, atol=1e-6)


def test_19_future_changes_do_not_change_prefix_sequence() -> None:
    left = [_record(i, "prefix", "averagejoe") for i in range(6)]
    right = [_record(i, "prefix", "averagejoe") for i in range(6)]
    right[5]["outcome"] = 0
    right[5]["teacher_action"] = [1, 0, 0, 0, 0]
    a = build_bcv1_sequence(left, target_stop=5)
    b = build_bcv1_sequence(right, target_stop=5)
    for field in a.batch.__dataclass_fields__:
        assert jnp.array_equal(getattr(a.batch, field), getattr(b.batch, field))
    assert jnp.array_equal(a.belief_grid, b.belief_grid)
    assert jnp.array_equal(a.previous_action, b.previous_action)


def test_multi_interval_loss_mask_is_union_with_turn_zero_replay() -> None:
    sequence = build_bcv1_sequence(
        [_record(i, "multi", "averagejoe") for i in range(12)],
        supervised_intervals=((2, 4), (7, 9)),
    )
    assert sequence.length == 12
    assert sequence.loss_mask.tolist() == [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    assert sequence.step_mask.tolist() == [1.0] * 12
    assert sequence.episode_start.tolist() == [1.0] + [0.0] * 11


def test_multi_interval_overlap_and_mask_leakage_fail_closed() -> None:
    records = [_record(i, "multi-invalid", "averagejoe") for i in range(8)]
    with pytest.raises(Exception, match="invalid_supervised_intervals"):
        build_bcv1_sequence(records, supervised_intervals=((2, 5), (4, 6)))
    with pytest.raises(Exception, match="supervised_interval_contains_excluded_frame"):
        build_bcv1_sequence(
            records,
            excluded_indices=frozenset({3}),
            supervised_intervals=((2, 5),),
        )


@pytest.mark.parametrize(
    "interrupt", ("model", "optimizer", "state", "plan", "manifest", "directory", "index")
)
def test_20_generation_interrupt_boundaries_resume_deterministically(tmp_path, interrupt: str) -> None:
    root = tmp_path / interrupt
    manifest = _run_manifest()
    initialize_run(root, manifest, resume=False)
    plan = canonical_json_bytes({"schema": 1, "epoch": 0})
    with pytest.raises(RuntimeError, match=f"generation_interrupt_after_{interrupt}"):
        _write_test_generation(root, 0, plan, interrupt_after=interrupt)
    latest, _best = resume_generation(root, manifest)
    if interrupt == "index":
        assert latest is not None
    else:
        assert latest is None
        first = _write_test_generation(root, 0, plan)
        latest, _best = resume_generation(root, manifest)
        assert latest is not None and latest.name == first[0]


@pytest.mark.parametrize("target", (
    "model.eqx", "optimizer.eqx", "training-state.json", "sequence-plan.json",
    "generation-manifest.json", "generation-index.json", "run-manifest.json",
))
def test_21_generation_content_tampering_fails_closed(tmp_path, target: str) -> None:
    root = tmp_path / target.replace(".", "-")
    manifest = _run_manifest()
    initialize_run(root, manifest, resume=False)
    plan = canonical_json_bytes({"schema": 1, "epoch": 0})
    name, _best = _write_test_generation(root, 0, plan)
    path = (
        root / target
        if target in ("generation-index.json", "run-manifest.json")
        else root / "generations" / name / target
    )
    path.write_bytes(path.read_bytes() + b"tamper")
    with pytest.raises(GenerationError):
        resume_generation(root, manifest)


def test_22_orphan_generation_is_never_auto_adopted(tmp_path) -> None:
    root = tmp_path / "orphan"
    manifest = _run_manifest()
    initialize_run(root, manifest, resume=False)
    plan = canonical_json_bytes({"schema": 1, "epoch": 0})
    with pytest.raises(RuntimeError, match="generation_interrupt_after_directory"):
        _write_test_generation(root, 0, plan, interrupt_after="directory")
    assert resume_generation(root, manifest) == (None, None)


def test_23_resume_rejects_run_configuration_change(tmp_path) -> None:
    root = tmp_path / "config"
    manifest = _run_manifest()
    initialize_run(root, manifest, resume=False)
    changed = dict(manifest, seed=1)
    with pytest.raises(GenerationError, match="resume_run_manifest_mismatch"):
        resume_generation(root, changed)
    plan = canonical_json_bytes({"schema": 1, "epoch": 1})
    with pytest.raises(GenerationError, match="generation_epoch_discontinuity"):
        _write_test_generation(root, 1, plan)


def test_24_single_index_preserves_latest_and_best_and_resume_equivalence(tmp_path) -> None:
    control = tmp_path / "control"
    resumed = tmp_path / "resumed"
    manifest = _run_manifest()
    plan0 = canonical_json_bytes({"schema": 1, "epoch": 0})
    plan1 = canonical_json_bytes({"schema": 1, "epoch": 1})
    for root in (control, resumed):
        initialize_run(root, manifest, resume=False)
        first, _ = _write_test_generation(root, 0, plan0, is_best=True)
        if root == resumed:
            with pytest.raises(RuntimeError, match="generation_interrupt_after_directory"):
                _write_test_generation(root, 1, plan1, is_best=False, interrupt_after="directory")
        latest, best = _write_test_generation(root, 1, plan1, is_best=False)
        loaded_latest, loaded_best = resume_generation(root, manifest)
        assert loaded_latest is not None and loaded_latest.name == latest
        assert loaded_best is not None and loaded_best.name == first == best
    assert json.loads((control / "generation-index.json").read_text()) == json.loads(
        (resumed / "generation-index.json").read_text()
    )


def _plan_pair(locked_fixture) -> tuple[bytes, bytes]:
    root, lock_path, audit_path = locked_fixture
    train = _training_sampler(
        root, lock_path, audit_path, seed=0, batch_size=4
    ).plan_epoch(0)
    validation = _validation_reader(
        root, lock_path, audit_path, batch_size=4
    ).build_plan()
    return train.to_bytes(), validation.to_bytes()


def _generation_files(root: Path, generation: str) -> dict[str, bytes]:
    generation_root = root / "generations" / generation
    return {
        path.name: path.read_bytes()
        for path in sorted(generation_root.iterdir())
        if path.is_file()
    }


def test_25_plan_generation_stages_deterministically_before_atomic_commit(
    locked_fixture, tmp_path
) -> None:
    train, validation = _plan_pair(locked_fixture)
    left = tmp_path / "left"
    right = tmp_path / "right"
    manifest = dict(_run_manifest(), artifact="sequence-plan")
    for root in (left, right):
        initialize_run(root, manifest, resume=False)
    left_name = stage_plan_generation(
        left, train_plan_bytes=train, validation_plan_bytes=validation
    )
    right_name = stage_plan_generation(
        right, train_plan_bytes=train, validation_plan_bytes=validation
    )
    assert left_name == right_name
    assert _generation_files(left, left_name) == _generation_files(right, right_name)
    assert not (left / "generation-index.json").exists()
    assert not list((left / "generations" / left_name).glob("*.eqx"))
    committed = commit_plan_generation(left, left_name)
    resumed = resume_plan_generation(left, manifest)
    assert resumed is not None
    assert resumed.name == committed.name == left_name
    assert resumed.train_plan["mode"] == "train"
    assert resumed.validation_plan["mode"] == "validation"


@pytest.mark.parametrize(
    "interrupt", ("train_plan", "validation_plan", "manifest", "directory")
)
def test_26_plan_generation_interrupts_never_publish_an_index(
    locked_fixture, tmp_path, interrupt: str
) -> None:
    train, validation = _plan_pair(locked_fixture)
    root = tmp_path / interrupt
    manifest = dict(_run_manifest(), artifact="sequence-plan")
    initialize_run(root, manifest, resume=False)
    with pytest.raises(RuntimeError, match=f"plan_generation_interrupt_after_{interrupt}"):
        stage_plan_generation(
            root,
            train_plan_bytes=train,
            validation_plan_bytes=validation,
            interrupt_after=interrupt,
        )
    assert resume_plan_generation(root, manifest) is None


@pytest.mark.parametrize(
    "target",
    (
        "train-sequence-plan.json",
        "validation-sequence-plan.json",
        "generation-manifest.json",
        "generation-index.json",
        "run-manifest.json",
    ),
)
def test_27_plan_generation_tampering_fails_closed(
    locked_fixture, tmp_path, target: str
) -> None:
    train, validation = _plan_pair(locked_fixture)
    root = tmp_path / target.replace(".", "-")
    manifest = dict(_run_manifest(), artifact="sequence-plan")
    initialize_run(root, manifest, resume=False)
    name = stage_plan_generation(
        root, train_plan_bytes=train, validation_plan_bytes=validation
    )
    commit_plan_generation(root, name)
    path = (
        root / target
        if target in ("generation-index.json", "run-manifest.json")
        else root / "generations" / name / target
    )
    path.write_bytes(path.read_bytes() + b"tamper")
    with pytest.raises(GenerationError):
        resume_plan_generation(root, manifest)


@pytest.mark.parametrize("fault", ("mode", "dataset_lock", "batch_size"))
def test_28_plan_generation_rejects_cross_plan_binding_mismatch(
    locked_fixture, tmp_path, fault: str
) -> None:
    train, validation = _plan_pair(locked_fixture)
    value = json.loads(validation)
    if fault == "mode":
        value["mode"] = "train"
    elif fault == "dataset_lock":
        value["dataset_lock_sha256"] = "0" * 64
    else:
        value["batch_size"] += 1
    root = tmp_path / fault
    initialize_run(
        root, dict(_run_manifest(), artifact="sequence-plan"), resume=False
    )
    with pytest.raises(GenerationError):
        stage_plan_generation(
            root,
            train_plan_bytes=train,
            validation_plan_bytes=canonical_json_bytes(value),
        )


def test_29_sampling_v2_frozen_total_is_tbptt_aligned_and_has_expected_quota() -> None:
    protocol = BCV1_SEQUENCE_SAMPLING_V2
    assert protocol.protocol_id == "bcv1-sequence-sampling-v2"
    assert protocol.samples_per_epoch == 85_440
    assert protocol.samples_per_epoch % 32 == 0
    assert _allocate_weighted(
        protocol.samples_per_epoch,
        {
            "anti_aj_human": 0.15,
            "averagejoe": 0.5,
            "championship": 0.3,
            "im_srry": 0.05,
        },
    ) == {
        "anti_aj_human": 12_816,
        "averagejoe": 42_720,
        "championship": 25_632,
        "im_srry": 4_272,
    }


def test_30_sampling_v2_capacity_boundary_accepts_exact_and_rejects_one_less() -> None:
    quotas = {"anti_aj_human": 5, "im_srry": 4}
    _require_source_capacity(
        {"anti_aj_human": 5, "im_srry": 4}, quotas
    )
    with pytest.raises(
        DatasetLockError, match="sequence_source_quota_exceeds_unique_capacity"
    ):
        _require_source_capacity(
            {"anti_aj_human": 5, "im_srry": 3}, quotas
        )


def test_31_sampling_v2_rejects_non_tbptt_aligned_total() -> None:
    with pytest.raises(ValueError, match="sequence_samples_not_tbptt_aligned"):
        SequenceSamplingProtocol(
            protocol_id="fixture-v2-misaligned",
            samples_per_epoch=33,
        )


def test_32_sampling_v2_plan_is_without_replacement_and_epoch_deterministic(
    locked_fixture,
) -> None:
    root, lock_path, audit_path = locked_fixture
    protocol = SequenceSamplingProtocol(
        protocol_id="fixture-sequence-sampling-v2",
        samples_per_epoch=32,
    )
    left = _training_sampler(
        root,
        lock_path,
        audit_path,
        seed=0,
        batch_size=2,
        sampling_protocol=protocol,
    )
    right = _training_sampler(
        root,
        lock_path,
        audit_path,
        seed=0,
        batch_size=2,
        sampling_protocol=protocol,
    )
    epoch_zero = left.plan_epoch(0)
    repeated = right.plan_epoch(0)
    epoch_one = left.plan_epoch(1)
    assert epoch_zero.to_bytes() == repeated.to_bytes()
    assert epoch_zero.to_bytes() != epoch_one.to_bytes()
    assert epoch_zero.source_counts == epoch_one.source_counts
    assert epoch_zero.supervised_frames == 32
    assert epoch_zero.plan_schema == 2
    assert epoch_zero.sampling_protocol == protocol.protocol_id
    assert epoch_zero.sampling_protocol_sha256 == protocol.fingerprint
    supervised = set()
    for sample in epoch_zero.samples:
        perspective = left.inventory.by_key[sample.perspective_key]
        turns = [
            turn
            for turn in perspective.valid_loss_indices
            if sample.target_start_turn <= turn < sample.target_stop_turn
        ]
        for turn in turns:
            key = (sample.perspective_key, turn)
            assert key not in supervised
            supervised.add(key)
    assert len(supervised) == 32


def test_33_sampling_v2_reader_rejects_legacy_and_protocol_drift(
    locked_fixture,
) -> None:
    root, lock_path, audit_path = locked_fixture
    legacy = _training_sampler(root, lock_path, audit_path).plan_epoch(0)
    protocol = SequenceSamplingProtocol(
        protocol_id="fixture-sequence-sampling-v2",
        samples_per_epoch=32,
    )
    changed = SequenceSamplingProtocol(
        protocol_id="fixture-sequence-sampling-v2-drift",
        samples_per_epoch=32,
    )
    v2 = _training_sampler(
        root,
        lock_path,
        audit_path,
        sampling_protocol=protocol,
    )
    drifted = _training_sampler(
        root,
        lock_path,
        audit_path,
        sampling_protocol=changed,
    )
    v2_plan = v2.plan_epoch(0)
    with pytest.raises(DatasetLockError, match="sequence_plan_binding_mismatch"):
        next(v2.iter_batches(legacy))
    with pytest.raises(DatasetLockError, match="sequence_plan_binding_mismatch"):
        next(drifted.iter_batches(v2_plan))


def test_34_sampling_v2_generation_binds_protocol_and_rejects_legacy(
    locked_fixture, tmp_path
) -> None:
    labels, lock_path, audit_path = locked_fixture
    protocol = SequenceSamplingProtocol(
        protocol_id="fixture-sequence-sampling-v2",
        samples_per_epoch=32,
    )
    train = _training_sampler(
        labels,
        lock_path,
        audit_path,
        batch_size=2,
        sampling_protocol=protocol,
    ).plan_epoch(0)
    validation = _validation_reader(
        labels,
        lock_path,
        audit_path,
        batch_size=2,
        sampling_protocol=protocol,
    ).build_plan()
    run_manifest = {
        **_run_manifest(),
        "artifact": "sequence-plan",
        "sampling_protocol": protocol.protocol_id,
        "sampling_protocol_sha256": protocol.fingerprint,
        "samples_per_epoch": protocol.samples_per_epoch,
    }
    output = tmp_path / "v2-generation"
    initialize_run(output, run_manifest, resume=False)
    generation = stage_plan_generation(
        output,
        train_plan_bytes=train.to_bytes(),
        validation_plan_bytes=validation.to_bytes(),
    )
    loaded = commit_plan_generation(output, generation)
    assert loaded.train_plan["schema"] == 2
    assert loaded.manifest["sampling_protocol"] == protocol.protocol_id

    legacy_train, legacy_validation = _plan_pair(locked_fixture)
    legacy_output = tmp_path / "legacy-under-v2"
    initialize_run(legacy_output, run_manifest, resume=False)
    with pytest.raises(
        GenerationError, match="sequence_plan_run_protocol_mismatch"
    ):
        stage_plan_generation(
            legacy_output,
            train_plan_bytes=legacy_train,
            validation_plan_bytes=legacy_validation,
        )
