from __future__ import annotations

import gzip
import json
from pathlib import Path

from wrmbot.dataset import (
    DatasetLock,
    REPLAY_TRAIN,
    build_evaluation_assignments,
    create_dataset_lock,
)
from wrmbot.ml.data import TrainingSampler


SHA = "a" * 64


def _write_fixture(root: Path) -> DatasetLock:
    roles = [
        ("averagejoe", "Average Joe"),
        ("champion_human", "Champion One"),
        ("anti_aj_human", "Counter One"),
        ("im_srry", "im srry.."),
    ]
    entries = []
    for role_index, (role, name) in enumerate(roles):
        for replay_index in range(12):
            replay_id = f"{role_index}-{replay_index}"
            shard = f"{replay_id}.jsonl.gz"
            entry = {
                "replay_id": replay_id,
                "replay_version": 18,
                "teacher_role": role,
                "teacher_name": name,
                "teacher_player_id": 0,
                "frames": 600,
                "shard": shard,
                "content_sha256": SHA,
                "teacher_provenance_sha256": SHA,
            }
            entries.append(entry)
            with gzip.GzipFile(root / shard, "wb", mtime=0) as handle:
                for frame in range(600):
                    handle.write((json.dumps({
                        "replay_id": replay_id,
                        "teacher_player_id": 0,
                        "teacher_role": role,
                        "frame": frame,
                    }) + "\n").encode())
    manifest = {
        "schema_version": 3,
        "exporter_fingerprint": "b" * 64,
        "version_audit_sha256": "c" * 64,
        "teacher_registry_sha256": "d" * 64,
        "frames": 600 * len(entries),
        "replays": entries,
        "failed_replays": [],
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest, sort_keys=True), encoding="utf-8"
    )
    value = create_dataset_lock(
        root,
        dataset_id="sampler-fixture",
        samples_per_epoch=400,
        max_frames_per_perspective_per_epoch=64,
    )
    return DatasetLock.from_dict(value)


def test_sampler_is_deterministic_and_source_balanced(tmp_path: Path) -> None:
    lock = _write_fixture(tmp_path)
    first = TrainingSampler(tmp_path, lock, seed=7).plan_epoch(2)
    second = TrainingSampler(tmp_path, lock, seed=7).plan_epoch(2)
    assert first == second
    assert dict(first.source_counts) == {
        "anti_aj_human": 60,
        "averagejoe": 200,
        "championship": 120,
        "im_srry": 20,
    }
    perspective_counts = {}
    for key in first.keys:
        perspective_counts[key.perspective_key] = (
            perspective_counts.get(key.perspective_key, 0) + 1
        )
    assert max(perspective_counts.values()) <= 64


def test_sampler_scans_shards_with_bounded_buffer(tmp_path: Path) -> None:
    lock = _write_fixture(tmp_path)
    sampler = TrainingSampler(tmp_path, lock, seed=1, shuffle_buffer_size=17)
    plan = sampler.plan_epoch(0)
    records = list(sampler.iter_epoch(plan))
    assert len(records) == lock.samples_per_epoch
    assert all("frame" in record for record in records)


def test_sampler_excludes_audited_physical_frames(tmp_path: Path) -> None:
    lock = _write_fixture(tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assignment = next(
        item for item in build_evaluation_assignments(manifest["replays"])
        if item.evaluation_slice == REPLAY_TRAIN and item.teacher_role == "averagejoe"
    )
    excluded = frozenset({(*assignment.key, 3)})
    sampler = TrainingSampler(tmp_path, lock, seed=2, excluded_frame_keys=excluded)
    plan = sampler.plan_epoch(0)
    records = list(sampler.iter_epoch(plan))
    assert all(
        not (
            record.get("replay_id") == assignment.replay_id
            and record.get("teacher_player_id") == assignment.teacher_player_id
            and record.get("teacher_role") == assignment.teacher_role
            and record.get("frame") == 3
        )
        for record in records
    )


def test_sampler_skips_perspective_with_no_valid_audited_frames(tmp_path: Path) -> None:
    lock = _write_fixture(tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assignment = next(
        item for item in build_evaluation_assignments(manifest["replays"])
        if item.evaluation_slice == REPLAY_TRAIN and item.teacher_role == "averagejoe"
    )
    excluded = frozenset((*assignment.key, frame) for frame in range(600))
    sampler = TrainingSampler(tmp_path, lock, seed=2, excluded_frame_keys=excluded)
    assert sampler.excluded_perspective_keys == (assignment.key,)
    plan = sampler.plan_epoch(0)
    assert all(key.perspective_key != assignment.key for key in plan.keys)
