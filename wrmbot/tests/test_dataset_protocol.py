from __future__ import annotations

import gzip
from hashlib import sha256
import json
from pathlib import Path

import pytest

from wrmbot.dataset import (
    DatasetLockError,
    PLAYER_HOLDOUT,
    REPLAY_TEST,
    REPLAY_TRAIN,
    REPLAY_VALIDATION,
    VERSION_HOLDOUT,
    build_evaluation_assignments,
    create_dataset_lock,
    iter_locked_teacher_examples,
    load_dataset_lock,
    verify_dataset_lock,
)


SHA = "1" * 64


def _entry(
    replay_id: str,
    version: int,
    role: str,
    name: str,
    player: int = 0,
) -> dict[str, object]:
    return {
        "replay_id": replay_id,
        "replay_version": version,
        "teacher_role": role,
        "teacher_name": name,
        "teacher_player_id": player,
        "frames": 1,
        "shard": f"{replay_id}-{player}-{role}.jsonl.gz",
        "content_sha256": SHA,
        "teacher_provenance_sha256": SHA,
    }


def _write_dataset(root: Path, entries: list[dict[str, object]]) -> Path:
    for entry in entries:
        record = {
            "schema_version": 3,
            "replay_id": entry["replay_id"],
            "teacher_player_id": entry["teacher_player_id"],
            "teacher_role": entry["teacher_role"],
            "split": "test",  # The lock must ignore this legacy field.
        }
        with gzip.GzipFile(root / str(entry["shard"]), "wb", mtime=0) as raw:
            raw.write((json.dumps(record) + "\n").encode())
    manifest = {
        "schema_version": 3,
        "exporter_fingerprint": "2" * 64,
        "version_audit_sha256": "3" * 64,
        "teacher_registry_sha256": "4" * 64,
        "frames": len(entries),
        "replays": entries,
        "failed_replays": [],
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest, sort_keys=True), encoding="utf-8"
    )
    lock_value = create_dataset_lock(root, dataset_id="fixture")
    lock_path = root / "lock.json"
    lock_path.write_text(json.dumps(lock_value, sort_keys=True), encoding="utf-8")
    return lock_path


def test_v19_is_always_excluded_from_training() -> None:
    assignments = build_evaluation_assignments([
        _entry("modern", 18, "averagejoe", "Average Joe"),
        _entry("latest", 19, "averagejoe", "Average Joe"),
    ])
    by_replay = {item.replay_id: item for item in assignments}
    assert by_replay["latest"].evaluation_slice == VERSION_HOLDOUT
    assert not by_replay["latest"].training_eligible
    assert by_replay["modern"].evaluation_slice in {
        REPLAY_TRAIN, REPLAY_VALIDATION, REPLAY_TEST
    }


def test_player_holdout_moves_every_view_of_a_replay() -> None:
    chosen = None
    for index in range(1000):
        name = f"human-{index}"
        assignments = build_evaluation_assignments([
            _entry("shared", 18, "champion_human", name, 0),
            _entry("shared", 18, "averagejoe", "Average Joe", 1),
        ])
        if assignments[0].evaluation_slice == PLAYER_HOLDOUT:
            chosen = assignments
            break
    assert chosen is not None
    assert {item.evaluation_slice for item in chosen} == {PLAYER_HOLDOUT}


def test_player_identity_cannot_leak_through_another_replay() -> None:
    chosen_name = None
    for index in range(1000):
        name = f"counter-{index}"
        assignments = build_evaluation_assignments([
            _entry("one", 15, "anti_aj_human", name),
            _entry("two", 18, "anti_aj_human", name),
        ])
        if assignments[0].evaluation_slice == PLAYER_HOLDOUT:
            chosen_name = name
            break
    assert chosen_name is not None
    assert {item.evaluation_slice for item in assignments} == {PLAYER_HOLDOUT}


def test_replay_views_never_cross_assignments() -> None:
    assignments = build_evaluation_assignments([
        _entry("same", 15, "champion_human", "one", 0),
        _entry("same", 15, "champion_human", "two", 1),
    ])
    assert len({item.evaluation_slice for item in assignments}) == 1


def test_lock_detects_manifest_changes(tmp_path: Path) -> None:
    lock_path = _write_dataset(
        tmp_path, [_entry("latest", 19, "averagejoe", "Average Joe")]
    )
    lock = load_dataset_lock(lock_path)
    verify_dataset_lock(tmp_path, lock)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(manifest.read_text() + "\n", encoding="utf-8")
    with pytest.raises(DatasetLockError, match="dataset_lock_mismatch"):
        verify_dataset_lock(tmp_path, lock)


def test_locked_loader_ignores_legacy_split(tmp_path: Path) -> None:
    entry = _entry("latest", 19, "averagejoe", "Average Joe")
    lock_path = _write_dataset(tmp_path, [entry])
    lock = load_dataset_lock(lock_path)
    records = list(iter_locked_teacher_examples(
        tmp_path, lock, evaluation_slice=VERSION_HOLDOUT
    ))
    assert len(records) == 1
    assert records[0][0]["split"] == "test"
    assert records[0][1].evaluation_slice == VERSION_HOLDOUT


def test_assignment_hash_is_deterministic(tmp_path: Path) -> None:
    entries = [
        _entry("a", 15, "averagejoe", "Average Joe"),
        _entry("b", 19, "champion_human", "Expert"),
    ]
    lock_path = _write_dataset(tmp_path, entries)
    first = lock_path.read_bytes()
    second = json.dumps(
        create_dataset_lock(tmp_path, dataset_id="fixture"), sort_keys=True
    ).encode()
    assert first == second
    assert len(sha256(first).hexdigest()) == 64
