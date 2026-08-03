"""Versioned dataset locks and mutually exclusive evaluation assignments."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import gzip
import json
from pathlib import Path
from typing import Any, Iterator, Mapping


DATASET_LOCK_SCHEMA_VERSION = 1
DEFAULT_PLAYER_HOLDOUT_SALT = "wrmbot-player-holdout-v1"
DEFAULT_REPLAY_SPLIT_SALT = "wrmbot-replay-split-v1"
VERSION_HOLDOUT = "version_holdout_v19"
PLAYER_HOLDOUT = "player_holdout"
REPLAY_TRAIN = "replay_train"
REPLAY_VALIDATION = "replay_validation"
REPLAY_TEST = "replay_test"
EVALUATION_SLICES = (
    VERSION_HOLDOUT,
    PLAYER_HOLDOUT,
    REPLAY_TRAIN,
    REPLAY_VALIDATION,
    REPLAY_TEST,
)
PLAYER_HOLDOUT_ROLES = ("anti_aj_human", "champion_human")
VERSION_HOLDOUT_VERSIONS = (19,)
TRAINING_VERSIONS = (15, 16, 18)
SOURCE_WEIGHTS = {
    "averagejoe": 0.50,
    "championship": 0.30,
    "anti_aj_human": 0.15,
    "im_srry": 0.05,
}


class DatasetLockError(ValueError):
    """Stable fail-closed error for a dataset lock or its source labels."""


def _canonical_identity(value: str) -> str:
    return " ".join(value.casefold().split())


def _json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _digest(value: Any) -> str:
    return sha256(_json_bytes(value)).hexdigest()


def _file_sha256(path: Path) -> str:
    try:
        return sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        raise DatasetLockError("missing_label_manifest") from exc


def _bucket(salt: str, key: str) -> int:
    payload = f"{salt}|{key}".encode("utf-8")
    return int(sha256(payload).hexdigest()[:8], 16) % 10


def _perspective_key(record: Mapping[str, Any]) -> tuple[str, int, str]:
    replay_id = record.get("replay_id")
    player_id = record.get("teacher_player_id")
    role = record.get("teacher_role")
    if not isinstance(replay_id, str) or not replay_id:
        raise DatasetLockError("invalid_replay_id")
    if type(player_id) is not int or player_id not in (0, 1):
        raise DatasetLockError("invalid_teacher_player_id")
    if not isinstance(role, str) or not role:
        raise DatasetLockError("invalid_teacher_role")
    return replay_id, player_id, role


def _perspective_summary(record: Mapping[str, Any]) -> list[Any]:
    replay_id, player_id, role = _perspective_key(record)
    return [
        replay_id,
        player_id,
        role,
        record.get("teacher_name"),
        record.get("replay_version"),
        record.get("frames"),
        record.get("shard"),
        record.get("content_sha256"),
        record.get("teacher_provenance_sha256"),
    ]


def _failure_summary(record: Mapping[str, Any]) -> list[Any]:
    return [
        record.get("replay_id"),
        record.get("teacher_player_id"),
        record.get("teacher_role"),
        record.get("reason"),
        record.get("input_sha256"),
        record.get("teacher_provenance_sha256"),
    ]


@dataclass(frozen=True, slots=True)
class EvaluationAssignment:
    replay_id: str
    teacher_player_id: int
    teacher_role: str
    teacher_identity: str
    replay_version: int
    evaluation_slice: str

    @property
    def key(self) -> tuple[str, int, str]:
        return self.replay_id, self.teacher_player_id, self.teacher_role

    @property
    def training_eligible(self) -> bool:
        return self.evaluation_slice == REPLAY_TRAIN


@dataclass(frozen=True, slots=True)
class DatasetLock:
    dataset_id: str
    source_manifest_sha256: str
    exporter_fingerprint: str
    version_audit_sha256: str
    teacher_registry_sha256: str
    successful_perspectives: int
    failed_perspectives: int
    frames: int
    successful_perspectives_sha256: str
    failed_perspectives_sha256: str
    assignments_sha256: str
    assignment_counts: tuple[tuple[str, int], ...]
    source_weights: tuple[tuple[str, float], ...]
    samples_per_epoch: int
    max_frames_per_perspective_per_epoch: int
    player_holdout_salt: str = DEFAULT_PLAYER_HOLDOUT_SALT
    replay_split_salt: str = DEFAULT_REPLAY_SPLIT_SALT
    schema_version: int = DATASET_LOCK_SCHEMA_VERSION

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "DatasetLock":
        if value.get("schema_version") != DATASET_LOCK_SCHEMA_VERSION:
            raise DatasetLockError("unsupported_dataset_lock_schema")
        protocol = value.get("assignment_protocol")
        sampling = value.get("sampling_protocol")
        source = value.get("source_manifest")
        if not isinstance(protocol, Mapping) or not isinstance(source, Mapping):
            raise DatasetLockError("invalid_dataset_lock")
        if protocol.get("version_holdout_versions") != list(VERSION_HOLDOUT_VERSIONS):
            raise DatasetLockError("invalid_version_holdout_protocol")
        if protocol.get("training_versions") != list(TRAINING_VERSIONS):
            raise DatasetLockError("invalid_training_versions")
        if protocol.get("player_holdout_roles") != list(PLAYER_HOLDOUT_ROLES):
            raise DatasetLockError("invalid_player_holdout_protocol")
        if not isinstance(sampling, Mapping) or sampling.get("source_weights") != SOURCE_WEIGHTS:
            raise DatasetLockError("invalid_sampling_protocol")
        counts = value.get("assignment_counts")
        if not isinstance(counts, Mapping) or set(counts) != set(EVALUATION_SLICES):
            raise DatasetLockError("invalid_assignment_counts")
        try:
            result = cls(
                dataset_id=value["dataset_id"],
                source_manifest_sha256=source["sha256"],
                exporter_fingerprint=source["exporter_fingerprint"],
                version_audit_sha256=source["version_audit_sha256"],
                teacher_registry_sha256=source["teacher_registry_sha256"],
                successful_perspectives=source["successful_perspectives"],
                failed_perspectives=source["failed_perspectives"],
                frames=source["frames"],
                successful_perspectives_sha256=source["successful_perspectives_sha256"],
                failed_perspectives_sha256=source["failed_perspectives_sha256"],
                assignments_sha256=value["assignments_sha256"],
                assignment_counts=tuple((name, counts[name]) for name in EVALUATION_SLICES),
                source_weights=tuple(
                    (name, float(sampling["source_weights"][name]))
                    for name in SOURCE_WEIGHTS
                ),
                samples_per_epoch=sampling["samples_per_epoch"],
                max_frames_per_perspective_per_epoch=sampling[
                    "max_frames_per_perspective_per_epoch"
                ],
                player_holdout_salt=protocol["player_holdout_salt"],
                replay_split_salt=protocol["replay_split_salt"],
            )
        except (KeyError, TypeError) as exc:
            raise DatasetLockError("invalid_dataset_lock") from exc
        for field in (
            result.source_manifest_sha256,
            result.exporter_fingerprint,
            result.version_audit_sha256,
            result.teacher_registry_sha256,
            result.successful_perspectives_sha256,
            result.failed_perspectives_sha256,
            result.assignments_sha256,
        ):
            if not isinstance(field, str) or len(field) != 64:
                raise DatasetLockError("invalid_dataset_lock_sha256")
        if type(result.samples_per_epoch) is not int or result.samples_per_epoch < 1:
            raise DatasetLockError("invalid_samples_per_epoch")
        if (
            type(result.max_frames_per_perspective_per_epoch) is not int
            or result.max_frames_per_perspective_per_epoch < 1
        ):
            raise DatasetLockError("invalid_perspective_frame_cap")
        return result

    @property
    def counts(self) -> dict[str, int]:
        return dict(self.assignment_counts)

    @property
    def weights(self) -> dict[str, float]:
        return dict(self.source_weights)


def load_dataset_lock(path: str | Path) -> DatasetLock:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DatasetLockError("invalid_dataset_lock_file") from exc
    if not isinstance(value, Mapping):
        raise DatasetLockError("invalid_dataset_lock")
    return DatasetLock.from_dict(value)


def build_evaluation_assignments(
    replay_records: list[Mapping[str, Any]],
    *,
    player_holdout_salt: str = DEFAULT_PLAYER_HOLDOUT_SALT,
    replay_split_salt: str = DEFAULT_REPLAY_SPLIT_SALT,
) -> tuple[EvaluationAssignment, ...]:
    """Assign every successful teacher perspective to one exclusive slice."""

    by_replay: dict[str, list[Mapping[str, Any]]] = {}
    seen: set[tuple[str, int, str]] = set()
    for record in replay_records:
        key = _perspective_key(record)
        if key in seen:
            raise DatasetLockError("duplicate_teacher_perspective")
        seen.add(key)
        by_replay.setdefault(key[0], []).append(record)

    held_out_identities = {
        (str(record["teacher_role"]), _canonical_identity(str(record["teacher_name"])))
        for record in replay_records
        if record.get("replay_version") in TRAINING_VERSIONS
        and record.get("teacher_role") in PLAYER_HOLDOUT_ROLES
        and isinstance(record.get("teacher_name"), str)
        and _bucket(
            player_holdout_salt,
            f"{record['teacher_role']}|{_canonical_identity(record['teacher_name'])}",
        ) < 2
    }

    assignments: list[EvaluationAssignment] = []
    for replay_id, records in sorted(by_replay.items()):
        versions = {record.get("replay_version") for record in records}
        if len(versions) != 1 or not all(type(item) is int for item in versions):
            raise DatasetLockError("inconsistent_replay_version")
        version = next(iter(versions))
        if version in VERSION_HOLDOUT_VERSIONS:
            evaluation_slice = VERSION_HOLDOUT
        elif version not in TRAINING_VERSIONS:
            raise DatasetLockError("unsupported_dataset_version")
        elif any(
            (
                str(record.get("teacher_role")),
                _canonical_identity(str(record.get("teacher_name"))),
            ) in held_out_identities
            for record in records
        ):
            evaluation_slice = PLAYER_HOLDOUT
        else:
            bucket = _bucket(replay_split_salt, replay_id)
            evaluation_slice = (
                REPLAY_TRAIN if bucket < 8
                else REPLAY_VALIDATION if bucket == 8
                else REPLAY_TEST
            )
        for record in records:
            replay_key, player_id, role = _perspective_key(record)
            teacher_name = record.get("teacher_name")
            if not isinstance(teacher_name, str) or not teacher_name.strip():
                raise DatasetLockError("invalid_teacher_identity")
            assignments.append(EvaluationAssignment(
                replay_key,
                player_id,
                role,
                _canonical_identity(teacher_name),
                version,
                evaluation_slice,
            ))
    assignments.sort(key=lambda item: item.key)
    return tuple(assignments)


def create_dataset_lock(
    label_root: str | Path,
    *,
    dataset_id: str = "modern-standard-1v1-v3-eval-v1",
    source_weights: Mapping[str, float] = SOURCE_WEIGHTS,
    samples_per_epoch: int = 131072,
    max_frames_per_perspective_per_epoch: int = 512,
) -> dict[str, Any]:
    if dict(source_weights) != SOURCE_WEIGHTS:
        raise DatasetLockError("unsupported_source_weights")
    if type(samples_per_epoch) is not int or samples_per_epoch < 1:
        raise DatasetLockError("invalid_samples_per_epoch")
    if (
        type(max_frames_per_perspective_per_epoch) is not int
        or max_frames_per_perspective_per_epoch < 1
    ):
        raise DatasetLockError("invalid_perspective_frame_cap")
    root = Path(label_root)
    manifest_path = root / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DatasetLockError("invalid_label_manifest") from exc
    if not isinstance(manifest, Mapping) or manifest.get("schema_version") != 3:
        raise DatasetLockError("unsupported_label_manifest")
    replays = manifest.get("replays")
    failures = manifest.get("failed_replays")
    if not isinstance(replays, list) or not isinstance(failures, list):
        raise DatasetLockError("invalid_label_manifest")
    assignments = build_evaluation_assignments(replays)
    assignment_records = [
        [*item.key, item.teacher_identity, item.replay_version, item.evaluation_slice]
        for item in assignments
    ]
    counts = {name: 0 for name in EVALUATION_SLICES}
    for item in assignments:
        counts[item.evaluation_slice] += 1
    successful_summary = sorted(_perspective_summary(record) for record in replays)
    failure_summary = sorted(_failure_summary(record) for record in failures)
    return {
        "schema_version": DATASET_LOCK_SCHEMA_VERSION,
        "dataset_id": dataset_id,
        "source_manifest": {
            "sha256": _file_sha256(manifest_path),
            "exporter_fingerprint": manifest.get("exporter_fingerprint"),
            "version_audit_sha256": manifest.get("version_audit_sha256"),
            "teacher_registry_sha256": manifest.get("teacher_registry_sha256"),
            "successful_perspectives": len(replays),
            "failed_perspectives": len(failures),
            "frames": manifest.get("frames"),
            "successful_perspectives_sha256": _digest(successful_summary),
            "failed_perspectives_sha256": _digest(failure_summary),
        },
        "assignment_protocol": {
            "precedence": [VERSION_HOLDOUT, PLAYER_HOLDOUT, "replay_split"],
            "version_holdout_versions": list(VERSION_HOLDOUT_VERSIONS),
            "training_versions": list(TRAINING_VERSIONS),
            "player_holdout_roles": list(PLAYER_HOLDOUT_ROLES),
            "player_holdout_salt": DEFAULT_PLAYER_HOLDOUT_SALT,
            "player_holdout_buckets": [0, 1],
            "replay_split_salt": DEFAULT_REPLAY_SPLIT_SALT,
            "replay_split_buckets": {
                REPLAY_TRAIN: list(range(8)),
                REPLAY_VALIDATION: [8],
                REPLAY_TEST: [9],
            },
        },
        "sampling_protocol": {
            "hierarchy": ["source", "teacher_identity", "teacher_perspective", "frame"],
            "source_weights": dict(source_weights),
            "samples_per_epoch": samples_per_epoch,
            "max_frames_per_perspective_per_epoch": max_frames_per_perspective_per_epoch,
            "raw_frame_proportional_is_ablation_only": True,
        },
        "assignment_counts": counts,
        "assignments_sha256": _digest(assignment_records),
    }


def verify_dataset_lock(
    label_root: str | Path, lock: DatasetLock
) -> tuple[EvaluationAssignment, ...]:
    rebuilt = create_dataset_lock(
        label_root,
        dataset_id=lock.dataset_id,
        source_weights=lock.weights,
        samples_per_epoch=lock.samples_per_epoch,
        max_frames_per_perspective_per_epoch=(
            lock.max_frames_per_perspective_per_epoch
        ),
    )
    actual = DatasetLock.from_dict(rebuilt)
    if actual != lock:
        raise DatasetLockError("dataset_lock_mismatch")
    manifest = json.loads(
        (Path(label_root) / "manifest.json").read_text(encoding="utf-8")
    )
    return build_evaluation_assignments(manifest["replays"])


def iter_locked_teacher_examples(
    label_root: str | Path,
    lock: DatasetLock,
    *,
    evaluation_slice: str,
) -> Iterator[tuple[dict[str, Any], EvaluationAssignment]]:
    """Stream records using the external lock rather than label ``split``."""

    if evaluation_slice not in EVALUATION_SLICES:
        raise DatasetLockError("invalid_evaluation_slice")
    root = Path(label_root)
    assignments = verify_dataset_lock(root, lock)
    by_key = {item.key: item for item in assignments}
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    entries = sorted(
        manifest["replays"],
        key=lambda item: _perspective_key(item),
    )
    for entry in entries:
        key = _perspective_key(entry)
        assignment = by_key[key]
        if assignment.evaluation_slice != evaluation_slice:
            continue
        shard = root / entry["shard"]
        try:
            handle = gzip.open(shard, "rt", encoding="utf-8", newline="")
        except OSError as exc:
            raise DatasetLockError("missing_label_shard") from exc
        with handle:
            for line_number, line in enumerate(handle, 1):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise DatasetLockError("invalid_label_record") from exc
                record_key = (
                    record.get("replay_id"),
                    record.get("teacher_player_id"),
                    record.get("teacher_role"),
                )
                if record_key != key:
                    raise DatasetLockError(
                        f"label_record_perspective_mismatch:{shard.name}:{line_number}"
                    )
                yield record, assignment
