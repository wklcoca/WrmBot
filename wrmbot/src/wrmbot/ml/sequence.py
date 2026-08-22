"""Deterministic chronological sequence plans for locked BC-v1 labels."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

from wrmbot.dataset import (
    DatasetLock,
    DatasetLockError,
    EvaluationAssignment,
    REPLAY_TRAIN,
    REPLAY_VALIDATION,
    load_dataset_lock,
    verify_dataset_lock,
)
from wrmbot.rules import PrimitiveAction

from .bc import MAX_GRID, TensorizationError
from .bcv1 import (
    TBPTT_STEPS,
    BCV1Sequence,
    BCV1SequenceBatch,
    build_bcv1_sequence,
    collate_bcv1_sequences,
)


SEQUENCE_PLAN_SCHEMA = 1
SEQUENCE_PLAN_SCHEMA_V2 = 2
OPENING_PLAN_SCHEMA = "bcv1-opening-multi-interval-plan-v1"
SEQUENCE_SAMPLE_SCHEMA = "bcv1-sequence-sample-v1"
SEQUENCE_SAMPLE_SCHEMA_V2 = "bcv1-sequence-sample-v2"
SEQUENCE_RNG_SCHEMA = "sha256-counter-v1"
HISTORY_ONLY_REASONS = frozenset({"teacher_action_outside_mask"})
WHOLE_PERSPECTIVE_REASONS = frozenset(
    {"unsupported_board_size", "sequence_board_exceeds_24x24"}
)


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")


@dataclass(frozen=True, slots=True)
class SequenceSamplingProtocol:
    protocol_id: str
    samples_per_epoch: int
    plan_schema: int = SEQUENCE_PLAN_SCHEMA_V2
    sample_schema: str = SEQUENCE_SAMPLE_SCHEMA_V2

    def __post_init__(self) -> None:
        if not isinstance(self.protocol_id, str) or not self.protocol_id:
            raise ValueError("invalid_sequence_sampling_protocol")
        if type(self.samples_per_epoch) is not int or self.samples_per_epoch < 1:
            raise ValueError("invalid_sequence_samples_per_epoch")
        if self.plan_schema not in (SEQUENCE_PLAN_SCHEMA, SEQUENCE_PLAN_SCHEMA_V2):
            raise ValueError("invalid_sequence_plan_schema")
        if not isinstance(self.sample_schema, str) or not self.sample_schema:
            raise ValueError("invalid_sequence_sample_schema")
        if (
            self.plan_schema >= SEQUENCE_PLAN_SCHEMA_V2
            and self.samples_per_epoch % TBPTT_STEPS
        ):
            raise ValueError("sequence_samples_not_tbptt_aligned")

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_schema": self.plan_schema,
            "protocol_id": self.protocol_id,
            "sample_schema": self.sample_schema,
            "samples_per_epoch": self.samples_per_epoch,
            "source_weights": "dataset-lock-v1",
            "tbptt_alignment": TBPTT_STEPS,
            "unique_supervision_per_epoch": True,
            "without_replacement": True,
        }

    @property
    def fingerprint(self) -> str:
        return sha256(canonical_json_bytes(self.to_dict())).hexdigest()


BCV1_SEQUENCE_SAMPLING_V2 = SequenceSamplingProtocol(
    protocol_id="bcv1-sequence-sampling-v2",
    samples_per_epoch=85_440,
)


@dataclass(frozen=True, slots=True)
class OpeningSamplingProtocol:
    """Protocol metadata supplied by the immutable opening generation."""

    protocol_id: str
    fingerprint: str
    samples_per_epoch: int = 85_440
    plan_schema: int = SEQUENCE_PLAN_SCHEMA_V2

    def __post_init__(self) -> None:
        if not self.protocol_id or len(self.fingerprint) != 64:
            raise ValueError("invalid_opening_sampling_protocol")


def _sha_file(path: Path, reason: str) -> str:
    try:
        return sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        raise DatasetLockError(reason) from exc


def _legacy_sampling_protocol(lock: DatasetLock) -> SequenceSamplingProtocol:
    return SequenceSamplingProtocol(
        protocol_id="bcv1-sequence-sampling-v1",
        samples_per_epoch=lock.samples_per_epoch,
        plan_schema=SEQUENCE_PLAN_SCHEMA,
        sample_schema=SEQUENCE_SAMPLE_SCHEMA,
    )


def _source_group(role: str) -> str:
    if role in ("champion_human", "championship_anonymous"):
        return "championship"
    return role


def _stable_digest(*values: Any) -> bytes:
    return sha256(canonical_json_bytes(list(values))).digest()


def _stable_order(
    values: Iterable[Any], *, seed: int, epoch: int, purpose: str
) -> list[Any]:
    def stable_key(value: Any) -> Any:
        key = getattr(value, "key", value)
        return list(key) if isinstance(key, tuple) else key

    return sorted(
        values,
        key=lambda value: (
            _stable_digest(
                "sequence-sampler-v1", seed, epoch, purpose, stable_key(value), 0
            ),
            canonical_json_bytes(stable_key(value)),
        ),
    )


def _allocate_weighted(total: int, weights: Mapping[str, float]) -> dict[str, int]:
    raw = {name: total * weights[name] for name in sorted(weights)}
    counts = {name: int(raw[name]) for name in sorted(weights)}
    remaining = total - sum(counts.values())
    order = sorted(weights, key=lambda name: (-(raw[name] - counts[name]), name))
    for name in order[:remaining]:
        counts[name] += 1
    return counts


def _waterfill(
    capacities: Mapping[Any, int],
    total: int,
    *,
    seed: int,
    epoch: int,
    purpose: str,
) -> dict[Any, int]:
    if total < 0 or any(type(value) is not int or value < 0 for value in capacities.values()):
        raise DatasetLockError("invalid_sequence_capacity")
    if total > sum(capacities.values()):
        raise DatasetLockError("sequence_source_quota_exceeds_unique_capacity")
    counts = {name: 0 for name in capacities}
    order = _stable_order(capacities, seed=seed, epoch=epoch, purpose=purpose)
    remaining = total
    while remaining:
        available = [name for name in order if counts[name] < capacities[name]]
        if not available:
            raise DatasetLockError("sequence_source_quota_exceeds_unique_capacity")
        share = max(1, remaining // len(available))
        progressed = 0
        for name in available:
            amount = min(share, capacities[name] - counts[name], remaining)
            counts[name] += amount
            remaining -= amount
            progressed += amount
            if not remaining:
                break
        if not progressed:
            raise DatasetLockError("sequence_source_quota_exceeds_unique_capacity")
    return counts


def _require_source_capacity(
    capacities: Mapping[str, int], quotas: Mapping[str, int]
) -> None:
    if any(
        source not in capacities or capacities[source] < quota
        for source, quota in quotas.items()
    ):
        raise DatasetLockError("sequence_source_quota_exceeds_unique_capacity")


@dataclass(frozen=True, slots=True)
class SequencePerspective:
    assignment: EvaluationAssignment
    shard: str
    physical_frames: int
    valid_loss_indices: tuple[int, ...]
    history_only_indices: tuple[int, ...]
    board_shape: tuple[int, int]

    @property
    def key(self) -> tuple[str, int, str]:
        return self.assignment.key

    @property
    def source_group(self) -> str:
        return _source_group(self.assignment.teacher_role)

    def capacity(self, cap: int) -> int:
        return min(len(self.valid_loss_indices), cap)


@dataclass(frozen=True, slots=True)
class ExcludedSequencePerspective:
    key: tuple[str, int, str]
    frames: int
    reason: str


@dataclass(frozen=True, slots=True)
class SequenceSample:
    perspective_key: tuple[str, int, str]
    sample_key: str
    target_start_turn: int
    target_stop_turn: int
    supervised_frames: int
    supervised_turns_sha256: str
    history_only_frames: int
    source_group: str
    supervised_intervals: tuple[tuple[int, int], ...] = ()

    @property
    def physical_frames(self) -> int:
        return self.target_stop_turn

    def to_dict(self) -> dict[str, Any]:
        result = {
            "history_only_frames": self.history_only_frames,
            "perspective": list(self.perspective_key),
            "sample_key": self.sample_key,
            "source_group": self.source_group,
            "supervised_frames": self.supervised_frames,
            "supervised_turns_sha256": self.supervised_turns_sha256,
            "target_start_turn": self.target_start_turn,
            "target_stop_turn": self.target_stop_turn,
            "turn_zero": 0,
        }
        if self.supervised_intervals:
            result["supervised_intervals"] = [
                {"start_turn": start, "stop_turn_exclusive": stop}
                for start, stop in self.supervised_intervals
            ]
            result["interval_union_sha256"] = sha256(
                canonical_json_bytes([
                    index
                    for start, stop in self.supervised_intervals
                    for index in range(start, stop)
                ])
            ).hexdigest()
        return result


@dataclass(frozen=True, slots=True)
class SequencePlan:
    mode: str
    epoch: int
    seed: int
    plan_schema: int
    sampling_protocol: str
    sampling_protocol_sha256: str
    samples_per_epoch: int
    dataset_lock_sha256: str
    assignments_sha256: str
    labels_manifest_sha256: str
    frame_audit_sha256: str
    sampler_fingerprint: str
    batch_size: int
    samples: tuple[SequenceSample, ...]
    batch_groups: tuple[tuple[str | None, ...], ...]
    source_counts: tuple[tuple[str, int], ...]
    excluded_perspectives: tuple[ExcludedSequencePerspective, ...]
    supervised_frames: int
    burn_in_frames: int
    padding_frames: int
    sample_keys_sha256: str

    def to_dict(self) -> dict[str, Any]:
        result = {
            "assignments_sha256": self.assignments_sha256,
            "batch_groups": [list(group) for group in self.batch_groups],
            "batch_size": self.batch_size,
            "burn_in_frames": self.burn_in_frames,
            "dataset_lock_sha256": self.dataset_lock_sha256,
            "epoch": self.epoch,
            "excluded_perspectives": [
                {"frames": item.frames, "perspective": list(item.key), "reason": item.reason}
                for item in self.excluded_perspectives
            ],
            "frame_audit_sha256": self.frame_audit_sha256,
            "labels_manifest_sha256": self.labels_manifest_sha256,
            "mode": self.mode,
            "padding_frames": self.padding_frames,
            "rng_schema": SEQUENCE_RNG_SCHEMA,
            "sample_keys_sha256": self.sample_keys_sha256,
            "sampler_fingerprint": self.sampler_fingerprint,
            "samples": [item.to_dict() for item in self.samples],
            "schema": self.plan_schema,
            "source_counts": dict(self.source_counts),
            "supervised_frames": self.supervised_frames,
            "tbptt_steps": TBPTT_STEPS,
        }
        if self.plan_schema >= SEQUENCE_PLAN_SCHEMA_V2:
            result.update(
                {
                    "sampling_protocol": self.sampling_protocol,
                    "sampling_protocol_sha256": self.sampling_protocol_sha256,
                    "samples_per_epoch": self.samples_per_epoch,
                }
            )
        return result

    def to_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())

    @property
    def sequence_plan_sha256(self) -> str:
        return sha256(self.to_bytes()).hexdigest()


def _load_frame_audit(
    labels: Path, dataset_lock_path: Path, frame_audit_path: Path
) -> tuple[dict[tuple[str, int, str], dict[int, str]], str]:
    try:
        value = json.loads(frame_audit_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DatasetLockError("invalid_frame_audit_file") from exc
    if value.get("schema") != 1:
        raise DatasetLockError("unsupported_frame_audit_schema")
    if value.get("dataset_lock_sha256") != _sha_file(
        dataset_lock_path, "invalid_dataset_lock_file"
    ):
        raise DatasetLockError("frame_audit_dataset_lock_mismatch")
    manifest_sha = _sha_file(labels / "manifest.json", "missing_label_manifest")
    if value.get("labels_manifest_sha256") != manifest_sha:
        raise DatasetLockError("frame_audit_manifest_mismatch")
    result: dict[tuple[str, int, str], dict[int, str]] = defaultdict(dict)
    slices = value.get("slices")
    if not isinstance(slices, Mapping):
        raise DatasetLockError("invalid_frame_audit_slices")
    for slice_name in (REPLAY_TRAIN, REPLAY_VALIDATION):
        slice_value = slices.get(slice_name, {})
        if not isinstance(slice_value, Mapping):
            raise DatasetLockError("invalid_frame_audit_slice")
        records = slice_value.get("excluded_records", [])
        if not isinstance(records, list):
            raise DatasetLockError("invalid_frame_audit_records")
        for record in records:
            if not isinstance(record, Mapping):
                raise DatasetLockError("invalid_frame_audit_record")
            key = (
                record.get("replay_id"),
                record.get("teacher_player_id"),
                record.get("teacher_role"),
            )
            index = record.get("frame_index")
            reason = record.get("reason")
            if (
                not isinstance(key[0], str)
                or type(key[1]) is not int
                or not isinstance(key[2], str)
                or type(index) is not int
                or index < 0
                or not isinstance(reason, str)
            ):
                raise DatasetLockError("invalid_frame_audit_record")
            if reason not in HISTORY_ONLY_REASONS | WHOLE_PERSPECTIVE_REASONS:
                raise DatasetLockError("unsupported_sequence_frame_audit_reason")
            if index in result[key]:
                raise DatasetLockError("duplicate_sequence_frame_audit_record")
            result[key][index] = reason
    return {key: dict(value) for key, value in result.items()}, _sha_file(
        frame_audit_path, "invalid_frame_audit_file"
    )


class _RestrictedShardOpener:
    def __init__(self, root: Path, allowed: Iterable[Path]) -> None:
        self.root = root.resolve()
        self.allowed = frozenset(path.resolve() for path in allowed)
        self.open_attempts = 0
        self.authorized_open_count = 0
        self.forbidden_open_attempts = 0

    def open(self, relative: str):
        self.open_attempts += 1
        path = (self.root / relative).resolve()
        if path not in self.allowed or self.root not in path.parents:
            self.forbidden_open_attempts += 1
            raise DatasetLockError("sequence_shard_not_authorized")
        try:
            handle = gzip.open(path, "rt", encoding="utf-8", newline="")
            self.authorized_open_count += 1
            return handle
        except OSError as exc:
            raise DatasetLockError("missing_label_shard") from exc


class _SequenceInventory:
    def __init__(
        self,
        labels: str | Path,
        dataset_lock_path: str | Path,
        frame_audit_path: str | Path,
        *,
        evaluation_slice: str,
        expected_frame_audit_sha256: str,
        samples_per_epoch: int | None = None,
        inventory_cache_path: str | Path | None = None,
        expected_inventory_cache_sha256: str | None = None,
        expected_inventory_bindings: Mapping[str, Any] | None = None,
        expected_candidate_contract_sha256: str | None = None,
    ) -> None:
        if evaluation_slice not in (REPLAY_TRAIN, REPLAY_VALIDATION):
            raise DatasetLockError("sequence_slice_not_authorized")
        self.labels = Path(labels)
        self.dataset_lock_path = Path(dataset_lock_path)
        self.frame_audit_path = Path(frame_audit_path)
        self.lock: DatasetLock = load_dataset_lock(self.dataset_lock_path)
        self.dataset_lock_sha256 = _sha_file(
            self.dataset_lock_path, "invalid_dataset_lock_file"
        )
        self.labels_manifest_sha256 = _sha_file(
            self.labels / "manifest.json", "missing_label_manifest"
        )
        assignments = verify_dataset_lock(self.labels, self.lock)
        by_key = {item.key: item for item in assignments}
        audit, self.frame_audit_sha256 = _load_frame_audit(
            self.labels, self.dataset_lock_path, self.frame_audit_path
        )
        if (
            not isinstance(expected_frame_audit_sha256, str)
            or len(expected_frame_audit_sha256) != 64
            or self.frame_audit_sha256 != expected_frame_audit_sha256
        ):
            raise DatasetLockError("frame_audit_sha256_mismatch")
        try:
            manifest = json.loads(
                (self.labels / "manifest.json").read_text(encoding="utf-8")
            )
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise DatasetLockError("invalid_label_manifest") from exc
        entries = []
        for entry in manifest.get("replays", []):
            key = (
                entry.get("replay_id"),
                entry.get("teacher_player_id"),
                entry.get("teacher_role"),
            )
            assignment = by_key.get(key)
            if assignment is None:
                raise DatasetLockError("manifest_assignment_mismatch")
            if assignment.evaluation_slice == evaluation_slice:
                entries.append((key, entry, assignment))
        if evaluation_slice == REPLAY_TRAIN:
            capacities = Counter()
            for key, entry, assignment in entries:
                frames = entry.get("frames")
                if type(frames) is not int or frames < 1:
                    raise DatasetLockError("invalid_sequence_perspective")
                audit_for_key = audit.get(key, {})
                whole = any(
                    reason in WHOLE_PERSPECTIVE_REASONS
                    for reason in audit_for_key.values()
                )
                valid = 0 if whole else frames - sum(
                    reason in HISTORY_ONLY_REASONS
                    for reason in audit_for_key.values()
                )
                capacities[_source_group(assignment.teacher_role)] += min(
                    valid, self.lock.max_frames_per_perspective_per_epoch
                )
            quota_total = (
                self.lock.samples_per_epoch
                if samples_per_epoch is None
                else samples_per_epoch
            )
            quotas = _allocate_weighted(quota_total, self.lock.weights)
            _require_source_capacity(capacities, quotas)
        allowed_paths = []
        for _key, entry, _assignment in entries:
            shard = entry.get("shard")
            if not isinstance(shard, str) or not shard:
                raise DatasetLockError("invalid_sequence_perspective")
            allowed_paths.append(self.labels / shard)

        if inventory_cache_path is not None:
            if evaluation_slice != REPLAY_TRAIN:
                raise DatasetLockError("inventory_cache_validation_forbidden")
            self._initialize_from_cache(
                Path(inventory_cache_path),
                expected_inventory_cache_sha256,
                expected_candidate_contract_sha256,
                expected_inventory_bindings,
                entries,
                by_key,
                audit,
            )
            return
        self._opener = _RestrictedShardOpener(self.labels, allowed_paths)

        perspectives: list[SequencePerspective] = []
        excluded: list[ExcludedSequencePerspective] = []
        for key, entry, assignment in sorted(entries, key=lambda item: item[0]):
            frames = entry.get("frames")
            shard = entry.get("shard")
            content_sha = entry.get("content_sha256")
            if (
                type(frames) is not int
                or frames < 1
                or not isinstance(shard, str)
                or not isinstance(content_sha, str)
            ):
                raise DatasetLockError("invalid_sequence_perspective")
            audit_for_key = audit.get(key, {})
            if any(index >= frames for index in audit_for_key):
                raise DatasetLockError("sequence_frame_audit_index_out_of_range")
            whole = {
                index for index, reason in audit_for_key.items()
                if reason in WHOLE_PERSPECTIVE_REASONS
            }
            if whole:
                if whole != set(range(frames)) or len(audit_for_key) != frames:
                    raise DatasetLockError("partial_sequence_board_exclusion")
                excluded.append(
                    ExcludedSequencePerspective(key, frames, "sequence_board_exceeds_24x24")
                )
                continue
            path = self.labels / shard
            if _sha_file(path, "missing_label_shard") != content_sha:
                raise DatasetLockError("sequence_shard_sha256_mismatch")
            records, board_shape = self._read_and_validate_shard(
                shard, key, frames, assignment
            )
            if board_shape[0] > MAX_GRID or board_shape[1] > MAX_GRID:
                raise DatasetLockError("unaudited_sequence_board_exceeds_24x24")
            history_only = tuple(sorted(
                index for index, reason in audit_for_key.items()
                if reason in HISTORY_ONLY_REASONS
            ))
            history_only_set = set(history_only)
            valid = tuple(index for index in range(frames) if index not in history_only_set)
            if not valid:
                excluded.append(ExcludedSequencePerspective(key, frames, "no_valid_loss_frames"))
                continue
            perspectives.append(
                SequencePerspective(
                    assignment=assignment,
                    shard=shard,
                    physical_frames=len(records),
                    valid_loss_indices=valid,
                    history_only_indices=history_only,
                    board_shape=board_shape,
                )
            )
        self.perspectives = tuple(perspectives)
        self.excluded_perspectives = tuple(sorted(excluded, key=lambda item: item.key))
        self.by_key = {item.key: item for item in self.perspectives}

    def _initialize_from_cache(
        self,
        cache_path: Path,
        expected_cache_sha256: str | None,
        expected_candidate_contract_sha256: str | None,
        expected_inventory_bindings: Mapping[str, Any] | None,
        entries: list[tuple[tuple[str, int, str], dict[str, Any], EvaluationAssignment]],
        assignments: Mapping[tuple[str, int, str], EvaluationAssignment],
        audit: Mapping[tuple[str, int, str], Mapping[int, str]],
    ) -> None:
        """Load only a cold-validated, provenance-bound inventory cache.

        The cache is never a fallback: malformed bindings or any shard drift
        reject the run before a sample can be opened.
        """
        try:
            raw = cache_path.read_bytes()
            value = json.loads(raw.decode("utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise DatasetLockError("inventory_cache_unavailable") from exc
        if raw != canonical_json_bytes(value) or value.get("schema") != "inventory-cache-v1":
            raise DatasetLockError("inventory_cache_schema_mismatch")
        cache_sha = sha256(raw).hexdigest()
        if expected_cache_sha256 is None or cache_sha != expected_cache_sha256.lower():
            raise DatasetLockError("inventory_cache_sha256_mismatch")
        bindings = value.get("bindings")
        if not isinstance(bindings, Mapping):
            raise DatasetLockError("inventory_cache_bindings_missing")
        expected_bindings = {
            "dataset_lock_sha256": self.dataset_lock_sha256,
            "labels_manifest_sha256": self.labels_manifest_sha256,
            "frame_audit_sha256": self.frame_audit_sha256,
        }
        if expected_candidate_contract_sha256 is not None:
            expected_bindings["candidate_runtime_contract_sha256"] = expected_candidate_contract_sha256.lower()
        if expected_inventory_bindings is not None:
            for key, expected in expected_inventory_bindings.items():
                if not isinstance(key, str) or not isinstance(expected, (str, int, float, bool)):
                    raise DatasetLockError("inventory_cache_expected_binding_invalid")
                expected_bindings[key] = expected
        for key, expected in expected_bindings.items():
            if bindings.get(key) != expected:
                raise DatasetLockError(f"inventory_cache_{key}_mismatch")
        code_fingerprint = bindings.get("code_fingerprint")
        if not isinstance(code_fingerprint, str) or len(code_fingerprint) != 64:
            raise DatasetLockError("inventory_cache_code_fingerprint_missing")

        shard_rows = value.get("shards")
        if not isinstance(shard_rows, list) or not shard_rows:
            raise DatasetLockError("inventory_cache_shards_missing")
        shard_by_path: dict[str, Mapping[str, Any]] = {}
        for row in shard_rows:
            if not isinstance(row, Mapping) or not isinstance(row.get("path"), str):
                raise DatasetLockError("inventory_cache_shard_record_invalid")
            path_name = row["path"]
            if path_name in shard_by_path:
                raise DatasetLockError("inventory_cache_duplicate_shard")
            path = (self.labels / path_name).resolve()
            if self.labels.resolve() not in path.parents:
                raise DatasetLockError("inventory_cache_shard_path_forbidden")
            try:
                stat = path.stat()
                digest = sha256(path.read_bytes()).hexdigest()
            except OSError as exc:
                raise DatasetLockError("inventory_cache_shard_unavailable") from exc
            if (
                stat.st_size != row.get("bytes")
                or stat.st_ctime_ns != row.get("ctime_ns")
                or stat.st_mtime_ns != row.get("mtime_ns")
                or digest != row.get("sha256")
            ):
                raise DatasetLockError("inventory_cache_shard_binding_mismatch")
            shard_by_path[path_name] = row

        entry_by_key = {key: (entry, assignment) for key, entry, assignment in entries}
        cache_rows = value.get("perspectives")
        if not isinstance(cache_rows, list):
            raise DatasetLockError("inventory_cache_perspectives_missing")
        seen: set[tuple[str, int, str]] = set()
        perspectives: list[SequencePerspective] = []
        excluded: list[ExcludedSequencePerspective] = []
        for row in cache_rows:
            if not isinstance(row, Mapping) or not isinstance(row.get("key"), list) or len(row["key"]) != 3:
                raise DatasetLockError("inventory_cache_perspective_invalid")
            key = tuple(row["key"])
            if key in seen:
                raise DatasetLockError("inventory_cache_duplicate_perspective")
            seen.add(key)
            entry_assignment = entry_by_key.get(key)
            if entry_assignment is None:
                raise DatasetLockError("inventory_cache_non_train_perspective")
            entry, assignment = entry_assignment
            shard = row.get("shard")
            frames = row.get("frames")
            if not isinstance(shard, str) or type(frames) is not int or frames != entry.get("frames"):
                raise DatasetLockError("inventory_cache_perspective_binding_mismatch")
            if shard not in shard_by_path or shard != entry.get("shard"):
                raise DatasetLockError("inventory_cache_perspective_shard_mismatch")
            reasons = audit.get(key, {})
            history = tuple(sorted(index for index, reason in reasons.items() if reason in HISTORY_ONLY_REASONS))
            excluded_reason = row.get("excluded_reason")
            if excluded_reason is not None:
                if excluded_reason not in WHOLE_PERSPECTIVE_REASONS or row.get("valid_loss_frames") != 0:
                    raise DatasetLockError("inventory_cache_excluded_summary_mismatch")
                excluded.append(ExcludedSequencePerspective(key, frames, "sequence_board_exceeds_24x24"))
                continue
            shape = row.get("board_shape")
            if not isinstance(shape, list) or len(shape) != 2 or any(type(item) is not int for item in shape):
                raise DatasetLockError("inventory_cache_board_shape_missing")
            valid = tuple(index for index in range(frames) if index not in set(history))
            if row.get("records") != frames or row.get("valid_loss_frames") != len(valid):
                raise DatasetLockError("inventory_cache_semantic_summary_mismatch")
            perspectives.append(SequencePerspective(
                assignment=assignment,
                shard=shard,
                physical_frames=frames,
                valid_loss_indices=valid,
                history_only_indices=history,
                board_shape=(shape[0], shape[1]),
            ))
        expected_keys = set(entry_by_key)
        if seen != expected_keys:
            raise DatasetLockError("inventory_cache_perspective_set_mismatch")
        if len(perspectives) != 1_065:
            raise DatasetLockError("inventory_cache_perspective_count_mismatch")
        self._opener = _RestrictedShardOpener(
            self.labels,
            [self.labels / row["path"] for row in shard_rows],
        )
        self.perspectives = tuple(sorted(perspectives, key=lambda item: item.key))
        self.excluded_perspectives = tuple(sorted(excluded, key=lambda item: item.key))
        self.by_key = {item.key: item for item in self.perspectives}
        self.inventory_cache_sha256 = cache_sha

    def _read_and_validate_shard(
        self,
        shard: str,
        key: tuple[str, int, str],
        frames: int,
        assignment: EvaluationAssignment,
    ) -> tuple[list[dict[str, Any]], tuple[int, int]]:
        records: list[dict[str, Any]] = []
        board_shape: tuple[int, int] | None = None
        with self._opener.open(shard) as handle:
            for frame_index, line in enumerate(handle):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise DatasetLockError("invalid_sequence_label_record") from exc
                record_key = (
                    record.get("replay_id"),
                    record.get("teacher_player_id"),
                    record.get("teacher_role"),
                )
                if record_key != key:
                    raise DatasetLockError("sequence_identity_changed")
                if record.get("replay_version") != assignment.replay_version:
                    raise DatasetLockError("sequence_version_changed")
                if record.get("turn") != frame_index:
                    if frame_index == 0:
                        raise DatasetLockError("sequence_missing_turn_zero")
                    raise DatasetLockError("sequence_turn_discontinuity")
                observation = record.get("observation")
                if not isinstance(observation, list) or not observation:
                    raise DatasetLockError("invalid_sequence_observation")
                width = len(observation[0]) if isinstance(observation[0], list) else 0
                if width < 1 or any(not isinstance(row, list) or len(row) != width for row in observation):
                    raise DatasetLockError("invalid_sequence_observation")
                shape = (len(observation), width)
                if board_shape is None:
                    board_shape = shape
                elif shape != board_shape:
                    raise DatasetLockError("sequence_board_shape_changed")
                try:
                    PrimitiveAction.from_vector(record.get("teacher_action"))
                except (TypeError, ValueError) as exc:
                    raise DatasetLockError("invalid_sequence_teacher_action") from exc
                records.append(record)
        if len(records) != frames:
            raise DatasetLockError("sequence_label_frame_count_mismatch")
        if board_shape is None:
            raise DatasetLockError("empty_sequence_label_shard")
        return records, board_shape

    def load_sample(self, sample: SequenceSample) -> BCV1Sequence:
        perspective = self.by_key.get(sample.perspective_key)
        if perspective is None:
            raise DatasetLockError("sequence_plan_unknown_perspective")
        if not (0 <= sample.target_start_turn < sample.target_stop_turn <= perspective.physical_frames):
            raise DatasetLockError("sequence_plan_target_out_of_range")
        intervals = sample.supervised_intervals or (
            (sample.target_start_turn, sample.target_stop_turn),
        )
        previous_stop = -1
        for start, stop in intervals:
            if (
                type(start) is not int or type(stop) is not int
                or not 0 <= start < stop <= sample.target_stop_turn
                or start < previous_stop
            ):
                raise DatasetLockError("invalid_sequence_supervised_intervals")
            previous_stop = stop
        records: list[dict[str, Any]] = []
        with self._opener.open(perspective.shard) as handle:
            for frame_index, line in enumerate(handle):
                if frame_index >= sample.target_stop_turn:
                    break
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise DatasetLockError("invalid_sequence_label_record") from exc
                if record.get("turn") != frame_index:
                    raise DatasetLockError("sequence_turn_discontinuity")
                records.append(record)
        if len(records) != sample.target_stop_turn:
            raise DatasetLockError("incomplete_sequence_sample")
        excluded = frozenset(
            index for index in perspective.history_only_indices
            if index < sample.target_stop_turn
        )
        try:
            sequence = build_bcv1_sequence(
                records,
                target_start=sample.target_start_turn,
                target_stop=sample.target_stop_turn,
                excluded_indices=excluded,
                supervised_intervals=intervals if sample.supervised_intervals else None,
            )
        except TensorizationError as exc:
            raise DatasetLockError(f"invalid_sequence_tensorization:{exc}") from exc
        supervised = [
            index for start, stop in intervals for index in range(start, stop)
            if index not in excluded
        ]
        if len(supervised) != sample.supervised_frames:
            raise DatasetLockError("sequence_supervised_count_mismatch")
        if sha256(canonical_json_bytes(supervised)).hexdigest() != sample.supervised_turns_sha256:
            raise DatasetLockError("sequence_supervised_turns_mismatch")
        return sequence


def _sample_for_interval(
    perspective: SequencePerspective,
    *,
    q: int,
    dataset_lock_sha256: str,
    seed: int,
    epoch: int,
    sampling_protocol: SequenceSamplingProtocol,
) -> SequenceSample:
    valid = perspective.valid_loss_indices
    if not 0 < q <= len(valid):
        raise DatasetLockError("invalid_sequence_sample_quota")
    choices = len(valid) - q + 1
    digest = _stable_digest(
        "sequence-sampler-v1", seed, epoch, "target-start", perspective.key, 0
    )
    start_rank = int.from_bytes(digest, "big") % choices
    selected = valid[start_rank:start_rank + q]
    target_start = selected[0]
    target_stop = selected[-1] + 1
    supervised_sha = sha256(canonical_json_bytes(list(selected))).hexdigest()
    sample_payload = {
        "dataset_lock_sha256": dataset_lock_sha256,
        "epoch": epoch,
        "perspective": list(perspective.key),
        "schema": sampling_protocol.sample_schema,
        "supervised_turns_sha256": supervised_sha,
        "target_start_turn": target_start,
        "target_stop_turn": target_stop,
    }
    if sampling_protocol.plan_schema >= SEQUENCE_PLAN_SCHEMA_V2:
        sample_payload["sampling_protocol_sha256"] = sampling_protocol.fingerprint
    sample_key = sha256(canonical_json_bytes(sample_payload)).hexdigest()
    history_only = sum(
        target_start <= index < target_stop
        for index in perspective.history_only_indices
    )
    return SequenceSample(
        perspective_key=perspective.key,
        sample_key=sample_key,
        target_start_turn=target_start,
        target_stop_turn=target_stop,
        supervised_frames=q,
        supervised_turns_sha256=supervised_sha,
        history_only_frames=history_only,
        source_group=perspective.source_group,
    )


class SequenceTrainingSampler:
    """Build and execute deterministic train-only chronological plans."""

    def __init__(
        self,
        labels: str | Path,
        dataset_lock_path: str | Path,
        frame_audit_path: str | Path,
        *,
        seed: int = 0,
        batch_size: int = 4,
        expected_frame_audit_sha256: str,
        sampling_protocol: SequenceSamplingProtocol | None = None,
        sampler_fingerprint_override: str | None = None,
    ) -> None:
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.seed = seed
        self.batch_size = batch_size
        if sampling_protocol is not None and not isinstance(
            sampling_protocol, SequenceSamplingProtocol
        ):
            raise TypeError("invalid_sequence_sampling_protocol")
        requested_samples = (
            None
            if sampling_protocol is None
            else sampling_protocol.samples_per_epoch
        )
        self.inventory = _SequenceInventory(
            labels,
            dataset_lock_path,
            frame_audit_path,
            evaluation_slice=REPLAY_TRAIN,
            expected_frame_audit_sha256=expected_frame_audit_sha256,
            samples_per_epoch=requested_samples,
        )
        self.lock = self.inventory.lock
        self.sampling_protocol = sampling_protocol or _legacy_sampling_protocol(self.lock)
        if sampler_fingerprint_override is not None:
            if (
                not isinstance(sampler_fingerprint_override, str)
                or len(sampler_fingerprint_override) != 64
                or any(char not in "0123456789abcdef" for char in sampler_fingerprint_override)
            ):
                raise DatasetLockError("invalid_sampler_fingerprint_override")
            self.sampler_fingerprint = sampler_fingerprint_override
        else:
            self.sampler_fingerprint = _sha_file(
                Path(__file__), "missing_sequence_sampler_source"
            )

    def plan_epoch(self, epoch: int) -> SequencePlan:
        if type(epoch) is not int or epoch < 0:
            raise ValueError("epoch must be a non-negative integer")
        quotas = _allocate_weighted(
            self.sampling_protocol.samples_per_epoch, self.lock.weights
        )
        by_source: dict[str, list[SequencePerspective]] = defaultdict(list)
        for perspective in self.inventory.perspectives:
            by_source[perspective.source_group].append(perspective)
        if set(by_source) != set(quotas):
            raise DatasetLockError("training_source_group_mismatch")

        counts: dict[SequencePerspective, int] = {}
        cap = self.lock.max_frames_per_perspective_per_epoch
        for source in sorted(quotas):
            by_identity: dict[str, list[SequencePerspective]] = defaultdict(list)
            for perspective in by_source[source]:
                by_identity[perspective.assignment.teacher_identity].append(perspective)
            identity_caps = {
                identity: sum(item.capacity(cap) for item in items)
                for identity, items in by_identity.items()
            }
            identity_counts = _waterfill(
                identity_caps,
                quotas[source],
                seed=self.seed,
                epoch=epoch,
                purpose=f"identity:{source}",
            )
            for identity in sorted(by_identity):
                items = by_identity[identity]
                item_caps = {item: item.capacity(cap) for item in items}
                counts.update(_waterfill(
                    item_caps,
                    identity_counts[identity],
                    seed=self.seed,
                    epoch=epoch,
                    purpose=f"perspective:{source}:{identity}",
                ))

        samples = [
            _sample_for_interval(
                perspective,
                q=count,
                dataset_lock_sha256=self.inventory.dataset_lock_sha256,
                seed=self.seed,
                epoch=epoch,
                sampling_protocol=self.sampling_protocol,
            )
            for perspective, count in counts.items()
            if count
        ]
        ordered = sorted(
            samples,
            key=lambda item: (
                _stable_digest(
                    "sequence-sampler-v1", self.seed, epoch,
                    "sample-order", item.sample_key, 0,
                ),
                item.sample_key,
            ),
        )
        return _make_plan(
            mode="train",
            epoch=epoch,
            seed=self.seed,
            plan_schema=self.sampling_protocol.plan_schema,
            sampling_protocol=self.sampling_protocol.protocol_id,
            sampling_protocol_sha256=self.sampling_protocol.fingerprint,
            samples_per_epoch=self.sampling_protocol.samples_per_epoch,
            inventory=self.inventory,
            sampler_fingerprint=self.sampler_fingerprint,
            batch_size=self.batch_size,
            samples=tuple(ordered),
        )

    def iter_batches(self, plan: SequencePlan) -> Iterator[BCV1SequenceBatch]:
        _validate_plan_binding(plan, self, expected_mode="train")
        by_key = {item.sample_key: item for item in plan.samples}
        for group in plan.batch_groups:
            sequences = [
                self.inventory.load_sample(by_key[key])
                for key in group if key is not None
            ]
            if not sequences:
                raise DatasetLockError("empty_sequence_batch")
            yield collate_bcv1_sequences(
                sequences,
                pad_to_multiple=TBPTT_STEPS,
                batch_size=self.batch_size,
            )


class OpeningSequenceTrainingSampler:
    """Read-only adapter for the immutable multi-interval opening plan.

    The opening plan is not regenerated here.  Its perspective records are
    translated into normal ``SequenceSample`` values so one perspective still
    means one optimizer update while the physical replay is replayed from
    turn zero.
    """

    def __init__(
        self,
        labels: str | Path,
        dataset_lock_path: str | Path,
        frame_audit_path: str | Path,
        opening_plan_path: str | Path,
        *,
        expected_frame_audit_sha256: str,
        expected_candidate_contract: str,
        expected_candidate_contract_sha256: str,
        batch_size: int = 1,
        inventory_cache_path: str | Path | None = None,
        expected_inventory_cache_sha256: str | None = None,
        expected_inventory_bindings: Mapping[str, Any] | None = None,
    ) -> None:
        if type(batch_size) is not int or batch_size != 1:
            raise ValueError("opening_sampler_requires_lane_one")
        try:
            raw = Path(opening_plan_path).read_bytes()
            value = json.loads(raw.decode("utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise DatasetLockError("invalid_opening_plan") from exc
        if not isinstance(value, Mapping) or raw != canonical_json_bytes(value):
            raise DatasetLockError("invalid_opening_plan")
        if value.get("schema") != OPENING_PLAN_SCHEMA:
            raise DatasetLockError("opening_plan_schema_mismatch")
        if value.get("dataset_lock_sha256") != _sha_file(
            Path(dataset_lock_path), "invalid_dataset_lock_file"
        ):
            raise DatasetLockError("opening_plan_dataset_lock_mismatch")
        if value.get("candidate_runtime_contract_sha256") != expected_candidate_contract_sha256:
            raise DatasetLockError("candidate_runtime_contract_mismatch")
        if not isinstance(value.get("candidate_runtime_contract_sha256"), str):
            raise DatasetLockError("candidate_runtime_contract_mismatch")
        if value.get("optimizer_updates") != 1_065 or value.get("perspectives") != 1_065:
            raise DatasetLockError("opening_optimizer_update_count_mismatch")
        if value.get("supervised_frames") != 85_440:
            raise DatasetLockError("opening_supervised_frame_count_mismatch")
        if value.get("validation_supervised_frames") != 53_935:
            raise DatasetLockError("opening_validation_count_mismatch")
        self.seed = int(value.get("seed", 0))
        self.batch_size = batch_size
        self.sampling_protocol = OpeningSamplingProtocol(
            protocol_id=value.get("protocol_id"),
            fingerprint=value.get("sampling_protocol_sha256"),
        )
        if value.get("candidate_runtime_contract") not in (None, expected_candidate_contract):
            raise DatasetLockError("candidate_runtime_contract_mismatch")
        self.inventory = _SequenceInventory(
            labels, dataset_lock_path, frame_audit_path,
            evaluation_slice=REPLAY_TRAIN,
            expected_frame_audit_sha256=expected_frame_audit_sha256,
            samples_per_epoch=85_440,
            inventory_cache_path=inventory_cache_path,
            expected_inventory_cache_sha256=expected_inventory_cache_sha256,
            expected_inventory_bindings=expected_inventory_bindings,
            expected_candidate_contract_sha256=expected_candidate_contract_sha256,
        )
        self.lock = self.inventory.lock
        self.plan_value = value
        self.sampler_fingerprint = _sha_file(Path(__file__), "missing_sequence_sampler_source")

        by_key = self.inventory.by_key
        samples: list[SequenceSample] = []
        update_ids: set[str] = set()
        perspective_keys: set[tuple[str, int, str]] = set()
        for item in value.get("perspective_plans", []):
            key_value = item.get("perspective_key")
            if not isinstance(key_value, list) or len(key_value) != 3:
                raise DatasetLockError("invalid_opening_perspective_key")
            key = (key_value[0], key_value[1], key_value[2])
            if key in perspective_keys:
                raise DatasetLockError("opening_duplicate_perspective")
            perspective_keys.add(key)
            perspective = by_key.get(key)
            if perspective is None:
                raise DatasetLockError("opening_plan_unknown_perspective")
            intervals_value = item.get("supervised_intervals")
            if not isinstance(intervals_value, list) or not intervals_value:
                raise DatasetLockError("invalid_opening_intervals")
            intervals: list[tuple[int, int]] = []
            previous_stop = -1
            for interval in intervals_value:
                if not isinstance(interval, Mapping):
                    raise DatasetLockError("invalid_opening_intervals")
                start = interval.get("start_turn")
                stop = interval.get("stop_turn_exclusive")
                if (
                    type(start) is not int or type(stop) is not int
                    or not 0 <= start < stop <= perspective.physical_frames
                    or start < previous_stop
                ):
                    raise DatasetLockError("invalid_opening_intervals")
                intervals.append((start, stop))
                previous_stop = stop
            selected = [index for start, stop in intervals for index in range(start, stop)]
            excluded = set(perspective.history_only_indices)
            if excluded.intersection(selected):
                raise DatasetLockError("opening_interval_hits_history_only")
            expected_count = len(selected)
            if item.get("supervised_frame_count") != expected_count:
                raise DatasetLockError("opening_supervised_frame_count_mismatch")
            if item.get("source_group") != perspective.source_group:
                raise DatasetLockError("opening_source_group_mismatch")
            target_stop = max(stop for _start, stop in intervals)
            supervised_sha = sha256(canonical_json_bytes(selected)).hexdigest()
            sample_key = item.get("sample_key")
            if not isinstance(sample_key, str) or not sample_key:
                raise DatasetLockError("invalid_opening_sample_key")
            update_id = item.get("optimizer_update_id")
            if not isinstance(update_id, str) or update_id in update_ids:
                raise DatasetLockError("opening_optimizer_update_id_mismatch")
            update_ids.add(update_id)
            samples.append(SequenceSample(
                perspective_key=key,
                sample_key=sample_key,
                target_start_turn=0,
                target_stop_turn=target_stop,
                supervised_frames=expected_count,
                supervised_turns_sha256=supervised_sha,
                history_only_frames=sum(index < target_stop for index in perspective.history_only_indices),
                source_group=perspective.source_group,
                supervised_intervals=tuple(intervals),
            ))
        if len(samples) != 1_065 or len({item.sample_key for item in samples}) != 1_065:
            raise DatasetLockError("opening_perspective_count_mismatch")
        if sum(item.supervised_frames for item in samples) != 85_440:
            raise DatasetLockError("opening_supervised_frame_count_mismatch")
        expected_sources = {
            "averagejoe": 42_720,
            "championship": 25_632,
            "anti_aj_human": 12_816,
            "im_srry": 4_272,
        }
        actual_sources = Counter()
        for item in samples:
            actual_sources[item.source_group] += item.supervised_frames
        if dict(actual_sources) != expected_sources:
            raise DatasetLockError("opening_source_quota_mismatch")
        self.samples = tuple(sorted(samples, key=lambda item: item.sample_key))

    def plan_epoch(self, epoch: int) -> SequencePlan:
        if type(epoch) is not int or epoch < 0:
            raise DatasetLockError("opening_plan_epoch_mismatch")
        return _make_plan(
            mode="train", epoch=epoch, seed=self.seed,
            plan_schema=SEQUENCE_PLAN_SCHEMA_V2,
            sampling_protocol=self.sampling_protocol.protocol_id,
            sampling_protocol_sha256=self.sampling_protocol.fingerprint,
            samples_per_epoch=85_440,
            inventory=self.inventory,
            sampler_fingerprint=self.sampler_fingerprint,
            batch_size=1,
            samples=self.samples,
        )

    def iter_batches(self, plan: SequencePlan) -> Iterator[BCV1SequenceBatch]:
        if plan.to_bytes() != self.plan_epoch(plan.epoch).to_bytes():
            raise DatasetLockError("opening_plan_manifest_mismatch")
        by_key = {item.sample_key: item for item in plan.samples}
        for group in plan.batch_groups:
            sequences = [self.inventory.load_sample(by_key[key]) for key in group if key is not None]
            if len(sequences) != 1:
                raise DatasetLockError("opening_optimizer_update_lane_mismatch")
            yield collate_bcv1_sequences(sequences, pad_to_multiple=TBPTT_STEPS, batch_size=1)


class SequenceValidationReader:
    """Build deterministic full-episode replay-validation plans only."""

    def __init__(
        self,
        labels: str | Path,
        dataset_lock_path: str | Path,
        frame_audit_path: str | Path,
        *,
        batch_size: int = 4,
        expected_frame_audit_sha256: str,
        sampling_protocol: SequenceSamplingProtocol | None = None,
        sampler_fingerprint_override: str | None = None,
    ) -> None:
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be positive")
        if sampling_protocol is not None and not isinstance(
            sampling_protocol, SequenceSamplingProtocol
        ):
            raise TypeError("invalid_sequence_sampling_protocol")
        self.seed = 0
        self.batch_size = batch_size
        self.inventory = _SequenceInventory(
            labels,
            dataset_lock_path,
            frame_audit_path,
            evaluation_slice=REPLAY_VALIDATION,
            expected_frame_audit_sha256=expected_frame_audit_sha256,
        )
        self.lock = self.inventory.lock
        self.sampling_protocol = sampling_protocol or _legacy_sampling_protocol(self.lock)
        if sampler_fingerprint_override is not None:
            if (
                not isinstance(sampler_fingerprint_override, str)
                or len(sampler_fingerprint_override) != 64
                or any(char not in "0123456789abcdef" for char in sampler_fingerprint_override)
            ):
                raise DatasetLockError("invalid_sampler_fingerprint_override")
            self.sampler_fingerprint = sampler_fingerprint_override
        else:
            self.sampler_fingerprint = _sha_file(
                Path(__file__), "missing_sequence_sampler_source"
            )

    def build_plan(self) -> SequencePlan:
        samples = []
        for perspective in self.inventory.perspectives:
            valid = perspective.valid_loss_indices
            supervised_sha = sha256(canonical_json_bytes(list(valid))).hexdigest()
            payload = {
                "dataset_lock_sha256": self.inventory.dataset_lock_sha256,
                "epoch": 0,
                "perspective": list(perspective.key),
                "schema": self.sampling_protocol.sample_schema,
                "supervised_turns_sha256": supervised_sha,
                "target_start_turn": 0,
                "target_stop_turn": perspective.physical_frames,
            }
            if self.sampling_protocol.plan_schema >= SEQUENCE_PLAN_SCHEMA_V2:
                payload["sampling_protocol_sha256"] = (
                    self.sampling_protocol.fingerprint
                )
            samples.append(SequenceSample(
                perspective_key=perspective.key,
                sample_key=sha256(canonical_json_bytes(payload)).hexdigest(),
                target_start_turn=0,
                target_stop_turn=perspective.physical_frames,
                supervised_frames=len(valid),
                supervised_turns_sha256=supervised_sha,
                history_only_frames=len(perspective.history_only_indices),
                source_group=perspective.source_group,
            ))
        return _make_plan(
            mode="validation",
            epoch=0,
            seed=0,
            plan_schema=self.sampling_protocol.plan_schema,
            sampling_protocol=self.sampling_protocol.protocol_id,
            sampling_protocol_sha256=self.sampling_protocol.fingerprint,
            samples_per_epoch=self.sampling_protocol.samples_per_epoch,
            inventory=self.inventory,
            sampler_fingerprint=self.sampler_fingerprint,
            batch_size=self.batch_size,
            samples=tuple(sorted(samples, key=lambda item: item.perspective_key)),
        )

    def iter_batches(self, plan: SequencePlan) -> Iterator[BCV1SequenceBatch]:
        _validate_plan_binding(plan, self, expected_mode="validation")
        by_key = {item.sample_key: item for item in plan.samples}
        for group in plan.batch_groups:
            sequences = [
                self.inventory.load_sample(by_key[key])
                for key in group if key is not None
            ]
            yield collate_bcv1_sequences(
                sequences,
                pad_to_multiple=TBPTT_STEPS,
                batch_size=self.batch_size,
            )


def _make_plan(
    *,
    mode: str,
    epoch: int,
    seed: int,
    plan_schema: int,
    sampling_protocol: str,
    sampling_protocol_sha256: str,
    samples_per_epoch: int,
    inventory: _SequenceInventory,
    sampler_fingerprint: str,
    batch_size: int,
    samples: tuple[SequenceSample, ...],
) -> SequencePlan:
    groups = []
    padding = 0
    for start in range(0, len(samples), batch_size):
        batch = samples[start:start + batch_size]
        keys: list[str | None] = [item.sample_key for item in batch]
        keys.extend([None] * (batch_size - len(keys)))
        groups.append(tuple(keys))
        maximum = max(item.physical_frames for item in batch)
        padded_time = ((maximum + TBPTT_STEPS - 1) // TBPTT_STEPS) * TBPTT_STEPS
        padding += sum(padded_time - item.physical_frames for item in batch)
        padding += (batch_size - len(batch)) * padded_time
    source_counts = Counter()
    for sample in samples:
        source_counts[sample.source_group] += sample.supervised_frames
    keys_sha = sha256(
        canonical_json_bytes([item.sample_key for item in samples])
    ).hexdigest()
    return SequencePlan(
        mode=mode,
        epoch=epoch,
        seed=seed,
        plan_schema=plan_schema,
        sampling_protocol=sampling_protocol,
        sampling_protocol_sha256=sampling_protocol_sha256,
        samples_per_epoch=samples_per_epoch,
        dataset_lock_sha256=inventory.dataset_lock_sha256,
        assignments_sha256=inventory.lock.assignments_sha256,
        labels_manifest_sha256=inventory.labels_manifest_sha256,
        frame_audit_sha256=inventory.frame_audit_sha256,
        sampler_fingerprint=sampler_fingerprint,
        batch_size=batch_size,
        samples=samples,
        batch_groups=tuple(groups),
        source_counts=tuple(sorted(source_counts.items())),
        excluded_perspectives=inventory.excluded_perspectives,
        supervised_frames=sum(item.supervised_frames for item in samples),
        burn_in_frames=sum(item.target_start_turn for item in samples),
        padding_frames=padding,
        sample_keys_sha256=keys_sha,
    )


def _validate_plan_binding(
    plan: SequencePlan,
    owner: SequenceTrainingSampler | SequenceValidationReader,
    *,
    expected_mode: str,
) -> None:
    inventory = owner.inventory
    if (
        plan.mode != expected_mode
        or plan.seed != owner.seed
        or plan.batch_size != owner.batch_size
        or plan.plan_schema != owner.sampling_protocol.plan_schema
        or plan.sampling_protocol != owner.sampling_protocol.protocol_id
        or plan.sampling_protocol_sha256 != owner.sampling_protocol.fingerprint
        or plan.samples_per_epoch != owner.sampling_protocol.samples_per_epoch
        or plan.dataset_lock_sha256 != inventory.dataset_lock_sha256
        or plan.assignments_sha256 != inventory.lock.assignments_sha256
        or plan.labels_manifest_sha256 != inventory.labels_manifest_sha256
        or plan.frame_audit_sha256 != inventory.frame_audit_sha256
        or plan.sampler_fingerprint != owner.sampler_fingerprint
    ):
        raise DatasetLockError("sequence_plan_binding_mismatch")
    expected_keys = sha256(
        canonical_json_bytes([item.sample_key for item in plan.samples])
    ).hexdigest()
    if expected_keys != plan.sample_keys_sha256:
        raise DatasetLockError("sequence_plan_sample_keys_mismatch")
    expected = (
        owner.plan_epoch(plan.epoch)
        if expected_mode == "train"
        else owner.build_plan()
    )
    if plan.to_bytes() != expected.to_bytes():
        raise DatasetLockError("sequence_plan_manifest_mismatch")
