"""Deterministic hierarchical sampling for locked teacher labels."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
from hashlib import sha256
import json
from pathlib import Path
import random
from typing import Any, Iterator

from wrmbot.dataset import (
    DatasetLock,
    DatasetLockError,
    EvaluationAssignment,
    REPLAY_TRAIN,
    verify_dataset_lock,
)


def _source_group(role: str) -> str:
    if role in ("champion_human", "championship_anonymous"):
        return "championship"
    return role


@dataclass(frozen=True, slots=True)
class TrainingPerspective:
    assignment: EvaluationAssignment
    shard: str
    frames: int
    valid_frame_indices: tuple[int, ...]

    @property
    def key(self) -> tuple[str, int, str]:
        return self.assignment.key

    @property
    def source_group(self) -> str:
        return _source_group(self.assignment.teacher_role)


@dataclass(frozen=True, slots=True)
class SampleKey:
    replay_id: str
    teacher_player_id: int
    teacher_role: str
    frame_index: int

    @property
    def perspective_key(self) -> tuple[str, int, str]:
        return self.replay_id, self.teacher_player_id, self.teacher_role


@dataclass(frozen=True, slots=True)
class EpochPlan:
    epoch: int
    seed: int
    keys: tuple[SampleKey, ...]
    source_counts: tuple[tuple[str, int], ...]
    repeated_frame_samples: int
    sample_keys_sha256: str


def _allocate(total: int, weights: dict[str, float]) -> dict[str, int]:
    raw = {name: total * weight for name, weight in weights.items()}
    counts = {name: int(value) for name, value in raw.items()}
    remaining = total - sum(counts.values())
    order = sorted(weights, key=lambda name: (-(raw[name] - counts[name]), name))
    for name in order[:remaining]:
        counts[name] += 1
    return counts


def _waterfill(
    names: list[str], total: int, capacities: dict[str, int], rng: random.Random
) -> dict[str, int]:
    if total > sum(capacities[name] for name in names):
        raise DatasetLockError("source_quota_exceeds_perspective_cap")
    counts = {name: 0 for name in names}
    order = list(names)
    rng.shuffle(order)
    remaining = total
    while remaining:
        available = [name for name in order if counts[name] < capacities[name]]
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
            raise DatasetLockError("source_quota_exceeds_perspective_cap")
    return counts


def _hierarchical_counts(
    items: list[TrainingPerspective],
    total: int,
    cap: int,
    rng: random.Random,
) -> dict[TrainingPerspective, int]:
    by_identity: dict[str, list[TrainingPerspective]] = defaultdict(list)
    for item in items:
        by_identity[item.assignment.teacher_identity].append(item)
    identities = sorted(by_identity)
    identity_capacities = {
        identity: len(by_identity[identity]) * cap for identity in identities
    }
    identity_counts = _waterfill(
        identities, total, identity_capacities, rng
    )
    result: dict[TrainingPerspective, int] = {}
    for identity in identities:
        identity_items = sorted(by_identity[identity], key=lambda item: item.key)
        item_names = [str(index) for index in range(len(identity_items))]
        item_counts = _waterfill(
            item_names,
            identity_counts[identity],
            {name: cap for name in item_names},
            rng,
        )
        for index, item in enumerate(identity_items):
            result[item] = item_counts[str(index)]
    return result


class TrainingSampler:
    """Build deterministic epoch plans without loading label frames eagerly."""

    def __init__(
        self,
        label_root: str | Path,
        lock: DatasetLock,
        *,
        seed: int = 0,
        shuffle_buffer_size: int = 4096,
        excluded_frame_keys: frozenset[tuple[str, int, str, int]] = frozenset(),
    ) -> None:
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if type(shuffle_buffer_size) is not int or shuffle_buffer_size < 1:
            raise ValueError("shuffle_buffer_size must be positive")
        self.label_root = Path(label_root)
        self.lock = lock
        self.seed = seed
        self.shuffle_buffer_size = shuffle_buffer_size
        if type(excluded_frame_keys) is not frozenset:
            raise TypeError("excluded_frame_keys must be a frozenset")
        for key in excluded_frame_keys:
            if (
                type(key) is not tuple
                or len(key) != 4
                or not isinstance(key[0], str)
                or type(key[1]) is not int
                or type(key[2]) is not str
                or type(key[3]) is not int
                or key[1] not in (0, 1)
                or key[3] < 0
            ):
                raise DatasetLockError("invalid_frame_audit_key")
        self.excluded_frame_keys = excluded_frame_keys
        assignments = verify_dataset_lock(self.label_root, lock)
        assignment_by_key = {item.key: item for item in assignments}
        manifest = json.loads(
            (self.label_root / "manifest.json").read_text(encoding="utf-8")
        )
        perspectives: list[TrainingPerspective] = []
        excluded_perspective_keys: list[tuple[str, int, str]] = []
        for entry in manifest["replays"]:
            key = (
                entry["replay_id"],
                entry["teacher_player_id"],
                entry["teacher_role"],
            )
            assignment = assignment_by_key[key]
            if assignment.evaluation_slice != REPLAY_TRAIN:
                continue
            frames = entry.get("frames")
            shard = entry.get("shard")
            if type(frames) is not int or frames < 1 or not isinstance(shard, str):
                raise DatasetLockError("invalid_training_perspective")
            perspective_key = assignment.key
            excluded_indices = {
                key[3]
                for key in excluded_frame_keys
                if key[:3] == perspective_key
            }
            if any(index >= frames for index in excluded_indices):
                raise DatasetLockError("frame_audit_index_out_of_range")
            valid_frame_indices = tuple(
                index for index in range(frames) if index not in excluded_indices
            )
            if not valid_frame_indices:
                # The audit is authoritative for invalid physical frames. A
                # perspective whose every frame is invalid is explicitly
                # excluded; the source-group check below still fails closed
                # if this removes every valid perspective for a source.
                excluded_perspective_keys.append(perspective_key)
                continue
            perspectives.append(
                TrainingPerspective(
                    assignment,
                    shard,
                    len(valid_frame_indices),
                    valid_frame_indices,
                )
            )
        self.perspectives = tuple(sorted(perspectives, key=lambda item: item.key))
        self.excluded_perspective_keys = tuple(sorted(excluded_perspective_keys))
        present = {_source_group(item.assignment.teacher_role) for item in self.perspectives}
        if present != set(lock.weights):
            raise DatasetLockError("training_source_group_mismatch")

    def plan_epoch(self, epoch: int) -> EpochPlan:
        if type(epoch) is not int or epoch < 0:
            raise ValueError("epoch must be a non-negative integer")
        rng = random.Random((self.seed << 32) ^ epoch)
        quotas = _allocate(self.lock.samples_per_epoch, self.lock.weights)
        by_source: dict[str, list[TrainingPerspective]] = defaultdict(list)
        for item in self.perspectives:
            by_source[item.source_group].append(item)

        counts: dict[TrainingPerspective, int] = {}
        for source in sorted(quotas):
            counts.update(_hierarchical_counts(
                sorted(by_source[source], key=lambda item: item.key),
                quotas[source],
                self.lock.max_frames_per_perspective_per_epoch,
                rng,
            ))

        perspective_order = [item for item, count in counts.items() if count]
        rng.shuffle(perspective_order)
        keys: list[SampleKey] = []
        repeated = 0
        for perspective in perspective_order:
            count = counts[perspective]
            indices: list[int] = []
            while len(indices) < count:
                cycle = list(perspective.valid_frame_indices)
                rng.shuffle(cycle)
                indices.extend(cycle[:count - len(indices)])
            repeated += max(0, count - perspective.frames)
            keys.extend(
                SampleKey(*perspective.key, frame_index)
                for frame_index in indices
            )
        source_counts = Counter()
        perspective_by_key = {item.key: item for item in self.perspectives}
        for key in keys:
            source_counts[perspective_by_key[key.perspective_key].source_group] += 1
        encoded = [
            [key.replay_id, key.teacher_player_id, key.teacher_role, key.frame_index]
            for key in keys
        ]
        digest = sha256(json.dumps(
            encoded, ensure_ascii=False, separators=(",", ":")
        ).encode()).hexdigest()
        return EpochPlan(
            epoch,
            self.seed,
            tuple(keys),
            tuple(sorted(source_counts.items())),
            repeated,
            digest,
        )

    def iter_epoch(self, plan: EpochPlan) -> Iterator[dict[str, Any]]:
        """Yield a planned epoch using a bounded deterministic shuffle buffer."""

        if plan.seed != self.seed:
            raise DatasetLockError("epoch_plan_seed_mismatch")
        selected: dict[tuple[str, int, str], dict[int, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        perspective_order: list[tuple[str, int, str]] = []
        for key in plan.keys:
            if key.perspective_key not in selected:
                perspective_order.append(key.perspective_key)
            selected[key.perspective_key][key.frame_index] += 1

        entries = {item.key: item for item in self.perspectives}
        shuffle_rng = random.Random(
            (self.seed << 32) ^ plan.epoch ^ 0x57524D42
        )
        buffer: list[dict[str, Any]] = []
        yielded = 0
        for perspective_key in perspective_order:
            perspective = entries.get(perspective_key)
            if perspective is None:
                raise DatasetLockError("epoch_plan_unknown_perspective")
            requested = selected[perspective_key]
            found: set[int] = set()
            shard = self.label_root / perspective.shard
            try:
                handle = gzip.open(shard, "rt", encoding="utf-8", newline="")
            except OSError as exc:
                raise DatasetLockError("missing_label_shard") from exc
            with handle:
                for frame_index, line in enumerate(handle):
                    copies = requested.get(frame_index, 0)
                    if not copies:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise DatasetLockError("invalid_label_record") from exc
                    record_key = (
                        record.get("replay_id"),
                        record.get("teacher_player_id"),
                        record.get("teacher_role"),
                    )
                    if record_key != perspective_key:
                        raise DatasetLockError("label_record_perspective_mismatch")
                    buffer.extend(record for _ in range(copies))
                    found.add(frame_index)
                    while len(buffer) >= self.shuffle_buffer_size:
                        yielded += 1
                        yield buffer.pop(shuffle_rng.randrange(len(buffer)))
            if found != set(requested):
                raise DatasetLockError("label_frame_count_mismatch")
        while buffer:
            yielded += 1
            yield buffer.pop(shuffle_rng.randrange(len(buffer)))
        if yielded != len(plan.keys):
            raise DatasetLockError("incomplete_epoch_plan")
