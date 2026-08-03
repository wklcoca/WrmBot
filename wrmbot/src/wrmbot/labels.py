"""Deterministic teacher-label export for the rule-guided learning layer.

This module is intentionally outside the dependency-free :mod:`wrmbot` core.
It reconstructs replay state, generates only current-observation candidates,
and writes compact JSONL.GZ shards for a later behavior-cloning loader.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import gc
import gzip
from hashlib import sha256
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable

import jax
import jax.numpy as jnp
from generals.core import game

from wrmbot.adapters import rule_input_from_observation
from wrmbot.replay import (
    ReplayError,
    initial_state,
    load_version_audit,
    move_order_by_turn,
    moves_by_turn,
    MODERN_TEACHER_VERSIONS,
    replay_version_epochs,
    teacher_eligibility_reason,
    _step_replay,
)
from wrmbot.rules import (
    CONTRACT_SCHEMA_VERSION,
    FEATURE_ORDER,
    CandidatePipeline,
    Direction,
    PlanType,
    PrimitiveAction,
    Terrain,
)


LABEL_SCHEMA_VERSION = 3
EXPORTER_VERSION = "teacher-label-export-v3"
DEFAULT_AUDIT_PATH = Path(__file__).resolve().parents[3] / "docs" / "replay-version-audit.example.json"
_ROLE_ORDER = (
    "anti_aj_human",
    "im_srry",
    "averagejoe",
    "champion_human",
    "championship_anonymous",
)
_RULE_PLAN_TYPES = (
    PlanType.EXPAND,
    PlanType.GATHER,
    PlanType.CAPTURE_CITY,
    PlanType.DEFEND_GENERAL,
    PlanType.INTERCEPT,
)
_HIGH_CONFIDENCE_SEGMENTS = ("capture_city", "defense_intercept")
_DEFENSE_CORRIDOR_RADIUS = 3


def _name(value: str) -> str:
    return " ".join(value.casefold().split())


def _split(key: str) -> str:
    """Stable 80/10/10 split from an identity or replay identifier."""

    bucket = int(sha256(key.encode("utf-8")).hexdigest()[:8], 16) % 10
    return "train" if bucket < 8 else "validation" if bucket == 8 else "test"


def _file_sha256(path: Path) -> str:
    try:
        return sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        raise ReplayError("missing_exporter_source", str(path)) from exc


def _optional_file_sha256(path: Path) -> str:
    """Hash optional provenance inputs without making synthetic fixtures fragile."""

    if not path.is_file():
        return "missing"
    return _file_sha256(path)


def _exporter_fingerprint(audit_sha256: str, meta_root: Path | None = None) -> str:
    root = Path(__file__).resolve()
    meta_root = meta_root or root.parents[3] / "数据集" / "meta"
    payload = {
        "exporter_version": EXPORTER_VERSION,
        "label_schema": LABEL_SCHEMA_VERSION,
        "contract_schema": CONTRACT_SCHEMA_VERSION,
        "feature_order": FEATURE_ORDER,
        "plan_types": tuple(item.value for item in PlanType),
        "audit_sha256": audit_sha256,
        "source_sha256": {
            "labels.py": _file_sha256(root),
            "replay.py": _file_sha256(root.with_name("replay.py")),
            "rules/candidates.py": _file_sha256(root.parent / "rules" / "candidates.py"),
            "rules/contracts.py": _file_sha256(root.parent / "rules" / "contracts.py"),
            "adapters/generals_bots.py": _file_sha256(
                root.parent / "adapters" / "generals_bots.py"
            ),
            "replay_decoder.py": _file_sha256(root.with_name("replay_decoder.py")),
            "lossless_replay_decoder.py": _file_sha256(
                root.parents[3] / "wrmbot" / "tools" / "lossless_replay_decoder.py"
            ),
        },
        "registry_sha256": {
            "antiaj_whitelist.json": _optional_file_sha256(meta_root / "antiaj_whitelist.json"),
            "verified_pool.json": _optional_file_sha256(meta_root / "verified_pool.json"),
            "official_championship_replays.json": _optional_file_sha256(
                meta_root / "official_championship_replays.json"
            ),
        },
    }
    encoded = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("ascii")
    return sha256(encoded).hexdigest()


def _load_started_index(meta: Path) -> dict[str, int]:
    started: dict[str, int] = {}
    for path in sorted(meta.glob("list_*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if not isinstance(payload, list):
            continue
        for item in payload:
            if not isinstance(item, dict) or not isinstance(item.get("id"), str):
                continue
            value = item.get("started")
            if type(value) is int:
                started.setdefault(item["id"], value)
    return started


def _validate_record_provenance(record: dict[str, Any], location: str) -> None:
    for key in ("ruleset_epoch", "map_generation_epoch", "version_audit_sha256", "exporter_fingerprint"):
        value = record.get(key)
        if not isinstance(value, str) or not value:
            raise ReplayError(f"invalid_{key}", location)
    for key in ("version_audit_sha256", "exporter_fingerprint"):
        if len(record[key]) != 64:
            raise ReplayError(f"invalid_{key}", location)
    started = record.get("replay_started_ms")
    if started is not None and type(started) is not int:
        raise ReplayError("invalid_replay_started_ms", location)
    provenance = record.get("teacher_provenance_sha256")
    if not _is_sha256(provenance):
        raise ReplayError("invalid_teacher_provenance_sha256", location)
    registry = record.get("teacher_registry_sha256")
    if not _is_sha256(registry):
        raise ReplayError("invalid_teacher_registry_sha256", location)


def _is_sha256(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def _validate_manifest_payload(
    payload: Any,
    destination: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Validate the export directory index before reading any shard.

    The manifest is a trust boundary: a valid shard from a previous exporter
    must not be silently mixed with a new audit snapshot or contract.
    """

    if not isinstance(payload, dict):
        raise ReplayError("invalid_label_manifest")
    if payload.get("schema_version") != LABEL_SCHEMA_VERSION:
        raise ReplayError("unsupported_label_manifest_schema")
    if payload.get("manifest_schema_version") != 1:
        raise ReplayError("unsupported_label_manifest_schema")
    for key in ("version_audit_sha256", "exporter_fingerprint"):
        if not _is_sha256(payload.get(key)):
            raise ReplayError(f"invalid_manifest_{key}")
    if not _is_sha256(payload.get("teacher_registry_sha256")):
        raise ReplayError("invalid_manifest_teacher_registry_sha256")
    if payload.get("contract_schema_version") != CONTRACT_SCHEMA_VERSION:
        raise ReplayError("manifest_contract_schema_mismatch")
    shards = payload.get("shards")
    replays = payload.get("replays")
    if not isinstance(shards, list) or any(
        not isinstance(name, str) or not name or Path(name).name != name
        for name in shards
    ):
        raise ReplayError("invalid_label_manifest_shards")
    if len(shards) != len(set(shards)):
        raise ReplayError("duplicate_label_manifest_shard")
    if not isinstance(replays, list):
        raise ReplayError("invalid_label_manifest_replays")
    if set(shards) != {
        item.get("shard") for item in replays if isinstance(item, dict)
    } or len(replays) != len(shards):
        raise ReplayError("label_manifest_shard_mismatch")
    if type(payload.get("frames")) is not int or payload["frames"] < 0:
        raise ReplayError("invalid_label_manifest_frames")
    entries: dict[str, dict[str, Any]] = {}
    total_frames = 0
    for item in replays:
        if not isinstance(item, dict) or not isinstance(item.get("shard"), str):
            raise ReplayError("invalid_label_manifest_replay")
        shard_name = item["shard"]
        if shard_name in entries:
            raise ReplayError("duplicate_label_manifest_shard", shard_name)
        for key in (
            "replay_id", "input_sha256", "content_sha256",
            "version_audit_sha256", "exporter_fingerprint",
            "teacher_provenance_sha256", "teacher_registry_sha256",
        ):
            if not isinstance(item.get(key), str) or not item[key]:
                raise ReplayError("invalid_label_manifest_replay", shard_name)
        if not _is_sha256(item["input_sha256"]) or not _is_sha256(item["content_sha256"]):
            raise ReplayError("invalid_label_manifest_replay", shard_name)
        if item["version_audit_sha256"] != payload["version_audit_sha256"]:
            raise ReplayError("manifest_audit_mismatch", shard_name)
        if item["exporter_fingerprint"] != payload["exporter_fingerprint"]:
            raise ReplayError("manifest_exporter_mismatch", shard_name)
        if not _is_sha256(item["teacher_provenance_sha256"]):
            raise ReplayError("invalid_label_manifest_replay", shard_name)
        if item["teacher_registry_sha256"] != payload["teacher_registry_sha256"]:
            raise ReplayError("manifest_teacher_registry_mismatch", shard_name)
        if type(item.get("frames")) is not int or item["frames"] < 0:
            raise ReplayError("invalid_label_manifest_replay", shard_name)
        total_frames += item["frames"]
        entries[shard_name] = item
    failed_replays = payload.get("failed_replays", [])
    if not isinstance(failed_replays, list):
        raise ReplayError("invalid_label_manifest_failures")
    failure_keys: set[tuple[str, int, str]] = set()
    observed_failure_counts: dict[str, int] = defaultdict(int)
    for failure in failed_replays:
        if not isinstance(failure, dict):
            raise ReplayError("invalid_label_manifest_failure")
        for key in (
            "replay_id", "input_sha256", "version_audit_sha256",
            "exporter_fingerprint", "teacher_provenance_sha256",
            "teacher_registry_sha256", "teacher_role", "reason",
        ):
            if not isinstance(failure.get(key), str) or not failure[key]:
                raise ReplayError("invalid_label_manifest_failure")
        if not _is_sha256(failure["input_sha256"]):
            raise ReplayError("invalid_label_manifest_failure")
        if not _is_sha256(failure["version_audit_sha256"]):
            raise ReplayError("invalid_label_manifest_failure")
        if not _is_sha256(failure["exporter_fingerprint"]):
            raise ReplayError("invalid_label_manifest_failure")
        if not _is_sha256(failure["teacher_provenance_sha256"]):
            raise ReplayError("invalid_label_manifest_failure")
        if failure["version_audit_sha256"] != payload["version_audit_sha256"]:
            raise ReplayError("manifest_audit_mismatch")
        if failure["exporter_fingerprint"] != payload["exporter_fingerprint"]:
            raise ReplayError("manifest_exporter_mismatch")
        if failure["teacher_registry_sha256"] != payload["teacher_registry_sha256"]:
            raise ReplayError("manifest_teacher_registry_mismatch")
        player_id = failure.get("teacher_player_id")
        if type(player_id) is not int or player_id < 0:
            raise ReplayError("invalid_label_manifest_failure")
        key = (failure["replay_id"], player_id, failure["teacher_role"])
        if key in failure_keys:
            raise ReplayError("duplicate_label_manifest_failure")
        failure_keys.add(key)
        observed_failure_counts[failure["reason"]] += 1
        sidecar_name = failure.get("failure_sidecar")
        if sidecar_name is not None and (
            not isinstance(sidecar_name, str)
            or not sidecar_name
            or Path(sidecar_name).name != sidecar_name
        ):
            raise ReplayError("invalid_label_manifest_failure")
        if sidecar_name is not None:
            failure_path = destination / sidecar_name
            if not failure_path.is_file():
                raise ReplayError("missing_label_failure_sidecar", sidecar_name)
            try:
                sidecar_payload = json.loads(failure_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                raise ReplayError("invalid_label_failure_sidecar", sidecar_name) from exc
            if sidecar_payload != failure:
                raise ReplayError("label_failure_sidecar_mismatch", sidecar_name)
    declared_failure_counts = payload.get("failure_counts", {})
    if not isinstance(declared_failure_counts, dict):
        raise ReplayError("invalid_label_manifest_failure_counts")
    normalized_failure_counts: dict[str, int] = {}
    for reason, count in declared_failure_counts.items():
        if not isinstance(reason, str) or type(count) is not int or count < 0:
            raise ReplayError("invalid_label_manifest_failure_counts")
        normalized_failure_counts[reason] = count
    if normalized_failure_counts != dict(sorted(observed_failure_counts.items())):
        raise ReplayError("label_manifest_failure_count_mismatch")
    if total_frames != payload["frames"]:
        raise ReplayError("label_manifest_frame_count_mismatch")
    for shard_name in shards:
        path = destination / shard_name
        if not path.is_file():
            raise ReplayError("missing_label_shard", shard_name)
        expected = entries[shard_name]
        if sha256(path.read_bytes()).hexdigest() != expected["content_sha256"]:
            raise ReplayError("label_shard_hash_mismatch", shard_name)
        sidecar = destination / f"{shard_name.removesuffix('.jsonl.gz')}.meta.json"
        if not sidecar.is_file():
            raise ReplayError("missing_label_sidecar", shard_name)
        try:
            sidecar_payload = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ReplayError("invalid_label_sidecar", shard_name) from exc
        for key in (
            "replay_id", "input_sha256", "content_sha256",
            "version_audit_sha256", "exporter_fingerprint",
        ):
            if sidecar_payload.get(key) != expected[key]:
                raise ReplayError("label_sidecar_mismatch", shard_name)
        if sidecar_payload.get("frames") != expected["frames"]:
            raise ReplayError("label_sidecar_mismatch", shard_name)
        if sidecar_payload.get("teacher_provenance_sha256") != expected["teacher_provenance_sha256"]:
            raise ReplayError("label_sidecar_mismatch", shard_name)
        if sidecar_payload.get("teacher_registry_sha256") != expected["teacher_registry_sha256"]:
            raise ReplayError("label_sidecar_mismatch", shard_name)
    return entries, payload


def _label_shards(destination: Path) -> tuple[list[Path], dict[str, dict[str, Any]] | None, dict[str, Any] | None]:
    manifest = destination / "manifest.json"
    if not manifest.is_file():
        return sorted(destination.glob("teacher-*.jsonl.gz")), None, None
    try:
        payload = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ReplayError("invalid_label_manifest") from exc
    entries, validated = _validate_manifest_payload(payload, destination)
    return [destination / name for name in validated["shards"]], entries, validated


def _validate_record_against_manifest(
    record: dict[str, Any], expected: dict[str, Any], location: str
) -> None:
    for key in (
        "replay_id", "version_audit_sha256", "exporter_fingerprint",
    ):
        if record.get(key) != expected.get(key):
            raise ReplayError("label_record_manifest_mismatch", location)
    if record.get("teacher_provenance_sha256") != expected["teacher_provenance_sha256"]:
        raise ReplayError("label_record_manifest_mismatch", location)
    if record.get("teacher_registry_sha256") != expected["teacher_registry_sha256"]:
        raise ReplayError("label_record_manifest_mismatch", location)


@dataclass(frozen=True, slots=True)
class TeacherReplay:
    replay_id: str
    path: Path
    source_tags: tuple[str, ...]
    teacher_role: str
    teacher_player: int
    teacher_name: str
    split: str
    version: int
    started_ms: int | None = None
    teacher_provenance_sha256: str = ""
    championship_evidence_status: str = "not_applicable"


@dataclass(frozen=True, slots=True)
class LabelExportReport:
    replays: int
    frames: int
    shards: tuple[str, ...]
    skipped: tuple[tuple[str, int], ...]
    manifest_sha256: str


@dataclass(frozen=True, slots=True)
class TeacherExample:
    """One validated future behavior-cloning example without ML dependencies."""

    replay_id: str
    teacher_role: str
    split: str
    turn: int
    player: int
    candidate_ids: tuple[str, ...]
    positive_candidate_ids: tuple[str, ...]
    teacher_action: tuple[int, int, int, int, int]
    free_action_target: bool
    outcome: int


def iter_teacher_examples(
    output_root: str | Path, *, split: str | None = None
) -> Iterable[TeacherExample]:
    """Yield fail-closed BC examples, retaining all positive candidates.

    When no rule candidate matches, a raw teacher action is available only
    when the export explicitly labels it as ``FREE_ACTION``.
    """

    if split is not None and split not in ("train", "validation", "test"):
        raise ValueError("split must be train, validation, test, or None")
    destination = Path(output_root)
    shard_paths, listed_meta, _ = _label_shards(destination)
    for shard in shard_paths:
        expected = listed_meta.get(shard.name) if listed_meta is not None else None
        with gzip.open(shard, "rt", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ReplayError("invalid_label_json", f"{shard.name}:{line_number}") from exc
                if record.get("schema_version") != LABEL_SCHEMA_VERSION:
                    raise ReplayError("unsupported_label_schema", f"{shard.name}:{line_number}")
                _validate_record_provenance(record, f"{shard.name}:{line_number}")
                if expected is not None:
                    _validate_record_against_manifest(
                        record, expected, f"{shard.name}:{line_number}"
                    )
                record_split = record.get("split")
                if record_split not in ("train", "validation", "test"):
                    raise ReplayError("invalid_label_split", f"{shard.name}:{line_number}")
                if split is not None and record_split != split:
                    continue
                candidates = record.get("candidates")
                if not isinstance(candidates, list):
                    raise ReplayError("invalid_label_candidates", f"{shard.name}:{line_number}")
                candidate_ids = []
                for candidate in candidates:
                    if not isinstance(candidate, dict) or not isinstance(candidate.get("id"), str):
                        raise ReplayError("invalid_label_candidate", f"{shard.name}:{line_number}")
                    candidate_ids.append(candidate["id"])
                if len(candidate_ids) != len(set(candidate_ids)):
                    raise ReplayError("duplicate_label_candidate_id", f"{shard.name}:{line_number}")
                matches = record.get("matched_candidate_ids")
                if not isinstance(matches, list) or any(not isinstance(value, str) for value in matches):
                    raise ReplayError("invalid_label_matches", f"{shard.name}:{line_number}")
                if len(matches) != len(set(matches)) or any(value not in candidate_ids for value in matches):
                    raise ReplayError("invalid_label_matches", f"{shard.name}:{line_number}")
                action = record.get("teacher_action")
                if not isinstance(action, list):
                    raise ReplayError("invalid_teacher_action", f"{shard.name}:{line_number}")
                try:
                    teacher_action = PrimitiveAction.from_vector(action)
                except (TypeError, ValueError) as exc:
                    raise ReplayError("invalid_teacher_action", f"{shard.name}:{line_number}") from exc
                free_action = record.get("free_action_target")
                if type(free_action) is not bool or free_action != (not teacher_action.is_pass and not matches):
                    raise ReplayError("invalid_free_action_target", f"{shard.name}:{line_number}")
                if not isinstance(record.get("replay_id"), str) or record.get("teacher_role") not in _ROLE_ORDER:
                    raise ReplayError("invalid_label_identity", f"{shard.name}:{line_number}")
                if type(record.get("turn")) is not int or type(record.get("player")) is not int:
                    raise ReplayError("invalid_label_position", f"{shard.name}:{line_number}")
                if record.get("outcome") not in (0, 1):
                    raise ReplayError("invalid_label_outcome", f"{shard.name}:{line_number}")
                yield TeacherExample(
                    record["replay_id"], record["teacher_role"], record_split,
                    record["turn"], record["player"], tuple(candidate_ids),
                    tuple(matches), teacher_action.as_vector(), free_action,
                    record["outcome"],
                )


def summarize_teacher_coverage(
    output_root: str | Path,
) -> dict[str, dict[str, Any]]:
    """Report candidate coverage separately for each verified teacher role.

    This reads deterministic label shards only, so it cannot leak replay state
    or a future trajectory into online candidate generation.  Rule-plan types
    are retained at zero to expose a source-specific coverage gap.
    """

    destination = Path(output_root)
    shard_paths, listed_meta, _ = _label_shards(destination)
    records: dict[str, dict[str, Any]] = {}
    for shard in shard_paths:
        with gzip.open(shard, "rt", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ReplayError(
                        "invalid_label_json", f"{shard.name}:{line_number}"
                    ) from exc
                if record.get("schema_version") != LABEL_SCHEMA_VERSION:
                    raise ReplayError(
                        "unsupported_label_schema", f"{shard.name}:{line_number}"
                    )
                _validate_record_provenance(record, f"{shard.name}:{line_number}")
                expected = listed_meta.get(shard.name) if listed_meta is not None else None
                if expected is not None:
                    _validate_record_against_manifest(
                        record, expected, f"{shard.name}:{line_number}"
                    )
                role = record.get("teacher_role")
                if role not in _ROLE_ORDER:
                    raise ReplayError(
                        "invalid_teacher_role", f"{shard.name}:{line_number}"
                    )
                bucket = records.setdefault(
                    role,
                    {
                        "frames": 0,
                        "action_kinds": {"full": 0, "split": 0, "pass": 0},
                        "candidate_counts": {kind.value: 0 for kind in _RULE_PLAN_TYPES},
                        "matched_frames": {kind.value: 0 for kind in _RULE_PLAN_TYPES},
                        "free_action_targets": 0,
                        "high_confidence": {
                            segment: {
                                "qualified_frames": 0,
                                "matched_frames": 0,
                                "excluded_reasons": {},
                            }
                            for segment in _HIGH_CONFIDENCE_SEGMENTS
                        },
                    },
                )
                bucket["frames"] += 1
                action = record.get("teacher_action")
                if action == [1, 0, 0, 0, 0]:
                    bucket["action_kinds"]["pass"] += 1
                elif isinstance(action, list) and len(action) == 5 and action[4] == 1:
                    bucket["action_kinds"]["split"] += 1
                else:
                    bucket["action_kinds"]["full"] += 1
                candidates = record.get("candidates")
                if not isinstance(candidates, list):
                    raise ReplayError(
                        "invalid_label_candidates", f"{shard.name}:{line_number}"
                    )
                by_id: dict[str, str] = {}
                for candidate in candidates:
                    if not isinstance(candidate, dict):
                        raise ReplayError(
                            "invalid_label_candidate", f"{shard.name}:{line_number}"
                        )
                    plan_id, plan_type = candidate.get("id"), candidate.get("type")
                    if not isinstance(plan_id, str) or not isinstance(plan_type, str):
                        raise ReplayError(
                            "invalid_label_candidate", f"{shard.name}:{line_number}"
                        )
                    by_id[plan_id] = plan_type
                    if plan_type in bucket["candidate_counts"]:
                        bucket["candidate_counts"][plan_type] += 1
                matches = record.get("matched_candidate_ids")
                if not isinstance(matches, list) or any(not isinstance(value, str) for value in matches):
                    raise ReplayError(
                        "invalid_label_matches", f"{shard.name}:{line_number}"
                    )
                for plan_type in {by_id[value] for value in matches if value in by_id}:
                    if plan_type in bucket["matched_frames"]:
                        bucket["matched_frames"][plan_type] += 1
                if record.get("free_action_target") is True:
                    bucket["free_action_targets"] += 1
                _summarize_high_confidence(
                    record, by_id, bucket["high_confidence"], shard.name, line_number
                )
    for bucket in records.values():
        for segment in _HIGH_CONFIDENCE_SEGMENTS:
            qualified = bucket["high_confidence"][segment]["qualified_frames"]
            matched = bucket["high_confidence"][segment]["matched_frames"]
            bucket["high_confidence"][segment]["top16_coverage"] = (
                matched / qualified if qualified else None
            )
            bucket["high_confidence"][segment]["wilson_95"] = _wilson_95(
                matched, qualified
            )
    return {role: records[role] for role in _ROLE_ORDER if role in records}


def _wilson_95(successes: int, total: int) -> tuple[float, float] | None:
    if total == 0:
        return None
    z = 1.959963984540054
    proportion = successes / total
    denominator = 1.0 + z * z / total
    centre = (proportion + z * z / (2.0 * total)) / denominator
    radius = z * ((proportion * (1.0 - proportion) / total + z * z / (4.0 * total * total)) ** 0.5) / denominator
    return centre - radius, centre + radius


def _summarize_high_confidence(
    record: dict[str, Any],
    candidates: dict[str, str],
    summary: dict[str, dict[str, Any]],
    shard_name: str,
    line_number: int,
) -> None:
    """Aggregate only directly verifiable strategic fragments.

    A city fragment is qualified only when the teacher's current action itself
    is a one-step strict city capture.  A defensive fragment requires a
    visible threat path plus teacher reinforcement into the near-general
    defense corridor or a strict intercept.  The
    stored candidate-match flag is the coverage numerator, never eligibility.
    """
    annotations = record.get("high_confidence")
    if not isinstance(annotations, dict):
        raise ReplayError("invalid_high_confidence", f"{shard_name}:{line_number}")
    matches = record.get("matched_candidate_ids")
    if not isinstance(matches, list):
        raise ReplayError("invalid_label_matches", f"{shard_name}:{line_number}")
    for segment in _HIGH_CONFIDENCE_SEGMENTS:
        annotation = annotations.get(segment)
        if not isinstance(annotation, dict):
            raise ReplayError("invalid_high_confidence", f"{shard_name}:{line_number}")
        qualified = annotation.get("qualified")
        reason = annotation.get("reason")
        if type(qualified) is not bool or not isinstance(reason, str):
            raise ReplayError("invalid_high_confidence", f"{shard_name}:{line_number}")
        bucket = summary[segment]
        if not qualified:
            excluded = bucket["excluded_reasons"]
            excluded[reason] = excluded.get(reason, 0) + 1
            continue
        bucket["qualified_frames"] += 1
        if type(annotation.get("candidate_match")) is not bool:
            raise ReplayError("invalid_high_confidence", f"{shard_name}:{line_number}")
        if annotation["candidate_match"]:
            bucket["matched_frames"] += 1


def _load_json(path: Path, default: Any) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def _official_championship_replay_ids(meta: Path) -> set[str]:
    """Return only replay IDs explicitly listed by official event evidence."""

    payload = _load_json(meta / "official_championship_replays.json", None)
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        return set()
    events = payload.get("events")
    if not isinstance(events, dict):
        return set()
    result: set[str] = set()
    for event in events.values():
        if not isinstance(event, dict):
            continue
        ids = event.get("replay_ids")
        if isinstance(ids, list):
            result.update(value for value in ids if isinstance(value, str) and value)
    return result


def _teacher_provenance_sha256(
    replay: dict[str, Any],
    source_tags: tuple[str, ...],
    role: str,
    teacher_name: str,
    teacher_player: int,
    split: str,
    meta: Path,
    championship_evidence_status: str = "not_applicable",
) -> str:
    evidence = {
        "replay_id": replay.get("id"),
        "replay_version": replay.get("version"),
        "usernames": replay.get("usernames"),
        "source_tags": source_tags,
        "teacher_role": role,
        "teacher_name": teacher_name,
        "teacher_player": teacher_player,
        "split": split,
        "championship_evidence_status": championship_evidence_status,
        "identity_registry_sha256": {
            "antiaj_whitelist.json": _optional_file_sha256(meta / "antiaj_whitelist.json"),
            "verified_pool.json": _optional_file_sha256(meta / "verified_pool.json"),
            "official_championship_replays.json": _optional_file_sha256(
                meta / "official_championship_replays.json"
            ),
        },
    }
    encoded = json.dumps(evidence, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("ascii")
    return sha256(encoded).hexdigest()


def _teacher_registry_sha256(meta: Path) -> str:
    payload = {
        name: _optional_file_sha256(meta / name)
        for name in (
            "antiaj_whitelist.json",
            "verified_pool.json",
            "official_championship_replays.json",
        )
    }
    encoded = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("ascii")
    return sha256(encoded).hexdigest()


def _teachers_for(
    replay: dict[str, Any],
    source_tags: tuple[str, ...],
    anti_winners: dict[str, str],
    verified_players: set[str],
) -> tuple[tuple[str, int, str], ...]:
    usernames = replay["usernames"]
    names = tuple(_name(value) for value in usernames)
    replay_id = replay["id"]
    if any(tag.startswith("antiaj_") for tag in source_tags):
        winner = anti_winners.get(replay_id)
        if winner is not None and names.count(winner) == 1:
            player = names.index(winner)
            return (("anti_aj_human", player, usernames[player]),)
    if any(tag.startswith("imsrry_") for tag in source_tags):
        matches = [index for index, value in enumerate(names) if value == "im srry.."]
        if len(matches) == 1:
            return (("im_srry", matches[0], usernames[matches[0]]),)
    if any(tag == "averagejoe" for tag in source_tags):
        matches = [index for index, value in enumerate(names) if value == "average joe"]
        if len(matches) == 1:
            return (("averagejoe", matches[0], usernames[matches[0]]),)
    if any(tag.startswith("champions_") for tag in source_tags):
        matches = [index for index, value in enumerate(names) if value in verified_players]
        if len(matches) in (1, 2):
            return tuple(
                ("champion_human", index, usernames[index])
                for index in matches
            )
        return tuple(
            ("championship_anonymous", index, usernames[index])
            for index in range(len(usernames))
        )
    return ()


def _teacher_for(
    replay: dict[str, Any],
    source_tags: tuple[str, ...],
    anti_winners: dict[str, str],
    verified_players: set[str],
) -> tuple[str, int, str] | None:
    """Compatibility helper returning the first deterministic teacher view."""

    teachers = _teachers_for(replay, source_tags, anti_winners, verified_players)
    return teachers[0] if teachers else None


def collect_teacher_replays(
    decoded_root: str | Path,
    *,
    meta_root: str | Path | None = None,
    audit_path: str | Path | None = None,
) -> tuple[tuple[TeacherReplay, ...], tuple[tuple[str, int], ...]]:
    """Collect globally deduplicated, identity-resolved teacher replays.

    Queue manifests are authoritative; directory enumeration is deliberately
    forbidden.  Ambiguous championship identities become explicit anonymous
    player views; unresolved non-championship identities remain outside the
    training export rather than being guessed.
    """

    decoded = Path(decoded_root)
    meta = Path(meta_root) if meta_root is not None else decoded.parent / "meta"
    audit = load_version_audit(audit_path or DEFAULT_AUDIT_PATH)
    started_index = _load_started_index(meta)
    if not set(MODERN_TEACHER_VERSIONS).issubset(set(audit["teacher_versions"])):
        raise ReplayError("audit_does_not_authorize_modern_teachers")
    anti_raw = _load_json(meta / "antiaj_whitelist.json", [])
    anti_winners = {
        str(item["id"]): _name(str(item["winner"]))
        for item in anti_raw
        if isinstance(item, dict) and isinstance(item.get("id"), str)
        and isinstance(item.get("winner"), str)
    }
    verified_raw = _load_json(meta / "verified_pool.json", {})
    verified_players = {
        _name(str(player)) for player in verified_raw
    } if isinstance(verified_raw, dict) else set()
    official_championship_ids = _official_championship_replay_ids(meta)
    grouped: dict[str, list[tuple[str, Path]]] = defaultdict(list)
    skipped: dict[str, int] = defaultdict(int)
    for queue_path in sorted(meta.glob("queue_*.json")):
        source = queue_path.stem.removeprefix("queue_")
        queue = _load_json(queue_path, None)
        if not isinstance(queue, list):
            skipped["invalid_source_queue"] += 1
            continue
        seen_in_queue: set[str] = set()
        for item in queue:
            replay_id = item.get("id") if isinstance(item, dict) else None
            if not isinstance(replay_id, str) or not replay_id:
                skipped["invalid_queue_entry"] += 1
                continue
            if replay_id in seen_in_queue:
                skipped["duplicate_queue_id"] += 1
                continue
            seen_in_queue.add(replay_id)
            if item.get("done") is not True:
                skipped["queue_not_done"] += 1
                continue
            path = decoded / source / f"{replay_id}.gioreplay"
            if not path.is_file():
                skipped["missing_decoded_file"] += 1
                continue
            grouped[replay_id].append((source, path))

    selected: list[TeacherReplay] = []
    for replay_id, entries in sorted(grouped.items()):
        source_tags = tuple(sorted(source for source, _ in entries))
        path = sorted(entries)[0][1]
        try:
            replay = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            skipped["decode_error"] += 1
            continue
        if replay.get("id") != replay_id:
            skipped["replay_id_mismatch"] += 1
            continue
        started_ms = started_index.get(replay_id)
        reason = teacher_eligibility_reason(
            replay, started_ms=started_ms, audit=audit
        )
        if reason is not None:
            skipped[reason] += 1
            continue
        teachers = _teachers_for(replay, source_tags, anti_winners, verified_players)
        if not teachers:
            skipped["unresolved_teacher"] += 1
            continue
        championship = any(tag.startswith("champions_") for tag in source_tags)
        evidence_status = (
            "official_replay_id_verified" if replay_id in official_championship_ids
            else "discovery_only"
        ) if championship else "not_applicable"
        for role, player, teacher_name in teachers:
            # Identity split prevents an anti-AJ player's held-out games leaking
            # through another replay. All views of one championship replay stay
            # in the same split so the game cannot cross train/test boundaries.
            split_key = _name(teacher_name) if role == "anti_aj_human" else replay_id
            split = _split(split_key)
            selected.append(
                TeacherReplay(
                    replay_id, path, source_tags, role, player, teacher_name,
                    split, replay["version"], started_ms,
                    _teacher_provenance_sha256(
                        replay, source_tags, role, teacher_name, player, split,
                        meta, evidence_status,
                    ),
                    evidence_status,
                )
            )
    selected.sort(key=lambda item: (item.split, item.replay_id, item.teacher_player, item.teacher_role))
    return tuple(selected), tuple(sorted(skipped.items()))


def _candidate_record(plan: Any) -> dict[str, Any]:
    return {
        "id": plan.plan_id,
        "type": plan.plan_type.value,
        "target": plan.target,
        "actions": [action.as_vector() for action in plan.actions],
        "features": list(plan.features),
    }


def _observation_record(state: Any) -> list[list[list[Any]]]:
    return [
        [[cell.terrain.value, cell.owner, cell.armies, cell.visible] for cell in row]
        for row in state.board
    ]


def _observable_actions_record(actions: frozenset[PrimitiveAction]) -> list[list[int]]:
    """Serialize only the current-view action mask in stable vector order."""

    return [
        list(action.as_vector())
        for action in sorted(actions, key=PrimitiveAction.as_vector)
    ]


def _high_confidence_record(
    action: PrimitiveAction,
    state: Any,
    candidates: tuple[Any, ...],
) -> dict[str, dict[str, Any]]:
    """Annotate a frame from its current-observation candidate proof.

    Qualification deliberately does not depend on a candidate match. A city
    fragment proves that the teacher itself made a strict, direct city capture.
    A defensive fragment proves a visible enemy-to-general route and that the
    teacher reinforced toward the general or removed an army on that route.
    Candidate matches are used only afterward as the coverage numerator.
    """
    matching = [
        plan for plan in candidates
        if plan.plan_type not in (PlanType.PASS, PlanType.FREE_ACTION)
        and plan.first_action == action
    ]
    city_qualified = _is_direct_city_capture(state, action)
    defense_qualified = _is_visible_defense_or_intercept(state, action)
    city_match = any(plan.plan_type is PlanType.CAPTURE_CITY for plan in matching)
    defense_match = any(
        plan.plan_type in (PlanType.DEFEND_GENERAL, PlanType.INTERCEPT)
        for plan in matching
    )
    return {
        "capture_city": {
            "qualified": city_qualified,
            "reason": "teacher_direct_city_capture" if city_qualified else "teacher_not_direct_city_capture",
            "candidate_match": city_match,
        },
        "defense_intercept": {
            "qualified": defense_qualified,
            "reason": "teacher_visible_defense_or_intercept" if defense_qualified else "teacher_not_visible_defense_or_intercept",
            "candidate_match": defense_match,
        },
    }


def _neighbors(state: Any, coordinate: tuple[int, int]) -> tuple[tuple[int, int], ...]:
    row, col = coordinate
    result = []
    for direction in Direction:
        dr, dc = direction.delta
        neighbor = row + dr, col + dc
        if 0 <= neighbor[0] < state.height and 0 <= neighbor[1] < state.width:
            result.append(neighbor)
    return tuple(result)


def _visible_distances(
    state: Any, start: tuple[int, int]
) -> dict[tuple[int, int], int]:
    distances = {start: 0}
    queue = [start]
    for coordinate in queue:
        for neighbor in _neighbors(state, coordinate):
            cell = state.board[neighbor[0]][neighbor[1]]
            if neighbor in distances or not (cell.visible and cell.terrain is not Terrain.MOUNTAIN):
                continue
            distances[neighbor] = distances[coordinate] + 1
            queue.append(neighbor)
    return distances


def _visible_general(state: Any) -> tuple[int, int] | None:
    for row in range(state.height):
        for col in range(state.width):
            cell = state.board[row][col]
            if cell.visible and cell.owner == state.player_id and cell.terrain is Terrain.GENERAL:
                return row, col
    return None


def _is_direct_city_capture(state: Any, action: PrimitiveAction) -> bool:
    if action.is_pass or action.split or action.destination is None:
        return False
    source = state.board[action.row][action.col]
    target = state.board[action.destination[0]][action.destination[1]]
    return bool(
        source.visible and source.owner == state.player_id and source.armies is not None
        and target.visible and target.terrain is Terrain.CITY
        and target.owner != state.player_id and target.armies is not None
        and source.armies - 1 > target.armies
    )


def _is_visible_defense_or_intercept(state: Any, action: PrimitiveAction) -> bool:
    if action.is_pass or action.destination is None:
        return False
    general = _visible_general(state)
    if general is None:
        return False
    distances = _visible_distances(state, general)
    threats = {
        coordinate for coordinate, distance in distances.items()
        if 0 < distance <= 8
        and (cell := state.board[coordinate[0]][coordinate[1]]).visible
        and cell.owner is not None and cell.owner not in (-1, state.player_id)
        and cell.armies is not None
    }
    if not threats:
        return False
    source = (action.row, action.col)
    destination = action.destination
    source_cell = state.board[source[0]][source[1]]
    target_cell = state.board[destination[0]][destination[1]]
    intercept = (
        not action.split and destination in threats and source_cell.armies is not None
        and target_cell.armies is not None and source_cell.armies - 1 > target_cell.armies
    )
    reinforce = (
        target_cell.visible and target_cell.owner == state.player_id
        and destination in distances and source in distances
        and distances[destination] < distances[source]
        and distances[destination] <= _DEFENSE_CORRIDOR_RADIUS
    )
    return intercept or reinforce


def _build_teacher_shard(
    teacher: TeacherReplay,
    raw_input: bytes,
    *,
    audit: dict[str, Any],
    exporter_fingerprint: str,
    teacher_registry_sha256: str,
    pipeline: CandidatePipeline,
) -> tuple[bytes, dict[str, Any]]:
    """Build one teacher view without writing files.

    The outer exporter catches replay-specific failures so one malformed or
    non-terminating game cannot discard already completed shards.
    """

    replay = json.loads(raw_input.decode("utf-8"))
    ruleset_epoch, map_generation_epoch = replay_version_epochs(
        teacher.version, started_ms=teacher.started_ms, audit=audit
    )
    state = initial_state(replay)
    moves = moves_by_turn(replay)
    orders = move_order_by_turn(replay)
    replay_records: list[dict[str, Any]] = []
    # Once the last recorded action has been applied, subsequent PASS ticks
    # cannot change ownership or create a winner.  Bound malformed/non-
    # terminating replays at one final no-op tick instead of spending the
    # global 2,000-turn guard on an invariant state.
    last_move_turn = max(moves, default=-1)
    terminal_check_turn = min(2000, last_move_turn + 1)
    while int(state.winner) < 0 and int(state.time) <= terminal_check_turn:
        turn = int(state.time)
        observation = game.get_observation(state, teacher.teacher_player)
        rule_state = rule_input_from_observation(observation, teacher.teacher_player)
        output = pipeline.evaluate_offline(rule_state)
        action = moves.get(turn, {}).get(teacher.teacher_player, PrimitiveAction.pass_turn())
        matches = [
            plan.plan_id for plan in output.candidates
            if plan.plan_type not in (PlanType.PASS, PlanType.FREE_ACTION)
            and plan.first_action == action
        ]
        replay_records.append({
            "schema_version": LABEL_SCHEMA_VERSION,
            "contract_schema_version": rule_state.schema_version,
            "replay_id": teacher.replay_id,
            "replay_version": teacher.version,
            "ruleset_epoch": ruleset_epoch,
            "map_generation_epoch": map_generation_epoch,
            "replay_started_ms": teacher.started_ms,
            "version_audit_sha256": audit["sha256"],
            "exporter_fingerprint": exporter_fingerprint,
            "teacher_provenance_sha256": teacher.teacher_provenance_sha256,
            "teacher_registry_sha256": teacher_registry_sha256,
            "source_tags": teacher.source_tags,
            "teacher_role": teacher.teacher_role,
            "teacher_name": teacher.teacher_name,
            "teacher_player_id": teacher.teacher_player,
            "championship_evidence_status": teacher.championship_evidence_status,
            "split": teacher.split,
            "turn": turn,
            "player": teacher.teacher_player,
            "observation": _observation_record(rule_state),
            "observable_actions": _observable_actions_record(rule_state.observable_actions),
            "candidates": [_candidate_record(plan) for plan in output.candidates],
            "teacher_action": action.as_vector(),
            "matched_candidate_ids": matches,
            "free_action_target": not action.is_pass and not matches,
            "high_confidence": _high_confidence_record(action, rule_state, output.candidates),
        })
        actions = [moves.get(turn, {}).get(player, PrimitiveAction.pass_turn()) for player in (0, 1)]
        state = _step_replay(
            state,
            actions,
            version=replay["version"],
            serialized_order=orders.get(turn, ()),
        )
    if int(state.winner) < 0:
        raise ReplayError("replay_did_not_terminate", teacher.replay_id)
    outcome = int(state.winner == teacher.teacher_player)
    payload = b"".join(
        (json.dumps(record | {"outcome": outcome}, ensure_ascii=True, separators=(",", ":"), sort_keys=True) + "\n").encode("utf-8")
        for record in replay_records
    )
    import io
    compressed_buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=compressed_buffer, mode="wb", mtime=0) as compressed:
        compressed.write(payload)
    compressed_payload = compressed_buffer.getvalue()
    metadata = {
        "replay_id": teacher.replay_id,
        "replay_version": teacher.version,
        "ruleset_epoch": ruleset_epoch,
        "map_generation_epoch": map_generation_epoch,
        "replay_started_ms": teacher.started_ms,
        "version_audit_sha256": audit["sha256"],
        "exporter_fingerprint": exporter_fingerprint,
        "teacher_provenance_sha256": teacher.teacher_provenance_sha256,
        "teacher_registry_sha256": teacher_registry_sha256,
        "source_tags": teacher.source_tags,
        "teacher_role": teacher.teacher_role,
        "teacher_name": teacher.teacher_name,
        "teacher_player_id": teacher.teacher_player,
        "championship_evidence_status": teacher.championship_evidence_status,
        "split": teacher.split,
        "input_sha256": sha256(raw_input).hexdigest(),
        "content_sha256": sha256(compressed_payload).hexdigest(),
        "frames": len(replay_records),
    }
    return compressed_payload, metadata


def _map_shape_from_bytes(raw_input: bytes) -> tuple[int, int] | None:
    try:
        replay = json.loads(raw_input.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError):
        return None
    height = replay.get("mapHeight") if isinstance(replay, dict) else None
    width = replay.get("mapWidth") if isinstance(replay, dict) else None
    if type(height) is not int or type(width) is not int or height <= 0 or width <= 0:
        return None
    return height, width


def _teacher_processing_key(teacher: TeacherReplay) -> tuple[Any, ...]:
    """Group offline replay work by JAX shape without changing output order."""

    try:
        shape = _map_shape_from_bytes(teacher.path.read_bytes())
    except OSError:
        shape = None
    return (
        shape is None,
        shape or (0, 0),
        teacher.replay_id,
        teacher.teacher_player,
        teacher.teacher_role,
    )


def _failure_cache_matches(
    failure: Any,
    teacher: TeacherReplay,
    *,
    input_sha256: str,
    audit_sha256: str,
    exporter_fingerprint: str,
    teacher_registry_sha256: str,
) -> bool:
    """Accept a failure sidecar only for the exact current export inputs."""

    if not isinstance(failure, dict):
        return False
    if failure.get("schema_version") != 1 or failure.get("kind") != "label_export_failure":
        return False
    if not isinstance(failure.get("reason"), str) or not failure["reason"]:
        return False
    if not isinstance(failure.get("detail", ""), str):
        return False
    return (
        failure.get("replay_id") == teacher.replay_id
        and failure.get("replay_version") == teacher.version
        and failure.get("input_sha256") == input_sha256
        and failure.get("version_audit_sha256") == audit_sha256
        and failure.get("exporter_fingerprint") == exporter_fingerprint
        and failure.get("teacher_provenance_sha256") == teacher.teacher_provenance_sha256
        and failure.get("teacher_registry_sha256") == teacher_registry_sha256
        and failure.get("teacher_player_id") == teacher.teacher_player
        and failure.get("teacher_role") == teacher.teacher_role
    )


def export_teacher_labels(
    decoded_root: str | Path,
    output_root: str | Path,
    *,
    meta_root: str | Path | None = None,
    max_replays: int | None = None,
    audit_path: str | Path | None = None,
) -> LabelExportReport:
    """Write deterministic JSONL.GZ teacher-label shards and a manifest."""

    audit = load_version_audit(audit_path or DEFAULT_AUDIT_PATH)
    teachers, skipped = collect_teacher_replays(
        decoded_root, meta_root=meta_root, audit_path=audit_path or DEFAULT_AUDIT_PATH
    )
    if max_replays is not None:
        if type(max_replays) is not int or max_replays <= 0:
            raise ValueError("max_replays must be a positive int or None")
        teachers = teachers[:max_replays]
    # JAX compiles the simulator kernels per (height, width).  Grouping the
    # work keeps those executables bounded; completed shards and the manifest
    # are sorted independently below, so this cannot affect deterministic
    # sample or shard order.
    teachers = tuple(sorted(teachers, key=_teacher_processing_key))
    destination = Path(output_root)
    destination.mkdir(parents=True, exist_ok=True)
    pipeline = CandidatePipeline()
    completed: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    metadata_root = Path(meta_root) if meta_root is not None else Path(decoded_root).parent / "meta"
    exporter_fingerprint = _exporter_fingerprint(audit["sha256"], metadata_root)
    teacher_registry_sha256 = _teacher_registry_sha256(metadata_root)

    def atomic_bytes(path: Path, payload: bytes) -> None:
        fd, temp_path = tempfile.mkstemp(prefix=".labels-", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, path)
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    previous_shape: tuple[int, int] | None = None
    for teacher in teachers:
        raw_input = teacher.path.read_bytes()
        input_sha = sha256(raw_input).hexdigest()
        shape = _map_shape_from_bytes(raw_input)
        if shape != previous_shape:
            if previous_shape is not None:
                jax.clear_caches()
                gc.collect()
            previous_shape = shape
        view_key = json.dumps(
            {
                "replay_id": teacher.replay_id,
                "teacher_player_id": teacher.teacher_player,
                "teacher_role": teacher.teacher_role,
            },
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("ascii")
        stem = f"teacher-{sha256(view_key).hexdigest()}"
        shard = destination / f"{stem}.jsonl.gz"
        sidecar = destination / f"{stem}.meta.json"
        cached: dict[str, Any] | None = None
        if shard.is_file() and sidecar.is_file():
            try:
                cached = json.loads(sidecar.read_text(encoding="utf-8"))
                if (
                    cached.get("replay_id") == teacher.replay_id
                    and cached.get("input_sha256") == input_sha
                    and cached.get("exporter_fingerprint") == exporter_fingerprint
                    and cached.get("version_audit_sha256") == audit["sha256"]
                    and cached.get("teacher_provenance_sha256") == teacher.teacher_provenance_sha256
                    and cached.get("teacher_registry_sha256") == teacher_registry_sha256
                    and cached.get("teacher_player_id") == teacher.teacher_player
                    and cached.get("teacher_role") == teacher.teacher_role
                    and cached.get("content_sha256") == sha256(shard.read_bytes()).hexdigest()
                ):
                    try:
                        failure_path = destination / f"{stem}.failure.json"
                        failure_path.unlink()
                    except FileNotFoundError:
                        pass
                    except OSError:
                        pass
                    completed.append(cached)
                    continue
            except (OSError, UnicodeError, json.JSONDecodeError):
                cached = None

        failure_path = destination / f"{stem}.failure.json"
        if failure_path.is_file():
            try:
                failure = json.loads(failure_path.read_text(encoding="utf-8"))
                if _failure_cache_matches(
                    failure,
                    teacher,
                    input_sha256=input_sha,
                    audit_sha256=audit["sha256"],
                    exporter_fingerprint=exporter_fingerprint,
                    teacher_registry_sha256=teacher_registry_sha256,
                ):
                    failures.append(failure)
                    continue
            except (OSError, UnicodeError, json.JSONDecodeError, AttributeError):
                pass

        try:
            compressed_payload, metadata = _build_teacher_shard(
                teacher,
                raw_input,
                audit=audit,
                exporter_fingerprint=exporter_fingerprint,
                teacher_registry_sha256=teacher_registry_sha256,
                pipeline=pipeline,
            )
        except (ReplayError, UnicodeError, TypeError, ValueError) as error:
            reason = error.reason if isinstance(error, ReplayError) else "label_export_error"
            detail = error.detail if isinstance(error, ReplayError) else ""
            failure = {
                "schema_version": 1,
                "kind": "label_export_failure",
                "replay_id": teacher.replay_id,
                "replay_version": teacher.version,
                "input_sha256": input_sha,
                "version_audit_sha256": audit["sha256"],
                "exporter_fingerprint": exporter_fingerprint,
                "teacher_provenance_sha256": teacher.teacher_provenance_sha256,
                "teacher_registry_sha256": teacher_registry_sha256,
                "teacher_role": teacher.teacher_role,
                "teacher_player_id": teacher.teacher_player,
                "source_tags": teacher.source_tags,
                "reason": reason,
                "detail": detail,
                "failure_sidecar": failure_path.name,
            }
            atomic_bytes(
                failure_path,
                (json.dumps(failure, ensure_ascii=True, separators=(",", ":"), sort_keys=True) + "\n").encode("ascii"),
            )
            failures.append(failure)
            continue
        metadata["shard"] = shard.name
        atomic_bytes(shard, compressed_payload)
        atomic_bytes(
            sidecar,
            (json.dumps(metadata, ensure_ascii=True, separators=(",", ":"), sort_keys=True) + "\n").encode("ascii"),
        )
        try:
            failure_path.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            # A stale generated failure record is not part of the manifest;
            # leave the successful shard authoritative if cleanup is blocked.
            pass
        completed.append(metadata)
        continue

    completed.sort(key=lambda item: (
        item["replay_id"], item.get("teacher_player_id", -1), item.get("teacher_role", "")
    ))
    frames = sum(int(item["frames"]) for item in completed)
    role_counts: dict[str, int] = defaultdict(int)
    version_counts: dict[str, int] = defaultdict(int)
    map_epoch_counts: dict[str, int] = defaultdict(int)
    for item in completed:
        role_counts[str(item.get("teacher_role", "unknown"))] += 1
        version_counts[str(item.get("replay_version", "unknown"))] += 1
        map_epoch_counts[str(item.get("map_generation_epoch", "unknown"))] += 1
    failures.sort(key=lambda item: (
        str(item.get("replay_id", "")),
        int(item.get("teacher_player_id", -1)),
        str(item.get("teacher_role", "")),
    ))
    failure_counts: dict[str, int] = defaultdict(int)
    for failure in failures:
        failure_counts[str(failure.get("reason", "unknown"))] += 1
    manifest = {
        "schema_version": LABEL_SCHEMA_VERSION,
        "manifest_schema_version": 1,
        "version_audit_sha256": audit["sha256"],
        "exporter_fingerprint": exporter_fingerprint,
        "teacher_registry_sha256": teacher_registry_sha256,
        "contract_schema_version": CONTRACT_SCHEMA_VERSION,
        "replays": completed,
        "shards": [item["shard"] for item in completed],
        "frames": frames,
        "skipped": dict(skipped),
        "failed_replays": failures,
        "failure_counts": dict(sorted(failure_counts.items())),
        "teacher_role_counts": dict(sorted(role_counts.items())),
        "version_counts": dict(sorted(version_counts.items())),
        "map_generation_epoch_counts": dict(sorted(map_epoch_counts.items())),
    }
    encoded = json.dumps(manifest, ensure_ascii=True, separators=(",", ":"), sort_keys=True)
    atomic_bytes(destination / "manifest.json", (encoded + "\n").encode("ascii"))
    return LabelExportReport(len(teachers), frames, tuple(manifest["shards"]), skipped, sha256(encoded.encode("ascii")).hexdigest())
