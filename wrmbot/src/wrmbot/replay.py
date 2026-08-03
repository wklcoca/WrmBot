"""R0C replay selection, shadow decisions, and JS semantic verification."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
import gc
from pathlib import Path
import subprocess
from time import perf_counter_ns
from typing import Any, Iterable, Iterator, Mapping, Sequence

import jax.numpy as jnp
from generals.core import game
from generals.core.game import create_initial_state

from wrmbot.adapters import rule_input_from_observation
from wrmbot.rules import (
    CandidatePipeline,
    FixedSelector,
    PlanExecutor,
    PlanType,
    PrimitiveAction,
)


SUPPORTED_VERSIONS = frozenset((11, 13, 14, 15, 16, 18, 19))

# The compact replay format has kept these first fields stable through v19.
# Optional fields are deliberately validated by ``replay_decoder`` rather than
# silently discarded by the historical converter.
REPLAY_DECODER_SCHEMA_VERSION = 2
REPLAY_CORE_RULE_EPOCHS = {
    "legacy_alternating_v11_v14": frozenset((11, 13, 14)),
    "modern_priority_v15_v19": frozenset((15, 16, 18, 19)),
}

# The audit registry intentionally keeps replay reconstruction and current
# training eligibility separate.  The official bundle's V3 branch mapping,
# the independent resolved-order oracle, and the standard-field capability
# checks jointly authorize the modern standard epoch.  Historical effective
# dates remain separately recorded as unavailable; that limits map-era claims,
# not the core-rule training eligibility of a standard replay.
VERSION_AUDIT = {
    11: "replayable_gameplay_not_yet_audited",
    13: "replayable_gameplay_not_yet_audited",
    14: "historical_serialized_action_order",
    15: "current_teacher_format",
    16: "current_teacher_format",
    18: "current_teacher_format",
    19: "current_teacher_format",
}
AUDIT_PENDING_VERSIONS = frozenset(
    version
    for version, status in VERSION_AUDIT.items()
    if status == "replayable_gameplay_not_yet_audited"
    and version in REPLAY_CORE_RULE_EPOCHS["modern_priority_v15_v19"]
)
MODERN_TEACHER_VERSIONS = frozenset(
    version
    for version, status in VERSION_AUDIT.items()
    if status == "current_teacher_format"
)
# No historical map-fairness effective timestamps have been verified yet.
# Until the audit file contains boundaries, current-map evaluation is empty.
CURRENT_MAP_EVALUATION_EPOCHS = frozenset()
AUDIT_REQUIRED_RULES = (
    "turn_order", "general_capture", "growth", "split", "standard_1v1",
)
AUDIT_COMPATIBILITY_VALUES = frozenset({
    "unknown", "candidate_semantically_compatible",
    "confirmed_semantically_compatible", "current_baseline",
})
# Retained as the default construction version for legacy callers.
SUPPORTED_VERSION = 19
SOURCE_QUOTA = 20


class ReplayError(ValueError):
    """A replay failed a stable R0C validation rule."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


class DatasetShortfall(ReplayError):
    def __init__(self, report: SelectionReport) -> None:
        super().__init__("source_quota_shortfall")
        self.report = report


@dataclass(frozen=True, slots=True)
class ReplayRef:
    replay_id: str
    source: str
    path: Path
    rank: str
    version: int = SUPPORTED_VERSION


@dataclass(frozen=True, slots=True)
class SelectionReport:
    selected: tuple[ReplayRef, ...]
    selected_per_source: tuple[tuple[str, int], ...]
    quarantined: tuple[tuple[str, int], ...]
    duplicate_ids: int
    shortages: tuple[tuple[str, int], ...]


@dataclass(frozen=True, slots=True)
class VersionedSelectionReport:
    """A fixed, deterministic semantic-oracle sample across replay versions."""

    selected: tuple[ReplayRef, ...]
    selected_per_version: tuple[tuple[int, int], ...]
    quarantined: tuple[tuple[str, int], ...]
    duplicate_ids: int
    shortages: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class ReplayResult:
    replay_id: str
    source: str
    version: int
    turns: int
    decision_frames: int
    semantic_divergences: int
    first_divergence: str | None
    guided_hits: int
    guided_total: int
    candidate_counts: tuple[tuple[str, int], ...]
    teacher_actions: tuple[tuple[str, int], ...]
    rejection_reasons: tuple[tuple[str, int], ...]
    hidden_mountain_noops: int
    generation_ms: tuple[float, ...]
    candidates_per_frame: tuple[int, ...]
    timing_frames: tuple["FrameTiming", ...] = ()
    warmup_frames: int = 0


@dataclass(frozen=True, slots=True)
class FrameTiming:
    """Sanitized per-decision timing used only by offline replay diagnostics.

    This deliberately contains dimensions and candidate counts, but never board
    contents, ownership, armies, or another representation of hidden state.
    """

    turn: int
    player_id: int
    height: int
    width: int
    candidate_count: int
    observation_adapter_ms: float
    generator_ms: tuple[tuple[str, float], ...]
    selection_execution_ms: float
    end_to_end_ms: float
    repeated_core_ms: tuple[float, ...] = ()
    selector_ms: float = 0.0
    executor_ms: float = 0.0

    @property
    def core_generation_ms(self) -> float:
        return dict(self.generator_ms)["total"]


def eligibility_reason(replay: dict[str, Any]) -> str | None:
    if replay.get("version") not in SUPPORTED_VERSIONS:
        return "unsupported_version"
    if (
        len(replay.get("generals", ())) != 2
        or len(replay.get("usernames", ())) != 2
    ):
        return "not_two_player"
    teams = replay.get("teams")
    # Older 1v1 replays sometimes serialize two *different* team identifiers.
    # They are still a normal 1v1; only equal team identifiers represent an
    # alliance that this first-stage adapter must reject.
    if teams not in (None, [], False) and not (
        isinstance(teams, list)
        and len(teams) == 2
        and teams[0] != teams[1]
    ):
        return "teams_not_supported"
    if replay.get("afks"):
        return "afk_not_supported"
    if not isinstance(replay.get("id"), str) or not replay["id"]:
        return "missing_replay_id"
    # A compact replay with unclaimed tail fields is replayable for research,
    # but it is not safe for teacher labels or modern semantic conclusions.
    try:
        from wrmbot.replay_decoder import replay_capabilities
        capabilities = replay_capabilities(replay)
    except (ImportError, ValueError):
        capabilities = None
    if capabilities is not None:
        if capabilities.unknown_tail_nonempty or capabilities.unknown_fields:
            return "unknown_replay_fields"
        if capabilities.modifiers_present:
            return "unsupported_modifier_encoding"
        if capabilities.strongholds_present:
            return "unsupported_stronghold_encoding"
        if capabilities.tunnels_present:
            return "unsupported_tunnel_encoding"
        if capabilities.general_trades_present:
            # The event field is decoded and retained, but the clean-room
            # oracle has not yet implemented the mutual-general tie semantics.
            # Keep these replays available for offline research while refusing
            # to treat them as ordinary standard teacher games.
            return "unsupported_general_trade_encoding"
    return None


def _matching_epoch(
    entries: Any,
    started_ms: int | None,
) -> dict[str, Any] | None:
    """Return the latest half-open time interval containing a replay."""

    if started_ms is None or not isinstance(entries, list):
        return None
    matches = []
    for item in entries:
        if not isinstance(item, dict):
            continue
        start = item.get("effective_from_ms")
        end = item.get("effective_to_ms")
        if type(start) is not int:
            continue
        if start <= started_ms and (end is None or (type(end) is int and started_ms < end)):
            matches.append(item)
    if not matches:
        return None
    return max(matches, key=lambda item: int(item["effective_from_ms"]))


def _format_window_allows(
    version: int,
    started_ms: int | None,
    audit: dict[str, Any] | None,
) -> bool:
    """Check an audited format window when one has been declared."""

    if not isinstance(audit, dict):
        return True
    windows = audit.get("raw", {}).get("format_windows", [])
    if not windows:
        return True
    matches = [item for item in windows if item.get("version") == version]
    if not matches:
        return False
    if started_ms is None:
        # A format with one contiguous audited window can inherit it. Multiple
        # windows require replay metadata to avoid crossing a ruleset change.
        return len(matches) == 1
    return any(
        item["effective_from_ms"] <= started_ms
        and (
            item.get("effective_to_ms") is None
            or started_ms < item["effective_to_ms"]
        )
        for item in matches
    )


def _format_windows(
    version: int,
    audit: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    if not isinstance(audit, dict):
        return []
    windows = audit.get("raw", {}).get("format_windows", [])
    if not isinstance(windows, list):
        return []
    return [item for item in windows if isinstance(item, dict) and item.get("version") == version]


def _inherited_epoch_without_timestamp(
    version: int,
    audit: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Return an epoch that fully contains every audited window for a format.

    A replay without an API start time may inherit a ruleset only when the
    format's entire audited window is inside one confirmed epoch.  This keeps
    missing metadata usable for a genuinely single-era format while refusing
    formats that could straddle a boundary.
    """

    windows = _format_windows(version, audit)
    if not windows or not isinstance(audit, dict):
        return None
    epochs = audit.get("raw", {}).get("ruleset_epochs", [])
    if not isinstance(epochs, list):
        return None
    candidates: list[dict[str, Any]] = []
    for epoch in epochs:
        if not isinstance(epoch, dict):
            continue
        if epoch.get("semantic_compatibility") != "confirmed_semantically_compatible":
            continue
        if epoch.get("teacher_eligible") is not True:
            continue
        versions = epoch.get("teacher_versions", [])
        if not isinstance(versions, list) or version not in versions:
            continue
        start = epoch.get("effective_from_ms")
        end = epoch.get("effective_to_ms")
        if type(start) is not int or (end is not None and type(end) is not int):
            continue
        if all(
            type(window.get("effective_from_ms")) is int
            and window["effective_from_ms"] >= start
            and (
                end is None
                or (
                    type(window.get("effective_to_ms")) is int
                    and window["effective_to_ms"] <= end
                )
            )
            for window in windows
        ):
            candidates.append(epoch)
    if len(candidates) != 1:
        return None
    return candidates[0]


def teacher_eligibility_reason(
    replay: dict[str, Any],
    *,
    started_ms: int | None = None,
    audit: dict[str, Any] | None = None,
) -> str | None:
    """Return a stable exclusion reason for modern action-supervision data.

    Replay semantic support and teacher eligibility are deliberately separate:
    historical games must continue to be replayed against the JS oracle, but
    their potentially obsolete gameplay model must not influence current-game
    policy labels.  Add a version here only after a documented rule audit.
    """

    reason = eligibility_reason(replay)
    if reason is not None:
        return reason
    version = replay["version"]
    effective_started_ms = started_ms
    if effective_started_ms is None and type(replay.get("started_ms")) is int:
        effective_started_ms = replay["started_ms"]
    # v15+ eligibility is audit-driven.  The default v19 caller remains
    # backwards compatible, while v15/v16/v18 require an explicit validated
    # audit snapshot so a caller cannot silently promote an unaudited format.
    if version in MODERN_TEACHER_VERSIONS and audit is None:
        return None if version == 19 else "version_audit_pending"
    if version in MODERN_TEACHER_VERSIONS and isinstance(audit, dict):
        raw = audit.get("raw", {})
        if not _format_window_allows(version, effective_started_ms, audit):
            return "format_window_unmatched"
        quarantine = _matching_epoch(raw.get("boundary_quarantines", []), effective_started_ms)
        if quarantine is not None:
            return "ruleset_boundary_uncertain"
        epoch = _matching_epoch(raw.get("ruleset_epochs", []), effective_started_ms)
        if epoch is None and effective_started_ms is None:
            epoch = _inherited_epoch_without_timestamp(version, audit)
        evidence = raw.get("versions", {}).get(str(version), {})
        if epoch is None:
            # Once an audit declares explicit ruleset intervals, a timestamp
            # outside them cannot fall back to the format-level authorization.
            # The fallback is only for the current static, single-era audit.
            if isinstance(raw.get("ruleset_epochs"), list) and raw["ruleset_epochs"]:
                return "version_audit_pending"
            if (
                isinstance(evidence, dict)
                and evidence.get("teacher_eligible") is True
                and evidence.get("semantic_compatibility") in (
                    "confirmed_semantically_compatible", "current_baseline"
                )
            ):
                return None
            return "version_audit_pending"
        versions = epoch.get("teacher_versions", [])
        if (
            epoch.get("semantic_compatibility") == "confirmed_semantically_compatible"
            and isinstance(versions, list)
            and version in versions
            and epoch.get("teacher_eligible") is True
        ):
            return None
        if (
            isinstance(evidence, dict)
            and evidence.get("teacher_eligible") is True
            and evidence.get("semantic_compatibility") in (
                "confirmed_semantically_compatible", "current_baseline"
            )
        ):
            return None
        return "version_audit_pending"
    if version not in MODERN_TEACHER_VERSIONS:
        return "unaudited_legacy_version_not_teacher"
    return None


def _sha256_bytes(payload: bytes) -> str:
    return sha256(payload).hexdigest()


def _is_sha256(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def load_version_audit(path: str | Path) -> dict[str, Any]:
    """Load and validate the external audit snapshot used by label export.

    This is deliberately in the replay module so runtime teacher collection
    cannot accidentally bypass the standalone validator.
    """

    audit_path = Path(path)
    try:
        raw_bytes = audit_path.read_bytes()
        raw = json.loads(raw_bytes.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ReplayError("invalid_version_audit", str(audit_path)) from exc
    if raw.get("schema_version") != 2 or not isinstance(raw.get("versions"), dict):
        raise ReplayError("invalid_version_audit_schema")
    versions = raw["versions"]
    try:
        if {int(key) for key in versions} != set(VERSION_AUDIT):
            raise ReplayError("version_audit_must_cover_registry")
    except (TypeError, ValueError) as exc:
        raise ReplayError("version_audit_must_cover_registry") from exc
    teacher_versions: list[int] = []
    audited_versions: list[int] = []
    for text_version, evidence in versions.items():
        version = int(text_version)
        if not isinstance(evidence, dict):
            raise ReplayError("invalid_version_evidence", text_version)
        if evidence.get("status") != VERSION_AUDIT[version]:
            raise ReplayError("version_audit_status_mismatch", text_version)
        compatibility = evidence.get("semantic_compatibility", "unknown")
        if compatibility not in AUDIT_COMPATIBILITY_VALUES:
            raise ReplayError("invalid_semantic_compatibility", text_version)
        for field in ("ruleset_epoch", "map_generation_epoch"):
            value = evidence.get(field)
            if value is not None and (not isinstance(value, str) or not value):
                raise ReplayError(f"invalid_{field}", text_version)
        source_ids = evidence.get("source_ids", [])
        if not isinstance(source_ids, list) or any(not isinstance(item, str) or not item for item in source_ids):
            raise ReplayError("invalid_official_sources", text_version)
        for item in source_ids:
            if item not in raw.get("sources", {}):
                raise ReplayError("missing_official_source", item)
        rules = evidence.get("rules")
        if rules is not None:
            if not isinstance(rules, dict) or set(rules) != set(AUDIT_REQUIRED_RULES):
                raise ReplayError("incomplete_version_rule_evidence", text_version)
            if any(value not in ("same", "changed", "unknown") for value in rules.values()):
                raise ReplayError("invalid_rule_audit_value", text_version)
            audited_versions.append(version)
        if evidence.get("teacher_eligible") is True:
            if version not in MODERN_TEACHER_VERSIONS:
                raise ReplayError("teacher_eligibility_registry_mismatch", text_version)
            if compatibility not in ("confirmed_semantically_compatible", "current_baseline"):
                raise ReplayError("teacher_requires_confirmed_compatibility", text_version)
            teacher_versions.append(version)
    sources = raw.get("sources")
    if not isinstance(sources, dict) or not sources:
        raise ReplayError("invalid_official_sources")
    for source_id, item in sources.items():
        if not isinstance(source_id, str) or not source_id or not isinstance(item, dict):
            raise ReplayError("invalid_official_source", str(source_id))
        for key in ("url", "published", "excerpt", "sha256", "asset_sha256"):
            if not isinstance(item.get(key), str) or not item[key]:
                raise ReplayError("invalid_official_source", str(source_id))
        if not _is_sha256(item["sha256"]):
            raise ReplayError("official_source_hash_mismatch", str(source_id))
        if _sha256_bytes(item["excerpt"].encode("utf-8")) != item["sha256"]:
            raise ReplayError("official_source_hash_mismatch", str(source_id))
        if not _is_sha256(item["asset_sha256"]):
            raise ReplayError("invalid_official_asset_hash", str(source_id))
    snapshot = raw.get("snapshot")
    if not isinstance(snapshot, dict):
        raise ReplayError("missing_version_audit_snapshot")
    for key in ("page_url", "client_version", "retrieved_at", "asset_url", "asset_sha256"):
        if not isinstance(snapshot.get(key), str) or not snapshot[key]:
            raise ReplayError("invalid_version_audit_snapshot", key)
    if not _is_sha256(snapshot["asset_sha256"]):
        raise ReplayError("invalid_version_audit_snapshot", "asset_sha256")
    historical_status = snapshot.get("historical_boundaries_status")
    if historical_status is not None:
        if historical_status not in {
            "pending_primary_history",
            "pending_primary_boundary_mapping",
            "confirmed_primary_history",
        }:
            raise ReplayError("invalid_historical_boundaries_status")
        evidence_file = snapshot.get("historical_evidence_file")
        evidence_sha = snapshot.get("historical_evidence_sha256")
        if (
            not isinstance(evidence_file, str)
            or not evidence_file
            or Path(evidence_file).name != evidence_file
        ):
            raise ReplayError("missing_historical_evidence_file")
        if not _is_sha256(evidence_sha):
            raise ReplayError("invalid_historical_evidence_sha256")
        evidence_status = snapshot.get("historical_evidence_status")
        if not isinstance(evidence_status, dict):
            raise ReplayError("missing_historical_evidence_status")
        for key in (
            "primary_text_available",
            "official_dates_available",
            "replay_format_mapping_available",
        ):
            if type(evidence_status.get(key)) is not bool:
                raise ReplayError("invalid_historical_evidence_status", key)
        if historical_status == "pending_primary_boundary_mapping" and (
            evidence_status["official_dates_available"]
            or evidence_status["replay_format_mapping_available"]
        ):
            raise ReplayError("historical_status_evidence_mismatch")
        evidence_path = audit_path.parent / evidence_file
        try:
            evidence_bytes = evidence_path.read_bytes()
            evidence_raw = json.loads(evidence_bytes.decode("utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ReplayError("missing_historical_evidence_file", str(evidence_path)) from exc
        if _sha256_bytes(evidence_bytes) != evidence_sha:
            raise ReplayError("historical_evidence_hash_mismatch", evidence_file)
        if not isinstance(evidence_raw, dict) or evidence_raw.get("schema_version") not in (1, 2):
            raise ReplayError("invalid_historical_evidence", evidence_file)
        evidence_asset = evidence_raw.get("client_asset")
        if not isinstance(evidence_asset, dict) or evidence_asset.get("asset_sha256") != snapshot["asset_sha256"]:
            raise ReplayError("historical_evidence_asset_mismatch", evidence_file)
        evidence_history = evidence_raw.get("history_status")
        if not isinstance(evidence_history, dict) or any(
            type(evidence_history.get(key)) is not bool
            for key in (
                "primary_text_available",
                "official_dates_available",
                "replay_format_mapping_available",
            )
        ):
            raise ReplayError("invalid_historical_evidence", evidence_file)
        if any(
            evidence_history[key] != evidence_status[key]
            for key in (
                "primary_text_available",
                "official_dates_available",
                "replay_format_mapping_available",
            )
        ):
            raise ReplayError("historical_evidence_status_mismatch", evidence_file)
        announcements = evidence_raw.get("announcements")
        if not isinstance(announcements, list) or not announcements:
            raise ReplayError("invalid_historical_evidence", evidence_file)
        for announcement in announcements:
            if not isinstance(announcement, dict):
                raise ReplayError("invalid_historical_announcement", evidence_file)
            for key in (
                "id",
                "announcement_version",
                "source_url",
                "date_status",
                "excerpt",
                "excerpt_sha256",
                "replay_format_mapping",
            ):
                if not isinstance(announcement.get(key), str) or not announcement[key]:
                    raise ReplayError("invalid_historical_announcement", evidence_file)
            if not _is_sha256(announcement["excerpt_sha256"]):
                raise ReplayError("invalid_historical_announcement", evidence_file)
            if _sha256_bytes(announcement["excerpt"].encode("utf-8")) != announcement["excerpt_sha256"]:
                raise ReplayError("historical_excerpt_hash_mismatch", announcement["id"])
            rules = announcement.get("rules")
            if not isinstance(rules, dict) or set(rules) != set(AUDIT_REQUIRED_RULES):
                raise ReplayError("invalid_historical_announcement", announcement["id"])
            if any(value not in ("same", "changed", "unknown") for value in rules.values()):
                raise ReplayError("invalid_historical_announcement", announcement["id"])
        format_boundaries = evidence_raw.get("replay_format_boundaries")
        if not isinstance(format_boundaries, list) or not format_boundaries:
            raise ReplayError("invalid_historical_evidence", evidence_file)
        if evidence_raw.get("schema_version") == 2:
            serialization = evidence_raw.get("serialization_epoch")
            ruleset = evidence_raw.get("ruleset_epoch")
            map_epoch = evidence_raw.get("map_generation_epoch")
            if not isinstance(serialization, dict) or not isinstance(ruleset, dict) or not isinstance(map_epoch, dict):
                raise ReplayError("invalid_historical_epoch_evidence", evidence_file)
            for key in ("legacy_formats", "v3_priority_formats"):
                values = serialization.get(key)
                if not isinstance(values, list) or any(
                    type(version) is not int or version not in SUPPORTED_VERSIONS
                    for version in values
                ):
                    raise ReplayError("invalid_serialization_epoch", evidence_file)
            if ruleset.get("status") not in {"candidate_not_teacher_authorized", "confirmed"}:
                raise ReplayError("invalid_ruleset_epoch_evidence", evidence_file)
            if map_epoch.get("status") not in {"separate_from_ruleset", "confirmed"}:
                raise ReplayError("invalid_map_generation_epoch_evidence", evidence_file)
    boundaries = raw.get("map_generation_boundaries", [])
    if not isinstance(boundaries, list):
        raise ReplayError("invalid_map_generation_boundaries")
    for item in boundaries:
        if not isinstance(item, dict) or not isinstance(item.get("epoch"), str):
            raise ReplayError("invalid_map_generation_boundary")
        if item.get("effective_from_ms") is not None and type(item["effective_from_ms"]) is not int:
            raise ReplayError("invalid_map_generation_boundary")
        if item.get("effective_to_ms") is not None and type(item["effective_to_ms"]) is not int:
            raise ReplayError("invalid_map_generation_boundary")
        if (
            item.get("effective_from_ms") is not None
            and item.get("effective_to_ms") is not None
            and item["effective_to_ms"] <= item["effective_from_ms"]
        ):
            raise ReplayError("invalid_map_generation_boundary")
    format_boundaries = raw.get("replay_format_boundaries", [])
    if not isinstance(format_boundaries, list):
        raise ReplayError("invalid_replay_format_boundaries")
    for item in format_boundaries:
        if not isinstance(item, dict):
            raise ReplayError("invalid_replay_format_boundary")
        if (
            type(item.get("from_format")) is not int
            or type(item.get("to_format")) is not int
            or item["from_format"] not in SUPPORTED_VERSIONS
            or item["to_format"] not in SUPPORTED_VERSIONS
            or item["from_format"] >= item["to_format"]
        ):
            raise ReplayError("invalid_replay_format_boundary")
        if item.get("status") not in {"unmapped", "mapped"}:
            raise ReplayError("invalid_replay_format_boundary")
        if not isinstance(item.get("reason", ""), str):
            raise ReplayError("invalid_replay_format_boundary")
    for field in ("format_windows", "ruleset_epochs", "boundary_quarantines"):
        entries = raw.get(field, [])
        if not isinstance(entries, list):
            raise ReplayError(f"invalid_{field}")
        for item in entries:
            if not isinstance(item, dict) or not isinstance(item.get("epoch", item.get("version")), (str, int)):
                raise ReplayError(f"invalid_{field}")
            start = item.get("effective_from_ms")
            end = item.get("effective_to_ms")
            if type(start) is not int or (end is not None and type(end) is not int):
                raise ReplayError(f"invalid_{field}")
            if end is not None and end <= start:
                raise ReplayError(f"invalid_{field}")
            if field == "ruleset_epochs":
                if item.get("semantic_compatibility") not in (
                    "confirmed_semantically_compatible", "unknown", "changed"
                ):
                    raise ReplayError("invalid_ruleset_epochs")
            if field == "format_windows":
                version = item.get("version")
                if type(version) is not int or version not in SUPPORTED_VERSIONS:
                    raise ReplayError("invalid_format_windows")
            if field == "boundary_quarantines":
                if not isinstance(item.get("reason"), str) or not item["reason"]:
                    raise ReplayError("invalid_boundary_quarantines")
                if type(item.get("teacher_eligible", False)) is not bool:
                    raise ReplayError("invalid_ruleset_epochs")
                versions = item.get("teacher_versions", [])
                if not isinstance(versions, list) or any(
                    type(version) is not int or version not in SUPPORTED_VERSIONS
                    for version in versions
                ):
                    raise ReplayError("invalid_ruleset_epochs")
    return {
        "raw": raw,
        "sha256": _sha256_bytes(raw_bytes),
        "teacher_versions": tuple(sorted(teacher_versions)),
        "audited_versions": tuple(sorted(audited_versions)),
    }


def replay_version_epochs(
    version: int,
    *,
    started_ms: int | None = None,
    audit: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Return ruleset/map epochs from audited evidence and replay time."""

    if version not in SUPPORTED_VERSIONS:
        raise ReplayError("unsupported_version", str(version))
    if version <= 14:
        ruleset = "historical"
    elif version in AUDIT_PENDING_VERSIONS:
        ruleset = "candidate-modern-standard-1v1"
    else:
        ruleset = "modern-standard-1v1-v3"
    if audit is None:
        return ruleset, "unknown_map_epoch"
    evidence = audit["raw"]["versions"].get(str(version), {})
    effective_started_ms = started_ms
    ruleset_epoch_entry = _matching_epoch(
        audit["raw"].get("ruleset_epochs", []), effective_started_ms
    )
    if (
        version > 14
        and isinstance(evidence, dict)
        and isinstance(evidence.get("ruleset_epoch"), str)
        and evidence["ruleset_epoch"] not in {"", "unassigned"}
    ):
        ruleset = evidence["ruleset_epoch"]
    if ruleset_epoch_entry is None and effective_started_ms is None:
        ruleset_epoch_entry = _inherited_epoch_without_timestamp(version, audit)
    if ruleset_epoch_entry is not None and isinstance(ruleset_epoch_entry.get("epoch"), str):
        ruleset = ruleset_epoch_entry["epoch"]
    if effective_started_ms is None:
        return ruleset, "unknown_map_epoch"
    matches = [
        item for item in audit["raw"].get("map_generation_boundaries", [])
        if item.get("effective_from_ms") is not None
        and int(item["effective_from_ms"]) <= effective_started_ms
        and (item.get("effective_to_ms") is None or effective_started_ms < int(item["effective_to_ms"]))
    ]
    if not matches:
        return ruleset, "unknown_map_epoch"
    matches.sort(key=lambda item: int(item["effective_from_ms"]))
    return ruleset, str(matches[-1]["epoch"])


def select_replays(
    decoded_root: str | Path,
    *,
    meta_root: str | Path | None = None,
    quota: int = SOURCE_QUOTA,
    strict: bool = True,
) -> SelectionReport:
    root = Path(decoded_root)
    if not root.is_dir():
        raise ValueError("decoded_root must be an existing directory")
    metadata = Path(meta_root) if meta_root is not None else root.parent / "meta"
    if not metadata.is_dir():
        raise ValueError("meta_root must be an existing directory")
    selected: list[ReplayRef] = []
    selected_counts: dict[str, int] = {}
    quarantined: Counter[str] = Counter()
    seen: set[str] = set()
    duplicate_ids = 0
    shortages: list[tuple[str, int]] = []

    queue_paths = sorted(metadata.glob("queue_*.json"))
    if not queue_paths:
        raise ValueError("meta_root contains no source queues")
    for queue_path in queue_paths:
        source_name = queue_path.stem.removeprefix("queue_")
        source = root / source_name
        if not source.is_dir():
            quarantined["missing_source_directory"] += 1
            selected_counts[source_name] = 0
            shortages.append((source_name, quota))
            continue
        eligible: list[ReplayRef] = []
        try:
            queue = json.loads(queue_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            quarantined["invalid_source_queue"] += 1
            selected_counts[source.name] = 0
            shortages.append((source.name, quota))
            continue
        if not isinstance(queue, list):
            quarantined["invalid_source_queue"] += 1
            selected_counts[source.name] = 0
            shortages.append((source.name, quota))
            continue
        queue_ids: set[str] = set()
        for item in queue:
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("id"), str)
                or not item["id"]
            ):
                quarantined["invalid_queue_entry"] += 1
                continue
            replay_id = item["id"]
            if replay_id in queue_ids:
                quarantined["duplicate_queue_id"] += 1
                continue
            queue_ids.add(replay_id)
            if item.get("done") is not True:
                quarantined["queue_not_done"] += 1
                continue
            path = source / f"{replay_id}.gioreplay"
            if not path.is_file():
                quarantined["missing_decoded_file"] += 1
                continue
            try:
                replay = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError):
                quarantined["decode_error"] += 1
                continue
            if replay.get("id") != replay_id:
                quarantined["replay_id_mismatch"] += 1
                continue
            reason = eligibility_reason(replay)
            if reason is not None:
                quarantined[reason] += 1
                continue
            replay_id = replay["id"]
            eligible.append(
                ReplayRef(
                    replay_id,
                    source.name,
                    path,
                    sha256(replay_id.encode("utf-8")).hexdigest(),
                    replay["version"],
                )
            )
        eligible.sort(key=lambda item: (item.rank, item.replay_id, item.path.name))
        count = 0
        for ref in eligible:
            if ref.replay_id in seen:
                duplicate_ids += 1
                continue
            selected.append(ref)
            seen.add(ref.replay_id)
            count += 1
            if count == quota:
                break
        selected_counts[source.name] = count
        if count < quota:
            shortages.append((source.name, quota - count))

    report = SelectionReport(
        tuple(selected),
        tuple(sorted(selected_counts.items())),
        tuple(sorted(quarantined.items())),
        duplicate_ids,
        tuple(shortages),
    )
    if strict and shortages:
        raise DatasetShortfall(report)
    return report


def select_versioned_replays(
    decoded_root: str | Path,
    *,
    meta_root: str | Path | None = None,
    quota: int = SOURCE_QUOTA,
    versions: Iterable[int] = SUPPORTED_VERSIONS,
    strict: bool = True,
) -> VersionedSelectionReport:
    """Choose a stable quota per replay version from the source queues.

    Unlike :func:`select_replays`, this treats the five source queues as one
    pool.  It is the fixed semantic set used to validate that each replay
    version has the same JAX/``Game.js`` state trace, while still refusing
    unqueued files and recording every exclusion deterministically.
    """

    if type(quota) is not int or quota <= 0:
        raise ValueError("quota must be a positive int")
    requested = tuple(sorted(set(versions)))
    if not requested or any(version not in SUPPORTED_VERSIONS for version in requested):
        raise ValueError("versions must be a non-empty subset of SUPPORTED_VERSIONS")
    root = Path(decoded_root)
    if not root.is_dir():
        raise ValueError("decoded_root must be an existing directory")
    metadata = Path(meta_root) if meta_root is not None else root.parent / "meta"
    if not metadata.is_dir():
        raise ValueError("meta_root must be an existing directory")

    quarantined: Counter[str] = Counter()
    candidates: list[ReplayRef] = []
    for queue_path in sorted(metadata.glob("queue_*.json")):
        source_name = queue_path.stem.removeprefix("queue_")
        try:
            queue = json.loads(queue_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            quarantined["invalid_source_queue"] += 1
            continue
        if not isinstance(queue, list):
            quarantined["invalid_source_queue"] += 1
            continue
        queue_ids: set[str] = set()
        for item in queue:
            if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item["id"]:
                quarantined["invalid_queue_entry"] += 1
                continue
            replay_id = item["id"]
            if replay_id in queue_ids:
                quarantined["duplicate_queue_id"] += 1
                continue
            queue_ids.add(replay_id)
            if item.get("done") is not True:
                quarantined["queue_not_done"] += 1
                continue
            path = root / source_name / f"{replay_id}.gioreplay"
            if not path.is_file():
                quarantined["missing_decoded_file"] += 1
                continue
            try:
                replay = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError):
                quarantined["decode_error"] += 1
                continue
            if replay.get("id") != replay_id:
                quarantined["replay_id_mismatch"] += 1
                continue
            reason = eligibility_reason(replay)
            if reason is not None:
                quarantined[reason] += 1
                continue
            version = replay["version"]
            if version not in requested:
                continue
            candidates.append(
                ReplayRef(
                    replay_id,
                    source_name,
                    path,
                    sha256(replay_id.encode("utf-8")).hexdigest(),
                    version,
                )
            )

    selected: list[ReplayRef] = []
    selected_counts = {version: 0 for version in requested}
    seen: set[str] = set()
    duplicate_ids = 0
    for ref in sorted(candidates, key=lambda item: (item.version, item.rank, item.replay_id, item.source)):
        if selected_counts[ref.version] >= quota:
            continue
        if ref.replay_id in seen:
            duplicate_ids += 1
            continue
        seen.add(ref.replay_id)
        selected.append(ref)
        selected_counts[ref.version] += 1
    selected.sort(key=lambda item: (item.version, item.rank, item.replay_id, item.source))
    shortages = tuple(
        (version, quota - selected_counts[version])
        for version in requested
        if selected_counts[version] < quota
    )
    report = VersionedSelectionReport(
        tuple(selected),
        tuple(sorted(selected_counts.items())),
        tuple(sorted(quarantined.items())),
        duplicate_ids,
        shortages,
    )
    if strict and shortages:
        raise DatasetShortfall(report)  # type: ignore[arg-type]
    return report


def replay_action(
    move: dict[str, Any],
    width: int,
    height: int,
) -> PrimitiveAction:
    player = move.get("index")
    start = move.get("start")
    end = move.get("end")
    if player not in (0, 1):
        raise ReplayError("invalid_player_index", str(player))
    if (
        type(start) is not int
        or type(end) is not int
        or not 0 <= start < width * height
        or not 0 <= end < width * height
    ):
        raise ReplayError("invalid_tile_index")
    source = divmod(start, width)
    destination = divmod(end, width)
    delta = (
        destination[0] - source[0],
        destination[1] - source[1],
    )
    directions = {
        (-1, 0): 0,
        (1, 0): 1,
        (0, -1): 2,
        (0, 1): 3,
    }
    if delta not in directions:
        raise ReplayError("non_adjacent_move", f"{start}->{end}")
    return PrimitiveAction.from_vector(
        [0, source[0], source[1], directions[delta], int(bool(move["is50"]))]
    )


def validate_replay_capabilities(replay: dict[str, Any]) -> dict[str, Any]:
    """Return strict decoder capabilities without introducing a hard dependency.

    The decoder lives in its own module so callers that only need the core
    action protocol do not import dataset tooling.  Keeping this tiny bridge in
    ``replay`` gives existing callers a stable public entry point.
    """

    from wrmbot.replay_decoder import replay_capabilities, validate_replay_document

    checked = validate_replay_document(replay)
    return replay_capabilities(checked).as_dict()


def initial_state(replay: dict[str, Any]) -> Any:
    width = replay["mapWidth"]
    height = replay["mapHeight"]
    if (
        type(width) is not int
        or type(height) is not int
        or width <= 0
        or height <= 0
    ):
        raise ReplayError("invalid_map_dimensions")
    grid = [[0 for _ in range(width)] for _ in range(height)]
    for index in replay["mountains"]:
        row, col = divmod(index, width)
        grid[row][col] = -2
    for index, armies in zip(
        replay["cities"], replay["cityArmies"], strict=True
    ):
        row, col = divmod(index, width)
        grid[row][col] = armies
    for player, index in enumerate(replay["generals"]):
        row, col = divmod(index, width)
        grid[row][col] = player + 1
    return create_initial_state(jnp.asarray(grid, dtype=jnp.int32))


def moves_by_turn(
    replay: dict[str, Any],
) -> dict[int, dict[int, PrimitiveAction]]:
    result: dict[int, dict[int, PrimitiveAction]] = defaultdict(dict)
    width, height = replay["mapWidth"], replay["mapHeight"]
    for move in replay["moves"]:
        turn = move.get("turn")
        player = move.get("index")
        if type(turn) is not int or turn < 0:
            raise ReplayError("invalid_turn", str(turn))
        if player in result[turn]:
            raise ReplayError("multiple_actions_same_turn", f"{turn}:{player}")
        result[turn][player] = replay_action(move, width, height)
    return dict(result)


def move_order_by_turn(replay: dict[str, Any]) -> dict[int, tuple[int, ...]]:
    """Return serialized order for the moves present at each turn.

    This function intentionally does *not* claim that file order is execution
    order.  Consumers that reconstruct state must pass this result through
    :func:`resolve_move_order` first.
    """

    order: dict[int, list[int]] = defaultdict(list)
    for move in replay["moves"]:
        turn = move.get("turn")
        player = move.get("index")
        if type(turn) is not int or turn < 0:
            raise ReplayError("invalid_turn", str(turn))
        if player not in (0, 1):
            raise ReplayError("invalid_player_index", str(player))
        if player in order[turn]:
            raise ReplayError("multiple_actions_same_turn", f"{turn}:{player}")
        order[turn].append(player)
    return {turn: tuple(players) for turn, players in order.items()}


def serialized_order_by_turn(replay: dict[str, Any]) -> dict[int, tuple[int, ...]]:
    """Explicit alias used at provenance and oracle boundaries."""

    return move_order_by_turn(replay)


def resolved_order_by_turn(
    replay: dict[str, Any],
    states: Mapping[int, Any],
    actions_by_turn: Mapping[int, Sequence[PrimitiveAction]] | None = None,
) -> dict[int, tuple[int, ...]]:
    """Resolve every recorded two-player tick from pre-tick observations."""

    serialized = serialized_order_by_turn(replay)
    moves = moves_by_turn(replay)
    resolved: dict[int, tuple[int, ...]] = {}
    for turn, state in states.items():
        by_player = moves.get(turn, {})
        actions = tuple(
            (actions_by_turn or {}).get(turn, ())
            or tuple(by_player.get(player, PrimitiveAction.pass_turn()) for player in (0, 1))
        )
        if len(actions) != 2:
            raise ReplayError("two_player_order_required", str(turn))
        resolved[turn] = resolve_move_order(
            state,
            actions,
            version=int(replay["version"]),
            turn=turn,
            serialized_order=serialized.get(turn, ()),
        )
    return resolved


def _legacy_order(turn: int, serialized_order: tuple[int, ...] = ()) -> tuple[int, ...]:
    """Return the old two-player alternating priority.

    The serialized order is only used to append unusual/missing players.  For
    a normal 1v1 this is the parity rule implemented by the pre-V3 client.
    """

    first = 0 if int(turn) % 2 == 0 else 1
    order = [first, 1 - first]
    order.extend(player for player in serialized_order if player not in order)
    return tuple(order)


def _priority_flags(state: Any, player: int, action: PrimitiveAction,
                    other: PrimitiveAction) -> dict[str, Any]:
    if action.is_pass or action.destination is None:
        return {"chase": False, "defense": False, "general_attack": False, "source_armies": 0}
    target = action.destination
    height, width = state.armies.shape
    if not (0 <= target[0] < int(height) and 0 <= target[1] < int(width)):
        return {"chase": False, "defense": False, "general_attack": False, "source_armies": 0}
    other_source = None if other.is_pass else (other.row, other.col)
    opponent = 1 - player
    return {
        "chase": other_source == target,
        "defense": bool(state.ownership[player, target[0], target[1]]),
        "general_attack": bool(
            state.generals[target[0], target[1]]
            and state.ownership[opponent, target[0], target[1]]
        ),
        "source_armies": int(state.armies[action.row, action.col]),
    }


def resolve_move_order(
    state: Any,
    actions: Sequence[PrimitiveAction],
    *,
    version: int,
    turn: int | None = None,
    serialized_order: tuple[int, ...] = (),
) -> tuple[int, ...]:
    """Resolve a replay tick's execution order from its pre-tick state.

    ``serialized_order`` is retained as evidence and as the final fallback;
    it is never treated as the modern V3 priority by itself.  V11--V14 use the
    historical alternating order.  V15+ use chase, friendly defence, normal
    moves by source-army descending, and general attacks last.  Mutual general
    attacks are a tie and fall back to the old parity order until the replay's
    explicit general-trade event is available to a higher-level adapter.
    """

    if len(actions) != 2:
        raise ReplayError("two_player_order_required")
    actual_turn = int(state.time) if turn is None else int(turn)
    fallback = _legacy_order(actual_turn, serialized_order)
    if version not in SUPPORTED_VERSIONS:
        raise ReplayError("unsupported_version", str(version))
    if version <= 14:
        return fallback
    flags = [
        _priority_flags(state, player, actions[player], actions[1 - player])
        for player in (0, 1)
    ]
    if flags[0]["general_attack"] and flags[1]["general_attack"]:
        return fallback
    fallback_rank = {player: index for index, player in enumerate(fallback)}

    def key(player: int) -> tuple[int, int, int]:
        item = flags[player]
        phase = (
            0 if item["chase"] else
            1 if item["defense"] else
            3 if item["general_attack"] else 2
        )
        return (phase, -int(item["source_armies"]), fallback_rank.get(player, player))

    return tuple(sorted((0, 1), key=key))


def _step_replay(
    state: Any,
    actions: list[PrimitiveAction],
    *,
    version: int,
    move_order: tuple[int, ...] = (),
    serialized_order: tuple[int, ...] | None = None,
) -> Any:
    """Apply one replay tick without changing the upstream simulator.

    The independent replay oracle feeds each recorded move to
    ``Game.handleAttack`` in the version-resolved order before calling
    ``update``.  The serialized order remains provenance evidence only; the
    V3 resolver is used for v15+ and legacy parity for v11-v14.  The shared
    path then applies the matching clock, production, and terminal
    normalization.
    """

    action_batch = jnp.asarray(
        [action.as_vector() for action in actions], dtype=jnp.int32
    )
    prior = state
    # ``move_order`` is the legacy resolved-order argument retained for old
    # callers.  New replay and label paths pass ``serialized_order`` and let
    # the versioned resolver determine the actual execution order.
    order = (
        resolve_move_order(
            state,
            actions,
            version=version,
            serialized_order=serialized_order or (),
        )
        if serialized_order is not None
        else move_order
    )
    order = order + tuple(player for player in (0, 1) if player not in order)
    for player in order:
        before_action = state
        state = game.execute_action(state, player, action_batch[player])
        state = _resolve_serialized_terminal(before_action, state)
    if int(prior.winner) < 0:
        state = state._replace(time=state.time + 1)
    return game.global_update(state)


def _resolve_serialized_terminal(prior_state: Any, state: Any) -> Any:
    """Apply Game.js's immediate general-capture transfer after one action.

    ``Game.handleAttack`` transfers and halves the defeated player's land
    before the next serialized replay action is handled.  Deferring this until
    the end of a JAX tick incorrectly permits a same-tick counter-capture.
    """

    if int(prior_state.winner) >= 0 or int(state.winner) < 0:
        return state
    winner = int(state.winner)
    loser = 1 - winner
    loser_cells = prior_state.ownership[loser]
    general_row, general_col = prior_state.general_positions[loser]
    loser_cells = loser_cells.at[general_row, general_col].set(False)
    # JavaScript Math.round(army * 0.5), with non-negative integer armies.
    armies = jnp.where(loser_cells, (state.armies + 1) // 2, state.armies)
    transferred = state._replace(armies=armies)
    return game._transfer_loser_cells_to_winner(transferred)


def oracle_snapshots(
    replay_path: str | Path,
    *,
    node_executable: str | Path,
    oracle_script: str | Path,
    game_js: str | Path,
) -> Iterator[dict[str, Any]]:
    process = subprocess.Popen(
        [
            str(node_executable),
            str(oracle_script),
            str(game_js),
            str(replay_path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    assert process.stdout is not None
    for line in process.stdout:
        try:
            yield json.loads(line)
        except json.JSONDecodeError as exc:
            process.kill()
            raise ReplayError("oracle_invalid_json", str(exc)) from exc
    stderr = process.stderr.read() if process.stderr is not None else ""
    return_code = process.wait()
    if return_code != 0:
        raise ReplayError("oracle_failed", stderr.strip())


def run_replay(
    ref: ReplayRef,
    *,
    node_executable: str | Path,
    oracle_script: str | Path,
    game_js: str | Path,
    warmup_frames: int = 32,
    slow_frame_ms: float = 100.0,
    slow_frame_repeats: int = 5,
) -> ReplayResult:
    """Shadow one replay and collect bounded, sanitized timing diagnostics.

    ``warmup_frames`` are measured but omitted from the warmed performance
    summary.  A slow frame is re-run against the same immutable observation to
    distinguish repeatable generator work from a one-off scheduling or GC
    interruption.  The repeat values remain diagnostic data, not ranking data.
    """
    if type(warmup_frames) is not int or warmup_frames < 0:
        raise ValueError("warmup_frames must be a non-negative integer")
    if slow_frame_ms <= 0.0 or slow_frame_repeats < 0:
        raise ValueError("slow frame configuration must be positive")
    replay = json.loads(ref.path.read_text(encoding="utf-8"))
    reason = eligibility_reason(replay)
    if reason is not None:
        raise ReplayError(reason)
    state = initial_state(replay)
    moves = moves_by_turn(replay)
    move_orders = move_order_by_turn(replay)
    pipeline = CandidatePipeline()
    selector = FixedSelector()
    executor = PlanExecutor()
    candidate_counts: Counter[str] = Counter()
    teacher_actions: Counter[str] = Counter()
    rejection_reasons: Counter[str] = Counter()
    guided_hits = guided_total = 0
    decision_frames = 0
    hidden_mountain_noops = 0
    latencies: list[float] = []
    candidates_per_frame: list[int] = []
    timing_frames: list[FrameTiming] = []
    semantic_divergences = 0
    first_divergence: str | None = None

    for snapshot in oracle_snapshots(
        ref.path,
        node_executable=node_executable,
        oracle_script=oracle_script,
        game_js=game_js,
    ):
        replay_turn = int(state.time)
        actions: list[PrimitiveAction] = []
        hidden_mountain_attempts = 0
        for player in (0, 1):
            end_to_end_start = perf_counter_ns()
            observation = game.get_observation(state, player)
            after_observation = perf_counter_ns()
            rule_state = rule_input_from_observation(observation, player)
            after_adapter = perf_counter_ns()
            generated = pipeline.evaluate_timed(rule_state)
            output = generated.output
            after_generation = perf_counter_ns()
            selector_start = perf_counter_ns()
            # Measure the deterministic selector separately.  Execution still
            # performs its own selection/retry loop and remains authoritative.
            selector.select(rule_state, output.candidates)
            selector_elapsed = (perf_counter_ns() - selector_start) / 1_000_000
            executor_start = perf_counter_ns()
            shadow = executor.execute(rule_state, output.candidates, selector)
            after_execution = perf_counter_ns()
            rejection_reasons.update(
                reason for _, reason in shadow.rejected
            )
            generation = dict(generated.generator_ms)
            core_ms = generation["total"]
            repeated: tuple[float, ...] = ()
            if core_ms >= slow_frame_ms:
                # A slow-frame diagnosis is intentionally isolated from the
                # real batch summary.  Disable cyclic GC while repeating the
                # same immutable observation so the result distinguishes a
                # stable generator hotspot from allocation/scheduling noise.
                was_enabled = gc.isenabled()
                gc.disable()
                try:
                    repeated = tuple(
                        dict(pipeline.evaluate_timed(rule_state).generator_ms)["total"]
                        for _ in range(slow_frame_repeats)
                    )
                finally:
                    if was_enabled:
                        gc.enable()
            timing_frames.append(
                FrameTiming(
                    turn=replay_turn,
                    player_id=player,
                    height=rule_state.height,
                    width=rule_state.width,
                    candidate_count=len(output.candidates),
                    observation_adapter_ms=(after_adapter - after_observation) / 1_000_000,
                    generator_ms=generated.generator_ms,
                    selection_execution_ms=(after_execution - after_generation) / 1_000_000,
                    end_to_end_ms=(after_execution - end_to_end_start) / 1_000_000,
                    repeated_core_ms=repeated,
                    selector_ms=selector_elapsed,
                    executor_ms=(after_execution - executor_start) / 1_000_000,
                )
            )
            latencies.append(core_ms)
            candidate_counts.update(
                plan.plan_type.value for plan in output.candidates
            )
            candidates_per_frame.append(len(output.candidates))
            teacher = moves.get(replay_turn, {}).get(
                player, PrimitiveAction.pass_turn()
            )
            if (
                not teacher.is_pass
                and teacher.destination is not None
                and rule_state.board[teacher.destination[0]][
                    teacher.destination[1]
                ].terrain.value == "unknown_structure"
                and bool(state.mountains[teacher.destination])
            ):
                hidden_mountain_attempts += 1
            teacher_actions[
                "pass" if teacher.is_pass else "split" if teacher.split else "full"
            ] += 1
            if not teacher.is_pass:
                guided_total += 1
                if any(
                    plan.plan_type not in (PlanType.FREE_ACTION, PlanType.PASS)
                    and plan.first_action == teacher
                    for plan in output.candidates
                ):
                    guided_hits += 1
            actions.append(teacher)
            decision_frames += 1

        state = _step_replay(
            state,
            actions,
            version=replay["version"],
            serialized_order=move_orders.get(replay_turn, ()),
        )
        info = game.get_info(state)
        hidden_mountain_noops += hidden_mountain_attempts
        divergence = _compare_snapshot(state, info, snapshot)
        if divergence is not None:
            semantic_divergences += 1
            if first_divergence is None:
                first_divergence = divergence

    return ReplayResult(
        ref.replay_id,
        ref.source,
        replay["version"],
        int(state.time),
        decision_frames,
        semantic_divergences,
        first_divergence,
        guided_hits,
        guided_total,
        tuple(sorted(candidate_counts.items())),
        tuple(sorted(teacher_actions.items())),
        tuple(sorted(rejection_reasons.items())),
        hidden_mountain_noops,
        tuple(latencies),
        tuple(candidates_per_frame),
        tuple(timing_frames),
        warmup_frames,
    )


def summarize_replays(results: Iterable[ReplayResult]) -> dict[str, Any]:
    items = tuple(results)
    latencies = sorted(value for item in items for value in item.generation_ms)
    warmed_frames = [
        frame
        for item in items
        for index, frame in enumerate(item.timing_frames)
        if index >= item.warmup_frames
    ]
    per_frame_candidates = sorted(
        value for item in items for value in item.candidates_per_frame
    )
    candidates: Counter[str] = Counter()
    teachers: Counter[str] = Counter()
    rejections: Counter[str] = Counter()
    for item in items:
        candidates.update(dict(item.candidate_counts))
        teachers.update(dict(item.teacher_actions))
        rejections.update(dict(item.rejection_reasons))

    def percentile(fraction: float) -> float:
        if not latencies:
            return 0.0
        return latencies[min(len(latencies) - 1, int(len(latencies) * fraction))]

    def candidate_percentile(fraction: float) -> int:
        if not per_frame_candidates:
            return 0
        return per_frame_candidates[
            min(len(per_frame_candidates) - 1, int(len(per_frame_candidates) * fraction))
        ]

    def timing_summary(values: Iterable[float]) -> dict[str, float]:
        ordered = sorted(values)
        def value(fraction: float) -> float:
            if not ordered:
                return 0.0
            return ordered[min(len(ordered) - 1, int(len(ordered) * fraction))]
        return {
            "p50": value(0.50), "p95": value(0.95),
            "p99": value(0.99), "max": max(ordered, default=0.0),
        }

    generator_stages = (
        "expand", "gather", "capture_city", "defend_general", "intercept", "assemble", "total"
    )
    stage_summaries = {
        stage: timing_summary(dict(frame.generator_ms)[stage] for frame in warmed_frames)
        for stage in generator_stages
    }
    slow_frames = [frame for frame in warmed_frames if frame.core_generation_ms >= 100.0]
    timeout_count = len(slow_frames)
    warmed_count = len(warmed_frames)
    stable_slow_frames = sum(
        1
        for frame in slow_frames
        if frame.repeated_core_ms and max(frame.repeated_core_ms) >= 100.0
    )

    hits = sum(item.guided_hits for item in items)
    total = sum(item.guided_total for item in items)
    return {
        "replays": len(items),
        "decision_frames": sum(item.decision_frames for item in items),
        "semantic_divergences": sum(
            item.semantic_divergences for item in items
        ),
        "guided_coverage": hits / total if total else 0.0,
        "guided_hits": hits,
        "guided_total": total,
        "candidate_counts": dict(sorted(candidates.items())),
        "candidates_per_frame": {
            "p50": candidate_percentile(0.50),
            "p95": candidate_percentile(0.95),
            "p99": candidate_percentile(0.99),
            "max": max(per_frame_candidates, default=0),
        },
        "teacher_actions": dict(sorted(teachers.items())),
        "rejection_reasons": dict(sorted(rejections.items())),
        "hidden_mountain_noops": sum(
            item.hidden_mountain_noops for item in items
        ),
        "generation_ms": {
            "p50": percentile(0.50),
            "p95": percentile(0.95),
            "p99": percentile(0.99),
            "max": max(latencies, default=0.0),
        },
        "performance": {
            "warmup_frames_per_replay": max(
                (item.warmup_frames for item in items), default=0
            ),
            "warmed_decision_frames": len(warmed_frames),
            "core_generation_ms": stage_summaries["total"],
            "thresholds": {
                "p95_ms": 15.0,
                "p99_ms": 30.0,
                "slow_frame_ms": 100.0,
                "slow_frame_rate_limit": 0.001,
                "repeat_max_ms": 100.0,
            },
            "slow_frame_count": timeout_count,
            "slow_frame_rate": timeout_count / warmed_count if warmed_count else 0.0,
            "stable_slow_frame_count": stable_slow_frames,
            "stable_slow_frame_rate": stable_slow_frames / timeout_count if timeout_count else 0.0,
            "gate": {
                "p95_under_15ms": stage_summaries["total"]["p95"] < 15.0,
                "p99_under_30ms": stage_summaries["total"]["p99"] < 30.0,
                "slow_frame_rate_under_0_1_percent": (
                    timeout_count / warmed_count < 0.001 if warmed_count else True
                ),
                "stable_slow_frames_zero": stable_slow_frames == 0,
            },
            "observation_adapter_ms": timing_summary(
                frame.observation_adapter_ms for frame in warmed_frames
            ),
            "selection_execution_ms": timing_summary(
                frame.selection_execution_ms for frame in warmed_frames
            ),
            "selector_ms": timing_summary(frame.selector_ms for frame in warmed_frames),
            "executor_ms": timing_summary(frame.executor_ms for frame in warmed_frames),
            "end_to_end_ms": timing_summary(
                frame.end_to_end_ms for frame in warmed_frames
            ),
            "generator_stages_ms": stage_summaries,
            "slow_frame_diagnostics": [
                {
                    "turn": frame.turn,
                    "player_id": frame.player_id,
                    "height": frame.height,
                    "width": frame.width,
                    "candidate_count": frame.candidate_count,
                    "core_generation_ms": frame.core_generation_ms,
                    "repeat_core_generation_ms": list(frame.repeated_core_ms),
                }
                for frame in slow_frames
            ],
        },
    }


def performance_gate(summary: dict[str, Any]) -> dict[str, Any]:
    """Evaluate the stable performance contract without hiding raw maxima."""

    performance = summary.get("performance")
    if not isinstance(performance, dict):
        raise ValueError("missing_performance_summary")
    core = performance.get("core_generation_ms")
    if not isinstance(core, dict):
        raise ValueError("missing_core_generation_summary")
    slow_rate = float(performance.get("slow_frame_rate", 0.0))
    stable_count = int(performance.get("stable_slow_frame_count", 0))
    checks = {
        "core_p95_under_15ms": float(core.get("p95", float("inf"))) < 15.0,
        "core_p99_under_30ms": float(core.get("p99", float("inf"))) < 30.0,
        "slow_frame_rate_under_0_1_percent": slow_rate < 0.001,
        "stable_slow_frames_zero": stable_count == 0,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "raw_max_ms": float(core.get("max", 0.0)),
        "slow_frame_rate": slow_rate,
        "stable_slow_frame_count": stable_count,
    }


def _compare_snapshot(
    state: Any,
    info: Any,
    snapshot: dict[str, Any],
) -> str | None:
    armies = state.armies.tolist()
    flat_armies = [value for row in armies for value in row]
    if flat_armies != snapshot["armies"]:
        return f"turn_{snapshot['turn']}:armies"
    mountains = state.mountains.tolist()
    player_zero = state.ownership[0].tolist()
    player_one = state.ownership[1].tolist()
    ownership = [
        -2
        if mountains[row][col]
        else 0
        if player_zero[row][col]
        else 1
        if player_one[row][col]
        else -1
        for row in range(len(mountains))
        for col in range(len(mountains[0]))
    ]
    if ownership != snapshot["ownership"]:
        return f"turn_{snapshot['turn']}:ownership"
    if int(state.time) != snapshot["turn"]:
        return f"turn_{snapshot['turn']}:turn"
    if int(info.winner) != snapshot["winner"]:
        return f"turn_{snapshot['turn']}:winner"
    return None


def _normalize_terminal(
    prior_state: Any,
    state: Any,
    actions: list[PrimitiveAction] | tuple[PrimitiveAction, PrimitiveAction],
) -> Any:
    """Match Game.js general capture scaling without changing upstream JAX."""

    if int(prior_state.winner) >= 0 or int(state.winner) < 0:
        return state
    loser = 1 - int(state.winner)
    loser_cells = prior_state.ownership[loser]
    loser_action = actions[loser]
    if _would_capture(prior_state, loser, loser_action):
        loser_cells = loser_cells.at[loser_action.destination].set(True)
    general_row, general_col = prior_state.general_positions[loser]
    loser_cells = loser_cells.at[general_row, general_col].set(False)
    scaled = (state.armies + 1) // 2
    normalized = state._replace(
        armies=jnp.where(loser_cells, scaled, state.armies)
    )
    return game.global_update(normalized)


# Compatibility alias for R0C callers and the original v19 regression tests.
_normalize_v19_terminal = _normalize_terminal


def _would_capture(
    state: Any, player: int, action: PrimitiveAction
) -> bool:
    if action.is_pass or action.destination is None:
        return False
    source_armies = int(state.armies[action.row, action.col])
    if source_armies <= 1 or not bool(
        state.ownership[player, action.row, action.col]
    ):
        return False
    row, col = action.destination
    if not bool(state.passable[row, col]):
        return False
    if bool(state.ownership[player, row, col]):
        return False
    moved = source_armies // 2 if action.split else source_armies - 1
    return moved > int(state.armies[row, col])
