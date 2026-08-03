"""Strict, lossless validation for decoded generals.io replay documents.

The historical JavaScript converter flattened the compact array into a small
set of fields and silently discarded every newer tail field.  This module is
the trust boundary used by WrmBot: known fields are normalized, unknown fields
are preserved, and a caller can choose to fail closed when a non-empty field
cannot yet be interpreted by the rules engine.

It intentionally accepts already-decoded JSON only.  Compression decoding is
kept in the standalone Node tool so the WrmBot core remains standard-library
only and third-party replay files are never modified.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Any, Mapping


DECODER_SCHEMA_VERSION = 2
SUPPORTED_COMPACT_VERSIONS = (11, 13, 14, 15, 16, 18, 19)
# The compact format has version-specific tail lengths.  The tail values are
# retained verbatim until an official field map proves their meaning; a
# length mismatch is therefore a decoder error, not a best-effort decode.
COMPACT_TAIL_LENGTHS = {
    11: 8,
    13: 12,
    14: 13,
    15: 13,
    16: 14,
    18: 23,
    19: 24,
}
REQUIRED_FIELDS = (
    "version", "id", "mapWidth", "mapHeight", "usernames", "generals",
    "mountains", "moves", "afks", "cities", "cityArmies",
)
KNOWN_OPTIONAL_FIELDS = (
    "stars", "teams", "map_title", "neutrals", "neutralArmies", "swamps",
    "chat", "playerColors", "lights", "options", "speed", "city_density",
    "mountain_density", "swamp_density", "city_fairness", "spawn_fairness",
    "desert_density", "lookout_density", "observatory_density", "modifiers",
    "observatories", "lookouts", "deserts", "player_transforms", "pings",
    "tunnels", "tunnelLimits", "chessClockTimingsByMove", "strongholds",
    "strongholdStrengths", "stronghold_density", "stronghold_strength_min",
    "stronghold_strength_max", "chessClockMoveExecutionTimestamps",
    "modifier_options", "decoder_schema_version", "compact_array_length",
    "raw_array_sha256", "raw_array_length", "unknown_tail",
)
KNOWN_MODERN_FIELDS = ("generalTrades",)


def optional_feature_summary(document: Mapping[str, Any]) -> dict[str, Any]:
    """Inspect optional fields without requiring a complete decoded document."""

    known = set(REQUIRED_FIELDS) | set(KNOWN_OPTIONAL_FIELDS) | set(KNOWN_MODERN_FIELDS)
    unknown = tuple(sorted(str(key) for key in document if key not in known))
    return {
        "modifiers_present": _nonempty(document.get("modifiers")),
        "general_trades_present": _nonempty(document.get("generalTrades")),
        "strongholds_present": _nonempty(document.get("strongholds")),
        "tunnels_present": _nonempty(document.get("tunnels")),
        "unknown_fields": unknown,
        "unknown_tail_nonempty": _nonempty(document.get("unknown_tail")),
        "decoder_schema_version": document.get("decoder_schema_version"),
        "compact_array_length": document.get("compact_array_length"),
    }


class ReplayDecodeError(ValueError):
    """A replay cannot be safely interpreted by the current decoder."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


@dataclass(frozen=True, slots=True)
class ReplayCapabilities:
    """Explicit feature presence used by eligibility and provenance."""

    version: int
    modifiers_present: bool
    general_trades_present: bool
    strongholds_present: bool
    tunnels_present: bool
    unknown_fields: tuple[str, ...]
    unknown_tail_nonempty: bool
    decoder_schema_version: int | None
    compact_array_length: int | None

    @property
    def standard_1v1(self) -> bool:
        return (
            not self.modifiers_present
            and not self.strongholds_present
            and not self.tunnels_present
            and not self.unknown_fields
            and not self.unknown_tail_nonempty
        )

    @property
    def fully_decoded(self) -> bool:
        return not self.unknown_fields and not self.unknown_tail_nonempty

    @property
    def unsupported_reasons(self) -> tuple[str, ...]:
        reasons: list[str] = []
        if self.unknown_fields or self.unknown_tail_nonempty:
            reasons.append("unknown_replay_fields")
        if self.general_trades_present:
            reasons.append("unsupported_general_trade_encoding")
        if self.modifiers_present:
            reasons.append("unsupported_modifier_encoding")
        if self.strongholds_present:
            reasons.append("unsupported_stronghold_encoding")
        if self.tunnels_present:
            reasons.append("unsupported_tunnel_encoding")
        return tuple(reasons)

    def as_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "modifiers_present": self.modifiers_present,
            "general_trades_present": self.general_trades_present,
            "strongholds_present": self.strongholds_present,
            "tunnels_present": self.tunnels_present,
            "unknown_fields": self.unknown_fields,
            "unknown_tail_nonempty": self.unknown_tail_nonempty,
            "decoder_schema_version": self.decoder_schema_version,
            "compact_array_length": self.compact_array_length,
            "fully_decoded": self.fully_decoded,
            "standard_1v1": self.standard_1v1,
            "unsupported_reasons": self.unsupported_reasons,
        }


def _nonempty(value: Any) -> bool:
    return value not in (None, False, [], {}, "")


def _is_sha256(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def _require_list(document: Mapping[str, Any], name: str) -> list[Any]:
    value = document.get(name)
    if not isinstance(value, list):
        raise ReplayDecodeError("invalid_replay_field", name)
    return value


def validate_replay_document(
    document: Mapping[str, Any],
    *,
    fail_on_unknown: bool = True,
) -> dict[str, Any]:
    """Validate and return a deep JSON-safe copy without dropping fields."""

    if not isinstance(document, Mapping):
        raise ReplayDecodeError("invalid_replay_document")
    missing = [name for name in REQUIRED_FIELDS if name not in document]
    if missing:
        raise ReplayDecodeError("missing_replay_field", ",".join(missing))
    version = document.get("version")
    if type(version) is not int or version < 1:
        raise ReplayDecodeError("invalid_replay_version")
    replay_id = document.get("id")
    if not isinstance(replay_id, str) or not replay_id:
        raise ReplayDecodeError("missing_replay_id")
    for name in ("mapWidth", "mapHeight"):
        value = document.get(name)
        if type(value) is not int or value <= 0:
            raise ReplayDecodeError("invalid_map_dimensions", name)
    for name in ("usernames", "generals", "mountains", "cities", "cityArmies", "moves", "afks"):
        _require_list(document, name)
    for name in (
        "modifiers", "generalTrades", "strongholds", "tunnels", "observatories",
        "lookouts", "deserts", "neutrals", "swamps", "pings", "chat",
    ):
        if name in document and document[name] not in (None, False) and not isinstance(document[name], list):
            raise ReplayDecodeError("invalid_replay_field", name)
    if "unknown_tail" in document and not isinstance(document["unknown_tail"], list):
        raise ReplayDecodeError("invalid_replay_field", "unknown_tail")
    if "decoder_schema_version" in document and (
        type(document["decoder_schema_version"]) is not int
        or document["decoder_schema_version"] != DECODER_SCHEMA_VERSION
    ):
        raise ReplayDecodeError("unsupported_decoder_schema")
    if "compact_array_length" in document and (
        type(document["compact_array_length"]) is not int
        or document["compact_array_length"] < len(REQUIRED_FIELDS)
    ):
        raise ReplayDecodeError("invalid_compact_array_length")
    if "raw_array_sha256" in document and not _is_sha256(document["raw_array_sha256"]):
        raise ReplayDecodeError("invalid_raw_array_sha256")
    if len(document["cities"]) != len(document["cityArmies"]):
        raise ReplayDecodeError("city_army_length_mismatch")
    if len(document["generals"]) != len(document["usernames"]):
        raise ReplayDecodeError("general_username_length_mismatch")
    if len(document["generals"]) < 2:
        raise ReplayDecodeError("not_two_player")
    for move in document["moves"]:
        if not isinstance(move, Mapping):
            raise ReplayDecodeError("invalid_move")
        if any(type(move.get(key)) is not int for key in ("index", "start", "end", "turn")):
            raise ReplayDecodeError("invalid_move")
        if move.get("is50") not in (0, 1, False, True):
            raise ReplayDecodeError("invalid_move")
    for afk in document["afks"]:
        if not isinstance(afk, Mapping) or type(afk.get("index")) is not int or type(afk.get("turn")) is not int:
            raise ReplayDecodeError("invalid_afk")

    known = set(REQUIRED_FIELDS) | set(KNOWN_OPTIONAL_FIELDS) | set(KNOWN_MODERN_FIELDS)
    unknown_fields = tuple(sorted(str(key) for key in document if key not in known))
    unknown_tail = document.get("unknown_tail", [])
    unknown_tail_nonempty = _nonempty(unknown_tail)
    if fail_on_unknown and (unknown_fields or unknown_tail_nonempty):
        raise ReplayDecodeError(
            "unknown_replay_fields",
            ",".join((*unknown_fields, "unknown_tail" if unknown_tail_nonempty else "")),
        )
    return json.loads(json.dumps(document, ensure_ascii=True, sort_keys=True))


def replay_capabilities(document: Mapping[str, Any]) -> ReplayCapabilities:
    """Return feature presence after validation with unknowns preserved."""

    checked = validate_replay_document(document, fail_on_unknown=False)
    known = set(REQUIRED_FIELDS) | set(KNOWN_OPTIONAL_FIELDS) | set(KNOWN_MODERN_FIELDS)
    unknown_fields = tuple(sorted(str(key) for key in checked if key not in known))
    return ReplayCapabilities(
        version=int(checked["version"]),
        modifiers_present=_nonempty(checked.get("modifiers")),
        general_trades_present=_nonempty(checked.get("generalTrades")),
        strongholds_present=_nonempty(checked.get("strongholds")),
        tunnels_present=_nonempty(checked.get("tunnels")),
        unknown_fields=unknown_fields,
        unknown_tail_nonempty=_nonempty(checked.get("unknown_tail")),
        decoder_schema_version=(
            int(checked["decoder_schema_version"])
            if type(checked.get("decoder_schema_version")) is int else None
        ),
        compact_array_length=(
            int(checked["compact_array_length"])
            if type(checked.get("compact_array_length")) is int else None
        ),
    )


def replay_content_sha256(document: Mapping[str, Any]) -> str:
    """Hash canonical decoded content for provenance and cache keys."""

    encoded = json.dumps(
        validate_replay_document(document, fail_on_unknown=False),
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return sha256(encoded).hexdigest()


def decode_json_bytes(payload: bytes, *, fail_on_unknown: bool = True) -> dict[str, Any]:
    try:
        document = json.loads(payload.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ReplayDecodeError("invalid_replay_json") from exc
    return validate_replay_document(document, fail_on_unknown=fail_on_unknown)
