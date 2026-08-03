"""Portable lossless decoder for the compact ``.gior`` replay format.

The compact payload is LZ-string encoded UTF-16 code units followed by a
versioned JSON array.  The stable prefix is normalized to the repository's
``.gioreplay`` mapping.  Any fields beyond the prefix are retained under
``unknown_tail`` until a version-specific semantic adapter explicitly claims
them; no data is silently discarded.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Callable

from wrmbot.replay_decoder import (
    COMPACT_TAIL_LENGTHS,
    DECODER_SCHEMA_VERSION,
    SUPPORTED_COMPACT_VERSIONS,
    ReplayDecodeError,
    decode_json_bytes,
    validate_replay_document,
)


def _decompress(length: int, reset_value: int, get_next_value: Callable[[int], int]) -> str:
    dictionary: dict[int, str] = {}
    enlarge_in = 4
    dict_size = 4
    num_bits = 3
    result: list[str] = []
    data_val = get_next_value(0)
    data_position = reset_value
    data_index = 1

    def read_bits(count: int) -> int:
        nonlocal data_val, data_position, data_index
        bits = 0
        power = 1
        max_power = 1 << count
        while power != max_power:
            resb = data_val & data_position
            data_position >>= 1
            if data_position == 0:
                data_position = reset_value
                if data_index >= length:
                    raise ReplayDecodeError("truncated_lz_string")
                data_val = get_next_value(data_index)
                data_index += 1
            if resb:
                bits |= power
            power <<= 1
        return bits

    next_value = read_bits(2)
    if next_value == 0:
        c = chr(read_bits(8))
    elif next_value == 1:
        c = chr(read_bits(16))
    elif next_value == 2:
        return ""
    else:
        raise ReplayDecodeError("invalid_lz_header")
    dictionary[3] = c
    w = c
    result.append(c)

    while True:
        if data_index > length:
            raise ReplayDecodeError("truncated_lz_string")
        c_code = read_bits(num_bits)
        if c_code == 0:
            dictionary[dict_size] = chr(read_bits(8))
            c_code = dict_size
            dict_size += 1
            enlarge_in -= 1
        elif c_code == 1:
            dictionary[dict_size] = chr(read_bits(16))
            c_code = dict_size
            dict_size += 1
            enlarge_in -= 1
        elif c_code == 2:
            return "".join(result)

        if enlarge_in == 0:
            enlarge_in = 1 << num_bits
            num_bits += 1
        if c_code in dictionary:
            entry = dictionary[c_code]
        elif c_code == dict_size:
            entry = w + w[0]
        else:
            raise ReplayDecodeError("invalid_lz_dictionary_reference")
        result.append(entry)
        dictionary[dict_size] = w + entry[0]
        dict_size += 1
        enlarge_in -= 1
        w = entry
        if enlarge_in == 0:
            enlarge_in = 1 << num_bits
            num_bits += 1


def decompress_from_uint8_array(payload: bytes) -> str:
    if not payload:
        raise ReplayDecodeError("empty_gior_payload")
    values = bytes(payload)
    # lz-string pairs bytes into big-endian UTF-16 code units.  Odd trailing
    # bytes are padded exactly as the JavaScript Uint8Array helper does.
    if len(values) % 2:
        values += b"\x00"
    chars = [((values[index] << 8) | values[index + 1]) for index in range(0, len(values), 2)]
    text = _decompress(len(chars), 1 << 15, lambda index: chars[index])
    if not text:
        raise ReplayDecodeError("empty_gior_document")
    return text


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    ).encode("ascii")
    return sha256(encoded).hexdigest()


def _require_array(value: Any, name: str) -> list[Any]:
    if not isinstance(value, list):
        raise ReplayDecodeError("invalid_gior_field", name)
    return value


def _decode_tuple_array(value: Any, name: str, width: int) -> list[list[Any]]:
    result = []
    for item in _require_array(value, name):
        if not isinstance(item, list) or len(item) < width:
            raise ReplayDecodeError("invalid_gior_element", name)
        result.append(list(item))
    return result


def _decode_moves(value: Any) -> list[dict[str, Any]]:
    return [
        {
            "index": item[0],
            "start": item[1],
            "end": item[2],
            "is50": item[3],
            "turn": item[4],
        }
        for item in _decode_tuple_array(value, "moves", 5)
    ]


def _decode_afks(value: Any) -> list[dict[str, Any]]:
    return [
        {"index": item[0], "turn": item[1]}
        for item in _decode_tuple_array(value, "afks", 2)
    ]


def _decode_chat(value: Any) -> list[dict[str, Any]]:
    return [
        {"text": item[0], "prefix": item[1], "index": item[2], "turn": item[3]}
        for item in _decode_tuple_array(value, "chat", 4)
    ]


def _decode_pings(value: Any) -> list[dict[str, Any]]:
    return [
        {"player": item[0], "turn": item[1], "tileIndex": item[2]}
        for item in _decode_tuple_array(value, "pings", 3)
    ]


def _decode_general_trades(value: Any) -> list[dict[str, Any]]:
    return [
        {"playerIndexA": item[0], "playerIndexB": item[1], "turn": item[2]}
        for item in _decode_tuple_array(value, "generalTrades", 3)
    ]


def decode_compact_payload(payload: bytes, *, fail_on_unknown: bool = False) -> dict[str, Any]:
    try:
        raw = json.loads(decompress_from_uint8_array(payload))
    except ReplayDecodeError:
        raise
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ReplayDecodeError("invalid_gior_json") from exc
    if not isinstance(raw, list) or len(raw) < 13:
        raise ReplayDecodeError("invalid_gior_array")
    version = raw[0]
    if type(version) is not int or version not in SUPPORTED_COMPACT_VERSIONS:
        raise ReplayDecodeError("unsupported_replay_version", str(version))
    expected_tail = COMPACT_TAIL_LENGTHS[version]
    actual_tail = max(0, len(raw) - 14)
    if actual_tail != expected_tail:
        raise ReplayDecodeError(
            "unexpected_compact_tail_length",
            f"v{version}:expected={expected_tail}:actual={actual_tail}",
        )
    if not isinstance(raw[10], list) or not isinstance(raw[11], list):
        raise ReplayDecodeError("invalid_gior_action_arrays")
    # The indices below follow the official v31 replay serializer.  They are
    # intentionally decoded even when empty so a later field cannot silently
    # shift into a different meaning.
    options = raw[20] if len(raw) > 20 and raw[20] is not None else []
    if not isinstance(options, list):
        raise ReplayDecodeError("invalid_gior_field", "options")
    replay: dict[str, Any] = {
        "version": version,
        "id": raw[1],
        "mapWidth": raw[2],
        "mapHeight": raw[3],
        "usernames": raw[4],
        "stars": raw[5],
        "cities": raw[6],
        "cityArmies": raw[7],
        "generals": raw[8],
        "mountains": raw[9],
        "moves": _decode_moves(raw[10]),
        "afks": _decode_afks(raw[11]),
        "teams": raw[12],
        "neutrals": raw[14] if len(raw) > 14 else [],
        "neutralArmies": raw[15] if len(raw) > 15 else [],
        "swamps": raw[16] if len(raw) > 16 else [],
        "chat": _decode_chat(raw[17]) if len(raw) > 17 else [],
        "playerColors": raw[18] if len(raw) > 18 else [],
        "lights": raw[19] if len(raw) > 19 else [],
        "options": options,
        "speed": options[0] if len(options) > 0 else None,
        "city_density": options[1] if len(options) > 1 else None,
        "mountain_density": options[2] if len(options) > 2 else None,
        "swamp_density": options[3] if len(options) > 3 else None,
        "city_fairness": options[4] if len(options) > 4 else None,
        "spawn_fairness": options[5] if len(options) > 5 else None,
        "desert_density": options[6] if len(options) > 6 else None,
        "lookout_density": options[7] if len(options) > 7 else None,
        "observatory_density": options[8] if len(options) > 8 else None,
        "modifiers": raw[21] if len(raw) > 21 else [],
        "observatories": raw[22] if len(raw) > 22 else [],
        "lookouts": raw[23] if len(raw) > 23 else [],
        "deserts": raw[24] if len(raw) > 24 else [],
        "player_transforms": raw[25] if len(raw) > 25 else [],
        "pings": _decode_pings(raw[26]) if len(raw) > 26 else [],
        "generalTrades": _decode_general_trades(raw[27]) if len(raw) > 27 else [],
        "tunnels": raw[28] if len(raw) > 28 else [],
        "tunnelLimits": raw[29] if len(raw) > 29 else [],
        "chessClockTimingsByMove": raw[30] if len(raw) > 30 else [],
        "decoder_schema_version": DECODER_SCHEMA_VERSION,
        "compact_array_length": len(raw),
        "raw_array_length": len(raw),
        "raw_array_sha256": _canonical_sha256(raw),
    }
    if len(raw) >= 14:
        replay["map_title"] = raw[13]
    if version >= 18:
        replay["stronghold_density"] = raw[31]
        replay["stronghold_strength_min"] = raw[32]
        replay["stronghold_strength_max"] = raw[33]
        replay["strongholds"] = raw[34]
        replay["strongholdStrengths"] = raw[35]
        replay["chessClockMoveExecutionTimestamps"] = raw[36]
        replay["modifier_options"] = raw[37] if len(raw) > 37 else None
    replay["unknown_tail"] = []
    return validate_replay_document(replay, fail_on_unknown=fail_on_unknown)


def decode_file(source: str | Path, destination: str | Path, *, fail_on_unknown: bool = False) -> dict[str, Any]:
    source_path = Path(source)
    payload = source_path.read_bytes()
    # Accept decoded JSON as an idempotent migration path.
    if payload.lstrip().startswith(b"{"):
        replay = decode_json_bytes(payload, fail_on_unknown=fail_on_unknown)
    else:
        replay = decode_compact_payload(payload, fail_on_unknown=fail_on_unknown)
    destination_path = Path(destination)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    destination_path.write_text(
        json.dumps(replay, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    return replay


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--fail-on-unknown", action="store_true")
    args = parser.parse_args()
    try:
        replay = decode_file(args.source, args.destination, fail_on_unknown=args.fail_on_unknown)
    except (OSError, ReplayDecodeError) as exc:
        print(str(exc))
        return 2
    print(json.dumps({"id": replay.get("id"), "version": replay.get("version"), "unknown_tail": bool(replay.get("unknown_tail"))}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
