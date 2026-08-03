from __future__ import annotations

import pytest

from wrmbot.replay_decoder import (
    ReplayDecodeError,
    decode_json_bytes,
    replay_capabilities,
    replay_content_sha256,
    validate_replay_document,
)


def replay(**overrides):
    value = {
        "version": 19,
        "id": "sample",
        "mapWidth": 2,
        "mapHeight": 2,
        "usernames": ["a", "b"],
        "generals": [0, 3],
        "mountains": [],
        "cities": [],
        "cityArmies": [],
        "moves": [],
        "afks": [],
        "teams": None,
        "map_title": None,
    }
    value.update(overrides)
    return value


def test_decoder_preserves_known_modern_capabilities_and_unknowns():
    document = replay(generalTrades=[[0, 1]], strongholds=[], modifiers=[])
    checked = validate_replay_document(document)
    assert checked["generalTrades"] == [[0, 1]]
    capabilities = replay_capabilities(checked)
    assert capabilities.general_trades_present is True
    assert capabilities.standard_1v1 is True


def test_decoder_fails_closed_on_nonempty_unknown_fields():
    with pytest.raises(ReplayDecodeError, match="unknown_replay_fields"):
        validate_replay_document(replay(serverSecret=[1]))


def test_decoder_can_preserve_unknown_fields_for_offline_audit():
    checked = validate_replay_document(replay(serverSecret=[1]), fail_on_unknown=False)
    assert checked["serverSecret"] == [1]
    assert replay_capabilities(checked).unknown_fields == ("serverSecret",)


def test_decoder_rejects_city_length_mismatch():
    with pytest.raises(ReplayDecodeError, match="city_army_length_mismatch"):
        validate_replay_document(replay(cities=[1], cityArmies=[]))


def test_content_hash_is_stable_for_mapping_order():
    first = replay_content_sha256(replay())
    second = replay_content_sha256({key: value for key, value in reversed(list(replay().items()))})
    assert first == second


def test_decode_json_bytes_rejects_invalid_json():
    with pytest.raises(ReplayDecodeError, match="invalid_replay_json"):
        decode_json_bytes(b"not-json")


def test_general_trade_is_decoded_but_not_standard_teacher_eligible():
    from wrmbot.replay import eligibility_reason

    document = replay(generalTrades=[[0, 1, 12]])
    assert replay_capabilities(document).general_trades_present is True
    assert eligibility_reason(document) == "unsupported_general_trade_encoding"
