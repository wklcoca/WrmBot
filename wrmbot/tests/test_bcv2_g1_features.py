from __future__ import annotations

from dataclasses import replace
from math import isfinite

import pytest

from wrmbot import CellView, PrimitiveAction, RuleInput, Terrain
from wrmbot.ml.bcv2_g1_features import (
    BCV2_G1_FEATURE_CHANNELS,
    BCV2_G1_FEATURE_CONTRACT_ID,
    BCV2_G1_FEATURE_CONTRACT_SHA256,
    BCV2_G1_FEATURE_NAMES,
    BCV2G1FeatureState,
    BCV2G1MapRules,
    compute_bcv2_g1_features,
)


PASS = frozenset((PrimitiveAction.pass_turn(),))


def _cell(
    terrain: Terrain = Terrain.LAND,
    *,
    owner: int | None = 0,
    armies: int | None = 2,
    visible: bool = True,
) -> CellView:
    return CellView(terrain, owner=owner, armies=armies, visible=visible)


def _state(turn: int, *, enemy_armies: int = 8, hidden_tag: int | None = None) -> RuleInput:
    hidden = _cell(
        Terrain.UNKNOWN,
        owner=hidden_tag,
        armies=999 if hidden_tag is not None else None,
        visible=False,
    )
    board = (
        (
            _cell(Terrain.GENERAL, owner=0, armies=10),
            _cell(Terrain.CITY, owner=0, armies=4),
            hidden,
            _cell(Terrain.UNKNOWN, owner=None, armies=None, visible=False),
            _cell(Terrain.UNKNOWN, owner=None, armies=None, visible=False),
        ),
        (
            _cell(Terrain.LAND, owner=0, armies=3),
            _cell(Terrain.MOUNTAIN, owner=None, armies=0),
            _cell(Terrain.LAND, owner=1, armies=enemy_armies),
            _cell(Terrain.LAND, owner=0, armies=2),
            _cell(Terrain.UNKNOWN, owner=None, armies=None, visible=False),
        ),
        tuple(_cell(Terrain.UNKNOWN, owner=None, armies=None, visible=False) for _ in range(5)),
        tuple(_cell(Terrain.UNKNOWN, owner=None, armies=None, visible=False) for _ in range(5)),
        tuple(_cell(Terrain.UNKNOWN, owner=None, armies=None, visible=False) for _ in range(5)),
    )
    return RuleInput(turn, 0, board, PASS)


def test_contract_is_versioned_and_has_stable_channel_order() -> None:
    first = compute_bcv2_g1_features((_state(0),))
    second = compute_bcv2_g1_features((_state(0),))

    assert BCV2_G1_FEATURE_CONTRACT_ID == "bcv2-g1-feature-contract-v1"
    assert first.channel_names == BCV2_G1_FEATURE_NAMES
    assert first.shape == (BCV2_G1_FEATURE_CHANNELS, 5, 5)
    assert first.contract_sha256 == BCV2_G1_FEATURE_CONTRACT_SHA256
    assert first.sha256 == second.sha256
    assert first.to_dict() == second.to_dict()


def test_future_frames_cannot_change_a_current_feature_frame() -> None:
    prefix = (_state(0, enemy_armies=8), _state(1, enemy_armies=12))
    future = _state(2, enemy_armies=127, hidden_tag=77)

    before = compute_bcv2_g1_features(prefix)
    with_future = compute_bcv2_g1_features(prefix + (future,), upto_turn=1)

    assert before == with_future
    assert before.values[1][1][2] > 0.0  # visible, same-owner army delta


def test_hidden_fields_do_not_affect_features() -> None:
    visible_prefix = (_state(0), _state(1))
    hidden_a = compute_bcv2_g1_features(visible_prefix)
    hidden_b = compute_bcv2_g1_features(
        (_state(0, hidden_tag=1), _state(1, hidden_tag=999))
    )

    assert hidden_a == hidden_b


def test_online_state_matches_offline_prefix_and_resets() -> None:
    history = (_state(0), _state(1, enemy_armies=10))
    online = BCV2G1FeatureState()
    frames = tuple(online.advance(item) for item in history)

    assert frames[0] == compute_bcv2_g1_features(history, upto_turn=0)
    assert frames[1] == compute_bcv2_g1_features(history, upto_turn=1)
    assert online.turn == 1

    online.reset()
    assert online.turn is None
    assert online.advance(_state(0)).turn == 0


def test_turn_zero_and_contiguous_history_are_fail_closed() -> None:
    with pytest.raises(ValueError, match="turn_zero"):
        compute_bcv2_g1_features((_state(1),))
    with pytest.raises(ValueError, match="discontinuity"):
        compute_bcv2_g1_features((_state(0), _state(2)))

    state = BCV2G1FeatureState()
    state.advance(_state(0))
    with pytest.raises(ValueError, match="discontinuity"):
        state.advance(_state(2))


def test_mountains_boundaries_empty_unknowns_and_all_values_are_finite() -> None:
    frame = compute_bcv2_g1_features((_state(0),))
    for channel in frame.values:
        for row in channel:
            assert all(isfinite(value) for value in row)

    # The visible mountain is a blocked static structure, not an enemy source.
    assert frame.values[0][1][1] == 0.0
    assert frame.values[3][1][1] == 1.0
    assert frame.values[4][1][1] == 1.0


def test_invalid_normalization_rules_fail_closed() -> None:
    with pytest.raises(ValueError, match="positive"):
        BCV2G1MapRules(max_army_scale=0.0)
    with pytest.raises(ValueError, match="horizon"):
        BCV2G1MapRules(freshness_horizon_turns=0)
