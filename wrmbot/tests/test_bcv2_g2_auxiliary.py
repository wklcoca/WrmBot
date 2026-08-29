from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import jax.numpy as jnp
import numpy as np
import pytest

from wrmbot.ml import (
    BCV2_G2_TARGET_SCHEMA,
    BCV2G2AuxiliaryPredictions,
    BCV2G2ContractError,
    DEFAULT_BCV2_G2_TARGET_SCHEMA,
    bcv2_g2_auxiliary_loss,
    build_bcv2_g2_targets,
    strip_bcv2_g2_target_fields,
)
from wrmbot.ml.bcv0 import LOSS_WEIGHTS


def _labels() -> list[dict]:
    return [
        {
            "schema": BCV2_G2_TARGET_SCHEMA,
            "version": 1,
            "turn": 0,
            "terminal_outcome": 1.0,
            "ownership_change": 1,
            "army_change": 0,
            "contact": 0,
            "home_lost": 0,
            "observation": {"future_secret": "not an input"},
        },
        {
            "schema": BCV2_G2_TARGET_SCHEMA,
            "version": 1,
            "turn": 1,
            "terminal_outcome": 1.0,
            "ownership_change": 0,
            "army_change": 1,
            "contact": 1,
            "home_lost": 0,
            "observation": {"future_secret": "still not an input"},
        },
        {
            "schema": BCV2_G2_TARGET_SCHEMA,
            "version": 1,
            "turn": 2,
            "terminal_outcome": 1.0,
            "ownership_change": 0,
            "army_change": 0,
            "contact": 0,
            "home_lost": 1,
        },
    ]


def test_g2_schema_is_versioned_and_fingerprinted_deterministically() -> None:
    schema = DEFAULT_BCV2_G2_TARGET_SCHEMA
    assert schema.schema == BCV2_G2_TARGET_SCHEMA
    assert schema.version == 1
    assert schema.event_fields == ("ownership_change", "army_change", "contact")
    assert len(schema.fingerprint) == 64
    assert schema.fingerprint == replace(schema).fingerprint
    assert schema.target_fields == frozenset(
        {
            "terminal_outcome",
            "ownership_change",
            "army_change",
            "contact",
            "home_lost",
            "version",
            BCV2_G2_TARGET_SCHEMA,
        }
    )

    record_schema = json.loads(
        (
            Path(__file__).resolve().parents[1]
            / "schemas"
            / "bcv2-g2-auxiliary-target-v1.json"
        ).read_text(encoding="utf-8")
    )
    assert record_schema["properties"]["schema"]["const"] == schema.schema
    assert record_schema["properties"]["version"]["const"] == schema.version


def test_target_builder_uses_future_labels_and_censors_unknown_windows() -> None:
    targets = build_bcv2_g2_targets(_labels())

    # Turn zero does not use its own ownership_change=1. It sees the next two
    # turns, where ownership_change is zero.
    assert np.asarray(targets.event_target[0]).tolist() == [0.0, 1.0, 1.0]
    assert np.asarray(targets.event_mask[0]).tolist() == [1.0, 1.0, 1.0]
    # The last turn has no future frame, so all event/risk labels are censored.
    assert np.asarray(targets.event_mask[-1]).tolist() == [0.0, 0.0, 0.0]
    assert float(targets.home_risk_target[0]) == 1.0
    assert float(targets.home_risk_mask[-1]) == 0.0
    assert np.asarray(targets.value_target).tolist() == [1.0, 1.0, 1.0]
    assert np.asarray(targets.value_mask).tolist() == [1.0, 1.0, 1.0]

    censored = [
        {"schema": BCV2_G2_TARGET_SCHEMA, "version": 1, "turn": 0, "terminal_outcome": None, "contact": None},
        {"schema": BCV2_G2_TARGET_SCHEMA, "version": 1, "turn": 1, "terminal_outcome": None, "contact": None},
    ]
    result = build_bcv2_g2_targets(censored)
    assert np.all(np.asarray(result.value_mask) == 0.0)
    assert np.all(np.asarray(result.event_mask[:, 2]) == 0.0)

    # A partially censored future suffix cannot be treated as a known negative
    # window.  The affected event and home-risk tasks must both be masked.
    partial = [
        {
            "schema": BCV2_G2_TARGET_SCHEMA,
            "version": 1,
            "turn": 0,
            "contact": 0,
            "home_lost": 0,
        },
        {
            "schema": BCV2_G2_TARGET_SCHEMA,
            "version": 1,
            "turn": 1,
            "contact": None,
            "home_lost": None,
        },
        {
            "schema": BCV2_G2_TARGET_SCHEMA,
            "version": 1,
            "turn": 2,
            "contact": 0,
            "home_lost": 0,
        },
    ]
    partial_result = build_bcv2_g2_targets(partial)
    assert np.asarray(partial_result.event_mask[:, 2]).tolist() == [0.0, 1.0, 0.0]
    assert np.asarray(partial_result.home_risk_mask).tolist() == [0.0, 1.0, 0.0]


def test_target_builder_never_reads_or_mutates_observation_input() -> None:
    records = _labels()
    baseline = build_bcv2_g2_targets(records)
    records[0]["observation"] = {"hidden_armies": 999999, "winner": 0}
    changed = build_bcv2_g2_targets(records)
    np.testing.assert_array_equal(baseline.event_target, changed.event_target)
    np.testing.assert_array_equal(baseline.home_risk_target, changed.home_risk_target)
    assert "terminal_outcome" not in strip_bcv2_g2_target_fields(records[0])
    assert "contact" not in strip_bcv2_g2_target_fields(records[0])
    assert "observation" in strip_bcv2_g2_target_fields(records[0])
    assert "terminal_outcome" in records[0]


def test_target_builder_rejects_noncausal_or_inconsistent_labels() -> None:
    with pytest.raises(BCV2G2ContractError, match="turn_discontinuity"):
        build_bcv2_g2_targets([
            {"schema": BCV2_G2_TARGET_SCHEMA, "version": 1, "turn": 1},
            {"schema": BCV2_G2_TARGET_SCHEMA, "version": 1, "turn": 2},
        ])
    with pytest.raises(BCV2G2ContractError, match="inconsistent"):
        build_bcv2_g2_targets(
            [
                {"schema": BCV2_G2_TARGET_SCHEMA, "version": 1, "turn": 0, "terminal_outcome": 0},
                {"schema": BCV2_G2_TARGET_SCHEMA, "version": 1, "turn": 1, "terminal_outcome": 1},
            ]
        )
    with pytest.raises(BCV2G2ContractError, match="binary_label"):
        build_bcv2_g2_targets([
            {"schema": BCV2_G2_TARGET_SCHEMA, "version": 1, "turn": 0},
            {"schema": BCV2_G2_TARGET_SCHEMA, "version": 1, "turn": 1, "contact": 0.5},
        ])


def test_g2_loss_has_independent_mask_denominators_and_zero_censoring() -> None:
    targets = build_bcv2_g2_targets(_labels())
    predictions = BCV2G2AuxiliaryPredictions(
        value_prediction=jnp.asarray([0.5, 1.0, 0.0]),
        event_logits=jnp.zeros((3, 3), dtype=jnp.float32),
        home_risk_logits=jnp.zeros((3,), dtype=jnp.float32),
    )
    losses = bcv2_g2_auxiliary_loss(predictions, targets)
    assert bool(jnp.isfinite(losses.total))
    assert float(losses.value_denominator) == 3.0
    assert float(losses.event_denominator) == 6.0
    assert float(losses.home_risk_denominator) == 2.0
    assert float(losses.value_numerator) == pytest.approx(1.25)
    # The event and risk terms are zero-logit BCE, hence finite and positive.
    assert float(losses.event) == pytest.approx(np.log(2.0))
    assert float(losses.home_risk) == pytest.approx(np.log(2.0))

    # G2 has no authority to alter the frozen BC-v1 weights/objective.
    assert LOSS_WEIGHTS == {"candidate": 1.0, "free_action": 1.0, "value": 0.25}


def test_g2_loss_zero_mask_task_contributes_zero_and_reports_raw_zero() -> None:
    targets = build_bcv2_g2_targets(
        [
            {"schema": BCV2_G2_TARGET_SCHEMA, "version": 1, "turn": 0, "terminal_outcome": 1, "contact": None},
            {"schema": BCV2_G2_TARGET_SCHEMA, "version": 1, "turn": 1, "terminal_outcome": 1, "contact": None},
        ]
    )
    predictions = BCV2G2AuxiliaryPredictions(
        value_prediction=jnp.zeros((2,)),
        event_logits=jnp.zeros((2, 3)),
        home_risk_logits=jnp.zeros((2,)),
    )
    losses = bcv2_g2_auxiliary_loss(predictions, targets)
    assert float(losses.event_denominator) == 0.0
    assert float(losses.event_numerator) == 0.0
    assert float(losses.event) == 0.0
    assert float(losses.home_risk_denominator) == 0.0
    assert float(losses.home_risk) == 0.0


def test_g2_loss_fails_closed_on_shapes_masks_and_nonfinite_values() -> None:
    targets = build_bcv2_g2_targets(_labels())
    with pytest.raises(BCV2G2ContractError, match="prediction_shape"):
        bcv2_g2_auxiliary_loss(
            BCV2G2AuxiliaryPredictions(
                value_prediction=jnp.zeros((2,)),
                event_logits=jnp.zeros((3, 3)),
                home_risk_logits=jnp.zeros((3,)),
            ),
            targets,
        )
    with pytest.raises(BCV2G2ContractError, match="non_finite"):
        bcv2_g2_auxiliary_loss(
            BCV2G2AuxiliaryPredictions(
                value_prediction=jnp.asarray([jnp.nan, 0.0, 0.0]),
                event_logits=jnp.zeros((3, 3)),
                home_risk_logits=jnp.zeros((3,)),
            ),
            targets,
        )
    with pytest.raises(BCV2G2ContractError, match="non_binary"):
        replace(
            targets,
            value_mask=jnp.asarray([1.0, 0.5, 1.0]),
        )
