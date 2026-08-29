"""BC-v2-G2 auxiliary-task contracts (interface and synthetic-only layer).

This module deliberately has no dependency on the BC-v1 model, sampler, or
training loop.  It defines the side-channel target contract that a future G2
model may consume:

* a terminal-outcome value target;
* future ownership/army/contact event targets; and
* a future home-loss risk target.

Targets are built from label records and are returned separately from model
inputs.  Future labels are supervision only; this module never adds them to an
observation, belief grid, candidate, or recurrent input.  The implementation
is intentionally small and deterministic so it can be tested with synthetic
fixtures before a real G2 generation exists.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from typing import Any, Iterable, Mapping, Sequence

import jax.numpy as jnp
import numpy as np


BCV2_G2_TARGET_SCHEMA = "bcv2-g2-auxiliary-target-v1"
BCV2_G2_TARGET_SCHEMA_VERSION = 1
BCV2_G2_PROTOCOL_ID = "bcv2-g2-auxiliary-protocol-v1"
G2_EVENT_NAMES = (
    "ownership_change",
    "army_change",
    "contact",
)


class BCV2G2ContractError(ValueError):
    """Raised when a G2 target, prediction, or mask violates its contract."""


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


@dataclass(frozen=True, slots=True)
class BCV2G2TargetSchema:
    """Versioned description of the auxiliary target fields.

    ``event_horizon`` and ``home_risk_horizon`` count strictly future turns.
    A target at turn ``t`` therefore never includes an event recorded at turn
    ``t`` itself.  This makes the target definition independent of the model's
    current observation and keeps event prediction causal at inference time.
    """

    schema: str = BCV2_G2_TARGET_SCHEMA
    version: int = BCV2_G2_TARGET_SCHEMA_VERSION
    value_field: str = "terminal_outcome"
    event_fields: tuple[str, ...] = G2_EVENT_NAMES
    event_horizon: int = 8
    home_risk_field: str = "home_lost"
    home_risk_horizon: int = 8

    def __post_init__(self) -> None:
        if self.schema != BCV2_G2_TARGET_SCHEMA:
            raise BCV2G2ContractError("g2_target_schema_mismatch")
        if self.version != BCV2_G2_TARGET_SCHEMA_VERSION:
            raise BCV2G2ContractError("g2_target_schema_version_mismatch")
        if not isinstance(self.value_field, str) or not self.value_field:
            raise BCV2G2ContractError("invalid_g2_value_field")
        if self.event_fields != G2_EVENT_NAMES:
            raise BCV2G2ContractError("g2_event_field_order_mismatch")
        if type(self.event_horizon) is not int or self.event_horizon < 1:
            raise BCV2G2ContractError("invalid_g2_event_horizon")
        if not isinstance(self.home_risk_field, str) or not self.home_risk_field:
            raise BCV2G2ContractError("invalid_g2_home_risk_field")
        if type(self.home_risk_horizon) is not int or self.home_risk_horizon < 1:
            raise BCV2G2ContractError("invalid_g2_home_risk_horizon")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "version": self.version,
            "value_field": self.value_field,
            "event_fields": list(self.event_fields),
            "event_horizon": self.event_horizon,
            "home_risk_field": self.home_risk_field,
            "home_risk_horizon": self.home_risk_horizon,
            "causality": "targets_use_future_labels_only",
            "input_target_separation": "required",
        }

    @property
    def fingerprint(self) -> str:
        return sha256(_canonical_bytes(self.to_dict())).hexdigest()

    @property
    def target_fields(self) -> frozenset[str]:
        return frozenset(
            (
                self.schema,
                "version",
                self.value_field,
                *self.event_fields,
                self.home_risk_field,
            )
        )


DEFAULT_BCV2_G2_TARGET_SCHEMA = BCV2G2TargetSchema()


def _finite_array(value: Any, name: str) -> jnp.ndarray:
    result = jnp.asarray(value, dtype=jnp.float32)
    if not bool(jnp.all(jnp.isfinite(result))):
        raise BCV2G2ContractError(f"non_finite_{name}")
    return result


def _binary_array(value: Any, name: str) -> jnp.ndarray:
    result = _finite_array(value, name)
    values = np.asarray(result)
    if not np.all(np.logical_or(values == 0.0, values == 1.0)):
        raise BCV2G2ContractError(f"non_binary_{name}")
    return result


def _target_array(value: Any, name: str) -> jnp.ndarray:
    result = _finite_array(value, name)
    if bool(jnp.any(result < 0.0)) or bool(jnp.any(result > 1.0)):
        raise BCV2G2ContractError(f"out_of_range_{name}")
    return result


@dataclass(frozen=True, slots=True)
class BCV2G2TargetBatch:
    """Auxiliary targets and independent masks for one chronological view."""

    schema: BCV2G2TargetSchema
    value_target: Any
    value_mask: Any
    event_target: Any
    event_mask: Any
    home_risk_target: Any
    home_risk_mask: Any
    sample_key: tuple[str, int, str] | None = None

    def __post_init__(self) -> None:
        value_target = _target_array(self.value_target, "value_target")
        value_mask = _binary_array(self.value_mask, "value_mask")
        event_target = _target_array(self.event_target, "event_target")
        event_mask = _binary_array(self.event_mask, "event_mask")
        home_target = _target_array(self.home_risk_target, "home_risk_target")
        home_mask = _binary_array(self.home_risk_mask, "home_risk_mask")
        if value_target.ndim != 1 or value_mask.shape != value_target.shape:
            raise BCV2G2ContractError("g2_value_target_mask_shape_mismatch")
        if event_target.ndim != 2 or event_target.shape[1] != len(self.schema.event_fields):
            raise BCV2G2ContractError("g2_event_target_shape_mismatch")
        if event_mask.shape != event_target.shape:
            raise BCV2G2ContractError("g2_event_target_mask_shape_mismatch")
        if home_target.ndim != 1 or home_mask.shape != home_target.shape:
            raise BCV2G2ContractError("g2_home_risk_target_mask_shape_mismatch")
        if value_target.shape[0] != event_target.shape[0] or value_target.shape != home_target.shape:
            raise BCV2G2ContractError("g2_target_length_mismatch")
        if self.sample_key is not None:
            if (
                not isinstance(self.sample_key, tuple)
                or len(self.sample_key) != 3
                or not isinstance(self.sample_key[0], str)
                or type(self.sample_key[1]) is not int
                or not isinstance(self.sample_key[2], str)
            ):
                raise BCV2G2ContractError("invalid_g2_sample_key")

        # Store normalized JAX arrays so callers cannot accidentally mix a
        # mask dtype or a host integer array into the loss contract.
        object.__setattr__(self, "value_target", value_target)
        object.__setattr__(self, "value_mask", value_mask)
        object.__setattr__(self, "event_target", event_target)
        object.__setattr__(self, "event_mask", event_mask)
        object.__setattr__(self, "home_risk_target", home_target)
        object.__setattr__(self, "home_risk_mask", home_mask)

    @property
    def length(self) -> int:
        return int(self.value_target.shape[0])

    @property
    def schema_fingerprint(self) -> str:
        return self.schema.fingerprint

    def to_dict(self) -> dict[str, Any]:
        """Return metadata only; target values stay out of manifests by default."""

        return {
            "schema": self.schema.schema,
            "schema_version": self.schema.version,
            "schema_fingerprint": self.schema.fingerprint,
            "length": self.length,
            "event_names": list(self.schema.event_fields),
            "event_horizon": self.schema.event_horizon,
            "home_risk_horizon": self.schema.home_risk_horizon,
            "sample_key": list(self.sample_key) if self.sample_key else None,
        }


def _optional_binary(record: Mapping[str, Any], field: str) -> int | None:
    value = record.get(field)
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if not math.isfinite(float(value)) or float(value) not in (0.0, 1.0):
            raise BCV2G2ContractError(f"invalid_g2_binary_label:{field}")
        return int(value)
    raise BCV2G2ContractError(f"invalid_g2_binary_label:{field}")


def _optional_outcome(record: Mapping[str, Any], field: str) -> float | None:
    value = record.get(field)
    if value is None:
        return None
    if isinstance(value, bool):
        return float(value)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise BCV2G2ContractError(f"invalid_g2_value_label:{field}")
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise BCV2G2ContractError(f"invalid_g2_value_label:{field}")
    return value


def _validate_label_sequence(
    records: Sequence[Mapping[str, Any]], schema: BCV2G2TargetSchema
) -> None:
    previous_turn = -1
    for record in records:
        if not isinstance(record, Mapping):
            raise BCV2G2ContractError("invalid_g2_label_record")
        if record.get("schema") != schema.schema or record.get("version") != schema.version:
            raise BCV2G2ContractError("g2_label_schema_mismatch")
        turn = record.get("turn")
        if type(turn) is not int or turn != previous_turn + 1:
            raise BCV2G2ContractError("g2_label_turn_discontinuity")
        previous_turn = turn


def _future_window_target(
    records: Sequence[Mapping[str, Any]],
    *,
    start: int,
    stop: int,
    field: str,
) -> tuple[float, float]:
    """Return an event target only when the available window is complete.

    A window shortened by the end of an episode is still a valid, observable
    suffix (the target means "in the next available turns").  In contrast,
    an explicit ``None`` inside that suffix censors the task: treating known
    zeros as a negative target would leak an unjustified conclusion from the
    missing future label.
    """

    values = tuple(_optional_binary(records[index], field) for index in range(start, stop))
    if not values or any(value is None for value in values):
        return 0.0, 0.0
    return float(any(values)), 1.0


def build_bcv2_g2_targets(
    label_records: Iterable[Mapping[str, Any]],
    *,
    schema: BCV2G2TargetSchema = DEFAULT_BCV2_G2_TARGET_SCHEMA,
    sample_key: tuple[str, int, str] | None = None,
) -> BCV2G2TargetBatch:
    """Build targets from labels without constructing or changing model inputs.

    ``label_records`` is a supervision side channel.  It may contain terminal
    or future event labels that are unavailable at inference time; those
    fields are never returned as observations and never inspected by a model
    input builder.  Event and home-risk targets at turn ``t`` inspect only
    records ``t + 1`` through ``t + horizon``.  Missing future labels are
    censored with mask zero rather than guessed as negative.
    """

    if not isinstance(schema, BCV2G2TargetSchema):
        raise BCV2G2ContractError("invalid_g2_target_schema")
    records = tuple(label_records)
    if not records:
        raise BCV2G2ContractError("empty_g2_label_sequence")
    _validate_label_sequence(records, schema)

    # Validate every label, including the terminal frame.  A malformed label
    # must not escape validation merely because no later prediction window
    # happens to consume it.
    for record in records:
        _optional_outcome(record, schema.value_field)
        for field in schema.event_fields:
            _optional_binary(record, field)
        _optional_binary(record, schema.home_risk_field)

    outcomes = tuple(_optional_outcome(record, schema.value_field) for record in records)
    known_outcomes = tuple(value for value in outcomes if value is not None)
    if known_outcomes and any(value != known_outcomes[0] for value in known_outcomes[1:]):
        raise BCV2G2ContractError("inconsistent_g2_terminal_outcome")

    length = len(records)
    value_target = np.zeros((length,), dtype=np.float32)
    value_mask = np.zeros((length,), dtype=np.float32)
    if known_outcomes:
        value_target[:] = known_outcomes[0]
        value_mask[:] = 1.0

    event_target = np.zeros((length, len(schema.event_fields)), dtype=np.float32)
    event_mask = np.zeros_like(event_target)
    for index in range(length):
        start = index + 1
        stop = min(length, start + schema.event_horizon)
        for event_index, field in enumerate(schema.event_fields):
            target, mask = _future_window_target(
                records, start=start, stop=stop, field=field
            )
            event_target[index, event_index] = target
            event_mask[index, event_index] = mask

    home_target = np.zeros((length,), dtype=np.float32)
    home_mask = np.zeros((length,), dtype=np.float32)
    for index in range(length):
        start = index + 1
        stop = min(length, start + schema.home_risk_horizon)
        target, mask = _future_window_target(
            records, start=start, stop=stop, field=schema.home_risk_field
        )
        home_target[index] = target
        home_mask[index] = mask

    return BCV2G2TargetBatch(
        schema=schema,
        value_target=jnp.asarray(value_target),
        value_mask=jnp.asarray(value_mask),
        event_target=jnp.asarray(event_target),
        event_mask=jnp.asarray(event_mask),
        home_risk_target=jnp.asarray(home_target),
        home_risk_mask=jnp.asarray(home_mask),
        sample_key=sample_key,
    )


def strip_bcv2_g2_target_fields(
    record: Mapping[str, Any],
    *,
    schema: BCV2G2TargetSchema = DEFAULT_BCV2_G2_TARGET_SCHEMA,
) -> dict[str, Any]:
    """Return an input view with every G2 supervision field removed.

    This is a defensive adapter for synthetic/integration tests.  It does not
    infer or replace hidden state, and it leaves the caller's mapping intact.
    Existing BC-v1 observation tensorization remains the source of truth for
    model inputs.
    """

    if not isinstance(record, Mapping):
        raise BCV2G2ContractError("invalid_g2_input_record")
    return {
        key: value for key, value in record.items() if key not in schema.target_fields
    }


@dataclass(frozen=True, slots=True)
class BCV2G2AuxiliaryPredictions:
    """Mock model outputs expected by the G2 auxiliary loss."""

    value_prediction: Any
    event_logits: Any
    home_risk_logits: Any


@dataclass(frozen=True, slots=True)
class BCV2G2AuxiliaryLoss:
    """Loss values plus raw denominators for auditability."""

    total: Any
    value: Any
    event: Any
    home_risk: Any
    value_numerator: Any
    value_denominator: Any
    event_numerator: Any
    event_denominator: Any
    home_risk_numerator: Any
    home_risk_denominator: Any


def _masked_mean(values: Any, mask: Any, name: str) -> tuple[Any, Any, Any]:
    values = _finite_array(values, f"{name}_values")
    mask = _binary_array(mask, f"{name}_mask")
    if values.shape != mask.shape:
        raise BCV2G2ContractError(f"g2_{name}_mask_shape_mismatch")
    numerator = jnp.sum(values * mask)
    denominator = jnp.sum(mask)
    return numerator / jnp.maximum(denominator, 1.0), numerator, denominator


def _binary_cross_entropy(logits: Any, targets: Any) -> Any:
    # Stable BCE with logits; target validation happens before this function.
    return jnp.maximum(logits, 0.0) - logits * targets + jnp.log1p(
        jnp.exp(-jnp.abs(logits))
    )


def bcv2_g2_auxiliary_loss(
    predictions: BCV2G2AuxiliaryPredictions,
    targets: BCV2G2TargetBatch,
    *,
    value_weight: float = 1.0,
    event_weight: float = 1.0,
    home_risk_weight: float = 1.0,
) -> BCV2G2AuxiliaryLoss:
    """Compute only G2 auxiliary losses under an explicit mask contract.

    Every task uses its own raw mask denominator.  A task with no valid labels
    contributes zero (safe denominator one) rather than contaminating the
    total with a guessed label.  This function does not call ``bcv1_loss`` and
    cannot alter BC-v1's candidate, FREE_ACTION, or value loss.
    """

    if not isinstance(predictions, BCV2G2AuxiliaryPredictions):
        raise BCV2G2ContractError("invalid_g2_predictions")
    if not isinstance(targets, BCV2G2TargetBatch):
        raise BCV2G2ContractError("invalid_g2_targets")
    for name, weight in (
        ("value", value_weight),
        ("event", event_weight),
        ("home_risk", home_risk_weight),
    ):
        if not isinstance(weight, (int, float)) or not math.isfinite(float(weight)) or float(weight) < 0.0:
            raise BCV2G2ContractError(f"invalid_g2_{name}_weight")

    value_prediction = _finite_array(predictions.value_prediction, "value_prediction")
    if value_prediction.shape != targets.value_target.shape:
        raise BCV2G2ContractError("g2_value_prediction_shape_mismatch")
    event_logits = _finite_array(predictions.event_logits, "event_logits")
    if event_logits.shape != targets.event_target.shape:
        raise BCV2G2ContractError("g2_event_prediction_shape_mismatch")
    home_logits = _finite_array(predictions.home_risk_logits, "home_risk_logits")
    if home_logits.shape != targets.home_risk_target.shape:
        raise BCV2G2ContractError("g2_home_risk_prediction_shape_mismatch")

    value_error = (value_prediction - targets.value_target) ** 2
    value, value_numerator, value_denominator = _masked_mean(
        value_error, targets.value_mask, "value"
    )
    event_error = _binary_cross_entropy(event_logits, targets.event_target)
    event, event_numerator, event_denominator = _masked_mean(
        event_error, targets.event_mask, "event"
    )
    home_error = _binary_cross_entropy(home_logits, targets.home_risk_target)
    home_risk, home_numerator, home_denominator = _masked_mean(
        home_error, targets.home_risk_mask, "home_risk"
    )
    total = (
        float(value_weight) * value
        + float(event_weight) * event
        + float(home_risk_weight) * home_risk
    )
    if not bool(jnp.isfinite(total)):
        raise BCV2G2ContractError("non_finite_g2_auxiliary_loss")
    return BCV2G2AuxiliaryLoss(
        total=total,
        value=value,
        event=event,
        home_risk=home_risk,
        value_numerator=value_numerator,
        value_denominator=value_denominator,
        event_numerator=event_numerator,
        event_denominator=event_denominator,
        home_risk_numerator=home_numerator,
        home_risk_denominator=home_denominator,
    )


__all__ = [
    "BCV2_G2_PROTOCOL_ID",
    "BCV2_G2_TARGET_SCHEMA",
    "BCV2_G2_TARGET_SCHEMA_VERSION",
    "BCV2G2AuxiliaryLoss",
    "BCV2G2AuxiliaryPredictions",
    "BCV2G2ContractError",
    "BCV2G2TargetBatch",
    "BCV2G2TargetSchema",
    "DEFAULT_BCV2_G2_TARGET_SCHEMA",
    "G2_EVENT_NAMES",
    "bcv2_g2_auxiliary_loss",
    "build_bcv2_g2_targets",
    "strip_bcv2_g2_target_fields",
]
