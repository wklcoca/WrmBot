"""Production single-frame BC-v0 model and weighted objective."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp

from .bc import (
    BCBatch,
    BCLoss,
    CANDIDATE_FEATURES,
    CELL_CHANNELS,
    GLOBAL_FEATURES,
    POSITION_CHANNELS,
)


BCV0_MODEL_CONFIG_VERSION = 1
LOSS_WEIGHTS = {
    "candidate": 1.0,
    "free_action": 1.0,
    "value": 0.25,
}


class BCV0Model(eqx.Module):
    """Small spatial residual policy used as the no-memory diagnostic model."""

    conv_in: eqx.nn.Conv2d
    conv_res1: eqx.nn.Conv2d
    conv_res2: eqx.nn.Conv2d
    global_proj: eqx.nn.Linear
    candidate_proj: eqx.nn.Linear
    interaction: eqx.nn.Linear
    candidate_head: eqx.nn.Linear
    action_head: eqx.nn.Conv2d
    value_head: eqx.nn.Linear
    hidden: int = eqx.field(static=True)

    def __init__(self, *, hidden: int = 32, key: Any):
        if type(hidden) is not int or hidden < 8:
            raise ValueError("hidden must be an integer of at least 8")
        keys = jax.random.split(key, 9)
        self.hidden = hidden
        self.conv_in = eqx.nn.Conv2d(
            CELL_CHANNELS + POSITION_CHANNELS,
            hidden,
            kernel_size=3,
            padding=1,
            key=keys[0],
        )
        self.conv_res1 = eqx.nn.Conv2d(
            hidden, hidden, kernel_size=3, padding=1, key=keys[1]
        )
        self.conv_res2 = eqx.nn.Conv2d(
            hidden, hidden, kernel_size=3, padding=1, key=keys[2]
        )
        self.global_proj = eqx.nn.Linear(
            GLOBAL_FEATURES, hidden, key=keys[3]
        )
        self.candidate_proj = eqx.nn.Linear(
            CANDIDATE_FEATURES, hidden, key=keys[4]
        )
        self.interaction = eqx.nn.Linear(hidden * 2, hidden, key=keys[5])
        self.candidate_head = eqx.nn.Linear(hidden, 1, key=keys[6])
        self.action_head = eqx.nn.Conv2d(
            hidden, 9, kernel_size=1, key=keys[7]
        )
        self.value_head = eqx.nn.Linear(hidden, 1, key=keys[8])

    def __call__(self, batch: BCBatch) -> tuple[Any, Any, Any]:
        board = jnp.concatenate(
            [batch.board, batch.board_positions], axis=1
        )

        def encode(value: Any, global_features: Any):
            spatial = jax.nn.tanh(self.conv_in(value))
            spatial = jax.nn.tanh(spatial + self.conv_res1(spatial))
            spatial = jax.nn.tanh(spatial + self.conv_res2(spatial))
            pooled = jnp.mean(spatial, axis=(1, 2))
            context = jax.nn.tanh(
                pooled + self.global_proj(global_features)
            )
            return spatial, context

        spatial, context = jax.vmap(encode)(board, batch.global_features)
        candidates = jax.vmap(jax.vmap(self.candidate_proj))(
            batch.candidate_features
        )
        broadcast_context = jnp.broadcast_to(
            context[:, None, :], candidates.shape
        )
        interactions = jax.vmap(jax.vmap(self.interaction))(
            jnp.concatenate([candidates, broadcast_context], axis=-1)
        )
        candidate_logits = jax.vmap(jax.vmap(self.candidate_head))(
            jax.nn.tanh(interactions)
        ).squeeze(-1)
        action_logits = jax.vmap(self.action_head)(spatial)
        values = jax.vmap(self.value_head)(context).squeeze(-1)
        return candidate_logits, action_logits, values


def bcv0_loss(model: BCV0Model, batch: BCBatch) -> BCLoss:
    candidate_logits, action_logits, values = model(batch)
    masked_candidates = jnp.where(
        batch.candidate_mask > 0, candidate_logits, -1e9
    )
    candidate_log_probs = jax.nn.log_softmax(masked_candidates)
    positive_mass = jnp.sum(
        jnp.where(
            batch.positive_mask > 0,
            jnp.exp(candidate_log_probs),
            0.0,
        ),
        axis=-1,
    )
    candidate = -jnp.mean(jnp.log(jnp.maximum(positive_mass, 1e-8)))

    flat_action_logits = jnp.where(
        batch.action_mask > 0, action_logits, -1e9
    ).reshape(action_logits.shape[0], -1)
    action_log_probs = jax.nn.log_softmax(flat_action_logits)
    action_targets = jnp.argmax(
        batch.action_target.reshape(batch.action_target.shape[0], -1),
        axis=-1,
    )
    selected = action_log_probs[
        jnp.arange(action_targets.shape[0]), action_targets
    ]
    free_weights = batch.free_action_target
    free_action = -jnp.sum(free_weights * selected) / jnp.maximum(
        jnp.sum(free_weights), 1.0
    )
    value = jnp.mean((values - batch.value_target) ** 2)
    total = (
        LOSS_WEIGHTS["candidate"] * candidate
        + LOSS_WEIGHTS["free_action"] * free_action
        + LOSS_WEIGHTS["value"] * value
    )
    return BCLoss(total, candidate, free_action, value)


@dataclass(frozen=True, slots=True)
class BCV0StepResult:
    model: BCV0Model
    optimizer_state: Any
    losses: BCLoss
    losses_finite: bool
    gradients_finite: bool
    parameters_finite: bool


def bcv0_train_step(
    model: BCV0Model,
    optimizer: Any,
    optimizer_state: Any,
    batch: BCBatch,
) -> BCV0StepResult:
    """Run one checked update; callers may JIT the outer training loop later."""

    def objective(value: BCV0Model):
        return bcv0_loss(value, batch).total

    before, gradients = eqx.filter_value_and_grad(objective)(model)
    gradient_leaves = jax.tree_util.tree_leaves(
        eqx.filter(gradients, eqx.is_array)
    )
    gradients_finite = all(
        bool(jnp.all(jnp.isfinite(item))) for item in gradient_leaves
    )
    updates, optimizer_state = optimizer.update(
        gradients, optimizer_state, eqx.filter(model, eqx.is_array)
    )
    model = eqx.apply_updates(model, updates)
    parameter_leaves = jax.tree_util.tree_leaves(
        eqx.filter(model, eqx.is_array)
    )
    parameters_finite = all(
        bool(jnp.all(jnp.isfinite(item))) for item in parameter_leaves
    )
    losses = bcv0_loss(model, batch)
    losses_finite = all(
        bool(jnp.isfinite(item))
        for item in (
            before,
            losses.total,
            losses.candidate,
            losses.free_action,
            losses.value,
        )
    )
    return BCV0StepResult(
        model,
        optimizer_state,
        losses,
        losses_finite,
        gradients_finite,
        parameters_finite,
    )
