"""Run the frozen 20-seed BC-v1 online safety smoke without training."""

from __future__ import annotations

import argparse
import json

import jax

from wrmbot.ml import BCV1Model, BCV1Policy, bcv1_parameter_sha256
from wrmbot.rules import (
    CANDIDATE_RUNTIME_CONTRACT_ID,
    CANDIDATE_RUNTIME_CONTRACT_SHA256,
)
from wrmbot.simulator import (
    ExpanderPolicy,
    FixedRulePolicy,
    HunterPolicy,
    SimulatorConfig,
    run_paired_tournament,
)


OPPONENTS = (
    ("FixedRule", FixedRulePolicy),
    ("Hunter", HunterPolicy),
    ("Expander", ExpanderPolicy),
)


def _summary(result: object) -> dict:
    return {
        "games": result.games,
        "seeds": result.seeds,
        "mask_mismatches": result.mask_mismatches,
        "illegal_actions": result.illegal_actions,
        "no_legal_action_frames": result.no_legal_action_frames,
        "executor_fallbacks": result.executor_fallbacks,
        "requested_passes": result.requested_passes,
        "executed_moves": result.executed_moves,
        "model_errors": result.model_errors,
        "termination_reasons": result.termination_reasons,
        "trajectory_sha256": result.trajectory_sha256,
    }


def run_safety_smoke(
    *,
    seed_start: int = 0,
    seed_count: int = 20,
    bootstrap_samples: int = 100,
) -> dict:
    if seed_start < 0 or seed_count < 1:
        raise ValueError("seed range must be non-negative and non-empty")
    model = BCV1Model(hidden=32, key=jax.random.PRNGKey(0))
    config = SimulatorConfig(grid_dims=(6, 6), truncation=8, pool_size=1)
    seeds = range(seed_start, seed_start + seed_count)
    opponents = {}
    for name, factory in OPPONENTS:
        paired = run_paired_tournament(
            seeds,
            lambda model=model: BCV1Policy(model, policy_id="bc-v1-smoke"),
            factory,
            config=config,
            bootstrap_samples=bootstrap_samples,
        )
        opponents[name] = _summary(paired)
    return {
        "schema": 1,
        "purpose": "online_safety_only_not_strength",
        "model": {
            "name": "BC-v1",
            "spatial_hidden": 32,
            "gru_hidden": 32,
            "parameter_sha256": bcv1_parameter_sha256(model),
        },
        "protocol": {
            "candidate_runtime_contract": CANDIDATE_RUNTIME_CONTRACT_ID,
            "candidate_runtime_contract_sha256": (
                CANDIDATE_RUNTIME_CONTRACT_SHA256
            ),
            "seed_start": seed_start,
            "seed_count": seed_count,
            "grid_dims": [6, 6],
            "truncation": 8,
            "side_swap": True,
        },
        "crashes": 0,
        "opponents": opponents,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--seed-count", type=int, default=20)
    parser.add_argument("--bootstrap-samples", type=int, default=100)
    args = parser.parse_args()
    report = run_safety_smoke(
        seed_start=args.seed_start,
        seed_count=args.seed_count,
        bootstrap_samples=args.bootstrap_samples,
    )
    print(json.dumps(report, ensure_ascii=True, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
