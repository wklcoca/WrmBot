"""Run a deterministic small paired tournament for the BC-v0 diagnostic policy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from wrmbot.ml import BCPolicy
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
        "policy_a": result.policy_a,
        "policy_b": result.policy_b,
        "seeds": result.seeds,
        "games": result.games,
        "policy_a_wins": result.policy_a_wins,
        "policy_b_wins": result.policy_b_wins,
        "draws": result.draws,
        "policy_a_score": result.policy_a_score,
        "confidence_95": result.confidence_95,
        "truncated": result.truncated,
        "termination_reasons": result.termination_reasons,
        "executor_fallbacks": result.executor_fallbacks,
        "requested_passes": result.requested_passes,
        "executed_moves": result.executed_moves,
        "model_errors": result.model_errors,
        "no_legal_action_frames": result.no_legal_action_frames,
        "mask_mismatches": result.mask_mismatches,
        "illegal_actions": result.illegal_actions,
        "trajectory_sha256": result.trajectory_sha256,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--seed-count", type=int, default=20)
    parser.add_argument("--rows", type=int, default=6)
    parser.add_argument("--cols", type=int, default=6)
    parser.add_argument("--truncation", type=int, default=8)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    args = parser.parse_args()
    if args.seed_start < 0 or args.seed_count < 1:
        parser.error("seed range must be non-negative and non-empty")
    policy = BCPolicy.from_checkpoint(
        args.checkpoint,
        manifest=args.manifest,
        policy_id="bc-v0",
    )
    seeds = range(args.seed_start, args.seed_start + args.seed_count)
    config = SimulatorConfig(
        grid_dims=(args.rows, args.cols),
        truncation=args.truncation,
        pool_size=1,
    )
    result = {}
    for name, factory in OPPONENTS:
        paired = run_paired_tournament(
            seeds,
            lambda policy=policy: policy,
            factory,
            config=config,
            bootstrap_samples=args.bootstrap_samples,
        )
        result[name] = _summary(paired)
    print(json.dumps(result, ensure_ascii=True, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
