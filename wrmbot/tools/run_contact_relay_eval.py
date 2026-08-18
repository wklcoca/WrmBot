"""Run controlled opening/contact relays without reading training or holdout data."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from typing import Callable

from wrmbot.contact_eval import (
    BalanceCriteria,
    SwitchSpec,
    execute_relay_experiment,
    execute_snapshot_experiment,
    extract_balanced_contact_snapshots,
)
from wrmbot.bcv1_relay import (
    BCV1RelayBinding,
    load_bcv1_relay_checkpoint,
    run_bcv1_relay_suite,
)
from wrmbot.simulator import (
    ExpanderPolicy,
    FixedRulePolicy,
    HunterPolicy,
    SimulatorConfig,
)


def _expert_factory(name: str) -> Callable:
    factories = {
        "fixed-rule": FixedRulePolicy,
        "hunter": HunterPolicy,
        "expander": ExpanderPolicy,
    }
    if name in factories:
        return factories[name]
    raise ValueError(f"unknown expert: {name}")


def _bc_factory(checkpoint: Path, manifest: Path | None) -> tuple[Callable, dict]:
    from wrmbot.ml import BCPolicy

    policy = BCPolicy.from_checkpoint(
        checkpoint,
        manifest=manifest,
        policy_id="bc-v0",
    )
    provenance = {
        "bc_v0_checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
        "checkpoint_manifest_sha256": (
            sha256(manifest.read_bytes()).hexdigest()
            if manifest is not None
            else None
        ),
    }
    return (
        lambda: BCPolicy(
            policy.model,
            policy_id=policy.policy_id,
            pipeline=policy.pipeline,
            executor=policy.executor,
        ),
        provenance,
    )


def _config(args: argparse.Namespace) -> SimulatorConfig:
    return SimulatorConfig(
        grid_dims=(args.rows, args.cols),
        truncation=args.truncation,
        pool_size=1,
    )


def _switch(args: argparse.Namespace) -> SwitchSpec:
    return SwitchSpec(
        mode=args.switch_mode,
        switch_turn=args.switch_turn,
        contact_window=(
            args.contact_window if args.switch_mode == "post_contact_window" else 0
        ),
    )


def _load_game_records(paths: list[Path]) -> list[dict]:
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            files.extend(sorted((path / "games").glob("*.json")))
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError(path)
    return [json.loads(path.read_text(encoding="utf-8")) for path in files]


def _load_expected_model_config(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid_bc_v1_model_config") from exc
    if not isinstance(value, dict):
        raise ValueError("invalid_bc_v1_model_config")
    return value


def _add_grid_arguments(parser: argparse.ArgumentParser, *, truncation: int) -> None:
    parser.add_argument("--rows", type=int, default=6)
    parser.add_argument("--cols", type=int, default=6)
    parser.add_argument("--truncation", type=int, default=truncation)


def _add_switch_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--switch-mode",
        choices=("fixed_turn", "first_contact", "post_contact_window"),
        default="fixed_turn",
    )
    parser.add_argument("--switch-turn", type=int, default=25)
    parser.add_argument("--contact-window", type=int, default=5)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    relay = subparsers.add_parser("relay", help="run the four BC-v0 relay groups")
    relay.add_argument("checkpoint", type=Path)
    relay.add_argument("output", type=Path)
    relay.add_argument("--manifest", type=Path)
    relay.add_argument(
        "--expert",
        choices=("fixed-rule", "hunter", "expander"),
        default="fixed-rule",
    )
    relay.add_argument("--seed-start", type=int, default=0)
    relay.add_argument("--seed-count", type=int, default=1)
    relay.add_argument("--repetitions", type=int, default=2)
    _add_grid_arguments(relay, truncation=80)
    _add_switch_arguments(relay)

    smoke = subparsers.add_parser("smoke", help="run a synthetic fixed-seed interface smoke")
    smoke.add_argument("output", type=Path)
    _add_grid_arguments(smoke, truncation=8)

    extract = subparsers.add_parser("extract", help="extract balanced first-contact snapshots")
    extract.add_argument("inputs", type=Path, nargs="+")
    extract.add_argument("--output", type=Path, required=True)
    extract.add_argument("--max-land-gap", type=int, default=3)
    extract.add_argument("--max-army-gap", type=int, default=10)
    extract.add_argument("--max-economy-ratio", type=float, default=1.35)

    snapshot = subparsers.add_parser("snapshot", help="branch policies from balanced snapshots")
    snapshot.add_argument("bundle", type=Path)
    snapshot.add_argument("checkpoint", type=Path)
    snapshot.add_argument("output", type=Path)
    snapshot.add_argument("--manifest", type=Path)
    snapshot.add_argument(
        "--teachers",
        default="fixed-rule,hunter,expander",
        help="comma-separated executable teacher adapters",
    )
    snapshot.add_argument(
        "--opponent",
        choices=("fixed-rule", "hunter", "expander"),
        default="fixed-rule",
    )
    snapshot.add_argument("--repetitions", type=int, default=2)
    _add_grid_arguments(snapshot, truncation=80)

    bcv1_relay = subparsers.add_parser(
        "bc-v1-relay",
        help="run read-only BC-v1 relays against executable references",
    )
    bcv1_relay.add_argument("output", type=Path)
    bcv1_relay.add_argument("--bc-v1-checkpoint", type=Path, required=True)
    bcv1_relay.add_argument("--bc-v1-run-manifest", type=Path, required=True)
    bcv1_relay.add_argument("--bc-v1-generation-manifest", type=Path, required=True)
    bcv1_relay.add_argument("--bc-v1-generation", required=True)
    bcv1_relay.add_argument("--bc-v1-public-commit", required=True)
    bcv1_relay.add_argument("--bc-v1-code-sha", required=True)
    bcv1_relay.add_argument("--bc-v1-model-config", type=Path, required=True)
    bcv1_relay.add_argument("--bc-v0-checkpoint", type=Path)
    bcv1_relay.add_argument("--bc-v0-manifest", type=Path)
    bcv1_relay.add_argument(
        "--references",
        default="bc-v0,fixed-rule,hunter,expander",
        help="comma-separated references; allowed: bc-v0,fixed-rule,hunter,expander",
    )
    bcv1_relay.add_argument("--seed-start", type=int, default=0)
    bcv1_relay.add_argument("--seed-count", type=int, default=1)
    bcv1_relay.add_argument("--repetitions", type=int, default=2)
    _add_grid_arguments(bcv1_relay, truncation=80)
    _add_switch_arguments(bcv1_relay)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "relay":
        if args.seed_start < 0 or args.seed_count < 1:
            parser.error("seed range must be non-negative and non-empty")
        bc_factory, provenance = _bc_factory(args.checkpoint, args.manifest)
        summary = execute_relay_experiment(
            args.output,
            seeds=range(args.seed_start, args.seed_start + args.seed_count),
            expert_factory=_expert_factory(args.expert),
            bc_factory=bc_factory,
            switch_spec=_switch(args),
            config=_config(args),
            repetitions=args.repetitions,
            provenance={
                **provenance,
                "expert_adapter": args.expert,
                "historical_600_games_included": False,
                "holdout_or_test_data_read": False,
            },
        )
    elif args.command == "smoke":
        summary = execute_relay_experiment(
            args.output,
            seeds=(0,),
            expert_factory=ExpanderPolicy,
            bc_factory=lambda: FixedRulePolicy(policy_id="synthetic-candidate-not-bc"),
            switch_spec=SwitchSpec(mode="fixed_turn", switch_turn=5),
            config=_config(args),
            repetitions=2,
            provenance={
                "purpose": "interface_smoke_only",
                "not_bc_strength_result": True,
                "historical_600_games_included": False,
                "holdout_or_test_data_read": False,
            },
        )
    elif args.command == "extract":
        bundle = extract_balanced_contact_snapshots(
            _load_game_records(args.inputs),
            criteria=BalanceCriteria(
                max_land_gap=args.max_land_gap,
                max_army_gap=args.max_army_gap,
                max_economy_ratio=args.max_economy_ratio,
            ),
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(bundle, ensure_ascii=True, separators=(",", ":"), sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        summary = {
            "snapshot_bundle_sha256": bundle["snapshot_bundle_sha256"],
            "snapshots": len(bundle["snapshots"]),
        }
    elif args.command == "snapshot":
        bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
        bc_factory, _ = _bc_factory(args.checkpoint, args.manifest)
        focal_factories = {"bc-v0": bc_factory}
        for teacher in filter(None, (item.strip() for item in args.teachers.split(","))):
            focal_factories[f"teacher:{teacher}"] = _expert_factory(teacher)
        summary = execute_snapshot_experiment(
            args.output,
            bundle,
            focal_factories=focal_factories,
            opponent_factory=_expert_factory(args.opponent),
            config=_config(args),
            repetitions=args.repetitions,
        )
    else:
        if args.seed_start < 0 or args.seed_count < 1:
            parser.error("seed range must be non-negative and non-empty")
        references = tuple(
            item.strip() for item in args.references.split(",") if item.strip()
        )
        allowed = {"bc-v0", "fixed-rule", "hunter", "expander"}
        if not references or any(item not in allowed for item in references):
            parser.error("references must be from bc-v0,fixed-rule,hunter,expander")
        if len(set(references)) != len(references):
            parser.error("references must be unique")
        if "bc-v0" in references and (
            args.bc_v0_checkpoint is None or args.bc_v0_manifest is None
        ):
            parser.error("bc-v0 reference requires --bc-v0-checkpoint and --bc-v0-manifest")
        binding = BCV1RelayBinding(
            checkpoint=args.bc_v1_checkpoint,
            run_manifest=args.bc_v1_run_manifest,
            generation_manifest=args.bc_v1_generation_manifest,
            expected_generation=args.bc_v1_generation,
            expected_public_commit=args.bc_v1_public_commit,
            expected_code_sha256=args.bc_v1_code_sha,
            expected_model_config=_load_expected_model_config(args.bc_v1_model_config),
        )
        loaded = load_bcv1_relay_checkpoint(binding)
        reference_factories: dict[str, Callable] = {}
        if "bc-v0" in references:
            bc_v0_factory, _ = _bc_factory(args.bc_v0_checkpoint, args.bc_v0_manifest)
            reference_factories["bc-v0"] = bc_v0_factory
        for reference in references:
            if reference != "bc-v0":
                reference_factories[reference] = _expert_factory(reference)
        summary = run_bcv1_relay_suite(
            args.output,
            seeds=tuple(range(args.seed_start, args.seed_start + args.seed_count)),
            bcv1_factory=loaded.policy_factory,
            reference_factories=reference_factories,
            switch_spec=_switch(args),
            config=_config(args),
            repetitions=args.repetitions,
            provenance={
                **loaded.metadata,
                "historical_600_games_included": False,
                "holdout_or_test_data_read": False,
                "checkpoint_selection_affected": False,
            },
        )
    print(json.dumps(summary, ensure_ascii=True, separators=(",", ":"), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
