"""Read-only BC-v1 checkpoint binding and controlled relay suite.

This module loads an already-produced checkpoint and never selects a checkpoint,
reads a dataset slice, or writes into a training run.  The evaluator owns only
the explicitly supplied report directory.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Callable, Mapping

import jax

from wrmbot.contact_eval import (
    PolicyFactory,
    execute_relay_experiment,
)
from wrmbot.rules import (
    CANDIDATE_RUNTIME_CONTRACT_ID,
    CANDIDATE_RUNTIME_CONTRACT_SHA256,
)
from wrmbot.simulator import SimulatorConfig
from wrmbot.ml.bcv1 import BCV1Model, load_bcv1_checkpoint
from wrmbot.ml.policy_v1 import BCV1Policy
from wrmbot.ml.sequence import canonical_json_bytes


BCV1_RELAY_BINDING_SCHEMA = "wrmbot.bcv1-relay.binding.v1"
BCV1_RELAY_SUMMARY_SCHEMA = "wrmbot.bcv1-relay.summary.v1"


class BCV1RelayBindingError(ValueError):
    """Raised when a checkpoint is not exactly bound to the requested run."""


def _sha(path: Path, reason: str) -> str:
    try:
        return sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        raise BCV1RelayBindingError(reason) from exc


def _read_canonical_json(path: Path, reason: str) -> dict[str, Any]:
    try:
        raw = path.read_bytes()
        value = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise BCV1RelayBindingError(reason) from exc
    if not isinstance(value, dict) or raw != canonical_json_bytes(value):
        raise BCV1RelayBindingError(reason)
    return value


def _sha256_text(value: str, reason: str) -> str:
    if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise BCV1RelayBindingError(reason)
    return value


def _runtime_model_config(training_config: Mapping[str, Any]) -> dict[str, int]:
    """Extract the checkpoint constructor config from a frozen run config.

    Formal run manifests bind the complete training protocol under ``config``;
    relay loading still needs only the model seed and recurrent width.  Keep
    the compact ``hidden``/``seed`` shape supported for synthetic fixtures.
    """

    if type(training_config.get("hidden")) is int and type(training_config.get("seed")) is int:
        return {
            "hidden": int(training_config["hidden"]),
            "seed": int(training_config["seed"]),
        }
    model_initialization = training_config.get("model_initialization")
    if not isinstance(model_initialization, Mapping):
        raise BCV1RelayBindingError("bcv1_model_config_missing_hidden_or_seed")
    hidden = model_initialization.get("gru_hidden")
    seed = training_config.get("seed")
    if type(hidden) is not int or type(seed) is not int:
        raise BCV1RelayBindingError("bcv1_model_config_missing_hidden_or_seed")
    return {"hidden": int(hidden), "seed": int(seed)}


@dataclass(frozen=True, slots=True)
class BCV1RelayBinding:
    """All immutable values that must match before a BC-v1 relay can run."""

    checkpoint: Path
    run_manifest: Path
    generation_manifest: Path
    expected_generation: str
    expected_public_commit: str
    expected_code_sha256: str
    expected_model_config: Mapping[str, Any]
    expected_candidate_contract: str = CANDIDATE_RUNTIME_CONTRACT_ID
    expected_candidate_contract_sha256: str = CANDIDATE_RUNTIME_CONTRACT_SHA256


@dataclass(frozen=True, slots=True)
class LoadedBCV1RelayCheckpoint:
    model: BCV1Model
    binding: BCV1RelayBinding
    checkpoint_sha256: str
    run_manifest_sha256: str
    generation_manifest_sha256: str
    metadata: dict[str, Any]

    @property
    def policy_factory(self) -> PolicyFactory:
        """Return fresh stateful policies sharing immutable model parameters."""

        model = self.model

        def factory() -> BCV1Policy:
            return BCV1Policy(model, policy_id="bc-v1")

        return factory


def load_bcv1_relay_checkpoint(
    binding: BCV1RelayBinding,
) -> LoadedBCV1RelayCheckpoint:
    """Validate and load one generation without touching training state."""

    checkpoint = binding.checkpoint
    run_manifest_path = binding.run_manifest
    generation_manifest_path = binding.generation_manifest
    if not checkpoint.is_file() or not run_manifest_path.is_file() or not generation_manifest_path.is_file():
        raise BCV1RelayBindingError("missing_bcv1_relay_binding_file")
    if binding.expected_candidate_contract != CANDIDATE_RUNTIME_CONTRACT_ID:
        raise BCV1RelayBindingError("candidate_contract_runtime_id_mismatch")
    if binding.expected_candidate_contract_sha256 != CANDIDATE_RUNTIME_CONTRACT_SHA256:
        raise BCV1RelayBindingError("candidate_contract_runtime_sha256_mismatch")
    expected_code_sha256 = _sha256_text(
        binding.expected_code_sha256, "invalid_expected_code_sha256"
    )
    if (
        len(binding.expected_public_commit) != 40
        or any(char not in "0123456789abcdef" for char in binding.expected_public_commit)
    ):
        raise BCV1RelayBindingError("invalid_expected_public_commit")
    if not binding.expected_generation.startswith("generation-"):
        raise BCV1RelayBindingError("invalid_expected_generation")

    run_manifest = _read_canonical_json(run_manifest_path, "invalid_bcv1_run_manifest")
    generation_manifest = _read_canonical_json(
        generation_manifest_path, "invalid_bcv1_generation_manifest"
    )
    if (
        run_manifest.get("formal") is not True
        or run_manifest.get("synthetic") is not False
    ):
        raise BCV1RelayBindingError("bcv1_relay_requires_formal_checkpoint_manifest")
    if run_manifest.get("public_commit") != binding.expected_public_commit:
        raise BCV1RelayBindingError("bcv1_public_commit_mismatch")
    if run_manifest.get("trainer_code_fingerprint") != expected_code_sha256:
        raise BCV1RelayBindingError("bcv1_code_sha256_mismatch")
    if run_manifest.get("config") != dict(binding.expected_model_config):
        raise BCV1RelayBindingError("bcv1_model_config_mismatch")
    if (
        run_manifest.get("candidate_runtime_contract")
        != binding.expected_candidate_contract
        or run_manifest.get("candidate_runtime_contract_sha256")
        != binding.expected_candidate_contract_sha256
    ):
        raise BCV1RelayBindingError("bcv1_candidate_contract_mismatch")
    fingerprint_payload = dict(run_manifest)
    actual_config_fingerprint = fingerprint_payload.pop("training_config_fingerprint", None)
    if (
        not isinstance(actual_config_fingerprint, str)
        or sha256(canonical_json_bytes(fingerprint_payload)).hexdigest()
        != actual_config_fingerprint
    ):
        raise BCV1RelayBindingError("bcv1_training_config_fingerprint_mismatch")

    generation_dir = generation_manifest_path.parent
    expected_model_path = generation_dir / "model.eqx"
    try:
        if checkpoint.resolve() != expected_model_path.resolve():
            raise BCV1RelayBindingError("bcv1_checkpoint_generation_path_mismatch")
    except OSError as exc:
        raise BCV1RelayBindingError("bcv1_checkpoint_generation_path_mismatch") from exc
    if (
        generation_manifest.get("schema") != 1
        or generation_manifest.get("generation") != binding.expected_generation
    ):
        raise BCV1RelayBindingError("bcv1_generation_mismatch")
    checkpoint_sha256 = _sha(checkpoint, "missing_bcv1_checkpoint")
    if generation_manifest.get("model_sha256") != checkpoint_sha256:
        raise BCV1RelayBindingError("bcv1_checkpoint_sha256_mismatch")
    for filename, key in (
        ("optimizer.eqx", "optimizer_sha256"),
        ("sequence-plan.json", "sequence_plan_sha256"),
        ("training-state.json", "state_sha256"),
    ):
        path = generation_dir / filename
        if not path.is_file() or generation_manifest.get(key) != _sha(path, "incomplete_bcv1_generation"):
            raise BCV1RelayBindingError("bcv1_generation_hash_mismatch")

    state = _read_canonical_json(generation_dir / "training-state.json", "invalid_bcv1_training_state")
    if (
        state.get("run_manifest_sha256") != _sha(run_manifest_path, "missing_bcv1_run_manifest")
        or state.get("training_config_fingerprint") != actual_config_fingerprint
        or state.get("trainer_code_fingerprint") != expected_code_sha256
        or state.get("sequence_plan_sha256") != generation_manifest.get("sequence_plan_sha256")
    ):
        raise BCV1RelayBindingError("bcv1_generation_state_binding_mismatch")

    config = _runtime_model_config(binding.expected_model_config)
    hidden = config["hidden"]
    seed = config["seed"]
    try:
        template = BCV1Model(hidden=hidden, key=jax.random.PRNGKey(seed))
        model = load_bcv1_checkpoint(template, checkpoint)
    except Exception as exc:
        raise BCV1RelayBindingError("invalid_bcv1_checkpoint") from exc
    metadata = {
        "binding_schema": BCV1_RELAY_BINDING_SCHEMA,
        "checkpoint_sha256": checkpoint_sha256,
        "generation": binding.expected_generation,
        "public_commit": binding.expected_public_commit,
        "code_sha256": expected_code_sha256,
        "candidate_runtime_contract": binding.expected_candidate_contract,
        "candidate_runtime_contract_sha256": binding.expected_candidate_contract_sha256,
        "model_config": config,
    }
    return LoadedBCV1RelayCheckpoint(
        model,
        binding,
        checkpoint_sha256,
        _sha(run_manifest_path, "missing_bcv1_run_manifest"),
        _sha(generation_manifest_path, "missing_bcv1_generation_manifest"),
        metadata,
    )


def run_bcv1_relay_suite(
    output_dir: str | Path,
    *,
    seeds: tuple[int, ...],
    bcv1_factory: PolicyFactory,
    reference_factories: Mapping[str, PolicyFactory],
    switch_spec: Any,
    config: SimulatorConfig,
    repetitions: int,
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    """Run the same seed/side relay schedule against each reference policy."""

    if not reference_factories:
        raise ValueError("reference_factories_must_not_be_empty")
    output = Path(output_dir)
    comparisons: dict[str, Any] = {}
    for reference_id, reference_factory in sorted(reference_factories.items()):
        comparison_dir = output / reference_id.replace("/", "-").replace("\\", "-")
        comparisons[reference_id] = execute_relay_experiment(
            comparison_dir,
            seeds=seeds,
            expert_factory=reference_factory,
            bc_factory=bcv1_factory,
            opponent_factory=reference_factory,
            opponent_label=reference_id,
            policy_labels=(reference_id, "bc-v1"),
            switch_spec=switch_spec,
            config=config,
            repetitions=repetitions,
            provenance={
                **dict(provenance),
                "comparison_reference": reference_id,
                "checkpoint_selection_affected": False,
            },
        )
    summary = {
        "schema": BCV1_RELAY_SUMMARY_SCHEMA,
        "protocol": {
            "kind": "bcv1_pairwise_relay",
            "seeds": list(seeds),
            "repetitions": repetitions,
            "side_swap": True,
            "switch": switch_spec.as_dict(),
            "comparisons": sorted(reference_factories),
            "checkpoint_selection_affected": False,
            "holdout_or_test_data_read": False,
        },
        "provenance": dict(provenance),
        "comparisons": {
            reference_id: {
                "summary_path": str(
                    (Path(reference_id.replace("/", "-").replace("\\", "-")) / "summary.json")
                ),
                "summary": value,
            }
            for reference_id, value in comparisons.items()
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_bytes(canonical_json_bytes(summary))
    return summary


__all__ = [
    "BCV1_RELAY_BINDING_SCHEMA",
    "BCV1_RELAY_SUMMARY_SCHEMA",
    "BCV1RelayBinding",
    "BCV1RelayBindingError",
    "LoadedBCV1RelayCheckpoint",
    "load_bcv1_relay_checkpoint",
    "run_bcv1_relay_suite",
]
