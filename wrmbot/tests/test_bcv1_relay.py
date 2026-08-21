from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Any

import jax
import pytest

from wrmbot.bcv1_relay import (
    BCV1RelayBinding,
    BCV1RelayBindingError,
    load_bcv1_relay_checkpoint,
)
from wrmbot.ml import BCV1Model, save_bcv1_checkpoint
from wrmbot.ml.sequence import canonical_json_bytes
from wrmbot.rules import (
    CANDIDATE_RUNTIME_CONTRACT_ID,
    CANDIDATE_RUNTIME_CONTRACT_SHA256,
)


PUBLIC_COMMIT = "1" * 40
CODE_SHA = "2" * 64
GENERATION = "generation-0000-aaaaaaaaaaaaaaaa"
MODEL_CONFIG = {"hidden": 32, "seed": 0}
FORMAL_MODEL_CONFIG = {
    "model_initialization": {"gru_hidden": 32},
    "seed": 0,
}


def _sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _write_canonical(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json_bytes(value))


def _make_binding(tmp_path: Path, **changes: Any) -> BCV1RelayBinding:
    run_config = changes.pop("run_config", MODEL_CONFIG)
    run_dir = tmp_path / "run"
    generation_dir = run_dir / "generations" / GENERATION
    generation_dir.mkdir(parents=True)

    model_path = generation_dir / "model.eqx"
    save_bcv1_checkpoint(
        BCV1Model(hidden=32, key=jax.random.PRNGKey(MODEL_CONFIG["seed"])),
        model_path,
    )
    for name, content in (
        ("optimizer.eqx", b"synthetic optimizer"),
        ("sequence-plan.json", b"synthetic sequence plan\n"),
    ):
        (generation_dir / name).write_bytes(content)

    base_run = {
        "formal": True,
        "synthetic": False,
        "public_commit": PUBLIC_COMMIT,
        "trainer_code_fingerprint": CODE_SHA,
        "config": run_config,
        "candidate_runtime_contract": CANDIDATE_RUNTIME_CONTRACT_ID,
        "candidate_runtime_contract_sha256": CANDIDATE_RUNTIME_CONTRACT_SHA256,
    }
    base_run["training_config_fingerprint"] = sha256(
        canonical_json_bytes(base_run)
    ).hexdigest()
    run_path = run_dir / "run-manifest.json"
    _write_canonical(run_path, base_run)

    state_path = generation_dir / "training-state.json"
    state = {
        "run_manifest_sha256": _sha(run_path),
        "training_config_fingerprint": base_run["training_config_fingerprint"],
        "trainer_code_fingerprint": CODE_SHA,
        "sequence_plan_sha256": _sha(generation_dir / "sequence-plan.json"),
    }
    _write_canonical(state_path, state)
    generation = {
        "schema": 1,
        "generation": GENERATION,
        "model_sha256": _sha(model_path),
        "optimizer_sha256": _sha(generation_dir / "optimizer.eqx"),
        "sequence_plan_sha256": _sha(generation_dir / "sequence-plan.json"),
        "state_sha256": _sha(state_path),
    }
    generation_path = generation_dir / "generation-manifest.json"
    _write_canonical(generation_path, generation)

    values: dict[str, Any] = {
        "checkpoint": model_path,
        "run_manifest": run_path,
        "generation_manifest": generation_path,
        "expected_generation": GENERATION,
        "expected_public_commit": PUBLIC_COMMIT,
        "expected_code_sha256": CODE_SHA,
        "expected_model_config": MODEL_CONFIG,
    }
    values.update(changes)
    return BCV1RelayBinding(**values)


def test_synthetic_formal_shaped_checkpoint_loads(tmp_path: Path) -> None:
    loaded = load_bcv1_relay_checkpoint(_make_binding(tmp_path))
    assert loaded.metadata["generation"] == GENERATION
    assert loaded.metadata["candidate_runtime_contract"] == CANDIDATE_RUNTIME_CONTRACT_ID
    assert loaded.policy_factory().policy_id == "bc-v1"


def test_formal_training_config_derives_checkpoint_model_config(tmp_path: Path) -> None:
    binding = _make_binding(
        tmp_path,
        run_config=FORMAL_MODEL_CONFIG,
        expected_model_config=FORMAL_MODEL_CONFIG,
    )
    loaded = load_bcv1_relay_checkpoint(binding)
    assert loaded.metadata["model_config"] == {"hidden": 32, "seed": 0}


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("expected_model_config", {"hidden": 64, "seed": 0}, "bcv1_model_config_mismatch"),
        ("expected_candidate_contract", "wrong-contract", "candidate_contract_runtime_id_mismatch"),
        ("expected_generation", "generation-0001-bbbbbbbbbbbbbbbb", "bcv1_generation_mismatch"),
        ("expected_public_commit", "3" * 40, "bcv1_public_commit_mismatch"),
        ("expected_code_sha256", "4" * 64, "bcv1_code_sha256_mismatch"),
    ],
)
def test_binding_mismatch_fails_closed(
    tmp_path: Path, field: str, value: Any, reason: str
) -> None:
    binding = _make_binding(tmp_path, **{field: value})
    with pytest.raises(BCV1RelayBindingError, match=reason):
        load_bcv1_relay_checkpoint(binding)


def test_checkpoint_must_be_generation_local_model(tmp_path: Path) -> None:
    binding = _make_binding(tmp_path)
    other = tmp_path / "other-model.eqx"
    other.write_bytes(binding.checkpoint.read_bytes())
    with pytest.raises(
        BCV1RelayBindingError, match="bcv1_checkpoint_generation_path_mismatch"
    ):
        load_bcv1_relay_checkpoint(
            BCV1RelayBinding(
                checkpoint=other,
                run_manifest=binding.run_manifest,
                generation_manifest=binding.generation_manifest,
                expected_generation=binding.expected_generation,
                expected_public_commit=binding.expected_public_commit,
                expected_code_sha256=binding.expected_code_sha256,
                expected_model_config=binding.expected_model_config,
            )
        )


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("formal", False, "bcv1_relay_requires_formal_checkpoint_manifest"),
        ("synthetic", True, "bcv1_relay_requires_formal_checkpoint_manifest"),
    ],
)
def test_formal_and_synthetic_flags_are_fail_closed(
    tmp_path: Path, field: str, value: bool, reason: str
) -> None:
    binding = _make_binding(tmp_path)
    manifest = json.loads(binding.run_manifest.read_text(encoding="utf-8"))
    manifest[field] = value
    _write_canonical(binding.run_manifest, manifest)
    with pytest.raises(BCV1RelayBindingError, match=reason):
        load_bcv1_relay_checkpoint(binding)


@pytest.mark.parametrize(
    ("target", "reason"),
    [
        ("generation", "bcv1_generation_hash_mismatch"),
        ("state", "bcv1_generation_state_binding_mismatch"),
    ],
)
def test_generation_hashes_and_state_binding_are_verified(
    tmp_path: Path, target: str, reason: str
) -> None:
    binding = _make_binding(tmp_path)
    generation_dir = binding.generation_manifest.parent
    if target == "generation":
        (generation_dir / "optimizer.eqx").write_bytes(b"tampered")
    else:
        state = json.loads((generation_dir / "training-state.json").read_text(encoding="utf-8"))
        state["trainer_code_fingerprint"] = "5" * 64
        _write_canonical(generation_dir / "training-state.json", state)
        generation_manifest = json.loads(
            binding.generation_manifest.read_text(encoding="utf-8")
        )
        generation_manifest["state_sha256"] = _sha(
            generation_dir / "training-state.json"
        )
        _write_canonical(binding.generation_manifest, generation_manifest)
    with pytest.raises(BCV1RelayBindingError, match=reason):
        load_bcv1_relay_checkpoint(binding)


def test_training_config_fingerprint_is_required(tmp_path: Path) -> None:
    binding = _make_binding(tmp_path)
    manifest = json.loads(binding.run_manifest.read_text(encoding="utf-8"))
    manifest["training_config_fingerprint"] = "6" * 64
    _write_canonical(binding.run_manifest, manifest)
    with pytest.raises(
        BCV1RelayBindingError, match="bcv1_training_config_fingerprint_mismatch"
    ):
        load_bcv1_relay_checkpoint(binding)
