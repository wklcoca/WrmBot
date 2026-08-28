from __future__ import annotations

import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "bcv2_materialization_smoke",
    ROOT / "tools" / "run_bcv2_materialization_smoke.py",
)
assert SPEC is not None and SPEC.loader is not None
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)


def test_materialization_smoke_covers_training_and_selection() -> None:
    report = TOOL.run_synthetic_materialization_smoke(
        seed=11, hidden=8, chunk_size=2
    )
    assert report["synthetic"] is True
    assert report["materialization"]["sequence_lengths"] == [3, 2]
    assert report["materialization"]["supervised_frames"] == 5
    assert report["materialization"]["padded_steps"] == 1
    assert report["training"]["optimizer_updates"] == 1
    assert report["training"]["losses_finite"] is True
    assert report["training"]["gradients_finite"] is True
    assert report["training"]["updates_finite"] is True
    assert report["training"]["parameters_finite"] is True
    assert report["training"]["forward_outputs_finite"] is True
    assert report["recovery"]["snapshot"]["next_update"] == 1
    assert report["recovery"]["roundtrip"]["loaded"] is True
    assert report["recovery"]["roundtrip"]["model_equal"] is True
    assert report["recovery"]["roundtrip"]["optimizer_equal"] is True
    assert report["recovery"]["resumed_update"]["finite"] is True
    assert report["recovery"]["resumed_update"]["model_equal_atol_1e-6"] is True
    assert report["recovery"]["resumed_update"]["optimizer_equal_atol_1e-6"] is True
    assert report["selection"]["frames"] == 5
    assert report["selection"]["observably_legal_actions"] == 5
    assert report["streaming_equivalence"]["protocol"] == (
        "bcv2-streaming-inference-v1"
    )
    assert report["streaming_equivalence"]["frames"] == 3
    assert report["streaming_equivalence"]["equivalent"] is True
    assert report["streaming_equivalence"]["asset_boundary"] == {
        "real_assets_opened": 0,
        "holdout_open_attempts": 0,
        "executor_or_network_calls": 0,
    }
    assert report["asset_boundary"]["real_assets_opened"] == 0
    assert report["asset_boundary"]["holdout_open_attempts"] == 0


def test_materialization_smoke_schema_is_versioned_and_fenced() -> None:
    schema = json.loads(
        (ROOT / "schemas" / "bcv2-materialization-smoke-v1.json").read_text(
            encoding="utf-8"
        )
    )
    assert schema["properties"]["protocol"]["const"] == (
        "bcv2-materialization-smoke-v1"
    )
    assert schema["properties"]["synthetic"]["const"] is True
    assert "model_file_sha256" in schema["required"]
    assert "recovery" in schema["required"]
    assert "streaming_equivalence" in schema["required"]
    assert schema["properties"]["contracts"]["required"] == [
        "model_sha256",
        "materialization_sha256",
        "streaming_sha256",
    ]
    assert schema["properties"]["recovery"]["properties"]["schema"]["const"] == (
        "bcv2-synthetic-recovery-v1"
    )


def test_materialization_smoke_is_deterministic() -> None:
    first = TOOL.run_synthetic_materialization_smoke(
        seed=12, hidden=8, chunk_size=2
    )
    second = TOOL.run_synthetic_materialization_smoke(
        seed=12, hidden=8, chunk_size=2
    )
    assert first == second
