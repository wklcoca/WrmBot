from __future__ import annotations

import importlib.util
from pathlib import Path


_PATH = Path(__file__).parents[1] / "tools" / "collect_official_replay_evidence.py"
_SPEC = importlib.util.spec_from_file_location("collect_official_replay_evidence", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
_TOOL = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_TOOL)


def test_local_evidence_collection_is_hashable_and_does_not_commit_bundle(tmp_path):
    asset = tmp_path / "bundle.js"
    asset.write_bytes(b"prefix 30.6.15 generalTrades strongholds V3 suffix")
    output = tmp_path / "evidence.json"
    snapshot = _TOOL.collect(output, local_asset=asset)
    assert snapshot["schema_version"] == 2
    assert snapshot["collection"]["full_asset_committed"] is False
    assert snapshot["client_asset"]["size_bytes"] == asset.stat().st_size
    captured = [item for item in snapshot["evidence_sections"] if item["status"] == "captured"]
    assert {item["marker"] for item in captured} >= {"30.6.15", "generalTrades", "strongholds", "V3"}
    assert output.is_file()


def test_missing_marker_is_explicit_not_inferred(tmp_path):
    asset = tmp_path / "bundle.js"
    asset.write_bytes(b"unrelated")
    snapshot = _TOOL.collect(tmp_path / "evidence.json", local_asset=asset)
    assert all(item["status"] == "marker_not_found" for item in snapshot["evidence_sections"])
