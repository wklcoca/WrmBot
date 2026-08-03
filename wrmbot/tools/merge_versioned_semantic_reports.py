"""Merge independently completed versioned semantic reports fail-closed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from wrmbot.replay import SUPPORTED_VERSIONS


def merge(paths: list[str | Path]) -> dict[str, Any]:
    reports = [json.loads(Path(path).read_text(encoding="utf-8")) for path in paths]
    by_version: dict[str, dict[str, Any]] = {}
    diagnostics: list[dict[str, Any]] = []
    quotas: set[int] = set()
    for report in reports:
        if not isinstance(report, dict) or not isinstance(report.get("by_version"), dict):
            raise ValueError("invalid_semantic_report")
        quotas.add(report.get("quota_per_version"))
        for version, value in report["by_version"].items():
            if version in by_version:
                raise ValueError("duplicate_version_report")
            by_version[version] = value
        diagnostics.extend(report.get("replay_diagnostics", ()))
    if len(quotas) != 1 or not isinstance(next(iter(quotas)), int):
        raise ValueError("inconsistent_semantic_quota")
    if {int(version) for version in by_version} != set(SUPPORTED_VERSIONS):
        raise ValueError("incomplete_version_reports")
    if len({(item.get("version"), item.get("replay_id")) for item in diagnostics}) != len(diagnostics):
        raise ValueError("duplicate_replay_diagnostic")
    total_frames = sum(value["decision_frames"] for value in by_version.values())
    divergences = sum(value["semantic_divergences"] for value in by_version.values())
    if divergences:
        raise ValueError("semantic_divergences_present")
    return {
        "quota_per_version": next(iter(quotas)),
        "selected_per_version": {version: by_version[version]["replays"] for version in sorted(by_version, key=int)},
        "decision_frames": total_frames,
        "semantic_divergences": divergences,
        "by_version": {version: by_version[version] for version in sorted(by_version, key=int)},
        "replay_diagnostics": sorted(diagnostics, key=lambda item: (item["version"], item["replay_id"])),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        merged = merge(args.reports)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    args.output.write_text(json.dumps(merged, ensure_ascii=True, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: merged[key] for key in ("decision_frames", "semantic_divergences")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
