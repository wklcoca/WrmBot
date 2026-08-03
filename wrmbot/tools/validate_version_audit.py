"""Fail closed validation for the replay-version audit evidence table."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

from wrmbot.replay import load_version_audit


def validate(path: str | Path) -> dict[str, object]:
    """Validate the version audit and return its explicit eligibility set."""

    try:
        loaded = load_version_audit(path)
    except Exception as exc:
        if hasattr(exc, "reason"):
            raise ValueError(exc.reason) from exc
        raise
    raw = loaded["raw"]
    return {
        "audit_sha256": loaded["sha256"],
        "audited_versions": list(loaded["audited_versions"]),
        "teacher_versions": list(loaded["teacher_versions"]),
        "pending_versions": sorted(
            version for version, evidence in raw["versions"].items()
            if evidence.get("teacher_eligible") is not True
            and int(version) in (15, 16, 18)
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(validate(args.audit), sort_keys=True))
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
