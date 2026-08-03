"""Fail-closed provenance validation for an external AverageJoe checkpoint.

This utility deliberately uses only the Python standard library.  It neither
downloads a model nor imports AverageJoe code; it merely verifies that a model
obtained from the author or another approved official channel is accompanied
by enough information to make a later evaluation reproducible.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from typing import Any


REQUIRED_FIELDS = (
    "schema_version",
    "source_url",
    "license",
    "config_path",
    "checkpoint_sha256",
)


def file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_checkpoint_manifest(
    checkpoint: str | Path, manifest_path: str | Path, source_root: str | Path
) -> dict[str, str]:
    """Validate one checkpoint and return its normalized reproducibility data."""

    model = Path(checkpoint)
    manifest_file = Path(manifest_path)
    root = Path(source_root).resolve()
    if not model.is_file():
        raise ValueError("checkpoint_missing")
    if model.suffix != ".eqx":
        raise ValueError("checkpoint_extension_not_eqx")
    try:
        manifest: Any = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("manifest_invalid_json") from exc
    if not isinstance(manifest, dict) or any(
        not isinstance(manifest.get(key), str) or not manifest[key].strip()
        for key in REQUIRED_FIELDS
    ):
        raise ValueError("manifest_missing_required_field")
    if manifest["schema_version"] != "1":
        raise ValueError("manifest_schema_unsupported")
    if not manifest["source_url"].startswith(("https://", "http://")):
        raise ValueError("manifest_source_url_invalid")
    config = (root / manifest["config_path"]).resolve()
    try:
        config.relative_to(root)
    except ValueError as exc:
        raise ValueError("manifest_config_outside_source_root") from exc
    if not config.is_file() or config.suffix not in (".yaml", ".yml"):
        raise ValueError("manifest_config_missing")
    actual = file_sha256(model)
    expected = manifest["checkpoint_sha256"].casefold()
    if len(expected) != 64 or any(char not in "0123456789abcdef" for char in expected):
        raise ValueError("manifest_sha256_invalid")
    if actual != expected:
        raise ValueError("checkpoint_sha256_mismatch")
    return {
        "checkpoint": str(model.resolve()),
        "source_url": manifest["source_url"],
        "license": manifest["license"],
        "config_path": str(config),
        "checkpoint_sha256": actual,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument(
        "--source-root", type=Path, default=Path("AverageJoe源码"),
        help="AverageJoe source/configuration root",
    )
    args = parser.parse_args()
    try:
        result = validate_checkpoint_manifest(
            args.checkpoint, args.manifest, args.source_root
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=True, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
