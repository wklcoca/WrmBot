"""Collect a reproducible, bounded snapshot of the official replay evidence.

The full client bundle is an external artifact and is never committed by this
tool.  The committed JSON contains the URL, response metadata, asset digest,
and short, hashable excerpts with byte offsets.  A local bundle can be passed
for offline/reproducible runs; otherwise the tool fetches the public URL with
the standard library only.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen


DEFAULT_PAGE = "https://generals.io/"
DEFAULT_ASSET = "https://generals.io/generals-main-prod-v31.4.2-1627209a.js"
MARKERS = (
    "30.6.15",
    "generalTrades",
    "strongholds",
    "V3",
    "move priority",
    "Chase moves",
)


def _sha(payload: bytes) -> str:
    return sha256(payload).hexdigest()


def _excerpt(payload: bytes, marker: str, radius: int = 240) -> dict[str, Any] | None:
    needle = marker.encode("utf-8")
    offset = payload.find(needle)
    if offset < 0:
        # Minified bundles sometimes escape punctuation or use UTF-16 text;
        # keep the absence explicit instead of inventing an offset.
        return None
    start = max(0, offset - radius)
    end = min(len(payload), offset + len(needle) + radius)
    excerpt = payload[start:end]
    return {
        "marker": marker,
        "byte_offset": offset,
        "byte_start": start,
        "byte_end": end,
        "excerpt": excerpt.decode("utf-8", errors="replace"),
        "excerpt_sha256": _sha(excerpt),
    }


def _headers(response: Any) -> dict[str, str]:
    return {
        key.lower(): str(value)
        for key, value in response.headers.items()
        if key.lower() in {"etag", "last-modified", "content-type", "content-length", "cache-control"}
    }


def fetch_asset(
    *,
    page_url: str = DEFAULT_PAGE,
    asset_url: str = DEFAULT_ASSET,
    local_asset: str | Path | None = None,
    timeout: float = 30.0,
) -> tuple[bytes, dict[str, str], str]:
    """Return asset bytes, response headers, and the resolved URL."""

    if local_asset is not None:
        return Path(local_asset).read_bytes(), {"source": "local"}, asset_url
    request = Request(asset_url, headers={"User-Agent": "WrmBot-evidence-auditor/1"})
    with urlopen(request, timeout=timeout) as response:  # noqa: S310 - explicit public URL input
        return response.read(), _headers(response), str(response.url)


def build_snapshot(
    payload: bytes,
    *,
    page_url: str,
    asset_url: str,
    headers: dict[str, str],
    client_version: str = "v31.4.2",
) -> dict[str, Any]:
    asset_sha = _sha(payload)
    sections = []
    for marker in MARKERS:
        item = _excerpt(payload, marker)
        if item is None:
            sections.append({
                "marker": marker,
                "byte_offset": None,
                "status": "marker_not_found",
            })
            continue
        item.update({"asset_sha256": asset_sha, "status": "captured"})
        sections.append(item)
    return {
        "schema_version": 2,
        "retrieved_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "client_asset": {
            "page_url": page_url,
            "client_version": client_version,
            "asset_url": asset_url,
            "asset_sha256": asset_sha,
            "size_bytes": len(payload),
            "response_headers": headers,
        },
        "evidence_sections": sections,
        "capability_evidence": {
            "serialization_epoch": {
                "legacy_formats": [11, 13, 14],
                "v3_priority_formats": [15, 16, 18, 19],
                "source": "official_bundle_static_markers",
                "status": "observed_requires_independent_replay_oracle",
            },
            "general_trade_events": {
                "formats_at_least": [16, 18, 19],
                "source": "official_bundle_static_markers",
                "status": "field_present_semantics_not_yet_enabled",
            },
            "stronghold_fields": {
                "formats_at_least": [18, 19],
                "source": "official_bundle_static_markers",
                "status": "custom_or_special_content_isolated",
            },
        },
        "collection": {
            "method": "local_asset" if headers.get("source") == "local" else "https_urlopen",
            "asset_sha256": asset_sha,
            "full_asset_committed": False,
        },
    }


def collect(
    output: str | Path,
    *,
    page_url: str = DEFAULT_PAGE,
    asset_url: str = DEFAULT_ASSET,
    local_asset: str | Path | None = None,
    asset_output: str | Path | None = None,
) -> dict[str, Any]:
    payload, headers, resolved_url = fetch_asset(
        page_url=page_url, asset_url=asset_url, local_asset=local_asset
    )
    snapshot = build_snapshot(
        payload,
        page_url=page_url,
        asset_url=resolved_url,
        headers=headers,
    )
    if asset_output is not None:
        target = Path(asset_output)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_bytes(payload)
        temporary.replace(target)
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(snapshot, ensure_ascii=True, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)
    return snapshot


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--page-url", default=DEFAULT_PAGE)
    parser.add_argument("--asset-url", default=DEFAULT_ASSET)
    parser.add_argument("--local-asset", type=Path)
    parser.add_argument("--asset-output", type=Path)
    args = parser.parse_args()
    snapshot = collect(
        args.output,
        page_url=args.page_url,
        asset_url=args.asset_url,
        local_asset=args.local_asset,
        asset_output=args.asset_output,
    )
    print(json.dumps({"asset_sha256": snapshot["client_asset"]["asset_sha256"], "output": str(args.output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
