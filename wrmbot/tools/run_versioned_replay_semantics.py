"""Run the fixed cross-version replay semantic set against the JS oracle.

The selected replays are deterministic SHA-256 samples from source queues;
the JSON report intentionally contains only aggregate diagnostics, never a
reconstructed hidden map.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from typing import Any

from wrmbot.replay import (
    DatasetShortfall,
    ReplayError,
    performance_gate,
    run_replay,
    select_versioned_replays,
    summarize_replays,
    ReplayResult,
    FrameTiming,
    REPLAY_DECODER_SCHEMA_VERSION,
)


def _sha256_file(path: Path) -> str:
    if not path.is_file():
        return f"missing:{path.as_posix()}"
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cache_fingerprint(
    *,
    node_executable: Path,
    oracle_script: Path,
    game_js: Path,
    quota: int,
    versions: tuple[int, ...] | None,
) -> dict[str, Any]:
    root = Path(__file__).resolve().parents[1]
    code_paths = (
        root / "src" / "wrmbot" / "replay.py",
        root / "src" / "wrmbot" / "adapters" / "__init__.py",
        root / "src" / "wrmbot" / "adapters" / "generals_bots.py",
        root / "src" / "wrmbot" / "rules" / "contracts.py",
        root / "src" / "wrmbot" / "rules" / "candidates.py",
        root / "src" / "wrmbot" / "rules" / "decision.py",
        root / "src" / "wrmbot" / "replay_decoder.py",
    )
    files = {
        "node": _sha256_file(node_executable),
        "oracle": _sha256_file(oracle_script),
        "game_js": _sha256_file(game_js),
        **{f"code:{path.relative_to(root).as_posix()}": _sha256_file(path) for path in code_paths},
    }
    config = {
        "quota": quota,
        "versions": list(versions) if versions is not None else None,
        "node": node_executable.as_posix(),
        "oracle": oracle_script.as_posix(),
        "game_js": game_js.as_posix(),
        "decoder_schema": REPLAY_DECODER_SCHEMA_VERSION,
    }
    encoded = json.dumps({"files": files, "config": config}, ensure_ascii=True,
                         sort_keys=True, separators=(",", ":")).encode("ascii")
    return {"files": files, "config": config, "sha256": sha256(encoded).hexdigest()}


def _result_path(cache_root: Path, ref: Any) -> Path:
    return cache_root / f"{ref.replay_id}.json"


def _timing_path(cache_root: Path, ref: Any) -> Path:
    return cache_root / f"{ref.replay_id}.timing.json"


def _result_payload(result: ReplayResult, input_sha256: str, fingerprint: str) -> dict[str, Any]:
    payload = asdict(result)
    payload["input_sha256"] = input_sha256
    payload["cache_fingerprint"] = fingerprint
    payload.pop("timing_frames", None)
    return payload


def _timing_payload(result: ReplayResult, input_sha256: str, fingerprint: str) -> dict[str, Any]:
    return {
        "replay_id": result.replay_id,
        "input_sha256": input_sha256,
        "cache_fingerprint": fingerprint,
        "timing_frames": [asdict(frame) for frame in result.timing_frames],
    }


def _restore_result(
    payload: dict[str, Any],
    ref: Any,
    input_sha256: str,
    fingerprint: str,
    timing_payload: dict[str, Any] | None,
) -> ReplayResult | None:
    if (
        payload.get("replay_id") != ref.replay_id
        or payload.get("input_sha256") != input_sha256
        or payload.get("cache_fingerprint") != fingerprint
    ):
        return None
    try:
        if timing_payload is None and "timing_frames" not in payload:
            return None
        timing_source = timing_payload if timing_payload is not None else payload
        if (
            timing_source.get("replay_id") != ref.replay_id
            or timing_source.get("input_sha256") != input_sha256
            or timing_source.get("cache_fingerprint") != fingerprint
        ):
            return None
        frame_values = []
        for frame in timing_source.get("timing_frames", ()):
            frame = dict(frame)
            frame["generator_ms"] = tuple(tuple(item) for item in frame["generator_ms"])
            frame["repeated_core_ms"] = tuple(frame.get("repeated_core_ms", ()))
            frame_values.append(FrameTiming(**frame))
        frames = tuple(frame_values)
        restored = dict(payload)
        restored.pop("input_sha256", None)
        restored.pop("cache_fingerprint", None)
        restored["generation_ms"] = tuple(restored["generation_ms"])
        restored["candidates_per_frame"] = tuple(restored["candidates_per_frame"])
        return ReplayResult(timing_frames=frames, **restored)
    except (KeyError, TypeError, ValueError):
        return None


def run_semantic_set(
    decoded_root: str | Path,
    meta_root: str | Path,
    *,
    node_executable: str | Path,
    oracle_script: str | Path,
    game_js: str | Path,
    quota: int = 20,
    versions: tuple[int, ...] | None = None,
    cache_root: str | Path | None = None,
) -> dict[str, Any]:
    """Replay an exact quota per supported version and return aggregate data."""

    selection_kwargs: dict[str, Any] = {
        "meta_root": meta_root, "quota": quota, "strict": True,
    }
    if versions is not None:
        selection_kwargs["versions"] = versions
    selection = select_versioned_replays(decoded_root, **selection_kwargs)
    node_path = Path(node_executable).resolve()
    oracle_path = Path(oracle_script).resolve()
    game_path = Path(game_js).resolve()
    cache = Path(cache_root) if cache_root is not None else None
    fingerprint = _cache_fingerprint(
        node_executable=node_path,
        oracle_script=oracle_path,
        game_js=game_path,
        quota=quota,
        versions=versions,
    )
    selection_items = [
        {"replay_id": ref.replay_id, "version": ref.version,
         "input_sha256": sha256(ref.path.read_bytes()).hexdigest()}
        for ref in selection.selected
    ]
    selection_bytes = json.dumps(selection_items, ensure_ascii=True,
                                 separators=(",", ":"), sort_keys=True).encode("ascii")
    selection_sha256 = sha256(selection_bytes).hexdigest()
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        selection_path = cache / "selection.json"
        if selection_path.is_file():
            try:
                existing = json.loads(selection_path.read_text(encoding="utf-8"))
                if not isinstance(existing, dict) or existing.get("schema") != 2:
                    raise ReplayError("selection_cache_legacy")
                existing_items = existing.get("items")
                existing_bytes = json.dumps(existing_items, ensure_ascii=True,
                                            separators=(",", ":"), sort_keys=True).encode("ascii")
                if existing_bytes != selection_bytes or existing.get("selection_sha256") != selection_sha256:
                    raise ReplayError("selection_drift")
            except ReplayError:
                raise
            except (OSError, UnicodeError, json.JSONDecodeError, TypeError, AttributeError) as exc:
                raise ReplayError("selection_cache_corrupt") from exc
        selection_payload = {
            "schema": 2,
            "items": selection_items,
            "selection_sha256": selection_sha256,
            "cache_fingerprint": fingerprint["sha256"],
        }
        temp_selection = selection_path.with_suffix(".tmp")
        temp_selection.write_text(json.dumps(selection_payload, ensure_ascii=True,
                                             separators=(",", ":"), sort_keys=True) + "\n",
                                  encoding="utf-8")
        temp_selection.replace(selection_path)
    results = []
    for ref in selection.selected:
        input_hash = sha256(ref.path.read_bytes()).hexdigest()
        cached_result = None
        if cache is not None:
            path = _result_path(cache, ref)
            timing_path = _timing_path(cache, ref)
            if path.is_file():
                try:
                    timing_payload = json.loads(timing_path.read_text(encoding="utf-8")) if timing_path.is_file() else None
                    cached_result = _restore_result(
                        json.loads(path.read_text(encoding="utf-8")), ref, input_hash,
                        fingerprint["sha256"], timing_payload,
                    )
                except (OSError, UnicodeError, json.JSONDecodeError):
                    cached_result = None
        result = cached_result or run_replay(
            ref,
            node_executable=node_path,
            oracle_script=oracle_path,
            game_js=game_path,
        )
        if cache is not None and isinstance(result, ReplayResult):
            path = _result_path(cache, ref)
            timing_path = _timing_path(cache, ref)
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(_result_payload(result, input_hash, fingerprint["sha256"]), ensure_ascii=True,
                                       separators=(",", ":"), sort_keys=True) + "\n", encoding="utf-8")
            temp.replace(path)
            timing_temp = timing_path.with_suffix(".tmp")
            timing_temp.write_text(json.dumps(_timing_payload(result, input_hash, fingerprint["sha256"]),
                                              ensure_ascii=True, separators=(",", ":")) + "\n",
                                   encoding="utf-8")
            timing_temp.replace(timing_path)
        results.append(result)
    by_version: dict[str, Any] = {}
    for version in sorted({result.version for result in results}):
        subset = [result for result in results if result.version == version]
        by_version[str(version)] = summarize_replays(subset)
    replay_diagnostics = [
        {
            "replay_id": result.replay_id,
            "version": result.version,
            "semantic_divergences": result.semantic_divergences,
            "first_divergence": result.first_divergence,
        }
        for result in sorted(results, key=lambda item: (item.version, item.replay_id))
    ]
    overall = summarize_replays(results)
    return {
        "quota_per_version": quota,
        "selected_per_version": dict(selection.selected_per_version),
        "quarantined": dict(selection.quarantined),
        "duplicate_ids": selection.duplicate_ids,
        "overall": overall,
        "performance_gate": performance_gate(overall),
        "selection_sha256": selection_sha256,
        "cache_fingerprint": fingerprint,
        "by_version": by_version,
        "replay_diagnostics": replay_diagnostics,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("decoded_root", type=Path)
    parser.add_argument("meta_root", type=Path)
    parser.add_argument("--node", required=True, type=Path)
    parser.add_argument("--oracle", required=True, type=Path)
    parser.add_argument("--game-js", required=True, type=Path)
    parser.add_argument("--quota", type=int, default=20)
    parser.add_argument(
        "--versions", type=int, nargs="+",
        help="Run a deterministic resumable subset of supported replay versions.",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        report = run_semantic_set(
            args.decoded_root,
            args.meta_root,
            node_executable=args.node,
            oracle_script=args.oracle,
            game_js=args.game_js,
            quota=args.quota,
            versions=tuple(args.versions) if args.versions is not None else None,
            cache_root=args.output.with_suffix(".parts"),
        )
    except (DatasetShortfall, ReplayError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["overall"], ensure_ascii=True, sort_keys=True))
    return 0 if report["overall"]["semantic_divergences"] == 0 else 3


if __name__ == "__main__":
    raise SystemExit(main())
