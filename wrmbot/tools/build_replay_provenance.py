"""Build a deterministic replay provenance catalog from local metadata."""

from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

from wrmbot.labels import (
    _name,
    _official_championship_replay_ids,
    _split,
    _teachers_for,
    _teacher_provenance_sha256,
)
from wrmbot.replay import (
    ReplayError,
    eligibility_reason,
    load_version_audit,
    replay_version_epochs,
    teacher_eligibility_reason,
)
from wrmbot.replay_decoder import replay_capabilities, replay_content_sha256


def _started_index(meta: Path) -> dict[str, int]:
    result: dict[str, int] = {}
    for path in sorted(meta.glob("list_*.json")):
        try:
            rows = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if not isinstance(rows, list):
            continue
        for row in rows:
            if isinstance(row, dict) and isinstance(row.get("id"), str) and type(row.get("started")) is int:
                result.setdefault(row["id"], row["started"])
    return result


def _is_championship_source(source_tags: tuple[str, ...]) -> bool:
    return any(tag.startswith("champions_") for tag in source_tags)


def build_catalog(
    decoded_root: str | Path,
    meta_root: str | Path,
    audit_path: str | Path,
    raw_root: str | Path | None = None,
) -> dict[str, Any]:
    decoded = Path(decoded_root)
    meta = Path(meta_root)
    raw = Path(raw_root) if raw_root is not None else decoded.parent / "raw"
    audit = load_version_audit(audit_path)
    started = _started_index(meta)
    anti_raw = _load_registry(meta / "antiaj_whitelist.json", [])
    anti_winners = {
        str(item["id"]): _name(str(item["winner"]))
        for item in anti_raw
        if isinstance(item, dict)
        and isinstance(item.get("id"), str)
        and isinstance(item.get("winner"), str)
    }
    verified_raw = _load_registry(meta / "verified_pool.json", {})
    verified_players = {
        _name(str(player)) for player in verified_raw
    } if isinstance(verified_raw, dict) else set()
    official_ids = _official_championship_replay_ids(meta)
    grouped: dict[str, list[tuple[str, Path | None, Path | None, bool]]] = defaultdict(list)
    queue_state: dict[tuple[str, str], bool] = {}
    for queue_path in sorted(meta.glob("queue_*.json")):
        source = queue_path.stem.removeprefix("queue_")
        queue = _load_registry(queue_path, None)
        if not isinstance(queue, list):
            continue
        for item in queue:
            if not isinstance(item, dict) or not isinstance(item.get("id"), str):
                continue
            replay_id = item["id"]
            decoded_path = decoded / source / f"{replay_id}.gioreplay"
            raw_path = raw / source / f"{replay_id}.gior"
            grouped[replay_id].append((
                source,
                decoded_path if decoded_path.is_file() else None,
                raw_path if raw_path.is_file() else None,
                item.get("done") is True,
            ))
            queue_state[(replay_id, source)] = item.get("done") is True
    rows: list[dict[str, Any]] = []
    for replay_id, entries in sorted(grouped.items()):
        source_tags = tuple(sorted({source for source, _, _, _ in entries}))
        existing = [entry for entry in entries if entry[1] is not None]
        chosen = sorted(existing, key=lambda item: (item[0], str(item[1])))[0] if existing else None
        path = chosen[1] if chosen is not None else None
        raw_path = chosen[2] if chosen is not None else None
        decode_reason = None
        decoded_bytes = None
        raw_bytes = None
        replay = None
        if path is None:
            decode_reason = "missing_decoded_file"
        else:
            assert isinstance(path, Path)
            try:
                decoded_bytes = path.read_bytes()
                replay = json.loads(decoded_bytes.decode("utf-8"))
                if raw_path is not None:
                    raw_bytes = raw_path.read_bytes()
            except (OSError, UnicodeError, json.JSONDecodeError):
                decode_reason = "decode_error"
        if replay is not None and replay.get("id") != replay_id:
            decode_reason = "replay_id_mismatch"
        started_ms = started.get(replay_id)
        version = int(replay["version"]) if isinstance(replay, dict) and isinstance(replay.get("version"), int) else None
        capabilities = None
        canonical_content_sha256 = None
        if isinstance(replay, dict) and decode_reason is None:
            try:
                capabilities = replay_capabilities(replay).as_dict()
                canonical_content_sha256 = replay_content_sha256(replay)
            except (ReplayError, ValueError, TypeError):
                decode_reason = "invalid_decoded_replay"
        ruleset = map_epoch = None
        if version is not None:
            try:
                ruleset, map_epoch = replay_version_epochs(
                    version, started_ms=started_ms, audit=audit
                )
            except ReplayError as error:
                decode_reason = decode_reason or error.reason
        teachers = (
            _teachers_for(replay, source_tags, anti_winners, verified_players)
            if isinstance(replay, dict) and decode_reason is None else ()
        )
        championship = _is_championship_source(source_tags)
        championship_evidence_status = (
            "official_replay_id_verified" if replay_id in official_ids
            else "discovery_only"
        ) if championship else "not_applicable"
        teacher_views: list[dict[str, Any]] = []
        for role, player, teacher_name in teachers:
            teacher_split = _split(
                _name(teacher_name) if role == "anti_aj_human" else replay_id
            )
            teacher_views.append({
                "teacher_role": role,
                "teacher_name": teacher_name,
                "teacher_player": player,
                "teacher_split": teacher_split,
                "teacher_provenance_sha256": _teacher_provenance_sha256(
                    replay, source_tags, role, teacher_name, player,
                    teacher_split, meta, championship_evidence_status,
                ),
            })
        teacher_views.sort(key=lambda item: (item["teacher_player"], item["teacher_role"]))
        teacher = teacher_views[0] if teacher_views else None
        teacher_role = teacher_name = None
        teacher_player = None
        teacher_split = None
        teacher_provenance = None
        if teacher is not None:
            teacher_role = teacher["teacher_role"]
            teacher_player = teacher["teacher_player"]
            teacher_name = teacher["teacher_name"]
            teacher_split = teacher["teacher_split"]
            teacher_provenance = teacher["teacher_provenance_sha256"]
        replay_reason = (
            eligibility_reason(replay)
            if isinstance(replay, dict) and decode_reason is None
            else decode_reason
        )
        teacher_reason = (
            teacher_eligibility_reason(replay, started_ms=started_ms, audit=audit)
            if isinstance(replay, dict) and decode_reason is None
            else decode_reason
        )
        research_reason = replay_reason
        research_eligible = research_reason is None
        rows.append({
            "replay_id": replay_id,
            "content_sha256": sha256(raw_bytes).hexdigest() if raw_bytes is not None else (
                sha256(decoded_bytes).hexdigest() if decoded_bytes is not None else None
            ),
            "raw_sha256": sha256(raw_bytes).hexdigest() if raw_bytes is not None else None,
            "decoded_sha256": sha256(decoded_bytes).hexdigest() if decoded_bytes is not None else None,
            "canonical_content_sha256": canonical_content_sha256,
            "format_version": version,
            "started_ms": started_ms,
            "source_tags": source_tags,
            "queue_done": all(queue_state.get((replay_id, source), False) for source in source_tags),
            "official_championship_id_verified": replay_id in official_ids,
            "teacher_role": teacher_role,
            "teacher_name": teacher_name,
            "teacher_player": teacher_player,
            "teacher_split": teacher_split,
            "teacher_provenance_sha256": teacher_provenance,
            "teacher_views": teacher_views,
            "championship_evidence_status": championship_evidence_status,
            "ruleset_epoch": ruleset,
            "map_generation_epoch": map_epoch,
            "eligibility_reason": replay_reason,
            "teacher_eligibility_reason": teacher_reason,
            "strategy_research_eligible": research_eligible,
            "strategy_research_reason": research_reason,
            "decode_reason": decode_reason,
            "audit_sha256": audit["sha256"],
            "capabilities": capabilities,
        })
    rows.sort(key=lambda row: row["replay_id"])
    encoded_rows = json.dumps(rows, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("ascii")
    return {
        "schema_version": 1,
        "audit_sha256": audit["sha256"],
        "replays": rows,
        "catalog_sha256": sha256(encoded_rows).hexdigest(),
    }


def _load_registry(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return default


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("decoded_root", type=Path)
    parser.add_argument("meta_root", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("--raw-root", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = build_catalog(args.decoded_root, args.meta_root, args.audit, args.raw_root)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
