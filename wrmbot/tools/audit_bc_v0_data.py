"""Audit locked labels against the BC-v0 tensor contract.

The command does not rewrite labels or the dataset lock.  It reports every
frame that the fixed 24x24/action-mask contract must exclude, so a formal
training run cannot accidentally treat a partial scan as a green result.
"""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from wrmbot.dataset import EVALUATION_SLICES, iter_locked_teacher_examples, load_dataset_lock
from wrmbot.ml import TensorizationError, tensorize_record


def _key_bytes(record: dict, frame_index: int) -> bytes:
    return (
        json.dumps(
            [
                record.get("replay_id"),
                record.get("teacher_player_id"),
                record.get("teacher_role"),
                record.get("turn"),
                record.get("player"),
                frame_index,
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8") + b"\n"
    )


def audit(labels: Path, dataset_lock: Path) -> dict:
    lock = load_dataset_lock(dataset_lock)
    result = {
        "schema": 1,
        "dataset_lock_sha256": sha256(dataset_lock.read_bytes()).hexdigest(),
        "labels_manifest_sha256": sha256(
            (labels / "manifest.json").read_bytes()
        ).hexdigest(),
        "slices": {},
    }
    for evaluation_slice in EVALUATION_SLICES:
        source = valid = 0
        reasons: Counter[str] = Counter()
        excluded_digest = sha256()
        valid_digest = sha256()
        frame_indices: dict[tuple[str, int, str], int] = {}
        excluded_records: list[dict] = []
        for record, assignment in iter_locked_teacher_examples(
            labels, lock, evaluation_slice=evaluation_slice
        ):
            source += 1
            frame_index = frame_indices.get(assignment.key, 0)
            frame_indices[assignment.key] = frame_index + 1
            try:
                tensorize_record(record)
            except TensorizationError as exc:
                reasons[str(exc)] += 1
                excluded_digest.update(_key_bytes(record, frame_index))
                excluded_records.append({
                    "replay_id": record.get("replay_id"),
                    "teacher_player_id": record.get("teacher_player_id"),
                    "teacher_role": record.get("teacher_role"),
                    "frame_index": frame_index,
                    "turn": record.get("turn"),
                    "reason": str(exc),
                })
            else:
                valid += 1
                valid_digest.update(_key_bytes(record, frame_index))
        result["slices"][evaluation_slice] = {
            "source_frames": source,
            "valid_frames": valid,
            "excluded_frames": source - valid,
            "exclusion_reasons": dict(sorted(reasons.items())),
            "excluded_records": excluded_records,
            "valid_sample_keys_sha256": valid_digest.hexdigest(),
            "excluded_sample_keys_sha256": excluded_digest.hexdigest(),
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("dataset_lock", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = audit(args.labels, args.dataset_lock)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
