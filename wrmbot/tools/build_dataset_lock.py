"""Build a compact, committed lock for an ignored schema-v3 label export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from wrmbot.dataset import create_dataset_lock


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("label_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--dataset-id", default="modern-standard-1v1-v3-eval-v1"
    )
    args = parser.parse_args()
    value = create_dataset_lock(args.label_root, dataset_id=args.dataset_id)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
