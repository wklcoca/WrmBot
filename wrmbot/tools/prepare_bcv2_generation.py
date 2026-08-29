"""Create a metadata-only BC-v2 generation preflight draft.

The command intentionally has no input-path option.  It can only emit a
synthetic, ``draft_only`` document under ``.codex-tmp``; a later private
runner must provide its own reviewed metadata adapter after explicit
authorization.  No replay, label, checkpoint, or holdout file is opened.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from wrmbot.bcv2_generation_preflight import (
    build_bcv2_generation_draft,
    current_bcv2_contract_bindings,
    draft_sha256,
    synthetic_source_records,
    write_bcv2_generation_draft,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--public-commit", required=True)
    parser.add_argument("--implementation-fingerprint", required=True)
    parser.add_argument("--sequence", type=int, default=0)
    args = parser.parse_args()

    draft = build_bcv2_generation_draft(
        synthetic_source_records(),
        contracts=current_bcv2_contract_bindings(),
        public_commit=args.public_commit,
        implementation_fingerprint=args.implementation_fingerprint,
        sequence=args.sequence,
    )
    digest = write_bcv2_generation_draft(args.output, draft)
    print(
        json.dumps(
            {
                "draft_sha256": digest,
                "generation": draft["generation"],
                "status": draft["status"],
                "real_generation_authorized": draft["authorization"][
                    "real_generation_authorized"
                ],
                "formal_training_authorized": draft["authorization"][
                    "formal_training_authorized"
                ],
                "holdout_open_attempts": draft["audit"]["holdout_open_attempts"],
            },
            ensure_ascii=True,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
