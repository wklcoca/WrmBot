"""Print deterministic first-divergence diagnostics for selected replays."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from wrmbot.replay import run_replay, select_versioned_replays


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("decoded_root", type=Path)
    parser.add_argument("meta_root", type=Path)
    parser.add_argument("--node", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--game-js", type=Path, required=True)
    parser.add_argument("--version", type=int, action="append", required=True)
    parser.add_argument("--quota", type=int, default=20)
    args = parser.parse_args()
    selection = select_versioned_replays(
        args.decoded_root, meta_root=args.meta_root, quota=args.quota
    )
    wanted = set(args.version)
    diagnostics = []
    for ref in selection.selected:
        if ref.version not in wanted:
            continue
        result = run_replay(
            ref,
            node_executable=args.node.resolve(),
            oracle_script=args.oracle.resolve(),
            game_js=args.game_js.resolve(),
        )
        if result.semantic_divergences:
            diagnostics.append({
                "version": ref.version,
                "replay_id": ref.replay_id,
                "divergences": result.semantic_divergences,
                "first_divergence": result.first_divergence,
            })
    print(json.dumps(diagnostics, ensure_ascii=True, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
