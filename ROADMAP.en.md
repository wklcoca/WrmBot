# WrmBot Public Roadmap

[中文](ROADMAP.md) | English

This is the concise roadmap for the public code repository. Detailed experiments and data
provenance remain in the private research repository.

## Completed

- Rule-input/action contracts and the boundary around hidden information.
- `PASS`, `FREE_ACTION`, `EXPAND`, `GATHER`, `CAPTURE_CITY`, `DEFEND_GENERAL`, and `INTERCEPT`
  candidates.
- Fixed selection, receding execution, and the local simulator loop.
- Semantic audits and deterministic validation across seven replay versions.
- BC-v0 tensor interfaces, resumable training, deterministic offline evaluation, and the
  `BCPolicy` adapter.
- License, third-party, contribution, and two-repository maintenance documentation.

## In progress

- Full test re-validation for the latest BC-v0 and paired-evaluation changes.
- Real-label sanity/resume and held-out replay/player/v19 evaluation.
- Formal multi-epoch training and checkpoint promotion.
- Formal paired win rate and confidence intervals for BCPolicy versus the fixed rule brain.
- `GATHER` transfer coverage, history/belief memory, and end-to-end performance acceptance.

## Not started

- PPO/self-play training entrypoint.
- Opponent pool, curriculum, Elo promotion, and bot-server deployment.
- Competitive-strength claims.

## How to interpret strength results

A 32-frame overfit or a single smoke run only shows that an interface works. It does not establish
generalization or practical strength. Every public result must state the code commit, data slice,
seed, number of games, confidence interval, and known limitations.

