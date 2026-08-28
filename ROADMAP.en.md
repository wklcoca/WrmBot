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
- Dataset-lock and `--frame-audit` binding, physical-frame exclusion, and fail-closed handling
  for perspectives with no valid audited frames.
- License, third-party, contribution, and two-repository maintenance documentation.
- BC-v2 G0/G1/G2 contracts, causal tensor bridge, recurrent model, streaming
  equivalence, and a synthetic update-boundary recovery interface; these
  interfaces do not read real data yet.

## In progress

- Real-label sanity/resume, audit manifests, and held-out replay/player/v19 evaluation in the
  private research repository.
- Formal multi-epoch training and checkpoint promotion.
- Formal paired win rate and confidence intervals for BCPolicy versus the fixed rule brain.
- `GATHER` transfer coverage, history/belief memory, and end-to-end performance acceptance.
- BC-v2 real G0/G1 generation, data locks, split audit, and candidate-coverage
  acceptance.

## Not started

- PPO/self-play training entrypoint.
- Opponent pool, curriculum, Elo promotion, and bot-server deployment.
- Competitive-strength claims.
- BC-v2 real-data training and online adapter; it will not start before the
  generation and leakage gates pass.

## How to interpret strength results

A 32-frame overfit or a single smoke run only shows that an interface works. It does not establish
generalization or practical strength. Every public result must state the code commit, data slice,
seed, number of games, confidence interval, and known limitations.
