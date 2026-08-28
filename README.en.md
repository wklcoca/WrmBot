# WrmBot — A Self-Learning Bot for Generals.io

[中文](README.md) | English

WrmBot is a rule-guided hybrid bot for Generals.io. This repository is a **Research
Preview**: it publishes first-party code, tests, rule audits, and evaluation methods. Formal
multi-epoch generalization, PPO/self-play, and competitive-strength evaluation are not complete.

> The rule layer provides legal actions and an interpretable local floor; BC-v0 validates the
> learning pipeline from replay teacher actions; PPO/self-play is a later stage for raising the
> strategic ceiling.

## Project background and development approach

WrmBot is a personal open research project started from the author's beginner level. The author is not
a professional Generals.io, machine-learning, or software-engineering developer; AI agents assist with
implementation, documentation, testing, and experiment automation. The author remains responsible for
research direction, data boundaries, experiment design, result review, and final merges. AI-generated work
is tested and manually reviewed. Community feedback, evidence, and corrections are welcome based on the
public code, tests, and experiment records.

## Current status

- The first R0A/R0B/R0C and R1 rule candidates are implemented.
- Deterministic candidate generation, action execution, simulator adapters, and cross-version replay
  semantic audits are available.
- BC-v0 has tensor/data interfaces, resumable training, offline evaluation, and a `BCPolicy`
  online adapter.
- BC-v2 now has synthetic-only G0/G1/G2 contracts, causal materialization, closed-loop/streaming
  equivalence checks, and an update-boundary recovery interface; real BC-v2 generation has not
  started.
- Multi-epoch generalization, unseen replay/player/v19 evaluation, and formal paired win rates
  are still in progress.
- The goal is a reproducible research loop, not a bot that already claims competitive strength.

## Quick start

Python 3.11 or newer is required:

```powershell
cd C:\path\to\wrmbot-public
python -m pip install -e ".\wrmbot[test]"
python -m pytest .\wrmbot\tests\test_contracts.py .\wrmbot\tests\test_hard_guard.py .\wrmbot\tests\test_human_semantic_fixtures.py
```

ML and simulator tests need extra dependencies:

```powershell
python -m pip install -e ".\wrmbot[test,ml]"
```

The full replay corpus, training checkpoints, upstream simulator, and raw download queues are
not included. Experiments that need them belong to the private research repository; do not present
a public core-test result as a full private-data evaluation.

## Repository layout

| Path | Contents |
|---|---|
| `wrmbot/` | First-party Python package, tests, ML interfaces, and tools |
| `数据集/` | Public download/decode scripts without raw or decoded replay files |
| `docs/` | Rule-version audits, architecture, and upstream-source notes |
| `ROADMAP.md` / `ROADMAP.en.md` | Chinese and English public roadmaps |
| `PUBLIC_REPO_MAINTENANCE.md` | Two-repository maintenance, submission, and release rules |

## Where to start

1. [ROADMAP.en.md](ROADMAP.en.md): current milestones and next steps.
2. [wrmbot/README.md](wrmbot/README.md): first-party package, rule layer, ML interface, and tests.
3. [Hybrid Bot Architecture](docs/规则引导型混合Bot架构设计.md): design boundaries.
4. [Two-Repository Maintenance Guide](PUBLIC_REPO_MAINTENANCE.md): code submission and private-research workflow.
5. [Contributing Guide](CONTRIBUTING.md): how to recommend public players or submit code.

## License and data boundaries

First-party code and documentation use the [MIT License](LICENSE). Third-party source, replay,
datasets, official resources, and external models are not automatically covered by that license;
see [THIRD_PARTY.md](THIRD_PARTY.md), [NOTICE.md](NOTICE.md), and
[docs/上游仓库与许可证.md](docs/上游仓库与许可证.md).

Do not submit credentials, private-room links, complete replay files, checkpoints, machine-specific
paths, or training outputs. A player recommendation only needs a public ID/link, time range, and
a short description of the play style.
