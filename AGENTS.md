# WrmBot public repository agent instructions

This repository is the source of truth for first-party WrmBot code, tests,
tools, configuration, and public documentation.

At the start of every task:

1. Read `README.md`, `总体计划.md`, and `PUBLIC_REPO_MAINTENANCE.md`.
2. Run `git status --short --branch`, `git log -5 --oneline`, and
   `git diff --stat`.
3. Preserve all pre-existing user changes. Never reset, clean, or auto-stash.

## Mobile and cloud work

- A fresh/cloud task must start from current `origin/main` on a branch named
  `codex/mobile-YYYYMMDD-<slug>`.
- Never commit directly to `main`, auto-merge a mobile branch, or claim access
  to local ignored artifacts.
- Use Python 3.12 and `wrmbot/requirements-cloud-lock.txt` for the reproducible
  CPU environment.
- Run targeted tests first and the full WrmBot suite for behavior changes.

## Public boundary

- Do not add raw or decoded replay payloads, labels, checkpoints, private player
  identities, private profile URLs, private matchup results, credentials,
  machine-local paths, or experiment reports.
- Do not copy source from license-unconfirmed third-party snapshots.
- Public fixtures must be minimal, synthetic, and license-safe.
- Never connect test policies to the human server.

Before committing, run `git diff --check`, inspect the staged file list, and
confirm the public-boundary scan is clean. Push only after explicit user
authorization.
