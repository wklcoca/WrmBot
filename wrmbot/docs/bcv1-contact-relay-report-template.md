# BC-v1 Contact Relay Diagnostic Report

Status: prepared / synthetic-only / real checkpoint smoke pending / complete

## Qualification provenance

- Public code commit SHA:
- Independent worktree path:
- BC-v1 checkpoint path:
- Checkpoint SHA-256:
- Run manifest SHA-256:
- Generation manifest SHA-256:
- Generation name:
- Expected model-config SHA-256:
- Candidate runtime contract ID:
- Candidate runtime contract SHA-256:
- Trainer/code fingerprint:
- Formal manifest: true/false
- Synthetic manifest: true/false
- Epoch 0 complete: yes/no
- Checkpoint selection affected: no
- Test/player/v19 holdout read: no
- Human.exe/zzd used: no

## Protocol

- Seeds:
- Independent repetitions: 2 or more
- Side swap: yes
- Map dimensions:
- Truncation:
- Switch mode: `fixed_turn` / `first_contact` / `post_contact_window`
- T25 switch turn:
- Post-contact window:
- Diagnostic output directory:
- Formal training output directory touched: no

## Comparison matrix

| Reference | Reference -> Reference | Reference -> BC-v1 | BC-v1 -> Reference | BC-v1 -> BC-v1 |
|---|---:|---:|---:|---:|
| BC-v0 | | | | |
| FixedRule | | | | |
| Hunter | | | | |
| Expander | | | | |

## Metrics by comparison and side

| Comparison | Case | Focal side | Frames | Requested PASS | Executed move | Model error | Executor fallback |
|---|---|---:|---:|---:|---:|---:|---:|
| | | | | | | | |

| Comparison | Case | Opening land delta | Pre-contact move rate | First-contact turn | Contact censored | Short-window move rate | Short-window PASS rate |
|---|---|---:|---:|---:|---:|---:|---:|
| | | | | | | | |

| Comparison | Case | Winner | Truncated | Termination reason | Trajectory SHA-256 |
|---|---|---:|---:|---|---|
| | | | | | |

## Interpretation boundaries

Keep opening expansion, pre-contact exploration, first-contact response,
disadvantage recovery, and advantage conversion separate. Report confidence
intervals only after the pre-registered seed count is met. This report is
diagnostic and cannot select, promote, or reject a checkpoint.

## Gate record

- Epoch 0 checkpoint exists: pass/fail/pending
- Main Codex public commit SHA supplied: pass/fail/pending
- Independent worktree created from that SHA: pass/fail/pending
- Strict binding validation: pass/fail/pending
- Synthetic checkpoint tests: pass/fail/pending
- Real checkpoint smoke: pass/fail/pending/not run
- Full test suite: pass/fail/pending/not run
