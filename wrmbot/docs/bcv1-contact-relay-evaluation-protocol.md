# BC-v1 Contact Relay Evaluation Protocol

This is a read-only, diagnostic protocol for an already-produced BC-v1
checkpoint. It does not select a checkpoint, alter a training manifest, read a
training slice, or write into a formal training output directory. The real
checkpoint smoke is gated on epoch 0 completion and a clean local public commit
SHA supplied by the main Codex.

## Relay schedule

For each fixed seed, map, and spawn assignment, run both focal sides and at
least two independent repetitions. The four focal schedules are:

| Case | Opening | Continuation |
|---|---|---|
| `<reference>_to_<reference>` | reference | reference |
| `<reference>_to_bc-v1` | reference | BC-v1 |
| `bc-v1_to_<reference>` | BC-v1 | reference |
| `bc-v1_to_bc-v1` | BC-v1 | BC-v1 |

Run the same schedule independently for `bc-v0`, `fixed-rule`, `hunter`, and
`expander`. The reference policy remains the full-game opponent for its own
comparison. Seeds and focal side assignments are identical across comparisons.

The switch modes are:

- `fixed_turn --switch-turn 25`: continuation owns simulator turn 25.
- `first_contact`: continuation owns the first frame where the focal player's
  visible observation contains enemy territory.
- `post_contact_window --contact-window N`: opening owns the first `N` contact
  frames, then BC-v1/reference continuation begins.

No-contact games are right-censored and retain their opening/pre-contact
denominators. They do not receive an imputed first-contact turn.

## Observation and history contract

Policies receive only their own player-visible `Observation`. Full
`GameState` is retained solely in the trajectory for simulator audit. BC-v1
must be started at simulator turn 0 for every branch. Its belief grid, recurrent
hidden state, and previous-action feature are updated causally from visible
frames; after every simulator step the Executor's actual submitted action is
passed to `record_executed_action(actual_action)`.

Inactive stateful relay legs still receive `observe_visible` on every frame.
The relay must fail closed if BC-v1 history is discontinuous, if the policy
does not implement the complete history contract, or if a policy exception
cannot be classified.

## Checkpoint qualification

The `bc-v1-relay` command accepts only a generation-local `model.eqx`, its
canonical run manifest, its canonical generation manifest, and an expected
model-config JSON. Before any simulator step it verifies:

1. `formal=true` and `synthetic=false` in the run manifest;
2. exact model config, candidate contract ID and candidate contract SHA;
3. exact expected public commit SHA and trainer/code fingerprint;
4. exact generation name and `model.eqx` path;
5. model, optimizer, sequence-plan, and training-state hashes;
6. run-manifest, generation-state, training-config, and sequence-plan bindings.

Missing or mismatched values fail closed. The loader does not read test,
player, or v19 holdout data. It does not call training, sampling, attestation,
checkpoint selection, or generation publication APIs.

## Command shape

The command below is a template only. Do not run it until epoch 0 exists and
the main Codex has provided the clean public commit SHA and the corresponding
independent worktree has been created.

```powershell
$env:PYTHONPATH=(Resolve-Path 'wrmbot\src').Path
python wrmbot/tools/run_contact_relay_eval.py bc-v1-relay <diagnostic-output> `
  --bc-v1-checkpoint <generation>\model.eqx `
  --bc-v1-run-manifest <run>\run-manifest.json `
  --bc-v1-generation-manifest <generation>\generation-manifest.json `
  --bc-v1-generation <generation-name> `
  --bc-v1-public-commit <40-hex-public-sha> `
  --bc-v1-code-sha <64-hex-trainer-code-fingerprint> `
  --bc-v1-model-config <expected-config.json> `
  --bc-v0-checkpoint <bc-v0-checkpoint> `
  --bc-v0-manifest <bc-v0-manifest> `
  --references bc-v0,fixed-rule,hunter,expander `
  --switch-mode fixed_turn --switch-turn 25 `
  --seed-start 0 --seed-count 1 --repetitions 2
```

Repeat with `--switch-mode first_contact` and
`--switch-mode post_contact_window --contact-window N`. Output must be a new
diagnostic directory, never the trainer's formal output directory.

## Diagnostic metrics

Report separately, with frame denominators:

- requested PASS;
- executed move;
- model error;
- Executor fallback;
- opening land expansion and PASS rate;
- pre-contact move rate and visible-cell exploration;
- first-contact turn and censoring;
- short-window post-contact PASS/move behavior;
- termination reason, truncation, winner, and trajectory SHA.

These are causal diagnostics only. They must not change checkpoint selection,
early stopping, promotion, or the historical 600-game conclusion.
