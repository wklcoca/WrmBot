# BC-v0 Opening and Contact Control Evaluation

> Status: exploratory controlled evaluation. These games are not part of the historical 600-game result and do not repair or replace that frozen artifact.

## Provenance

- Public code commit:
- BC-v0 checkpoint SHA-256:
- Checkpoint manifest SHA-256:
- Simulator/version:
- Map dimensions:
- Seeds:
- Independent runs: 2
- Side swap: yes
- Trajectory determinism: pass/fail
- Expert adapter and version:
- Expert adapter limitation:
- Stateful history mode: stateless / validated clone-restore
- Visible-history SHA:
- Executed-action-history SHA:
- Clone/restore round-trip: pass/fail/not applicable

## Protocol

- Fixed switch: T25, where the continuation policy owns the decision frame whose simulator turn is 25.
- First-contact switch: continuation owns the first frame where enemy territory is visible in the focal player's observation.
- Post-contact window: opening owns `N` turns beginning at first visibility; continuation starts at `first_contact_turn + N`.
- No-contact games: report `contact.censored=true`; never impute a contact turn.
- Opponent: fixed expert for the whole game. The focal schedule is one of expert-to-expert, expert-to-BC-v0, BC-v0-to-expert, or BC-v0-to-BC-v0.

## Opening Expansion

Report pre-boundary land delta, PASS/move rates, and denominators by group and side. Do not use final wins as a substitute for this section.

## Pre-contact Exploration

Report visible-cell growth, unique move destinations, no-contact censoring, and side-specific differences.

## First-contact Response

Report the fixed five-frame response window: PASS/move rates, concentration change, target switches, immediate back-and-forth moves, and actions after enemy visibility is lost.

## Disadvantage Recovery

Condition only on states where the focal side starts the continuation phase behind in land or armies. Report starting/final gaps, recovery definition, terminations, and truncations.

## Advantage Conversion

Condition only on states where the focal side starts ahead in both land and armies. Report wins, truncations, and termination reasons.

## Balanced Contact Snapshots

- Land-gap threshold:
- Army-gap threshold:
- Maximum economy ratio:
- Enemy newly visible: required
- Snapshot bundle SHA-256:
- Identical initial-state SHA across branches: pass/fail

Compare BC-v0 and every executable, explicitly identified policy from the same snapshot. The public repository does not provide human.exe or zzd adapters; report them as unavailable in public C outputs rather than substituting another policy. Never imply live or production qualification from a private pilot.

## Diagnostics

For every policy and phase, report the following frame counts over the same decision-frame denominator:

| Policy/case | Decision frames | Requested PASS | Executed move | Model error | Executor fallback |
|---|---:|---:|---:|---:|---:|
| | | | | | |

Model-error and Executor-fallback PASS frames must not be counted as requested strategy PASS.

## Limitations

- No test/holdout data was read.
- No formal training, BC-v1 modification, or B2/C1 generation change occurred.
- Public C supports BC-v0/FixedRule/Hunter/Expander. BC-v1 continuation's mechanical relay contract is implemented and synthetically verified; real formal-checkpoint relay remains qualification-gated. Cross-process stateful snapshots require a verified opaque token. No human.exe/zzd executable adapter or private pilot artifact is included.
- Exploratory outcomes are not a global strength conclusion.
- List adapter, simulator, map-distribution, sample-size, censoring, and truncation limitations here.

## BC-v1 Opening Acceptance Recommendation

Pre-register thresholds only after a BC-v0 baseline is measured on the frozen non-holdout seed suite. Suggested gates: deterministic trajectory SHA, zero illegal/model-error frames, bounded early PASS rate, positive T25 land delta relative to BC-v0, non-inferior first-contact move rate, and no regression in balanced-snapshot recovery/conversion. Report paired confidence intervals rather than point estimates alone.
