# BC-v0 Opening and First-contact Evaluation Protocol

This protocol measures local capabilities. It does not reinterpret the frozen historical 600-game artifact and does not authorize BC-v1 training.

## Causal layout

For every seed, the focal side is run once as player 0 and once as player 1. The map generator receives the same seed in all four cases. The opponent uses the selected expert for the entire game.

| Case | Focal opening | Focal continuation |
|---|---|---|
| `expert_to_expert` | expert | expert |
| `expert_to_bc_v0` | expert | BC-v0 |
| `bc_v0_to_expert` | BC-v0 | expert |
| `bc_v0_to_bc_v0` | BC-v0 | BC-v0 |

This makes the first contrast primarily about continuation (`expert_to_expert` versus `expert_to_bc_v0`) and the second primarily about opening (`expert_to_expert` versus `bc_v0_to_expert`). The fourth case measures their joint behavior. Report paired differences by seed and side; do not infer either component from global win rate alone.

## Switch semantics

- `fixed_turn`: continuation owns the decision frame where `state.time >= switch_turn`. T25 therefore switches on turn 25, not after its action.
- `first_contact`: continuation owns the first decision frame where `observation.opponent_cells` is non-empty.
- `post_contact_window`: opening owns exactly `contact_window` frames starting with first contact; continuation begins at `first_contact_turn + contact_window`.
- A game with no visible enemy is right-censored. It remains in opening/exploration denominators but not in uncensored first-contact response denominators.

Policies receive only their own fog-of-war observations. Full states are written after decisions are chosen solely for offline audit and snapshot restoration. Decision latency is excluded from trajectory identity so deterministic actions and states have a stable SHA.

## Stateful history boundary

The executable C path supports stateless BC-v0, FixedRule, Hunter, and Expander. BC-v1 continuation's
mechanical interface, turn-zero visible history, and relay lifecycle are implemented and synthetically
verified. A real formal-checkpoint relay remains qualification-gated until an epoch 0 checkpoint passes
the strict read-only binding loader. The public repository does not provide executable human.exe or zzd
adapters and must not silently substitute another policy for either one.

A distinct stateful relay policy must implement both `observe_visible(observation, player_id, key)` and `record_executed_action(actual_action)`. From simulator turn 0, the active leg consumes its visible observation through `decide` while every inactive stateful leg receives the same player's visible observation through `observe_visible`. After every completed environment step, both legs receive the actual canonical action submitted for their player. Full `GameState` is never passed to any policy method.

Midgame snapshot continuation never reconstructs a stateful policy by replaying observations. It requires a private opaque-bytes token from the same continuous source run, bound to policy ID, player ID, next turn, visible-history SHA, executed-action-history SHA, and payload SHA. The evaluator calls `restore_state(token)`, immediately calls `clone_state()`, and requires the metadata and payload fingerprint to round-trip before the first decision. Missing, mismatched, or unsupported tokens fail closed. Token payloads are never serialized into snapshot bundles or reports.

A private adapter pilot, if separately authorized, must run continuously from turn 0, observe every inactive frame, receive the executed action after every step, and provide the verified clone/restore token above for any snapshot. Neither third-party source nor private runtime artifacts belong in this public repository. BC-v1 implements the live relay lifecycle; cross-process stateful snapshot continuation still requires an externally supplied, verified opaque token. Synthetic verification establishes interface behavior only, not formal-checkpoint qualification or strength.

## Snapshot eligibility

A snapshot is eligible only when the focal player sees enemy territory after not seeing it on the preceding frame, absolute land and army gaps are within configured limits, and both land and army ratios are below the configured economy ratio. Every branch must reproduce the snapshot's state SHA before acting.

Snapshot continuation reports PASS/move rate, largest-stack concentration, destination switches, immediate reverse moves, response after enemy visibility loss, outcome, truncation, and termination reason. Snapshot branches do not swap sides because the fixed state already includes player identity and spawn location; coverage should instead include eligible snapshots from both focal player IDs.

## Capability report

- `opening_expansion`: pre-boundary land delta and PASS/move rate.
- `pre_contact_exploration`: visible-cell growth and unique move destinations before contact.
- `first_contact_response`: the first five contact frames plus concentration, target switching, reverse moves, and visibility-loss response.
- `disadvantage_recovery`: only branches behind in land or armies at continuation start.
- `advantage_conversion`: only branches ahead in both land and armies at continuation start.

Every rate includes its frame denominator. Wins, truncations, censoring, illegal actions, model errors, and termination reasons remain separate fields.

Requested PASS, executed move, model error, and Executor fallback are independent diagnostics with the same decision-frame denominator. A model-error PASS is not a requested PASS. An `ExecutionStatus.FALLBACK_PASS` is an Executor fallback, not a normal strategy PASS.

## Recommended BC-v1 opening gates

Freeze thresholds before formal BC-v1 evaluation and use non-holdout seeds. Recommended gates are:

1. Safety and repeatability: zero illegal actions and model-error frames; every independent repeat has the same trajectory SHA; every snapshot branch has the declared initial-state SHA.
2. Opening activity: turns 5-25 PASS-rate 95% upper confidence bound at most 10%. Report turns 1-4 separately because early forced passes can be legal.
3. Expansion improvement: paired BC-v1 minus BC-v0 T25 land-delta confidence interval has lower bound above zero, with no greater than five percentage-point regression in pre-contact move rate.
4. Exploration non-inferiority: paired visible-cell peak and unique-destination metrics have lower confidence bounds no worse than 5% below BC-v0.
5. Contact response: uncensored five-frame move rate is non-inferior to BC-v0 by five percentage points and target reversal rate does not increase by more than five percentage points.
6. Balanced snapshots: disadvantage-recovery and advantage-conversion score confidence bounds are non-inferior to BC-v0 by five percentage points; report teacher comparisons descriptively until executable adapters are validated.
7. Sample size: use the minimal fixed-seed run only as an interface smoke, at least 100 swapped seed pairs for threshold calibration, and the existing 500-pair standard for a formal strength gate.

If map sizes vary, stratify all thresholds by size or normalize land deltas by available pre-contact turns. Do not average away censoring or truncation.
