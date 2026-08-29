# BC-v2 closed-loop stability contract

This document records the synthetic-only stability layer added after the
BC-v1 relay showed a recurrent `PASS` attractor.  It is a diagnostic and
sampling contract, not a training authorization.  It does not read replay or
label assets, load a checkpoint, alter BC-v1, or connect a policy to a live
server.

## Contract binding

- protocol: `bcv2-closed-loop-stability-v1`
- version: `1`
- implementation: `wrmbot.evaluation.closed_loop`
- the canonical contract description is hashed by
  `BCV2_CLOSED_LOOP_CONTRACT_SHA256`;
- report shape is described by
  `wrmbot/schemas/bcv2-closed-loop-stability-v1.json`.

The fingerprint covers the frame semantics, metric denominators, gate rules,
and scheduled-sampling draw procedure.  A future implementation must record
the fingerprint in a new BC-v2 generation rather than adding these fields to
a BC-v1 manifest.

## Closed-loop frame

The evaluator consumes an already-materialized tuple of frames.  Each frame
has a contiguous `turn` beginning at zero, a count of currently legal
non-PASS actions, and an explicit `history_source` (`teacher` or `model`).
`teacher_pass` is an optional reference label.  A normal frame records both
the policy request and the actual execution as booleans.  If no policy output
exists, `model_error` is recorded instead; an Executor correction is recorded
in `executor_fallback` and is never silently reclassified as a requested
PASS.

The trace validator rejects turn gaps, missing decisions, invalid types, and
ambiguous error records.  It does not infer legality or repair an action.
The first frame must use `teacher` history because turn zero has no prior
model action.  If a frame records an execution alongside `model_error`, it
must also explicitly record `executor_fallback`; unexplained execution is
rejected rather than counted as a clean PASS or move.

## Metrics and gate

`evaluate_closed_loop` returns counters for requested decisions, clean
requested PASS, requested non-PASS, actual moves, model errors, Executor
fallbacks, teacher-label coverage, history-source counts, and first move turn.
It also reports `max_legal_pass_streak`: consecutive clean requested PASS
frames while at least one non-PASS action was legal.  Errors and fallbacks
break a streak and remain separate counters.

The default gate allows at most eight such frames and fails closed on any
model error, Executor fallback, or longer streak.  The threshold is an
explicit diagnostic parameter; it is not a claim that every strategic PASS is
wrong.  `compare_closed_loop_traces` requires equal frame count, turns,
teacher labels, and legal-action envelope before reporting deltas.  This makes
teacher-forced versus self-feedback comparisons meaningful without exposing
future state.

## Scheduled sampling plan

`BCV2ScheduledSamplingSchedule` is a pure, deterministic plan for a future
trainer:

1. use teacher history during `warmup_steps`;
2. linearly ramp the model-history probability over `ramp_steps`;
3. cap it at `max_model_probability`;
4. choose each source with a SHA-256 counter draw keyed by protocol, seed,
   optimizer step, and frame index.

Turn zero is always assigned the teacher source because there is no previous
action to feed back.  No process-global RNG state is used.  The class only
chooses a source; it does not execute a model or mutate a training batch.

## Scope before real generation

The fixtures and tests intentionally contain no map, replay ID, player name,
label, checkpoint, or holdout payload.  Before a real G0/G1/G2/G3 generation
is considered, a separate authorized run must bind:

- the exact observation and candidate contracts;
- train/validation split and leakage audit;
- the closed-loop contract fingerprint and schedule parameters;
- online/offline causal-history equivalence;
- finite checks, recovery behavior, and a no-holdout-open audit.

Until that review occurs, this module remains an isolated evaluator and does
not authorize real-data generation, BC-v2 training, or online use.
