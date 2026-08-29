# BC-v2 model/training contract

This document describes the synthetic-only BC-v2 model interface added after
the G0/G1/G2 protocol tracks. It is preparation work, not an authorization to
read a replay, label, checkpoint, or holdout asset.

## Input boundary

Each frame is supplied as a `BCV2SequenceBatch` containing the five causal G1
feature channels, two normalized position channels, four scalar observable
features, a fixed candidate-feature matrix, and the previous-action vector.
The G1 projection is the only derived feature source. Future G2 labels are
stored in separate target and mask fields and are never passed to
`BCV2Model.step`.

The candidate matrix has 16 fixed columns: the 13 rule features in
`FEATURE_ORDER`, followed by normalized target row, target column, and plan
type index. Raw rule features use the scales in the
`bcv2-materialization-v1` contract; values outside `[-1, 1]` are rejected,
not clipped. Scalar global features are, in order, turn divided by 2048,
visible-cell fraction, own visible army divided by 128, and enemy visible
army divided by 128. The materializer also builds the nine-class observable
action mask (`PASS`, then full/split directional classes) and checks that a
supervised teacher action is legal.

The model contract binds the v2 candidate runtime contract by both ID and
SHA; a later candidate-generator change therefore requires a new model
contract rather than an implicit checkpoint reuse.

The batch validator requires finite float32 values, binary masks, bounded G1
and position inputs, a legal action and candidate on every active frame, and
an action/candidate target on every supervised frame. `loss_mask` cannot
exceed `step_mask`; padding is trailing-only; episode boundaries must use
teacher history; and turn zero cannot use model-generated history.

## Model heads

The independent recurrent model has five outputs:

* a masked multi-positive candidate logit for each supplied candidate;
* a spatial action logit map (nine canonical action classes);
* a terminal value estimate;
* three G2 future-event logits (`ownership_change`, `army_change`, `contact`);
* a home-loss-risk logit.

G2 heads are auxiliary supervision only. Their targets are independently
masked and normalized, so censored future windows contribute zero rather than
an invented negative label.

## History and training

The recurrent state starts at zero (or an explicitly supplied continuation)
and is reset at `episode_start`. Every episode boundary uses teacher history;
model-generated history is forbidden on the reset frame. At turn zero the
teacher PASS sentinel is required. Later frames choose teacher or model
previous-action history using
the deterministic `BCV2ScheduledSamplingSchedule`; model feedback is an
argmax action vector with `stop_gradient`. Fixed chunk boundaries detach both
hidden state and model feedback.

Padding frames use the same fixed-shape computation for compilation
stability, but their outputs are zeroed and the recurrent state/history are
preserved; padding therefore cannot alter a later active frame.

`bcv2_train_step` performs one checked optimizer update and rejects non-finite
losses, gradients, updates, optimizer state, or parameters. `run_bcv2_synthetic_training`
repeats those updates in deterministic batch order, reports raw numerators and
denominators, and evaluates validation with teacher history and no updates.

The synthetic driver also exposes an update-boundary continuation interface.
`recovery_callback` receives the completed epoch/update counters, model,
optimizer state, latest loss, and a complete copy of the train accumulator after
each update. A caller can persist that state with `write_bcv2_recovery`; a later
call supplies the loaded state through `start_update`, `global_step`, and
`initial_train_accumulator`. The accumulator must contain every raw
numerator/denominator and history counter, and its update count must equal
`start_update`; incomplete or mismatched state is rejected before training.
The callback is intentionally in-memory at this layer and does not authorize a
real-data checkpoint or generation.

`write_bcv2_recovery`/`load_bcv2_recovery` provide an update-boundary,
synthetic-only snapshot. The model and optimizer files plus canonical metadata
are written in a staging directory and atomically published. The snapshot
requires the complete train accumulator and binds its `optimizer_updates` to
`next_update`; loading checks the expected counters, configuration SHA, file
SHA values, and the explicit zero-asset/zero-holdout boundary.

`materialize_bcv2_frame` and
`collate_bcv2_materialized_sequences` are the checked synthetic bridge from a
`RuleInput`, a G1 frame, and a v2 candidate-runtime result to that batch. They
require contiguous turn-zero sequences, make previous-action history explicit,
and add only trailing zero-mask padding. The candidate runtime remains
coverage-only; this bridge does not authorize it for online inference or real
data generation.

`select_bcv2_materialized_frame` can decode a single synthetic/offline output
through that same checked candidate/action mask, including stable plan-id and
primitive-action tie breaking. It deliberately returns a selection only: it
does not call a simulator, connect to a server, or turn the coverage-only
candidate contract into an online policy authorization.

`materialize_bcv2_sequence` is the convenience path for an in-memory,
turn-zero contiguous observation sequence. It advances the causal G1 state and
the candidate runtime in lockstep and requires any teacher-action history to
be supplied explicitly.

For supervised frames, `materialize_bcv2_frame` and
`materialize_bcv2_sequence` can derive `positive_mask` from the teacher action
with `positive_bcv2_plan_ids_for_action`. A semantic candidate whose first
executable action is the observed non-PASS action is positive and
`FREE_ACTION` is excluded; a
non-PASS action with no semantic representation maps to the single
`FREE_ACTION` sentinel, while canonical PASS maps only to the PASS sentinel.
Explicit positive IDs, when used for an audited multi-positive subset, must be
contained in that checked action-compatible set. The helper rejects an action
outside the observable-action set and rejects missing or duplicated sentinels.
This keeps candidate-label construction deterministic and prevents an
accidental dual semantic/`FREE_ACTION` positive label.

`begin_bcv2_stream`/`bcv2_stream_step` hold the corresponding inference-side
state for one already-materialized frame at a time. They always use model
feedback after turn zero and deliberately ignore the training-side teacher
history field. `evaluate_bcv2_streaming_equivalence` compares that stream with
the batch recurrence under model feedback. These are offline equivalence
helpers, not an Executor or live-server adapter; their contract is documented
in `docs/bcv2-streaming-inference-contract.md`.

`wrmbot/tools/run_bcv2_materialization_smoke.py` exercises this bridge end to
end on two short synthetic sequences: it materializes and collates the frames,
performs one finite-checked optimizer update, and decodes every active frame
through the candidate/action masks. It also writes an atomic synthetic
update-boundary snapshot after a first update, reloads it, and verifies that
the resumed second update agrees with an uninterrupted two-update control.
The same report also runs the post-update sequence through
`evaluate_bcv2_streaming_equivalence`, proving that one-frame model-feedback
steps match the batch recurrence within the streaming contract tolerance.
Its output is fenced under `.codex-tmp` and includes no real replay, label,
holdout, or formal-generation payload. The report shape is described by
`wrmbot/schemas/bcv2-materialization-smoke-v1.json`.

## Explicit boundary

The current implementation is intentionally synthetic-only. It does not
construct a real G0 generation, does not load BC-v1 checkpoints, and does not
provide an online policy adapter. Before real-data use, a separate generation
must bind G0/G1/G2 contracts, split/identity provenance, candidate coverage,
and a reviewed loss/scheduled-sampling plan. A model checkpoint from this
prototype is not a formal BC-v2 checkpoint.

The machine-readable contract is
`wrmbot/schemas/bcv2-model-training-v1.json`; its runtime fingerprint is
`BCV2_MODEL_CONTRACT_SHA256`. The tensor-boundary schema is
`wrmbot/schemas/bcv2-materialization-v1.json`, with runtime fingerprint
`BCV2_MATERIALIZATION_CONTRACT_SHA256`.
