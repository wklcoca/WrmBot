# BC-v2-G2 auxiliary-task contract (mock/interface only)

BC-v2-G2 is a separate experimental generation. This document and
`wrmbot.ml.bcv2_g2` define only a synthetic-safe target/loss interface. They do
not change BC-v1's 14-channel input, sampler, labels, data lock, checkpoint,
candidate contract, validation selection, or training objective.

## Version binding

- target schema: `bcv2-g2-auxiliary-target-v1`
- protocol: `bcv2-g2-auxiliary-protocol-v1`
- schema fingerprint: generated from the canonical `BCV2G2TargetSchema`
- event order: `ownership_change`, `army_change`, `contact`
- event horizon: 8 strictly future turns
- home-risk horizon: 8 strictly future turns

The schema fingerprint must be stored in a future G2 manifest. It must not be
written into a BC-v1 manifest or used to reinterpret a BC-v1 checkpoint.

## Target semantics

The builder consumes a supervision-side sequence of label records and returns
targets separately from model inputs:

- `terminal_outcome`: a scalar value target in `[0, 1]`, masked when no
  consistent terminal label is available;
- event targets: whether an event occurs in the next eight turns;
- home-risk target: whether `home_lost` occurs in the next eight turns.

Event and home-risk labels that are unavailable in the future window are
censored with mask `0`; they are not guessed as negative. If any record in the
eligible future suffix is missing the required label, the whole target for
that task/frame is censored. The current turn is not included in its own
future window. No target field is added to an observation or belief input.
`strip_bcv2_g2_target_fields` is a defensive synthetic/integration helper for
checking this separation.

## Loss and denominator contract

`bcv2_g2_auxiliary_loss` accepts mock value predictions, event logits and
home-risk logits. Every task has an independent binary mask and raw
denominator:

```
task_loss = sum(mask * per_item_loss) / max(sum(mask), 1)
```

The raw denominator is returned for audit. A task with no valid labels
contributes zero. Non-finite predictions/targets, non-binary masks, shape
mismatches, and out-of-range targets fail closed. The function does not call or
modify `bcv1_loss`; G2 weights are not BC-v1 weights.

## What is deliberately absent

There is no real replay reader, sampler, model head, checkpoint writer,
normalization statistic, holdout reader, or formal training entry point in G2
yet. A real G2 generation requires a new protocol/fingerprint and independent
train/validation artifacts after this interface passes review.
