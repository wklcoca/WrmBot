# BC-v2-G1 feature contract

This document records the synthetic-only first generation of derived input
features. It does not modify the BC-v1 14-channel belief grid, its labels,
checkpoint, dataset lock, sampler, or training protocol.

Contract ID: `bcv2-g1-feature-contract-v1`

## Causal input rule

For a frame at turn `t`, the implementation consumes only the contiguous
`RuleInput` prefix beginning at turn 0 and ending at `t`, plus the explicit
`BCV2G1MapRules` normalization constants. It never reads fields from a hidden
cell. An offline caller can pass a longer episode with `upto_turn=t`; the
implementation truncates to that causal prefix. The online adapter enforces
turn-zero initialization and contiguous turns and calls the same function.

## Channels

The output is five channel-major float grids, preserving the order below:

1. `threat_pressure`: visible enemy army facts propagated over paths formed
   only by visible traversable cells. Unknown cells and mountains are zero and
   are never traversed. This is a bounded belief-derived pressure, not a claim
   about hidden enemy positions.
2. `army_delta`: current minus previous armies only when both observations are
   visible and the observed owner is unchanged; otherwise zero.
3. `ownership_freshness`: turns since the last visible owner fact, clipped to
   the configured horizon. Unknown cells are `1.0`, currently visible owner
   facts are `0.0`, and mountains are `0.0` because ownership does not apply.
4. `distance_to_own_general`: normalized path distance to a visible own
   general, using only visible traversable cells; unreachable/no-target cells
   are `1.0`.
5. `distance_to_known_enemy`: normalized path distance to a visible enemy cell,
   with the same conservative unreachable/no-target convention (`1.0` for
   unknown, blocked, unreachable, or no-target cells).

All channels are finite and bounded. The feature contract and map-rule values
are included in each frame's provenance and SHA-256 representation.

## Scope and gates

The implementation is a mock/fixture interface only. It does not import or
alter BC-v1 model/trainer code, does not read real labels or holdout shards,
and does not generate training assets. Before any G1 data generation, repeat
the tests for future-frame invariance, hidden-field isolation, turn-0 reset,
mountain/boundary handling, offline/online equality, finite outputs, and
deterministic SHA-256 output.
