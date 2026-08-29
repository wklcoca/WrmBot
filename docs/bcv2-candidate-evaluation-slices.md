# BC-v2 candidate evaluation slices (draft)

This is a coverage-only skeleton for BC-v2-G3 preparation. It is not a
training sampler, online policy contract, or source of strategic filtering.
The versioned candidate contract is
`candidate-runtime-contract-v2`, SHA-256
`26a70e6e6401648bc3e387668ae50d37cde0d106d52f24a6ec1d94ff6c3716eb`.

The runtime enumerates the fixed generator set in contract order, keeps the
stable per-generator rank prefix, de-duplicates only identical `plan_id`
values, and appends `FREE_ACTION` and canonical `PASS` sentinels. Candidate
membership never depends on a wall-clock budget and no candidate is removed
because of a strategic phase or threat heuristic. Illegal plans, malformed
generator output, contract mismatch, stale turns, and plan-id collisions fail
closed.

Evaluation records retain separate counters for candidate coverage, legal
actions, requested `PASS`, executed moves, model errors, candidate errors, and
Executor fallback. A model error or Executor fallback is never counted as a
clean requested `PASS`.
Candidate coverage is defined by the plan's first executable action, because
the executor commits only that step on the current turn; later route steps do
not receive credit for the current teacher action.

The synthetic fixtures cover opening, pre-contact, a no-contact episode with
only the canonical legal `PASS`, first-contact, defense, and termination.
They contain no replay, label, player, checkpoint, or holdout payload. Any
future real-data generation needs a new approved protocol and manifest; this
draft must not be imported by BC-v1 training or online policy paths.
