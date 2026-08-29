# BC-v2 offline streaming-inference contract

This contract makes BC-v2's recurrent inference state explicit before any
real-data generation or online policy adapter is considered. It operates only
on already-materialized in-memory frames. It does not read replay, labels,
checkpoints, or holdout assets; it does not invoke an Executor or make a
network call.

## Binding

- protocol: `bcv2-streaming-inference-v1`
- runtime module: `wrmbot.ml.bcv2_streaming`
- fingerprint: `746e2bafb49670d6ae252c63e4f3eeb5210caa361623f0d41bbe1c6588153568`
- schema: `wrmbot/schemas/bcv2-streaming-inference-v1.json`

The fingerprint binds the current model contract and tensor-materialization
contract. Either predecessor changing requires a new streaming contract,
rather than silently reusing a prior recurrent state.

## Causal state

`begin_bcv2_stream` creates an episode state with zero hidden units and the
canonical PASS feedback vector. `bcv2_stream_step` accepts exactly the next
turn's `BCV2MaterializedFrame`, uses only the carried hidden state and prior
model action feedback, then produces the following state. It rejects turn,
player, board-shape, candidate-feature, episode-start, and hidden-dimension
discontinuities before model execution.

The training-side `teacher_previous_action` field is deliberately ignored by
streaming inference. It cannot alter an online action after turn zero. The
stream helper also does not select or execute a game move; callers can use the
existing checked offline selection helper for diagnostics only.

## Offline equivalence gate

`evaluate_bcv2_streaming_equivalence` compares one-frame streaming outputs
with `bcv2_forward` on the same contiguous sequence when the batch uses
teacher history at turn zero and model history thereafter. It checks active
candidate logits, action logits, value, G2 events, home-risk logits, and the
final hidden state with an explicit `1e-6` tolerance.

This is a causal implementation gate, not a strength result. Passing it only
shows that an eventual online adapter has a well-defined recurrent reference;
it does not authorize network use, real data, training, or a checkpoint.
