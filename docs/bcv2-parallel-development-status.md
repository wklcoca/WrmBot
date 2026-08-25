# BC-v2 parallel development status

This is a local integration record for the isolated BC-v2 preparation tracks.
It is not a training run, a data-generation report, or an authorization to
read real replay/label assets.

## Boundary

BC-v1 remains read-only. No BC-v1 labels, dataset lock, sampler, checkpoint,
validation selection, candidate contract, or training protocol is changed.
All work recorded here uses synthetic fixtures only. No test, player, or
version-v19 holdout was opened, and no formal generation or training asset was
created.

## Isolated tracks

| Track | Scope | Local commit | Contract/fingerprint |
| --- | --- | --- | --- |
| G0 | protocol-only namespace, schemas, manifest/index/attestation checks | `c67c9e0c9c219416a09222ab5a784bb3c2df0701` | `bcv2-g0-protocol-v1` |
| G1 | causal visible-only derived feature interface and tests | `8416c5b8f779f35021a6eadb09c0379e553808b3` | `36178a90dd93110c3aacbe5449114ae20438b51dff91a888a62d3aa2b7b1d194` |
| G2 | future-outcome/event/home-risk target side channel and masked-loss interface | `88d30c0d14bfaea94ad2c6dbae02167586b369d5` | `ba3e5cd1ba380eaa9a7670d3bb5fe2ac6f847b07b46d077619a6716c0931871c` |
| candidate/eval | coverage-only candidate runtime and behavior slices | `c504f1076e6933792766402fea19f6c1b04d057d` | `candidate-runtime-contract-v2` / `26a70e6e6401648bc3e387668ae50d37cde0d106d52f24a6ec1d94ff6c3716eb` |

The local integration branch combines these commits as four separate commits;
it does not merge them into the shared public worktree or `main`.

## Safety properties

- G0 has no model input channels and explicitly rejects BC-v1 asset mixing.
- G1 computes five bounded features from the observation prefix and map rules;
  hidden cells and future frames cannot affect the current frame.
- G2 returns future labels as a separate supervision side channel. Future
  labels are never inserted into observations or recurrent inputs; each task
  has an independent mask denominator and censored windows are not guessed.
- The candidate contract fixes generator order, per-generator Top-16 quota,
  stable rank-prefix truncation, plan-id de-duplication, and fail-closed
  validation. It is explicitly coverage-only and not authorized for training
  or online policy use.

## Verification

- BC-v2 cross-track tests: `35 passed`.
- Public full suite on the integration worktree: `437 passed in 343.29s`.
- `git diff --check`: passed.
- All five isolated worktrees and the integration worktree are clean.

The next authorized step is a separate review of a real-data G0/G1
generation. It must create a new generation, manifest, split audit, and
protocol fingerprint before any G1 training. No such generation exists yet.
