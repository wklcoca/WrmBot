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
| closed-loop stability | synthetic teacher-forced/self-feedback comparison, PASS-collapse gate, deterministic scheduled-sampling plan | integrated at `ece9849` | `bcv2-closed-loop-stability-v1` / `bb9786bdc80e89b6da2c7893c42e65fbcfc15eb06148ff990f4514eda0a0d908` |
| model/training prototype | independent G1-input recurrent model, G2 auxiliary heads, scheduled history feedback, masked loss and finite-checked synthetic updates | integrated at `ece9849` | `bcv2-model-training-v1` / `5163d9a3e14876802fe930ad265c054a5f1f65ea552218bcc861575d1e9b152f` |
| tensor materialization | explicit RuleInput/G1/candidate bridge, fixed 16-column candidate layout, action encoding, causal history and trailing padding | integrated at `ece9849` | `bcv2-materialization-v1` / `ad3dacb4dcfdb621e236a2270da4e5a825d0c13d3e32179c36c37fb073f93d6d` |
| streaming equivalence | explicit one-frame self-feedback state and offline recurrent-equivalence gate | integrated at `ece9849` | `bcv2-streaming-inference-v1` / `746e2bafb49670d6ae252c63e4f3eeb5210caa361623f0d41bbe1c6588153568` |
| update-boundary recovery | complete synthetic train accumulator, strict mid-epoch resume arguments, and callback contract | `cc88736` | `bcv2-synthetic-recovery-v1` |
| JIT performance candidate | isolated single-update `eqx.filter_jit` path, finite gates, semantic regression, fixed time buckets, and synthetic benchmark | local fixed-bucket milestone | `bcv2-jit-candidate-benchmark-v1` |

The local integration branch combines the completed tracks as separate
commits. All additions remain synthetic-only and isolated from the shared
public worktree and `main`.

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
- The closed-loop contract compares traces only when their turn and legal-
  action envelopes match.  It reports clean requested PASS separately from
  model errors and Executor fallback, and makes the teacher/model history
  source explicit.  Its scheduled-sampling helper is a deterministic plan,
  not a trainer or a real-data reader.
- The model/training prototype is independent of BC-v1.  It consumes only
  already-materialized G1 tensors, keeps G2 future labels on a separate
  masked-supervision path, and detaches recurrent state/model feedback at
  explicit chunk boundaries.  The synthetic driver reports raw loss
  numerators/denominators and rejects non-finite updates; it does not create a
  formal checkpoint or generation.
- The candidate-loss regression checks that a semantic positive receives a
  negative logit gradient while the `FREE_ACTION` sentinel receives a positive
  gradient, including when several semantic candidates are jointly positive.
  This is a synthetic mathematical guard against reintroducing the
  PASS/`FREE_ACTION` attractor; it does not measure real-data behavior.
- The JIT performance candidate validates the same batch at the Python
  boundary, compiles only the update core, and reports explicit float32
  equivalence tolerances. It is not wired into the default driver and cannot
  read real assets.
- The tensor materializer binds every candidate feature scale and global
  feature order, rejects out-of-range values instead of clipping, and builds
  only observable action masks. Its collator pads trailing frames with zero
  masks and preserves recurrent state; it has no replay or label reader.
- Supervised materialization now derives candidate positives from the checked
  teacher action when explicit IDs are omitted. A semantic match is positive
  while `FREE_ACTION` is negative; only an uncovered non-PASS action maps to
  the single `FREE_ACTION` sentinel, and PASS maps only to the PASS sentinel.
  Missing or duplicated sentinels fail closed, preventing the dual-positive
  label that can reinforce a PASS/`FREE_ACTION` attractor.
- The streaming helper carries only zero/reset hidden state and prior model
  action feedback. It rejects discontinuous envelopes and has a direct
  self-feedback equivalence check against the offline recurrence; it neither
  selects an Executor action nor connects to a server.
- `wrmbot/tools/run_bcv2_materialization_smoke.py` exercises the full
  synthetic bridge: two causal sequences are materialized and collated, one
  checked optimizer update is run, and every active output is decoded through
  the same candidate/action masks. It also checks an atomic update-boundary
  snapshot/reload against an uninterrupted second update and compares a
  model-feedback sequence with the one-frame streaming path. It writes only a
  fenced `.codex-tmp` report/checkpoint and records the zero-real-asset
  boundary; the report is described by
  `wrmbot/schemas/bcv2-materialization-smoke-v1.json`.
- `wrmbot/tools/run_bcv2_synthetic.py` is a fenced smoke CLI for reproducing
  the interface and writing a clearly synthetic report/checkpoint under
  `.codex-tmp`; it refuses other output roots.

## Verification

- BC-v2 completed-track tests: `35 passed`; closed-loop tests: `7 passed`;
  model/training tests: `16 passed`; materialization tests: `8 passed`;
  end-to-end materialization/recovery/streaming smoke tests: `3 passed`;
  streaming-equivalence tests: `3 passed`.
- Public full suite on the integration worktree: `486 passed` (including the
  closed-loop, model/training, materialization, recovery, streaming, and JIT
  candidate follow-on tests).
- A local synthetic run of the JIT benchmark (8 updates, hidden size 8,
  four time steps) measured about `1.48 s/update` for the reference path and
  `0.00080 s/update` after a roughly one-second first compile (about 1,800x
  for this tiny repeated batch). The final loss matched, while the model max
  absolute difference was about `4.9e-3` after eight updates; this is a
  profiling result, not a qualification or a claim about real-data
  throughput.
- The optional cross-bucket smoke (lengths 3/33/65/4) compiled exactly three
  buckets (32/64/128), kept all four updates finite, and reported a final
  model difference of `6.1e-4` versus the unpadded reference. This confirms
  bucket selection/padding behavior only; it is not evidence that a ROCm
  production run will compile in the same time.
- `git diff --check`: passed.
- The integration worktree is intended to remain clean after the fixed-bucket
  follow-on is committed; the shared public worktree remains untouched.

The next authorized step is a separate review of a real-data G0/G1
generation. It must create a new generation, manifest, split audit, and
protocol fingerprint before any G1/G2 training. No such generation exists yet;
the model, materializer, and training prototype remain synthetic-only.
