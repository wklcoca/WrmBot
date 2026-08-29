# BC-v2 parallel development status

This is a local integration record for the isolated BC-v2 preparation tracks.
It is not a training run, a data-generation report, or an authorization to
read real replay/label assets.

The branch currently contains the committed integration baseline `dd5995e`
plus an uncommitted synthetic-only hardening pass.  The follow-on changes are
kept here for review and have not been committed, pushed, or merged into the
shared BC-v1 worktree.

The current working-tree contract fingerprints after that hardening pass are:

| Contract | SHA-256 |
| --- | --- |
| closed-loop stability | `54c681300bc964367a88b4dda931e23aa8ff05dabf2947552e5fd46d26ac8e2d` |
| model/training | `5163d9a3e14876802fe930ad265c054a5f1f65ea552218bcc861575d1e9b152f` |
| tensor materialization | `ad3dacb4dcfdb621e236a2270da4e5a825d0c13d3e32179c36c37fb073f93d6d` |
| streaming | `746e2bafb49670d6ae252c63e4f3eeb5210caa361623f0d41bbe1c6588153568` |
| candidate runtime | `26a70e6e6401648bc3e387668ae50d37cde0d106d52f24a6ec1d94ff6c3716eb` |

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
| closed-loop stability | synthetic teacher-forced/self-feedback comparison, PASS-collapse gate, deterministic scheduled-sampling plan | `ece9849` + working-tree hardening | `bcv2-closed-loop-stability-v1` / `54c681300bc964367a88b4dda931e23aa8ff05dabf2947552e5fd46d26ac8e2d` |
| model/training prototype | independent G1-input recurrent model, G2 auxiliary heads, scheduled history feedback, masked loss and finite-checked synthetic updates | integrated at `ece9849` | `bcv2-model-training-v1` / `5163d9a3e14876802fe930ad265c054a5f1f65ea552218bcc861575d1e9b152f` |
| tensor materialization | explicit RuleInput/G1/candidate bridge, fixed 16-column candidate layout, action encoding, causal history and trailing padding | integrated at `ece9849` | `bcv2-materialization-v1` / `ad3dacb4dcfdb621e236a2270da4e5a825d0c13d3e32179c36c37fb073f93d6d` |
| streaming equivalence | explicit one-frame self-feedback state and offline recurrent-equivalence gate | integrated at `ece9849` | `bcv2-streaming-inference-v1` / `746e2bafb49670d6ae252c63e4f3eeb5210caa361623f0d41bbe1c6588153568` |
| update-boundary recovery | complete synthetic train accumulator, strict mid-epoch resume arguments, and callback contract | `cc88736` | `bcv2-synthetic-recovery-v1` |
| JIT performance candidate | isolated single-update and fixed-size sequential-block `eqx.filter_jit` paths, finite gates, semantic regression, fixed time buckets, optional safe buffer donation, and synthetic benchmark | local fixed-bucket milestone; synthetic gfx942/ROCm qualification completed with JAX 0.11.1, profiler artifact review pending | `bcv2-jit-candidate-benchmark-v1` |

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
  numerators/denominators and rejects non-finite updates and optimizer state; it does not create a
  formal checkpoint or generation.
- The candidate-loss regression checks that a semantic positive receives a
  negative logit gradient while the `FREE_ACTION` sentinel receives a positive
  gradient, including when several semantic candidates are jointly positive.
  This is a synthetic mathematical guard against reintroducing the
  PASS/`FREE_ACTION` attractor; it does not measure real-data behavior.
- The follow-on materialization guard derives supervised positives from the
  checked teacher action's first executable step. It maps canonical PASS to
  only the PASS sentinel, maps an uncovered non-PASS action to only
  `FREE_ACTION`, and rejects explicit IDs outside that checked set. Thus a
  caller cannot silently make both a semantic plan and `FREE_ACTION` positive.
- The JIT performance candidate validates the same batch at the Python
  boundary, compiles only the update core, rejects non-finite optimizer state, and reports explicit float32
  equivalence tolerances. The block variant carries model/optimizer state
  through an ordered `lax.scan` and exposes a recovery boundary after each
  fixed-size block. Neither variant is wired into the default driver and
  neither can read real assets.
- The metadata-only generation preflight is now available as a fenced,
  draft-only scaffold. It binds the G0/G1/G2, candidate, materialization,
  model/training, closed-loop, streaming, and recovery contracts; checks
  replay/perspective/identity split disjointness, v19 and censoring rules,
  and requires zero asset/holdout opens. It has no payload path or reader,
  writes only below `.codex-tmp`, and explicitly cannot authorize a real
  generation. The schema, implementation, CLI, and synthetic tests are
  `bcv2-generation-preflight-v1`.
- The tensor materializer binds every candidate feature scale and global
  feature order, rejects out-of-range values instead of clipping, and builds
  only observable action masks. Its collator pads trailing frames with zero
  masks and preserves recurrent state; it has no replay or label reader.
- Supervised materialization now derives candidate positives from the checked
  teacher action when explicit IDs are omitted. A semantic match is positive
  while `FREE_ACTION` is negative; only an uncovered non-PASS action maps to
  the single `FREE_ACTION` sentinel, and PASS maps only to the PASS sentinel.
  Missing or duplicated sentinels, and empty supervised positive sets, fail closed,
  preventing the dual-positive label that can reinforce the PASS/`FREE_ACTION`
  attractor.
- The streaming helper carries only zero/reset hidden state and prior model
  action feedback. It rejects discontinuous envelopes and has a direct
  self-feedback equivalence check against the offline recurrence; it neither
  selects an Executor action nor connects to a server.
- The follow-on batch/model checks reject model history at episode boundaries,
  active frames after padding, hidden-dimension mismatches, incomplete recovery
  accumulators, and non-finite optimizer state. G2 partially censored future windows remain masked
  rather than being turned into negative labels.
- Candidate-slice accounting now excludes Executor fallback from clean
  requested-PASS counts as well as model errors; a dedicated regression test
  covers the otherwise ambiguous fallback-plus-PASS record.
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

- The current BC-v2 selection (`pytest -k bcv2`) collects 109 tests and the
  latest run passed all 109. This includes the closed-loop, materialization,
  model/training, recovery, G0/G1/G2, candidate, streaming, smoke, and JIT
  follow-on tests, plus five metadata-only generation-preflight tests and two
  sequential-block JIT tests. These are synthetic-only tests.
- The full suite was rerun after the takeover hardening and donation guard: `511 passed` (exit code 0),
  and a separate collection reports 511 tests. Historical `476`/`483`/`486`/`510` figures in earlier notes are not treated as current evidence.

- The takeover refresh benchmark (8 updates, hidden size 8, four time steps) used
  a CPU backend. The reference path measured `1.9968 s/update`; the single-update
  JIT candidate measured `0.002459 s/update` warm after a `1.4301 s` first call
  (the report's small-batch ratio was about `812x`). Final loss matched, model
  max absolute difference was `4.9e-3`, optimizer state difference was `1.5e-8`,
  and both paths reported finite optimizer state. This is a profiling result,
  not a qualification or a real-data throughput claim. The report is
  `.codex-tmp/bcv2-jit-takeover-final.json`.
- The same refresh measured the sequential block candidate (8 updates, block size
  4, hidden size 8, time bucket 32). Reference time was `7.9028 s`
  (`0.9879 s/update`); the first compile plus block took `2.2663 s`, and warm
  block time was `0.004693 s/update`. Final loss differed by `4.8e-7`, optimizer
  state by `1.5e-8`, and model parameters by `1.35e-5`; all finite gates passed.
  This is a CPU synthetic scheduling result, not a ROCm or real-data throughput
  claim.
- The optional cross-bucket smoke (lengths 3/33/65/4) compiled exactly three
  buckets (32/64/128), kept all updates and optimizer states finite, and reported
  a final model difference of `9.6e-5` versus the unpadded reference. This confirms
  bucket selection/padding behavior only; it is not evidence that a ROCm
  production run will compile in the same time.
- Synthetic ROCm qualification on the isolated AMD `gfx942` instance used the JAX
  `0.11.1` family (`jax`, `jaxlib`, `jax-rocm7-plugin`, and `jax-rocm7-pjrt`),
  because the earlier BC-v1 experience made `0.11.0` unsuitable as the primary
  compatibility baseline. The cloud reported `gpu` / `RocmDevice(id=0)` under
  ROCm `7.2.3` and opened zero real/checkpoint/holdout assets.
- The eight-update JAX 0.11.1 baseline (hidden 8, four time steps, chunk 2)
  reported `3.4120 s/update` for the Python reference and `0.014962 s/update`
  warm for the single-update candidate, about `228x` on this small synthetic
  workload. The block candidate (block size 4) reached `0.05320 s/update`
  warm; bucketed lengths 3/33/65/4 compiled exactly buckets 32/64/128 and
  reached `0.07198 s/update` warm. Losses and finite gates passed; GPU model
  differences stayed below the existing `2e-3` review tolerance.
- The opt-in donation run also passed repeated cached-batch use after adding a
  defensive copy of caller-owned batch leaves. It measured `0.014048 s/update`
  for the single-update candidate and `0.04944 s/update` for blocks; bucketed
  mode was `0.07580 s/update`, so donation is retained as an opt-in memory/
  scheduling experiment rather than enabled by default.
- `rocprofv3 --kernel-trace --memory-copy-trace --stats --summary --output-format
  csv json` completed a two-update synthetic profile on `gfx942`. The isolated
  cloud output contained kernel statistics (about 210 KB), kernel trace (about
  6.8 MB), results JSON (about 29 MB), memory-copy trace, agent info, and domain
  statistics; the summary included real `KERNEL_DISPATCH` timings. This is
  profiling evidence for launch/kernel behavior, not a claim of full-device
  occupancy or production throughput.

- `git diff --check`: passed.
- The integration worktree intentionally has an uncommitted hardening diff for
  review; the shared public worktree remains untouched.

The next allowed BC-v2 work remains synthetic/ROCm benchmarking or code review.
Real generation is explicitly waiting for the user instruction “开始真实 BC-v2
generation”; after its audit, formal training requires a second authorization.
