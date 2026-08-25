# BC-v2-G0 protocol boundary

BC-v2-G0 is a protocol-only generation. It establishes versioned metadata and
rollback namespace for later BC-v2 work; it does not define a model, input
features, sampler, loss, checkpoint format, or training run.

The public implementation is in `wrmbot.ml.bcv2`. The canonical contract is
`wrmbot.bcv2.g0.contract.v1`; the corresponding JSON schemas cover the
contract, manifest, attestation sidecar, and generation index.

## Frozen boundary

G0 is synthetic-fixture-only. Its manifest contains empty train, validation,
test, player-holdout, and version-holdout-v19 asset lists, and all open-attempt
counters are zero. The bundle writer writes only three metadata files:

* `manifest.json`
* `generation-index.json`
* `attestation.json`

The checker rejects extra files, non-canonical JSON, non-zero holdout access,
private asset paths, and any metadata that does not exactly match the G0
contract fingerprint.

The G0 channel schema intentionally declares zero model input channels. This
is a guard against accidentally treating BC-v1's 14-channel belief grid as a
BC-v2 input. The model schema declares no checkpoint compatibility and no
training implementation. A later generation must define a new channel/model
schema and protocol fingerprint rather than adding fields to G0.

## Generation and rollback

Generation names are deterministic:

`bcv2-g0-generation-<sequence>-<contract digest prefix>`

Rollback targets may only point to a prior generation in the same `bcv2-g0`
namespace. Cross-namespace rollback and BC-v1 fallback are forbidden. The
index and sidecar bind the manifest SHA and contract fingerprint; the sidecar
also records the public commit and implementation fingerprint.

## Scope of later work

G0 does not load labels, replay payloads, checkpoints, or real train/
validation data. G1 may define a new derived-feature channel contract only
after a separate design and leak tests. G2, G3, and later generations must
each use their own namespace, generation, checkpoint, and protocol
fingerprint. Nothing in G0 authorizes formal training or changes BC-v1.
