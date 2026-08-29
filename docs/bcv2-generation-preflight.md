# BC-v2 generation preflight（draft only）

`wrmbot.bcv2_generation_preflight` is the final metadata-only preparation
layer before a real BC-v2 generation.  It is deliberately not a data loader
and not a generation writer.  It accepts only caller-produced SHA-256 keys
for replay, perspective, and identity metadata; it never accepts a payload
path and never opens replay, label, checkpoint, test, player-holdout, or
version-v19 content.

## What it checks

- exact binding of the G0, G1, G2, candidate, materialization, model/training,
  closed-loop, streaming, and recovery contracts;
- unique perspective keys and replay-level disjointness across all splits;
- player-holdout identity disjointness from train/validation;
- version 19 restricted to the version-holdout split;
- eligible rows restricted to train/validation;
- excluded rows carrying an explicit failure reason;
- censored rows using `mask_future`, never an invented negative label;
- an explicit zero-open/no-payload audit.

The generated document always has `status: "draft_only"`,
`real_generation_authorized: false`, `formal_training_authorized: false`, and
`does_not_authorize_generation: true`.  Its generation ID is a deterministic
metadata identifier, not a published generation.  The writer is fenced to an
ignored `.codex-tmp` directory and refuses to overwrite an existing file.

## Synthetic command

From the repository root, after installing the normal test/ML dependencies:

```powershell
$env:PYTHONPATH = (Resolve-Path .\wrmbot\src).Path
python .\wrmbot\tools\prepare_bcv2_generation.py `
  --output .\.codex-tmp\bcv2-generation-preflight.json `
  --public-commit 0000000000000000000000000000000000000000 `
  --implementation-fingerprint 0000000000000000000000000000000000000000000000000000000000000000
```

The command uses a tiny payload-free synthetic catalog.  It is useful for
checking the contract envelope and output shape only; it does not create a
real generation and does not authorize training.  A future private runner
must receive separate user authorization, bind its own reviewed metadata
adapter, and repeat the same checks while opening only approved
train/validation assets.

The machine-readable shape is
`wrmbot/schemas/bcv2-generation-preflight-v1.json`; the tests are
`wrmbot/tests/test_bcv2_generation_preflight.py`.
