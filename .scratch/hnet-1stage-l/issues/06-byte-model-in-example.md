# 06: A byte model in burn-mamba-example

Type: grilling

Status: resolved

Map: `../map.md`

## Question

How does burn-mamba-example run a model that has no tokenizer file?

- The model has one asset (the weights). The other examples have two assets.
- BOS (254) goes before the prompt. EOS (255) stops the generation.
- UTF-8 streaming decode: keep the bytes until they decode, as goombalab's
  `generate.py` does.
- Fetch the `refs/pr/1` revision from the hub.
- A native-only feature (like `mamba2-130m`). The shared code must still compile
  for wasm when this feature is off.
- How the example shows forward/step agreement, as the other examples do.

## Answer

The model is one more entry in `CHECKPOINTS`, with the id and the feature
`hnet-1stage-l`. Enums for the network, the caches and the tokenizer let it use
the run wrapper of the other checkpoints. The tokenizer is code, so the weights
are the only asset. One correction to the question: `mamba2-130m` has a web
demo, so `hnet-1stage-l` is the first native-only checkpoint.

The paths below are in burn-mamba-example, unless the text names another repo.

### Prerequisite tickets

These two tickets are separate, and they come before any H-Net work:

1. **burn-stack:** reconcile the `main` and `hybrid` branches, with a minor
   version bump.
2. **burn-mamba-example:** move from burn-mamba 0.76.0 and burn-stack 0.38.0 to
   the current API. This includes `MambaScanOptions`, `Vec<MambaCache>` and
   `fresh_caches`, and it removes `has_learnable_init_state`.

### Checkpoint spec and run wrapper

- `CheckpointSpec` has two new fields: an enum for the network and an enum for
  the tokenizer. `assets.rs` changes to read these enum fields.
- The shared run wrapper holds a matching `Network` enum and a caches enum:
  - `Mamba(MambaVocabNet)`
  - `HNet(HNetVocabNetwork<Mamba2, CausalSoftmaxAttention>)`, behind the
    `hnet-1stage-l` feature.
- `run_sequential` and `run_parallel` stay one copy each. They call the enums.
- **Build.** `HNetVocabShape::init(&[stage], &main, device)` builds the
  network. burn-stack has no `HNetVocabNetworkConfig`. `MambaHNetVocabNet` of
  burn-mamba does not fit, because it has Mamba on both sides.
- **Flag input and flag output.** `HNetVocabNetwork` takes pairs
  `(token, flag)` and gives `vocab + 1` logits. The last logit is the flag
  logit. The H-Net arm sets each flag to 0, and it keeps only the first 256
  logits. The checkpoint has no weights for the flag head, so its logit has no
  meaning and must not reach the sampler.
- The wasm `MambaWrapperBuilder` stays on `MambaVocabNet`.

### Feature, order and wasm

- The feature is `hnet-1stage-l = ["mamba2", "softmax-attention"]`.
- The entry is **last** in `CHECKPOINTS`. So a native build with several
  checkpoints does not load the 2.72 GB file by default (peak RSS of 4.80 GiB,
  ticket 05). `MAMBA_CHECKPOINT=hnet-1stage-l` selects it.
- A wasm build with this feature stops at a `compile_error!`. With the feature
  off, the shared code compiles for wasm.
- The checkpoint has no `frontend/` directory and no deploy step. The "Add a
  checkpoint" checklist states this exemption for a native-only checkpoint.

### Byte tokenizer and streaming decode

- `Tokenizer` becomes an enum with a `Byte` variant. This variant has no asset
  to fetch.
- **Encode:** `[254] + utf8(prompt)`.
- **EOS:** the variant returns `255` directly, not through `token_to_id`.
- **Decode:** remove `254` and `255`, then call `String::from_utf8_lossy`.
- **Streaming:** `TokenOutputStream` does not change. A partial character
  decodes to U+FFFD, which is not a letter. `next_token` holds the bytes until
  the decoded text grows and ends with a letter. `decode_rest` gives the tail.

### Sampler

- The sampler settings become a part of each checkpoint. They replace the
  repeat penalty of `1.1` that `src/native/mod.rs` hardcodes. The other
  checkpoints keep their current values.
- **Default for `hnet-1stage-l`:** argmax, with no repeat penalty. It is
  deterministic, so the agreement gate can use it.
- **Fallback:** if the greedy text loops, use a seeded sampler with temperature
  `1.0`, top-p `0.9` and no repeat penalty.

### Lengths and limits

| setting | value |
|---|---|
| prompt | `"Mamba is the"` |
| sequential run | 400 bytes, with the BOS and the prompt |
| parallel run | 100 bytes |
| attention capacity | 400 |
| `default_max_window` | 400 |

- **Memory in f32.** The KV caches of the main stack take about 103 MiB. The
  rotary tables take about 1.61 MiB.
- **One limit.** Ticket 04 says to size `default_max_window` to the longest
  forward window, because each call copies the table. At 400 positions this
  copy is small, so both settings are 400 and there is no second limit.
- **Length check.** The run returns a clear error if the prompt or a run length
  is more than the attention capacity. The main stack reads only the kept
  positions, at most one for each byte. So a run that passes this check cannot
  overflow a KV cache.
- **Finite check.** The run checks that the 256 logits are finite before
  `sample_argmax`, and it returns an error if they are not. On 256 NaN logits,
  `sample_argmax` returns 255, which is EOS. Without the check, the NaN poison
  of an overflow looks like a normal stop.

### Forward/step agreement

- `run_sequential` uses the step, and `run_parallel` uses the forward. The two
  texts must agree over the length of the parallel run.
- `run_parallel` sets `read_kv_cache: false` for the main stack. So the forward
  does not score 400 empty KV slots, and the gate compares the fast path with
  the step.
- **Step mode.** The native run uses `StepMode::Gathered`, which steps the main
  stack only when the byte is a kept position. One unit test uses a small random
  `HNetVocabNetwork<Mamba2, CausalSoftmaxAttention>`. It checks that
  `StepMode::Masked` and `StepMode::Gathered` give equal logits.

### Load path

A load module next to `store_load.rs` loads the checkpoint. It uses
`WeightsSource::File` and the existing hub client, with the revision
`refs/pr/1`. The key remap of `store_load.rs` is 1-to-1, so it cannot split one
tensor into three. The new module does these steps:

1. Read the tensors with `get_all_tensors()`.
2. Rename the keys to the parameter paths of our modules.
3. Split each `Wqkv` into `query`, `key` and `value`, along the rows.
4. Permute the rows of Wq and Wk inside each head, with
   `π = [0,24,1,25,…,23,47,48..95]` (ticket 01). Do this in the PyTorch layout,
   before the transpose.
5. Transpose each 2-D weight of a `Linear`, but not the embedding. This
   includes the router, `residual_proj` and `lm_head`, and not only the keys
   with `.layers.`.
6. Apply the result with `module.apply(...)`.

- **Count.** The 214 tensors of the checkpoint become 258 parameters, because
  each of the 22 `Wqkv` gives three.
- **Missing parameters.** Only three can be missing: `flag_embedding`, and the
  weight and the bias of `flag_head`. Any other missing parameter, any unused
  tensor and any apply error stops the load.
- **Memory.** Transform one tensor at a time, or defer each transform until
  `apply` reads it. A second full copy of the weights adds up to 2.53 GiB to the
  peak of ticket 05.
- **No burn-stack change.** burn-stack already supports an untied `lm_head`
  (`missing_lm_head: false`, with no call to `tie_lm_head`). Its start
  embeddings are optional, and `n_start_embeddings` defaults to 0.

Tests of the load path:

- **Manifest.** The 214 names and shapes of the checkpoint map to the 258
  parameters. Only the three flag parameters are missing. This test does not
  need the weights.
- **Permutation.** On small random data with `rotary_width: Some(48)`, the
  permuted Wq and Wk give the halves pairing of goombalab on the first 48 dims
  (ticket 03).

### Checks, bench and docs

- `scripts/check.sh`: add `hnet-1stage-l` only to `native_features`. Do not add
  it to `checkpoints`, because the wasm builds use that list.
- `README.md`: add a line for the native-only checkpoint.
- `benches/model.rs`: skip the H-Net entries, so that the bench still compiles.
  The bench and kernels cases for `hnet_1stage_L` are in "Not yet specified" of
  the map.
