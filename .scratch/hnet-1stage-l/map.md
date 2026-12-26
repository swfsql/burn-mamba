# Map: pretrained hnet_1stage_L in burn-mamba-example

Label: wayfinder:map

## Destination

A spec, ready for `/to-spec` and `/to-tickets`, for these changes:

- Load `hnet_1stage_L` (HF `swfsql/hnet_1stage_L`, revision `refs/pr/1`,
  safetensors, 2.72 GB) into burn-mamba-example.
- Run it natively, with no web view.

The spec covers burn-stack, burn-mamba and burn-mamba-example. It passes these
gates, like the other examples do:

- The generated text is coherent.
- The forward and the step agree.

## Notes

- **Shape of the model.** `arch_layout` is `["m4", ["T22"], "m4"]`
  (`../py/goombalab/hnet/configs/hnet_1stage_L.json`). The encoder and the
  decoder are four Mamba-2 layers each, at width 1024, with no feed-forward. The
  main stack is 22 layers, at width 1536. Each of these layers has a softmax
  attention block (16 heads, causal, with no sliding window) and a
  feed-forward of 4096. Each stack
  has one family, so `HNet<E, M>` of burn-stack fits with no change to `Layers`.
- **Byte vocabulary.** The vocabulary is UTF-8 bytes (256). BOS is 254 and EOS
  is 255, and no valid UTF-8 text has these bytes. goombalab's
  `hnet/utils/tokenizers.py` and `generate.py` are the reference.
- **Gates.** The first gate is coherent text, as in the other examples. The
  second gate is forward/step agreement, done as the other examples do it. No
  goal requires logits that match the Python code. Python and Burn differ too
  much for that.
- **Rotary trap.** `burn-nn`'s `RotaryEncoding` rotates adjacent pairs
  (interleaved). goombalab rotates halves (`rotary_emb_interleaved=False`). It
  rotates 48 of the 96 head dims. A wrong layout can still give text that looks
  sensible, so the spec needs a check for it.
- **Inference uses the step.** The example generates one byte at a time with
  caches. The softmax attention block is a causal block, with a KV cache. It must
  also train through its forward with autodiff, because the later goal is to
  train hybrid stacks.
- **Burn first.** Before we design a part of softmax attention, check what Burn
  already gives. A shim defaults to the behavior of Burn, and extends it only
  where a burn-stack contract needs it. The quirks of goombalab are opt-ins that
  burn-mamba-example sets (ADR-0014). The family lives in burn-mamba
  (ADR-0013).
- **Do not block mixed stacks.** No decision on this map may block the 2-stage
  model. That model mixes blocks inside one layer stack.
- **Existing consumers keep working.** If a change breaks an existing consumer,
  the change must also fix it. This includes the examples of burn-mamba
  (hnet-stories too), burn-mamba-example and the burn-stack tests. The consumer
  must build, and its tests must pass (`./scripts/check.sh`). The spec must
  include each of these fixes.
- **Memory.** This machine has a soft cap of about 10 GB of RAM, and the
  commands do not always show it. The VRAM is also small. A model takes more
  memory when it is loaded than its file size. Before you load or run a full
  model, ask the user.
- **Access.** `../burn-mamba-example` and `../midi-gen` are approved. midi-gen has a small softmax
  attention (`src/slice_ar/model/attention.rs`, with a causal flag, no RoPE and no
  KV cache) to use as a reference.
- **Skills.** Grilling tickets use the `grilling` and `domain-modeling` skills.
  Terms follow `GLOSSARY.md`, `../burn-stack/GLOSSARY.md` (**softmax
  attention**, **feed-forward**, **family**) and `docs/source-terms.md`. Put
  source terms ("T layer", "MHA", `d_intermediate`) in `docs/source-terms.md`.
- **Tracker.** `docs/agents/issue-tracker.md`, "Wayfinding operations".

## Decisions so far

- [goombalab-to-ours module map for hnet_1stage_L](issues/01-goombalab-module-map.md):
  the burn-stack routing defaults match goombalab. A permutation of the Wq and
  Wk rows lets Burn's `RotaryEncoding` match the checkpoint. A KV cache must keep the same
  shape from step to step.
- [What Burn gives for softmax attention](issues/02-burn-softmax-attention-offer.md):
  use `module::attention` unchanged, with our own bool masks.
  `MultiHeadAttention` and its cache are not usable as they are, and
  `RotaryEncoding` needs a `[batch]` start. (Ticket 03 withdrew the
  candidate shim `apply_rope`: it is Mamba-3 code.)
- [Where the softmax attention family lives](issues/03-softmax-attention-family-home.md):
  in burn-mamba (`softmax-attention` feature), as a type of its own that is
  not an arm of `MambaBlock`. No shim goes to burn-stack. It defaults to Burn
  (interleaved pairs, the whole head dim), and the example opts in to the
  quirks of goombalab. It has a `[batch]` start, a run-time attention capacity,
  an opt-in sliding window, and forms with and without the causal mask. The
  spec renames the RoPE-trick code of Mamba-3 to `rope_trick`.
- [The block contracts of softmax attention](issues/04-softmax-attention-block-contracts.md):
  two types (`CausalSoftmaxAttention`, `SoftmaxAttention`) over one shared
  core and one Burn-shaped config. The cache holds a KV ring and a per-row
  copy of Burn's rotary state, with two counters (ADR-0015). `zero_cache`
  becomes `fresh_cache` in both repos.

  A `read_kv_cache` option gives a fast path for training. From an empty KV
  cache, it always equals the general path. Padding is a no-op, and a query
  with no readable pair outputs 0. Overflow poisons the row with NaN and fails
  an assert. The blocks refuse a gradient horizon for now.
- [Load probe for the 2.72 GB checkpoint](issues/05-load-probe.md): the f32
  file loads natively in 11.2 s, with 2.70 GiB of anon memory and a peak RSS
  of 4.80 GiB, against the 10 GiB cap. The file is now in the hub cache of
  this machine.
- [A byte model in burn-mamba-example](issues/06-byte-model-in-example.md): a
  native-only checkpoint, `hnet-1stage-l`, last in `CHECKPOINTS`. Enums for the
  network, the caches and the tokenizer keep one run wrapper. The load module
  splits `Wqkv` and permutes Wq and Wk (214 tensors to 258 parameters).

  The agreement gate is greedy, with no repeat penalty: 400 bytes by step and
  100 bytes by forward. The attention capacity is 400, and the logits must be
  finite before each sample. Two prerequisite tickets come first: reconcile
  the burn-stack branches, and move burn-mamba-example to the current API.

## Not yet specified

- **2-stage (`hnet_2stage_L`).** Its layout is
  `["m4", ["T1m4", ["T26"], "m4T1"], "m4"]`. This mixes blocks inside one layer
  stack. A layer stack must take softmax attention layers in a natural way, not
  as an enum arm that competes with Mamba. This part can become its own spec or
  its own map.

  Stage 1 uses a sliding window of 1024 (goombalab `window_size` 1023), which
  this spec gives the family. Its Mamba layers have feed-forwards of 2816.
- **Cost of attention on long prompts.** The main stack has no sliding window,
  and its KV cache fills up to the attention capacity, which burn-mamba-example
  chooses. In f32, the KV caches of the main stack take about 264 KiB per
  position per row (22 × 2 × 1536 × 4 B). After the f32 load, about 7 GiB of
  the cap is free ([load probe](issues/05-load-probe.md)). That is at most
  about 27k positions for one row, before the activations.

  For `hnet_1stage_L`, burn-mamba-example sets the attention capacity to 400
  ([ticket 06](issues/06-byte-model-in-example.md)). The KV caches then take
  about 103 MiB. The cost of longer prompts stays open.

  Each call, also a step, copies the whole rotary table of each layer
  ([ticket 04](issues/04-softmax-attention-block-contracts.md)). At 400
  positions, the tables of the main stack take only about 1.61 MiB. So the
  example sets `default_max_window` to the attention capacity, which removes a
  second limit. With a very large attention capacity, a caller must size
  `default_max_window` to its longest forward window instead.
- **Bench and kernels cases for `hnet_1stage_L` in burn-mamba-example.** For
  now, `benches/model.rs` skips the H-Net entries
  ([ticket 06](issues/06-byte-model-in-example.md)).
- **Load in f16 or bf16.** The f32 load fits on the CPU, so the destination
  does not need it. The checkpoint is F32 only. f16 or bf16 can still matter
  for a GPU backend with small VRAM, or to halve the KV caches of the main
  stack ([load probe](issues/05-load-probe.md)).
- **A wasm build or a web view later.**

## Out of scope

- **hnet-stories with the hybrid architecture.** It comes after the 2-stage
  model works in burn-mamba-example. This excludes only the new hybrid option.
  The note "Existing consumers keep working" still applies to hnet-stories.
- **Training runs.** No training run is part of this effort. The forward must
  still support training.
- **A gradient horizon over softmax attention.** The spec refuses it with a
  `Block` hook ([ticket 04](issues/04-softmax-attention-block-contracts.md)).
  The destination does not need it, so it is later work.
