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
  attention block (16 heads, full causal) and a feed-forward of 4096. Each stack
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
  already gives. If a small shim is sufficient, it can go in burn-stack. The
  family can start in burn-mamba.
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
- **Access.** `/shared/projects/burn-mamba-example` and
  `/shared/projects/midi-gen` are approved. midi-gen has a small softmax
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
  Wk rows lets Burn's RoPE match the checkpoint. A KV cache must keep the same
  shape from step to step.
- [What Burn gives for softmax attention](issues/02-burn-softmax-attention-offer.md):
  use `module::attention` unchanged, with our own bool masks.
  `MultiHeadAttention`, its cache and `RotaryEncoding` are not usable. The
  half-split `apply_rope` of burn-mamba is the one candidate shim for
  burn-stack.

## Not yet specified

- **2-stage (`hnet_2stage_L`).** Its layout is
  `["m4", ["T1m4", ["T26"], "m4T1"], "m4"]`. This mixes blocks inside one layer
  stack. A layer stack must take softmax attention layers in a natural way, not
  as an enum arm that competes with Mamba. Stage 1 uses sliding-window attention
  (1023) and feed-forwards of 2816 on its Mamba layers too. This part can become
  its own spec or its own map.
- **Cost of attention on long prompts.** The main stack has full attention, and
  the KV cache grows. We do not know the limits on this machine yet.
- **Load in f16 or bf16.** This depends on the result of the load probe.
- **A wasm build or a web view later.**

## Out of scope

- **hnet-stories with the hybrid architecture.** It comes after the 2-stage
  model works in burn-mamba-example. This excludes only the new hybrid option.
  The note "Existing consumers keep working" still applies to hnet-stories.
- **Training runs.** No training run is part of this effort. The forward must
  still support training.
