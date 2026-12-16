# 02: What Burn gives for softmax attention

Type: research

Status: resolved

Map: `../map.md`

## Question

What do `../burn/`, `../cubecl/` and `../cubek/` already give for a causal
softmax attention block? What do they not give?

- `burn-nn`: multi-head attention, its masks, its autoregressive cache, and
  `RotaryEncoding` (its layout, partial rotary dims, the `start` offset, and the
  maximum sequence length).
- `burn-tensor` and the backends: an attention op or a fused or flash kernel.
  Which backends have it? Does it support autodiff? Does it obey ADR-0001
  (portable ops)?
- Causal masks, padding masks and sliding-window masks.
- For each item: can a burn-stack `Block` and `CausalBlock` use it unchanged,
  through a small shim, or not at all? Use the burn-stack block contracts: right
  padding, forward equal to step, and `CacheTensors`.
- Compare with midi-gen's `src/slice_ar/model/attention.rs`.

## Answer

Full note: `.scratch/hnet-1stage-l/research/02-burn-softmax-attention-offer.md`
on the throwaway branch `research/burn-softmax-attention` (commit `b1c025bc`,
not pushed). It comes from the source only. Nothing was built or run. The local
Burn checkout (v0.22.1) matches the pin. The local cubecl and cubek checkouts do
not match, so the note cites cubek-attention 0.3.1 from the cargo registry.

- **Use unchanged: `burn::tensor::module::attention`.** It is a required
  backend op. Flex has native code, ndarray uses a fallback built from standard
  ops, and cubecl uses the fallback unless `autotune` selects a flash kernel. It
  obeys ADR-0001. Keep `scale` as `None`: the default is `1/√96`, and a scale
  value forces the fallback on cubecl.
- **Training.** Autodiff always uses the fallback, so training works on each
  backend. The fallback keeps the full `[b, h, q, k]` score matrix in memory.
  Burn 0.22.1 does not use the flash backward of cubek 0.3.1.
- **Masks are the family's job.** `is_causal` aligns to the shape, not to the
  cache length of each row. With a cache of fixed capacity, use a bool mask at
  full shape (a broadcast mask hits the open cubecl bug #4778). The op has no
  window and no per-row length. The family puts both into the mask.
- **Not usable: `MultiHeadAttention` and its cache.** The cache grows by `cat`,
  its fields are private, and it has no `Clone`.
- **Not usable for the step: `RotaryEncoding`.** It takes one start position for
  the whole batch, panics after `max_sequence_length`, and rotates only adjacent
  pairs.
- **Rotary that we already have.** burn-mamba's `apply_rope(x, angles,
  rotate_pairwise = false)` (`src/mamba3/rotation/rope.rs:69`) rotates halves,
  with a position for each row. With it, the Wq/Wk permutation of ticket 01 is
  not necessary. Two families would use it, so under ADR-0002 it is the one
  candidate shim for burn-stack. The masks and the per-row cache writes are for
  attention only, so they stay in the family crate.
- **Cache contracts.** `CacheTensors` takes only float tensors with the batch on
  axis 0, so the length and the position of each row are float `[b]` (f32).
  `zero_cache` takes no capacity, so the capacity and the window are config
  fields. A padded key must not go into the cache, because the padded-rows
  contract compares caches exactly. A step writes the slot of each row with a
  one-hot `mask_where`, so the shape does not change.
- **Risk.** The tch backend gives Burn's mask directly to torch SDPA. The
  PyTorch docs show the opposite mask convention and a different causal
  alignment. This is not verified. Do not use tch for the first forward/step
  agreement tests.
