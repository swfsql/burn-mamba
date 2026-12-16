# 02: What Burn gives for softmax attention

Type: research

Status: open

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
