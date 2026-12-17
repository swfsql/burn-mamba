# The cache holds every state that advances

A block of burn-mamba keeps, in its cache, every state that moves from one
call to the next. The block itself holds only parameters and constants. The
Mamba-1/2 conv state and the SSM state are in the cache. The rotary state of
softmax attention is in the cache too. Each row holds a copy of Burn's rotary
table, the inverse frequencies and the start.

The caller owns the cache, so the caller decides how a block advances across
windows. For example, a caller can move the RoPE start, rescale the
frequencies, or continue at a RoPE position with an empty KV cache. No block
option or `&mut self` method is necessary.

## Considered Options

- **The rotary state in the block, as in Burn.** Burn's `RotaryEncoding`
  holds its table and `start_offset` in the module, and `shift` takes
  `&mut self`. `block_step` takes `&self`, and the start is one value for the
  whole batch. The block contracts need rows of different lengths in one
  batch. So the block would need a per-row start in the cache anyway, and it
  would have rotary state in two places.
- **Angles computed on the fly from the position.** This has no table at all,
  and it costs only `batch × width/2` per step. But the angles then follow
  from a position that the block derives. The caller cannot control how RoPE
  advances. Also, the result is not the arithmetic of Burn's table, which
  ADR-0014 makes the default.

## Consequences

- The fresh cache of a block is not all zeros when the block has fixed
  values, for example the rotary table. So the burn-stack name is
  `fresh_cache`, not `zero_cache`.
- A caller can change a state in the middle of a sequence. That state must
  then stay consistent with the rest of the cache. For example, the
  frequencies must agree with the keys that the KV cache already holds. The
  caller is responsible for this, as with a conv state that it changes.
- The cache traversal visits each of these tensors. Each one is per row, with
  the batch on axis 0. A constant that the block keeps (the inverse
  frequencies that `fresh_cache` copies) is a plain tensor field, not
  `#[module(skip)]`, so that `valid()` moves it.
- The sizes of a cache live in its shapes, for example the attention capacity
  and the table length. The block keeps only the defaults for `fresh_cache`.
