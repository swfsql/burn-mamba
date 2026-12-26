# 04: The block contracts of softmax attention

Type: grilling

Status: resolved

Blocked by: 01, 02, 03

Map: `../map.md`

## Question

How does the softmax attention block meet each burn-stack block contract, for
the forward (training) and for the step (inference)?

- The shape of the cache, its zero cache, and how the KV cache fills up to its
  attention capacity.
- Right padding (`pad` of `Block::block_forward`).
- The forward equals the step, unrolled.
- `CacheTensors` (backend hop, detach) and the gradient horizon.
- Portable ops (ADR-0001). Use what ticket 02 found in Burn.

Ticket 03 fixed these inputs (see its answer, ADR-0013 and ADR-0014):

- The default pairing is the interleaved pairing of Burn. burn-mamba-example
  permutes the rows of Wq and Wk at load time. A rotary width field defaults
  to the whole head dim.
- The start of each row is a `[batch]` tensor in the cache, with no scalar
  path. Equal starts give the result of `RotaryEncoding::apply`.
- The attention capacity is a run-time setting. A full KV cache is an error.
  The sliding window is opt-in, and with it the attention capacity is its size.
- Two forms: with the causal mask (`Block` + `CausalBlock`) and without it
  (`Block` only).
- No packed rows.
- Tests: the block contracts and the reduction to Burn in burn-mamba. One small
  test on random data of the pairing in burn-mamba-example.

Still open here:

- The source of the angles: Burn's table with `shift`, or cos and sin from
  position × `theta` on the fly. `shift` takes `&mut self`, and
  `block_step` takes `&self`. The starts of the rows drift apart with no bound.
  Positions in f32 are exact only up to 2²⁴, and `wrap_angle` can serve.
- A shift or a ring for the KV cache under a sliding window.
- The config shape and the field names.
- The form of the two types: a marker type parameter, or two types over shared
  internals.

## Answer

### Two types, along the causal mask only

- `CausalSoftmaxAttention` implements `Block` and `CausalBlock`. It has the
  causal mask, the step, and an optional sliding window. With no sliding
  window, it is the block of the hnet_1stage_L main stack: it generates one
  byte at a time, and its KV cache fills up to the attention capacity.
- `SoftmaxAttention` implements `Block` only. It has no causal mask, no step and
  no sliding window setting.
- Do not use "full" for either axis. The glossary entries **Sliding window**
  and **Causal mask** now avoid "full attention". Say "with no sliding window"
  or "without the causal mask".
- **No duplication.** A shared concrete part, not a generic wrapper:
  - `SoftmaxAttentionSettings` (a `Config`) holds every shared field.
  - `SoftmaxAttentionCore` (a `Module`) holds the four `Linear`s and scalar
    settings. These include `rotary_theta`, `rotary_width`,
    `default_max_window` and `default_attention_capacity`. It has no plain
    `Tensor` field (see Cache). Its methods are the shared logic: projections,
    the rotary table and its shift, the KV write, the rule for a query with no
    readable pair, and the attention call.
  - `CausalSoftmaxAttentionConfig { attention, sliding_window }` and
    `SoftmaxAttentionConfig { attention }`. Each block is `{ core }`, and the
    causal block also has its sliding window. The record paths are
    `core.query.weight` and so on, and the example's key map absorbs that.
  - Both types use one cache type and one `Options` type.

### Config

`SoftmaxAttentionSettings` follows the structure and the defaults of Burn's
`MultiHeadAttentionConfig`, with no dropout. `min_float` and `quiet_softmax`
are not in the interface of `module::attention`, so they are left out.

| field | type, default | source |
|---|---|---|
| `d_model` | `usize`, required | Burn MHA |
| `n_heads` | `usize`, required. `d_model % n_heads == 0`, and the head dim is `d_model / n_heads` | Burn MHA |
| `query_bias`, `key_bias`, `value_bias`, `output_bias` | `bool = true` | Burn MHA |
| `initializer` | Burn MHA's default (KaimingUniform, gain 1/√3) | Burn MHA |
| `scale`, `softcap` | `Option<f64> = None` (a set `scale` forces the fallback on cubecl) | `module::attention` |
| `rotary_width` | `Option<usize> = None`, which is the whole head dim. It must be even and at most the head dim | ADR-0014 |
| `rotary_theta` | `f32 = 10000.0` (Burn's config `theta`) | Burn RoPE |
| `default_max_window` | `usize`, required (Burn's `max_sequence_length`) | see Cache |
| `default_attention_capacity` | `usize`, required | see Cache |

`CausalSoftmaxAttentionConfig` adds `sliding_window: Option<usize> = None`.
burn-mamba-example sets the four biases to `false`, `rotary_width: Some(48)`,
`n_heads: 16` and the two defaults. It splits `Wqkv` into `query`, `key` and
`value` at load time, and it permutes the rows of Wq and Wk (ticket 01).

`SoftmaxAttentionOptions { read_kv_cache: bool = true }` (see Forward).

### Cache

The cache holds every state that decides how the block advances, so the
caller controls it, as with the conv state of Mamba-1/2. One cache type for
both blocks has two parts:

- **KV state**: `k_bhcd` and `v_bhcd` (`c` is the attention capacity), and
  `kv_count_b`, the count of pairs that the row wrote, including the pairs
  that the ring later overwrote. The keys are stored after rotation. The
  next slot is `kv_count mod c`, and `kv_fill = min(kv_count, c)` is a public
  method.
- **Rotary state**, as in Burn's `RotaryEncoding`, with one copy per row:
  `rope_blw2` (Burn's `freq_complex` layout, `L` rows), `inv_freq_bi` (Burn's
  module `theta`) and `start_b` (Burn's `start_offset`). The table is always
  aligned to its row: row `t` is position `start_b + t`, which is the state of
  Burn after `shift(start_b)`. After each call, each row shifts by its real
  count `len_b`: a `gather` at `j + len_b` over `cat(table, s new rows)`. The
  new rows are computed as Burn's `compute_rotary_frequencies` computes them.
  So one step computes one row, as Burn's `shift` does.

  The shift copies all `L` rows on each call, also in a step. In f32, that is
  `L × w × 2 × 4` bytes for each row of the batch in each block. So set
  `default_max_window` to the longest forward window `s` that the caller uses,
  not to the attention capacity.
- **Two counters.** `start_b` and `kv_count_b` are equal in normal use, but
  a caller can move each one alone. For example, a caller can continue at a
  RoPE position with an empty KV cache.
- **No rotary tensor on the core.** `fresh_cache` computes `inv_freq_bi` and
  `rope_blw2` from `rotary_theta` and `rotary_width`. Equal starts with the
  default frequencies give the same f32 arithmetic as Burn.

  A plain `Tensor` field on the core is a trap (§9.3 of
  `../burn-stack/docs/burn/autodiff-semantics.md`). `Module::map` skips it, so
  a mapper that casts the parameters leaves its dtype. `Module::train` lifts it
  with `from_inner`, which gives a plain tensor the `Disabled` checkpointing
  strategy. An op that mixes it with a `Balanced` `q` or `k` then panics.
- **Autodiff of the rotary state.** `fresh_cache` creates `inv_freq_bi`,
  `rope_blw2` and the two counters on `device.without_autodiff()`. A plain
  tensor is a constant in an op with an autodiff tensor of any strategy (§6 of
  the same document). So it cannot cause a strategy mismatch, and the shift
  registers no graph step.

  `cache_from_inner` and `cache_detach` lift every tensor of a cache onto one
  device. So each call takes these four tensors through `without_autodiff()`
  before it uses them, and it returns them plain. The traversal visits `k_bhcd`
  first, because `cache_detach` lifts the cache onto the device of the first
  tensor. A plain first tensor would leave `k` and `v` off autodiff.
- **Dtype of the rotary state.** `fresh_cache` creates the same four tensors in
  f32, for any default dtype of the device. f16 is exact only up to 2048, so it
  cannot hold the counters. The block casts the `s` table rows that it uses to
  the dtype of `q` and `k` before the rotation. Burn panics on an op with two
  dtypes.
- **The sizes live in the cache.** `c` is the slot axis of `k`, and `L` is the
  row axis of the table. Each call reads them from the cache.
  `default_attention_capacity` and `default_max_window` on the block serve
  only `fresh_cache`. A family helper `fresh_cache_with_capacity(&self,
  batch, c, device)` gives another `c` with no new config.
- **Rename** `zero_cache` → `fresh_cache` in burn-stack and in burn-mamba (all
  families, the containers, the contracts, the docs and the examples). This is
  a breaking change, so it bumps the minor version, and it moves the
  burn-stack pin. The KV cache of a fresh cache is empty. Its rotary state is
  at position 0, so the fresh cache is not all zeros. The glossaries gain
  **Fresh cache** (burn-stack) and **Empty KV cache** (burn-mamba).

### Sliding window

A ring. Position `p` goes to slot `p mod c`, written in place, and no data
moves. RoPE works with the ring. The block rotates each key once, at its
absolute position, before the key goes into the KV cache. The score depends
only on the relative position, and softmax attention sums over its pairs in
any order.

The mask reads the position of each slot from `kv_count_b`. `c ≥ w` is
allowed: the ring holds `c` pairs, and the mask reads the last `w`. `init`
asserts `default_attention_capacity ≥ w`, and the forward asserts it on the
shape of the cache.

### Forward and step

- **General path** (`read_kv_cache = true`): the keys and the values are
  `cat(KV cache [c], window [s])` along the position axis. One full-shape bool
  mask holds the fill, the causal mask, the sliding window and the padding
  (a broadcast mask hits cubecl bug #4778). The call is `module::attention`
  with `scale` and `softcap` from the config. After it, a `gather` writes the
  KV cache: slot `j` takes window token
  `t = len_b − 1 − ((kv_count_b + len_b − 1 − j) mod c)` when `t ≥ 0`, else it
  keeps its pair. This is correct also when a window wraps the ring. The cost
  is `s × (c + s)` scores.

  `mod c` is the Euclidean modulo: its result is in `[0, c − 1]`, also for a
  negative operand. Burn's `remainder_scalar` gives it on an int tensor. The
  truncated `%` of Rust does not, and it would write to wrong slots. The block
  clamps `t` to `[0, s − 1]` before the `gather`, because a slot that keeps its
  pair has `t < 0`, which is out of range. Then `mask_where` on the unclamped
  `t ≥ 0` selects the new pair or the old pair.
- **Fast path** (`read_kv_cache = false`): each query reads only the pairs of
  the window. The attention call has no `c` axis, so the cost is always
  `s × s`. The arguments depend on the block and on its input:

  | block | input | mask | `is_causal` |
  |---|---|---|---|
  | causal | no sliding window, or `s ≤ w`, with any `pad` | `None` | `true` |
  | causal | sliding window with `s > w`, with any `pad` | `[b, h, s, s]`: causal mask and sliding window | `false` |
  | no causal mask | `pad = None` | `None` | `false` |
  | no causal mask | `pad = Some(...)` | `[b, h, s, s]`: hides the padded keys | `false` |

  Under the causal mask, a real query reads only to its left, and right padding
  is never there. So that mask does not need the padding. With no causal mask, a
  real query would read the padded keys on its right, so the mask hides them. A
  row with `len_b = 0` then has no readable pair, and the rule below applies. On
  cubecl at inference, a call with no mask can reach the flash kernel.

  From an empty KV cache, the fast path always equals the general path. From a
  warm cache, it deliberately cuts the attention context. It is the training
  path when each window starts from a fresh cache, as goombalab trains. The
  contracts run with `true`.

  It still writes its pairs into the KV cache, and it advances both counters
  and the rotary table. So it gives a defined result for any cache, and the
  overflow rules below still apply to it. With no sliding window, a training
  window of `s` tokens needs `c ≥ s`, although no query reads the KV cache.
- **Step** = `block_forward` on one token with `pad = None`. So one code path
  gives "the forward equals the step unrolled", up to the order of summation.
- **Rotation**: window token `t` uses table row `t`. This is a static
  `slice(0..s)`, which is Burn's `apply(x, 0)` after the shift. A forward with
  `s > L` panics on the host.

### Padding is a no-op

- Burn's mask is `true` = hidden, which gives a score of −∞. A padded position
  reads no pair, and its output is 0, the sum over no pairs. A padded pair is
  never read and never written. Both counters and the table advance only by
  `len_b`. So a padded input gets a gradient of exactly 0.
- **No readable pair.** On the rows where `mask.all(-1)` holds, the block
  un-hides the mask before the op, and it sets their output to 0 after it. The
  incoming gradient on those rows is then exactly 0. Under the causal mask, only
  padded positions reach this rule. The fast path also sets the outputs of
  padded positions to 0.

  The rule makes the result independent of the backend. The docs of
  `module::attention` do not define the output of a row with every pair hidden.
  Burn 0.22.1 gives 0 in the forward of `attention_fallback`, which clamps the
  sum of the softmax to `min_positive`, and in burn-flex, which skips the row.
  The tch backend calls the attention op of torch instead.

  The backward of the fallback is finite only because of its clamps. For the
  clamped sum, `Div::backward` of burn-autodiff divides by `sum²`, which
  underflows to 0 in f32, f16 and bf16, so it gives NaN. The backward of the
  clamp then sets that gradient to 0. The rule does not rely on this order of
  ops inside Burn.

### Overflow (no sliding window)

A full KV cache has no correct result, so it is an error. The fast path writes
into the KV cache and advances both counters, so each rule here also holds with
`read_kv_cache = false`:

- The forward and the step always poison the outputs of the overflowing rows
  with NaN (and also at `start_b` or `kv_count_b ≥ 2²⁴`, where f32 stops
  counting). So the block is correct in isolation.
- A host assert on the shape is always on: `s ≤ c`.
- A host assert on the counter, in the forward under `debug_assertions`,
  reads `max(kv_count + len)`. The step does no host read, because a captured
  step must not read back to the host. So the caller has two checks to make,
  outside the capture:
  - **The count.** Check `kv_count_b ≤ c`, or bound the sequence length to `c`
    before the run. Do not use `kv_fill` for this check. It saturates at `c`,
    so it cannot tell a full KV cache from one that overflowed.
  - **The values.** Check that the outputs or the logits are finite. NaN poison
    can look like a normal stop. For example, the argmax of 256 NaN logits can
    be 255, which is the EOS of a byte model (ticket 06).

### Cache traversal and gradient horizon

- The traversal visits all six tensors. Each one is float, with the batch on
  axis 0. The counters and the rotary state carry no gradient. Gradients go
  through `k` and `v` across windows, and `cache_detach` cuts them.
- **The gradient horizon is refused for now.** burn-stack gets a `Block` hook,
  for example `fn takes_grad_horizon(&self) -> bool { true }`. `Layers` panics
  at build when a horizon is set and a block returns `false`. The two `cut_*`
  contracts return early on `false`, the same way the packed contract does
  with `reset_align`. Both softmax attention types return `false`.
- No packed rows (ticket 03).

### Tests

- **Contracts** on five settings (`d_model = 8`, `n_heads = 2`,
  `default_max_window = 8`):
  1. Causal, with no sliding window, `c = 16`.
  2. The same with `rotary_width = 2`.
  3. Causal with `sliding_window = 4` and `c = 4`. The ring wraps inside each
     7-token window.
  4. The same with `c = 6`.
  5. `SoftmaxAttention` with `c = 16` (the `Block` contracts only).
- **Reduction to Burn**: equal starts give `RotaryEncoding::apply` after
  `shift`.
- **The fast path** equals the general path from an empty KV cache (outputs,
  caches, gradients), in these cases:
  1. Causal, with no sliding window, with and without right padding.
  2. Causal, with a sliding window and `s > w`, with and without right padding.
  3. With no causal mask and with right padding (`pad = Some(...)`). One row has
     `len_b = 0`.
- **The rotary state** stays plain and f32. On a device with autodiff and
  gradient checkpointing (`Balanced`), a forward, a `cache_detach` and one more
  forward do not panic, and `k` and `v` keep the strategy.
- **Padding**, in `src/padding/tests.rs`, for all four families: the outputs
  at real positions, every cache field, and the gradients of the parameters,
  of the input and of the incoming cache equal those of each row alone. For
  softmax attention, also: the padded inputs get a gradient of exactly 0, and
  the padded outputs are exactly 0.
- **No readable pair**: the output is 0, and the gradients are finite.
- **Overflow**: the shape assert, the debug assert and the NaN poison, with
  `read_kv_cache` `true` and `false`.
- burn-mamba-example: one test of the Wq/Wk permutation (ticket 03).
