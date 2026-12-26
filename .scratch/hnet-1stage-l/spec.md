# Pretrained hnet_1stage_L in burn-mamba-example

## Problem Statement

burn-mamba-example runs pretrained Mamba checkpoints only. A user cannot run the
pretrained H-Net `hnet_1stage_L`, a byte model with learned chunks. Its encoder
and decoder are Mamba-2 stacks, and its main stack has softmax attention.

burn-stack already has the H-Net container, and burn-mamba already has the
Mamba-2 block. These parts are missing:

- **A softmax attention family.** Burn gives an attention op, but no block that
  meets the block contracts of burn-stack. The `MultiHeadAttention` cache of Burn
  grows by `cat`, and its `RotaryEncoding` takes one start for the whole batch.
- **A refusal of the gradient horizon.** A block has no way to tell a layer stack
  that it does not support a gradient horizon.
- **A byte model in burn-mamba-example.** The example assumes a Mamba network, a
  tokenizer file and a 1-to-1 map of the checkpoint keys. None of these three
  holds for `hnet_1stage_L`.
- **Current dependencies.** burn-mamba-example uses an old API of burn-mamba and
  burn-stack. The `main` and `hybrid` branches of burn-stack also diverged.

The rotary layout is also a trap. The checkpoint pairs the rotated dims by halves,
and Burn pairs adjacent dims. A wrong layout can still give text that looks
sensible.

## Solution

Add a native-only checkpoint, `hnet-1stage-l`, to burn-mamba-example. It loads HF
`swfsql/hnet_1stage_L` (revision `refs/pr/1`, f32 safetensors, 2.72 GB) and
generates text one byte at a time. The change spans three repos:

- **burn-stack:** reconcile its two branches. Add a `Block` hook with which a block
  refuses a gradient horizon.
- **burn-mamba:** rename the RoPE-trick code of Mamba-3. Add a softmax attention
  family that defaults to the behavior of Burn and meets the block contracts
  (ADR-0013, ADR-0014, ADR-0015).
- **burn-mamba-example:** move to the current API. Then add enums for the network,
  the caches and the tokenizer, a sampler for each checkpoint, and a load module.

Two gates close the work, as in the other examples. The generated text is coherent,
and the forward and the step agree.

## User Stories

### Run the model

1. As an example user, I want to select `hnet-1stage-l` with `MAMBA_CHECKPOINT`, so
   that I run a pretrained H-Net with the command that I already know.
2. As an example user, I want `hnet-1stage-l` last in the checkpoint list, so that a
   build with several checkpoints does not load a 2.72 GB file by default.
3. As an example user, I want the hub client to keep the weights of `refs/pr/1` in its
   cache, so that I download them only once.
4. As an example user, I want no tokenizer file for a byte model, so that the weights
   are the only asset.
5. As an example user, I want the text streamed as whole UTF-8 characters, so that a
   character that the model completes never shows in parts. I accept U+FFFD for an
   invalid byte, and for a character that the end of the run cuts.
6. As an example user, I want the run to stop at the EOS byte, so that the output ends
   where the model ends it.
7. As an example user, I want the BOS and EOS bytes removed from the text, so that I
   read only the generated content.
8. As an example user, I want a greedy run by default, so that two runs give the same
   text.
9. As an example user, I want a seeded sampler as a fallback, so that I get readable
   text if the greedy text loops.
10. As an example user, I want a clear error for a run that is longer than the
    attention capacity, so that I know which limit to change.
11. As an example user, I want an error on logits that are not finite, so that an
    overflow never looks like a normal stop.
12. As an example user, I want the load to fit in the memory cap of my machine, so that
    the process does not stop during the load.
13. As an example user, I want the README to list the native-only checkpoint, so that I
    know that it has no web demo.
14. As an example user, I want the other checkpoints to keep their sampler values, so
    that their output does not change.

### Trust the load

15. As an example maintainer, I want the load to fail on an unexpected missing
    parameter, so that no layer runs with random weights.
16. As an example maintainer, I want the load to fail on an unused tensor or an apply
    error, so that an error in the key map shows at once.
17. As an example maintainer, I want only the three flag parameters to be allowed
    missing, so that the exception stays small and explicit.
18. As an example maintainer, I want a manifest test with no weights, so that I check
    the key map without a 2.72 GB download.
19. As an example maintainer, I want a test of the rotary permutation, so that a wrong
    pairing fails even when the text looks sensible.
20. As an example maintainer, I want each tensor transformed alone, so that the load
    holds no second copy of the weights.
21. As an example maintainer, I want the flag logit removed before the sampler, so that
    an untrained head never selects a token.

### Maintain burn-mamba-example

22. As an example maintainer, I want the example on the current API before the H-Net
    work, so that each change stays easy to review.
23. As an example maintainer, I want one run wrapper over a network enum, so that the
    sequential run and the parallel run exist only once.
24. As an example maintainer, I want the tokenizer to be an enum, so that a byte model
    needs no fake tokenizer file.
25. As an example maintainer, I want the sampler settings in each checkpoint spec, so
    that no shared code holds a hardcoded repeat penalty.
26. As an example maintainer, I want a wasm build with this feature to stop at a compile
    error, so that nobody deploys a model that a browser cannot hold.
27. As an example maintainer, I want the shared code to compile for wasm with the
    feature off, so that the web demos keep working.
28. As an example maintainer, I want the checklist for a new checkpoint to state the
    native-only exemption, so that the missing frontend is not a mistake.
29. As an example maintainer, I want the model bench to skip the H-Net entries, so that
    the bench still compiles.

### Use the softmax attention family

30. As a model author, I want a causal softmax attention block, so that I can train it
    with a forward and decode it with a step.
31. As a model author, I want a softmax attention block without the causal mask, so that
    I can use it in a forward-only model.
32. As a model author, I want the type to say if the block has a step, so that a wrong
    use fails at compile time.
33. As a model author, I want the config to follow Burn's `MultiHeadAttentionConfig`, so
    that the names and the defaults are familiar.
34. As a model author, I want the rotary position embedding of Burn by default, so that
    a new model carries no convention of one checkpoint.
35. As a model author, I want an optional rotary width, so that a checkpoint can turn
    only a part of each head.
36. As a model author, I want an optional sliding window, so that a stack can bound the
    cost of attention.
37. As a model author, I want the attention capacity to be a run-time setting, so that
    one set of weights serves short and long runs.
38. As a model author, I want rows of different lengths in one batch, so that each row of
    an H-Net can have its own count of chunks.
39. As a model author, I want padded positions to change nothing, so that a padded batch
    trains like the same rows alone.
40. As a model author, I want an output of zero for a query with no readable pair, so that
    every backend gives the same finite result.
41. As a model author, I want a training path that does not score empty KV slots, so that
    a window of `s` tokens costs `s × s` scores.
42. As a model author, I want the fast path to equal the general path from an empty KV
    cache, so that the option never changes a training result.
43. As a model author, I want an overflow of the KV cache to give NaN, so that a wrong
    result cannot pass as a correct one.
44. As a model author, I want the rotary state in the cache, so that I decide how the
    positions advance across windows.
45. As a model author, I want gradients to go through the keys and values across windows,
    so that I can train through the cache.
46. As a model author, I want `cache_detach` to keep autodiff on the keys and values, so
    that training over several windows works.
47. As a model author, I want the family to work with gradient checkpointing, so that I can
    train larger stacks.
48. As a model author, I want the block to stay a plain type, so that a later mixed stack
    can use it beside Mamba blocks.
49. As a model author, I want a clear panic for a gradient horizon on this block, so that I
    do not get wrong gradients.

### Maintain burn-stack and burn-mamba

50. As a burn-stack maintainer, I want `main` and `hybrid` reconciled first, so that all
    later work starts from one branch.
51. As a burn-stack maintainer, I want the hook of the gradient horizon to default to
    `true`, so that each existing block keeps its behavior.
52. As a burn-stack maintainer, I want the two cut contracts to return early for a block
    that refuses a horizon, so that such a block can run every contract.
53. As a burn-mamba maintainer, I want the RoPE-trick code to have `rope_trick` in its
    names, so that no reader mixes it with a rotary position embedding.
54. As a burn-mamba maintainer, I want that rename in a separate ticket with no change of
    behavior, so that the review is mechanical.
55. As a burn-mamba maintainer, I want the family behind its own feature, so that a user can
    build a crate with only the families that they need.
56. As a burn-mamba maintainer, I want the two blocks to share one core, so that no logic
    exists twice.
57. As a burn-mamba maintainer, I want the family tested through the block contracts, so that
    each container works with it unchanged.
58. As a burn-mamba maintainer, I want portable tensor ops only, so that the family runs on
    each Burn backend.
59. As a burn-mamba maintainer, I want the scope lines of the docs to name the family, so
    that a reader knows that this crate is not only Mamba.
60. As a maintainer of an existing consumer, I want each breaking change to include its
    fixes, so that my examples and tests still pass.

## Implementation Decisions

### 1. Prerequisites and versioning

- **burn-stack branches.** One ticket reconciles `main` and `hybrid`. The activation tests
  of `main` still call `zero_cache`, so the ticket changes those calls to `fresh_cache`. It
  bumps the minor version. Both branches are at 0.52.0, with different content.
- **burn-stack pin.** burn-mamba then moves both of its burn-stack pins to the pushed
  commit. The rules of `docs/agents/issue-tracker.md` for the pin apply.
- **burn-mamba-example API.** One ticket moves the example from burn-mamba 0.76.0 and
  burn-stack 0.38.0 to the current API. It adopts `MambaScanOptions`, `Vec<MambaCache>` and
  `fresh_caches`, and it removes `has_learnable_init_state`. It changes no output of the
  existing checkpoints.
- **Order.** Both prerequisite tickets come before any H-Net work.
- **Fresh cache.** The rename of `zero_cache` to `fresh_cache` is already in burn-mamba and
  in the `hybrid` branch of burn-stack. This spec only completes it in the reconciled branch.

### 2. burn-stack

- **Hook.** `Block` gets `takes_grad_horizon(&self) -> bool`, with a default of `true`. The
  default keeps each existing block unchanged.
- **Wrapped blocks.** A block that wraps another block, such as `BidiBlock`, gives the answer
  of its inner block. Otherwise, the wrapper would hide a refusal.
- **Panic at build and on set.** `Layers` panics at build and in `grad_tracked`
  (when `grad_horizon` is set after build) if a gradient horizon is set and the
  block returns `false`. The message names the hook.
- **Contracts.** `cut_keeps_the_outputs_and_the_caches` and
  `cut_keeps_the_outputs_and_the_caches_in_the_step` return early when the block returns
  `false`. The packed contract already does this with a `reset_align` of `None`.
- **No change to the H-Net vocab network.** `HNetVocabNetwork` already supports an untied
  `lm_head` (`missing_lm_head: false`, with no call to `tie_lm_head`). Its `start_emb` is
  already optional, and `n_start_embeddings` defaults to 0.
- **No shim.** The softmax attention family adds no code to burn-stack.

### 3. burn-mamba: rename of the RoPE trick

This is a separate ticket. It changes no behavior, and it can land before the attention work.
Its public paths break, so it bumps the minor version.

| Now | New |
|---|---|
| module `mamba3::rotation::rope` | module `mamba3::rotation::rope_trick` |
| `apply_rope` | `apply_rope_trick` |
| `apply_rope_partial` | `apply_rope_trick_partial` |
| `wrap_angle` in the `rope` module | `wrap_angle` in `mamba3::rotation` |

- The matching locals (for example `x_rope` and `b_rope`) and the prose that names our
  rotation "RoPE" change too.
- The quoted words of the sources stay: `rope_fraction`, `num_rope_angles`, the `apply_rope`
  of mamba3-minimal and the "RoPE" of the Mamba-3 paper.
- The rotation of Mamba-3 and the rotary position embedding share no code (ADR-0013). The
  first has a data-dependent angle. The second has a fixed angle for each position.

### 4. burn-mamba: the softmax attention family

#### Home and scope

- The family is a module of its own in burn-mamba, outside the Mamba family module (ADR-0013).
- The feature is `softmax-attention = []`, and it is in `default`. It does not need `autodiff`,
  because the family has no custom backward. It does not forward to burn-stack, like `mamba1`.
  burn-mamba-example forwards it.
- The blocks, the cache and the configs implement `Block`, `CausalBlock`, `CacheTensors` and
  `BlockConfig` directly. They are not an arm of `MambaBlock`, and that enum does not change.
- A later mechanism for mixed stacks, such as the 2-stage model, takes the block as a plain
  type. No decision here blocks that mechanism.
- The same change updates the scope lines of `AGENTS.md`, the crate docs and `README.md`. It
  also updates `docs/file-map.md`, and `docs/notation.md` for new shape suffixes.
- `scripts/check.sh` also builds the crate with only this family, as it does for each Mamba
  family.

#### Types

- `CausalSoftmaxAttention` implements `Block` and `CausalBlock`. It has the causal mask, the
  step and an optional sliding window.
- `SoftmaxAttention` implements `Block` only. It has no causal mask, no step and no sliding
  window setting. The type makes this choice, not a flag (burn-stack ADR-0011).
- Both blocks use shared concrete parts, not a generic wrapper:
  - `SoftmaxAttentionSettings` is a `Config` with every shared field.
  - `SoftmaxAttentionCore` is a `Module` with the four `Linear`s (`query`, `key`, `value` and
    `output`) and scalar settings. Its methods hold all the shared logic.
  - One cache type and one options type serve both blocks.
- The configs are `CausalSoftmaxAttentionConfig { attention, sliding_window }` and
  `SoftmaxAttentionConfig { attention }`. Each block holds `core`, so a record path is, for
  example, `core.query.weight`.
- The options type is `SoftmaxAttentionOptions { read_kv_cache: bool = true }`.
- Do not use "full attention" for either axis. Say "with no sliding window" or "without the
  causal mask".
- `untied_params` is empty. With the `optim` feature, `muon_projections` gives the four
  projection weights. They are separate `Linear`s, so each one has one sub-projection.

#### Config

The settings follow Burn's `MultiHeadAttentionConfig`, with no dropout. `min_float` and
`quiet_softmax` are not in the interface of `module::attention`, so they are left out.

| Field | Type and default | Rule |
|---|---|---|
| `d_model` | `usize`, required | |
| `n_heads` | `usize`, required | `d_model % n_heads == 0`. The head dim is `d_model / n_heads`. |
| `query_bias`, `key_bias`, `value_bias`, `output_bias` | `bool = true` | |
| `initializer` | the default of Burn | KaimingUniform with a gain of 1/√3 |
| `scale`, `softcap` | `Option<f64> = None` | A set `scale` forces the fallback on cubecl. |
| `rotary_width` | `Option<usize> = None` | `None` is the whole head dim. The width is even and at most the head dim. |
| `rotary_theta` | `f32 = 10000.0` | The `theta` of Burn's config |
| `default_max_window` | `usize`, required | The rows `L` of the rotary table in a fresh cache |
| `default_attention_capacity` | `usize`, required | The slots `c` of the KV cache in a fresh cache |

`CausalSoftmaxAttentionConfig` adds `sliding_window: Option<usize> = None`.

#### Cache and rotary state (ADR-0015)

The cache holds every state that advances. It has six float tensors, each with the batch on
axis 0.

| Tensor | Content |
|---|---|
| `k_bhcd`, `v_bhcd` | The KV ring with `c` slots. The keys are stored after their rotation. |
| `kv_count_b` | The count of pairs that the row wrote, with the overwritten pairs included |
| `rope_blw2` | The rotary table of the row, in the layout of Burn's `freq_complex`, with `L` rows |
| `inv_freq_bi` | The inverse frequencies of the row (Burn's `theta` tensor) |
| `start_b` | The position of table row 0 (Burn's `start_offset`) |

- **No plain tensor on the core.** `SoftmaxAttentionCore` has no plain `Tensor` field.
  `Module::map` skips such a field, and `Module::train` gives it the `Disabled` checkpointing
  strategy. `fresh_cache` computes `inv_freq_bi` and `rope_blw2` from the scalar settings.
- **Arithmetic of Burn.** The table uses the f32 arithmetic of Burn's
  `compute_rotary_frequencies`. So equal starts give the result of Burn exactly.
- **Shift.** Table row `t` is position `start_b + t`. After each call, each row shifts by its
  count of real tokens `len_b`. The shift is a `gather` at `j + len_b` over the table and `s`
  new rows. It copies all `L` rows on each call, also in a step.
- **Two counters.** `start_b` and `kv_count_b` are equal in normal use. A caller can move each
  one alone, for example to continue at a position with an empty KV cache.
- **Fill.** The next slot is `kv_count_b mod c`. The public method `kv_fill` gives
  `min(kv_count_b, c)`.
- **Plain f32 state.** `fresh_cache` creates the rotary state and the counters in f32, on
  `device.without_autodiff()`, for any default dtype. These are `rope_blw2`, `inv_freq_bi`,
  `start_b` and `kv_count_b`. Each call takes them through `without_autodiff()` before it uses
  them, and it returns them plain.
- **Cast.** The block casts the `s` table rows that it uses to the dtype of `q` and `k` before
  the rotation. Burn panics on an op with two dtypes.
- **Traversal order.** `CacheTensors` visits all six tensors, and it visits `k_bhcd` first.
  `cache_detach` lifts the cache onto the device of the first tensor. So a plain first tensor
  would remove autodiff from `k` and `v`.
- **Gradients.** Gradients go through `k` and `v` across windows. The counters and the rotary
  state carry no gradient.
- **Sizes.** Each call reads `c` and `L` from the shapes of the cache. The two defaults of the
  config serve only `fresh_cache`. `fresh_cache_with_capacity(&self, batch, c, device)` gives
  another `c` with no new config.

#### KV write and sliding window

- **Ring.** Pair `p` goes to slot `p mod c`, and no other pair moves. Each key is rotated once,
  at its absolute position, before the write. The mask reads the position of each slot from
  `kv_count_b`.
- **Write.** Slot `j` takes window token
  `t = len_b − 1 − ((kv_count_b + len_b − 1 − j) mod c)` when `t ≥ 0`. Otherwise, it keeps its
  pair. This is also correct when a window wraps the ring.
- **Modulo.** `mod c` is the Euclidean modulo, which `remainder_scalar` gives on an int tensor.
  The `%` of Rust truncates, and it would write to wrong slots.
- **Clamp.** The block clamps `t` into `[0, s − 1]` before the `gather`. Then `mask_where` on
  the unclamped `t ≥ 0` selects the new pair or the old pair.
- **Capacity.** With a sliding window `w`, `c ≥ w` holds. `init` asserts it on the default
  capacity, and the forward asserts it on the shape of the cache. When `c > w`, the mask reads
  only the last `w` pairs.

#### General path (`read_kv_cache = true`)

- The keys and values are the `c` slots of the KV cache followed by the `s` pairs of the
  window. The cost is `s × (c + s)` scores.
- One bool mask of the full shape `[b, h, s, c + s]` holds the fill, the causal mask, the
  sliding window and the padding. A broadcast mask hits the open cubecl bug #4778.
- The call is `module::attention` with the `scale` and the `softcap` of the config. In Burn's
  mask, `true` means hidden.

#### Fast path (`read_kv_cache = false`)

Each query reads only the pairs of the window, so the cost is `s × s` scores. The arguments of
the attention call depend on the block and its input:

| Block | Input | Mask | `is_causal` |
|---|---|---|---|
| `CausalSoftmaxAttention` | no sliding window, or `s ≤ w`, with any `pad` | `None` | `true` |
| `CausalSoftmaxAttention` | a sliding window with `s > w`, with any `pad` | `[b, h, s, s]`: causal mask and sliding window | `false` |
| `SoftmaxAttention` | `pad = None` | `None` | `false` |
| `SoftmaxAttention` | `pad = Some(…)` | `[b, h, s, s]`: hides the padded keys | `false` |

- Under the causal mask, a real query reads only to its left, and right padding is never there.
  So that mask does not need the padding.
- From an empty KV cache, the fast path always equals the general path. From a warm cache, it
  deliberately cuts the attention context.
- It still writes its pairs into the KV cache, and it advances both counters and the rotary
  table. So the overflow rules also apply to it. With no sliding window, it needs `c ≥ s`.

#### Step and rotation

- `block_step` is `block_forward` on one token, with the default options and `pad = None`. So
  one code path gives forward/step parity, up to the order of summation. The step skips only the
  debug assert on the counter (see "Overflow with no sliding window").
- Window token `t` uses table row `t`, a static `slice(0..s)`. A forward with `s > L` panics on
  the host.

#### Padding and queries with no readable pair

- **Right padding is a no-op.** A padded pair is never read and never written. The counters and
  the table advance only by `len_b`. The padded outputs are exactly 0, and a padded input gets a
  gradient of exactly 0. The fast path also sets the padded outputs to 0.
- **No readable pair.** On the rows where `mask.all(-1)` holds, the block un-hides the mask
  before the op. After the op, it sets their outputs to 0. So their gradient is exactly 0.
- **Reason.** The docs of `module::attention` do not define a row with every pair hidden. The
  fallback of Burn gives a finite gradient there only because of the order of its clamps. The
  block does not rely on that order, so each backend gives the same finite result.
- Under the causal mask, only padded positions reach this rule. In `SoftmaxAttention`, a row
  with `len_b = 0` also reaches it.

#### Overflow with no sliding window

A full KV cache has no correct result, so an overflow is an error. Each rule holds for both
values of `read_kv_cache`.

- **Poison.** With no sliding window, the forward and the step set the outputs of an
  overflowing row to NaN. Every softmax attention block (with or without a sliding window)
  also sets the outputs to NaN when `start_b` or `kv_count_b` is at least 2²⁴, where f32
  stops counting.
- **Shape assert.** A host assert on `s ≤ c` is always on.
- **Counter assert.** The forward has a host assert on the counter, under `debug_assertions`.
  The step has none, because a captured step must not read back to the host.
- **Duties of the caller.** Outside the capture, the caller does two checks:
  - It bounds the sequence length to `c`, or it checks `kv_count_b ≤ c`. It does not use
    `kv_fill`, which saturates at `c`.
  - It checks that the outputs or the logits are finite.

#### Gradient horizon and packed rows

- `takes_grad_horizon` returns `false` for both blocks.
- The causal block does not override `block_forward_packed`, so its `reset_align` stays `None`.
  An H-Net takes no packed rows.

### 5. burn-mamba-example: `hnet-1stage-l`

#### Model

- The encoder and the decoder have four Mamba-2 layers each, at width 1024, with no
  feed-forward. The Mamba-2 settings are those of the `mamba2-130m` checkpoint, except the width.
- The main stack has 22 layers at width 1536. Each layer has a softmax attention block and a
  feed-forward of 4096.
- The main-stack block has 16 heads, no biases, `rotary_width: Some(48)` and no sliding window.
- The network is `HNetVocabNetwork<Mamba2, CausalSoftmaxAttention>`.
  `HNetVocabShape::init(&[stage], &main, device)` builds it. `MambaHNetVocabNet` does not fit,
  because it has Mamba on both sides.
- The routing defaults of burn-stack match goombalab, so the stage shape sets no routing option.
  It has a decoder, and `width_proj` stays `false`.
- The vocabulary is 256 with no rounding. `missing_lm_head` is `false`, and there is no start
  embedding.

#### Checkpoint spec and run wrapper

- `CheckpointSpec` gets an enum for the network, an enum for the tokenizer, and the sampler and
  run settings of the checkpoint. The asset module reads these fields.
- The shared run wrapper holds a `Network` enum and a matching caches enum, with the arms `Mamba`
  and `HNet`. The feature gates the `HNet` arm.
- The sequential run and the parallel run stay one copy each. They call the enums.
- `HNetVocabNetwork` takes pairs `(token, flag)` and gives 257 logits. The `HNet` arm sets each
  flag to 0, and it keeps only the first 256 logits. The checkpoint has no weights for the flag
  head, so logit 256 has no meaning.
- The wasm `MambaWrapperBuilder` stays on `MambaVocabNet`.

#### Feature, order and wasm

- The feature is `hnet-1stage-l = ["mamba2", "softmax-attention"]`.
- The entry is last in `CHECKPOINTS`. `MAMBA_CHECKPOINT=hnet-1stage-l` selects it.
- It is the first native-only checkpoint. A wasm build with the feature stops at a
  `compile_error!`. With the feature off, the shared code compiles for wasm.
- It has no `frontend/` directory and no deploy step. The checklist for a new checkpoint states
  this exemption.

#### Tokenizer and streaming

- `Tokenizer` becomes an enum with a `Byte` variant, which has no asset to download.
- Encode gives `[254] + utf8(prompt)`. EOS is `255`, and the variant returns it directly.
- Decode removes `254` and `255`, then calls `String::from_utf8_lossy`.
- `TokenOutputStream` does not change. A partial character decodes to U+FFFD, which is not a
  letter, so the stream holds the bytes until the character is complete. So a complete character
  never gives U+FFFD in the middle of a run.
- **Accepted U+FFFD.** The lossy decode gives U+FFFD in two cases: the run stops inside a character
  (`decode_rest` gives the tail), or an invalid byte comes before a letter.

#### Sampler, lengths and limits

| Setting | Value for `hnet-1stage-l` |
|---|---|
| default sampler | greedy argmax, with no repeat penalty |
| fallback, if the greedy text loops | seeded, temperature `1.0`, top-p `0.9`, no repeat penalty |
| prompt | `"Mamba is the"` |
| sequential run | 400 bytes, with the BOS and the prompt |
| parallel run | 100 bytes |
| `attention_capacity` (`default_attention_capacity` of the block) | 400 |
| `default_max_window` | 400 |

- The sampler settings of each checkpoint replace the hardcoded repeat penalty of `1.1`. The
  other checkpoints keep their current values.
- **Fallback sampler.** `MAMBA_SAMPLER=fallback` selects it in the native binary. With no value, the
  binary uses the default sampler. An unknown value, or a checkpoint with no fallback, gives an error.
- **Length check.** The run returns an error when the prompt or a run length is more than the
  attention capacity. The main stack reads at most one kept position for each byte. So a run that
  passes this check cannot overflow a KV cache.
- **Finite check.** The run checks the 256 logits before `sample_argmax`, and it returns an error
  when one is not finite. The argmax of 256 NaN logits is 255, which is EOS.
- **Parallel run.** It sets `read_kv_cache: false` for the main stack. So the forward does not
  score 400 empty slots, and the agreement gate compares the fast path with the step.
- **Step mode.** The native run uses `StepMode::Gathered`, which steps the main stack only on a
  kept position.

#### Load module

The key remap of the existing load module is 1-to-1, so it cannot split a tensor. A sibling module
loads this checkpoint, with `WeightsSource::File` and the existing hub client. It does these steps:

1. Read the tensors.
2. Rename the keys to the parameter paths of our modules.
3. Split the rows of each `Wqkv` into `query`, `key` and `value`.
4. Permute the rows of Wq and Wk inside each head with `π = [0,24,1,25,…,23,47,48..95]`. Do this in
   the PyTorch layout, before the transpose. `value` and `output` do not change.
5. Transpose each 2-D weight of a `Linear`. This includes the router, `residual_proj` and
   `lm_head`. It does not include the embedding.
6. Apply the result with `module.apply(…)`.

Two rules apply to all steps:

- **Memory.** Transform one tensor at a time, or defer each transform until `apply` reads it. A
  second full copy adds up to 2.53 GiB to the peak.
- **Strict result.** The 214 tensors become 258 parameters. Only `flag_embedding`,
  `flag_head.weight` and `flag_head.bias` can be missing. Any other missing parameter, any unused
  tensor and any apply error stops the load.

#### Checks, bench and docs

- `scripts/check.sh` lists `hnet-1stage-l` only in `native_features`. The wasm builds use the
  `checkpoints` list, so the feature is not there.
- `README.md` gets a line for the native-only checkpoint.
- The model bench skips the H-Net entries.

### 6. Existing consumers

A change that breaks a consumer also fixes it. burn-stack, burn-mamba (with `hnet-stories` and the
other examples) and burn-mamba-example must build, and each must pass its `./scripts/check.sh`.

## Testing Decisions

A good test checks external behavior through the public block, container or load API. It does not
check a private helper. Each expected value comes from outside the code under test: a definition,
Burn, the row run alone, or the header of the checkpoint. Tests run on `flex`, take their device
from `test_device()` and pass each tolerance through `dtype_tol`. A test that cannot fail first gets
a mutation check in its ticket.

### Seams in burn-mamba

All these seams are in the table of `docs/agents/testing.md`. No new seam is necessary.

- **Block contracts.** Run each contract on `Block` on all five settings, and each contract on
  `CausalBlock` on settings 1 to 4. The contracts run with `read_kv_cache = true`. The settings have
  `d_model = 8`, `n_heads = 2` and `default_max_window = 8`.

  | # | Block | `c` | Other settings |
  |---|---|---|---|
  | 1 | `CausalSoftmaxAttention` | 16 | none |
  | 2 | `CausalSoftmaxAttention` | 16 | `rotary_width = 2` |
  | 3 | `CausalSoftmaxAttention` | 4 | `sliding_window = 4`, so the ring wraps inside a 7-token window |
  | 4 | `CausalSoftmaxAttention` | 6 | `sliding_window = 4` |
  | 5 | `SoftmaxAttention` | 16 | none |

  The cut contracts and the packed contract return early for this family. The Muon contracts check
  the four projections.
- **Forward/step parity.** The contracts give this seam for the family: the forward equals the step
  unrolled, and a forward splits into windows through the cache.
- **Mechanism against its direct form:**
  - **Reduction to Burn.** Equal starts give the result of `RotaryEncoding::apply` after `shift`.
  - **Fast path.** It equals the general path from an empty KV cache in outputs, caches and gradients.
    The cases are:
    1. Causal, with no sliding window, with and without right padding.
    2. Causal, with a sliding window and `s > w`, with and without right padding.
    3. Without the causal mask and with right padding. One row has `len_b = 0`.
  - **Rotary state.** It stays plain and f32. On an autodiff device with `Balanced` checkpointing, a
    forward, a `cache_detach` and one more forward do not panic. `k` and `v` keep the strategy.
  - **No readable pair.** The output is 0, and the gradients are finite.
  - **Overflow.** Test the shape assert, the debug assert and the NaN poison, with both values of
    `read_kv_cache`. In a debug build, the assert stops an overflowing forward before its poison
    shows. So the step tests the poison of an overflow, and a forward with `start_b` at 2²⁴ tests the
    poison of each path.
- **Padding.** Extend the existing padding tests to all four families. Each padded row equals the row
  alone in its real outputs, in every cache field and in the gradients. The gradients are those of the
  parameters, the input and the incoming cache. For softmax attention, the padded outputs and the
  gradients of the padded inputs are also exactly 0.
- **RoPE-trick rename.** The existing rotation tests, under their new names, prove that the behavior
  does not change.

### Seams in burn-stack

The table of `../burn-stack/docs/agents/testing.md` gives these seams.

- **Containers with `RefBlock`.** A block that returns `false` panics at the build of a stack with a
  gradient horizon, and in `forward` when `grad_horizon` is set after build. It builds with no
  horizon. The same holds inside a `BidiBlock`. A block that returns `true` builds with a horizon.
- **Block contracts.** Both cut contracts return early on a test block that returns `false`. This holds
  also when that block breaks the cut contract. The existing test block with a packed-rows switch is the
  prior art.
- **Reconciled branch.** The activation tests pass with `fresh_cache`, and `./scripts/check.sh` passes.

### Seams in burn-mamba-example

That repo has its own tests next to each module. These tests need no weights.

- **Manifest.** The 214 names and shapes of the checkpoint map to the 258 parameters. Only the three flag
  parameters are missing. The transpose rule covers the `Linear`s outside the layers. The manifest tests
  of the current checkpoints are the prior art.
- **Strict load.** On a small model, one more missing parameter, one unused tensor and one wrong shape each
  stop the load.
- **Permutation.** On small random data with `rotary_width: Some(48)`, the permuted Wq and Wk give the
  halves pairing of goombalab on the first 48 dims. The expected value comes from a direct halves rotation
  in the test.
- **Step modes.** On a small random `HNetVocabNetwork<Mamba2, CausalSoftmaxAttention>`,
  `StepMode::Masked` and `StepMode::Gathered` give equal logits.
- **Byte tokenizer.** Test the BOS, the EOS, the removal of both on decode, and a multi-byte character that
  the stream receives in parts. Test the two accepted cases of U+FFFD too.
- **Limits.** A run above the attention capacity gives the length error. NaN logits give the finite-check
  error, not EOS.
- **Builds.** `./scripts/check.sh` builds the native feature. It also builds the shared code for wasm
  without the feature.

### Manual native gates

These gates need the full weights. Ask the user before each download, load or run of the full model.

1. **Coherent text.** The sequential run of 400 bytes gives coherent text. If the greedy text loops, use the
   fallback sampler.
2. **Forward/step agreement.** With the greedy sampler, the parallel run and the sequential run give the same
   text over the 100 bytes of the parallel run.

No gate compares logits with the Python code.

## Out of Scope

**Not part of this effort:**

- `hnet-stories` with the hybrid architecture. It comes after the 2-stage model works. The rule for existing
  consumers still covers the current `hnet-stories`.
- Training runs. The forward must still support training.
- A gradient horizon over softmax attention. The spec refuses it with the `Block` hook.
- Logits that match the Python code.

**Deferred, with no spec yet:**

- The 2-stage model (`hnet_2stage_L`) and layer stacks that mix families. The sliding window that this model
  needs is already in this spec.
- The cost of attention on long prompts, above the attention capacity of 400.
- A load in f16 or bf16. The checkpoint is f32, and the f32 load fits on the CPU.
- A wasm build or a web view.
- Bench and kernels cases for `hnet_1stage_L`.

## Further Notes

- **Memory budget.** The cap of this machine is 10 GiB. The load probe gave a peak RSS of 4.80 GiB, with
  2.70 GiB of anon memory, in 11.2 s. After the load, about 7 GiB is free for the caches and the activations.
- **KV caches.** In f32, the main stack takes about 264 KiB for each position of each row. At 400 positions,
  that is about 103 MiB.
- **Rotary tables.** At 400 positions, the tables of the main stack take about 3.22 MiB (22 × 400 × 48 × 2 ×
  4 B), so the copy on each call is small.
- **Size of `default_max_window`.** The example sets it to the attention capacity, which removes a second
  limit. With a very large attention capacity, set it to the longest forward window instead, because each call
  copies the whole table.
- **Ticket storage.** All implementation tickets of this effort stay in `.scratch/hnet-1stage-l/issues/` of
  this repo, so that the sibling checkouts stay untouched. Each ticket changes one repo and names that repo
  near its top. This is an exception to `docs/agents/issue-tracker.md`, which puts a burn-stack ticket in
  burn-stack. The numbers continue after `06`.
- **Sources.** The decisions and their reasons are in [the map](map.md) and in its tickets 01 to 06. The
  trade-offs are in [ADR-0013](../../docs/adr/0013-burn-mamba-also-hosts-softmax-attention.md),
  [ADR-0014](../../docs/adr/0014-a-shim-over-burn-defaults-to-burn.md) and
  [ADR-0015](../../docs/adr/0015-the-cache-holds-every-state-that-advances.md).
