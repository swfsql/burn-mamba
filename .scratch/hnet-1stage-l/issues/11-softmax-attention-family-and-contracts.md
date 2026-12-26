# 11: The softmax attention family and its block contracts

Repo: burn-mamba

Status: resolved

Blocked by: `10-burn-mamba-pin-gates-and-padding-prep.md`

Spec: `../spec.md`

**What to build:** burn-mamba has a softmax attention family, behind its own
feature. `CausalSoftmaxAttention` trains with a forward and decodes with a step.
`SoftmaxAttention` has only a forward. Both keep the block contracts of burn-stack,
so each container takes them unchanged. This ticket gives the general path, which
reads the KV cache. Ticket 12 adds the fast path.

The symbols of this ticket are:

| Symbol | Meaning |
|---|---|
| `s` | the token count of the window of a call |
| `c` | the attention capacity |
| `w` | the rotary width. It never means the sliding window. |
| `window` | the size of the sliding window |
| `L` | the row count of the rotary table |
| `len_b` | the count of real tokens of each row |
| `n` | `kv_count_b` before the call |

### Feature and scope

- [ ] Add the feature `softmax-attention` to `default`. Ticket 10 already declares it as
  `softmax-attention = []`. It does not enable `autodiff`, because the family has no custom
  backward. It does not forward to burn-stack, which has no such feature.
- [ ] Add the module `src/softmax_attention/`, behind the feature. It has a
  `prelude`, and the prelude of the crate exports it. The module is outside
  `src/family/`. `MambaBlock`, `MambaCache` and `MambaBlockConfig` do not change.
- [ ] Use only portable tensor ops of Burn (ADR-0001). Call
  `burn::tensor::module::attention` for the scores.
- [ ] Update the scope lines of `AGENTS.md`, `src/lib.rs` and `README.md`. Add the
  feature to the feature list of `AGENTS.md`.
- [ ] Update `docs/file-map.md`. Add the new suffix letters to `docs/notation.md`:
  - `c`: the attention capacity.
  - `w`: the rotary width.
  - In this family, `l` is the row count of the rotary table, `i` is half of the
    rotary width, and the `d` of `k_bhcd` is the head dim.
- [ ] `scripts/check.sh` also builds with only `softmax-attention,backend-flex`,
  with and without `--tests`, in its per-family loop. Both builds give no warning.
- [ ] Keep the version `0.97.0` if ticket 10 is not pushed. If it is pushed, bump the minor
  version.

### Types and config

- [ ] `SoftmaxAttentionSettings` is a `Config` with every shared field:

  | Field | Type and default | Rule |
  |---|---|---|
  | `d_model` | `usize`, required | |
  | `n_heads` | `usize`, required | `d_model % n_heads == 0`. The head dim is `d_model / n_heads`. |
  | `query_bias`, `key_bias`, `value_bias`, `output_bias` | `bool = true` | |
  | `initializer` | the default of Burn's `MultiHeadAttentionConfig` | KaimingUniform with a gain of `1/√3` and `fan_out_only: false` |
  | `scale`, `softcap` | `Option<f64> = None` | A set `softcap` is positive. |
  | `rotary_width` | `Option<usize> = None` | `None` is the whole head dim. The width is even, positive and at most the head dim. |
  | `rotary_theta` | `f32 = 10000.0` | Positive |
  | `default_max_window` | `usize`, required | The rows `L` of the rotary table in a fresh cache |
  | `default_attention_capacity` | `usize`, required | The slots `c` of the KV cache in a fresh cache |

- [ ] `init` asserts each rule of the table. Each message names the field.
- [ ] `CausalSoftmaxAttentionConfig { attention, sliding_window }`, with
  `sliding_window: Option<usize> = None`. `init` asserts that a sliding window is
  positive and that `default_attention_capacity ≥ window`.
- [ ] `SoftmaxAttentionConfig { attention }`. It has no sliding window setting.
- [ ] `SoftmaxAttentionCore` is a `Module` with four `Linear`s, `query`, `key`, `value`
  and `output`, each `d_model → d_model`, and with scalar settings. It has no plain
  `Tensor` field. Its methods hold all the logic that the two blocks share.
- [ ] Each block holds the core in a field `core`, so a record path is, for example,
  `core.query.weight`. The causal block also holds its sliding window.
- [ ] A full check runs in `init` and at the start of each call. It compares the
  settings with `lazy_shape` of each weight, through
  `crate::spec_check::check_shape` (ADR-0012).
- [ ] `CausalSoftmaxAttention` implements `Block` and `CausalBlock`.
  `SoftmaxAttention` implements only `Block`. Both configs implement `BlockConfig`.
- [ ] `takes_grad_horizon` returns `false` for both blocks. `untied_params` is empty.
  Neither block overrides `block_forward_packed`, so `reset_align` stays `None`.
- [ ] With the `optim` feature, `muon_projections` gives four specs:
  `ProjSpec::block_whole("core.query.weight", d_model)` and the same for `key`,
  `value` and `output`.
- [ ] `SoftmaxAttentionOptions` derives `Clone`, `Debug` and `Default`, and it has no
  field. Each caller builds it with `SoftmaxAttentionOptions::default()`. Ticket 12
  adds `read_kv_cache`. Do not add an option that does nothing, and leave no
  `unimplemented!()`.

### Cache

- [ ] `SoftmaxAttentionCache` serves both blocks. It has six float tensors, each with
  the batch on axis 0:

  | Tensor | Shape | Content |
  |---|---|---|
  | `k_bhcd`, `v_bhcd` | `[batch, n_heads, c, head_dim]` | The KV ring. The keys are stored after their rotation. |
  | `kv_count_b` | `[batch]` | The count of pairs that the row wrote, with the overwritten pairs included |
  | `rope_blw2` | `[batch, L, w, 2]` | The rotary table of the row, in the layout of Burn's `freq_complex` |
  | `inv_freq_bi` | `[batch, w / 2]` | The inverse frequencies of the row (Burn's `theta` tensor) |
  | `start_b` | `[batch]` | The position of table row 0 (Burn's `start_offset`) |

- [ ] `CacheTensors` visits all six tensors, and it visits `k_bhcd` first.
- [ ] `fresh_cache(batch, device)` uses the two defaults of the settings.
  `fresh_cache_with_capacity(batch, c, device)` gives another `c`. Each later call reads
  `c` and `L` from the shapes of its cache.
- [ ] In a fresh cache, `k_bhcd` and `v_bhcd` are zeros on `device`, in the default
  float dtype. The other four tensors are the **plain state**: f32, on
  `device.without_autodiff()`, for any default dtype.
- [ ] Each call takes the plain state through `without_autodiff()` before it uses it,
  and it returns the plain state plain and in f32. The block casts the table rows that
  it uses to the dtype of `q` and `k`.
- [ ] `kv_fill()` gives `min(kv_count_b, c)`. Its doc says that it saturates, so a
  caller cannot find an overflow with it.

### The forward

- [ ] **Rotation.** Window token `t` uses table row `t`, a static `slice(0..s)`. The
  block turns only the first `w` dims of each head of `q` and `k`, in adjacent pairs as
  Burn does. `v` does not turn. A forward with `s > L` panics on the host.
- [ ] **Keys and values.** The attention call reads the `c` slots of the incoming KV
  cache, followed by the `s` pairs of the window of the call.
- [ ] **Mask.** One bool mask of the full shape `[b, h, s, c + s]` holds the fill, the
  causal mask, the sliding window and the padding. `true` means hidden. Do not
  broadcast it, because a broadcast mask hits the open cubecl bug #4778.
  - Slot `j` holds pair `p = n − 1 − ((n − 1 − j) mod c)`. It is empty when `p < 0`.
  - Window token `u` is pair `n + u`. With the causal mask, query `t` reads it only when
    `u ≤ t`.
  - With a sliding window, query `t` reads only the pairs above `n + t − window`. The
    current token is one of these `window` pairs.
  - A padded key is hidden from each query, and a padded query reads no pair.
- [ ] **No readable pair.** Where `mask.all_dim(-1)` holds, un-hide the whole row before
  the op. After the op, set the output of that query to 0. So its gradient is exactly 0.
- [ ] **Padding.** Set the padded outputs to 0 after the `output` projection. A zero
  before that projection is not sufficient, because `output_bias` adds a value.
- [ ] **KV write.** Pair `p` goes to slot `p mod c`. Slot `j` takes window token
  `t = len_b − 1 − ((n + len_b − 1 − j) mod c)` when `t ≥ 0`. Otherwise it keeps its pair.
  - `mod c` is the Euclidean modulo: `remainder_scalar` on an int tensor. The `%` of Rust
    truncates, and it gives wrong slots.
  - Clamp `t` into `[0, s − 1]` before the `gather`. Then `mask_where` on the unclamped
    `t ≥ 0` selects the new pair or the old pair.
- [ ] **Shift.** After the call, `start_b` and `kv_count_b` each increase by `len_b`. The
  new table is a `gather` at `j + len_b` over the old table followed by `s` new rows. The
  new rows are positions `start_b + L` to `start_b + L + s − 1`.
- [ ] **Arithmetic of Burn.** The table uses the f32 formulas of Burn's `initialize` and
  `compute_rotary_frequencies`, in the same order of operations.
- [ ] **Step.** `block_step` is the forward on one token, with the default options and
  `pad = None`. It skips only the counter assert below. So one code path serves both.

### Overflow

- [ ] With no sliding window, a host assert `s ≤ c` is always on. With a sliding window, a
  host assert `c ≥ window` on the shape of the cache is always on.
- [ ] With no sliding window, the forward has a host assert under `debug_assertions`:
  the largest `kv_count_b + len_b` is at most `c`. The step has no such assert, because a
  captured step must not read back to the host.
- [ ] With no sliding window, a row with `kv_count_b + len_b > c` gives NaN in all its
  outputs, in the forward and in the step. Its padded positions are also NaN. The other
  rows keep their values.
- [ ] In each softmax attention block, with or without a sliding window, a row gives NaN
  in all its outputs when `start_b` or `kv_count_b` is at least 2²⁴. Compare the counters
  after they increase by `len_b`. This also covers an incoming counter at 2²⁴ and a
  call that crosses it.
- [ ] The doc of each block states the two duties of the caller, outside a capture:
  - It bounds the sequence length to `c`, or it compares `kv_count_b` with `c`.
  - It makes sure that the outputs are finite.
- [ ] The NaN of an overflow does not go through the `check-nan` guard (`sanity`).

### Tests: block contracts

- [ ] Add the settings below to `src/family/tests/block_contract.rs`. Each has
  `d_model = 8`, `n_heads = 2` and `default_max_window = 8`. The tolerance is a new
  constant `SOFTMAX_ATTENTION_TOL: f32 = 1e-4`, which each contract passes through
  `dtype_tol`.

  | # | Block | `c` | Other settings |
  |---|---|---|---|
  | 1 | `CausalSoftmaxAttention` | 16 | none |
  | 2 | `CausalSoftmaxAttention` | 16 | `rotary_width = 2` |
  | 3 | `CausalSoftmaxAttention` | 4 | `sliding_window = 4`, so the ring wraps inside a 7-token window |
  | 4 | `CausalSoftmaxAttention` | 6 | `sliding_window = 4` |
  | 5 | `SoftmaxAttention` | 16 | none |

- [ ] The contracts on `Block` run on settings 1 to 5. The contracts on `CausalBlock` run
  on settings 1 to 4. The header of that file lists the settings.
- [ ] The contract tests of this family run in each build that has a Mamba family, as
  in the default build. A build with only `softmax-attention` has no `family` module, so
  it checks only that the family compiles. Gate the new settings on the feature, so that
  each build with one Mamba family still compiles.
- [ ] `cargo test --lib block_contract -- --test-threads=1` passes.

### Tests: mechanisms

Put these in `src/softmax_attention/tests.rs`. `VAL_TOL` is `1e-4` and `GRAD_TOL` is
`1e-3`, each through `dtype_tol`. "Exactly" means a tolerance of 0. Compare large values
with `max_rel_diff`.

- [ ] **Reduction to Burn.** For the starts 0, 3 and 9, an unpadded window gives these
  results. A warm forward over one shorter window at a time moves the start.
  - `rope_blw2` of each row equals `freq_complex` of Burn's `RotaryEncoding` after `shift`,
    within `dtype_tol(1e-6)`.
  - The new keys in `k_bhcd` equal `RotaryEncoding::apply(k, 0)` on the projected keys,
    within `dtype_tol(1e-6)`. Run it with the whole head dim and with `rotary_width = 2`.
  - `shift` panics when the start does not increase, so use the unshifted table for
    start 0.
  - Under `dev-f16`, Burn computes its own table in f16. So return early when the default
    float dtype is not f32.
- [ ] **Reduction to the attention op.** From a fresh cache, the outputs equal the four
  projections around `module::attention` with Burn's rotated `q` and `k`, within `VAL_TOL`.
  Use `is_causal: true` for the causal block and `false` for `SoftmaxAttention`.
- [ ] **Sliding window by its definition.** With `sliding_window = 3`, the output at token
  `t` equals the last output of the same weights with no sliding window, run from a fresh
  cache on only the last `min(t + 1, 3)` tokens. The tolerance is `VAL_TOL`. The scores
  depend only on relative positions, so the two agree.
- [ ] **Rotary state.** On `test_device().autodiff().gradient_checkpointing()`, a forward, a
  `cache_detach` and one more forward do not panic.
  - After each forward, the plain state is not autodiff, and its dtype is f32.
  - After the `cache_detach`, `k_bhcd` and `v_bhcd` have the strategy `Balanced`.
  - A backward from the second forward reaches each weight of the block.
- [ ] **Gradients across windows.** Without the `cache_detach`, a loss on only the second
  window gives a gradient to the input of the first window that is not zero.
- [ ] **No readable pair.** In `SoftmaxAttention`, a row with `len_b = 0` and an empty KV
  cache gives outputs that are exactly 0. Each gradient is finite, and the gradient of
  that row of the input is exactly 0.
- [ ] **Overflow.** With `c = 4` and no sliding window:
  - A forward with `s = 5` panics with the shape assert.
  - In a debug build, a forward with `s = 3` from a count of 2 panics with the counter
    assert. Gate this test with `#[cfg(debug_assertions)]`.
  - The step gives finite outputs for tokens 1 to 4, and NaN for token 5.
  - In a batch, only the row that overflows in the step is NaN. The other row equals that
    row alone within `VAL_TOL`.
- [ ] **Counter limit.** Each output is NaN in these cases:
  - A forward with `start_b` at 2²⁴, on each of the three kinds of block: causal, causal
    with a sliding window, and `SoftmaxAttention`.
  - A forward with `kv_count_b` at 2²⁴ on the causal block with a sliding window.
  - A step with `kv_count_b` at 2²⁴ on the causal block with no sliding window.
- [ ] **Limits of the config and the cache.** Each of these panics with a message that
  names its field or its sizes: `s > L`, a sliding window above `c` in `init` and in the
  forward, an odd rotary width, and `d_model` that `n_heads` does not divide.
- [ ] **`kv_fill`.** With `c = 4` and `sliding_window = 4`, it gives 3 after 3 tokens and 4
  after 7 tokens, exactly.
- [ ] **Muon.** Each config gives exactly four specs. Add this case to
  `src/family/tests/optim.rs`, or beside the other tests of the family.
- [ ] `cargo test --lib softmax_attention -- --test-threads=1` passes.

### Tests: padding

- [ ] Add softmax attention to `src/padding/tests.rs`, through the `check_each_row_alone` of
  ticket 10. Run the causal block with `c = 16`, the causal block with `sliding_window = 4`
  and `c = 4`, and `SoftmaxAttention` with `c = 16`.
- [ ] Each row equals that row alone in these values:
  - its real outputs and every cache field, within `dtype_tol(1e-4)` (`VAL_TOL`),
  - the gradients of the parameters, of the input and of the incoming cache, within
    `dtype_tol(1e-3)` (`GRAD_TOL`).
- [ ] The plain state carries no gradient. So the two runs agree on no gradient for these
  four tensors.
- [ ] The padded outputs and the gradients of the padded inputs are exactly 0.
- [ ] `cargo test --lib padding -- --test-threads=1` passes.

### Close

- [ ] Add `src/softmax_attention/tests.rs` to the row "Mechanism against its direct form"
  of `docs/agents/testing.md`.
- [ ] Do a mutation run for each new test that did not fail first. Record each result
  under `## Comments`. Include these breaks: `%` in place of `remainder_scalar`, a zero
  before the `output` projection, and a sliding window of `window + 1`.
- [ ] The complete check passes: `./scripts/check.sh`.

## Context

The order of the tickets of this effort is below. They all stay in
`.scratch/hnet-1stage-l/issues/` of burn-mamba, and each one changes one repo.

| Ticket | Repo | Blocked by |
|---|---|---|
| `07-reconcile-burn-stack-branches.md` | burn-stack | none |
| `08-burn-stack-grad-horizon-hook.md` | burn-stack | 07 |
| `09-mamba3-rope-trick-rename.md` | burn-mamba | none |
| `10-burn-mamba-pin-gates-and-padding-prep.md` | burn-mamba | 08, 09 |
| `11-softmax-attention-family-and-contracts.md` (this ticket) | burn-mamba | 10 |
| `12-softmax-attention-fast-path.md` | burn-mamba | 11 |
| `13-example-migrate-to-current-api.md` | burn-mamba-example | 12 |
| `14-example-enums-byte-tokenizer-and-sampler.md` | burn-mamba-example | 13 |
| `15-example-hnet-1stage-l-checkpoint.md` | burn-mamba-example | 14 |

What the earlier tickets deliver:

- **Ticket 08.** burn-stack 0.53.0, with `Block::takes_grad_horizon` (default `true`). A stack
  with a gradient horizon panics over a block that returns `false`, and the two cut contracts
  return early for it.
- **Ticket 09.** The RoPE-trick code of Mamba-3 has `rope_trick` in its names, so the name
  `rope` in this family has one meaning.
- **Ticket 10.** burn-mamba 0.97.0, with the pin on that burn-stack commit.
  - The feature `softmax-attention = []` exists, but it is not in `default`.
  - A build with only that feature compiles, with warnings on unused items of
    `src/padding.rs`, `src/padding/tests.rs` and `src/spec_check.rs`. This family uses them.
  - `check_each_row_alone` compares the gradients of the parameters, of the input and of the
    incoming cache, for a cache of any type.

Facts and reasons from the design:

- **The consumer.** The main stack of `hnet_1stage_L` uses the causal block with 16 heads,
  no biases, `rotary_width: Some(48)`, no sliding window and an attention capacity of 400
  (ticket 15).
- **Burn first (ADR-0014).** The defaults are those of Burn. A checkpoint gets its
  conventions with an opt-in field or with a transform at load time. So the family has no
  pairing option.
- **Why not Burn's own modules.** The cache of `MultiHeadAttention` grows by `cat`, and an
  H-Net step needs a cache of a constant shape. `RotaryEncoding` takes one start for the
  whole batch, and its `shift` takes `&mut self`.
- **Why the cache holds the rotary state (ADR-0015).** The caller decides how a block
  advances. `start_b` and `kv_count_b` are equal in normal use, but a caller can move each
  one alone.
- **Why the no-readable-pair rule.** The docs of `module::attention` do not define a row
  with every pair hidden. The fallback of Burn gives a finite gradient there only because of
  the order of its clamps.
- **Why NaN.** A full KV cache has no correct result. A NaN cannot pass as a correct one.
- **No tch test.** The mask convention of the tch backend is not verified. Run the tests on
  `flex`.
- **`scale`.** A set `scale` forces the fallback on cubecl. The default is
  `1/√head_dim`.
- **`w` in the spec.** `../spec.md` also writes `w` for the size of the sliding window. This
  ticket writes `window` for it, because `w` is the shape suffix of the rotary width.

## Names that stay

| Name | What it is |
|---|---|
| `rope_trick`, `apply_rope_trick` | The rotation code of Mamba-3. This family shares no code with it (ADR-0013). |
| `wrap_angle` | A helper of the Mamba-3 rotation. The rotary table does not use it, because Burn's table does not. |
| `row_end`, `RowEnd` | Helpers of the Mamba families, with a gate on them. This family does not use them. |

Do not write "full attention". Write "with no sliding window" or "without the causal
mask". Write "attention capacity", not "capacity" alone.

## Burn autodiff rules

These rules come from `../burn-stack/docs/burn/autodiff-semantics.md`.

- **§1 rule 3, and §5.1.** `from_inner` enables autodiff on any plain tensor, with the
  `Disabled` strategy. `without_autodiff` does nothing to a plain tensor. So take the plain
  state down on each call, and never lift it.
- **§6, "One op with mixed inputs".** A plain input is a constant in an op with an autodiff
  tensor of any strategy. Two autodiff inputs with different strategies panic. This is why
  the rotary state is plain.
- **§7, "The graph and its memory".** An op on an autodiff tensor registers a graph step,
  also when the tensor is untracked. So do the shift and the counters on plain tensors.
  `detach` is not sufficient.
- **§8, "Gradient checkpointing".** `cache_detach` of burn-stack lifts each tensor with the
  strategy of the first tensor of the traversal. If the first tensor is plain, `k_bhcd` and
  `v_bhcd` leave autodiff. So visit `k_bhcd` first.
- **§9.3, "Plain `Tensor` fields".** `Module::map` skips such a field, and `Module::train`
  gives it the `Disabled` strategy. So the core has no plain `Tensor` field. The cache needs
  its hand-written `CacheTensors`.
- **§3, "The three states of a float tensor".** To know if a gradient reaches a tensor, ask
  `is_tracked()`, not `is_require_grad()`.
- **§5.2, and §11 trap 11.** Burn permits one backward for each graph. Build two graphs, or
  add the losses, when a test compares two runs.
- **§11 trap 10.** `require_grad()` panics on a tensor without autodiff and on a non-leaf.
  The padding helper makes a leaf of each tensor of the incoming cache. The plain state of a
  returned cache has no autodiff, so the helper must skip a tensor that is not autodiff.
- **§4.** The `dev-f16` default applies to each new tensor, also to the `.float()` of an int
  tensor. So give f32 explicitly for the plain state.

## Burn config rules

These rules come from `../burn-stack/docs/burn/config-semantics.md`.

- **§1 rules 1 and 3, and §4.** `#[config(default = ...)]` sets only the default of `new(...)`.
  A JSON must hold each field that is not an `Option`. This family has no older JSON, so no
  field needs a workaround.
- **§3, "Struct field classification".** The required fields are the arguments of `new(...)`,
  in the order of their declaration. An `Option` field needs no attribute to get `None`. A
  string default parses as Rust tokens, which the `initializer` needs.
- **§1 rules 2 and 4, and §6 traps 2 and 3.** Add no `#[serde(...)]` attribute. Do not derive
  `Clone`, `Serialize` or `Deserialize` beside `Config`.
- **§5, "Round-trip I/O and tests".** The JSON contracts already do the round trip of each
  config. Do not add another one.

## References

- `docs/adr/0013-burn-mamba-also-hosts-softmax-attention.md`,
  `docs/adr/0014-a-shim-over-burn-defaults-to-burn.md`,
  `docs/adr/0015-the-cache-holds-every-state-that-advances.md` and
  `docs/adr/0012-block-reads-its-sizes-from-its-spec.md`.
- `GLOSSARY.md`, "Softmax attention", and the entry **Rotary position embedding**.
- `docs/source-terms.md`, the goombalab entries `window_size`, `max_seqlen` and
  `RotaryEmbedding`.
- Burn 0.22.1, in the cargo registry:
  - `burn-nn/src/modules/rope_encoding.rs`: the table, `apply` and `shift`.
  - `burn-nn/src/modules/attention/mha.rs`: the names and the defaults of the config.
  - `burn-tensor/src/tensor/module.rs`: `attention` and its options.
- Family code to copy: `src/mamba2/cache.rs` (a cache), `src/family/adapters.rs` (the trait
  impls), `src/family/cache_traversal.rs` (a traversal) and `src/spec_check.rs`.
- Tests to copy: `src/family/tests/block_contract.rs`, `src/padding/tests.rs`, and
  `grad_horizon_keeps_the_checkpointing_strategy` in
  `../burn-stack/src/reference/tests/grad_horizon.rs`.
- Seams in `docs/agents/testing.md`: "Block contracts" (also the source of forward/step
  parity for this family) and "Mechanism against its direct form".

## Comments

- Committed on `hybrid` at `e2678b1e85166172ca58d6e2105d31b3b9e006d9`, at
  version `0.98.0`.
- `cargo test --lib --features dev-f16 softmax_attention -- --test-threads=1`
  (19 passed), `cargo test --lib --features dev-f16 padding -- --test-threads=1`
  (11 passed) and `./scripts/check.sh` passed with zero warnings.
- Mutation results (each reverted cleanly and verified byte-identical):
  - M01a (truncating `%` in KV write): failed `padded_rows_equal_each_row_alone`
    and `padded_softmax_attention_is_each_row_alone`.
  - M01b (truncating `%` in mask slot pairs): failed `forward_equals_step_unrolled`,
    `forward_splits_into_windows_through_the_cache`,
    `a_fresh_call_reduces_to_the_attention_op` and
    `sliding_window_matches_its_definition`.
  - M02 (zero padding before `output` projection): failed
    `padded_softmax_attention_is_each_row_alone` and
    `a_query_with_no_readable_pair_gives_zero`.
  - M03 (sliding window `window + 1`): failed
    `sliding_window_matches_its_definition`.
  - M04 (table gather at `j` instead of `j + len_b`): failed
    `forward_equals_step_unrolled`, `forward_splits_into_windows_through_the_cache`,
    `rotary_state_reduces_to_burn` and `sliding_window_matches_its_definition`.
  - M05 (wrong rotation sign): failed `a_fresh_call_reduces_to_the_attention_op`
    and `rotary_state_reduces_to_burn`.
  - M06 (traversal visits `kv_count_b` first): failed
    `rotary_state_stays_plain_under_checkpointing`.
  - M07 (detached `k` and `v` in KV write): failed `gradients_go_across_windows`.
  - M09 (`s <= c` assert disabled, after tightening expected panic text):
    failed `a_window_above_the_attention_capacity_panics`.
  - M10 (debug counter assert disabled): failed
    `a_forward_that_overflows_panics_in_a_debug_build`.
  - M11 (overflow poison at `> c + 1`): failed
    `the_step_that_overflows_gives_nan` and `only_the_row_that_overflows_gives_nan`.
  - M12 (poison every row on any overflow): failed
    `only_the_row_that_overflows_gives_nan`.
  - M13 (counter limit set to infinity): failed `a_counter_at_the_limit_gives_nan`.
  - M14 (`s <= L` assert disabled): failed
    `a_window_above_the_rotary_table_panics`.
  - M15 (`init` sliding-window assert disabled): failed
    `a_sliding_window_above_the_attention_capacity_panics_in_init`.
  - M16 (forward `c >= window` assert disabled): failed
    `a_sliding_window_above_the_attention_capacity_panics_in_the_forward`.
  - M17 (even-width rule removed): failed `an_odd_rotary_width_panics`.
  - M18 (divisibility rule removed): failed
    `n_heads_that_does_not_divide_d_model_panics`.
  - M19 (`kv_fill` clamp at `c + 100`): failed
    `kv_fill_saturates_at_the_attention_capacity`.
  - M20 (`output` Muon spec dropped): failed `each_config_gives_four_muon_specs`.
  - M21 (`len_b` ignores padding mask): failed `padded_rows_equal_each_row_alone`,
    `padded_softmax_attention_is_each_row_alone` and
    `only_the_row_that_overflows_gives_nan`.
  - M08 / M08b (removing no-readable-pair un-hide or post-attention zero):
    survived on `flex` because only padded queries can have no readable pair,
    post-output padding zeroing zeroes them, and `flex` gives finite values on
    fully hidden rows. Both guards stay in place for backends without that
    guarantee.
