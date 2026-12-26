# 12: The fast path of softmax attention

Repo: burn-mamba

Status: resolved

Blocked by: `11-softmax-attention-family-and-contracts.md`

Spec: `../spec.md`

**What to build:** A caller sets `read_kv_cache` to `false`, and the forward scores
only the pairs of its window. A window of `s` tokens then costs `s × s` scores, and
not `s × (c + s)`. From an empty KV cache, the result equals that of the general
path. The default stays the general path.

The symbols are those of ticket 11:

| Symbol | Meaning |
|---|---|
| `b`, `h` | the batch and the count of heads |
| `s` | the token count of the window of a call |
| `c` | the attention capacity |
| `window` | the size of the sliding window. The letter `w` is only the rotary width, as in `rope_blw2`. |
| `len_b` | the count of real tokens of each row |

### Option

- [ ] `SoftmaxAttentionOptions` becomes a `Config` with one field,
  `read_kv_cache: bool`, with a default of `true`.
- [ ] Write `impl Default` by hand, with `Self::new()`. A derived `Default` gives
  `false` for a `bool`, which would select the fast path in each existing caller.
- [ ] The doc of the field says when the two paths agree, and that the fast path cuts
  the attention context of a warm cache on purpose.
- [ ] `block_step` stays on the default options, so it always reads the KV cache.

### Attention call

- [ ] With `read_kv_cache = false`, the keys and the values of the attention call are
  only the `s` pairs of the window. The call has no axis of size `c`. Its arguments are:

  | Block | Input | Mask | `is_causal` |
  |---|---|---|---|
  | `CausalSoftmaxAttention` | no sliding window, or `s ≤ window`, with any `pad` | `None` | `true` |
  | `CausalSoftmaxAttention` | a sliding window with `s > window`, with any `pad` | `[b, h, s, s]`: causal mask and sliding window | `false` |
  | `SoftmaxAttention` | `pad = None` | `None` | `false` |
  | `SoftmaxAttention` | `pad = Some(…)` | `[b, h, s, s]`: hides the padded keys | `false` |

- [ ] Each mask has the full shape, with no broadcast (cubecl bug #4778). `true` means
  hidden.
- [ ] The paths differ only in the keys, the values, the mask and `is_causal` of that
  call. They share the projections, the rotation, the no-readable-pair rule, the KV
  write, the shift, the padded zeros and the overflow rules. No logic exists twice.
- [ ] The fast path writes its pairs into the KV cache. It also moves both counters and
  the rotary table by `len_b`.
- [ ] The fast path sets the padded outputs to exactly 0, after the `output` projection.
- [ ] Each overflow rule holds on the fast path too:
  - With no sliding window, the host assert `s ≤ c` is on, although no query reads the KV
    cache. With a sliding window, the host assert `c ≥ window` is on.
  - The counter assert is on in the forward, under `debug_assertions`.
  - A row that overflows gives NaN, and so does a row with a counter at 2²⁴ or more.

### Tests

Put these in `src/softmax_attention/tests.rs`. Outputs and caches agree within
`dtype_tol(1e-4)` (`VAL_TOL`). Gradients agree within `dtype_tol(1e-3)` (`GRAD_TOL`).
Compare with `max_rel_diff`.

- [ ] **Equality from an empty KV cache.** The fast path equals the general path in the
  outputs, in all six cache tensors, and in the gradients of the parameters and of the
  input. The loss weighs the outputs, `k_bhcd` and `v_bhcd` with fixed random weights. The
  cases are:
  1. `CausalSoftmaxAttention` with no sliding window, `s = 7`, with and without right
     padding.
  2. `CausalSoftmaxAttention` with `sliding_window = 4` and `s = 7`, so `s > window`, with
     and without right padding.
  3. `SoftmaxAttention` with right padding. The rows have the lengths 7, 3 and 0, so one
     row has `len_b = 0`.
- [ ] Two more cases pass the same test, so that each row of the table has a test:
  `CausalSoftmaxAttention` with `sliding_window = 4` and `s = 3`, and `SoftmaxAttention`
  with `pad = None`.
- [ ] Each case runs from the fresh cache, and also from a cache with an empty KV cache
  and an advanced rotary state. Make the second one from a warm cache: keep its rotary
  state, and take the KV cache and `kv_count_b` of a fresh cache.
- [ ] **Warm cache.** From a warm cache of `CausalSoftmaxAttention` with no sliding window,
  the outputs of the two paths differ by more than `dtype_tol(1e-4)`. The six cache tensors
  still agree within `dtype_tol(1e-4)`.
- [ ] **Padding.** The padded outputs and the gradients of the padded inputs are exactly 0.
  The softmax attention cases of `src/padding/tests.rs` do not change, because a row of
  that test starts from a warm cache.
- [ ] **Overflow with `read_kv_cache = false`.** With `c = 4` and no sliding window:
  - A forward with `s = 5` panics with the shape assert.
  - In a debug build, a forward with `s = 3` from a count of 2 panics with the counter
    assert. Gate this test with `#[cfg(debug_assertions)]`.
- [ ] **Counter limit with `read_kv_cache = false`.** A forward with `start_b` at 2²⁴ gives
  only NaN outputs, on each of the three kinds of block: causal, causal with a sliding
  window, and `SoftmaxAttention`. A forward with `kv_count_b` at 2²⁴ does the same on the
  causal block with a sliding window.
- [ ] **Default.** `SoftmaxAttentionOptions::default().read_kv_cache` is `true`.
- [ ] The block contracts still run with the default options, and they pass:
  `cargo test --lib block_contract -- --test-threads=1`.
- [ ] `cargo test --lib softmax_attention -- --test-threads=1` passes.
- [ ] Do a mutation run for each new test that did not fail first. Record each result
  under `## Comments`. Include these breaks: no mask for a padded `SoftmaxAttention`,
  `is_causal: true` with `s > window` and no mask, and no KV write on the fast path.
- [ ] The complete check passes: `./scripts/check.sh`.

### Close

- [ ] Update the module header of `src/softmax_attention/` and `README.md` with the cost of
  each path.
- [ ] Keep the version if ticket 11 is not pushed. If it is pushed, bump the minor version,
  because `SoftmaxAttentionOptions` gets a new public field.
- [ ] After the review, push the commit. Write its hash under `## Comments`, because
  ticket 13 pins it.

## Context

The order of the tickets of this effort is below. They all stay in
`.scratch/hnet-1stage-l/issues/` of burn-mamba, and each one changes one repo.

| Ticket | Repo | Blocked by |
|---|---|---|
| `07-reconcile-burn-stack-branches.md` | burn-stack | none |
| `08-burn-stack-grad-horizon-hook.md` | burn-stack | 07 |
| `09-mamba3-rope-trick-rename.md` | burn-mamba | none |
| `10-burn-mamba-pin-gates-and-padding-prep.md` | burn-mamba | 08, 09 |
| `11-softmax-attention-family-and-contracts.md` | burn-mamba | 10 |
| `12-softmax-attention-fast-path.md` (this ticket) | burn-mamba | 11 |
| `13-example-migrate-to-current-api.md` | burn-mamba-example | 12 |
| `14-example-enums-byte-tokenizer-and-sampler.md` | burn-mamba-example | 13 |
| `15-example-hnet-1stage-l-checkpoint.md` | burn-mamba-example | 14 |

What ticket 11 delivers:

- `CausalSoftmaxAttention` (forward and step, optional sliding window) and
  `SoftmaxAttention` (forward only), over one `SoftmaxAttentionCore`.
- One `SoftmaxAttentionCache` with six tensors: `k_bhcd`, `v_bhcd`, `kv_count_b`,
  `rope_blw2`, `inv_freq_bi` and `start_b`.
- `SoftmaxAttentionOptions` with no field. Each caller uses
  `SoftmaxAttentionOptions::default()`, so those calls stay unchanged.
- The general path, the overflow rules, the padding rules and their tests.

Facts and reasons from the design:

- **Who uses it.** Training that starts each window from a fresh cache. The parallel run of
  ticket 15 also uses it, so that a forward does not score 400 empty slots.
- **Why the causal rows need no padding mask.** The padding is on the right, and a real
  query reads only to its left. The outputs of the padded queries become 0 after the op.
- **Why `SoftmaxAttention` needs one.** With no causal mask, a real query would read the
  padded keys on its right. A row with `len_b = 0` then has no readable pair, and the
  no-readable-pair rule of ticket 11 applies.
- **Why `None` where possible.** On cubecl at inference, a call with no mask can use a flash
  kernel.
- **Why `s ≤ c` still holds.** The fast path writes its pairs, so an overflow makes the cache
  wrong for the next call.
- **Why the step tests the NaN of an overflow.** In a debug build, the counter assert stops
  an overflowing forward first. The step has no fast path, and ticket 11 already has that
  test.

## Burn autodiff rules

These rules come from `../burn-stack/docs/burn/autodiff-semantics.md`.

- **§6, "One op with mixed inputs".** A plain input is a constant. The plain state stays
  plain on this path too, so the table rows cause no strategy mismatch.
- **§7, "The graph and its memory".** The KV write runs on tracked `k` and `v`. So the cache
  keeps the graph of the window, as on the general path. A training loop that starts each
  window from a fresh cache drops it.
- **§5.2, "Backward and gradients", and §11 trap 11.** Burn permits one backward for each
  graph. Run the two paths as two separate graphs from the same leaves, and do one backward
  for each.
- **§11 trap 10.** Make each input leaf with `detach().require_grad()`.

## Burn config rules

These rules come from `../burn-stack/docs/burn/config-semantics.md`.

- **§1 rule 1, and §3.** `#[config(default = true)]` sets the default of `new()` only, and it
  adds `with_read_kv_cache`. It does not implement `Default`.
- **§1 rule 4, and §6 trap 3.** `#[derive(Config)]` implements `Clone`. So remove the derived
  `Clone` and `Default` of ticket 11, and keep `Debug`.
- **§4, "Serialization and backward compatibility".** No saved config holds these options, so
  the new field breaks no JSON.

## References

- `src/softmax_attention/`: the module header, the forward and the tests of ticket 11.
- `src/mamba2/scan_options.rs`: an options type that is a `Config` with a hand-written
  `Default`.
- `docs/adr/0014-a-shim-over-burn-defaults-to-burn.md` and
  `docs/adr/0015-the-cache-holds-every-state-that-advances.md`.
- `src/padding/tests.rs`: `param_grads` and `pad_mask`, for the gradient tests.
- Burn 0.22.1, `burn-backend/src/backend/ops/modules/attention.rs` in the cargo registry: the
  meaning of `is_causal` and of the mask.
- Seam in `docs/agents/testing.md`: "Mechanism against its direct form". The general path is
  the direct form.

## Comments

- Pushed on `hybrid` at `d2c7a06424c15d5e66f7d7e27a200f4ce555aba1`, at version
  `0.99.0`. Ticket 13 pins this commit.
- `cargo test --lib --features dev-f16 softmax_attention -- --test-threads=1`
  (26 passed) and `./scripts/check.sh` passed with zero warnings.
- Mutation results in `src/softmax_attention/core.rs` (each reverted cleanly and
  verified by diff checksum):
  - M1 (no mask for padded `SoftmaxAttention`): failed
    `the_fast_path_equals_the_general_path_from_an_empty_kv_cache` (diff 0.1699)
    and `the_fast_path_gives_exact_zeros_at_padding`.
  - M2 (`is_causal: true` with no mask for sliding window `s > window`): failed
    `the_fast_path_equals_the_general_path_from_an_empty_kv_cache` (diff 0.2414).
  - M3 (no KV write on the fast path): failed
    `the_fast_path_equals_the_general_path_from_an_empty_kv_cache` (`k_bhcd`
    diff 1.0) and `the_fast_path_cuts_the_attention_context_of_a_warm_cache`
    (`k_bhcd` diff 0.9782).
  - M4 (ignore `read_kv_cache`, always use general path): failed
    `the_fast_path_cuts_the_attention_context_of_a_warm_cache` (output diff 0).
  - M5 (no padded zeros on the fast path): failed
    `the_fast_path_equals_the_general_path_from_an_empty_kv_cache` (diff 1.0324)
    and `the_fast_path_gives_exact_zeros_at_padding`.
  - M6 (shape assert `s <= c` only on general path): failed
    `a_window_above_the_attention_capacity_panics_on_the_fast_path`.
  - M7 (debug counter assert only on general path): failed
    `a_forward_that_overflows_panics_on_the_fast_path_in_a_debug_build`.
  - M8 (no NaN poison on the fast path): failed
    `a_counter_at_the_limit_gives_nan_on_the_fast_path` (causal `start_b`).
  - M8b (no `kv_count_b` limit on the fast path): failed
    `a_counter_at_the_limit_gives_nan_on_the_fast_path` (sliding window
    `kv_count_b`).
  - M9 (`Default` gives `read_kv_cache = false`): failed
    `the_default_options_read_the_kv_cache`.
