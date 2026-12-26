//! # Softmax attention
//!
//! The softmax attention family (ADR-0013). It is not a Mamba family, and it
//! is not an arm of `MambaBlock`. Two blocks share one core, one cache and one
//! options type:
//!
//! - [`CausalSoftmaxAttention`](crate::softmax_attention::causal::CausalSoftmaxAttention) has the causal
//!   mask, a step and an optional sliding window. It implements `Block` and
//!   `CausalBlock` of burn-stack.
//! - [`SoftmaxAttention`](crate::softmax_attention::softmax_attention::SoftmaxAttention) has no causal
//!   mask, no step and no sliding window. It implements only `Block`.
//!
//! The defaults are those of Burn (ADR-0014): the settings follow
//! `MultiHeadAttentionConfig`, and the rotary position embedding is that of
//! `RotaryEncoding`. The family uses only portable tensor ops of Burn
//! (ADR-0001), and `module::attention` gives the scores.
//!
//! ## Symbols
//!
//! | Symbol | Meaning |
//! |---|---|
//! | `s` | the token count of the window of a call |
//! | `c` | the attention capacity: the slots of the KV cache |
//! | `w` | the rotary width. It never means the sliding window. |
//! | `window` | the size of the sliding window |
//! | `L` | the row count of the rotary table |
//! | `len_b` | the count of real tokens of each row |
//! | `n` | `kv_count_b` before the call |
//!
//! ## A call
//!
//! A call reads `c` and `L` from the shapes of its cache. The two defaults of
//! the settings serve only `fresh_cache`.
//!
//! 1. **Rotation.** Window token `t` uses row `t` of the rotary table. The
//!    block turns the first `w` dims of each head of `q` and `k`, in adjacent
//!    pairs, as `RotaryEncoding::apply` does. `v` does not turn. The block
//!    casts the table rows to the dtype of `q` and `k`.
//! 2. **Keys and values.** On the general path, the attention call reads the
//!    `c` slots of the incoming KV cache, followed by the `s` pairs of the
//!    window. On the fast path, it reads only the `s` pairs of the window (see
//!    "The two paths").
//! 3. **Mask.** On the general path, one bool mask of the full shape
//!    `[b, h, s, c + s]` holds the fill, the causal mask, the sliding window
//!    and the padding. On the fast path, the mask has the shape
//!    `[b, h, s, s]`, or the call has no mask. `true` means hidden. The mask
//!    is not a broadcast, because a broadcast mask hits the open cubecl bug
//!    #4778.
//!    - Slot `j` holds pair `p = n − 1 − ((n − 1 − j) mod c)`. It is empty
//!      when `p < 0`.
//!    - Window token `u` is pair `n + u`. With the causal mask, query `t` reads
//!      it only when `u ≤ t`.
//!    - With a sliding window, query `t` reads only the pairs above
//!      `n + t − window`. The current token is one of these `window` pairs.
//!    - A padded key is hidden from each query, and a padded query reads no
//!      pair.
//! 4. **No readable pair.** The docs of `module::attention` do not define a
//!    query with each pair hidden. So where `mask.all_dim(-1)` holds, the
//!    block un-hides the whole row of the mask before the op. After the op, it
//!    sets the output of that query to 0. So its gradient is exactly 0 on each
//!    backend. A call with no mask has a readable pair for each query.
//! 5. **Padding.** The block sets the padded outputs to 0 after the `output`
//!    projection. A zero before that projection is not sufficient, because
//!    `output_bias` adds a value.
//! 6. **KV write.** Pair `p` goes to slot `p mod c`, and no other pair moves.
//!    Slot `j` takes window token `t = len_b − 1 − ((n + len_b − 1 − j) mod c)`
//!    when `t ≥ 0`. If not, it keeps its pair. `mod` is the Euclidean modulo
//!    (`remainder_scalar` on an int tensor). The `%` of Rust truncates, and it
//!    gives wrong slots.
//! 7. **Shift.** `start_b` and `kv_count_b` each increase by `len_b`. The new
//!    table is a `gather` at `j + len_b` over the old table followed by `s`
//!    new rows, the positions `start_b + L` to `start_b + L + s − 1`.
//!
//! The step is the forward on one token, with the default options and no
//! padding. So one code path serves both.
//!
//! ## The two paths
//!
//! [`SoftmaxAttentionOptions::read_kv_cache`](crate::softmax_attention::core::SoftmaxAttentionOptions::read_kv_cache)
//! selects the path. The two paths differ only in the keys, the values, the
//! mask and `is_causal` of the attention call. They share each other step of
//! a call, and the overflow rules.
//!
//! - **General path** (`read_kv_cache = true`, the default). The keys are the
//!   `c` slots of the KV cache and the `s` pairs of the window. A call costs
//!   `s × (c + s)` scores. The mask has the full shape `[b, h, s, c + s]`,
//!   and `is_causal` is `false`.
//! - **Fast path** (`read_kv_cache = false`). The keys are only the `s` pairs
//!   of the window, so the call has no axis of size `c`. A call costs `s × s`
//!   scores. The arguments of the call are:
//!
//! | Block | Input | Mask | `is_causal` |
//! |---|---|---|---|
//! | `CausalSoftmaxAttention` | no sliding window, or `s ≤ window`, with any padding | `None` | `true` |
//! | `CausalSoftmaxAttention` | a sliding window with `s > window`, with any padding | `[b, h, s, s]`: the causal mask and the sliding window | `false` |
//! | `SoftmaxAttention` | no padding | `None` | `false` |
//! | `SoftmaxAttention` | padding | `[b, h, s, s]`: hides the padded keys | `false` |
//!
//! - The causal rows need no padding mask. The padding is on the right, and a
//!   real query reads only the pairs on its left. Step 5 sets the outputs of
//!   the padded queries to 0.
//! - Without the causal mask, a real query would read the padded keys on its
//!   right. So `SoftmaxAttention` needs a mask when the call has padding.
//! - On cubecl, a call with no mask can use a flash kernel.
//! - From an empty KV cache, the two paths agree in the outputs, in the cache
//!   and in the gradients. From a warm cache, the fast path cuts the attention
//!   context on purpose: no query reads a pair of an earlier call.
//! - The fast path writes its pairs into the KV cache. An overflow thus makes
//!   the KV cache wrong for the next call, and each overflow rule holds on
//!   the fast path too.
//!
//! ## Overflow
//!
//! A full KV cache has no correct result, and a NaN cannot pass as a correct
//! result. So an overflow gives NaN:
//!
//! - With no sliding window, a row with `n + len_b > c` gives NaN in all its
//!   outputs, its padded positions included. The other rows keep their
//!   values. A host assert `s ≤ c` is always on, also on the fast path. Under `debug_assertions`, the
//!   forward also asserts on the host that the largest `n + len_b` is at most
//!   `c`. The step has no such assert, because a captured step must not read
//!   back to the host.
//! - With a sliding window, a host assert `c ≥ window` on the shape of the
//!   cache is always on.
//! - In each block, a row gives NaN in all its outputs when `start_b` or
//!   `kv_count_b` is at least 2²⁴ after the call. f32 does not count past
//!   that value.
//!
//! The NaN of an overflow does not go through the `check-nan` guard.

pub mod cache;
pub mod causal;
pub mod core;
pub mod settings;
pub mod softmax_attention;

/// Public re-exports for softmax attention.
pub mod prelude {
    pub use super::cache::SoftmaxAttentionCache;
    pub use super::causal::{CausalSoftmaxAttention, CausalSoftmaxAttentionConfig};
    pub use super::core::{SoftmaxAttentionCore, SoftmaxAttentionOptions};
    pub use super::settings::{SoftmaxAttentionSettings, SoftmaxAttentionSpec};
    pub use super::softmax_attention::{SoftmaxAttention, SoftmaxAttentionConfig};
}

#[cfg(all(test, feature = "_dev-test"))]
mod tests;
