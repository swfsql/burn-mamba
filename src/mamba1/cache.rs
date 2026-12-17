//! # Mamba-1 Inference Caches
//!
//! [`Mamba1Cache`] is the state that one block carries between calls. The
//! caches of a layer stack are a `Vec<Mamba1Cache>`, with one cache for each
//! virtual layer.
//!
//! In *training* or *prefill*, [`Mamba1::forward`] processes the whole
//! sequence at once. In *decoding*, [`Mamba1::step`] processes one token per
//! call. Both modes carry the same two pieces of state:
//!
//! 1. **Convolution window** — the last `conv_kernel` pre-activation inputs to
//!    the depthwise Conv1d. With it, each step applies the causal filter
//!    without processing earlier tokens again.
//!
//! 2. **State** — the per-channel state matrix. It compresses the
//!    full past into a fixed size, for any number of tokens.
//!
//! [`Mamba1::fresh_cache`] builds the cache of a fresh sequence. Mirrors
//! [`crate::mamba2::cache`]. The Mamba-1 state has no head axis.

use crate::mamba1::prelude::*;
use burn_stack::modules::sanity as san;
use burn::prelude::*;

// ---------------------------------------------------------------------------
// Mamba1Cache  (cache for a single block)
// ---------------------------------------------------------------------------

/// The cache that a **single** Mamba-1 block carries between calls.
#[derive(Module, Debug)]
pub struct Mamba1Cache {
    /// **Convolution rolling window.**
    ///
    /// The last `conv_kernel` feature vectors that went into the depthwise
    /// Conv1d. Each step removes the oldest column and appends the projection
    /// of the new token on the right.
    ///
    /// Shape: `[batch, d_inner, conv_kernel]`
    pub conv_bik: Tensor<3>,

    /// **State.**
    ///
    /// The O(d_inner·state_rank) compressed summary of all earlier tokens. The
    /// selective-scan recurrence updates it at each token.
    ///
    /// Shape: `[batch, d_inner, state_rank]`
    pub ssm_bir: Tensor<3>,
}

impl Mamba1Cache {
    /// Run the [`NaN`/`Inf` guards](burn_stack::modules::misc::sanity) on every cached tensor.
    pub fn sanity(&self) {
        san(&self.conv_bik);
        san(&self.ssm_bir);
    }
}

impl Mamba1 {
    /// The cache of a fresh sequence, for `batch` rows. A `forward` or a
    /// `step` without a cache starts from it. The shapes come from the block
    /// spec ([`Mamba1::spec`]).
    ///
    /// Zeros are correct: a zero convolution window means "no previous tokens"
    /// (the causal zero padding), and a zero state is the standard initial
    /// condition `h₀ = 0`.
    ///
    /// # Panics
    /// If the shape of `a_log` or of `conv1d.weight` differs from the spec,
    /// for example on a stored tiled block.
    pub fn fresh_cache(&self, batch: usize, device: &Device) -> Mamba1Cache {
        self.check_a_log();
        self.check_conv1d();
        let spec = &self.spec;
        let (d_inner, state_rank, conv_kernel) = (spec.d_inner, spec.state_rank, spec.conv_kernel);
        let conv_bik = Tensor::zeros([batch, d_inner, conv_kernel], device);
        let ssm_bir = Tensor::zeros([batch, d_inner, state_rank], device);
        Mamba1Cache { conv_bik, ssm_bir }
    }
}
