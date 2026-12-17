//! # Mamba-2 Inference Caches
//!
//! [`Mamba2Cache`] is the state that one block keeps between calls. The caches
//! of a layer stack are a `Vec<Mamba2Cache>`, with one cache for each virtual
//! layer.
//!
//! In *training* or *prefill*, the full sequence is available at once and
//! [`Mamba2::forward`] uses the chunked SSD algorithm. In *decoding*,
//! [`Mamba2::step`] processes one token per call with the pure recurrent form:
//!
//! ```text
//!   hₜ = Āₜ hₜ₋₁ + B̄ₜ xₜ        (state update)
//!   yₜ = Cₜᵀ hₜ + D xₜ            (output)
//! ```
//!
//! Each block keeps two pieces of state:
//!
//! 1. **Convolution cache** — the last `conv_kernel` inputs to the depthwise
//!    Conv1d. With it, each decoding step applies the causal filter without
//!    processing earlier tokens again.
//!
//! 2. **State** — the matrix `hₜ ∈ ℝ^{per_head_dim×state_rank}` per
//!    head. It compresses the full past into a fixed size, for any number of
//!    tokens. This is the memory advantage of SSMs over attention. The
//!    KV-cache of a Transformer grows linearly with the sequence length, but
//!    the state is always O(per_head_dim·state_rank).
//!
//! [`Mamba2::fresh_cache`] builds the cache of a fresh sequence.
//! [`Mamba2::cache_with_state`] builds it with a learnable initial state.

use crate::mamba2::prelude::*;
use burn_stack::modules::sanity as san;
use burn::module::Module;
use burn::prelude::*;

// ---------------------------------------------------------------------------
// Mamba2Cache  (cache for a single block)
// ---------------------------------------------------------------------------

/// The cache that a **single** Mamba-2 block carries between calls.
///
/// Each call to [`Mamba2::step`] or [`Mamba2::forward`] returns a new cache
/// with both tensors updated.
#[derive(Module, Debug)]
pub struct Mamba2Cache {
    /// **Convolution rolling window.**
    ///
    /// The last `conv_kernel` pre-activation feature vectors that went into
    /// the depthwise Conv1d. Each step removes the oldest column and appends
    /// the projection of the new token on the right.
    ///
    /// Shape: `[batch, conv_dim, conv_kernel]`
    ///   - `conv_dim  = d_inner + 2 · ngroups · state_rank`
    ///   - `conv_kernel` is typically 4
    pub conv_bvk: Tensor<3>,

    /// **State** `hₜ`.
    ///
    /// The O(per_head_dim·state_rank) compressed summary of all earlier
    /// tokens. Each decoding step applies `hₜ = Āₜ hₜ₋₁ + B̄ₜ xₜ`.
    ///
    /// The layout `[…, per_head_dim, state_rank]` is the transpose of the
    /// paper's `hₜ ∈ ℝ^{state_rank×per_head_dim}`. The content is the same.
    ///
    /// Shape: `[batch, nheads, per_head_dim, state_rank]`
    pub ssm_bhpr: Tensor<4>,
}

impl Mamba2Cache {
    /// Run the [`NaN`/`Inf` guards](burn_stack::modules::misc::sanity) on every cached tensor.
    pub fn sanity(&self) {
        san(&self.conv_bvk);
        san(&self.ssm_bhpr);
    }
}

impl Mamba2 {
    /// The cache of a fresh sequence, for `batch` rows. A `forward` or a
    /// `step` without a cache starts from it, and so does each segment of a
    /// packed call without an origin. The shapes come from the block spec
    /// ([`Mamba2::spec`]).
    ///
    /// Zeros are correct:
    /// - A zero convolution cache means "no previous tokens" (the causal zero
    ///   padding).
    /// - A zero state is the standard initial condition `h₀ = 0`.
    ///   [`Self::cache_with_state`] gives another `h₀`.
    ///
    /// # Panics
    /// If the shape of a parameter that it reads differs from the spec, for
    /// example on a stored tiled block.
    pub fn fresh_cache(&self, batch: usize, device: &Device) -> Mamba2Cache {
        let (conv_dim, conv_kernel) = self.read_conv1d();
        let conv_bvk = Tensor::zeros(Shape::new([batch, conv_dim, conv_kernel]), device);
        let ssm_bhpr = Tensor::zeros(
            Shape::new([batch, self.nheads(), self.per_head_dim(), self.spec.state_rank]),
            device,
        );
        Mamba2Cache { conv_bvk, ssm_bhpr }
    }

    /// The fresh cache of `batch` rows, with the state `state_hpr` in each row.
    /// It is the cache of a fresh sequence that starts from a learnable
    /// initial state `h₀`. The conv window is that of [`Self::fresh_cache`].
    ///
    /// `ssm_bhpr` is `state_hpr` broadcast over the rows. So the cache keeps
    /// the graph of `state_hpr`, and a gradient reaches it. The conv window
    /// goes on `state_hpr.device()`. That device reports the autodiff context
    /// of `state_hpr`, so the window takes that context
    /// (`../burn-stack/docs/burn/autodiff-semantics.md`, rule 1 and §2).
    ///
    /// # The recipe
    ///
    /// The block holds no initial state. The caller holds `h₀`, and gives it
    /// in a cache:
    ///
    /// 1. Hold `h₀` as a `Param<Tensor<3>>` of the module of the caller.
    /// 2. Build a cache with `cache_with_state(h0.val(), batch)`.
    /// 3. Give that cache as the `cache` of a call, for the start of each row.
    ///    Or give it as the `origin` of [`Self::forward_packed`], for the
    ///    start of each segment. Or give it as both.
    ///
    /// ```text
    /// let start = model.block.cache_with_state(model.h0.val(), batch);
    /// let (y, cache) = model.block.forward(x, Some(start), scan_options, None);
    /// ```
    ///
    /// The tensor decides whether `h₀` trains. A trainable tensor gets a
    /// gradient on every SSD path. A constant tensor gives a fixed start. No
    /// call adds `h₀` to a cache. So a cache that a call returns continues
    /// its sequence, in a `forward` and in a `step`.
    ///
    /// The rules of Burn for this tensor
    /// (`../burn-stack/docs/burn/autodiff-semantics.md`):
    ///
    /// - Hold `h₀` as a `Param<Tensor<3>>`, not as a plain `Tensor` field. A
    ///   plain field is a constant: no mapper, optimizer or record sees it
    ///   (§9.3, trap 4).
    /// - In training, build the cache from `h0.val()` in each step. Burn runs
    ///   one backward for each graph (rule 7, trap 11).
    /// - For a decode or an evaluation, use a plain device or `model.valid()`.
    ///   If not, each step depends on a trainable leaf, and the graph grows
    ///   with no limit (rule 6, trap 13).
    /// - A constant start is a plain tensor, or `x.without_autodiff()` (§10,
    ///   "A constant inside a tracked op"). A plain input of an op acts as a
    ///   constant (rule 2).
    /// - A trainable `h₀` has the checkpointing strategy of the block. If not,
    ///   the first op that mixes them panics (rule 2, trap 2). A `Param` of
    ///   the same model module gets the same `train`, `valid` and `fork` as
    ///   the block.
    ///
    /// # Shapes
    /// - `state_hpr` : `[nheads, per_head_dim, state_rank]`
    ///
    /// # Panics
    /// If `state_hpr` has another shape.
    pub fn cache_with_state(&self, state_hpr: Tensor<3>, batch: usize) -> Mamba2Cache {
        let [nheads, per_head_dim, state_rank] = [self.nheads(), self.per_head_dim(), self.spec.state_rank];
        assert_eq!(
            [nheads, per_head_dim, state_rank],
            state_hpr.dims(),
            "state_hpr must have the shape [nheads, per_head_dim, state_rank]"
        );
        let zero = self.fresh_cache(batch, &state_hpr.device());
        let ssm_bhpr = state_hpr
            .unsqueeze_dim::<4>(0)
            .expand([batch, nheads, per_head_dim, state_rank]);
        Mamba2Cache { ssm_bhpr, ..zero }
    }
}

#[cfg(all(test, feature = "_dev-test"))]
mod tests;
