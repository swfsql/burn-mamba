//! # The causal softmax attention block
//!
//! [`CausalSoftmaxAttention`] has the causal mask, a step and an optional
//! sliding window. It implements `Block` and `CausalBlock` of burn-stack.

use crate::softmax_attention::core::MaskKind;
use crate::softmax_attention::prelude::*;
use burn::prelude::*;
use burn_stack::modules::{Block, BlockConfig, CausalBlock};
use burn_stack::utils::UntiedParam;

/// The config of a [`CausalSoftmaxAttention`] block.
#[derive(Config, Debug)]
pub struct CausalSoftmaxAttentionConfig {
    /// The settings that both softmax attention blocks share.
    pub attention: SoftmaxAttentionSettings,
    /// The size of the sliding window: the count of pairs that a query reads
    /// at most, its own pair included. `None` is no sliding window. A set
    /// size is positive and at most `default_attention_capacity`.
    pub sliding_window: Option<usize>,
}

impl CausalSoftmaxAttentionConfig {
    /// The block of this config on `device`.
    ///
    /// # Panics
    /// If a field of [`SoftmaxAttentionSettings`] breaks its rule (see
    /// [`SoftmaxAttentionSettings::spec`]). If `sliding_window` is 0, or more
    /// than `default_attention_capacity`.
    pub fn init(&self, device: &Device) -> CausalSoftmaxAttention {
        if let Some(window) = self.sliding_window {
            assert!(window > 0, "`sliding_window` is 0. It must be positive.");
            let capacity = self.attention.default_attention_capacity;
            assert!(
                capacity >= window,
                "`default_attention_capacity` = {capacity} is less than `sliding_window` = {window}."
            );
        }
        CausalSoftmaxAttention { core: self.attention.init(device), sliding_window: self.sliding_window }
    }
}

/// A causal softmax attention block, with the rotary position embedding of
/// Burn and an optional sliding window. The module header of
/// [`crate::softmax_attention`] gives its math.
///
/// # The duties of the caller
///
/// The block reports an overflow with NaN outputs, not with a panic. So
/// outside a capture, the caller does these two checks:
///
/// - It bounds the sequence length to the attention capacity `c`, or it
///   compares `kv_count_b` with `c`. With no sliding window, a row with
///   `kv_count_b + len_b > c` gives NaN in all its outputs.
///   [`SoftmaxAttentionCache::kv_fill`] saturates at `c`, so it does not show
///   an overflow.
/// - It makes sure that the outputs are finite. A row also gives NaN when
///   `start_b` or `kv_count_b` reaches 2²⁴, with or without a sliding window.
#[derive(Module, Debug)]
pub struct CausalSoftmaxAttention {
    /// The projections and the spec.
    pub core: SoftmaxAttentionCore,
    /// The size of the sliding window. `None` is no sliding window.
    #[module(skip)]
    pub sliding_window: Option<usize>,
}

impl CausalSoftmaxAttention {
    /// The cache of a fresh sequence, for `batch` rows, with the default
    /// sizes of the settings (see [`SoftmaxAttentionCore::fresh_cache`]).
    pub fn fresh_cache(&self, batch: usize, device: &Device) -> SoftmaxAttentionCache {
        self.core.fresh_cache(batch, device)
    }

    /// The cache of a fresh sequence, for `batch` rows, with the attention
    /// capacity `capacity` (see
    /// [`SoftmaxAttentionCore::fresh_cache_with_capacity`]).
    pub fn fresh_cache_with_capacity(&self, batch: usize, capacity: usize, device: &Device) -> SoftmaxAttentionCache {
        self.core.fresh_cache_with_capacity(batch, capacity, device)
    }

    fn mask_kind(&self) -> MaskKind {
        MaskKind { causal: true, sliding_window: self.sliding_window }
    }

    /// The forward over a window of `s` tokens. A missing cache starts from
    /// [`Self::fresh_cache`]. The call reads `c` and `L` from the shapes of the
    /// cache.
    ///
    /// `pad_bs` (`true` at padding, `None` is no padding) is right padding. A
    /// padded position is absent, and its output is 0.
    ///
    /// # Shapes
    /// - `x_bsd`: `[batch, s, d_model]`
    /// - `pad_bs`: `[batch, s]`
    /// - output: `[batch, s, d_model]`
    ///
    /// # Panics
    /// - If `s` is more than the rows `L` of the rotary table.
    /// - With no sliding window: if `s` is more than `c`. In a debug build,
    ///   also if a row writes more than `c` pairs in total.
    /// - With a sliding window: if `c` is less than the sliding window.
    pub fn forward(
        &self,
        x_bsd: Tensor<3>,
        cache: Option<SoftmaxAttentionCache>,
        options: SoftmaxAttentionOptions,
        pad_bs: Option<Tensor<2, Bool>>,
    ) -> (Tensor<3>, SoftmaxAttentionCache) {
        let cache = cache.unwrap_or_else(|| self.fresh_cache(x_bsd.dims()[0], &x_bsd.device()));
        self.core.forward(x_bsd, cache, options, pad_bs, self.mask_kind(), true)
    }

    /// The step: the forward on one token, with the default options and no
    /// padding. It has no host assert on the counter, because a captured step
    /// must not read back to the host. A missing cache starts from
    /// [`Self::fresh_cache`].
    ///
    /// # Shapes
    /// - `x_bd`: `[batch, d_model]`
    /// - output: `[batch, d_model]`
    pub fn step(&self, x_bd: Tensor<2>, cache: Option<SoftmaxAttentionCache>) -> (Tensor<2>, SoftmaxAttentionCache) {
        let cache = cache.unwrap_or_else(|| self.fresh_cache(x_bd.dims()[0], &x_bd.device()));
        let options = SoftmaxAttentionOptions::default();
        let (y_b1d, cache) = self.core.forward(x_bd.unsqueeze_dim(1), cache, options, None, self.mask_kind(), false);
        (y_b1d.squeeze_dim(1), cache)
    }
}

impl Block for CausalSoftmaxAttention {
    type Cache = SoftmaxAttentionCache;
    type Options = SoftmaxAttentionOptions;

    fn block_forward(
        &self,
        x: Tensor<3>,
        cache: SoftmaxAttentionCache,
        options: SoftmaxAttentionOptions,
        pad: Option<Tensor<2, Bool>>,
    ) -> (Tensor<3>, SoftmaxAttentionCache) {
        self.forward(x, Some(cache), options, pad)
    }
    fn fresh_cache(&self, batch: usize, device: &Device) -> SoftmaxAttentionCache {
        CausalSoftmaxAttention::fresh_cache(self, batch, device)
    }
    /// No parameter is untied.
    fn untied_params(&self) -> Vec<UntiedParam> {
        Vec::new()
    }
    /// A cut of a gradient horizon at this block is not supported.
    fn takes_grad_horizon(&self) -> bool {
        false
    }
}

/// The block takes no packed rows: the defaults of `block_forward_packed` and
/// `reset_align`.
impl CausalBlock for CausalSoftmaxAttention {
    fn block_step(&self, x: Tensor<2>, cache: SoftmaxAttentionCache) -> (Tensor<2>, SoftmaxAttentionCache) {
        self.step(x, Some(cache))
    }
}

impl BlockConfig for CausalSoftmaxAttentionConfig {
    type Block = CausalSoftmaxAttention;
    fn d_model(&self) -> usize {
        self.attention.d_model
    }
    fn init_block(&self, device: &Device) -> CausalSoftmaxAttention {
        self.init(device)
    }
    #[cfg(feature = "optim")]
    fn muon_projections(&self) -> Vec<burn_stack::optim::ProjSpec> {
        self.attention.muon_projections()
    }
}
