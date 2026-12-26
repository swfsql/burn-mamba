//! # The softmax attention block without the causal mask
//!
//! [`SoftmaxAttention`] has no causal mask, no step and no sliding window. It
//! implements only `Block` of burn-stack. The type makes this choice, not a
//! flag (burn-stack ADR-0011).

use crate::softmax_attention::core::MaskKind;
use crate::softmax_attention::prelude::*;
use burn::prelude::*;
use burn_stack::modules::{Block, BlockConfig};
use burn_stack::utils::UntiedParam;

/// The config of a [`SoftmaxAttention`] block.
#[derive(Config, Debug)]
pub struct SoftmaxAttentionConfig {
    /// The settings that both softmax attention blocks share.
    pub attention: SoftmaxAttentionSettings,
}

impl SoftmaxAttentionConfig {
    /// The block of this config on `device`.
    ///
    /// # Panics
    /// If a field of [`SoftmaxAttentionSettings`] breaks its rule (see
    /// [`SoftmaxAttentionSettings::spec`]).
    pub fn init(&self, device: &Device) -> SoftmaxAttention {
        SoftmaxAttention { core: self.attention.init(device) }
    }
}

/// A softmax attention block without the causal mask, with the rotary
/// position embedding of Burn. Each query reads each real pair of the KV
/// cache and of the window. The module header of [`crate::softmax_attention`]
/// gives its math.
///
/// # The duties of the caller
///
/// The block reports an overflow with NaN outputs, not with a panic. So
/// outside a capture, the caller does these two checks:
///
/// - It bounds the sequence length to the attention capacity `c`, or it
///   compares `kv_count_b` with `c`. A row with `kv_count_b + len_b > c`
///   gives NaN in all its outputs. [`SoftmaxAttentionCache::kv_fill`]
///   saturates at `c`, so it does not show an overflow.
/// - It makes sure that the outputs are finite. A row also gives NaN when
///   `start_b` or `kv_count_b` reaches 2²⁴.
#[derive(Module, Debug)]
pub struct SoftmaxAttention {
    /// The projections and the spec.
    pub core: SoftmaxAttentionCore,
}

impl SoftmaxAttention {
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

    /// The forward over a window of `s` tokens. A missing cache starts from
    /// [`Self::fresh_cache`]. The call reads `c` and `L` from the shapes of the
    /// cache.
    ///
    /// `pad_bs` (`true` at padding, `None` is no padding) is right padding. A
    /// padded position is absent, and its output is 0. A query with no
    /// readable pair, for example in a row with no real token and an empty KV
    /// cache, gives 0.
    ///
    /// # Shapes
    /// - `x_bsd`: `[batch, s, d_model]`
    /// - `pad_bs`: `[batch, s]`
    /// - output: `[batch, s, d_model]`
    ///
    /// # Panics
    /// - If `s` is more than the rows `L` of the rotary table, or more than
    ///   `c`.
    /// - In a debug build, if a row writes more than `c` pairs in total.
    pub fn forward(
        &self,
        x_bsd: Tensor<3>,
        cache: Option<SoftmaxAttentionCache>,
        options: SoftmaxAttentionOptions,
        pad_bs: Option<Tensor<2, Bool>>,
    ) -> (Tensor<3>, SoftmaxAttentionCache) {
        let cache = cache.unwrap_or_else(|| self.fresh_cache(x_bsd.dims()[0], &x_bsd.device()));
        let kind = MaskKind { causal: false, sliding_window: None };
        self.core.forward(x_bsd, cache, options, pad_bs, kind, true)
    }
}

impl Block for SoftmaxAttention {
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
        SoftmaxAttention::fresh_cache(self, batch, device)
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

impl BlockConfig for SoftmaxAttentionConfig {
    type Block = SoftmaxAttention;
    fn d_model(&self) -> usize {
        self.attention.d_model
    }
    fn init_block(&self, device: &Device) -> SoftmaxAttention {
        self.init(device)
    }
    #[cfg(feature = "optim")]
    fn muon_projections(&self) -> Vec<burn_stack::optim::ProjSpec> {
        self.attention.muon_projections()
    }
}
