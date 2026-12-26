//! # The settings and the spec of softmax attention
//!
//! [`SoftmaxAttentionSettings`] is the config part that both blocks share. Its
//! fields follow Burn's `MultiHeadAttentionConfig`, with no dropout (ADR-0014).
//! [`SoftmaxAttentionSettings::spec`] checks each rule of the fields and gives
//! a [`SoftmaxAttentionSpec`]. The core keeps that spec, and it reads each
//! size from it (ADR-0012).

use crate::softmax_attention::prelude::*;
use burn::nn::{Initializer, LinearConfig};
use burn::prelude::*;

/// The settings that both softmax attention blocks share.
///
/// The fields follow Burn's `MultiHeadAttentionConfig`, with no dropout. The
/// interface of `module::attention` has no `min_float` and no `quiet_softmax`,
/// so these settings do not have them.
#[derive(Config, Debug)]
pub struct SoftmaxAttentionSettings {
    /// The width of the input and of the output.
    pub d_model: usize,
    /// The count of heads. It divides `d_model`, and the head dim is
    /// `d_model / n_heads`.
    pub n_heads: usize,
    /// Whether the `query` projection has a bias.
    #[config(default = true)]
    pub query_bias: bool,
    /// Whether the `key` projection has a bias.
    #[config(default = true)]
    pub key_bias: bool,
    /// Whether the `value` projection has a bias.
    #[config(default = true)]
    pub value_bias: bool,
    /// Whether the `output` projection has a bias.
    #[config(default = true)]
    pub output_bias: bool,
    /// The initializer of the four projections. The default is that of Burn's
    /// `MultiHeadAttentionConfig`: KaimingUniform with a gain of `1/√3` and
    /// `fan_out_only: false`.
    #[config(default = "Initializer::KaimingUniform{gain: 1.0 / 3.0_f64.sqrt(), fan_out_only: false}")]
    pub initializer: Initializer,
    /// The scale of the scores. `None` gives `1/√head_dim`. A set scale
    /// forces the fallback of `module::attention` on cubecl.
    pub scale: Option<f64>,
    /// The soft cap of the scores: `softcap · tanh(scores / softcap)`. A set
    /// value is positive.
    pub softcap: Option<f64>,
    /// The rotary width `w`: the count of dims of each head of `q` and `k`
    /// that the rotary position embedding turns. `None` gives the whole head
    /// dim. A set width is even, positive and at most the head dim.
    pub rotary_width: Option<usize>,
    /// The base of the rotary frequencies (the `theta` of Burn's
    /// `RotaryEncodingConfig`). It is positive.
    #[config(default = 10000.0)]
    pub rotary_theta: f32,
    /// The row count `L` of the rotary table in a fresh cache. A call reads
    /// at most `L` tokens.
    pub default_max_window: usize,
    /// The attention capacity `c` of the KV cache in a fresh cache.
    pub default_attention_capacity: usize,
}

/// The sizes and the settings of one softmax attention core, apart from its
/// parameters. [`SoftmaxAttentionSettings::spec`] computes it.
#[derive(Debug, Clone, PartialEq)]
pub struct SoftmaxAttentionSpec {
    /// The width of the input and of the output.
    pub d_model: usize,
    /// The count of heads.
    pub n_heads: usize,
    /// The rotary width `w`, with `None` of the settings replaced by the head
    /// dim.
    pub rotary_width: usize,
    /// The base of the rotary frequencies.
    pub rotary_theta: f32,
    /// The scale of the scores. `None` gives `1/√head_dim`.
    pub scale: Option<f64>,
    /// The soft cap of the scores.
    pub softcap: Option<f64>,
    /// The row count `L` of the rotary table in a fresh cache.
    pub default_max_window: usize,
    /// The attention capacity `c` of the KV cache in a fresh cache.
    pub default_attention_capacity: usize,
}

impl SoftmaxAttentionSpec {
    /// The head dim: `d_model / n_heads`.
    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }
}

impl SoftmaxAttentionSettings {
    /// The spec of these settings. It checks each rule of the fields.
    ///
    /// # Panics
    /// If a field breaks its rule. The message names the field:
    /// - `n_heads` is 0, or it does not divide `d_model`,
    /// - `rotary_width` is odd, 0 or more than the head dim,
    /// - `rotary_theta` is not positive,
    /// - `softcap` is set and not positive.
    pub fn spec(&self) -> SoftmaxAttentionSpec {
        let (d_model, n_heads) = (self.d_model, self.n_heads);
        assert!(n_heads > 0, "`n_heads` is 0. It must be positive.");
        assert!(
            d_model.is_multiple_of(n_heads),
            "`n_heads` = {n_heads} does not divide `d_model` = {d_model}."
        );
        let head_dim = d_model / n_heads;
        let rotary_width = self.rotary_width.unwrap_or(head_dim);
        assert!(
            rotary_width > 0 && rotary_width.is_multiple_of(2) && rotary_width <= head_dim,
            "`rotary_width` = {rotary_width} must be even, positive and at most the head dim {head_dim}."
        );
        assert!(
            self.rotary_theta > 0.0,
            "`rotary_theta` = {} must be positive.",
            self.rotary_theta
        );
        if let Some(softcap) = self.softcap {
            assert!(softcap > 0.0, "`softcap` = {softcap} must be positive.");
        }
        SoftmaxAttentionSpec {
            d_model,
            n_heads,
            rotary_width,
            rotary_theta: self.rotary_theta,
            scale: self.scale,
            softcap: self.softcap,
            default_max_window: self.default_max_window,
            default_attention_capacity: self.default_attention_capacity,
        }
    }

    /// The core of these settings on `device`: the four projections
    /// `d_model → d_model`, with the biases and the initializer of the
    /// settings. It runs the full check of the spec at its end.
    ///
    /// # Panics
    /// If a field breaks its rule (see [`Self::spec`]).
    pub fn init(&self, device: &Device) -> SoftmaxAttentionCore {
        let spec = self.spec();
        let linear = LinearConfig::new(self.d_model, self.d_model).with_initializer(self.initializer.clone());
        let core = SoftmaxAttentionCore {
            query: linear.clone().with_bias(self.query_bias).init(device),
            key: linear.clone().with_bias(self.key_bias).init(device),
            value: linear.clone().with_bias(self.value_bias).init(device),
            output: linear.with_bias(self.output_bias).init(device),
            spec,
        };
        core.check_spec();
        core
    }

    /// The Muon specs of a softmax attention block: the weights of
    /// `core.query`, `core.key`, `core.value` and `core.output`. Each one is a
    /// separate `Linear`, so each spec has one sub-projection.
    #[cfg(feature = "optim")]
    pub fn muon_projections(&self) -> Vec<burn_stack::optim::ProjSpec> {
        use burn_stack::optim::ProjSpec;
        ["core.query.weight", "core.key.weight", "core.value.weight", "core.output.weight"]
            .into_iter()
            .map(|path| ProjSpec::block_whole(path, self.d_model))
            .collect()
    }
}
