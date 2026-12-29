//! # The core of softmax attention
//!
//! [`SoftmaxAttentionCore`] holds the four projections and the spec, and its
//! methods hold all the logic that the two blocks share. The module header of
//! [`crate::softmax_attention`] gives the math of a call.

use crate::padding::fill_padded;
use crate::softmax_attention::cache::{positions, rotary_rows};
use crate::softmax_attention::prelude::*;
use crate::spec_check::check_shape;
use burn::module::Param;
use burn::nn::Linear;
use burn::prelude::*;
use burn::tensor::FloatDType;
use burn::tensor::einsum;
use burn::tensor::module::attention;
use burn::tensor::ops::AttentionModuleOptions;

/// 2²⁴. Above this value, f32 does not hold each integer exactly. A call gives
/// NaN when `start_b` or `kv_count_b` reaches it.
const COUNTER_LIMIT: f32 = 16_777_216.0;

/// The options of a softmax attention call. The default is the general path,
/// which reads the KV cache. The module header of [`crate::softmax_attention`]
/// gives the two paths.
#[derive(Config, Debug)]
pub struct SoftmaxAttentionOptions {
    /// Whether the attention call reads the KV cache.
    ///
    /// - `true` (the default) selects the general path. Each query reads the
    ///   `c` slots of the KV cache and the `s` pairs of the window. A call
    ///   costs `s × (c + s)` scores.
    /// - `false` selects the fast path. Each query reads only the `s` pairs of
    ///   the window. A call costs `s × s` scores.
    ///
    /// From an empty KV cache, the two paths agree in the outputs, in the
    /// cache and in the gradients. The rotary state can be at any position.
    /// From a warm cache, the fast path cuts the attention context on
    /// purpose: no query reads a pair of an earlier call.
    ///
    /// The fast path still writes its pairs into the KV cache. It moves both
    /// counters and the rotary table by `len_b`, and each overflow rule holds.
    #[config(default = true)]
    pub read_kv_cache: bool,
}

/// `Self::new()`, the general path. A derived `Default` would give `false`
/// to `read_kv_cache`, and so select the fast path.
impl Default for SoftmaxAttentionOptions {
    fn default() -> Self {
        Self::new()
    }
}

/// The part that both softmax attention blocks share: the four projections
/// `query`, `key`, `value` and `output`, each `d_model → d_model`, and the
/// spec.
///
/// The core has no plain `Tensor` field. `Module::map` does not visit such a
/// field, and `Module::train` gives it the `Disabled` checkpointing strategy
/// (`../burn-stack/docs/burn/autodiff-semantics.md`, §9.3). The cache holds
/// the rotary state (ADR-0015).
#[derive(Module, Debug)]
pub struct SoftmaxAttentionCore {
    /// The query projection: `d_model → d_model`.
    pub query: Linear,
    /// The key projection: `d_model → d_model`.
    pub key: Linear,
    /// The value projection: `d_model → d_model`.
    pub value: Linear,
    /// The output projection: `d_model → d_model`.
    pub output: Linear,
    /// The spec: the sizes and the settings of this core, apart from its
    /// parameters ([`SoftmaxAttentionSettings::spec`]). The `skip` attribute
    /// of the `Module` derive removes it from the record.
    #[module(skip)]
    pub spec: SoftmaxAttentionSpec,
}

/// The mask choices of one block, apart from the input.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MaskKind {
    /// The causal mask: query `t` reads no later pair.
    pub causal: bool,
    /// The size of the sliding window. `None` is no sliding window.
    pub sliding_window: Option<usize>,
}

impl SoftmaxAttentionCore {
    /// The full check of the spec. It compares `d_model` with each axis of
    /// each weight of the four projections, and with each bias. It reads
    /// `Param::lazy_shape`, so it draws no lazy parameter.
    ///
    /// `init` runs it at its end, and each call runs it at its start.
    ///
    /// # Panics
    /// If a shape differs from the spec.
    pub fn check_spec(&self) {
        let d_model = self.spec.d_model;
        let check = |name: &str, linear: &Linear| {
            let facts = [(0, "d_model", d_model), (1, "d_model", d_model)];
            check_shape(&format!("{name}.weight"), &linear.weight.lazy_shape(), &facts);
            if let Some(bias) = &linear.bias {
                check_bias(&format!("{name}.bias"), bias, d_model);
            }
        };
        check("query", &self.query);
        check("key", &self.key);
        check("value", &self.value);
        check("output", &self.output);
    }

    /// The forward of a block with the mask `kind`. `block_step` calls it on
    /// one token with `check_counter = false`.
    ///
    /// `check_counter` enables the host assert of the counter of a call with
    /// no sliding window, under `debug_assertions`. A captured step must not
    /// read back to the host, so the step disables it.
    ///
    /// # Shapes
    /// - `x_bsd`: `[batch, s, d_model]`
    /// - `pad_bs`: `[batch, s]`, `true` at padding (right padding)
    /// - output: `[batch, s, d_model]`
    ///
    /// In the names, `K` is the count of keys of the attention call (`c + s`
    /// on the general path, `s` on the fast path). `L` is `l + s` (the rows of
    /// the table before its shift).
    #[allow(non_snake_case)]
    pub(crate) fn forward(
        &self,
        x_bsd: Tensor<3>,
        cache: SoftmaxAttentionCache,
        options: SoftmaxAttentionOptions,
        pad_bs: Option<Tensor<2, Bool>>,
        kind: MaskKind,
        check_counter: bool,
    ) -> (Tensor<3>, SoftmaxAttentionCache) {
        let SoftmaxAttentionOptions { read_kv_cache } = options;
        self.check_spec();
        let spec = &self.spec;
        let [batch, s, d_model] = x_bsd.dims();
        let (h, head_dim, w) = (spec.n_heads, spec.head_dim(), spec.rotary_width);
        assert_eq!(d_model, spec.d_model, "the input has the width {d_model}, and the spec gives `d_model` = {}.", spec.d_model);
        assert!(s > 0, "a softmax attention call needs at least one token");
        let [cache_batch, cache_h, c, cache_head_dim] = cache.k_bhcd.dims();
        let [_, l, cache_w, _] = cache.rope_blw2.dims();
        assert_eq!(
            [cache_batch, cache_h, cache_head_dim, cache_w],
            [batch, h, head_dim, w],
            "the cache has [batch, n_heads, head_dim, w] = {:?}, and the call needs {:?}.",
            [cache_batch, cache_h, cache_head_dim, cache_w],
            [batch, h, head_dim, w],
        );
        assert!(s <= l, "the window of the call has {s} tokens, more than the {l} rows of the rotary table.");
        match kind.sliding_window {
            None => assert!(
                s <= c,
                "the window of the call has {s} tokens, more than the attention capacity {c} of the KV cache."
            ),
            Some(window) => assert!(
                c >= window,
                "the KV cache has the attention capacity {c}, less than the sliding window {window}."
            ),
        }
        cache.sanity();

        // The plain state, f32 and with no autodiff.
        let plain = x_bsd.device().without_autodiff();
        let f32_plain = |t: Tensor<1>| t.without_autodiff().cast(FloatDType::F32);
        let kv_count_b = f32_plain(cache.kv_count_b);
        let start_b = f32_plain(cache.start_b);
        let rope_blw2 = cache.rope_blw2.without_autodiff().cast(FloatDType::F32);
        let inv_freq_bi = cache.inv_freq_bi.without_autodiff().cast(FloatDType::F32);
        let len_b = match &pad_bs {
            None => Tensor::<1>::full([batch], s as f32, (&plain, burn::tensor::DType::F32)),
            Some(pad_bs) => {
                assert_eq!(pad_bs.dims(), [batch, s], "the padding mask must have the shape [batch, s]");
                let padded_b = pad_bs.clone().cast(FloatDType::F32).without_autodiff().sum_dim(1).squeeze_dim::<1>(1);
                padded_b.neg().add_scalar(s as f32)
            }
        };
        let new_count_b = kv_count_b.clone() + len_b.clone();
        let new_start_b = start_b.clone() + len_b.clone();

        #[cfg(debug_assertions)]
        if check_counter && kind.sliding_window.is_none() {
            let largest = new_count_b.clone().max().into_scalar::<f32>();
            assert!(
                largest <= c as f32,
                "a row writes up to {largest} pairs, more than the attention capacity {c} of the KV cache."
            );
        }
        #[cfg(not(debug_assertions))]
        let _ = check_counter;

        // The rows that give NaN.
        let limit_b = new_start_b
            .clone()
            .greater_equal_elem(COUNTER_LIMIT)
            .bool_or(new_count_b.clone().greater_equal_elem(COUNTER_LIMIT));
        let poison_b = match kind.sliding_window {
            None => limit_b.bool_or(new_count_b.clone().greater_elem(c as f32)),
            Some(_) => limit_b,
        };

        // The projections, as `[batch, h, s, head_dim]`.
        let heads = |t_bsd: Tensor<3>| -> Tensor<4> {
            let t_bshd: Tensor<4> = t_bsd.reshape([batch, s, h, head_dim]);
            einsum!("bshd->bhsd", t_bshd)
        };
        let q_bhsd = heads(self.query.forward(x_bsd.clone()));
        let k_bhsd = heads(self.key.forward(x_bsd.clone()));
        let v_bhsd = heads(self.value.forward(x_bsd));

        // Window token `t` uses table row `t`.
        let rows_bsw2 = rope_blw2.clone().narrow(1, 0, s).cast(q_bhsd.dtype());
        let q_bhsd = rotate(q_bhsd, rows_bsw2.clone());
        let k_bhsd = rotate(k_bhsd, rows_bsw2);

        // The keys and the values of the attention call. `K` is their count:
        // `c + s` on the general path, `s` on the fast path.
        let (keys_bhKd, values_bhKd) = match read_kv_cache {
            true => (
                Tensor::cat(vec![cache.k_bhcd.clone(), k_bhsd.clone()], 2),
                Tensor::cat(vec![cache.v_bhcd.clone(), v_bhsd.clone()], 2),
            ),
            false => (k_bhsd.clone(), v_bhsd.clone()),
        };
        let keys = keys_bhKd.dims()[2];

        // The mask, `true` where a query does not read a pair. `none_bs1` is
        // `true` where a query has no readable pair.
        let n_b = kv_count_b.int();
        let len_int_b = len_b.clone().int();
        let (mask, is_causal) = match unmasked_call(read_kv_cache, kind, s, pad_bs.is_some()) {
            Some(is_causal) => (None, is_causal),
            None => {
                let slots = read_kv_cache.then_some(c);
                let hidden_bsK = hidden_pairs(n_b.clone(), len_int_b.clone(), s, slots, kind, &plain);
                let none_bs1 = hidden_bsK.clone().all_dim(2);
                let hidden_bsK = hidden_bsK.bool_and(none_bs1.clone().bool_not().expand([batch, s, keys]));
                let hidden_bhsK = hidden_bsK.unsqueeze_dim::<4>(1).repeat_dim(1, h);
                (Some((hidden_bhsK, none_bs1)), false)
            }
        };
        let (hidden_bhsK, none_bs1) = mask.unzip();

        let options = AttentionModuleOptions { scale: spec.scale, softcap: spec.softcap, is_causal };
        let context_bhsd = attention(q_bhsd, keys_bhKd, values_bhKd, hidden_bhsK, None, options);
        let context_bhsd = match none_bs1 {
            Some(none_bs1) => context_bhsd.mask_fill(none_bs1.unsqueeze_dim::<4>(1).expand([batch, h, s, head_dim]), 0.0),
            None => context_bhsd,
        };
        let context_bshd: Tensor<4> = einsum!("bhsd->bshd", context_bhsd);
        let context_bsd = context_bshd.reshape([batch, s, d_model]);
        let y_bsd = self.output.forward(context_bsd);
        let y_bsd = match &pad_bs {
            Some(pad_bs) => fill_padded(y_bsd, pad_bs, 0.0),
            None => y_bsd,
        };
        let y_bsd = y_bsd.mask_fill(poison_b.reshape([batch, 1, 1]).expand([batch, s, d_model]), f32::NAN);

        // The KV write: slot `j` takes window token
        // `t = len_b − 1 − ((n + len_b − 1 − j) mod c)` when `t ≥ 0`.
        let j_bc = Tensor::<1, Int>::arange(0..c as i64, &plain).unsqueeze_dim::<2>(0).expand([batch, c]);
        let last_bc = (n_b + len_int_b.clone()).sub_scalar(1).unsqueeze_dim::<2>(1).expand([batch, c]);
        let t_bc = (len_int_b.clone().sub_scalar(1).unsqueeze_dim::<2>(1).expand([batch, c]))
            - (last_bc - j_bc).remainder_scalar(c as i64);
        let write_bc = t_bc.clone().greater_equal_elem(0);
        let index_bhcd = t_bc.clamp(0, s as i64 - 1).reshape([batch, 1, c, 1]).expand([batch, h, c, head_dim]);
        let write_bhcd = write_bc.reshape([batch, 1, c, 1]).expand([batch, h, c, head_dim]);
        let k_bhcd = cache.k_bhcd.mask_where(write_bhcd.clone(), k_bhsd.gather(2, index_bhcd.clone()));
        let v_bhcd = cache.v_bhcd.mask_where(write_bhcd, v_bhsd.gather(2, index_bhcd));

        // The shift of the rotary table by `len_b` rows. The new rows are the
        // positions `start_b + L .. start_b + L + s`.
        let new_positions_bs = start_b.unsqueeze_dim::<2>(1).expand([batch, s])
            + positions(l, l + s, &plain).unsqueeze_dim::<2>(0).expand([batch, s]);
        let new_rows_bsw2 = rotary_rows(new_positions_bs, inv_freq_bi.clone());
        let extended_bLw2 = Tensor::cat(vec![rope_blw2, new_rows_bsw2], 1);
        let shift_bl = Tensor::<1, Int>::arange(0..l as i64, &plain).unsqueeze_dim::<2>(0).expand([batch, l])
            + len_int_b.unsqueeze_dim::<2>(1).expand([batch, l]);
        let shift_blw2 = shift_bl.reshape([batch, l, 1, 1]).expand([batch, l, w, 2]);
        let rope_blw2 = extended_bLw2.gather(1, shift_blw2);

        let cache = SoftmaxAttentionCache {
            k_bhcd,
            v_bhcd,
            kv_count_b: new_count_b,
            rope_blw2,
            inv_freq_bi,
            start_b: new_start_b,
        };
        (y_bsd, cache)
    }
}

/// Check the shape of the bias `bias` against `d_model`, with `lazy_shape`.
fn check_bias(name: &str, bias: &Param<Tensor<1>>, d_model: usize) {
    check_shape(name, &bias.lazy_shape(), &[(0, "d_model", d_model)]);
}

/// `x_bhsd` with its first `w` dims of each head turned by the table rows
/// `rows_bsw2`, in adjacent pairs, as Burn's `RotaryEncoding::apply` does.
/// The other dims stay.
///
/// Pair `(x₀, x₁)` with `[cos, sin]` gives `(x₀·cos + (−x₁)·sin, x₁·cos +
/// x₀·sin)`. These are the products and the sum of Burn, in the same order.
fn rotate(x_bhsd: Tensor<4>, rows_bsw2: Tensor<4>) -> Tensor<4> {
    let [batch, h, s, head_dim] = x_bhsd.dims();
    let [_, _, w, _] = rows_bsw2.dims();
    let table = |k: usize| {
        rows_bsw2
            .clone()
            .narrow(3, k, 1)
            .reshape([batch, 1, s, w])
            .expand([batch, h, s, w])
    };
    let (cos_bhsw, sin_bhsw) = (table(0), table(1));
    let turned_bhsw = x_bhsd.clone().narrow(3, 0, w);
    let pairs = turned_bhsw.clone().reshape([batch, h, s, w / 2, 2]);
    let swapped_bhsw = Tensor::cat(vec![pairs.clone().narrow(4, 1, 1).neg(), pairs.narrow(4, 0, 1)], 4)
        .reshape([batch, h, s, w]);
    let turned_bhsw = turned_bhsw * cos_bhsw + swapped_bhsw * sin_bhsw;
    match w == head_dim {
        true => turned_bhsw,
        false => Tensor::cat(vec![turned_bhsw, x_bhsd.narrow(3, w, head_dim - w)], 3),
    }
}

/// The arguments of an attention call with no mask, or `None` when the call
/// needs a mask. `Some(is_causal)` gives the `is_causal` of that call.
///
/// The general path always needs a mask. On the fast path, a call needs no
/// mask in these cases:
///
/// - With the causal mask and with no sliding window, or with `s ≤ window`:
///   `Some(true)`. Query `t` then reads each pair up to `t`, which
///   `is_causal` gives. The padding is on the right, so a real query reads no
///   padded key. Each query reads its own pair, so the rule of no readable
///   pair does not apply.
/// - Without the causal mask and with no padding: `Some(false)`. Each query
///   reads each pair of the window.
///
/// `padded` is `true` when the call has a padding mask.
fn unmasked_call(read_kv_cache: bool, kind: MaskKind, s: usize, padded: bool) -> Option<bool> {
    if read_kv_cache {
        return None;
    }
    match kind {
        MaskKind { causal: true, sliding_window: None } => Some(true),
        MaskKind { causal: true, sliding_window: Some(window) } if s <= window => Some(true),
        MaskKind { causal: false, sliding_window: None } if !padded => Some(false),
        _ => None,
    }
}

/// The mask of a call before the rule of no readable pair: `[batch, s, K]`,
/// `true` where query `t` does not read key `k`. With `slots = Some(c)`, the
/// keys are the `c` slots of the KV cache, then the `s` pairs of the window,
/// and `K` is `c + s`. With `slots = None`, the keys are only the `s` pairs of
/// the window, and `K` is `s`.
///
/// - Slot `j` holds pair `p = n − 1 − ((n − 1 − j) mod c)`. It is empty when
///   `p < 0`.
/// - Window token `u` is pair `n + u`. It is padding when `u ≥ len_b`.
/// - With the causal mask, query `t` reads only the pairs up to `n + t`.
/// - With a sliding window, query `t` reads only the pairs above
///   `n + t − window`.
/// - A padded query reads no pair.
#[allow(non_snake_case)]
fn hidden_pairs(
    n_b: Tensor<1, Int>,
    len_b: Tensor<1, Int>,
    s: usize,
    slots: Option<usize>,
    kind: MaskKind,
    plain: &Device,
) -> Tensor<3, Bool> {
    let [batch] = n_b.dims();
    let n_b1 = n_b.unsqueeze_dim::<2>(1);
    let len_b1 = len_b.unsqueeze_dim::<2>(1);
    let u_bs = Tensor::<1, Int>::arange(0..s as i64, plain).unsqueeze_dim::<2>(0).expand([batch, s]);
    let window_pair_bs = n_b1.clone().expand([batch, s]) + u_bs.clone();
    let real_token_bs = u_bs.lower(len_b1.expand([batch, s]));

    let (key_pair_bK, real_key_bK) = match slots {
        Some(c) => {
            let j_bc = Tensor::<1, Int>::arange(0..c as i64, plain).unsqueeze_dim::<2>(0).expand([batch, c]);
            let last_bc = n_b1.sub_scalar(1).expand([batch, c]);
            let slot_pair_bc = last_bc.clone() - (last_bc - j_bc).remainder_scalar(c as i64);
            let real_slot_bc = slot_pair_bc.clone().greater_equal_elem(0);
            (
                Tensor::cat(vec![slot_pair_bc, window_pair_bs.clone()], 1),
                Tensor::cat(vec![real_slot_bc, real_token_bs.clone()], 1),
            )
        }
        None => (window_pair_bs.clone(), real_token_bs.clone()),
    };
    let keys = key_pair_bK.dims()[1];
    let key_pair_bsK = key_pair_bK.unsqueeze_dim::<3>(1).expand([batch, s, keys]);
    let query_pair_bsK = window_pair_bs.unsqueeze_dim::<3>(2).expand([batch, s, keys]);
    let mut read_bsK = real_key_bK
        .unsqueeze_dim::<3>(1)
        .expand([batch, s, keys])
        .bool_and(real_token_bs.unsqueeze_dim::<3>(2).expand([batch, s, keys]));
    if kind.causal {
        read_bsK = read_bsK.bool_and(key_pair_bsK.clone().lower_equal(query_pair_bsK.clone()));
    }
    if let Some(window) = kind.sliding_window {
        read_bsK = read_bsK.bool_and(key_pair_bsK.greater(query_pair_bsK.sub_scalar(window as i64)));
    }
    read_bsK.bool_not()
}
