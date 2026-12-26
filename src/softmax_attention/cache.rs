//! # The cache of softmax attention
//!
//! [`SoftmaxAttentionCache`] serves both blocks. It holds every state that
//! advances from one call to the next (ADR-0015). These are the KV cache, the
//! count of written pairs, and the rotary state of each row. Each tensor has
//! the batch on axis 0.
//!
//! The KV cache is a ring of `c` slots. Pair `p` of a row goes to slot
//! `p mod c`. The keys go in after their rotation.
//!
//! ## The plain state
//!
//! `kv_count_b`, `rope_blw2`, `inv_freq_bi` and `start_b` are the **plain
//! state**. They are f32 tensors with no autodiff, for each default float
//! dtype. Each call takes them through `without_autodiff()` before it uses
//! them, and it returns them plain and in f32. So they carry no gradient, and
//! they act as constants under each checkpointing strategy
//! (`../burn-stack/docs/burn/autodiff-semantics.md`, §1 rule 3 and §6). Their
//! ops register no graph step (§7).
//!
//! ## The rotary table
//!
//! The table uses the f32 arithmetic of Burn's `RotaryEncodingConfig::init`
//! and `RotaryEncoding::compute_rotary_frequencies`, in the same order of
//! operations. Row `j` of the table of a row is the position `start_b + j`.
//! With equal starts, the table equals the `freq_complex` of Burn.
//!
//! ## The traversal
//!
//! The cache traversal visits all six tensors, and it visits `k_bhcd` first.
//! `cache_detach` of burn-stack lifts each tensor with the checkpointing
//! strategy of the first tensor of the traversal (§8). A plain first tensor
//! would remove autodiff from `k_bhcd` and `v_bhcd`.

use crate::softmax_attention::prelude::*;
use burn::prelude::*;
use burn::tensor::{DType, FloatDType};
use burn_stack::modules::sanity as san;
use burn_stack::modules::{CacheTensors, TensorZip};

/// The cache that one softmax attention block carries between calls.
#[derive(Clone, Debug)]
pub struct SoftmaxAttentionCache {
    /// The keys of the KV cache, after their rotation. Slot `j` of a row holds
    /// pair `p` with `p mod c = j`.
    ///
    /// Shape: `[batch, n_heads, c, head_dim]`, in the default float dtype.
    pub k_bhcd: Tensor<4>,
    /// The values of the KV cache, in the slots of [`Self::k_bhcd`].
    ///
    /// Shape: `[batch, n_heads, c, head_dim]`, in the default float dtype.
    pub v_bhcd: Tensor<4>,
    /// The count of pairs that each row wrote, with the overwritten pairs
    /// included. The next slot is `kv_count_b mod c`. Plain state.
    ///
    /// Shape: `[batch]`, f32.
    pub kv_count_b: Tensor<1>,
    /// The rotary table of each row, in the layout of Burn's `freq_complex`.
    /// Entry `[b, j, 2i + k, ·]`, with `k` in `{0, 1}`, is `[cos, sin]` of the
    /// angle `(start_b + j) · inv_freq_bi[b, i]`. Plain state.
    ///
    /// Shape: `[batch, L, w, 2]`, f32.
    pub rope_blw2: Tensor<4>,
    /// The inverse frequencies of each row (the `theta` tensor of Burn's
    /// `RotaryEncoding`). Plain state.
    ///
    /// Shape: `[batch, w / 2]`, f32.
    pub inv_freq_bi: Tensor<2>,
    /// The position of row 0 of the rotary table of each row (the
    /// `start_offset` of Burn's `RotaryEncoding`). Plain state.
    ///
    /// Shape: `[batch]`, f32.
    pub start_b: Tensor<1>,
}

impl SoftmaxAttentionCache {
    /// The count of filled slots of the KV cache of each row:
    /// `min(kv_count_b, c)`. Plain, f32, shape `[batch]`.
    ///
    /// This count saturates at `c`. So a caller cannot find an overflow of the
    /// KV cache with it. Compare `kv_count_b` with `c` for that.
    pub fn kv_fill(&self) -> Tensor<1> {
        let capacity = self.k_bhcd.dims()[2];
        self.kv_count_b.clone().without_autodiff().clamp_max(capacity as f32)
    }

    /// Run the [`NaN`/`Inf` guards](burn_stack::modules::misc::sanity) on each
    /// tensor of the cache.
    pub fn sanity(&self) {
        san(&self.k_bhcd);
        san(&self.v_bhcd);
        san(&self.kv_count_b);
        san(&self.rope_blw2);
        san(&self.inv_freq_bi);
        san(&self.start_b);
    }
}

impl CacheTensors for SoftmaxAttentionCache {
    /// `k_bhcd` comes first: `cache_detach` lifts the cache with the strategy
    /// of the first tensor.
    fn zip_tensors(self, other: Self, z: &mut impl TensorZip) -> Self {
        Self {
            k_bhcd: z.zip(self.k_bhcd, other.k_bhcd),
            v_bhcd: z.zip(self.v_bhcd, other.v_bhcd),
            kv_count_b: z.zip(self.kv_count_b, other.kv_count_b),
            rope_blw2: z.zip(self.rope_blw2, other.rope_blw2),
            inv_freq_bi: z.zip(self.inv_freq_bi, other.inv_freq_bi),
            start_b: z.zip(self.start_b, other.start_b),
        }
    }
}

impl SoftmaxAttentionCore {
    /// The cache of a fresh sequence, for `batch` rows. It has the attention
    /// capacity `default_attention_capacity` and `default_max_window` rows of
    /// the rotary table (see [`Self::fresh_cache_with_capacity`]).
    pub fn fresh_cache(&self, batch: usize, device: &Device) -> SoftmaxAttentionCache {
        self.fresh_cache_with_capacity(batch, self.spec.default_attention_capacity, device)
    }

    /// The cache of a fresh sequence, for `batch` rows, with the attention
    /// capacity `capacity` and `default_max_window` rows of the rotary table.
    ///
    /// - `k_bhcd` and `v_bhcd` are zeros on `device`, in the default float
    ///   dtype. This is an empty KV cache.
    /// - The plain state is f32 on `device.without_autodiff()`, for each
    ///   default float dtype. The counters and the start are 0.
    pub fn fresh_cache_with_capacity(&self, batch: usize, capacity: usize, device: &Device) -> SoftmaxAttentionCache {
        let spec = &self.spec;
        let (n_heads, head_dim) = (spec.n_heads, spec.head_dim());
        let kv = || Tensor::<4>::zeros([batch, n_heads, capacity, head_dim], device);
        let plain = device.clone().without_autodiff();
        let start_b = Tensor::<1>::zeros([batch], (&plain, DType::F32));
        let inv_freq_bi = inverse_frequencies(spec.rotary_width, spec.rotary_theta, &plain)
            .unsqueeze_dim::<2>(0)
            .repeat_dim(0, batch);
        let positions_bl = start_b.clone().unsqueeze_dim::<2>(1).expand([batch, spec.default_max_window])
            + positions(0, spec.default_max_window, &plain).unsqueeze_dim::<2>(0).expand([batch, spec.default_max_window]);
        let rope_blw2 = rotary_rows(positions_bl, inv_freq_bi.clone());
        SoftmaxAttentionCache {
            k_bhcd: kv(),
            v_bhcd: kv(),
            kv_count_b: start_b.clone(),
            rope_blw2,
            inv_freq_bi,
            start_b,
        }
    }
}

/// The positions `start .. end` as f32 on the plain device `plain`, shape
/// `[end − start]`. Burn's `compute_rotary_frequencies` gives the same values
/// with `arange(..).float()`.
pub(crate) fn positions(start: usize, end: usize, plain: &Device) -> Tensor<1> {
    Tensor::<1, Int>::arange(start as i64..end as i64, plain).cast(FloatDType::F32)
}

/// The inverse frequencies of the rotary width `w` and the base `theta`, f32
/// on the plain device `plain`, shape `[w / 2]`. This is the arithmetic of
/// Burn's `RotaryEncodingConfig::initialize`, in the same order:
/// `1 / exp((2i / w) · ln theta)`.
pub(crate) fn inverse_frequencies(w: usize, theta: f32, plain: &Device) -> Tensor<1> {
    Tensor::<1, Int>::arange_step(0..w as i64, 2, plain)
        .cast(FloatDType::F32)
        .div_scalar(w as f32)
        .mul_scalar(theta.ln())
        .exp()
        .recip()
}

/// The rows of a rotary table at the positions `positions_bl` (f32,
/// `[batch, l]`), with the inverse frequencies `inv_freq_bi` (f32,
/// `[batch, w / 2]`): f32, `[batch, l, w, 2]`.
///
/// This is the arithmetic of Burn's `compute_rotary_frequencies`, in the same
/// order. The angle is `position · inv_freq`. Then `[cos, sin]` of the angle
/// goes to each of the two dims of its pair.
pub(crate) fn rotary_rows(positions_bl: Tensor<2>, inv_freq_bi: Tensor<2>) -> Tensor<4> {
    let [batch, l] = positions_bl.dims();
    let [_, i] = inv_freq_bi.dims();
    let angle_bli = positions_bl.unsqueeze_dim::<3>(2).expand([batch, l, i])
        * inv_freq_bi.unsqueeze_dim::<3>(1).expand([batch, l, i]);
    let cos_sin_bli2: Tensor<4> = Tensor::stack(vec![angle_bli.clone().cos(), angle_bli.sin()], 3);
    cos_sin_bli2
        .unsqueeze_dim::<5>(3)
        .repeat_dim(3, 2)
        .reshape([batch, l, 2 * i, 2])
}
