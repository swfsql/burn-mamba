//! # Diagonal γ-correction (the single-SSD diagonal term)
//!
//! The single-SSD recurrence scales `K` by `scaleₜ` (at lag 1,
//! `scaleₜ = γₜ + νₜ₊₁`). That is the right weight for every source position
//! `s < t`, but *not* for the same position `s = t`, where the weight must be
//! `γₜ`. So the intra-chunk path masks the diagonal out (strict lower
//! triangle), and this module adds it back:
//!
//! ```text
//!   y_diag[t, m_out, h, p] = γₜ · Σ_{m_in} (Σ_r C[t, m_out, h, r] · B[t, m_in, h, r])
//!                                        · V[t, m_in, h, p]
//! ```
//!
//! This module computes it as a new small same-position product. An extraction
//! from the block diagonal of the fused `L·M` CB matrix would need a complex
//! reshape.
//!
//! ## SISO fast path
//!
//! The inner `m × m` Gram matrix makes this a pair of matmuls. At
//! `mimo_rank == 1` it collapses to the **scalar** `Cₜ·Bₜ`, so both matmuls
//! degenerate into `1×r×1` and `1×1×p` GEMMs: thousands of tiny batched
//! products, one per `(batch, nchunks, chunk_len, nheads)`.
//! `y_diag_correction_siso` instead contracts `state_rank` with a reduction
//! and folds the result (with `γₜ`) in as a per-`(b, n, l, h)` scalar
//! broadcast. Both branches compute the same quantity, and only the op mix is
//! different. So
//! [`Mamba3Config::siso_specialization`](crate::mamba3::mamba3::Mamba3Config::siso_specialization)
//! can force the general branch at `mimo_rank == 1` to measure the difference.
//!
//! Reference kernels, in `state-spaces/mamba`:
//! - SISO: `mamba_ssm/ops/triton/mamba3/mamba3_siso_fwd.py`
//! - MIMO: `mamba_ssm/ops/tilelang/mamba3/mamba3_mimo_fwd.py`

#![allow(non_snake_case)]

use burn::prelude::*;
use burn::tensor::einsum;

/// The γ-weighted diagonal correction `y_diag`, dispatching to the SISO fast
/// path (`y_diag_correction_siso`) or the general MIMO path
/// (`y_diag_correction_mimo`) on `mimo_rank`.
///
/// `siso_specialization` is
/// [`Mamba3Config::siso_specialization`](crate::mamba3::mamba3::Mamba3Config::siso_specialization):
/// `false` keeps the general branch even at `mimo_rank == 1`.
///
/// # Shapes
/// - `v_bnlmhp`: `[batch, nchunks, chunk_len, mimo_rank, nheads, per_head_dim]`
/// - `b_bnlmhr`, `c_bnlmhr`: `[batch, nchunks, chunk_len, mimo_rank, nheads, state_rank]`
/// - `gamma_bnlh`: `[batch, nchunks, chunk_len, nheads]`
/// - returns `y_diag_bnlmhp`: `[batch, nchunks, chunk_len, mimo_rank, nheads, per_head_dim]`
pub fn y_diag_correction(
    v_bnlmhp: Tensor<6>,
    b_bnlmhr: Tensor<6>,
    c_bnlmhr: Tensor<6>,
    gamma_bnlh: Tensor<4>,
    siso_specialization: bool,
) -> Tensor<6> {
    let [.., mimo_rank, _nheads, _per_head_dim] = v_bnlmhp.dims();
    if mimo_rank == 1 && siso_specialization {
        y_diag_correction_siso(v_bnlmhp, b_bnlmhr, c_bnlmhr, gamma_bnlh)
    } else {
        y_diag_correction_mimo(v_bnlmhp, b_bnlmhr, c_bnlmhr, gamma_bnlh)
    }
}

/// SISO (`mimo_rank == 1`) `y_diag`: `qk_dot` is the scalar `Σ_r Cₜ·Bₜ` per
/// `(b, n, l, h)`, so both MIMO matmuls become a reduction plus broadcasts.
///
/// The `qk_dot` stays `mul` + `sum_dim`, not `einsum!`: `einsum!` changes the
/// contraction over `state_rank` into `1×r×1` matmuls, which this branch
/// exists to prevent. Only the two scales are an `einsum!`.
pub(crate) fn y_diag_correction_siso(
    v_bnlmhp: Tensor<6>,
    b_bnlmhr: Tensor<6>,
    c_bnlmhr: Tensor<6>,
    gamma_bnlh: Tensor<4>,
) -> Tensor<6> {
    let qk_dot_bnlmh: Tensor<5> = (c_bnlmhr * b_bnlmhr).sum_dim(5).squeeze_dim(5);
    // γ scales the small `qk_dot` first, so that only one full-size product forms.
    einsum!("bnlmh,bnlh,bnlmhp->bnlmhp", qk_dot_bnlmh, gamma_bnlh, v_bnlmhp)
}

/// General MIMO `y_diag`: the `m_out × m_in` Gram matrix `C · Bᵀ` (contracted
/// over `state_rank`) applied to `V`, then scaled by `γₜ`.
///
/// The subscript `m` is the read rank (`m_out`) and `M` is the write rank
/// (`m_in`).
pub(crate) fn y_diag_correction_mimo(
    v_bnlmhp: Tensor<6>,
    b_bnlmhr: Tensor<6>,
    c_bnlmhr: Tensor<6>,
    gamma_bnlh: Tensor<4>,
) -> Tensor<6> {
    // γ scales the `m × M` Gram matrix before the product with V.
    einsum!(
        "bnlmhr,bnlMhr,bnlh,bnlMhp->bnlmhp",
        c_bnlmhr,
        b_bnlmhr,
        gamma_bnlh,
        v_bnlmhp
    )
}

// ---------------------------------------------------------------------------
// Tests — SISO fast path ≡ MIMO-general path
// ---------------------------------------------------------------------------

#[cfg(all(test, feature = "_dev-test"))]
mod tests;
