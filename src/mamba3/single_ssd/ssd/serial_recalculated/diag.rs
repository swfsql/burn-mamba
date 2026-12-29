//! # Diagonal γ-correction on primitives — forward and analytic backward
//!
//! Primitive (`F`) port of
//! [`super::super::diag`](crate::mamba3::single_ssd::ssd::diag), plus the
//! analytic backward that the recompute node needs. The K5 of
//! `super::serial_recalculated` uses the forward.
//! [`super::combined_backward`](crate::mamba3::single_ssd::ssd::serial_recalculated::combined_backward)
//! uses the backward.
//!
//! Both carry the same SISO fast path. At `mimo_rank == 1`, the `m × m` Gram
//! matrix is a scalar. So every matmul over the `mimo_rank` axis degenerates
//! into a `1×K×1` / `1×1×N` GEMM. A reduction plus broadcast multiplies
//! replaces each such GEMM.
//!
//! Forward (per `(b, n, l, h)`):
//!
//! ```text
//!   qk_dot[m_out, m_in] = Σ_r C[m_out, r] · B[m_in, r]
//!   y_diag[m_out, p]    = γ · Σ_{m_in} qk_dot[m_out, m_in] · V[m_in, p]
//! ```

#![allow(non_snake_case)]

use burn_stack::f_einsum;
use burn_stack::utils::fprim::F;
use burn::backend::Backend;

/// Gradients produced by [`y_diag_correction_backward`]: the contribution of
/// the `y_diag` term to `d_v`, `d_c` and `d_b`, and the whole of `d_gamma` (no
/// other term consumes `γ`).
pub struct DiagGrads<B: Backend> {
    /// `y_diag`'s contribution to the gradient of `v`.
    pub d_v_bnlmhp: F<B, 6>,
    /// `y_diag`'s contribution to the gradient of `C`.
    pub d_c_bnlmhr: F<B, 6>,
    /// `y_diag`'s contribution to the gradient of `B`.
    pub d_b_bnlmhr: F<B, 6>,
    /// The gradient of `γ`.
    pub d_gamma_bnlh: F<B, 4>,
}

/// The γ-weighted diagonal correction `y_diag`, on primitives.
///
/// Dispatches on `mimo_rank` and `siso_specialization`. See
/// [`super::super::diag::y_diag_correction`].
pub fn y_diag_correction<B: Backend>(
    v_bnlmhp: F<B, 6>,
    b_bnlmhr: F<B, 6>,
    c_bnlmhr: F<B, 6>,
    gamma_bnlh: F<B, 4>,
    siso_specialization: bool,
) -> F<B, 6> {
    let [.., mimo_rank, _nheads, _per_head_dim] = v_bnlmhp.dims();
    if mimo_rank == 1 && siso_specialization {
        y_diag_correction_siso(v_bnlmhp, b_bnlmhr, c_bnlmhr, gamma_bnlh)
    } else {
        y_diag_correction_mimo(v_bnlmhp, b_bnlmhr, c_bnlmhr, gamma_bnlh)
    }
}

/// SISO (`mimo_rank == 1`) `y_diag` on primitives: a `state_rank` reduction plus
/// a per-`(b, n, l, h)` scalar broadcast.
///
/// The `qk_dot` stays `mul` + `sum_dim`, not `f_einsum!`: `f_einsum!` changes
/// the contraction over `state_rank` into `1×r×1` matmuls, which this branch
/// exists to prevent. Only the two scales are an `f_einsum!`.
pub(crate) fn y_diag_correction_siso<B: Backend>(
    v_bnlmhp: F<B, 6>,
    b_bnlmhr: F<B, 6>,
    c_bnlmhr: F<B, 6>,
    gamma_bnlh: F<B, 4>,
) -> F<B, 6> {
    let qk_dot_bnlmh: F<B, 5> = (c_bnlmhr * b_bnlmhr).sum_dim(5).squeeze_dim::<5>(5);
    // γ scales the small `qk_dot` first, so that only one full-size product forms.
    f_einsum!("bnlmh,bnlh,bnlmhp->bnlmhp", qk_dot_bnlmh, gamma_bnlh, v_bnlmhp)
}

/// General MIMO `y_diag` on primitives.
///
/// The subscript `m` is the read rank (`m_out`) and `M` is the write rank
/// (`m_in`).
pub(crate) fn y_diag_correction_mimo<B: Backend>(
    v_bnlmhp: F<B, 6>,
    b_bnlmhr: F<B, 6>,
    c_bnlmhr: F<B, 6>,
    gamma_bnlh: F<B, 4>,
) -> F<B, 6> {
    // γ scales the `m × M` Gram matrix before the product with V.
    f_einsum!(
        "bnlmhr,bnlMhr,bnlh,bnlMhp->bnlmhp",
        c_bnlmhr,
        b_bnlmhr,
        gamma_bnlh,
        v_bnlmhp
    )
}

/// Analytic backward of [`y_diag_correction`].
///
/// Has no recurrence, so it runs batched over all chunks at once. Dispatches on
/// `mimo_rank` / `siso_specialization` exactly like the forward.
pub fn y_diag_correction_backward<B: Backend>(
    d_y_bnlmhp: F<B, 6>,
    v_bnlmhp: F<B, 6>,
    b_bnlmhr: F<B, 6>,
    c_bnlmhr: F<B, 6>,
    gamma_bnlh: F<B, 4>,
    siso_specialization: bool,
) -> DiagGrads<B> {
    let [.., mimo_rank, _nheads, _per_head_dim] = v_bnlmhp.dims();
    if mimo_rank == 1 && siso_specialization {
        y_diag_correction_backward_siso(d_y_bnlmhp, v_bnlmhp, b_bnlmhr, c_bnlmhr, gamma_bnlh)
    } else {
        y_diag_correction_backward_mimo(d_y_bnlmhp, v_bnlmhp, b_bnlmhr, c_bnlmhr, gamma_bnlh)
    }
}

/// SISO (`mimo_rank == 1`) backward.
///
/// With `qk = Σ_r C·B` and `dyv = Σ_p dY·V` both per-`(b, n, l, h)` scalars, the
/// five MIMO matmuls become two reductions and four broadcast multiplies:
///
/// ```text
///   d_gamma   = qk · dyv
///   d_qk_dot  = γ · dyv
///   d_v[p]    = (qk · γ) · dY[p]
///   d_c[r]    = d_qk_dot · B[r]
///   d_b[r]    = d_qk_dot · C[r]
/// ```
///
/// The `qk_dot` and `dyv` dots stay `mul` + `sum_dim`, and `d_gamma` stays an
/// elementwise product with `squeeze_dim`. Contracting those axes with
/// `f_einsum!` would give `1×K×1` matmuls, which this branch prevents. Only
/// the broadcast scales use `f_einsum!`.
pub(crate) fn y_diag_correction_backward_siso<B: Backend>(
    d_y_bnlmhp: F<B, 6>,
    v_bnlmhp: F<B, 6>,
    b_bnlmhr: F<B, 6>,
    c_bnlmhr: F<B, 6>,
    gamma_bnlh: F<B, 4>,
) -> DiagGrads<B> {
    let qk_dot_bnlmh: F<B, 5> = (c_bnlmhr.clone() * b_bnlmhr.clone())
        .sum_dim(5)
        .squeeze_dim::<5>(5);
    let dyv_bnlmh: F<B, 5> = (d_y_bnlmhp.clone() * v_bnlmhp)
        .sum_dim(5)
        .squeeze_dim::<5>(5);

    // d_gamma[b,n,l,h] = Σ_p dY · (qk_dot · V) = qk_dot · Σ_p dY·V
    let d_gamma_bnlh: F<B, 4> = (qk_dot_bnlmh.clone() * dyv_bnlmh.clone()).squeeze_dim::<4>(3);

    let d_qk_dot_bnlmh: F<B, 5> = f_einsum!("bnlmh,bnlh->bnlmh", dyv_bnlmh, gamma_bnlh.clone());
    // γ scales the small `qk_dot` first, so that only one full-size product forms.
    let d_v_bnlmhp: F<B, 6> =
        f_einsum!("bnlmh,bnlh,bnlmhp->bnlmhp", qk_dot_bnlmh, gamma_bnlh, d_y_bnlmhp);
    let d_c_bnlmhr: F<B, 6> = f_einsum!("bnlmhr,bnlmh->bnlmhr", b_bnlmhr, d_qk_dot_bnlmh.clone());
    let d_b_bnlmhr: F<B, 6> = f_einsum!("bnlmhr,bnlmh->bnlmhr", c_bnlmhr, d_qk_dot_bnlmh);

    DiagGrads {
        d_v_bnlmhp,
        d_c_bnlmhr,
        d_b_bnlmhr,
        d_gamma_bnlh,
    }
}

/// General MIMO backward.
///
/// The subscript `m` is the read rank (`m_out`) and `M` is the write rank
/// (`m_in`).
pub(crate) fn y_diag_correction_backward_mimo<B: Backend>(
    d_y_bnlmhp: F<B, 6>,
    v_bnlmhp: F<B, 6>,
    b_bnlmhr: F<B, 6>,
    c_bnlmhr: F<B, 6>,
    gamma_bnlh: F<B, 4>,
) -> DiagGrads<B> {
    // qk_dot[m_out, m_in] = Σ_r C[m_out, r] · B[m_in, r]
    let qk_dot_bnlhmM: F<B, 6> =
        f_einsum!("bnlmhr,bnlMhr->bnlhmM", c_bnlmhr.clone(), b_bnlmhr.clone());
    // y_d_unweighted[m_out, p] = Σ_{m_in} qk_dot · V[m_in, p]
    let y_d_unw_bnlmhp: F<B, 6> =
        f_einsum!("bnlhmM,bnlMhp->bnlmhp", qk_dot_bnlhmM.clone(), v_bnlmhp.clone());

    // d_gamma[b,n,l,h] = Σ_{m_out,p} d_y · y_d_unweighted
    let d_gamma_bnlh: F<B, 4> =
        f_einsum!("bnlmhp,bnlmhp->bnlh", d_y_bnlmhp.clone(), y_d_unw_bnlmhp);

    // d_y_d_unweighted = γ · d_y
    let d_y_d_unw_bnlmhp: F<B, 6> = f_einsum!("bnlmhp,bnlh->bnlmhp", d_y_bnlmhp, gamma_bnlh);

    // d_qk_dot[m_out, m_in] = Σ_p d_y_d_unweighted[m_out, p] · V[m_in, p]
    let d_qk_dot_bnlhmM: F<B, 6> =
        f_einsum!("bnlmhp,bnlMhp->bnlhmM", d_y_d_unw_bnlmhp.clone(), v_bnlmhp);

    // d_v[m_in, p] = Σ_{m_out} qk_dot[m_out, m_in] · d_y_d_unweighted[m_out, p]
    let d_v_bnlmhp: F<B, 6> =
        f_einsum!("bnlhmM,bnlmhp->bnlMhp", qk_dot_bnlhmM, d_y_d_unw_bnlmhp);

    // d_C[m_out, r] = Σ_{m_in} d_qk_dot[m_out, m_in] · B[m_in, r]
    let d_c_bnlmhr: F<B, 6> =
        f_einsum!("bnlhmM,bnlMhr->bnlmhr", d_qk_dot_bnlhmM.clone(), b_bnlmhr);
    // d_B[m_in, r] = Σ_{m_out} d_qk_dot[m_out, m_in] · C[m_out, r]
    let d_b_bnlmhr: F<B, 6> = f_einsum!("bnlhmM,bnlmhr->bnlMhr", d_qk_dot_bnlhmM, c_bnlmhr);

    DiagGrads {
        d_v_bnlmhp,
        d_c_bnlmhr,
        d_b_bnlmhr,
        d_gamma_bnlh,
    }
}

// ---------------------------------------------------------------------------
// Tests — SISO fast path ≡ MIMO-general path (forward and backward)
// ---------------------------------------------------------------------------

#[cfg(all(test, feature = "_dev-test"))]
mod tests;
