//! # Serial-over-chunks SSD (Mamba-2)
//!
//! The chunkwise SSD scan as a serial loop over chunks. It mirrors the five
//! Triton kernels that the reference `ssd_combined.py` calls (from
//! `ssd_chunk_state.py`, `ssd_bmm.py`, `ssd_state_passing.py` and
//! `ssd_chunk_scan.py`):
//!
//! - **K1** [`k1_ssd_chunk_cumsum`](crate::mamba2::ssd::serial::k1_ssd_chunk_cumsum)
//!   — per-chunk cumulative `Δ·A` decays.
//! - **K2** [`k2_ssd_bmm`](crate::mamba2::ssd::serial::k2_ssd_bmm) — the
//!   intra-chunk `C·Bᵀ` block matmul.
//! - **K3** [`k3_ssd_chunk_state`](crate::mamba2::ssd::serial::k3_ssd_chunk_state)
//!   — the contribution of each chunk to its end state (from a zero state at
//!   the chunk start).
//! - **K4** [`k4_ssd_state_passing`](crate::mamba2::ssd::serial::k4_ssd_state_passing)
//!   — the serial inter-chunk scan that carries the running state across chunk
//!   boundaries.
//! - **K5** [`k5_ssd_chunk_scan`](crate::mamba2::ssd::serial::k5_ssd_chunk_scan)
//!   — adds the intra-chunk (attention-like) and inter-chunk (state-carried)
//!   contributions into the output `y`.
//!
//! The values and gradients are identical to those of [`minimal`]. The serial
//! form keeps per-chunk tensors small (lower peak memory). It is also the base
//! of the recompute backward in [`serial_recalculated`]. Here, the gradients
//! use plain autodiff.
//!
//! Each kernel lists its operations as numbered comments
//! (`- i/n: op: (inputs) -> (outputs)`), to compare with the backward.

#![allow(unused_variables)]

use crate::mamba2::prelude::*;
use burn_stack::modules::sanity as san;
use burn::prelude::*;
use burn::tensor::einsum;

impl Mamba2SsdInput {
    /// Forward pass for the Mamba-2 SSD module (serial-over-chunks form).
    ///
    /// Returns:
    /// - `y_bnlhp`.
    /// - `final_state_bhpr`.
    #[allow(non_snake_case)]
    pub fn ssd_serial(self) -> (Tensor<5>, Tensor<4>) {
        let input = self;
        let [batch, nchunks, chunk_len, nheads, per_head_dim] = input.x_bnlhp.dims();
        let [.., state_rank] = input.b_bnlhr.dims();
        assert!(nchunks > 0, "sequence length must be at least 1");

        san(&input.x_bnlhp);
        san(&input.dt_bnlh);
        san(&input.a_decay_h);
        san(&input.b_bnlhr);
        san(&input.c_bnlhr);
        san(&input.d_h);
        san(&input.initial_state_bhpr);

        // ── Permutes ──────────────────────────────────────────────────────────────────
        // The reference computes Δ in Kernel 1. Here `Mamba2::forward` computes
        // it (step 4), before the chunk padding.
        let dt_discretized_bhnl: Tensor<4> = einsum!("bnlh->bhnl", input.dt_bnlh);
        assert_eq!(
            [batch, nheads, nchunks, chunk_len],
            dt_discretized_bhnl.dims()
        );
        san(&dt_discretized_bhnl);

        // ── Kernel 1 ──────────────────────────────────────────────────────────────────
        // IO: (..) -> (da_cumsum_bhnl [used in K3+K5][*], da_chunk_end_bhn [used in K4][omitted][*])
        let (da_cumsum_bhnl, da_chunk_end_bhn): (Tensor<4>, Tensor<3>) =
            k1_ssd_chunk_cumsum(dt_discretized_bhnl.clone(), input.a_decay_h.clone());
        assert_eq!([batch, nheads, nchunks, chunk_len], da_cumsum_bhnl.dims());
        assert_eq!([batch, nheads, nchunks], da_chunk_end_bhn.dims());
        san(&da_cumsum_bhnl);
        san(&da_chunk_end_bhn);

        // ── Kernel 2 ──────────────────────────────────────────────────────────────────
        // IO: (..) -> (cb_bnhll [used in K5][!])
        let cb_bnhll: Tensor<5> = k2_ssd_bmm(input.c_bnlhr.clone(), input.b_bnlhr.clone());
        assert_eq!(
            [batch, nchunks, nheads, chunk_len, chunk_len],
            cb_bnhll.dims()
        );
        san(&cb_bnhll);

        // ── Kernel 3 ──────────────────────────────────────────────────────────────────
        // IO: (..) -> (intra_chunk_state_bnhpr [used in K4][!])
        let intra_chunk_state_bnhpr: Tensor<5> = k3_ssd_chunk_state(
            input.x_bnlhp.clone(),
            input.b_bnlhr.clone(),
            da_cumsum_bhnl.clone(),
            dt_discretized_bhnl.clone(),
        );
        assert_eq!(
            [batch, nchunks, nheads, per_head_dim, state_rank],
            intra_chunk_state_bnhpr.dims()
        );
        san(&intra_chunk_state_bnhpr);

        // ── Kernel 4 ──────────────────────────────────────────────────────────────────
        // IO: (..) -> (chunk_input_state_bnhpr [used in K5][!], final_state_bhpr [final output])
        let (chunk_input_state_bnhpr, final_state_bhpr): (Tensor<5>, Tensor<4>) =
            k4_ssd_state_passing(
                intra_chunk_state_bnhpr.clone(),
                da_chunk_end_bhn.clone(),
                input.initial_state_bhpr,
                input.resets,
            );
        assert_eq!(
            [batch, nchunks, nheads, per_head_dim, state_rank],
            chunk_input_state_bnhpr.dims()
        );
        assert_eq!(
            [batch, nheads, per_head_dim, state_rank],
            final_state_bhpr.dims()
        );
        san(&chunk_input_state_bnhpr);
        san(&final_state_bhpr);

        // ── Kernel 5 ──────────────────────────────────────────────────────────────────
        let y_bnlhp: Tensor<5> = k5_ssd_chunk_scan(
            da_cumsum_bhnl,
            dt_discretized_bhnl,
            input.x_bnlhp,
            input.c_bnlhr,
            cb_bnhll,
            chunk_input_state_bnhpr,
            input.d_h,
        );
        assert_eq!(
            [batch, nchunks, chunk_len, nheads, per_head_dim],
            y_bnlhp.dims()
        );
        san(&y_bnlhp);

        (y_bnlhp, final_state_bhpr)
    }
}

/// Based on the Kernel 1 Triton reference `_chunk_cumsum_fwd_kernel` (`ssd_chunk_state.py`).
///
/// Returns:
/// - da_cumsum_bhnl `[used in K3+K5][*]` - intra-chunk cumsum.
/// - da_chunk_end_bhn `[used in K4][omitted][*]` - last da_cumsum per chunk.
pub fn k1_ssd_chunk_cumsum(
    dt_discretized_bhnl: Tensor<4>,
    a_decay_h: Tensor<1>,
) -> (Tensor<4>, Tensor<3>) {
    let [batch, nheads, nchunks, chunk_len] = dt_discretized_bhnl.dims();
    // - 1/4: einsum: (dt_discretized_bhnl [*], a_decay_h [*]) -> (da_bhnl)
    let da_bhnl: Tensor<4> = einsum!("bhnl,h->bhnl", dt_discretized_bhnl, a_decay_h);
    // - 2: cumsum: (da_bhnl) -> (da_cumsum_bhnl [out][*])
    let da_cumsum_bhnl = da_bhnl.cumsum(3);
    assert_eq!([batch, nheads, nchunks, chunk_len], da_cumsum_bhnl.dims());

    let da_chunk_end_bhn = da_cumsum_bhnl
        .clone()
        // - 3: slice: (da_cumsum_bhnl [*]) -> (da_cumsum_bhn1)
        .slice(s![.., .., .., -1]) // da_cumsum_bhn1
        // - 4/4: squeeze: (da_cumsum_bhn1) -> (da_chunk_end_bhn [out])
        .squeeze_dim::<3>(3);
    assert_eq!([batch, nheads, nchunks], da_chunk_end_bhn.dims());

    (da_cumsum_bhnl, da_chunk_end_bhn)
}

/// Based on the Kernel 2 Triton reference `_bmm_chunk_fwd_kernel` (`ssd_bmm.py`).
///
/// Returns:
/// - cb_bnhll `[used in K5][!]`.
pub fn k2_ssd_bmm(c_bnlhr: Tensor<5>, b_bnlhr: Tensor<5>) -> Tensor<5> {
    let [batch, nchunks, chunk_len, nheads, _state_rank] = c_bnlhr.dims();

    // Target position `t`, source position `l`.
    // - 1/1: einsum: (c_bnlhr [in][*], b_bnlhr [in][*]) -> (cb_bnhll [out][!])
    let cb_bnhll: Tensor<5> = einsum!("bnthr,bnlhr->bnhtl", c_bnlhr, b_bnlhr);
    assert_eq!(
        [batch, nchunks, nheads, chunk_len, chunk_len],
        cb_bnhll.dims()
    );
    // Note: cb_bnhll is then only used by Kernel 5.
    cb_bnhll
}

/// Based on the Kernel 3 Triton reference `_chunk_state_fwd_kernel` (`ssd_chunk_state.py`).
///
/// Returns:
/// - intra_chunk_state_bnhpr `[used in K4][!]` - the end state of each chunk,
///   from a zero state at the chunk start.
pub fn k3_ssd_chunk_state(
    x_bnlhp: Tensor<5>,
    b_bnlhr: Tensor<5>,
    da_cumsum_bhnl: Tensor<4>,
    dt_discretized_bhnl: Tensor<4>,
) -> Tensor<5> {
    use burn::tensor::s;

    let [batch, nchunks, chunk_len, nheads, per_head_dim] = x_bnlhp.dims();
    let [.., state_rank] = b_bnlhr.dims();

    // the scale of b
    let b_bar_scale_bhnl = {
        let da_cumsum_last_in_chunk_bhn1 =
            // - 1/6: slice: (da_cumsum_bhnl [in][*]) -> (da_cumsum_last_in_chunk_bhn1)
            da_cumsum_bhnl.clone().slice(s![.., .., .., -1]);
        assert_eq!(
            [batch, nheads, nchunks, 1],
            da_cumsum_last_in_chunk_bhn1.dims()
        );

        // - 2: expand: (da_cumsum_last_in_chunk_bhn1) -> (da_cumsum_last_bhnl)
        let da_cumsum_last_bhnl =
            da_cumsum_last_in_chunk_bhn1.expand([batch, nheads, nchunks, chunk_len]);
        // - 3: sub: (da_cumsum_last_bhnl, da_cumsum_bhnl [from K1][*]) -> (da_delta_bhnl)
        let da_delta_bhnl = da_cumsum_last_bhnl - da_cumsum_bhnl.clone();
        // - 4: exp: (da_delta_bhnl) -> (forward_decay_to_chunk_end_bhnl [+])
        let forward_decay_to_chunk_end_bhnl = da_delta_bhnl.exp();
        assert_eq!(
            [batch, nheads, nchunks, chunk_len],
            forward_decay_to_chunk_end_bhnl.dims()
        );

        // - 5: mul: (forward_decay_to_chunk_end_bhnl [+], dt_discretized_bhnl [in][*]) -> (b_bar_scale_bhnl [+])
        forward_decay_to_chunk_end_bhnl * dt_discretized_bhnl.clone()
    };
    assert_eq!([batch, nheads, nchunks, chunk_len], b_bar_scale_bhnl.dims());

    // The scale goes first, so that no (chunk_len, per_head_dim, state_rank)
    // product forms.
    // - 6/6: einsum: (b_bar_scale_bhnl [+], b_bnlhr [in][*], x_bnlhp [in][*]) -> (intra_chunk_state_bnhpr [out][!])
    let intra_chunk_state_bnhpr: Tensor<5> =
        einsum!("bhnl,bnlhr,bnlhp->bnhpr", b_bar_scale_bhnl, b_bnlhr, x_bnlhp);
    assert_eq!(
        [batch, nchunks, nheads, per_head_dim, state_rank],
        intra_chunk_state_bnhpr.dims()
    );
    intra_chunk_state_bnhpr
}

/// Based on the Kernel 4 Triton reference `_state_passing_fwd_kernel` (`ssd_state_passing.py`).
///
/// `resets` (`None` ⇒ no reset) marks the chunks that start a new segment of
/// a packed row ([`crate::packing`]). The state that goes into such a chunk is
/// the origin state. The select also stops the gradient to the state before
/// it, and sends it to the origin instead.
///
/// Returns:
/// - chunk_input_state_bnhpr `[used in K5][!]`.
/// - final_state_bhpr `[final output]`.
pub fn k4_ssd_state_passing(
    intra_chunk_state_bnhpr: Tensor<5>,
    da_chunk_end_bhn: Tensor<3>,
    initial_state_bhpr: Tensor<4>,
    resets: Option<crate::packing::SsdResets>,
) -> (Tensor<5>, Tensor<4>) {
    let [batch, nchunks, nheads, per_head_dim, state_rank] = intra_chunk_state_bnhpr.dims();
    let flat_state_dim = per_head_dim * state_rank;

    // - 1/5: init-mut: (initial_state_bhpr [in][*]) -> (running_state_bhpr)
    let mut running_state_bhpr = initial_state_bhpr.clone();
    assert_eq!(
        [batch, nheads, per_head_dim, state_rank],
        running_state_bhpr.dims()
    );

    let mut chunk_input_state_vec_bhpr = Vec::with_capacity(nchunks + 1);
    // - 2: vec-push: (running_state_bhpr [elem]) -> (chunk_input_state_vec_bhpr [vec][!])
    chunk_input_state_vec_bhpr.push(running_state_bhpr.clone());

    // - 3: serial-loop: (0..nchunks)
    for i_chunk in 0..nchunks {
        // A chunk that starts a segment starts from the origin state.
        if let Some(resets) = &resets {
            let reset_bhpr = resets
                .reset_bn
                .clone()
                .slice(s![.., i_chunk])
                .reshape([batch, 1, 1, 1])
                .expand([batch, nheads, per_head_dim, state_rank]);
            running_state_bhpr = running_state_bhpr.mask_where(reset_bhpr, resets.origin_bhpr.clone());
            *chunk_input_state_vec_bhpr.last_mut().unwrap() = running_state_bhpr.clone();
        }

        let intra_state_bhpr = intra_chunk_state_bnhpr
            .clone()
            //   - 3.1/3.9: slice: (intra_chunk_state_bnhpr [in][!]) -> (intra_chunk_state_b1hpr)
            .slice(s![.., i_chunk, .., .., ..]) // intra_chunk_state_b1hpr
            //   - 3.2: squeeze: (intra_chunk_state_b1hpr) -> (intra_state_bhpr)
            .squeeze_dim::<4>(1);
        assert_eq!(
            [batch, nheads, per_head_dim, state_rank],
            intra_state_bhpr.dims()
        );

        let decay_bhpr = da_chunk_end_bhn
            .clone()
            //   - 3.3: slice: (da_chunk_end_bhn [in][*]) -> (da_chunk_end_bh1)
            .slice(s![.., .., i_chunk]) // da_chunk_end_bh1
            //   - 3.4: exp: (da_chunk_end_bh1) -> (exp_da_chunk_end_bh1)
            .exp() // exp_da_chunk_end_bh1
            //   - 3.5: unsqueeze: (exp_da_chunk_end_bh1) -> (exp_da_chunk_end_bh11)
            .unsqueeze_dim::<4>(3) // exp_da_chunk_end_bh11
            //   - 3.6: expand: (exp_da_chunk_end_bh11) -> (decay_bhpr)
            .expand([batch, nheads, per_head_dim, state_rank]);

        // Recurrence of the plant: running_state = decay * running_state + intra_state
        running_state_bhpr =
        //   - 3.7: mul: (decay_bhpr, running_state_bhpr) -> (running_state_bhpr)
            (decay_bhpr * running_state_bhpr) // running_state_bhpr
        //   - 3.8: add: (running_state_bhpr, intra_state_bhpr) -> (running_state_bhpr)
            + intra_state_bhpr;
        //   - 3.9/3.9: vec-push: (running_state_bhpr [elem]) -> (chunk_input_state_vec_bhpr [vec][!])
        chunk_input_state_vec_bhpr.push(running_state_bhpr.clone());
    }

    // - 4: vec-pop: (chunk_input_state_vec_bhpr [vec][!]) -> (final_state_bhpr [elem][out][!])
    let final_state_bhpr = chunk_input_state_vec_bhpr.pop().unwrap();
    assert_eq!(
        [batch, nheads, per_head_dim, state_rank],
        final_state_bhpr.dims()
    );

    // - 5/5: stack: (chunk_input_state_vec_bhpr [!]) -> (chunk_input_state_bnhpr [out][!])
    let chunk_input_state_bnhpr = Tensor::stack(chunk_input_state_vec_bhpr, 1);
    assert_eq!(
        [batch, nchunks, nheads, per_head_dim, state_rank],
        chunk_input_state_bnhpr.dims()
    );

    (chunk_input_state_bnhpr, final_state_bhpr)
}

/// Based on the Kernel 5 Triton reference `_chunk_scan_fwd_kernel` (`ssd_chunk_scan.py`).
///
/// Returns:
/// - y_bnlhp `[final output]`
pub fn k5_ssd_chunk_scan(
    da_cumsum_bhnl: Tensor<4>,
    dt_discretized_bhnl: Tensor<4>,
    x_bnlhp: Tensor<5>,
    c_bnlhr: Tensor<5>,
    cb_bnhll: Tensor<5>,
    chunk_input_state_bnhpr: Tensor<5>,
    d_h: Tensor<1>,
) -> Tensor<5> {
    let [batch, nchunks, chunk_len, nheads, per_head_dim] = x_bnlhp.dims();
    let device = x_bnlhp.device();

    san(&cb_bnhll);

    // ── BLUE: exp(dA[l]) · C[l,:] @ state_in^T ─────────────────────────────
    //
    //   blue[b,n,l,h,p] = exp(da[b,h,n,l]) · Σ_r  c[b,n,l,h,r] · state[b,n,h,p,r]
    //
    // - 1/14: exp: (da_cumsum_bhnl [*]) -> (exp_da_cumsum_bhnl)
    let exp_da_cumsum_bhnl = da_cumsum_bhnl.clone().exp();
    san(&exp_da_cumsum_bhnl);
    // - 2: einsum: (c_bnlhr [*], chunk_input_state_bnhpr [!], exp_da_cumsum_bhnl) -> (blue_bnlhp)
    let blue_bnlhp: Tensor<5> = einsum!(
        "bnlhr,bnhpr,bhnl->bnlhp",
        c_bnlhr,
        chunk_input_state_bnhpr,
        exp_da_cumsum_bhnl
    );
    san(&blue_bnlhp);

    // ── ORANGE: causal CB_weighted @ X ──────────────────────────────────────
    //
    //   orange[b,n,t,h,p] = Σ_{l≤t} CB[t,l] · exp(da[t]-da[l]) · dt[l] · x[l,p]
    //
    // Target position `t`, source position `l`. The decay matrix forms in the
    // (batch, nheads, nchunks, ...) layout of da_cumsum_bhnl. One einsum then
    // scales CB and sums over the source position.
    //
    let da_cumsum_target_bhnll = da_cumsum_bhnl
        .clone()
        // - 3: unsqueeze: (da_cumsum_bhnl [*]) -> (da_cumsum_bhnl1)
        .unsqueeze_dim::<5>(4) // da_cumsum_bhnl1
        // - 4: expand: (da_cumsum_bhnl1) -> (da_cumsum_target_bhnll)
        .expand([batch, nheads, nchunks, chunk_len, chunk_len]);
    san(&da_cumsum_target_bhnll);
    let da_cumsum_source_bhnll = da_cumsum_bhnl
        // - 5: unsqueeze: (da_cumsum_bhnl [*]) -> (da_cumsum_bhn1l)
        .unsqueeze_dim::<5>(3) // da_cumsum_bhn1l
        // - 6: expand: (da_cumsum_bhn1l) -> (da_cumsum_source_bhnll)
        .expand([batch, nheads, nchunks, chunk_len, chunk_len]);
    san(&da_cumsum_source_bhnll);
    // - 7: sub: (da_cumsum_target_bhnll, da_cumsum_source_bhnll) -> (da_cumsum_diff_bhnll)
    let da_cumsum_diff_bhnll = da_cumsum_target_bhnll - da_cumsum_source_bhnll;
    san(&da_cumsum_diff_bhnll);

    // Above the diagonal, the `exp` of step 10 can overflow. Like `segsum` in
    // `minimal`, the upper triangle must be -inf before the `exp`.
    // - 8: tril-mask: (0) -> (causal_mask_ll), expanded as a view to causal_mask_bhnll.
    // true above the main diagonal, false at diagonal and below.
    // Built at [L,L] and broadcast: the mask values do not depend on (b,h,n).
    let causal_mask_bhnll: Tensor<5, burn::prelude::Bool> =
        Tensor::<2, burn::prelude::Bool>::tril_mask([chunk_len, chunk_len], 0, &device)
            .reshape([1, 1, 1, chunk_len, chunk_len])
            .expand([batch, nheads, nchunks, chunk_len, chunk_len]);
    // - 9: mask-fill: (da_cumsum_diff_bhnll, causal_mask_bhnll) -> (da_cumsum_diff_masked_bhnll)
    // Causal mask and exp stabilizer: above upper diagonal set to -inf.
    let da_cumsum_diff_masked_bhnll =
        da_cumsum_diff_bhnll.mask_fill(causal_mask_bhnll, f32::NEG_INFINITY);

    // - 10: exp: (da_cumsum_diff_masked_bhnll) -> (da_cumsum_diff_exp_bhnll)
    let da_cumsum_diff_exp_bhnll = da_cumsum_diff_masked_bhnll.exp();
    san(&da_cumsum_diff_exp_bhnll);

    // The -inf of step 9 zeroes the upper triangle, so no multiplicative
    // causal mask is necessary.
    // - 11: einsum: (cb_bnhll, da_cumsum_diff_exp_bhnll, dt_discretized_bhnl [*], x_bnlhp [*]) -> (orange_bnlhp)
    let orange_bnlhp: Tensor<5> = einsum!(
        "bnhtl,bhntl,bhnl,bnlhp->bnthp",
        cb_bnhll,
        da_cumsum_diff_exp_bhnll,
        dt_discretized_bhnl,
        x_bnlhp.clone()
    );
    san(&orange_bnlhp);

    // ── SKIP: D[h] · x[l,p] ─────────────────────────────────────────────────
    //
    //   D_HAS_HDIM = False: D is a scalar per head, shape [nheads].
    //   Triton: `acc += x_residual * D`
    // - 12: einsum: (d_h [*], x_bnlhp [*]) -> (skip_bnlhp)
    let skip_bnlhp: Tensor<5> = einsum!("h,bnlhp->bnlhp", d_h, x_bnlhp);
    san(&skip_bnlhp);

    // - 13: add: (blue_bnlhp, orange_bnlhp) -> (y_partial_bnlhp)
    let y_partial_bnlhp = blue_bnlhp + orange_bnlhp;
    san(&y_partial_bnlhp);
    // - 14/14: add: (y_partial_bnlhp, skip_bnlhp) -> (y_bnlhp [out])
    let y_bnlhp: Tensor<5> = y_partial_bnlhp + skip_bnlhp;
    san(&y_bnlhp);

    assert_eq!(
        [batch, nchunks, chunk_len, nheads, per_head_dim],
        y_bnlhp.dims()
    );
    y_bnlhp
}
