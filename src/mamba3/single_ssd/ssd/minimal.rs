//! # Single-Pass SSD (the `Minimal` SSD path, by segsum)
//!
//! The MIMO-first, single-pass SSD of the Mamba-3 trapezoid recurrence. It is
//! the Burn analogue of the official Tilelang MIMO and Triton SISO kernels.
//! SISO is the degenerate case `mimo_rank = 1`.
//!
//! ## Background — the single-ssd recurrence
//!
//! This section derives it at the default lag 1. The other tap patterns only
//! change `scaleₜ` (see [`Mamba3SingleSsdInput::scale_bnlh`]) and, at lag `u`,
//! widen the correction (see [`crate::mamba3::single_ssd::token_band`]).
//!
//! The double-ssd trapezoid state is
//!
//! ```text
//!   hₜ = αₜ hₜ₋₁ + βₜ (Bₜ₋₁ ⊗ xₜ₋₁) + γₜ (Bₜ ⊗ xₜ)
//! ```
//!
//! Expanding the recurrence and grouping by `(Bₛ ⊗ xₛ)` gives the coefficient
//! `(Πᵣ₌ₛ₊₁ᵗ αᵣ) · [γₛ + (1−λₛ₊₁)·Δₛ₊₁]` for the contribution of micro-step `s`
//! to the state at `t` (for `s < t`). At `s = t` the coefficient is just `γₜ`.
//!
//! Define `scaleₜ = γₜ + (1−λₜ₊₁)·Δₜ₊₁ = γₜ + νₜ₊₁` (with `scaleₜ = γₜ` at the
//! last position). The single-SSD
//!
//! ```text
//!   h'ₜ = αₜ h'ₜ₋₁ + scaleₜ (Bₜ ⊗ xₜ)
//! ```
//!
//! gives the same outputs `yₜ = Cₜᵀ h'ₜ` as the double-ssd one, **except** at
//! the diagonal (`s = t`), where the single-ssd form has `scaleₜ`
//! instead of `γₜ`. The kernel compensates:
//!
//! 1. Using a **strict** lower-triangular mask in the intra-chunk path (the
//!    mask excludes the `s = t` block from the trapezoid sum).
//! 2. Adding a separate γ-weighted diagonal term `γₜ · (Cₜᵀ Bₜ) · xₜ`.
//!
//! ## Algorithm (per chunk, MIMO-first)
//!
//! ```text
//!   K_scaled[t, m, h, n] = scaleₜ · B[t, m, h, n]     // K scaled inside the SSD
//!
//!   y_lower  = (C ⊗ K_scaledᵀ ⊙ L_strict) · PsiV     // strict lower-tri
//!   y_diag   = γₜ · (C ⊗ Bᵀ at same pos.) · PsiV      // diagonal correction
//!   y_off    = C · h'_chunk_in · exp(da_cs)           // state-to-output
//!
//!   y        = y_lower + y_diag + y_off
//!
//!   h'_chunk_out = exp(da_cs_last) · h'_chunk_in
//!                + K_scaled · exp(da_cs_rev)ᵀ · PsiV   // accumulator update
//! ```
//!
//! The MIMO causal mask is that of [`crate::mamba3::double_ssd::ssd::minimal`],
//! with a strict inequality (`i_time > j_time`, not `i_time ≥ j_time`).
//!
//! Reference implementations, in `state-spaces/mamba`:
//! - SISO: `mamba_ssm/ops/triton/mamba3/mamba3_siso_fwd.py`
//! - MIMO: `mamba_ssm/ops/tilelang/mamba3/mamba3_mimo_fwd.py`

use crate::mamba3::helpers;
use crate::mamba3::single_ssd::prelude::*;
use crate::mamba3::single_ssd::ssd::diag::y_diag_correction;
use crate::standard_ssd;
use burn_stack::modules::segsum;
use burn::prelude::*;
use burn::tensor::einsum;

impl Mamba3SingleSsdInput {
    /// MIMO-first single-SSD — the `Minimal` SSD path (segsum).
    ///
    /// See module documentation for the algorithm. Returns the chunked outputs
    /// and the final single-ssd accumulator.
    ///
    /// # Shapes
    /// `T = chunk_tokens = chunk_len / read_stride` is the chunk's read axis
    /// (see [`Mamba3SingleSsdInput::c_bntmhr`]). At `read_stride = 1` it is
    /// `chunk_len`, and every shape here is the stock one.
    /// - input: see [`Mamba3SingleSsdInput`]
    /// - output `(y_bntmhp, final_state_bhpr)`:
    ///   - `y_bntmhp`:           `[batch, nchunks, T, mimo_rank, nheads, per_head_dim]`
    ///   - `final_state_bhpr`:   `[batch, nheads, per_head_dim, state_rank]`
    #[allow(non_snake_case)]
    pub fn single_ssd_minimal(self) -> (Tensor<6>, Tensor<4>) {
        let input = self;
        input.sanity();
        let [batch, nchunks, chunk_len, mimo_rank, nheads, per_head_dim] = input.v_bnlmhp.dims();
        let [.., state_rank] = input.b_bnlmhr.dims();
        let device = &input.v_bnlmhp.device();
        let read_stride = input.read_stride;
        let chunk_tokens = standard_ssd::chunk_tokens(chunk_len, read_stride);

        assert!(nchunks >= 1, "sequence must be non-empty");
        assert!(chunk_len > 0, "chunk_len must be positive");
        assert_eq!(
            [batch, nchunks, chunk_tokens, nheads],
            input.gamma_bnth.dims(),
            "gamma must align with the read axis"
        );
        assert_eq!(
            [batch, nchunks, chunk_len, nheads],
            input.scale_bnlh.dims(),
            "scale must align with da"
        );

        // Per-position cumulative log-decay (used for L_strict, decay_states, y_off)
        let a_bhnl: Tensor<4> = einsum!("bnlh->bhnl", input.da_bnlh);
        let a_cumsum_bhnl = a_bhnl.cumsum(3);

        // K scaled for lower-triangular and state recurrence paths
        // (the diagonal correction reuses the unscaled `b_bnlmhr`).
        let k_scaled_bnlmhr: Tensor<6> = einsum!(
            "bnlmhr,bnlh->bnlmhr",
            input.b_bnlmhr.clone(),
            input.scale_bnlh
        );

        // =============================================================
        // STEP 1a: Strict lower-triangular intra-chunk output (y_lower)
        //
        // y_lower[t1] = Σ_{t2 < t1}  (C[t1] · K_scaled[t2]^T)
        //              · exp(cumA[t1] - cumA[t2])  · PsiV[t2]
        // (The sum excludes the block diagonal in time, t1 = t2. y_diag
        // handles it.)
        //
        // The target position `t` and read rank `m` index C, the source
        // position `l` and write rank `M` index K_scaled and V. The decay of
        // the positions is the same for each pair of ranks.
        // =============================================================
        let y_lower_bntmhp = {
            // L_strict_base[t, l] = exp(cumA[row(t)] - cumA[l]) for row(t) > l,
            // else 0. It is rectangular: the read positions against every
            // source.
            //
            // Like `segsum` but with -inf on the diagonal as well (so exp = 0
            // there), i.e. `triu(0)` rather than `triu(1)`.
            let l_strict_base_bhntl = {
                let row: Tensor<5> =
                    helpers::read_positions::<4, 5>(a_cumsum_bhnl.clone(), 3, read_stride)
                        .unsqueeze_dim(4); // [..., t, 1]
                let col: Tensor<5> = a_cumsum_bhnl.clone().unsqueeze_dim(3); // [..., 1, l]
                let diff = row - col; // [..., t, l]
                let neg_inf_strict =
                    helpers::read_causal_mask(chunk_len, read_stride, 0, device).unsqueeze::<5>();
                (diff + neg_inf_strict).exp()
            };

            // C·K_scaledᵀ is a sum over state_rank. The mask then scales it, and
            // the product with V sums over the source position and the write rank.
            let y_lower_bntmhp: Tensor<6> = einsum!(
                "bntmhr,bnlMhr,bhntl,bnlMhp->bntmhp",
                input.c_bntmhr.clone(),
                k_scaled_bnlmhr.clone(),
                l_strict_base_bhntl,
                input.v_bnlmhp.clone()
            );
            y_lower_bntmhp
        };

        // =============================================================
        // STEP 1b: γ-weighted diagonal correction (y_diag)
        //
        // y_diag[t, m_out, h, p] = γₜ · Σ_{m_in} (C[t, m_out, h, ·] · B[t, m_in, h, ·]) · PsiV[t, m_in, h, p]
        // =============================================================
        // The same position is the *read* position, so V and B enter at those
        // positions.
        let y_diag_bntmhp = y_diag_correction(
            helpers::read_positions::<6, 7>(input.v_bnlmhp.clone(), 2, read_stride),
            helpers::read_positions::<6, 7>(input.b_bnlmhr, 2, read_stride),
            input.c_bntmhr.clone(),
            input.gamma_bnth,
            input.siso_specialization,
        );

        // =============================================================
        // STEP 2: Per-chunk accumulator (standard SSD with K_scaled)
        //
        // s[n] = Σ_{l,m} exp(cumA[n,-1] - cumA[n,l]) · V[n,l,m] · K_scaled[n,l,m]ᵀ
        // =============================================================
        let state_bnhpr = {
            let a_cumsum_last_bhn1 = a_cumsum_bhnl.clone().slice(s![.., .., .., -1]);
            let decay_bhnl = (a_cumsum_last_bhn1 - a_cumsum_bhnl.clone()).exp();

            // The decay goes first, so that no
            // (chunk_len, mimo_rank, per_head_dim, state_rank) product forms.
            let state_bnhpr: Tensor<5> = einsum!(
                "bhnl,bnlmhp,bnlmhr->bnhpr",
                decay_bhnl,
                input.v_bnlmhp,
                k_scaled_bnlmhr
            );
            state_bnhpr
        };

        // =============================================================
        // STEP 3: Inter-chunk state scan (segsum-based state passing)
        //
        // h'[n] = Ā_chunk[n] · h'[n-1] + s[n]
        // =============================================================
        let (state_bnhpr, final_state_bhpr) = {
            let initial_state_b1hpr = input.initial_state_bhpr.unsqueeze_dim(1);

            let state_bNhpr = Tensor::cat(vec![initial_state_b1hpr, state_bnhpr], 1);

            let a_cumsum_last_bhn: Tensor<3> = a_cumsum_bhnl
                .clone()
                .slice(s![.., .., .., -1])
                .squeeze_dim(3);
            let a_chunk_pad_bhN = Tensor::cat(
                vec![Tensor::zeros([batch, nheads, 1], device), a_cumsum_last_bhn],
                2,
            );
            let decay_chunk_bhNN = segsum::<3, 4>(a_chunk_pad_bhN).exp();

            // Target chunk `K`, source chunk `N`.
            let new_state_bNhpr: Tensor<5> =
                einsum!("bhKN,bNhpr->bKhpr", decay_chunk_bhNN, state_bNhpr);

            let new_state_bnhpr = new_state_bNhpr
                .clone()
                .slice(s![.., 0..nchunks, .., .., ..]);
            let last_state_bhpr: Tensor<4> = new_state_bNhpr
                .slice(s![.., nchunks, .., .., ..])
                .squeeze_dim(1);

            (new_state_bnhpr, last_state_bhpr)
        };

        // =============================================================
        // STEP 4: State-to-output (y_off)
        //
        // y_off[n, t, m] = C[n, t, m]ᵀ · exp(cumA[t]) · h'[n-1]
        // =============================================================
        let y_off_bntmhp = {
            // The decay from the start of the chunk to each read position.
            let state_decay_bhnt =
                helpers::read_positions::<4, 5>(a_cumsum_bhnl, 3, read_stride).exp();

            // C·h' is a sum over state_rank. The decay then scales it.
            let y_off_bntmhp: Tensor<6> = einsum!(
                "bntmhr,bnhpr,bhnt->bntmhp",
                input.c_bntmhr,
                state_bnhpr,
                state_decay_bhnt
            );
            y_off_bntmhp
        };

        let y_bntmhp = y_lower_bntmhp + y_diag_bntmhp + y_off_bntmhp;
        assert_eq!(
            [batch, nchunks, chunk_tokens, mimo_rank, nheads, per_head_dim],
            y_bntmhp.dims()
        );
        assert_eq!(
            [batch, nheads, per_head_dim, state_rank],
            final_state_bhpr.dims()
        );

        (y_bntmhp, final_state_bhpr)
    }
}
