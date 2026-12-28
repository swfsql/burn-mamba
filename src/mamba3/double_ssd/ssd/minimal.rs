//! ## The Chunkwise MIMO-SSD Algorithm (the `Minimal` SSD path, by segsum)
//!
//! In training (and prefill), a naive sequential recurrence cannot use GPU
//! tensor cores. The **chunkwise SSD algorithm** can. It splits the sequence
//! into chunks of length `chunk_len` and computes four steps.
//!
//! ```text
//!   Step 1  (intra-chunk, MIMO quadratic form)  →  Y_diag   [batch, nchunks, chunk_len, mimo_rank, nheads, per_head_dim]
//!   Step 2  (input → chunk state)               →  state    [batch, nchunks, nheads, per_head_dim, state_rank]
//!   Step 3  (inter-chunk state scan)            →  state    [batch, nchunks, nheads, per_head_dim, state_rank], final_state
//!   Step 4  (chunk state → output)              →  Y_off    [batch, nchunks, chunk_len, mimo_rank, nheads, per_head_dim]
//!
//!   Y = Y_diag + Y_off
//! ```
//!
//! The MIMO causal mask `LM_mimo[i,j] = exp(cumA[i//m] - cumA[j//m])` for
//! `i//m >= j//m` lets all `mimo_rank` ranks at the same position attend to
//! each other, and keeps the causal order across positions. The code keeps
//! the position and rank axes apart, so the mask is the decay of the
//! positions, `exp(cumA[t] - cumA[l])` for `t >= l`, the same for each pair
//! of ranks. (At `read_stride > 1` the Y shapes use `chunk_tokens` rows, not
//! `chunk_len`.)

use crate::mamba3::double_ssd::prelude::*;
use crate::mamba3::helpers;
use crate::standard_ssd;
use burn_stack::modules::segsum;
use burn::prelude::*;
use burn::tensor::einsum;

impl Mamba3DoubleSsdInput {
    /// MIMO-first chunkwise SSD — the `Minimal` SSD path (segsum).
    ///
    /// The four-step decomposition for the MIMO (double-ssd) trapezoidal
    /// recurrence. SISO (mimo_rank=1) is the degenerate case where the rank
    /// axes have size 1.
    ///
    /// This function applies no D skip: the caller adds it.
    ///
    /// # Shapes
    /// - input: see [`Mamba3DoubleSsdInput`]
    /// - output.0 `y_bntmhp`:       `[batch, nchunks, chunk_tokens, mimo_rank, nheads, per_head_dim]`
    /// - output.1 `final_state_bhpr`: `[batch, nheads, per_head_dim, state_rank]`
    #[allow(non_snake_case)]
    pub fn double_ssd_minimal(self) -> (Tensor<6>, Tensor<4>) {
        let input = self;
        let [batch, nchunks, chunk_len, mimo_rank, nheads, per_head_dim] = input.v_bnlmhp.dims();
        let [.., state_rank] = input.b_bnlmhr.dims();
        let device = &input.v_bnlmhp.device();
        let read_stride = input.read_stride;
        let chunk_tokens = standard_ssd::chunk_tokens(chunk_len, read_stride);

        assert!(nchunks >= 1, "sequence must be non-empty");
        assert!(chunk_len > 0, "chunk_len must be positive");

        // Base per-position cumulative log-decay
        let a_bhnl: Tensor<4> = einsum!("bnlh->bhnl", input.da_bnlh.clone());
        let a_cumsum_bhnl = a_bhnl.clone().cumsum(3);

        // =============================================================
        // STEP 1: Intra-chunk outputs (Y_diag)
        //
        // Y_diag[n] = (L_mimo[n] ∘ C[n] B[n]ᵀ) · V[n]
        // note: L here is the L of the Mamba-3 paper, not chunk_len.
        //
        // The target position `t` and read rank `m` index C, the source
        // position `l` and write rank `M` index B and V. The decay of the
        // positions is the same for each pair of ranks:
        // L_mimo[(t,m), (l,M)] = exp(cumA[t] - cumA[l]) if t >= l, else 0
        // =============================================================
        let y_diag_bntmhp = {
            // The causal decay over (read position, write source): `segsum`'s
            // rectangular counterpart, which is what it *is* at `read_stride = 1`.
            // l_base_bhntl[i,j] = exp(cumA[row(i)] - cumA[j]) if row(i) >= j, else 0
            let l_base_bhntl = {
                let row: Tensor<5> =
                    helpers::read_positions::<4, 5>(a_cumsum_bhnl.clone(), 3, read_stride)
                        .unsqueeze_dim(4); // [..., t, 1]
                let col: Tensor<5> = a_cumsum_bhnl.clone().unsqueeze_dim(3); // [..., 1, l]
                let neg_inf =
                    helpers::read_causal_mask(chunk_len, read_stride, 1, device).unsqueeze::<5>();
                (row - col + neg_inf).exp()
            };

            // C·Bᵀ is a sum over state_rank. The mask then scales it, and the
            // product with V sums over the source position and the write rank.
            let y_diag_bntmhp: Tensor<6> = einsum!(
                "bntmhr,bnlMhr,bhntl,bnlMhp->bntmhp",
                input.c_bntmhr.clone(),
                input.b_bnlmhr.clone(),
                l_base_bhntl,
                input.v_bnlmhp.clone()
            );
            y_diag_bntmhp
        };

        // =============================================================
        // STEP 2: Chunk state (input → state, zero initial state)
        //
        // s[n] = Σ_{l,m} exp(cumA[n,-1] - cumA[n,l]) · V[n,l,m] · B[n,l,m]ᵀ
        //      (outer product over per_head_dim and state_rank)
        // =============================================================
        let state_bnhpr = {
            // Decay from each position to the end of the chunk:
            let a_cumsum_last_bhn1 = a_cumsum_bhnl.clone().slice(s![.., .., .., -1]);
            let decay_bhnl = (a_cumsum_last_bhn1 - a_cumsum_bhnl.clone()).exp();

            // The decay goes first, so that no
            // (chunk_len, mimo_rank, per_head_dim, state_rank) product forms.
            let state_bnhpr: Tensor<5> = einsum!(
                "bhnl,bnlmhp,bnlmhr->bnhpr",
                decay_bhnl,
                input.v_bnlmhp,
                input.b_bnlmhr
            );
            state_bnhpr
        };

        // =============================================================
        // STEP 3: Inter-chunk state scan (state passing via segsum)
        //
        // h[n] = Ā_chunk[n] · h[n-1] + s[n]
        // =============================================================
        let (state_bnhpr, final_state_bhpr) = {
            let initial_state_b1hpr = input.initial_state_bhpr.unsqueeze_dim(1);

            // Prepend initial state: [batch, 1+nchunks, nheads, per_head_dim, state_rank]
            let state_bNhpr = Tensor::cat(vec![initial_state_b1hpr, state_bnhpr], 1);

            // Per-chunk cumulative decay (last position of each chunk)
            let a_cumsum_last_bhn: Tensor<3> = a_cumsum_bhnl
                .clone()
                .slice(s![.., .., .., -1]) // a_cumsum_last_bhn1
                .squeeze_dim(3); // a_cumsum_last_bhn
            // Prepend zero for the initial state (no decay before chunk 0):
            let a_chunk_pad_bhN = Tensor::cat(
                vec![Tensor::zeros([batch, nheads, 1], device), a_cumsum_last_bhn],
                2,
            ); // [batch, nheads, 1+nchunks]

            // Inter-chunk decay matrix via segsum: [batch, nheads, 1+nchunks, 1+nchunks]
            let decay_chunk_bhNN = segsum::<3, 4>(a_chunk_pad_bhN).exp();

            // Target chunk `K`, source chunk `N`.
            let new_state_bNhpr: Tensor<5> =
                einsum!("bhKN,bNhpr->bKhpr", decay_chunk_bhNN, state_bNhpr);

            // Split: chunk input states [0..n], final state [n]
            let new_state_bnhpr = new_state_bNhpr
                .clone()
                .slice(s![.., 0..nchunks, .., .., ..]);
            let last_state_bhpr: Tensor<4> = new_state_bNhpr
                .slice(s![.., nchunks, .., .., ..]) // new_state_b1hpr
                .squeeze_dim(1); // last_state_bhpr

            (new_state_bnhpr, last_state_bhpr)
        };

        // =============================================================
        // STEP 4: State-to-output (Y_off)
        //
        // Y_off[n, t, m] = C[n, t, m]ᵀ · exp(cumA[t]) · h[n-1]
        // =============================================================
        let y_off_bntmhp = {
            // The decay from the start of the chunk to each read position.
            let state_decay_bhnt =
                helpers::read_positions::<4, 5>(a_cumsum_bhnl, 3, read_stride).exp();

            // C·h is a sum over state_rank. The decay then scales it.
            let y_off_bntmhp: Tensor<6> = einsum!(
                "bntmhr,bnhpr,bhnt->bntmhp",
                input.c_bntmhr,
                state_bnhpr,
                state_decay_bhnt
            );
            y_off_bntmhp
        };

        let y_bntmhp = y_diag_bntmhp + y_off_bntmhp;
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
