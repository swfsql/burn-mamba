//! ## The Chunkwise SSD Algorithm
//!
//! In training (and prefill), a naive sequential recurrence cannot use GPU
//! tensor cores. The **chunkwise SSD algorithm** (§4 of the paper) can. It
//! splits the sequence into chunks of length `chunk_len` and computes four
//! steps:
//!
//! ```text
//!   Step 1  (intra-chunk, quadratic form)   →  Y_diag
//!   Step 2  (input → chunk state)           →  state_bnhpr
//!   Step 3  (inter-chunk state scan)        →  state_bnhpr, final_state
//!   Step 4  (chunk state → output)          →  Y_off
//!
//!   Y = Y_diag + Y_off
//! ```
//!
//! Steps 1, 2 and 4 are fully parallel across chunks and use batched matrix
//! multiplications (on tensor cores). Step 3 is a short scan over
//! `sequence/chunk_len` elements, not `sequence`.

use crate::mamba2::prelude::*;
use burn_stack::modules::{sanity as san, segsum};
use burn::prelude::*;
use burn::tensor::einsum;

impl Mamba2SsdInput {
    // -----------------------------------------------------------------------
    // chunked_selective_scan
    // -----------------------------------------------------------------------

    /// Minimal chunkwise SSD algorithm.
    ///
    /// The four-step decomposition of the semiseparable matrix multiplication
    /// in §4 of the paper. The caller already padded the sequence into
    /// `nchunks = sequence/chunk_len` chunks of length `chunk_len`.
    ///
    /// ## The four steps
    ///
    /// ### Step 1 — Intra-chunk outputs (Y_diag)
    ///
    /// In each chunk, compute the output as if the initial state were
    /// zero. This is the *quadratic attention form* of the plant, on a
    /// window of `chunk_len` tokens (§4.1):
    ///
    /// ```text
    ///   Y_diag[n] = (L[n] ∘ C[n] B[n]ᵀ) · X[n]
    /// ```
    ///
    /// where `L[n]` is the chunk_len×chunk_len 1-semiseparable mask of chunk n.
    /// This step is a batched GEMM (on tensor cores).
    ///
    /// ### Step 2 — Chunk state (state_bnhpr)
    ///
    /// Compute the final state of each chunk, from a zero initial state
    /// (§4.1, Eq. 20):
    ///
    /// ```text
    ///   s[n] = Σ_{t ∈ chunk n}  exp(A_cum[end] - A_cum[t]) · B̄[t] · x[t]ᵀ
    /// ```
    ///
    /// This is also a batched GEMM, fully parallel across chunks.
    ///
    /// ### Step 3 — Inter-chunk state scan (state passing)
    ///
    /// Carry the true state across chunk boundaries with the
    /// recurrence (§4.1, Eq. 22):
    ///
    /// ```text
    ///   h[n] = Ā[n]_chunk · h[n-1] + s[n]
    /// ```
    ///
    /// where `Ā[n]_chunk = exp(Σ_{t ∈ chunk n} Δₜ · A)` is the cumulative
    /// decay over the whole chunk. This step is one batched matrix
    /// multiplication with the 1-semiseparable inter-chunk decay matrix (the
    /// same `segsum` trick, now over chunks). The scan has length
    /// `nchunks = sequence/chunk_len`, not `sequence`, so its cost is small
    /// for typical chunk sizes.
    ///
    /// ### Step 4 — State-to-output (Y_off)
    ///
    /// For each chunk n, compute the contribution of the true initial state
    /// `h[n-1]` to the outputs in that chunk (§4.1, Eq. 23):
    ///
    /// ```text
    ///   Y_off[n, t] = C[n, t]ᵀ · exp(A_cum[t]) · h[n-1]
    /// ```
    ///
    /// This is again a batched GEMM.
    ///
    /// ### Final output (with D skip-connection)
    ///
    /// ```text
    ///   Y = Y_diag + Y_off + D · X
    /// ```
    #[allow(non_snake_case)]
    pub fn ssd_minimal(self) -> (Tensor<5>, Tensor<4>) {
        let input = self;
        let [batch, nchunks, chunk_len, nheads, per_head_dim] = input.x_bnlhp.dims();
        let [.., state_rank] = input.b_bnlhr.dims();
        let device = &input.x_bnlhp.device();

        assert!(nchunks >= 1, "sequence must be non-empty");
        assert!(chunk_len > 0, "chunk_len must be positive");

        // ── Compute discretised parameters ────────────────────────────────────
        // Ā = exp(Δ · A)   kept in log-space as  a_bnlh = Δ · A  (negative)
        // B̄ = Δ · B        (Euler approximation)

        // B/C are already GQA-expanded to per-head.
        let c_bnlhr = input.c_bnlhr.clone();

        // B̄ₜ = Δₜ · Bₜ
        let delta_b_bnlhr: Tensor<5> =
            einsum!("bnlh,bnlhr->bnlhr", input.dt_bnlh.clone(), input.b_bnlhr.clone());
        assert_eq!(
            [batch, nchunks, chunk_len, nheads, state_rank],
            delta_b_bnlhr.dims()
        );
        san(&delta_b_bnlhr);

        // Ā in log-space: a = Δₜ · A, in the (batch, nheads, nchunks, chunk_len) layout.
        let a_bhnl: Tensor<4> = einsum!("bnlh,h->bhnl", input.dt_bnlh.clone(), input.a_decay_h.clone());
        assert_eq!([batch, nheads, nchunks, chunk_len], a_bhnl.dims());
        san(&a_bhnl);

        // Cumulative sum of log-decays within each chunk.
        // a_cumsum_bhnl[b, h, n, t] = Σ_{k=0..t} Δ_{n,k} · A
        // This is the log of the cumulative decay from the start of the chunk
        // to position t (inclusive).
        let a_cumsum_bhnl = a_bhnl.clone().cumsum(3);
        assert_eq!([batch, nheads, nchunks, chunk_len], a_cumsum_bhnl.dims());
        san(&a_cumsum_bhnl);

        // =============================================================
        // STEP 1: Intra-chunk outputs (diagonal blocks, Y_diag)
        // =============================================================
        //
        // For each chunk n, compute Y_diag[n] = (L[n] ∘ C[n] B[n]ᵀ) · X[n]
        // where L[n] ∈ ℝ^{chunk_len×chunk_len} is the 1-semiseparable mask for the chunk.
        //
        // L[n]_{i,j} = exp(Σ_{k=j+1..i} a_{n,k})  for i ≥ j
        //            = exp(a_cumsum[n,i] - a_cumsum[n,j])   (using segsum trick)
        //
        // Two contractions (target position `t`, source position `l`):
        //   (a) C[n] · B[n]ᵀ, a sum over state_rank                 → CB
        //   (b) (L[n] ∘ CB) · X[n], a sum over the source position  → Y_diag
        let y_diag_bnlhp = {
            // (a) C[n] · B[n]ᵀ
            let cb_bnhll: Tensor<5> = einsum!("bnthr,bnlhr->bnhtl", c_bnlhr.clone(), delta_b_bnlhr.clone());
            assert_eq!(
                [batch, nchunks, nheads, chunk_len, chunk_len],
                cb_bnhll.dims()
            );
            san(&cb_bnhll);

            // (b) The 1-SS mask L, then the masked CB times X.
            //     L = exp(segsum(a_bhnl))
            //     Lᵢⱼ = exp(a_cumsum[n,i] - a_cumsum[n,j])  (Eq. 4–5)
            let l_bhnll = segsum(a_bhnl.clone()).exp();
            assert_eq!(
                [batch, nheads, nchunks, chunk_len, chunk_len],
                l_bhnll.dims()
            );
            san(&l_bhnll);

            let y_diag_bnlhp: Tensor<5> =
                einsum!("bnhtl,bhntl,bnlhp->bnthp", cb_bnhll, l_bhnll, input.x_bnlhp.clone());
            san(&y_diag_bnlhp);
            y_diag_bnlhp
        };
        assert_eq!(
            [batch, nchunks, chunk_len, nheads, per_head_dim],
            y_diag_bnlhp.dims()
        );

        // =============================================================
        // STEP 2: Compute chunk state (input → state)
        // =============================================================
        //
        // For each chunk n, compute the state at the end of the chunk,
        // from a zero initial state (Eq. 20):
        //
        //   s[n] = Σ_{t ∈ [0, chunk_len)} exp(a_cumsum[n,-1] - a_cumsum[n,t]) · B̄[n,t] · x[n,t]ᵀ
        //
        // Equivalently:
        //   decay_state[n, t] = exp(a_cum_last[n] - a_cum[n, t])
        //   s[n] = Σₜ  decay_state[n, t] · x[n, t]ᵀ · B̄[n, t]     (outer product over per_head_dim and state_rank)
        //
        // This is a batched GEMM, fully parallel across n and b.
        let state_bnhpr = {
            // Decay from each position t to the end of the chunk:
            //   decay_state[n, t] = exp(a_cum[n, chunk_len-1] - a_cum[n, t])
            let a_cumsum_last_bhn1 = a_cumsum_bhnl.clone().slice(s![.., .., .., -1]);
            assert_eq!([batch, nheads, nchunks, 1], a_cumsum_last_bhn1.dims());

            let decay_state_bhnl = (a_cumsum_last_bhn1 - a_cumsum_bhnl.clone()).exp();
            assert_eq!([batch, nheads, nchunks, chunk_len], decay_state_bhnl.dims());
            san(&decay_state_bhnl);

            // The decay scales x. Then the sum over chunk_len of the outer
            // product with B̄ gives s[n]. The decay goes first, so that no
            // (chunk_len, per_head_dim, state_rank) product forms.
            einsum!("bhnl,bnlhp,bnlhr->bnhpr", decay_state_bhnl, input.x_bnlhp.clone(), delta_b_bnlhr)
        };
        assert_eq!(
            [batch, nchunks, nheads, per_head_dim, state_rank],
            state_bnhpr.dims()
        );
        san(&state_bnhpr);

        // =============================================================
        // STEP 3: Inter-chunk state scan (state passing)
        // =============================================================
        //
        // Carry the state across chunk boundaries. The recurrence is
        //
        //   h[n] = Ā_chunk[n] · h[n-1] + s[n]     (Eq. 22)
        //
        // where Ā_chunk[n] = exp(Σ_{t ∈ chunk n} Δₜ · A) = exp(a_cum[n, chunk_len-1]).
        //
        // The unrolled recurrence has the same matrix form as Step 1, at the
        // chunk level. Each new state is a weighted sum of all previous chunk
        // states. The same 1-SS segsum trick applies, over the nchunks axis.
        //
        // The result is `new_state[n]`, the true state entering chunk n,
        // for n ∈ {0, ..., nchunks-1}, plus the final state after all chunks.
        let (state_bnhpr, final_state_bhpr) = {
            // Prepend the initial state h₀ to the array of chunk state.
            let initial_state_b1hpr = input.initial_state_bhpr.unsqueeze_dim(1);
            assert_eq!(
                [batch, 1, nheads, per_head_dim, state_rank],
                initial_state_b1hpr.dims()
            );
            san(&initial_state_b1hpr);

            let state_bNhpr = Tensor::cat(vec![initial_state_b1hpr, state_bnhpr], 1);
            assert_eq!(
                [batch, 1 + nchunks, nheads, per_head_dim, state_rank],
                state_bNhpr.dims()
            );

            // Build the inter-chunk decay matrix using segsum.
            // a_cum_last[n] = Σ_{t ∈ chunk n} Δₜ · A   (the total log-decay of chunk n)
            let a_cumsum_last_bhn = a_cumsum_bhnl
                .clone()
                .slice(s![.., .., .., -1]) // a_cumsum_bhn1
                .squeeze_dim(3); // a_cumsum_bhn
            assert_eq!([batch, nheads, nchunks], a_cumsum_last_bhn.dims());

            // Prepend a zero for the initial state (no decay before chunk 0).
            let a_chunk_pad_bhN = Tensor::cat(
                vec![
                    Tensor::zeros(Shape::new([batch, nheads, 1]), device),
                    a_cumsum_last_bhn,
                ],
                2,
            );
            assert_eq!([batch, nheads, 1 + nchunks], a_chunk_pad_bhN.dims());

            // 1-SS inter-chunk decay matrix.
            //   decay_chunk[i, j] = exp(Σ_{k=j+1..i} a_cum_last[k])  (i ≥ j)
            // Row i times the state vector gives the true state
            // entering chunk i.
            let decay_chunk_bhNN = segsum(a_chunk_pad_bhN).exp();
            assert_eq!(
                [batch, nheads, 1 + nchunks, 1 + nchunks],
                decay_chunk_bhNN.dims()
            );
            san(&decay_chunk_bhNN);

            // Target chunk `K`, source chunk `N`.
            let new_state_bNhpr: Tensor<5> = einsum!("bhKN,bNhpr->bKhpr", decay_chunk_bhNN, state_bNhpr);
            assert_eq!(
                [batch, 1 + nchunks, nheads, per_head_dim, state_rank],
                new_state_bNhpr.dims()
            );
            san(&new_state_bNhpr);

            // Slice to get:
            //   state[0..nchunks]  — the initial state entering each chunk
            //   state[nchunks]     — the final state after the last real token
            //
            // In a padded sequence, the padded positions are identity updates
            // (Δ=0 ⇒ Ā=1, B̄=0). The state goes through the pad unchanged, so
            // `state[nchunks]` is the correct final state.
            let state_bnhpr = new_state_bNhpr
                .clone()
                .slice(s![.., 0..nchunks, .., .., ..]);
            let final_state_bhpr = new_state_bNhpr
                .slice(s![.., nchunks, .., .., ..])
                .squeeze_dim(1);

            (state_bnhpr, final_state_bhpr)
        };
        assert_eq!(
            [batch, nchunks, nheads, per_head_dim, state_rank],
            state_bnhpr.dims()
        );
        assert_eq!(
            [batch, nheads, per_head_dim, state_rank],
            final_state_bhpr.dims()
        );

        // =============================================================
        // STEP 4: State-to-output contribution (Y_off)
        // =============================================================
        //
        // For each chunk n, compute the contribution of the true initial state
        // h[n-1] to the outputs in that chunk (Eq. 23):
        //
        //   Y_off[n, t] = C[n, t]ᵀ · exp(a_cumsum[n, t]) · h[n-1]
        //               = exp(a_cum[n,t]) · (C[n,t]ᵀ · h[n-1])
        //
        // where the scalar `exp(a_cum[n,t])` is the cumulative decay from the
        // start of the chunk to position t.
        //
        // C[n] · h[n-1]ᵀ is a sum over state_rank. The decay then scales it.
        let y_off_bnlhp = {
            // exp(a_cumsum[n, t]): decay from start of chunk to position t.
            let state_decay_out_bhnl = a_cumsum_bhnl.exp();
            assert_eq!(
                [batch, nheads, nchunks, chunk_len],
                state_decay_out_bhnl.dims()
            );
            san(&state_decay_out_bhnl);

            let y_off_bnlhp: Tensor<5> =
                einsum!("bnlhr,bnhpr,bhnl->bnlhp", c_bnlhr, state_bnhpr, state_decay_out_bhnl);
            san(&y_off_bnlhp);
            y_off_bnlhp
        };
        assert_eq!(
            [batch, nchunks, chunk_len, nheads, per_head_dim],
            y_off_bnlhp.dims()
        );

        // ── Combine Y_diag and Y_off ──────────────────────────────────────────
        let y_bnlhp = y_diag_bnlhp + y_off_bnlhp;
        san(&y_bnlhp);

        // ── D skip connection ─────────────────────────────────────────────────
        // yₜ += D · xₜ
        // D is a per-head scalar, broadcast over batch, sequence, and per_head_dim.
        let skip_bnlhp: Tensor<5> = einsum!("h,bnlhp->bnlhp", input.d_h, input.x_bnlhp);
        let y_bnlhp = y_bnlhp + skip_bnlhp;
        san(&y_bnlhp);

        (y_bnlhp, final_state_bhpr)
    }
}
