//! # Serial-over-chunks SSD (Mamba-3 double-SSD pathway)
//!
//! The MIMO-first chunkwise scan as a serial loop over chunks. Its structure
//! is that of the five Mamba-2 kernels ([`crate::mamba2::ssd::serial`]),
//! generalised over the `mimo_rank` axis. The `C·Bᵀ` product of K2 fuses the
//! chunk and rank axes into one length `L·M`. K3 and K5 take the unfused
//! operands, and K5 splits the fused `C·Bᵀ` again. **Both** the γ-pass and the
//! β-pass of the double-SSD decomposition use these kernels (the caller
//! pre-scales `v` by γ or β and shifts the β inputs).
//!
//! - **K1** [`k1_ssd_chunk_cumsum`](crate::mamba3::double_ssd::ssd::serial::k1_ssd_chunk_cumsum)
//!   — per-chunk cumulative `Δ·A` decays.
//! - **K2** [`k2_ssd_bmm`](crate::mamba3::double_ssd::ssd::serial::k2_ssd_bmm)
//!   — the intra-chunk `C·Bᵀ` block matmul (fused `L·M`, the layout that
//!   the single-SSD serial K5 also reads).
//! - **K3** [`k3_ssd_chunk_state`](crate::mamba3::double_ssd::ssd::serial::k3_ssd_chunk_state)
//!   — the end-state contribution of each chunk.
//! - **K4** [`k4_ssd_state_passing`](crate::mamba3::double_ssd::ssd::serial::k4_ssd_state_passing)
//!   — the serial inter-chunk scan.
//! - **K5** [`k5_ssd_chunk_scan`](crate::mamba3::double_ssd::ssd::serial::k5_ssd_chunk_scan)
//!   — adds the intra- and inter-chunk parts into `y`.
//!
//! The values and gradients are identical to those of [`minimal`]. SISO
//! (`mimo_rank = 1`) is the special case where the rank axes have size 1.
//! The gradients use plain autodiff.

#![allow(non_snake_case)]

use crate::mamba3::double_ssd::prelude::*;
use crate::mamba3::helpers;
use crate::standard_ssd;
use burn::prelude::*;
use burn::tensor::einsum;

impl Mamba3DoubleSsdInput {
    /// MIMO-first (Hybrid) Serial SSD.
    ///
    /// Implements K1-K5 with a sequential loop (K4) for the inter-chunk scan instead
    /// of the quadratic segsum approach in [`Self::double_ssd_minimal`].
    /// This is more memory-efficient for long sequences with many chunks.
    ///
    /// SISO (mimo_rank=1) is the special case where the rank axes have size 1.
    ///
    /// # Returns
    /// - `y_bntmhp`: `[batch, nchunks, chunk_tokens, mimo_rank, nheads, per_head_dim]`
    /// - `final_state_bhpr`: `[batch, nheads, per_head_dim, state_rank]`
    pub fn double_ssd_serial(self) -> (Tensor<6>, Tensor<4>) {
        let input = self;
        let [batch, nchunks, chunk_len, mimo_rank, nheads, per_head_dim] = input.v_bnlmhp.dims();
        let [.., state_rank] = input.b_bnlmhr.dims();
        let chunk_tokens = standard_ssd::chunk_tokens(chunk_len, input.read_stride);

        assert!(nchunks > 0, "sequence length must be at least 1");

        // ── K1: da_cumsum from da_bnlh ────────────────────────────────────────
        let (da_cumsum_bhnl, da_chunk_end_bhn) = k1_ssd_chunk_cumsum(input.da_bnlh.clone());
        assert_eq!([batch, nheads, nchunks, chunk_len], da_cumsum_bhnl.dims());
        assert_eq!([batch, nheads, nchunks], da_chunk_end_bhn.dims());

        // ── K2: CB matrix on fused tensors ────────────────────────────────────
        let cb_bnhTMLM: Tensor<5> = k2_ssd_bmm(input.c_bntmhr.clone(), input.b_bnlmhr.clone());
        assert_eq!(
            [
                batch,
                nchunks,
                nheads,
                chunk_tokens * mimo_rank,
                chunk_len * mimo_rank
            ],
            cb_bnhTMLM.dims()
        );

        // ── K3: intra-chunk state ─────────────────────────────────────────────
        let intra_chunk_state_bnhpr: Tensor<5> = k3_ssd_chunk_state(
            input.v_bnlmhp.clone(),
            input.b_bnlmhr.clone(),
            da_cumsum_bhnl.clone(),
        );
        assert_eq!(
            [batch, nchunks, nheads, per_head_dim, state_rank],
            intra_chunk_state_bnhpr.dims()
        );

        // ── K4: state passing (sequential loop) ───────────────────────────────
        let (chunk_input_state_bnhpr, final_state_bhpr): (Tensor<5>, Tensor<4>) =
            k4_ssd_state_passing(
                intra_chunk_state_bnhpr,
                da_chunk_end_bhn,
                input.initial_state_bhpr,
                input.resets,
                None,
            );
        assert_eq!(
            [batch, nchunks, nheads, per_head_dim, state_rank],
            chunk_input_state_bnhpr.dims()
        );
        assert_eq!(
            [batch, nheads, per_head_dim, state_rank],
            final_state_bhpr.dims()
        );

        // ── K5: MIMO chunk scan ───────────────────────────────────────────────
        let y_bntmhp: Tensor<6> = k5_ssd_chunk_scan(
            da_cumsum_bhnl,
            input.v_bnlmhp,
            input.c_bntmhr,
            cb_bnhTMLM,
            chunk_input_state_bnhpr,
            input.read_stride,
        );

        (y_bntmhp, final_state_bhpr)
    }
}

// ---------------------------------------------------------------------------
// K1 — chunk cumulative log-decay
// ---------------------------------------------------------------------------

/// Compute the intra-chunk cumulative log-decay and per-chunk decay totals.
///
/// # Arguments
/// - `da_bnlh`: pre-combined `Δ·A`, shape `[batch, nchunks, chunk_len, nheads]`
///
/// # Returns
/// - `da_cumsum_bhnl`: `[batch, nheads, nchunks, chunk_len]` — intra-chunk prefix sums
/// - `da_chunk_end_bhn`: `[batch, nheads, nchunks]` — last prefix sum per chunk (total decay)
pub fn k1_ssd_chunk_cumsum(da_bnlh: Tensor<4>) -> (Tensor<4>, Tensor<3>) {
    let [batch, nchunks, chunk_len, nheads] = da_bnlh.dims();
    // Permute to [batch, nheads, nchunks, chunk_len] for the cumsum along the last dim
    let da_bhnl: Tensor<4> = einsum!("bnlh->bhnl", da_bnlh);
    let da_cumsum_bhnl = da_bhnl.cumsum(3);
    assert_eq!([batch, nheads, nchunks, chunk_len], da_cumsum_bhnl.dims());

    let da_chunk_end_bhn: Tensor<3> = da_cumsum_bhnl
        .clone()
        .slice(s![.., .., .., -1]) // da_cumsum_end_bhn1
        .squeeze_dim(3); // da_cumsum_end_bhn
    assert_eq!([batch, nheads, nchunks], da_chunk_end_bhn.dims());

    (da_cumsum_bhnl, da_chunk_end_bhn)
}

// ---------------------------------------------------------------------------
// K2 — CB block matrix (C @ B^T on fused MIMO tensors)
// ---------------------------------------------------------------------------

/// Compute the intra-chunk CB matrix on fused (mimo_rank-into-chunk) tensors.
///
/// The two arguments carry the two axes of the chunk. These axes differ only
/// when `micro_steps > 1`. The **read** positions of the chunk (one per token)
/// index `C`, and its **write** positions (one per micro-step) index `B`. See
/// [the read axis](crate::mamba3::product).
///
/// # Arguments
/// - `c_bntmhr`: `[batch, nchunks, chunk_tokens, mimo_rank, nheads, state_rank]`
/// - `b_bnlmhr`: `[batch, nchunks, chunk_len, mimo_rank, nheads, state_rank]`
///
/// # Returns
/// - `cb_bnhTMLM`: `[batch, nchunks, nheads, chunk_tokens*mimo_rank, chunk_len*mimo_rank]`
pub fn k2_ssd_bmm(c_bntmhr: Tensor<6>, b_bnlmhr: Tensor<6>) -> Tensor<5> {
    let [batch, nchunks, chunk_tokens, mimo_rank, nheads, state_rank] = c_bntmhr.dims();
    let [.., chunk_len, _, _, _] = b_bnlmhr.dims();
    let read = chunk_tokens * mimo_rank;
    let fused = chunk_len * mimo_rank;

    // Fuse M into the chunk axes, because the result has the fused layout.
    // The axis of `C` is the *read* axis of the chunk, and the axis of `B` is
    // its *write* axis. They coincide unless `micro_steps > 1`.
    let c_bnTMhr = c_bntmhr.reshape([batch, nchunks, read, nheads, state_rank]);
    let b_bnLMhr = b_bnlmhr.reshape([batch, nchunks, fused, nheads, state_rank]);

    let cb_bnhTMLM: Tensor<5> = einsum!("bnThr,bnLhr->bnhTL", c_bnTMhr, b_bnLMhr);
    assert_eq!([batch, nchunks, nheads, read, fused], cb_bnhTMLM.dims());
    cb_bnhTMLM
}

// ---------------------------------------------------------------------------
// K3 — intra-chunk state (chunk-end state assuming zero initial state)
// ---------------------------------------------------------------------------

/// Compute the state at the end of each chunk, assuming a zero state at its start.
///
/// Uses the pre-scaled V tensor. This kernel does not scale by `dt·B`.
///
/// # Arguments
/// - `v_bnlmhp`: `[batch, nchunks, chunk_len, mimo_rank, nheads, per_head_dim]` — pre-scaled V
/// - `b_bnlmhr`: `[batch, nchunks, chunk_len, mimo_rank, nheads, state_rank]`
/// - `da_cumsum_bhnl`: `[batch, nheads, nchunks, chunk_len]`
///
/// # Returns
/// - `intra_chunk_state_bnhpr`: `[batch, nchunks, nheads, per_head_dim, state_rank]`
pub fn k3_ssd_chunk_state(
    v_bnlmhp: Tensor<6>,
    b_bnlmhr: Tensor<6>,
    da_cumsum_bhnl: Tensor<4>,
) -> Tensor<5> {
    let [batch, nchunks, _chunk_len, _mimo_rank, nheads, per_head_dim] = v_bnlmhp.dims();
    let [.., state_rank] = b_bnlmhr.dims();

    // Decay from each position to end of chunk
    let a_cumsum_last_bhn1 = da_cumsum_bhnl.clone().slice(s![.., .., .., -1]);
    let decay_bhnl = (a_cumsum_last_bhn1 - da_cumsum_bhnl).exp();

    // state = Σ_{l,m} decay · V ⊗ B. The decay goes first, so that no
    // (chunk_len, mimo_rank, per_head_dim, state_rank) product forms.
    let intra_chunk_state_bnhpr: Tensor<5> =
        einsum!("bhnl,bnlmhp,bnlmhr->bnhpr", decay_bhnl, v_bnlmhp, b_bnlmhr);
    assert_eq!(
        [batch, nchunks, nheads, per_head_dim, state_rank],
        intra_chunk_state_bnhpr.dims()
    );
    intra_chunk_state_bnhpr
}

// ---------------------------------------------------------------------------
// K4 — inter-chunk state scan (sequential loop)
// ---------------------------------------------------------------------------

/// Propagate the state across chunk boundaries using a sequential scan.
///
/// The walk is deliberate. `hₙ = dₙ·hₙ₋₁ + sₙ` has a **scalar** `dₙ`, so it is
/// the affine monoid `(d₁,s₁)∘(d₂,s₂) = (d₁d₂, d₂s₁+s₂)` and the whole stream
/// is equally one masked matmul. [`minimal`](super::minimal) uses that form
/// for it.
///
/// That form trades `3n` kernels for `O(n²)` work plus a
/// `(b, n, h) → (b, h, n)` round-trip. The kernels are the side that is
/// already free: in a real pass they queue behind GPU work. Swapping the two
/// moves `forward` by less than the run-to-run noise at 32 *and* 64 chunks
/// (CUDA, `d_model = 1024`, sequence 256 and 2048) and costs `train` ~2%.
/// Timed **alone**, the same swap looks like a 2× win on this kernel. That
/// measurement does not transfer.
///
/// This kernel is independent of MIMO rank. It operates on the
/// `[nheads, per_head_dim, state_rank]` state, which is already aggregated over
/// ranks.
///
/// # Arguments
/// - `intra_chunk_state_bnhpr`: `[batch, nchunks, nheads, per_head_dim, state_rank]`
/// - `da_chunk_end_bhn`: `[batch, nheads, nchunks]` — total log-decay per chunk
/// - `initial_state_bhpr`: `[batch, nheads, per_head_dim, state_rank]`
/// - `resets`: the chunks that start a new segment of a packed row
///   ([`crate::packing`]) and the origin state, or `None`. The state that
///   goes into such a chunk is its **start state**, as at the start of a
///   call from the origin. The select also stops the gradient to the state
///   before it.
/// - `seed_bnhpr`: the single-SSD boundary seed of each chunk (see
///   `Mamba3SingleSsdInput::seed_bnhpr`), or `None`. The start state of
///   chunk `c` is `origin + seedᶜ`. Without it, the start state is `origin`.
///   The call starts from `initial` either way.
///
/// # Returns
/// - `chunk_input_state_bnhpr`: `[batch, nchunks, nheads, per_head_dim, state_rank]`
/// - `final_state_bhpr`: `[batch, nheads, per_head_dim, state_rank]`
pub fn k4_ssd_state_passing(
    intra_chunk_state_bnhpr: Tensor<5>,
    da_chunk_end_bhn: Tensor<3>,
    initial_state_bhpr: Tensor<4>,
    resets: Option<crate::packing::SsdResets>,
    seed_bnhpr: Option<Tensor<5>>,
) -> (Tensor<5>, Tensor<4>) {
    let [batch, nchunks, nheads, per_head_dim, state_rank] = intra_chunk_state_bnhpr.dims();
    assert_eq!(
        [batch, nheads, per_head_dim, state_rank],
        initial_state_bhpr.dims()
    );
    let mut running_state_bhpr = initial_state_bhpr;

    let mut chunk_input_state_vec_bhpr = Vec::with_capacity(nchunks + 1);
    chunk_input_state_vec_bhpr.push(running_state_bhpr.clone());

    for i_chunk in 0..nchunks {
        // A chunk that starts a segment takes its start state
        // (`origin + seedᶜ`, or `origin`) in place of the carry.
        if let Some(resets) = &resets {
            let reset_bhpr = resets
                .reset_bn
                .clone()
                .slice(s![.., i_chunk])
                .reshape([batch, 1, 1, 1])
                .expand([batch, nheads, per_head_dim, state_rank]);
            let start_state_bhpr = match &seed_bnhpr {
                Some(seed_bnhpr) => {
                    resets.origin_bhpr.clone()
                        + seed_bnhpr.clone().narrow(1, i_chunk, 1).squeeze_dim::<4>(1)
                }
                None => resets.origin_bhpr.clone(),
            };
            running_state_bhpr = running_state_bhpr.mask_where(reset_bhpr, start_state_bhpr);
            *chunk_input_state_vec_bhpr.last_mut().unwrap() = running_state_bhpr.clone();
        }

        let intra_state_bhpr: Tensor<4> = intra_chunk_state_bnhpr
            .clone()
            .slice(s![.., i_chunk, .., .., ..]) // intra_chunk_state_b1hpr
            .squeeze_dim(1); // intra_state_bhpr

        let decay_bh = da_chunk_end_bhn
            .clone()
            .slice(s![.., .., i_chunk]) // da_chunk_end_bh1
            .squeeze_dim::<2>(2) // da_chunk_end_bh
            .exp();

        // Recurrence of the plant: h[n] = decay * h[n-1] + s[n]
        let decayed_state_bhpr: Tensor<4> = einsum!("bh,bhpr->bhpr", decay_bh, running_state_bhpr);
        running_state_bhpr = decayed_state_bhpr + intra_state_bhpr;
        chunk_input_state_vec_bhpr.push(running_state_bhpr.clone());
    }

    let final_state_bhpr = chunk_input_state_vec_bhpr.pop().unwrap();
    assert_eq!(
        [batch, nheads, per_head_dim, state_rank],
        final_state_bhpr.dims()
    );

    let chunk_input_state_bnhpr = Tensor::stack(chunk_input_state_vec_bhpr, 1);
    assert_eq!(
        [batch, nchunks, nheads, per_head_dim, state_rank],
        chunk_input_state_bnhpr.dims()
    );

    (chunk_input_state_bnhpr, final_state_bhpr)
}

// ---------------------------------------------------------------------------
// K5 — MIMO chunk scan (Y_diag + Y_off)
// ---------------------------------------------------------------------------

/// Compute the chunk output by combining the intra-chunk (diagonal) and
/// inter-chunk (off-diagonal) contributions.
///
/// The MIMO causal mask is the decay of the positions, the same for each pair
/// of ranks: `L_mimo[(t,m), (l,M)] = exp(cumA[row(t)] - cumA[l])` if
/// `row(t) >= l`, else 0.
///
/// This function applies no D skip: the caller adds it.
///
/// # Arguments
/// - `da_cumsum_bhnl`: `[batch, nheads, nchunks, chunk_len]`, base (not fused)
/// - `v_bnlmhp`: `[batch, nchunks, chunk_len, mimo_rank, nheads, per_head_dim]`
/// - `c_bntmhr`: `[batch, nchunks, chunk_tokens, mimo_rank, nheads, state_rank]`
///   (the read axis)
/// - `cb_bnhTMLM`: `[batch, nchunks, nheads, chunk_tokens·mimo_rank, chunk_len·mimo_rank]` from K2
/// - `chunk_input_state_bnhpr`: `[batch, nchunks, nheads, per_head_dim, state_rank]`
/// - `read_stride`: write positions per read position (`micro_steps`)
///
/// # Returns
/// - `y_bntmhp`: `[batch, nchunks, chunk_tokens, mimo_rank, nheads, per_head_dim]`
pub fn k5_ssd_chunk_scan(
    da_cumsum_bhnl: Tensor<4>,
    v_bnlmhp: Tensor<6>,
    c_bntmhr: Tensor<6>,
    cb_bnhTMLM: Tensor<5>,
    chunk_input_state_bnhpr: Tensor<5>,
    read_stride: usize,
) -> Tensor<6> {
    let [batch, nchunks, chunk_len, mimo_rank, nheads, per_head_dim] = v_bnlmhp.dims();
    let [.., chunk_tokens, _, _, _] = c_bntmhr.dims();
    let device = v_bnlmhp.device();

    // The base da_cumsum at the read positions the target axis needs.
    let da_cumsum_bhnt = helpers::read_positions::<4, 5>(da_cumsum_bhnl.clone(), 3, read_stride);

    // ── BLUE (Y_off): exp(cumA[t]) · C[t] · h[n-1] ─────────────────────
    // C·h is a sum over state_rank. The decay then scales it.
    let exp_da_bhnt = da_cumsum_bhnt.clone().exp();
    let blue_bntmhp: Tensor<6> = einsum!(
        "bntmhr,bnhpr,bhnt->bntmhp",
        c_bntmhr,
        chunk_input_state_bnhpr,
        exp_da_bhnt
    );

    // ── ORANGE (Y_diag): MIMO causal decay matrix · CB @ V ────────────────────
    //
    // The decay of the positions is the same for each pair of ranks:
    // diff[(t,m), (l,M)] = cumA[row(t)] - cumA[l]
    //
    // MIMO causal neg-inf mask: −∞ where l > row(t) (source strictly ahead of target in time).
    // `triu(1)` keeps the diagonal: the double-SSD sum includes the same
    // position, unlike the single-SSD one.
    let decay_bhntl = {
        let target_bhnt1: Tensor<5> = da_cumsum_bhnt.unsqueeze_dim(4);
        let source_bhn1l: Tensor<5> = da_cumsum_bhnl.unsqueeze_dim(3);
        let neg_inf_111tl =
            helpers::read_causal_mask(chunk_len, read_stride, 1, &device).unsqueeze::<5>();
        (target_bhnt1 - source_bhn1l + neg_inf_111tl).exp()
    };

    // K2 gives CB in the fused layout. The split gives the target position
    // `t`, the read rank `m`, the source position `l` and the write rank `M`.
    let cb_bnhtmlM =
        cb_bnhTMLM.reshape([batch, nchunks, nheads, chunk_tokens, mimo_rank, chunk_len, mimo_rank]);
    // The mask scales CB, and the product with V sums over `l` and `M`.
    let orange_bntmhp: Tensor<6> =
        einsum!("bnhtmlM,bhntl,bnlMhp->bntmhp", cb_bnhtmlM, decay_bhntl, v_bnlmhp);

    let y_bntmhp = blue_bntmhp + orange_bntmhp;
    assert_eq!(
        [batch, nchunks, chunk_tokens, mimo_rank, nheads, per_head_dim],
        y_bntmhp.dims()
    );

    y_bntmhp
}
