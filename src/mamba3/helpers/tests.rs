//! The Mamba-3 decode state update (both β and γ terms) and the single-SSD
//! boundary-β seed share [`mimo_outer_sum`]. These tests check the shared form
//! against the einsum that it stands for.
//!
//! [`build_v_with_mimo`] makes the MIMO value tensor of the forward and the
//! step. Its test compares it with the product of each element, computed on
//! the host.
//!
//! [`prefix_sum`] is the blocked scan that the cumulative rotation angle uses
//! instead of `Tensor::cumsum`. Its tests compare it against the
//! **definition**, computed on the host, so they stay valid if `cumsum`
//! changes. One cross-check against `cumsum` exists, and only that test
//! depends on `cumsum`.

use super::*;
use burn::module::Param;
use burn::tensor::{Distribution, FloatDType};
use burn_stack::utils::test_helpers::{dtype_tol, test_device};

/// `Σₘ v[m] ⊗ k[m]`, computed elementwise from host data: the definition that
/// the tensor form has to reproduce.
fn reference(v: &[f32], k: &[f32], dims: [usize; 4]) -> Vec<f32> {
    let [batch, mimo_rank, nheads, per_head_dim] = dims;
    let state_rank = k.len() / (batch * mimo_rank * nheads);
    let mut out = vec![0.0f32; batch * nheads * per_head_dim * state_rank];
    for b in 0..batch {
        for h in 0..nheads {
            for p in 0..per_head_dim {
                for r in 0..state_rank {
                    let mut acc = 0.0;
                    for m in 0..mimo_rank {
                        let vi = ((b * mimo_rank + m) * nheads + h) * per_head_dim + p;
                        let ki = ((b * mimo_rank + m) * nheads + h) * state_rank + r;
                        acc += v[vi] * k[ki];
                    }
                    out[((b * nheads + h) * per_head_dim + p) * state_rank + r] = acc;
                }
            }
        }
    }
    out
}

#[test]
fn mimo_outer_sum_matches_einsum() {
    let device = test_device();
    let (batch, nheads, per_head_dim, state_rank) = (2, 3, 4, 5);

    // `1` is the SISO shape that the block actually runs at. `3` exercises the
    // sum.
    for mimo_rank in [1, 3] {
        let v = Tensor::<4>::random(
            [batch, mimo_rank, nheads, per_head_dim],
            Distribution::Normal(0.0, 1.0),
            &device,
        );
        let k = Tensor::<4>::random(
            [batch, mimo_rank, nheads, state_rank],
            Distribution::Normal(0.0, 1.0),
            &device,
        );
        let v_host: Vec<f32> = v.to_data().try_into_vec_as().unwrap();
        let k_host: Vec<f32> = k.to_data().try_into_vec_as().unwrap();

        let want = reference(&v_host, &k_host, [batch, mimo_rank, nheads, per_head_dim]);

        // Both branches must reproduce the einsum: the broadcast SISO form is
        // only reachable at `mimo_rank == 1`, the matmul form at any rank.
        for siso in [true, false] {
            let got = mimo_outer_sum(v.clone(), k.clone(), siso);
            assert_eq!([batch, nheads, per_head_dim, state_rank], got.dims());

            let got_host: Vec<f32> = got.to_data().try_into_vec_as().unwrap();
            for (i, (g, w)) in got_host.iter().zip(want.iter()).enumerate() {
                assert!(
                    (g - w).abs() < dtype_tol(1e-5),
                    "mimo_rank={mimo_rank} siso_specialization={siso} idx={i}: {g} vs {w}"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// build_v_with_mimo — the MIMO value tensor
// ---------------------------------------------------------------------------

/// A fixed value in `[-1, 1]` for each index. So each product stays small and
/// exact enough in fp16.
fn fixed_values(len: usize, step: usize) -> Vec<f32> {
    (0..len).map(|i| ((i * step) % 13) as f32 / 6.0 - 1.0).collect()
}

/// `v[…, m, h, p] = x[…, h, p] · mimo_x[h, m, p]`, computed elementwise from
/// host data, with `lead` the product of the leading axes of `x`.
fn reference_v(x: &[f32], mimo_x: &[f32], lead: usize, dims_hmp: [usize; 3]) -> Vec<f32> {
    let [nheads, mimo_rank, per_head_dim] = dims_hmp;
    let mut out = vec![0.0f32; lead * mimo_rank * nheads * per_head_dim];
    for a in 0..lead {
        for m in 0..mimo_rank {
            for h in 0..nheads {
                for p in 0..per_head_dim {
                    let xi = (a * nheads + h) * per_head_dim + p;
                    let wi = (h * mimo_rank + m) * per_head_dim + p;
                    let oi = ((a * mimo_rank + m) * nheads + h) * per_head_dim + p;
                    out[oi] = x[xi] * mimo_x[wi];
                }
            }
        }
    }
    out
}

/// Checks [`build_v_with_mimo`] on `x` of shape `x_dims` (`[…, nheads,
/// per_head_dim]`) against [`reference_v`]. With no `mimo_x`, the result is
/// `x` with a unit rank axis before `nheads`.
fn check_build_v<const D: usize, const DP1: usize>(x_dims: [usize; D], mimo_rank: usize) {
    let device = test_device();
    let nheads = x_dims[D - 2];
    let per_head_dim = x_dims[D - 1];
    let lead: usize = x_dims[..D - 2].iter().product();
    let x_host = fixed_values(x_dims.iter().product(), 5);
    let w_host = fixed_values(nheads * mimo_rank * per_head_dim, 7);
    let x = Tensor::<1>::from_floats(x_host.as_slice(), &device).reshape(x_dims);
    let mimo_x_hmp = Tensor::<1>::from_floats(w_host.as_slice(), &device)
        .reshape([nheads, mimo_rank, per_head_dim]);

    let mut want_dims = [0usize; DP1];
    want_dims[..D - 2].copy_from_slice(&x_dims[..D - 2]);
    want_dims[D - 2..].copy_from_slice(&[mimo_rank, nheads, per_head_dim]);
    let got = build_v_with_mimo::<D, DP1>(x.clone(), Some(&mimo_x_hmp));
    assert_eq!(want_dims, got.dims());
    let got_host: Vec<f32> = got.to_data().try_into_vec_as().unwrap();
    let want = reference_v(&x_host, &w_host, lead, [nheads, mimo_rank, per_head_dim]);
    for (i, (g, w)) in got_host.iter().zip(want.iter()).enumerate() {
        assert!(
            (g - w).abs() < dtype_tol(1e-6),
            "x_dims={x_dims:?} mimo_rank={mimo_rank} idx={i}: {g} vs {w}"
        );
    }

    want_dims[D - 2] = 1;
    let got = build_v_with_mimo::<D, DP1>(x, None);
    assert_eq!(want_dims, got.dims());
    let got_host: Vec<f32> = got.to_data().try_into_vec_as().unwrap();
    let x_back: Vec<f32> = Tensor::<1>::from_floats(x_host.as_slice(), &device)
        .to_data()
        .try_into_vec_as()
        .unwrap();
    assert_eq!(x_back, got_host, "x_dims={x_dims:?}: the SISO arm changes x");
}

#[test]
fn build_v_with_mimo_matches_the_direct_product() {
    // Each axis has its own size, so a swapped axis fails the shape check.
    check_build_v::<4, 5>([2, 6, 4, 5], 3);
    check_build_v::<5, 6>([2, 6, 7, 4, 5], 3);
    check_build_v::<4, 5>([2, 6, 4, 5], 1);
}

// ---------------------------------------------------------------------------
// prefix_sum — the log-depth inclusive scan
// ---------------------------------------------------------------------------

/// `out[i] = Σ_{j ≤ i} data[j]` along `dim`, summed **sequentially** on the
/// host. This is the definition that [`prefix_sum`] has to reproduce. It does
/// not depend on `Tensor::cumsum`, so it stays valid if Burn ever drops,
/// deprecates or changes that op.
///
/// A row-major buffer collapses to `[outer, len, inner]` around the scanned
/// axis, which is all the indexing needs.
///
/// Also returns the **peak** of each prefix: the largest `|out|` along the
/// axis up to it (see [`prefix_tol`]).
fn reference_prefix_sum(data: &[f32], dims: &[usize], dim: usize) -> (Vec<f32>, Vec<f32>) {
    let outer: usize = dims[..dim].iter().product();
    let len = dims[dim];
    let inner: usize = dims[dim + 1..].iter().product();
    let mut out = data.to_vec();
    let mut peak = data.to_vec();
    for o in 0..outer {
        for i in 0..inner {
            let mut acc = 0.0f32;
            let mut top = 0.0f32;
            for k in 0..len {
                let idx = (o * len + k) * inner + i;
                acc += data[idx];
                top = top.max(acc.abs());
                out[idx] = acc;
                peak[idx] = top;
            }
        }
    }
    (out, peak)
}

/// How far a prefix may drift between two summation orders, given its `peak`:
/// the largest `|partial sum|` along the axis up to it.
///
/// It has to **scale with the magnitude**. Partial sums of standard normals
/// random-walk to `~√len`, and f32 carries ~1e-7 relative. So any constant
/// bound is a length away from flaking: `len = 2048` reaches ±60, where the
/// observed drift is ~1e-4.
///
/// The scale is the peak, not the prefix itself. A walk can return to a value
/// near `0` after ±45. The rounding of the partial sums on its way (the block
/// carries of the scan) is at ±45. The f16 spacing there is `0.03`.
///
/// A real scan defect is off by whole summands: `O(1)`, orders above either
/// term here. So the scaling loses nothing.
fn prefix_tol(peak: f32) -> f32 {
    dtype_tol(1e-4) + dtype_tol(1e-5) * peak.abs()
}

/// One `(shape, dim)` case, run both without a carry-in and with one. The
/// carry only shifts every output by a constant. So the same host reference
/// serves for both, after the check adds the carry to it.
fn check_prefix_sum<const D: usize, const DP1: usize>(dims: [usize; D], dim: usize) {
    let device = test_device();
    let t = Tensor::<D>::random(dims, Distribution::Normal(0.0, 1.0), &device);
    let host: Vec<f32> = t.to_data().try_into_vec_as().unwrap();
    let (want, peak) = reference_prefix_sum(&host, &dims, dim);

    // `init` is `t`'s shape with a single position on the scanned axis.
    let mut init_dims = dims;
    init_dims[dim] = 1;
    let init = Tensor::<D>::random(init_dims, Distribution::Normal(0.0, 1.0), &device);
    let init_host: Vec<f32> = init.to_data().try_into_vec_as().unwrap();
    let inner: usize = dims[dim + 1..].iter().product();

    for carried in [false, true] {
        let got = prefix_sum::<D, DP1>(t.clone(), dim, carried.then(|| init.clone()), None);
        assert_eq!(dims, got.dims(), "prefix_sum must preserve the shape");
        let got: Vec<f32> = got.to_data().try_into_vec_as().unwrap();

        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            // `init` repeats over the scanned axis: drop that axis from `i`.
            let carry = if carried {
                let (outer, within) = (i / (dims[dim] * inner), i % inner);
                init_host[outer * inner + within]
            } else {
                0.0
            };
            let want = w + carry;
            // The carry adds the same constant to every partial sum.
            assert!(
                (g - want).abs() < prefix_tol(peak[i] + carry.abs()),
                "dims={dims:?} dim={dim} carried={carried} idx={i}: {g} vs {want}"
            );
        }
    }
}

/// Asserts that `len` takes the blocked branch of [`prefix_sum`] with a
/// partial last block, so that the zero padding runs.
fn assert_padded(len: usize) {
    let block = scan_block(len);
    assert!(
        block < len && len % block != 0,
        "len = {len} (block {block}) takes no padding"
    );
}

/// The zero padding of [`prefix_sum`] takes the dtype of the input, not the
/// default dtype of the device. The input is bf16, the default dtype of no
/// build, at a length that pads. The increments are whole numbers, and each prefix
/// is at most 99, so every prefix is exact in bf16.
#[test]
#[cfg_attr(
    not(feature = "dev-f16"),
    ignore = "f16 build only: a half-precision check (a bf16 input)"
)]
fn the_padding_takes_the_dtype_of_the_input() {
    let device = test_device();
    let len = 100;
    assert_padded(len);
    let increments: Vec<f32> = (0..len).map(|i| (i % 3) as f32).collect();
    let t = Tensor::<1>::from_floats(increments.as_slice(), &device)
        .reshape([1, len, 1])
        .cast(FloatDType::BF16);
    let got = prefix_sum::<3, 4>(t, 1, None, None);
    assert_eq!(got.dtype(), burn::tensor::DType::BF16, "the dtype of the output");
    let got: Vec<f32> = got.into_data().try_into_vec_as().unwrap();
    let mut want = 0.0;
    for (i, (g, s)) in got.iter().zip(&increments).enumerate() {
        want += s;
        assert_eq!(*g, want, "position {i}");
    }
}

/// [`prefix_sum`] **is** the inclusive prefix sum, at every axis position, with
/// and without a carry-in.
///
/// The lengths cover the two regimes and three special cases:
///
/// - `≤ 16` takes the direct scan, and a longer length takes the blocked one.
/// - `17`/`100`/`999` are the cases whose last block is **partial**. An
///   off-by-one would be in the zero padding or in the final `narrow`.
/// - `1` is the degenerate no-op.
/// - `2048` is the order that the write axis reaches at `micro_steps = 8`, the
///   length that this function exists for.
#[test]
fn prefix_sum_matches_the_definition() {
    for len in [17, 100, 999] {
        assert_padded(len);
    }
    for len in [1, 2, 3, 5, 16, 17, 32, 100, 999] {
        // Scanned axis in the middle, as in the cumulative rotation angle.
        check_prefix_sum::<4, 5>([2, len, 3, 5], 1);
        // …first, and last (contiguous).
        check_prefix_sum::<2, 3>([len, 4], 0);
        check_prefix_sum::<3, 4>([3, 2, len], 2);
    }
    check_prefix_sum::<3, 4>([2, 2048, 3], 1);
}

/// Cross-check against the op that [`prefix_sum`] replaces.
///
/// The two associate their additions differently, so they agree to rounding,
/// not bit-for-bit. **This is the only test here that depends on `cumsum`. It
/// is the one to delete if Burn drops that op.**
#[test]
fn prefix_sum_matches_cumsum() {
    let device = test_device();
    for len in [1, 5, 64, 257] {
        let t = Tensor::<4>::random([2, len, 3, 5], Distribution::Normal(0.0, 1.0), &device);
        let want = t.clone().cumsum(1);
        let got = prefix_sum::<4, 5>(t, 1, None, None);
        let scale = want.clone().abs().max().into_scalar::<f32>();
        let d = burn_stack::utils::test_helpers::max_abs_diff(got, want);
        assert!(
            d < prefix_tol(scale),
            "prefix_sum disagrees with cumsum at len={len}: {d:.3e}"
        );
    }
}

/// The backward, against the definition: `∂/∂t[j] Σᵢ w[i]·out[i] = Σ_{i ≥ j} w[i]`.
///
/// In training, the gradient of the cumulative rotation angle goes through
/// this scan. So the gradient is as load-bearing as the value. The backward of
/// the blocked form also runs through a *different* graph from that of a
/// single scan. The graph of the blocked form has a reshape, two short scans
/// and a broadcast. The difference is more than a re-association.
///
/// `len = 100` is a partial last block. The scan on the circle has the same
/// gradient, because its reductions subtract detached multiples of the period.
#[test]
fn prefix_sum_gradient_matches_the_definition() {
    let device = test_device();
    let (batch, len, channels) = (2, 100, 3);
    assert_padded(len);

    let raw = Tensor::<3>::random(
        [batch, len, channels],
        Distribution::Normal(0.0, 1.0),
        &device,
    );
    // The suffix letters are the indices of the host check below: `j` is the
    // scanned position and `c` is the channel.
    let w_bjc = Tensor::<3>::random(
        [batch, len, channels],
        Distribution::Normal(0.0, 1.0),
        &device,
    );
    let w_host: Vec<f32> = w_bjc.to_data().try_into_vec_as().unwrap();

    for period in [None, Some(std::f32::consts::TAU)] {
        let p = Param::from_tensor(Tensor::from_inner(raw.clone()));
        let loss = einsum!(
            "bjc,bjc->",
            prefix_sum::<3, 4>(p.val(), 1, None, period),
            Tensor::from_inner(w_bjc.clone())
        );
        let grads = loss.backward();
        let got: Vec<f32> = p
            .val()
            .grad(&grads)
            .expect("grad through prefix_sum")
            .to_data()
            .try_into_vec_as()
            .unwrap();

        // Reverse-inclusive sum of `w_bjc` along the scanned axis.
        for b in 0..batch {
            for c in 0..channels {
                let (mut acc, mut peak) = (0.0f32, 0.0f32);
                for j in (0..len).rev() {
                    let idx = (b * len + j) * channels + c;
                    acc += w_host[idx];
                    peak = peak.max(acc.abs());
                    assert!(
                        (got[idx] - acc).abs() < prefix_tol(peak),
                        "period={period:?}: grad at (b={b}, j={j}, c={c}): {} vs {acc}",
                        got[idx]
                    );
                }
            }
        }
    }
}

/// `x − k·p` with `k` the nearest integer to `x/p`: the representative in
/// `[−p/2, p/2]`.
fn reduce_f64(x: f64, p: f64) -> f64 {
    x - (x / p).round() * p
}

/// On the circle, [`prefix_sum`] is the prefix sum **modulo the period**, and
/// its rounding does not grow with the length.
///
/// The increments drift (mean 2), so the plain prefix grows linearly and passes
/// `2.6·10⁵` at `len = 131072`, where the f32 spacing is `0.03`. The reference
/// sums in f64 on the host. The period is the f32 `2π` that the scan
/// subtracts, so the only difference left is rounding. The lengths use 0, 1, 2
/// and 3 levels of the recursive carry.
///
/// The SSD reads the angle **between** two positions: the rotation of the
/// state from one to the other. So the test compares differences over fixed
/// lags. The absolute angle also collects the rounding of every earlier block,
/// but both positions of a difference share that part, and it cancels. At a
/// fixed lag, one tolerance holds at every length: the worst is about `2·10⁻⁵`
/// at lag 1 and `3·10⁻⁴` at lag 1024. The plain scan (`period = None`) fails
/// the same check at `len = 5000` already (`10⁻³` at lag 1), because it rounds
/// each output at the size of the whole prefix.
///
/// Each output is also at most `π` plus one in-block prefix, whatever `len` is.
/// That bound is why the rounding stays small.
///
/// In f16, "small" is not small enough for the tolerance. With a mean
/// increment of 2, the in-block prefix reaches 50–220, and the carry-level
/// prefix reaches `17π`. There, the f16 spacing is 0.03–0.125, and the
/// tolerance (`dtype_tol(5e-4) ≈ 0.037`) is about one spacing. The f16 checks are
/// [`prefix_sum_on_the_circle_keeps_whole_turns_in_f16`] and
/// [`a_decode_wrap_keeps_whole_turns_in_f16`].
#[test]
#[cfg_attr(
    feature = "dev-f16",
    ignore = "f32 only: in f16, the outputs round at the size of the partial sums (up to 220), where the spacing is 0.03-0.125"
)]
fn prefix_sum_on_the_circle_matches_the_definition() {
    let device = test_device();
    let tau = std::f32::consts::TAU;
    let (batch, channels) = (2, 3);
    for len in [5, 100, 5000, 131072] {
        let t = Tensor::<3>::random(
            [batch, len, channels],
            Distribution::Normal(2.0, 3.0),
            &device,
        );
        let init = Tensor::<3>::random(
            [batch, 1, channels],
            Distribution::Uniform(-3.1, 3.1),
            &device,
        );
        let t_host: Vec<f32> = t.to_data().try_into_vec_as().unwrap();
        let init_host: Vec<f32> = init.to_data().try_into_vec_as().unwrap();
        let got: Vec<f32> = prefix_sum::<3, 4>(t, 1, Some(init), Some(tau))
            .to_data()
            .try_into_vec_as()
            .unwrap();

        let step_max = t_host.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        let bound = std::f32::consts::PI + scan_block(len) as f32 * step_max + 1e-3;
        let mut worst = [0.0f64; 3];
        for b in 0..batch {
            for c in 0..channels {
                let idx = |i: usize| (b * len + i) * channels + c;
                let mut want = vec![0.0f64; len];
                let mut acc = init_host[b * channels + c] as f64;
                for i in 0..len {
                    acc += t_host[idx(i)] as f64;
                    want[i] = acc;
                    assert!(
                        got[idx(i)].abs() <= bound,
                        "len={len}: |out| = {} passes the bound {bound}",
                        got[idx(i)].abs()
                    );
                }
                for (worst, lag) in worst.iter_mut().zip([1, 64, 1024]) {
                    for i in lag..len {
                        let got_d = got[idx(i)] as f64 - got[idx(i - lag)] as f64;
                        let want_d = want[i] - want[i - lag];
                        *worst = worst.max(reduce_f64(got_d - want_d, tau as f64).abs());
                    }
                }
            }
        }
        assert!(
            worst.iter().all(|w| *w < f64::from(dtype_tol(5e-4))),
            "len={len}: the angle over lags 1, 64, 1024 is off by {worst:?}"
        );
    }
}

/// In f16, the scan on the circle loses no part of a turn per block
/// ([`sub_periods`]): `4096` increments of `0.5` land within `0.1` of the
/// definition, at every position.
///
/// The increments and their in-block sums are exact in f16. So the error comes
/// only from the reductions of the block totals (`16 = 3·2π − 2.85`) and from
/// the carry-level prefix. With `2π` rounded to `6.28125`, each block total
/// would keep `3·1.9·10⁻³`, and the angle would be off by `0.63`.
#[test]
#[cfg_attr(
    not(feature = "dev-f16"),
    ignore = "f16 build only: a half-precision check (an f16 input)"
)]
fn prefix_sum_on_the_circle_keeps_whole_turns_in_f16() {
    let device = test_device();
    let tau = std::f32::consts::TAU;
    let len = 4096;
    assert!(scan_block(len) < len, "the length takes the blocked branch");
    let t = Tensor::<3>::full([1, len, 1], 0.5, &device).cast(FloatDType::F16);
    let got: Vec<f32> = prefix_sum::<3, 4>(t, 1, None, Some(tau))
        .to_data()
        .try_into_vec_as()
        .unwrap();
    let worst = got
        .iter()
        .enumerate()
        .map(|(i, &g)| reduce_f64(f64::from(g) - 0.5 * (i + 1) as f64, f64::from(tau)).abs())
        .fold(0.0, f64::max);
    assert!(worst < 0.1, "the angle is off by {worst} after {len} steps");
}

/// In f16, the wrap of the decode cache loses no part of a turn
/// ([`sub_periods`]): `4096` decode steps of `0.5`, each one
/// `wrap_angle(θ + 0.5)`, land within `0.02` of `4096·0.5 mod 2π`.
///
/// Each add is exact on the grid that the angle reaches, so the error comes
/// only from the 326 wraps. With `2π` rounded to `6.28125`, each wrap would
/// keep `1.9·10⁻³`, `0.63` in total. The two-part subtraction leaves about
/// `2·10⁻⁵` per wrap (its small part rounds to the f16 grid of the angle).
#[test]
#[cfg_attr(
    not(feature = "dev-f16"),
    ignore = "f16 build only: a half-precision check (an f16 input)"
)]
fn a_decode_wrap_keeps_whole_turns_in_f16() {
    use crate::mamba3::rotation::wrap_angle;
    let device = test_device();
    let steps = 4096;
    let mut angle = Tensor::<1>::zeros([1], &device).cast(FloatDType::F16);
    let mut worst = 0.0f64;
    for i in 1..=steps {
        angle = wrap_angle(angle + 0.5);
        let got: Vec<f32> = angle.to_data().try_into_vec_as().unwrap();
        let off = reduce_f64(f64::from(got[0]) - 0.5 * i as f64, std::f64::consts::TAU);
        worst = worst.max(off.abs());
    }
    assert!(worst < 0.02, "the angle is off by {worst} after {steps} steps");
}
