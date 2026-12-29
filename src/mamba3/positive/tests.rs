//! The positive systems, from the log-semiring primitive up to the block.
//!
//! 1. **The scan**: `lse` is exact beside [`LOG_ZERO`] and splits a tie. The
//!    doubling [`scan::prefix`] is the sequential [`scan::fold`], in values and
//!    gradients. The projective read ignores a common shift.
//! 2. **The members against their textbook recursions**, in f64:
//!    - The gain is the covariance-form Kalman filter, and `η/Λ` is its mean.
//!      Under a trapezoid, the gain is the recurrence of the plant on ones.
//!    - The register is the hard max-plus recursion to within `ln(t + 1)`.
//! 3. **The invariants that the design needs**:
//!    - the confidence ceiling,
//!    - a decay that only ever adds forgetting,
//!    - Birkhoff's contraction rate,
//!    - finite gradients where a mass underflows (f32 and f16).
//! 4. **The block**:
//!    - It is stock at `κ = 0` / `e = 0`, with live gradients into the join
//!      (the out-norm on or off). Its gradients are finite when the `Δ` of a
//!      head vanishes.
//!    - The `D` port of the register adds `c·e` to each mimo rank, against a
//!      host reference.
//!    - `forward` ≡ `step` ≡ the other pathway ≡ a split prefill ≡ the other
//!      SSD path, on outputs, every cache field and gradients. This holds
//!      across the lattice that the two systems have to commute with (tap
//!      patterns, micro-steps, rotation kinds, MIMO, the out-norm).
//!    - The fields survive a no-grad region.
//!    - The widths of the in-projection agree with the Muon plan.

use super::kalman::{self, GainInput, LogMasses};
use super::scan::{self, Affine, Mobius};
use super::{Gain, LOG_ZERO, Tropical};
use crate::mamba3::cache::Mamba3Cache;
use crate::mamba3::in_proj_layout::GroupKey;
use crate::mamba3::mamba3::{Mamba3, Mamba3Config};
use crate::mamba3::rotation::RotationKind;
use crate::mamba3::scan_options::Mamba3ScanOptions;
use crate::mamba3::spec::Mamba3Spec;
use crate::mamba3::tap_pattern::TapPattern;
use crate::ssd_path::SsdPath;
use burn::module::Param;
use burn::nn::Linear;
use burn::prelude::*;
use burn::tensor::{DType, Distribution, einsum};
use burn_stack::utils::test_helpers::{dtype_tol, max_abs_diff, max_rel_diff};
use burn_stack::utils::test_helpers::test_device;

type Device = burn::prelude::Device;

fn uniform<const D: usize>(dims: [usize; D], lo: f64, hi: f64, device: &Device) -> Tensor<D> {
    Tensor::random(dims, Distribution::Uniform(lo, hi), device)
}

fn floats<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data().try_into_vec_as::<f32>().unwrap()
}

// ---------------------------------------------------------------------------
// 1. The scan
// ---------------------------------------------------------------------------

#[test]
fn lse_is_exact_beside_log_zero_and_splits_a_tie() {
    let device = test_device();
    let x = uniform([2, 5, 3], -4.0, 4.0, &device);
    let zero = x.full_like(LOG_ZERO);
    assert_eq!(max_abs_diff(scan::lse(x.clone(), zero.clone()), x.clone()), 0.0);
    assert_eq!(max_abs_diff(scan::lse(zero, x.clone()), x.clone()), 0.0);
    let tie = scan::lse(x.clone(), x.clone());
    assert!(max_abs_diff(tie, x.clone() + std::f32::consts::LN_2) < dtype_tol(1e-5));

    // At a tie each side takes half the gradient, not one side all of it.
    let ad = device.autodiff();
    let a = Param::from_tensor(Tensor::<3>::from_inner(x.clone()).to_device(&ad));
    let b = Param::from_tensor(Tensor::<3>::from_inner(x).to_device(&ad));
    let grads = scan::lse(a.val(), b.val()).sum().backward();
    for g in [a.val().grad(&grads).unwrap(), b.val().grad(&grads).unwrap()] {
        assert!(max_abs_diff(g.clone(), g.full_like(0.5)) < dtype_tol(1e-6));
    }
}

fn random_mobius(dims: [usize; 3], device: &Device) -> Mobius {
    Mobius {
        m00: uniform(dims, -3.0, 1.0, device),
        m01: uniform(dims, -3.0, 1.0, device),
        m10: uniform(dims, -3.0, 1.0, device),
        m11: uniform(dims, -3.0, 1.0, device),
    }
}

fn random_affine(dims: [usize; 3], device: &Device) -> Affine {
    Affine {
        a: uniform(dims, -2.0, 1.0, device),
        b: uniform(dims, -3.0, 3.0, device),
    }
}

#[test]
fn prefix_matches_fold_in_values() {
    let device = test_device();
    for len in [1, 2, 3, 5, 8, 13, 33] {
        let dims = [2, len, 3];
        let carry = uniform([2, 3], -2.0, 2.0, &device);

        let m = random_mobius(dims, &device);
        let d = max_abs_diff(
            scan::prefix(m.clone()).apply(carry.clone()),
            scan::fold(m).apply(carry.clone()),
        );
        assert!(d < dtype_tol(1e-4), "Möbius, len {len}: prefix vs fold {d}");

        let a = random_affine(dims, &device);
        let d = max_abs_diff(
            scan::prefix(a.clone()).apply(carry.clone()),
            scan::fold(a).apply(carry),
        );
        assert!(d < dtype_tol(1e-4), "affine, len {len}: prefix vs fold {d}");
    }
}

#[test]
fn prefix_matches_fold_in_gradients() {
    let device = test_device();
    let ad = device.clone().autodiff();
    let dims = [2, 11, 3];
    let lift = |t: Tensor<3>| Param::from_tensor(Tensor::<3>::from_inner(t).to_device(&ad));
    let raw = random_mobius(dims, &device);
    let head_bsh = Tensor::<3>::from_inner(uniform(dims, -1.0, 1.0, &device)).to_device(&ad);
    let carry = Tensor::<2>::from_inner(uniform([2, 3], -2.0, 2.0, &device)).to_device(&ad);

    let run = |scanner: fn(Mobius) -> Mobius| {
        let p = [raw.m00.clone(), raw.m01.clone(), raw.m10.clone(), raw.m11.clone()].map(lift);
        let m = Mobius {
            m00: p[0].val(),
            m01: p[1].val(),
            m10: p[2].val(),
            m11: p[3].val(),
        };
        let grads = einsum!("bsh,bsh->", scanner(m).apply(carry.clone()), &head_bsh).backward();
        p.map(|p| p.val().grad(&grads).unwrap())
    };
    let by_prefix = run(|m| scan::prefix(m));
    let by_fold = run(|m| scan::fold(m));
    for (i, (a, b)) in by_prefix.into_iter().zip(by_fold).enumerate() {
        let d = max_abs_diff(a, b);
        assert!(d < dtype_tol(1e-4), "entry {i}: prefix vs fold gradient {d}");
    }
}

#[test]
fn projective_read_ignores_a_common_shift() {
    let device = test_device();
    let m = random_mobius([2, 4, 3], &device);
    let carry = uniform([2, 3], -2.0, 2.0, &device);
    let shift = uniform([2, 4, 3], -5.0, 5.0, &device);
    let shifted = Mobius {
        m00: m.m00.clone() + shift.clone(),
        m01: m.m01.clone() + shift.clone(),
        m10: m.m10.clone() + shift.clone(),
        m11: m.m11.clone() + shift,
    };
    assert!(max_abs_diff(m.apply(carry.clone()), shifted.apply(carry)) < dtype_tol(1e-4));
}

// ---------------------------------------------------------------------------
// 2. The members against their textbook recursions
// ---------------------------------------------------------------------------

/// A random run of discretisations and gain inputs: `(Δ, ln α, ln κ, r, ℓ₀)`.
struct GainCase {
    dt: Tensor<3>,
    da: Tensor<3>,
    log_kappa: Tensor<1>,
    noise: Tensor<3>,
    carry: Tensor<2>,
}

fn gain_case(batch: usize, len: usize, device: &Device) -> GainCase {
    let nheads = 3;
    let dt = uniform([batch, len, nheads], 0.05, 2.0, device);
    let da = dt.clone() * -uniform([batch, len, nheads], 0.01, 1.5, device);
    GainCase {
        dt,
        da,
        log_kappa: Tensor::from_floats([0.05f32.ln(), 0.5f32.ln(), 3.0f32.ln()], device),
        noise: uniform([batch, len, nheads], -2.0, 2.0, device),
        carry: uniform([batch, nheads], -1.0, 2.0, device),
    }
}

/// The gain with no trapezoid split (`γ = Δ`, no `ν`): the textbook filter.
fn run_gain(case: &GainCase, carry: Tensor<2>) -> kalman::GainOutput {
    let ln_dt = case.dt.clone().log();
    kalman::gain(
        case.da.clone(),
        LogMasses {
            dt_bsh: ln_dt.clone(),
            gamma_bsh: ln_dt,
            nu_bsh: None,
        },
        GainInput {
            log_kappa_h: case.log_kappa.clone(),
            noise_bsh: Some(case.noise.clone()),
            carry_bh: carry,
            resets: None,
        },
    )
}

/// The gain is the scalar Kalman filter of a random walk observed through the
/// write of the token, with `a² = 1/α`, `q = κ·Δ·eʳ` and `r = 1/Δ`. The test
/// writes the filter in covariance form in f64, and it checks `Λₜ = 1/Pₜ` and
/// the log-decay `ln dₜ` at every position. The same loop checks the
/// information-form identity that the plant relies on: the state `η`, updated
/// by `dₜ` and divided by `Λ`, is the mean of the filter.
#[test]
fn gain_matches_the_covariance_form_filter() {
    let device = test_device();
    let (batch, len, nheads) = (2, 24, 3);
    let case = gain_case(batch, len, &device);
    let out = run_gain(&case, case.carry.clone());

    let (dt, da, kappa, noise, carry) = (
        floats(case.dt.clone()),
        floats(case.da.clone()),
        floats(case.log_kappa.clone().exp()),
        floats(case.noise.clone()),
        floats(case.carry.clone()),
    );
    let (lp, da_out) = (floats(out.log_precision_bsh), floats(out.da_bsh));
    let targets: Vec<f64> = (0..len).map(|t| ((t * 7 % 5) as f64) - 2.0).collect();
    for b in 0..batch {
        for h in 0..nheads {
            let mut p = (-(carry[b * nheads + h] as f64)).exp();
            let (mut mean, mut eta) = (0.3f64, 0.3 / p);
            for t in 0..len {
                let i = (b * len + t) * nheads + h;
                let alpha = (da[i] as f64).exp();
                let a2 = 1.0 / alpha;
                let q = kappa[h] as f64 * dt[i] as f64 * (noise[i] as f64).exp();
                let m = dt[i] as f64;
                let lambda_prev = 1.0 / p;
                let d = 1.0 / (a2 + q * lambda_prev);

                let p_prior = a2 * p + q;
                let k = p_prior / (p_prior + 1.0 / m);
                p *= 0.0;
                p += (1.0 - k) * p_prior;
                mean += k * (targets[t] - mean);
                eta = d * eta + m * targets[t];

                let lambda = 1.0 / p;
                assert!(
                    ((lp[i] as f64).exp() / lambda - 1.0).abs() < f64::from(dtype_tol(2e-3)),
                    "Λ at b{b} h{h} t{t}: {} vs {lambda}",
                    (lp[i] as f64).exp()
                );
                assert!(
                    (da_out[i] as f64 - d.ln()).abs() < f64::from(dtype_tol(2e-3)),
                    "ln d at b{b} h{h} t{t}: {} vs {}",
                    da_out[i],
                    d.ln()
                );
                assert!(
                    (eta / lambda - mean).abs() < 1e-9 * (1.0 + mean.abs()),
                    "η/Λ is the mean at b{b} h{h} t{t}"
                );
            }
        }
    }

    // A fresh start holds no evidence: the first decay is stock's, and the first
    // precision is the first mass.
    let fresh = run_gain(&case, case.carry.full_like(LOG_ZERO));
    let first = |t: Tensor<3>| t.narrow(1, 0, 1);
    assert_eq!(max_abs_diff(first(fresh.da_bsh), first(case.da.clone())), 0.0);
    assert!(max_abs_diff(first(fresh.log_precision_bsh), first(case.dt.clone().log())) < dtype_tol(1e-5));
}

/// Under a trapezoid, the evidence is the plant's own two installments. `Λ` is
/// the recurrence of the plant on ones, run on the very coefficients that the
/// SSD consumes: `Wₜ = αₜ·Wₜ₋₁ + γₜ + αₜ·νⁱⁿᵗₜ + νₜ·Tₜ`. `Tₜ` is the transport
/// of the tap at `tap_lag` across its lag, with front factors `1`, as
/// `helpers::interior_gap_decay` pads.
/// `Λ` is equal to `W` for a lag-1 tap and an upper bound for a lag-`u` tap. The
/// ceiling `Λₜ < 1/qₜ + γₜ` holds either way.
#[test]
fn the_precision_is_the_plants_weight_on_ones() {
    use crate::mamba3::helpers::trapezoidal_coefficients;
    use crate::mamba3::tap_pattern::TapPatternSpec;
    use TapPattern as T;
    let device = test_device();
    let tol = f64::from(dtype_tol(1e-3));
    let (batch, nheads) = (2, 3);
    for (pattern, u, exact) in [
        (T::HorizontalCarryOver, 1, true),
        (T::HorizontalCarryOver, 3, true),
        (T::HorizontalInToken, 2, true),
        (T::VerticalPlusHorizontalCarryOver, 1, true),
        (T::Vertical, 2, false),
        (T::VerticalPlusHorizontalCarryOver, 3, false),
    ] {
        let len = 8 * u;
        let dims = [batch, len, nheads];
        let spec = TapPatternSpec {
            pattern,
            micro_steps: u,
            dt_limit: (0.0, 6.5504e4),
            a_floor: 1e-4,
        };
        let log_kappa = Tensor::<1>::from_floats([0.05f32.ln(), 0.5f32.ln(), 3.0f32.ln()], &device);
        let carry = uniform([batch, nheads], -1.0, 2.0, &device);
        let coeffs = trapezoidal_coefficients(
            uniform(dims, -2.0, 1.0, &device),
            uniform(dims, -3.0, 1.0, &device),
            Some(uniform(dims, -3.0, 3.0, &device)),
            pattern.has_two_taps(u).then(|| uniform(dims, -3.0, 3.0, &device)),
            Tensor::zeros([nheads], &device),
            spec,
            Some(GainInput {
                log_kappa_h: log_kappa.clone(),
                noise_bsh: None,
                carry_bh: carry.clone(),
                resets: None,
            }),
        );
        let lag = pattern.tap_lag(u);
        let (alpha, gamma, dt) = (floats(coeffs.alpha), floats(coeffs.gamma), floats(coeffs.dt));
        let nu = floats(coeffs.nu.expect("a β tap"));
        let nu_interior = coeffs.nu_interior.map(floats);
        let lp = floats(coeffs.log_precision.expect("a Kalman gain"));
        let (kappa, carry) = (floats(log_kappa.exp()), floats(carry));
        for b in 0..batch {
            for h in 0..nheads {
                let at = |t: usize| (b * len + t) * nheads + h;
                let mut w = (carry[b * nheads + h] as f64).exp();
                for t in 0..len {
                    let transport: f64 =
                        (t.saturating_sub(lag - 1)..=t).map(|j| alpha[at(j)] as f64).product();
                    let interior =
                        nu_interior.as_ref().map_or(0.0, |n| alpha[at(t)] as f64 * n[at(t)] as f64);
                    w = alpha[at(t)] as f64 * w
                        + gamma[at(t)] as f64
                        + nu[at(t)] as f64 * transport
                        + interior;
                    let lambda = (lp[at(t)] as f64).exp();
                    let label = format!("{pattern:?} u{u} b{b} h{h} t{t}");
                    if exact {
                        assert!((lambda / w - 1.0).abs() < tol, "{label}: Λ {lambda} vs plant {w}");
                    } else {
                        assert!(lambda >= w * (1.0 - tol), "{label}: Λ {lambda} under plant {w}");
                    }
                    let q = kappa[h] as f64 * dt[at(t)] as f64;
                    let ceiling = 1.0 / q + gamma[at(t)] as f64;
                    assert!(lambda < ceiling * 1.0001, "{label}: Λ {lambda} above {ceiling}");
                }
            }
        }
    }
}

/// The soft register is the max-plus recursion `c = max(c + a, b)` from above,
/// and by at most `ln(t + 1)` in projection units. This bound is the
/// log-sum-exp over the `t + 1` ways to reach the maximum.
///
/// The margin is `dtype_tol(1e-3)`. A tie reaches the bound itself: at `t = 1`,
/// `8 + ln 2 = 8.6931`, which f16 rounds to `8.6953` (the spacing is `0.0078` at 8).
#[test]
fn register_tracks_max_plus_within_its_log_bound() {
    let device = test_device();
    let tol = f64::from(dtype_tol(1e-3));
    let (batch, len, nheads) = (2, 40, 3);
    // Integer-valued projections at a large scale: a counter, a floor and
    // resets, with ties.
    let a = uniform([batch, len, nheads], -3.0, 3.0, &device).round();
    let b = uniform([batch, len, nheads], -3.0, 3.0, &device).round() * 8.0;
    let soft = floats(super::tropical::register(
        a.clone(),
        b.clone(),
        Tensor::full([batch, nheads], LOG_ZERO, &device),
        None,
    ));
    let (a, b) = (floats(a), floats(b));
    for bi in 0..batch {
        for h in 0..nheads {
            let mut hard = f64::NEG_INFINITY;
            for t in 0..len {
                let i = (bi * len + t) * nheads + h;
                hard = (hard + a[i] as f64).max(b[i] as f64);
                let gap = soft[i] as f64 - hard;
                assert!(
                    gap > -tol && gap <= ((t + 1) as f64).ln() + tol,
                    "b{bi} h{h} t{t}: soft {} vs hard {hard}",
                    soft[i]
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Invariants
// ---------------------------------------------------------------------------

/// `Λₜ < 1/qₜ + γₜ` (here `γ = Δ`) whatever came before, and `dₜ ≤ αₜ`: the gain can add
/// forgetting, never remove it.
#[test]
fn precision_has_a_ceiling_and_the_decay_only_adds_forgetting() {
    let device = test_device();
    let case = gain_case(3, 40, &device);
    let out = run_gain(&case, case.carry.clone() + 5.0);
    let q = case.log_kappa.clone().unsqueeze::<3>().exp() * case.dt.clone() * case.noise.clone().exp();
    let ceiling = q.recip() + case.dt.clone();
    // `Λ = exp(ℓ)`: the relative error of `Λ` is the absolute error of `ℓ`.
    let excess = out.log_precision_bsh.exp() - ceiling.clone() * (1.0 + dtype_tol(1e-4));
    assert!(excess.max().into_scalar::<f32>() < 0.0, "a precision above its ceiling");
    let raise = out.da_bsh - case.da.clone();
    assert!(raise.max().into_scalar::<f32>() <= 0.0, "a decay above stock's");
}

/// For `q, m > 0`, every micro-step is an entrywise-positive matrix. So it
/// contracts the Hilbert distance `|ln Λ − ln Λ'|` by at least
/// `tanh(¼·ln(1 + 1/(q·γ)))` (here `γ = Δ`), with no `α` in the bound. And two
/// caches that disagree about the evidence that they hold forget the
/// disagreement.
#[test]
fn a_disagreement_about_the_evidence_contracts_at_the_birkhoff_rate() {
    let device = test_device();
    let (batch, len, nheads) = (2, 30, 3);
    let case = gain_case(batch, len, &device);
    let a = floats(run_gain(&case, case.carry.clone()).log_precision_bsh);
    let b = floats(run_gain(&case, case.carry.clone() - 4.0).log_precision_bsh);
    let (dt, kappa, noise) = (
        floats(case.dt.clone()),
        floats(case.log_kappa.clone().exp()),
        floats(case.noise.clone()),
    );
    for bi in 0..batch {
        for h in 0..nheads {
            let mut bound = 4.0f64;
            for t in 0..len {
                let i = (bi * len + t) * nheads + h;
                let qm = kappa[h] as f64 * (dt[i] as f64).powi(2) * (noise[i] as f64).exp();
                bound *= (0.25 * (1.0 + 1.0 / qm).ln()).tanh();
                let dist = (a[i] - b[i]).abs() as f64;
                assert!(dist <= bound + f64::from(dtype_tol(2e-3)), "b{bi} h{h} t{t}: {dist} > {bound}");
            }
        }
    }
}

fn all_finite<const D: usize>(t: Tensor<D>) -> bool {
    floats(t.cast(DType::F32)).iter().all(|v| v.is_finite())
}

/// A mass that underflows to `0` leaves the gradient finite, in both dtypes.
/// Two causes give such a mass: a `Δ` past the range of softplus (≈ −104 of
/// pre-activation in f32, ≈ −17 in f16), or a saturated `λ`. The gradient stays
/// finite because the masses of the gain are logs of pre-activations, never
/// `ln` of a zero.
#[test]
fn an_underflowing_mass_keeps_the_gradient_finite() {
    let device = test_device();
    let ad = device.autodiff();
    let dt_raw = [-1e4f32, -200.0, -40.0, -17.5, -8.0, 0.0, 30.0];
    let lambda_raw = [0.0f32, 200.0, -200.0, 40.0, -40.0, 1.0, -1.0];
    for dtype in [DType::F32, DType::F16] {
        let on = |t: Tensor<3>| t.cast(dtype);
        let lift = |v: [f32; 7]| Param::from_tensor(on(Tensor::<1>::from_floats(v, &ad).reshape([1, 7, 1])));
        let (x, l) = (lift(dt_raw), lift(lambda_raw));
        let masses = LogMasses::new(x.val(), (0.0, 6.5504e4), Some(l.val()), None);
        let out = kalman::gain(
            on(Tensor::full([1, 7, 1], -0.5, &ad)),
            masses,
            GainInput {
                log_kappa_h: Tensor::<1>::full([1], 0.5f32.ln(), &ad).cast(dtype),
                noise_bsh: None,
                carry_bh: Tensor::<2>::full([1, 1], LOG_ZERO, &ad).cast(dtype),
                resets: None,
            },
        );
        assert!(all_finite(out.log_precision_bsh.clone()), "{dtype:?}: ln Λ");
        let grads = (out.da_bsh.sum() + out.log_precision_bsh.sum()).backward();
        for (name, g) in [("Δ", x.val().grad(&grads)), ("λ", l.val().grad(&grads))] {
            assert!(all_finite(g.expect(name)), "{dtype:?}: the {name} gradient");
        }
    }
}

// ---------------------------------------------------------------------------
// 4. The block
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct Case {
    gain: Gain,
    tropical: Tropical,
    tap_pattern: TapPattern,
    u: usize,
    rotation: RotationKind,
    mimo: usize,
    norm: bool,
}

impl Case {
    fn config(self) -> Mamba3Config {
        Mamba3Config::new(16)
            .with_state_rank(4)
            .with_expand(2)
            .with_per_head_dim(4)
            .with_ngroups(2)
            .with_gain(self.gain)
            .with_tropical(self.tropical)
            .with_tap_pattern(self.tap_pattern)
            .with_micro_steps(self.u)
            .with_rotation(self.rotation.into())
            .with_mimo_rank(self.mimo)
            .with_has_outproj_norm(self.norm)
    }
}

/// The lattice that the positive systems must commute with. The cases cover it
/// pairwise, not as a product:
/// - every gain,
/// - both registers,
/// - the tap patterns that change the algorithm (none, lag 1, lag `u`, two
///   taps, a lag-1 tap that closes at token boundaries),
/// - `u ∈ {1, 2, 3}`,
/// - all four rotation kinds,
/// - MIMO and the out-norm.
fn lattice() -> Vec<Case> {
    use Gain::*;
    use RotationKind::*;
    use TapPattern as T;
    let case = |gain, tropical, tap_pattern, u, rotation, mimo, norm| Case {
        gain,
        tropical,
        tap_pattern,
        u,
        rotation,
        mimo,
        norm,
    };
    vec![
        case(Kalman, Tropical::None, T::HorizontalCarryOver, 1, Complex2D, 1, false),
        case(KalmanProjectedNoise, Tropical::MaxPlus, T::HorizontalCarryOver, 2, Real1D, 1, false),
        case(Kalman, Tropical::MaxPlus, T::Vertical, 2, Complex2D, 2, true),
        case(KalmanProjectedNoise, Tropical::None, T::VerticalPlusHorizontalCarryOver, 3, Quaternion4D, 1, false),
        case(Projected, Tropical::MaxPlus, T::None, 2, Real1D, 1, false),
        case(Kalman, Tropical::None, T::HorizontalInToken, 2, Rotor4D, 2, false),
        case(KalmanProjectedNoise, Tropical::MaxPlus, T::None, 1, Real1D, 1, true),
    ]
}

/// Move the block off its (stock-adjacent) init so every port and every
/// in-projection channel matters: `κ` up to `O(1)`, `ω` and `e` non-zero.
fn exercised(mut model: Mamba3, device: &Device) -> Mamba3 {
    let nheads = model.nheads();
    model.kalman_log_kappa_h = model
        .kalman_log_kappa_h
        .map(|_| Param::from_tensor(uniform([nheads], -2.0, 1.0, device)));
    model.kalman_read_h = model
        .kalman_read_h
        .map(|_| Param::from_tensor(uniform([nheads], -1.0, 1.0, device)));
    model.tropical_readout_hp = model
        .tropical_readout_hp
        .map(|p| Param::from_tensor(uniform(p.dims(), -0.3, 0.3, device)));
    model
}

fn assert_field(label: &str, name: &str, a: &Option<Tensor<2>>, b: &Option<Tensor<2>>, tol: f32) {
    assert_eq!(a.is_some(), b.is_some(), "{label}: {name} present in one cache only");
    if let (Some(a), Some(b)) = (a, b) {
        let d = max_abs_diff(a.clone(), b.clone());
        assert!(d <= dtype_tol(tol), "{label}: {name} differs by {d}");
    }
}

fn assert_caches_match(label: &str, a: &Mamba3Cache, b: &Mamba3Cache) {
    let d = max_abs_diff(a.ssm_bhpr.clone(), b.ssm_bhpr.clone());
    assert!(d < dtype_tol(1e-4), "{label}: state differs by {d}");
    let (a, b) = (&a.frame, &b.frame);
    if let (Some(a), Some(b)) = (&a.tap_fifo, &b.tap_fifo) {
        let d = max_abs_diff(a.x_buhp.clone(), b.x_buhp.clone());
        assert!(d < dtype_tol(1e-4), "{label}: the x of the tap FIFO");
    }
    assert_field(label, "ln Λ", &a.log_precision_bh, &b.log_precision_bh, 1e-4);
    assert_field(label, "tropical c", &a.tropical_bh, &b.tropical_bh, 1e-3);
}

/// `forward` ≡ unrolled `step` ≡ the single-SSD pathway ≡ a split prefill ≡
/// the `Minimal` SSD path, on the outputs and every cache field, across the
/// lattice.
#[test]
fn forward_step_pathways_and_prefill_agree_across_the_lattice() {
    let device = test_device();
    for case in lattice() {
        let label = format!("{case:?}");
        let config = case.config();
        let model = exercised(config.init(&device), &device);
        let (batch, tokens, split) = (2, 5, 3);
        let input = uniform([batch, tokens, config.d_model], -1.5, 1.5, &device);
        let scan_options = Mamba3ScanOptions::default();

        let (out, cache) = model.forward_double_ssd(input.clone(), None, &scan_options, None);
        cache.sanity();

        let mut step_cache = None;
        let mut outs = Vec::new();
        for t in 0..tokens {
            let (o, c) =
                model.step_double_ssd(input.clone().narrow(1, t, 1).squeeze_dim(1), step_cache);
            outs.push(o.unsqueeze_dim::<3>(1));
            step_cache = Some(c);
        }
        let d = max_rel_diff(Tensor::cat(outs, 1), out.clone());
        assert!(d < dtype_tol(1e-4), "{label}: forward vs step outputs {d}");
        assert_caches_match(&format!("{label} forward/step"), &cache, &step_cache.unwrap());

        let (out_single, cache_single) = model.forward_single_ssd(input.clone(), None, &scan_options, None);
        let d = max_rel_diff(out_single, out.clone());
        assert!(d < dtype_tol(1e-4), "{label}: double vs single outputs {d}");
        assert_caches_match(&format!("{label} double/single"), &cache, &cache_single);

        let (head, mid) = model.forward_single_ssd(input.clone().narrow(1, 0, split), None, &scan_options, None);
        let (tail, last) =
            model.forward_single_ssd(input.clone().narrow(1, split, tokens - split), Some(mid), &scan_options, None);
        let d = max_rel_diff(Tensor::cat(vec![head, tail], 1), out.clone());
        assert!(d < dtype_tol(1e-4), "{label}: split prefill outputs {d}");
        assert_caches_match(&format!("{label} split prefill"), &cache, &last);

        let (out_minimal, _) =
            model.forward_double_ssd(
                input,
                None,
                &Mamba3ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(2 * case.u)),
                None,
            );
        let d = max_rel_diff(out_minimal, out);
        assert!(d < dtype_tol(1e-4), "{label}: SerialRecalculated vs Minimal outputs {d}");
    }
}

/// The third leg of forward ≡ step. Backprop through the chunked pass and
/// through the unrolled recurrence agrees on the input, the in-projection and
/// the parameters of the positive systems. The tail of the in-projection
/// carries the noise and register channels.
#[test]
fn forward_and_step_gradients_agree() {
    let device = test_device();
    let ad = device.clone().autodiff();
    for case in [lattice()[1], lattice()[2], lattice()[3]] {
        let label = format!("{case:?}");
        let config = case.config();
        let model = exercised(config.init(&ad), &ad);
        let (batch, tokens) = (2, 4);
        let input = uniform([batch, tokens, config.d_model], -1.5, 1.5, &device);
        let head_bsd = Tensor::<3>::from_inner(uniform([batch, tokens, config.d_model], -1.0, 1.0, &device))
            .to_device(&ad);

        let p_fwd = Param::from_tensor(Tensor::<3>::from_inner(input.clone()).to_device(&ad));
        let (out_bsd, _) = model.forward(p_fwd.val(), None, Mamba3ScanOptions::new(SsdPath::Minimal), None);
        let g_fwd = einsum!("bsd,bsd->", out_bsd, &head_bsd).backward();

        let p_step = Param::from_tensor(Tensor::<3>::from_inner(input).to_device(&ad));
        let mut cache: Option<Mamba3Cache> = None;
        let mut outs = Vec::new();
        for t in 0..tokens {
            let (o, c) = model.step(p_step.val().narrow(1, t, 1).squeeze_dim::<2>(1), cache);
            outs.push(o.unsqueeze_dim::<3>(1));
            cache = Some(c);
        }
        let g_step = einsum!("bsd,bsd->", Tensor::cat(outs, 1), head_bsd).backward();

        let check = |name: &str, a: Option<Tensor<3>>, b: Option<Tensor<3>>| {
            let d = max_rel_diff(b.expect(name), a.expect(name));
            assert!(d < dtype_tol(1e-2), "{label}: {name} gradient differs by {d}");
        };
        check(
            "input",
            p_fwd.val().grad(&g_fwd),
            p_step.val().grad(&g_step),
        );
        let w = model.in_proj.weight.val();
        check(
            "in_proj",
            w.clone().grad(&g_fwd).map(|g| g.unsqueeze::<3>()),
            w.grad(&g_step).map(|g| g.unsqueeze::<3>()),
        );
        if let Some(k) = &model.kalman_log_kappa_h {
            check(
                "ln κ",
                k.val().grad(&g_fwd).map(|g| g.unsqueeze::<3>()),
                k.val().grad(&g_step).map(|g| g.unsqueeze::<3>()),
            );
        }
        if let Some(w) = &model.kalman_read_h {
            check(
                "ω",
                w.val().grad(&g_fwd).map(|g| g.unsqueeze::<3>()),
                w.val().grad(&g_step).map(|g| g.unsqueeze::<3>()),
            );
        }
        if let Some(e) = &model.tropical_readout_hp {
            check(
                "e",
                e.val().grad(&g_fwd).map(|g| g.unsqueeze::<3>()),
                e.val().grad(&g_step).map(|g| g.unsqueeze::<3>()),
            );
        }
    }
}

/// The same block with its positive systems removed: the in-projection's
/// trailing (noise, register) rows dropped, and the gain and the register of
/// the spec reset.
fn as_stock(model: &Mamba3) -> Mamba3 {
    let layout = model.spec.in_proj_layout();
    let extra = layout.channels_of(GroupKey::KalmanNoise)
        + layout.channels_of(GroupKey::TropicalA)
        + layout.channels_of(GroupKey::TropicalB);
    let Linear { weight, bias } = model.in_proj.clone();
    let [d_model, width] = weight.dims();
    let in_proj = Linear {
        weight: Param::from_tensor(weight.val().narrow(1, 0, width - extra)),
        bias: bias.map(|b| Param::from_tensor(b.val().narrow(0, 0, width - extra))),
    };
    let _ = d_model;
    Mamba3 {
        in_proj,
        spec: Mamba3Spec {
            gain: Gain::Projected,
            tropical: Tropical::None,
            ..model.spec.clone()
        },
        kalman_log_kappa_h: None,
        kalman_read_h: None,
        tropical_readout_hp: None,
        ..model.clone()
    }
}

/// At `κ = 0` (and the init's `ω = 0`, `e = 0`), the block **is** stock. The
/// tied gain has the in-projection of stock, so the block is stock bit for bit
/// on outputs and state, through both pathways and `step`. The widened
/// in-projections (noise, register) round their shared rows through a wider
/// matmul, so the block is stock to 1e-6.
#[test]
fn zero_kappa_and_zero_readout_are_the_stock_block() {
    let device = test_device();
    use TapPattern as T;
    for (gain, tropical, tap_pattern, u, norm) in [
        (Gain::Kalman, Tropical::None, T::HorizontalCarryOver, 1, false),
        (Gain::Kalman, Tropical::None, T::Vertical, 2, true),
        (Gain::Kalman, Tropical::None, T::None, 2, false),
        (Gain::KalmanProjectedNoise, Tropical::MaxPlus, T::HorizontalCarryOver, 2, false),
        (Gain::Projected, Tropical::MaxPlus, T::None, 1, true),
    ] {
        let case = Case {
            gain,
            tropical,
            tap_pattern,
            u,
            rotation: RotationKind::Complex2D,
            mimo: 1,
            norm,
        };
        let label = format!("{case:?}");
        let exact = !gain.projects_noise() && !tropical.is_on();
        let tol = if exact { 0.0 } else { dtype_tol(1e-6) };
        let mut model = case.config().init(&device);
        model.kalman_log_kappa_h = model
            .kalman_log_kappa_h
            .map(|p| Param::from_tensor(p.val().full_like(f32::NEG_INFINITY)));
        let stock = as_stock(&model);
        let input = uniform([2, 6, 16], -1.5, 1.5, &device);
        let scan_options = Mamba3ScanOptions::default();

        let (a, ca) = model.forward_double_ssd(input.clone(), None, &scan_options, None);
        let (b, cb) = stock.forward_double_ssd(input.clone(), None, &scan_options, None);
        assert!(max_abs_diff(a, b) <= tol, "{label}: double-SSD output");
        assert!(max_abs_diff(ca.ssm_bhpr, cb.ssm_bhpr) <= tol, "{label}: state");

        let (a, _) = model.forward_single_ssd(input.clone(), None, &scan_options, None);
        let (b, _) = stock.forward_single_ssd(input.clone(), None, &scan_options, None);
        assert!(max_abs_diff(a, b) <= tol, "{label}: single-SSD output");

        let x0 = input.narrow(1, 0, 1).squeeze_dim::<2>(1);
        let (a, _) = model.step(x0.clone(), None);
        let (b, _) = stock.step(x0, None);
        assert!(max_abs_diff(a, b) <= tol, "{label}: step output");
    }
}

/// The `D` port of the tropical register adds `c[b, t, h] · e[h, p]` to each
/// mimo rank of the readout. The values are set by hand, and a host loop gives
/// the reference.
#[test]
fn tropical_readout_adds_c_times_e_to_each_rank() {
    let device = test_device();
    let case = Case {
        gain: Gain::Projected,
        tropical: Tropical::MaxPlus,
        tap_pattern: TapPattern::None,
        u: 1,
        rotation: RotationKind::Real1D,
        mimo: 2,
        norm: false,
    };
    let mut model = case.config().init(&device);
    let (nheads, per_head_dim) = (model.nheads(), model.per_head_dim());
    let (batch, tokens, mimo_rank) = (2, 3, case.mimo);
    let index_btmhp = |b: usize, t: usize, m: usize, h: usize, p: usize| {
        (((b * tokens + t) * mimo_rank + m) * nheads + h) * per_head_dim + p
    };

    // Each value is a multiple of 1/8, so f16 stores it exactly.
    let y_host: Vec<f32> = (0..batch * tokens * mimo_rank * nheads * per_head_dim)
        .map(|i| (i % 9) as f32 * 0.25 - 1.0)
        .collect();
    let c_host: Vec<f32> = (0..batch * tokens * nheads).map(|i| (i % 5) as f32 * 0.5 - 1.0).collect();
    let e_host: Vec<f32> = (0..nheads * per_head_dim).map(|i| (i % 7) as f32 * 0.125 - 0.375).collect();
    let y_btmhp = Tensor::<1>::from_floats(y_host.as_slice(), &device).reshape([
        batch,
        tokens,
        mimo_rank,
        nheads,
        per_head_dim,
    ]);
    let c_bth = Tensor::<1>::from_floats(c_host.as_slice(), &device).reshape([batch, tokens, nheads]);
    let e_hp = Tensor::<1>::from_floats(e_host.as_slice(), &device).reshape([nheads, per_head_dim]);
    model.tropical_readout_hp = Some(Param::from_tensor(e_hp));

    let got = floats(model.positive_read(y_btmhp, None, Some(c_bth)));
    let mut worst = 0.0f64;
    for b in 0..batch {
        for t in 0..tokens {
            for m in 0..mimo_rank {
                for h in 0..nheads {
                    for p in 0..per_head_dim {
                        let i = index_btmhp(b, t, m, h, p);
                        let c = f64::from(c_host[(b * tokens + t) * nheads + h]);
                        let e = f64::from(e_host[h * per_head_dim + p]);
                        let want = f64::from(y_host[i]) + c * e;
                        worst = worst.max((f64::from(got[i]) - want).abs());
                    }
                }
            }
        }
    }
    assert!(worst <= f64::from(dtype_tol(1e-5)), "y + c·e differs by {worst}");
}

/// The join is learnable from stock's side: at the init (`κ` small, `ω = 0`,
/// `e = 0`) every positive-system parameter receives gradient.
#[test]
fn the_join_has_live_gradients_at_init() {
    let device = test_device();
    let ad = device.clone().autodiff();
    // With the out-norm too: `ω` scales the SSD's share against the `D` skip,
    // which the norm keeps.
    for norm in [false, true] {
        let config = Case {
            gain: Gain::KalmanProjectedNoise,
            tropical: Tropical::MaxPlus,
            tap_pattern: TapPattern::HorizontalCarryOver,
            u: 1,
            rotation: RotationKind::Complex2D,
            mimo: 1,
            norm,
        }
        .config();
        let model = config.init(&ad);
        let input = Tensor::<3>::from_inner(uniform([2, 8, 16], -1.5, 1.5, &device)).to_device(&ad);
        let head_bsd = Tensor::<3>::from_inner(uniform([2, 8, 16], -1.0, 1.0, &device)).to_device(&ad);
        let (out_bsd, _) = model.forward(input, None, Mamba3ScanOptions::default(), None);
        let grads = einsum!("bsd,bsd->", out_bsd, head_bsd).backward();
        let live = |name: &str, g: Option<f32>| {
            let g = g.unwrap_or_else(|| panic!("norm {norm}, {name}: no gradient"));
            assert!(g > 0.0, "norm {norm}, {name}: dead gradient at init");
        };
        let norm1 = |t: Option<Tensor<1>>| t.map(|g| g.abs().sum().into_scalar::<f32>());
        let norm2 = |t: Option<Tensor<2>>| t.map(|g| g.abs().sum().into_scalar::<f32>());
        live("ln κ", norm1(model.kalman_log_kappa_h.as_ref().unwrap().val().grad(&grads)));
        live("ω", norm1(model.kalman_read_h.as_ref().unwrap().val().grad(&grads)));
        live("e", norm2(model.tropical_readout_hp.as_ref().unwrap().val().grad(&grads)));
        // The noise rows are rows of the in-projection. They see the gradient
        // of `κ`.
        let layout = model.spec.in_proj_layout();
        let noise = layout.channels_of(GroupKey::KalmanNoise);
        let tropical =
            layout.channels_of(GroupKey::TropicalA) + layout.channels_of(GroupKey::TropicalB);
        let w_grad = model.in_proj.weight.val().grad(&grads).unwrap();
        let width = w_grad.dims()[1];
        live(
            "noise rows",
            Some(w_grad.narrow(1, width - tropical - noise, noise).abs().sum().into_scalar::<f32>()),
        );
    }
}

/// The block-level regression for [`an_underflowing_mass_keeps_the_gradient_finite`]:
/// heads whose `Δ` underflows at every position (`dt_bias` far past softplus's
/// range) still backpropagate finite gradients into every parameter.
///
/// Those heads read with `ω = 1`. They hold no evidence (`Λ ≈ 0`), so the
/// read gain `(Λ + ε)^(−ω)` would be `1e6`, above the f16 range, on a readout
/// of `0`. The cap of the gain prevents a `0·∞ = NaN` in the forward.
#[test]
fn a_vanished_step_keeps_the_block_gradient_finite() {
    let device = test_device();
    let ad = device.clone().autodiff();
    let config = lattice()[1].config();
    let mut model = exercised(config.init(&ad), &ad);
    let bias: Vec<f32> = (0..model.nheads()).map(|h| if h % 2 == 0 { -200.0 } else { 0.0 }).collect();
    model.dt_bias_h = Param::from_tensor(Tensor::from_floats(bias.as_slice(), &ad));
    let omega = floats(model.kalman_read_h.as_ref().unwrap().val());
    let omega: Vec<f32> = omega.iter().enumerate().map(|(h, w)| if h % 2 == 0 { 1.0 } else { *w }).collect();
    model.kalman_read_h = Some(Param::from_tensor(Tensor::from_floats(omega.as_slice(), &ad)));
    let input = Tensor::<3>::from_inner(uniform([2, 5, config.d_model], -1.5, 1.5, &device)).to_device(&ad);
    let (out, _) = model.forward(input, None, Mamba3ScanOptions::default(), None);
    let grads = out.sum().backward();
    let finite = |name: &str, g: Option<bool>| assert!(g.expect(name), "the {name} gradient");
    finite("in_proj", model.in_proj.weight.val().grad(&grads).map(all_finite));
    finite("dt_bias", model.dt_bias_h.val().grad(&grads).map(all_finite));
    finite("ln κ", model.kalman_log_kappa_h.as_ref().unwrap().val().grad(&grads).map(all_finite));
    finite("ω", model.kalman_read_h.as_ref().unwrap().val().grad(&grads).map(all_finite));
}

/// In an untracked span, the stack moves every cache tensor to the inner
/// backend and back. This hop follows from the traversal of the cache
/// ([`CacheTensors`](burn_stack::modules::CacheTensors)). So the fields of the
/// positive systems (`log_precision_bh`, `tropical_bh`) make the trip only if
/// the traversal visits them.
#[test]
fn the_fields_survive_a_no_grad_round_trip() {
    use burn_stack::modules::{cache_from_inner, cache_to_inner};
    let device = test_device();
    let ad = device.clone().autodiff();
    let config = lattice()[1].config();
    let model = exercised(config.init(&ad), &ad);
    let input = Tensor::<3>::from_inner(uniform([2, 3, 16], -1.5, 1.5, &device)).to_device(&ad);
    let (_, cache) = model.forward(input, None, Mamba3ScanOptions::default(), None);
    let back = cache_from_inner(cache_to_inner(cache.clone()), &ad);
    let (before, after) = (cache.frame, back.frame);
    assert_field("no-grad trip", "ln Λ", &before.log_precision_bh, &after.log_precision_bh, 0.0);
    assert_field("no-grad trip", "tropical c", &before.tropical_bh, &after.tropical_bh, 0.0);
    assert!(after.log_precision_bh.is_some() && after.tropical_bh.is_some());
}

/// The Muon plan splits the width of the in-projection into its
/// sub-projections, with the positive-system scalar channels on the fallback
/// (tied and untied tail alike).
#[cfg(feature = "optim")]
#[test]
fn the_muon_plan_covers_the_positive_channels() {
    use crate::mamba3::mamba3::Mamba3Untied;
    for untied in [vec![], vec![Mamba3Untied::InProjTail]] {
        let config = lattice()[1].config().with_untied(untied.clone());
        let specs = config.muon_projections();
        let in_proj_width: usize = specs
            .iter()
            .filter(|s| s.path.starts_with("in_proj"))
            .map(|s| s.width())
            .sum();
        assert_eq!(in_proj_width, config.d_in_proj(), "untied {untied:?}");
        let names: Vec<_> = specs
            .iter()
            .flat_map(|s| s.sub_projections.iter())
            .filter(|sub| sub.name.starts_with("kalman") || sub.name.starts_with("tropical"))
            .collect();
        assert_eq!(names.len(), 3 * config.micro_steps, "untied {untied:?}");
        assert!(names.iter().all(|sub| !sub.muon), "the scalar channels stay on AdamW");
    }
}
