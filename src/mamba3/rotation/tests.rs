//! Tests for the quaternion (`k = 4`) rotational-state reference.
//!
//! The headline result is [`factored_matches_explicit`]. The factored form
//! rotates `B`/`C` by the cumulative quaternion, then runs a plain scalar-decay
//! SSM. For **non-commuting** quaternions, it reproduces the explicit
//! recurrence that carries the `4×4` rotation inside the state. The two paths
//! use deliberately different primitives (quaternion product vs materialised
//! `4×4` matmul). So their agreement cross-validates both the homomorphism and
//! the factoring of the RoPE trick at once.
//!
//! The other tests pin the supporting facts: the `q ↦ L_q` homomorphism and
//! orthogonality, the cross-chunk carry of [`quat_cumprod`], the abelian
//! collapse to a `cumsum` of angles (`Complex2D`), and gradient parity.

use super::*;
use crate::mamba3::rotation::rope_trick::apply_rope_trick;
use crate::ssd_path::SsdPath;
use burn_stack::utils::test_helpers::{dtype_tol, max_abs_diff, max_rel_diff};
use burn::module::Param;
use burn::tensor::{DType, Distribution};
use burn_stack::utils::test_helpers::test_device;

type Device = burn::prelude::Device;

const VAL_TOL: f32 = 1e-4;
const GRAD_TOL: f32 = 1e-3;

// ---------------------------------------------------------------------------
// Reference SSMs (test-only): vector state h ∈ ℝ^state_rank per (batch, head).
//
// per_head_dim is a pure spectator on the rotation, so we drop it here and use
// a scalar input xₜ per head, keeping the recurrence crisp:
//
//   explicit :  hₜ = αₜ · (Rₜ hₜ₋₁) + xₜ Bₜ ,   yₜ = Cₜᵀ hₜ
//   factored :  h̃ₜ = αₜ h̃ₜ₋₁ + xₜ B̄ₜ ,         yₜ = C̄ₜᵀ h̃ₜ
//
// with Rₜ = block-diag(L_{qₜ}), B̄ₜ = Pₜᵀ Bₜ, C̄ₜ = Pₜᵀ Cₜ, Pₜ = Rₜ⋯R₁.
// ---------------------------------------------------------------------------

/// Slice a `[batch, sequence, ...]` tensor at time `t`, dropping the seq axis.
fn at_t_bh(a: Tensor<3>, t: usize) -> Tensor<2> {
    a.narrow(1, t, 1).squeeze_dim::<2>(1)
}
fn at_t_bhr(a: Tensor<4>, t: usize) -> Tensor<3> {
    a.narrow(1, t, 1).squeeze_dim::<3>(1)
}
fn at_t_bhj4(a: Tensor<5>, t: usize) -> Tensor<4> {
    a.narrow(1, t, 1).squeeze_dim::<4>(1)
}

/// Explicit recurrence: carries the `4×4` rotation inside the state.
fn explicit_recurrence(
    q_bshj4: Tensor<5>,
    alpha_bsh: Tensor<3>,
    x_bsh: Tensor<3>,
    b_bshr: Tensor<4>,
    c_bshr: Tensor<4>,
    init_state_bhr: Tensor<3>,
) -> Tensor<3> {
    let [batch, sequence, nheads, blocks, _quat] = q_bshj4.dims();
    let state_rank = blocks * 4;
    let mut h_bhr = init_state_bhr;
    let mut ys: Vec<Tensor<3>> = Vec::with_capacity(sequence);

    for t in 0..sequence {
        let q_t_bhj4 = at_t_bhj4(q_bshj4.clone(), t);
        let alpha_bh1 = at_t_bh(alpha_bsh.clone(), t).unsqueeze_dim::<3>(2);
        let x_bh1 = at_t_bh(x_bsh.clone(), t).unsqueeze_dim::<3>(2);
        let b_t_bhr = at_t_bhr(b_bshr.clone(), t);
        let c_t_bhr = at_t_bhr(c_bshr.clone(), t);

        // Rotate the state on its state_rank axis via the materialised 4×4.
        let rot_bhj44 = quat_to_rot4::<4, 5>(q_t_bhj4); // [b, h, J, 4, 4]
        let h_blocks_bhj41 = h_bhr
            .clone()
            .reshape([batch, nheads, blocks, 4])
            .unsqueeze_dim::<5>(4); // [b, h, J, 4, 1]
        let rotated_bhr = rot_bhj44
            .matmul(h_blocks_bhj41) // [b, h, J, 4, 1]
            .squeeze_dim::<4>(4) // [b, h, J, 4]
            .reshape([batch, nheads, state_rank]);

        h_bhr = rotated_bhr * alpha_bh1 + b_t_bhr * x_bh1;
        let y_bh = (c_t_bhr * h_bhr.clone()).sum_dim(2).squeeze_dim::<2>(2);
        ys.push(y_bh.unsqueeze_dim::<3>(1));
    }
    Tensor::cat(ys, 1) // [batch, sequence, nheads]
}

/// Factored recurrence: cumulative-rotate `B`/`C`, then a plain scalar SSM.
fn factored_recurrence(
    q_bshj4: Tensor<5>,
    alpha_bsh: Tensor<3>,
    x_bsh: Tensor<3>,
    b_bshr: Tensor<4>,
    c_bshr: Tensor<4>,
    init_state_bhr: Tensor<3>,
) -> Tensor<3> {
    let [_batch, sequence, _nheads, _blocks, _quat] = q_bshj4.dims();

    // Cumulative rotation Pₜ (fresh identity carry), then absorb its inverse
    // (conjugate) into B and C.
    let (cum_bshj4, _final) = quat_cumprod(q_bshj4, None);
    let conj_bshj4 = quat_conj(cum_bshj4);
    let b_bar_bshr = rotate_state_rank_blocks::<4, 5>(b_bshr, conj_bshj4.clone());
    let c_bar_bshr = rotate_state_rank_blocks::<4, 5>(c_bshr, conj_bshj4);

    // Plain scalar-decay SSM on the rotated projections (drop-in for the SSD).
    let mut h_bhr = init_state_bhr;
    let mut ys: Vec<Tensor<3>> = Vec::with_capacity(sequence);
    for t in 0..sequence {
        let alpha_bh1 = at_t_bh(alpha_bsh.clone(), t).unsqueeze_dim::<3>(2);
        let x_bh1 = at_t_bh(x_bsh.clone(), t).unsqueeze_dim::<3>(2);
        let b_t_bhr = at_t_bhr(b_bar_bshr.clone(), t);
        let c_t_bhr = at_t_bhr(c_bar_bshr.clone(), t);

        h_bhr = h_bhr * alpha_bh1 + b_t_bhr * x_bh1;
        let y_bh = (c_t_bhr * h_bhr.clone()).sum_dim(2).squeeze_dim::<2>(2);
        ys.push(y_bh.unsqueeze_dim::<3>(1));
    }
    Tensor::cat(ys, 1)
}

// ---------------------------------------------------------------------------
// Random-input builders
// ---------------------------------------------------------------------------

struct Inputs {
    q: Tensor<5>,     // unit quaternions [b, s, h, J, 4]
    alpha: Tensor<3>, // decay in (0, 1] [b, s, h]
    x: Tensor<3>,     // scalar input [b, s, h]
    b: Tensor<4>,     // [b, s, h, r]
    c: Tensor<4>,     // [b, s, h, r]
    init: Tensor<3>,  // [b, h, r]
}

fn random_inputs(
    batch: usize,
    sequence: usize,
    nheads: usize,
    blocks: usize,
    random_init: bool,
    device: &Device,
) -> Inputs {
    let state_rank = blocks * 4;
    let normal = Distribution::Normal(0.0, 1.0);
    // Unit quaternions from a random raw projection (generic non-commuting case).
    let q_raw = Tensor::<5>::random([batch, sequence, nheads, blocks, 4], normal, device);
    let q = quat_normalize(q_raw);
    // Decay in (0, 1]: exp of a negative log-decay (matches Δ·A with A < 0).
    let alpha = Tensor::<3>::random(
        [batch, sequence, nheads],
        Distribution::Normal(-0.5, 0.1),
        device,
    )
    .exp()
    .clamp(0.0, 1.0);
    let x = Tensor::<3>::random([batch, sequence, nheads], normal, device);
    let b = Tensor::<4>::random([batch, sequence, nheads, state_rank], normal, device);
    let c = Tensor::<4>::random([batch, sequence, nheads, state_rank], normal, device);
    let init = if random_init {
        Tensor::<3>::random(
            [batch, nheads, state_rank],
            Distribution::Normal(0.0, 0.1),
            device,
        )
    } else {
        Tensor::<3>::zeros([batch, nheads, state_rank], device)
    };
    Inputs {
        q,
        alpha,
        x,
        b,
        c,
        init,
    }
}

// ---------------------------------------------------------------------------
// 1. The headline: factored == explicit, for non-commuting quaternions
// ---------------------------------------------------------------------------

fn check_factored_matches_explicit(
    batch: usize,
    sequence: usize,
    nheads: usize,
    blocks: usize,
    random_init: bool,
) {
    let device = test_device();
    let inp = random_inputs(batch, sequence, nheads, blocks, random_init, &device);

    let y_exp = explicit_recurrence(
        inp.q.clone(),
        inp.alpha.clone(),
        inp.x.clone(),
        inp.b.clone(),
        inp.c.clone(),
        inp.init.clone(),
    );
    let y_fac = factored_recurrence(inp.q, inp.alpha, inp.x, inp.b, inp.c, inp.init);

    let d = max_rel_diff(y_fac, y_exp);
    assert!(
        d < dtype_tol(VAL_TOL),
        "factored vs explicit: y max rel diff = {d:.6} (tol {})", dtype_tol(VAL_TOL)
    );
}

#[test]
fn factored_matches_explicit() {
    // Single quaternion block, fresh and continued (random) initial state.
    check_factored_matches_explicit(2, 7, 3, 1, false);
    check_factored_matches_explicit(2, 7, 3, 1, true);
}

#[test]
fn factored_matches_explicit_multiblock() {
    // state_rank = 4·J with J > 1: independent quaternion blocks.
    check_factored_matches_explicit(2, 6, 2, 3, true);
}

// ---------------------------------------------------------------------------
// 1b. Rotor4D: the same headline for the *full* SO(4) rotation
// ---------------------------------------------------------------------------

/// Matrix of **right** multiplication `v ↦ v ⊗ p`: the second factor's
/// oracle, mirroring [`quat_to_rot4`] (which is the left one). Test-only: the
/// production path never materialises either.
fn quat_to_rot4_right<const D: usize, const DR: usize>(p: Tensor<D>) -> Tensor<DR> {
    let n = D - 1;
    let w = p.clone().narrow(n, 0, 1);
    let x = p.clone().narrow(n, 1, 1);
    let y = p.clone().narrow(n, 2, 1);
    let z = p.narrow(n, 3, 1);
    let row0 = Tensor::cat(vec![w.clone(), -x.clone(), -y.clone(), -z.clone()], n);
    let row1 = Tensor::cat(vec![x.clone(), w.clone(), z.clone(), -y.clone()], n);
    let row2 = Tensor::cat(vec![y.clone(), -z.clone(), w.clone(), x.clone()], n);
    let row3 = Tensor::cat(vec![z, y, -x, w], n);
    Tensor::cat(
        vec![
            row0.unsqueeze_dim::<DR>(n),
            row1.unsqueeze_dim::<DR>(n),
            row2.unsqueeze_dim::<DR>(n),
            row3.unsqueeze_dim::<DR>(n),
        ],
        n,
    )
}

/// The oracle itself: `R_p · v == v ⊗ p`.
#[test]
fn rot4_right_multiplication_matrix() {
    let device = test_device();
    let normal = Distribution::Normal(0.0, 1.0);
    let p = quat_normalize(Tensor::<2>::random([16, 4], normal, &device));
    let v = Tensor::<2>::random([16, 4], normal, &device);

    let by_matrix = quat_to_rot4_right::<2, 3>(p.clone())
        .matmul(v.clone().unsqueeze_dim::<3>(2))
        .squeeze_dim::<2>(2);
    let by_product = quat_mul(v, p);
    let d = max_abs_diff(by_matrix, by_product);
    assert!(
        d < dtype_tol(VAL_TOL),
        "right-multiplication matrix vs quat_mul: {d:.6}"
    );
}

/// Explicit two-sided recurrence: carries the `4×4` rotation `L_q · R_p̄`
/// inside the state.
fn explicit_recurrence_rotor(
    q_bshj4: Tensor<5>,
    p_bshj4: Tensor<5>,
    alpha_bsh: Tensor<3>,
    x_bsh: Tensor<3>,
    b_bshr: Tensor<4>,
    c_bshr: Tensor<4>,
    init_state_bhr: Tensor<3>,
) -> Tensor<3> {
    let [batch, sequence, nheads, blocks, _quat] = q_bshj4.dims();
    let state_rank = blocks * 4;
    let mut h_bhr = init_state_bhr;
    let mut ys: Vec<Tensor<3>> = Vec::with_capacity(sequence);

    for t in 0..sequence {
        let alpha_bh1 = at_t_bh(alpha_bsh.clone(), t).unsqueeze_dim::<3>(2);
        let x_bh1 = at_t_bh(x_bsh.clone(), t).unsqueeze_dim::<3>(2);
        let b_t_bhr = at_t_bhr(b_bshr.clone(), t);
        let c_t_bhr = at_t_bhr(c_bshr.clone(), t);

        // R = L_q · R_p̄, materialised and applied as a plain 4×4 matmul.
        let l_bhj44 = quat_to_rot4::<4, 5>(at_t_bhj4(q_bshj4.clone(), t));
        let r_bhj44 = quat_to_rot4_right::<4, 5>(quat_conj(at_t_bhj4(p_bshj4.clone(), t)));
        let rot_bhj44 = l_bhj44.matmul(r_bhj44);
        let h_blocks_bhj41 = h_bhr
            .clone()
            .reshape([batch, nheads, blocks, 4])
            .unsqueeze_dim::<5>(4);
        let rotated_bhr = rot_bhj44
            .matmul(h_blocks_bhj41)
            .squeeze_dim::<4>(4)
            .reshape([batch, nheads, state_rank]);

        h_bhr = rotated_bhr * alpha_bh1 + b_t_bhr * x_bh1;
        let y_bh = (c_t_bhr * h_bhr.clone()).sum_dim(2).squeeze_dim::<2>(2);
        ys.push(y_bh.unsqueeze_dim::<3>(1));
    }
    Tensor::cat(ys, 1)
}

/// Factored two-sided recurrence: `B̄ᵢ = Qᵢ* ⊗ Bᵢ ⊗ Tᵢ` (and `C̄` likewise),
/// then the same plain scalar-decay SSM.
fn factored_recurrence_rotor(
    q_bshj4: Tensor<5>,
    p_bshj4: Tensor<5>,
    alpha_bsh: Tensor<3>,
    x_bsh: Tensor<3>,
    b_bshr: Tensor<4>,
    c_bshr: Tensor<4>,
    init_state_bhr: Tensor<3>,
) -> Tensor<3> {
    let [_batch, sequence, _nheads, _blocks, _quat] = q_bshj4.dims();

    // Both cumulative products are the same left fold (see the module header).
    let (cum_q, _) = quat_cumprod(q_bshj4, None);
    let (cum_p, _) = quat_cumprod(p_bshj4, None);
    let ql = quat_conj(cum_q);
    let b_bar = rotate_state_rank_blocks_two_sided::<4, 5>(b_bshr, ql.clone(), cum_p.clone());
    let c_bar = rotate_state_rank_blocks_two_sided::<4, 5>(c_bshr, ql, cum_p);

    let mut h_bhr = init_state_bhr;
    let mut ys: Vec<Tensor<3>> = Vec::with_capacity(sequence);
    for t in 0..sequence {
        let alpha_bh1 = at_t_bh(alpha_bsh.clone(), t).unsqueeze_dim::<3>(2);
        let x_bh1 = at_t_bh(x_bsh.clone(), t).unsqueeze_dim::<3>(2);
        h_bhr = h_bhr * alpha_bh1 + at_t_bhr(b_bar.clone(), t) * x_bh1;
        let y_bh = (at_t_bhr(c_bar.clone(), t) * h_bhr.clone())
            .sum_dim(2)
            .squeeze_dim::<2>(2);
        ys.push(y_bh.unsqueeze_dim::<3>(1));
    }
    Tensor::cat(ys, 1)
}

/// The `Rotor4D` headline, for generic (non-commuting, non-isoclinic) rotors.
/// Absorbing the inverse cumulative `SO(4)` rotation into `B`/`C` reproduces
/// the recurrence that carries the rotation in the state. As in
/// [`factored_matches_explicit`], the two sides use different primitives
/// (materialised `4×4` matmuls vs quaternion products), so this cross-validates
/// the two-sided factoring and the `L_q · R_p̄` identification at once.
#[test]
fn rotor_factored_matches_explicit() {
    for (batch, sequence, nheads, blocks, random_init) in
        [(2, 7, 3, 1, false), (2, 7, 3, 1, true), (2, 6, 2, 3, true)]
    {
        let device = test_device();
        let inp = random_inputs(batch, sequence, nheads, blocks, random_init, &device);
        // A second, independent stream of unit quaternions for the right factor.
        let p = quat_normalize(Tensor::<5>::random(
            [batch, sequence, nheads, blocks, 4],
            Distribution::Normal(0.0, 1.0),
            &device,
        ));

        let y_exp = explicit_recurrence_rotor(
            inp.q.clone(),
            p.clone(),
            inp.alpha.clone(),
            inp.x.clone(),
            inp.b.clone(),
            inp.c.clone(),
            inp.init.clone(),
        );
        let y_fac = factored_recurrence_rotor(inp.q, p, inp.alpha, inp.x, inp.b, inp.c, inp.init);
        let d = max_rel_diff(y_fac, y_exp);
        assert!(
            d < dtype_tol(VAL_TOL),
            "rotor factored vs explicit: {d:.6} (tol {})", dtype_tol(VAL_TOL)
        );
    }
}

/// A trivial right factor is exactly the left-isoclinic kind. So `Rotor4D`
/// contains `Quaternion4D`, and the shared code path cannot be quietly
/// reinterpreting the left factor.
#[test]
fn rotor_with_identity_right_factor_is_quaternion4d() {
    let device = test_device();
    let (batch, sequence, nheads, blocks) = (2, 5, 3, 2);
    let inp = random_inputs(batch, sequence, nheads, blocks, false, &device);
    let ident = {
        let w = Tensor::ones([batch, sequence, nheads, blocks, 1], &device);
        let xyz = Tensor::zeros([batch, sequence, nheads, blocks, 3], &device);
        Tensor::cat(vec![w, xyz], 4)
    };

    let y_rotor = factored_recurrence_rotor(
        inp.q.clone(),
        ident,
        inp.alpha.clone(),
        inp.x.clone(),
        inp.b.clone(),
        inp.c.clone(),
        inp.init.clone(),
    );
    let y_quat = factored_recurrence(inp.q, inp.alpha, inp.x, inp.b, inp.c, inp.init);
    let d = max_abs_diff(y_rotor, y_quat);
    assert!(d < dtype_tol(VAL_TOL), "rotor with p = 1 vs quaternion: {d:.6}");
}

/// What the right factor buys, in one line of algebra: with a shared axis the
/// two invariant planes turn by `a−b` and `a+b`, i.e. **independently**.
/// Left-only rotation is isoclinic (`b = 0` forces both planes to `a`), so this
/// is precisely the abelian `SO(2)²` behaviour that `Quaternion4D` cannot
/// express. It is also the reason that the ladder needs `Rotor4D` to contain
/// `Complex2D`.
#[test]
fn rotor_turns_the_two_planes_independently() {
    let device = test_device();
    let (a, b) = (0.7f32, 0.3f32);
    let quat = |angle: f32| {
        Tensor::<2>::from_floats([[angle.cos(), angle.sin(), 0.0, 0.0]], &device) // axis = i
    };
    let q = quat(a);
    let p = quat(b);
    let apply = |v: Tensor<2>| quat_mul(quat_mul(q.clone(), v), quat_conj(p.clone()));

    // The (1, i) plane turns by a − b …
    let got = apply(Tensor::<2>::from_floats([[1.0, 0.0, 0.0, 0.0]], &device));
    let want = Tensor::<2>::from_floats([[(a - b).cos(), (a - b).sin(), 0.0, 0.0]], &device);
    let d = max_abs_diff(got, want);
    assert!(d < dtype_tol(VAL_TOL), "(1,i) plane angle is not a−b: {d:.6}");

    // … and the (j, k) plane by a + b, in the same rotation.
    let got = apply(Tensor::<2>::from_floats([[0.0, 0.0, 1.0, 0.0]], &device));
    let want = Tensor::<2>::from_floats([[0.0, 0.0, (a + b).cos(), (a + b).sin()]], &device);
    let d = max_abs_diff(got, want);
    assert!(d < dtype_tol(VAL_TOL), "(j,k) plane angle is not a+b: {d:.6}");
}

/// Two-sided multiplication is still orthogonal (it must be, or the
/// `⟨C̄, B̄⟩ = ⟨C, PP⁻¹B⟩` step of the factoring fails).
#[test]
fn rotor_two_sided_is_orthogonal() {
    let device = test_device();
    let normal = Distribution::Normal(0.0, 1.0);
    let q = quat_normalize(Tensor::<2>::random([64, 4], normal, &device));
    let p = quat_normalize(Tensor::<2>::random([64, 4], normal, &device));
    let v = Tensor::<2>::random([64, 4], normal, &device);
    let rotated = quat_mul(quat_mul(q, v.clone()), quat_conj(p));
    let n_before = (v.clone() * v).sum_dim(1);
    let n_after = (rotated.clone() * rotated).sum_dim(1);
    let d = max_rel_diff(n_after, n_before);
    assert!(d < dtype_tol(VAL_TOL), "two-sided rotation changed the norm: {d:.6}");
}

// ---------------------------------------------------------------------------
// 2. q ↦ L_q is a homomorphism, and L_q is orthogonal
// ---------------------------------------------------------------------------

#[test]
fn rot4_is_orthogonal() {
    let device = test_device();
    let q = quat_normalize(Tensor::<2>::random(
        [16, 4],
        Distribution::Normal(0.0, 1.0),
        &device,
    ));
    let r = quat_to_rot4::<2, 3>(q); // [16, 4, 4]
    let rt = r.clone().transpose();
    let prod = r.matmul(rt); // should be identity per batch
    let eye = Tensor::<2>::eye(4, &device)
        .unsqueeze_dim::<3>(0)
        .expand([16, 4, 4]);
    let d = max_abs_diff(prod, eye);
    assert!(d < dtype_tol(VAL_TOL), "L_q Lqᵀ ≠ I: max abs diff = {d:.6}");
}

#[test]
fn rot4_homomorphism() {
    // L_{a⊗b} == L_a · L_b, the property that makes the cumulative-product
    // scan equivalent to materialising and multiplying the 4×4 matrices.
    let device = test_device();
    let a = quat_normalize(Tensor::<2>::random(
        [16, 4],
        Distribution::Normal(0.0, 1.0),
        &device,
    ));
    let b = quat_normalize(Tensor::<2>::random(
        [16, 4],
        Distribution::Normal(0.0, 1.0),
        &device,
    ));

    let lhs = quat_to_rot4::<2, 3>(quat_mul(a.clone(), b.clone()));
    let rhs = quat_to_rot4::<2, 3>(a).matmul(quat_to_rot4::<2, 3>(b));
    let d = max_abs_diff(lhs, rhs);
    assert!(d < dtype_tol(VAL_TOL), "L_(a⊗b) ≠ L_a·L_b: max abs diff = {d:.6}");
}

// ---------------------------------------------------------------------------
// 3. Cross-chunk carry: split scan threading the carry == full scan
// ---------------------------------------------------------------------------

#[test]
fn cumprod_split_equals_full() {
    let device = test_device();
    let (batch, sequence, nheads, blocks) = (2, 9, 2, 2);
    let q = quat_normalize(Tensor::<5>::random(
        [batch, sequence, nheads, blocks, 4],
        Distribution::Normal(0.0, 1.0),
        &device,
    ));

    let (cum_full, final_full) = quat_cumprod(q.clone(), None);

    // Split at an arbitrary boundary, threading the carry across the seam.
    let split = 4;
    let q1 = q.clone().narrow(1, 0, split);
    let q2 = q.narrow(1, split, sequence - split);
    let (cum1, carry) = quat_cumprod(q1, None);
    let (cum2, final_split) = quat_cumprod(q2, Some(carry));
    let cum_split = Tensor::cat(vec![cum1, cum2], 1);

    let dc = max_abs_diff(cum_full, cum_split);
    let df = max_abs_diff(final_full, final_split);
    assert!(dc < dtype_tol(VAL_TOL), "split cum ≠ full cum: {dc:.6}");
    assert!(df < dtype_tol(VAL_TOL), "split final carry ≠ full: {df:.6}");
}

// ---------------------------------------------------------------------------
// 3b. Parallel scan == sequential oracle (values + grads)
//
// `quat_cumprod` is the Hillis–Steele log-depth scan. `quat_cumprod_sequential`
// below is the readable token-by-token reference. They must agree exactly, on
// both values and gradients: it is the same associative product, only in a
// different evaluation order. This pins the fast path to the oracle.
// ---------------------------------------------------------------------------

/// Sequential (O(sequence)) reference for [`quat_cumprod`]: a token-by-token
/// running product `cumₜ = qₜ ⊗ cumₜ₋₁` seeded with the carry. Kept only as the
/// test oracle for the parallel scan.
fn quat_cumprod_sequential(q_bshj4: Tensor<5>, init: Option<Tensor<4>>) -> (Tensor<5>, Tensor<4>) {
    let [batch, sequence, nheads, blocks, _four] = q_bshj4.dims();
    let device = q_bshj4.device();

    let carry0 = init.unwrap_or_else(|| {
        let w = Tensor::<4>::ones([batch, nheads, blocks, 1], &device);
        let xyz = Tensor::<4>::zeros([batch, nheads, blocks, 3], &device);
        Tensor::cat(vec![w, xyz], 3)
    });
    assert_eq!([batch, nheads, blocks, 4], carry0.dims());

    let mut carry = carry0.unsqueeze_dim::<5>(1); // [batch, 1, nheads, J, 4]
    let mut cums: Vec<Tensor<5>> = Vec::with_capacity(sequence);
    for t in 0..sequence {
        let q_t = q_bshj4.clone().narrow(1, t, 1);
        let cur = quat_mul(q_t, carry); // qₜ ⊗ (running product)
        carry = cur.clone();
        cums.push(cur);
    }
    let cum = Tensor::cat(cums, 1);
    let final_carry = carry.squeeze_dim::<4>(1);
    (cum, final_carry)
}

#[test]
fn cumprod_parallel_matches_sequential_values() {
    let device = test_device();
    // A non-power-of-two sequence exercises the identity-padded shift edges.
    let (batch, sequence, nheads, blocks) = (2, 13, 3, 2);
    let q = quat_normalize(Tensor::<5>::random(
        [batch, sequence, nheads, blocks, 4],
        Distribution::Normal(0.0, 1.0),
        &device,
    ));

    // Fresh start and a continued (random unit) carry.
    for init in [
        None,
        Some(quat_normalize(Tensor::<4>::random(
            [batch, nheads, blocks, 4],
            Distribution::Normal(0.0, 1.0),
            &device,
        ))),
    ] {
        let (cum_par, fin_par) = quat_cumprod(q.clone(), init.clone());
        let (cum_seq, fin_seq) = quat_cumprod_sequential(q.clone(), init);
        let dc = max_abs_diff(cum_par, cum_seq);
        let df = max_abs_diff(fin_par, fin_seq);
        assert!(dc < dtype_tol(VAL_TOL), "parallel vs sequential cum: {dc:.6}");
        assert!(df < dtype_tol(VAL_TOL), "parallel vs sequential final carry: {df:.6}");
    }
}

#[test]
fn cumprod_parallel_matches_sequential_grads() {
    let device = test_device();
    let (batch, sequence, nheads, blocks) = (2, 11, 2, 2);
    let q_raw = Tensor::<5>::random(
        [batch, sequence, nheads, blocks, 4],
        Distribution::Normal(0.0, 1.0),
        &device,
    );
    let head = Tensor::<5>::random(
        [batch, sequence, nheads, blocks, 4],
        Distribution::Normal(0.0, 1.0),
        &device,
    );

    // Backprop a scalar loss on `cum` through each scan. The input gradient on
    // the (normalised) quaternion must match.
    let grad_for = |parallel: bool| -> Tensor<5> {
        let p = Param::from_tensor(Tensor::from_inner(q_raw.clone()));
        let q = quat_normalize(p.val());
        let (cum, _final) = if parallel {
            quat_cumprod(q, None)
        } else {
            quat_cumprod_sequential(q, None)
        };
        let loss = (cum * Tensor::from_inner(head.clone())).sum();
        let grads = loss.backward();
        p.val().grad(&grads).expect("grad q_raw")
    };

    let d = max_abs_diff(grad_for(true), grad_for(false));
    assert!(
        d < dtype_tol(GRAD_TOL),
        "parallel vs sequential cum grad: {d:.6} (tol {})", dtype_tol(GRAD_TOL)
    );
}

// ---------------------------------------------------------------------------
// 4. Abelian collapse: single-axis quaternions ⇒ cumsum of half-angles
//    (`Complex2D`)
// ---------------------------------------------------------------------------

#[test]
fn single_axis_collapses_to_cumsum() {
    // Quaternions about a fixed axis (here î) commute. Their cumulative product
    // is the half-angle-cumsum quaternion, exactly the closed form of
    // `Complex2D`.
    let device = test_device();
    let (batch, sequence, nheads, blocks) = (2, 8, 2, 2);

    // Random per-micro-step angles θₜ. The quaternion of each micro-step is
    // (cos(θ/2), sin(θ/2), 0, 0).
    let theta_bsh1 = Tensor::<5>::random(
        [batch, sequence, nheads, blocks, 1],
        Distribution::Normal(0.0, 0.7),
        &device,
    );
    let half = theta_bsh1.clone() * 0.5;
    let zeros = Tensor::<5>::zeros([batch, sequence, nheads, blocks, 1], &device);
    let q = Tensor::cat(
        vec![half.clone().cos(), half.sin(), zeros.clone(), zeros],
        4,
    );

    let (cum, _final) = quat_cumprod(q, None);

    // Closed form: cumulative half-angle Φₜ/2 = cumsum(θ/2), rebuilt as a quaternion.
    let cum_half = (theta_bsh1 * 0.5).cumsum(1);
    let zeros2 = Tensor::<5>::zeros([batch, sequence, nheads, blocks, 1], &device);
    let expected = Tensor::cat(
        vec![
            cum_half.clone().cos(),
            cum_half.sin(),
            zeros2.clone(),
            zeros2,
        ],
        4,
    );

    let d = max_abs_diff(cum, expected);
    assert!(
        d < dtype_tol(VAL_TOL),
        "single-axis cumprod ≠ half-angle cumsum: {d:.6}"
    );
}

// ---------------------------------------------------------------------------
// 5. k=2 cross-check: the abelian restriction of the quaternion pathway
//    reproduces the *production* rotation (`apply_rope_trick`, the `Complex2D`
//    kind).
// ---------------------------------------------------------------------------

/// A single quaternion's left-multiplication `L_q` is **isoclinic**: with
/// `q = (cos φ, sin φ, 0, 0)` it rotates both the `(0,1)` and `(2,3)` planes of
/// its 4-block by the same angle `φ`. The production `apply_rope_trick`
/// (interleaved) rotates each 2-pair `(0,1),(2,3),…` by its own angle.
///
/// The test restricts the quaternion machinery to a single fixed axis (the
/// abelian case). It also locks the two rotation pairs of each block to a
/// shared angle. Then the two pathways must agree **exactly**, and the
/// non-abelian `quat_cumprod` collapses to the cumulative angle of `Complex2D`.
/// This ties the quaternion code to the abelian `Complex2D` implementation at
/// `k = 2`.
#[test]
fn k2_quaternion_matches_production_rotation() {
    let device = test_device();
    let (batch, sequence, nheads, blocks) = (2, 6, 2, 2); // state_rank = 4·blocks = 8
    let state_rank = blocks * 4;

    // Per-micro-step, per-block single-axis angle increments aₜⱼ about the î axis.
    let a_bshj = Tensor::<4>::random(
        [batch, sequence, nheads, blocks],
        Distribution::Normal(0.0, 0.6),
        &device,
    );

    // ── Quaternion pathway (single-axis î): qₜ = (cos a, sin a, 0, 0) ────────
    let a_bshj1 = a_bshj.clone().unsqueeze_dim::<5>(4); // [b,s,h,J,1]
    let zeros = Tensor::<5>::zeros([batch, sequence, nheads, blocks, 1], &device);
    let q = Tensor::cat(
        vec![a_bshj1.clone().cos(), a_bshj1.sin(), zeros.clone(), zeros],
        4,
    ); // [b,s,h,J,4]
    let (qcum, _final) = quat_cumprod(q, None);

    let bvec = Tensor::<4>::random(
        [batch, sequence, nheads, state_rank],
        Distribution::Normal(0.0, 1.0),
        &device,
    );
    let b_quat = rotate_state_rank_blocks::<4, 5>(bvec.clone(), qcum);

    // ── Production Complex2D rotation ───────────────────────────────────────
    // Cumulative per-block angle Φⱼ = cumsum(aⱼ). Single-axis quaternions
    // commute, so the angle of the product is the sum. The test duplicates Φⱼ
    // across the two interleaved pairs of each block:
    // angles = [Φ⁰, Φ⁰, Φ¹, Φ¹, …].
    let phi_bshj = a_bshj.cumsum(1);
    let angles_bshr2 = phi_bshj
        .unsqueeze_dim::<5>(4) // [b,s,h,J,1]
        .expand([batch, sequence, nheads, blocks, 2]) // [b,s,h,J,2]
        .reshape([batch, sequence, nheads, state_rank / 2]); // [b,s,h,r/2]
    let b_rope_trick = apply_rope_trick::<4>(bvec, angles_bshr2, /* rotate_pairwise = */ true);

    let d = max_abs_diff(b_quat, b_rope_trick);
    assert!(
        d < dtype_tol(VAL_TOL),
        "k=2 quaternion vs production apply_rope_trick: max abs diff = {d:.6} (tol {})", dtype_tol(VAL_TOL)
    );
}

// ---------------------------------------------------------------------------
// 6. Non-commutativity is real and load-bearing (the expressivity beyond
//    `Complex2D`)
// ---------------------------------------------------------------------------

/// Two generic (multi-axis) quaternions do **not** commute. So swapping the
/// order of two rotation micro-steps changes the cumulative rotation. No
/// `cumsum`-of-angles (abelian `Complex2D`) can represent this change. This is
/// the structural source of the extra state-tracking power.
#[test]
fn rotation_order_matters_for_generic_quaternions() {
    let device = test_device();
    let a = quat_normalize(Tensor::<2>::random(
        [8, 4],
        Distribution::Normal(0.0, 1.0),
        &device,
    ));
    let b = quat_normalize(Tensor::<2>::random(
        [8, 4],
        Distribution::Normal(0.0, 1.0),
        &device,
    ));
    let ab = quat_mul(a.clone(), b.clone());
    let ba = quat_mul(b, a);
    // a⊗b and b⊗a should differ materially for random (non-coaxial) quaternions.
    let d = max_abs_diff(ab, ba);
    assert!(
        d > 1e-2,
        "expected non-commuting quaternions to differ, got {d:.6}"
    );
}

// ---------------------------------------------------------------------------
// 7. Data-dependent materialisation: quat_from_scaled_axis
// ---------------------------------------------------------------------------

#[test]
fn scaled_axis_is_unit_and_identity_at_zero() {
    let device = test_device();
    // Random generators → unit quaternions.
    let g = Tensor::<2>::random([32, 3], Distribution::Normal(0.0, 1.0), &device);
    let q = quat_from_scaled_axis(g);
    let norm = (q.clone() * q).sum_dim(1).sqrt();
    let d_unit = max_abs_diff(norm, Tensor::<2>::ones([32, 1], &device));
    assert!(
        d_unit < dtype_tol(VAL_TOL),
        "quat_from_scaled_axis not unit norm: {d_unit:.6}"
    );

    // Zero generator (e.g. Δ → 0) → identity quaternion (1, 0, 0, 0).
    let zero = Tensor::<2>::zeros([4, 3], &device);
    let q0 = quat_from_scaled_axis(zero);
    let ident = Tensor::cat(
        vec![
            Tensor::<2>::ones([4, 1], &device),
            Tensor::<2>::zeros([4, 3], &device),
        ],
        1,
    );
    let d_id = max_abs_diff(q0, ident);
    assert!(
        d_id < dtype_tol(VAL_TOL),
        "zero generator ≠ identity quaternion: {d_id:.6}"
    );
}

/// True iff every element of `t` is finite (no NaN, no Inf).
fn all_finite<const D: usize>(t: Tensor<D>) -> bool {
    !t.clone().is_nan().any().into_scalar::<bool>().to_bool()
        && !t.is_inf().any().into_scalar::<bool>().to_bool()
}

/// Regression: a generator that is **exactly zero** (Δ → 0, or a zero rotation
/// channel) must yield a *finite* gradient. The norm `angle = √(Σg²)` is finite
/// in the forward (`√0 = 0`, the identity rotation), but an unguarded `sqrt`
/// has backward `1/(2√x)·2g = ∞·0 = NaN` at the origin. The pre-`sqrt`
/// `clamp_min(div_eps(dtype))` puts the origin in `clamp_min`'s flat region, so
/// the gradient is a finite 0 there. (This is the FiLM-decoder NaN we hunted:
/// the per-position rotation generator can land on exactly zero.)
///
/// The clamp floors the **sum-of-squares** at `div_eps`, which is a representable
/// normal in every supported dtype (f64/f32/f16/bf16). A `div_eps²`-sized floor
/// would underflow to a no-op in f16 and re-open the NaN.
#[test]
fn scaled_axis_zero_generator_grad_finite() {
    let device = test_device();
    // Row 0 is the exact zero generator. The rest are generic. Mixing the two
    // checks both that the clamp guards the degenerate row and that it does not
    // disturb the ordinary rows (which still backprop normally).
    let random = Tensor::<2>::random([7, 3], Distribution::Normal(0.0, 1.0), &device);
    let raw = Tensor::cat(vec![Tensor::<2>::zeros([1, 3], &device), random], 0); // [8, 3]
    let p = Param::from_tensor(Tensor::from_inner(raw));

    let q = quat_from_scaled_axis(p.val());
    let grads = q.sum().backward();
    let dg = p.val().grad(&grads).expect("grad g");
    assert!(
        all_finite(dg),
        "quat_from_scaled_axis gradient non-finite at a zero generator"
    );
}

/// Regression companion to [`scaled_axis_zero_generator_grad_finite`] for
/// [`quat_normalize`]: a zero quaternion (all four components 0) must backprop
/// to a finite gradient. Same `sqrt`-at-origin mechanism, same pre-`sqrt`
/// `clamp_min` fix. The fix leaves a unit quaternion (sum-of-squares 1)
/// untouched.
#[test]
fn normalize_zero_quaternion_grad_finite() {
    let device = test_device();
    let random = Tensor::<2>::random([7, 4], Distribution::Normal(0.0, 1.0), &device);
    let raw = Tensor::cat(vec![Tensor::<2>::zeros([1, 4], &device), random], 0); // [8, 4]
    let p = Param::from_tensor(Tensor::from_inner(raw));

    let q = quat_normalize(p.val());
    let grads = q.sum().backward();
    let dq = p.val().grad(&grads).expect("grad q");
    assert!(
        all_finite(dq),
        "quat_normalize gradient non-finite at a zero quaternion"
    );
}

#[test]
fn scaled_axis_single_axis_matches_half_angle() {
    // g = (2φ, 0, 0) ⇒ angle = 2φ, q = (cos φ, sin φ, 0, 0): the single-axis
    // parameterisation used by the `Complex2D` collapse / cross-check above.
    let device = test_device();
    let phi = Tensor::<2>::random([16, 1], Distribution::Normal(0.0, 0.7), &device);
    let zeros = Tensor::<2>::zeros([16, 1], &device);
    let g = Tensor::cat(vec![phi.clone() * 2.0, zeros.clone(), zeros.clone()], 1); // (2φ,0,0)
    let q = quat_from_scaled_axis(g);
    let expected = Tensor::cat(vec![phi.clone().cos(), phi.sin(), zeros.clone(), zeros], 1);
    let d = max_abs_diff(q, expected);
    assert!(d < dtype_tol(VAL_TOL), "scaled-axis single-axis mismatch: {d:.6}");
}

// ---------------------------------------------------------------------------
// 8. Config switch (step 1): RotationKind + in-projection sizing
// ---------------------------------------------------------------------------

#[test]
fn config_rotation_channels_and_d_in_proj() {
    use crate::mamba3::mamba3::Mamba3Config;
    // state_rank=16 and the default rotation_fraction=1.0 ⇒ rotation_dim=16,
    // num_rotation_angles=8, num_quat_blocks = 16/4 = 4. The explicit half
    // below gives 8, 4 and 2.
    let base = Mamba3Config::new(64)
        .with_state_rank(16)
        .with_expand(2)
        .with_per_head_dim(8);
    assert_eq!(base.rotation_fraction, 1.0);
    assert_eq!(base.rotation_dim(), 16);

    // The default is the abelian kind. Its rotation sub-projection of `in_proj`
    // has one channel for each angle
    // (num_rotation_channels == num_rotation_angles).
    assert_eq!(base.rotation, RotationKind::Complex2D);
    assert_eq!(base.spec().num_rotation_channels(), base.spec().num_rotation_angles());
    let complex2d_d_in_proj = 2 * base.d_inner()
        + 2 * base.ngroups * base.state_rank * base.mimo_rank
        + 3 * base.nheads()
        + base.spec().num_rotation_angles();
    assert_eq!(base.d_in_proj(), complex2d_d_in_proj);

    // Quaternion4D: rotation channels = nheads · 3 · num_quat_blocks (an
    // axis·angle generator per head and block), reflected in d_in_proj.
    let q = base.clone().with_rotation(RotationKind::Quaternion4D);
    assert_eq!(q.spec().num_quat_blocks(), 4); // 16 / 4, the default full rotation
    assert_eq!(q.spec().num_rotation_channels(), q.nheads() * 3 * 4);
    // an explicit half is still honoured (and still whole 4-blocks)
    let q_half = q.clone().with_rotation_fraction(0.5);
    assert_eq!(q_half.spec().num_quat_blocks(), 2);
    assert_eq!(q_half.rotation_dim(), 8);
    let q_expected = 2 * q.d_inner()
        + 2 * q.ngroups * q.state_rank * q.mimo_rank
        + 3 * q.nheads()
        + q.nheads() * 3 * q.spec().num_quat_blocks();
    assert_eq!(q.rotation_dim(), q.state_rank);
    assert_eq!(q.d_in_proj(), q_expected);
    // The two pathways differ only in the rotation-channel count.
    assert_eq!(
        q.d_in_proj() as i64 - base.d_in_proj() as i64,
        q.spec().num_rotation_channels() as i64 - base.spec().num_rotation_channels() as i64
    );

    // Rotor4D: the same blocks, but a generator per *factor*. So it has twice
    // the channels of Quaternion4D, and twice the block axis of the scan.
    let r = base.with_rotation(RotationKind::Rotor4D);
    assert_eq!(r.spec().num_quat_blocks(), q.spec().num_quat_blocks());
    assert_eq!(r.spec().num_rotation_blocks(), 2 * q.spec().num_quat_blocks());
    assert_eq!(r.spec().num_rotation_channels(), 2 * q.spec().num_rotation_channels());
    assert_eq!(
        r.d_in_proj(),
        q.d_in_proj() + q.spec().num_rotation_channels(),
        "the extra right-factor generators are the only size difference"
    );
    assert_eq!(
        r.init(&Default::default()).spec.num_rotation_blocks(),
        r.spec().num_rotation_blocks()
    );
}

/// The rotation channels are laid out `[head][2·blocks][3]` with the **left**
/// factors first: zeroing the second half must reproduce `Quaternion4D`
/// exactly, on `B`, on `C` and on the accumulator. This is what lets the two
/// kinds share one generator projection, one scan and one normalisation.
#[test]
fn rotor_generator_channels_are_left_then_right() {
    let device = test_device();
    let (batch, sequence, nheads, blocks) = (2, 4, 3, 2);
    let state_rank = blocks * 4;
    let normal = Distribution::Normal(0.0, 1.0);

    let left_bshj3 = Tensor::<5>::random([batch, sequence, nheads, blocks, 3], normal, &device);
    let zero_bshj3 = Tensor::<5>::zeros([batch, sequence, nheads, blocks, 3], &device);
    let rot_quat = left_bshj3
        .clone()
        .reshape([batch, sequence, nheads * blocks * 3]);
    let rot_rotor = Tensor::cat(vec![left_bshj3, zero_bshj3], 3).reshape([
        batch,
        sequence,
        nheads * 2 * blocks * 3,
    ]);

    let dt = Tensor::<3>::random(
        [batch, sequence, nheads],
        Distribution::Uniform(0.1, 1.0),
        &device,
    );
    let b = Tensor::<5>::random([batch, sequence, 1, nheads, state_rank], normal, &device);
    let c = Tensor::<5>::random([batch, sequence, 1, nheads, state_rank], normal, &device);
    let spec = |kind| RotationSpec {
        kind,
        rotation_dim: state_rank,
        range: 2.0,
    };

    let (b_q, c_q, st_q) = rotate_bc_forward(
        Some(rot_quat),
        dt.clone(),
        RotationState::identity_quaternion(batch, nheads, blocks, &device),
        b.clone(),
        c.clone(),
        1,
        spec(RotationKind::Quaternion4D),
        None,
    );
    let (b_r, c_r, st_r) = rotate_bc_forward(
        Some(rot_rotor),
        dt,
        RotationState::identity_rotor(batch, nheads, blocks, &device),
        b,
        c,
        1,
        spec(RotationKind::Rotor4D),
        None,
    );

    let (left_r, right_r) = split_rotor(st_r.rotor());
    let ident = {
        let w = Tensor::ones([batch, nheads, blocks, 1], &device);
        let xyz = Tensor::zeros([batch, nheads, blocks, 3], &device);
        Tensor::cat(vec![w, xyz], 3)
    };
    for (what, d) in [
        ("B", max_abs_diff(b_q, b_r)),
        ("C", max_abs_diff(c_q, c_r)),
        ("left accumulator", max_abs_diff(st_q.quaternion(), left_r)),
        ("right accumulator", max_abs_diff(ident, right_r)),
    ] {
        assert!(
            d < dtype_tol(VAL_TOL),
            "{what}: a zero right generator is not the identity rotor ({d:.6})"
        );
    }
}

/// The block stores its [`RotationKind`] in its spec, a `#[module(skip)]`
/// field (a non-parameter constant). So the record must not hold it. But the
/// field must survive a `into_record` → `load_record` round-trip. Its value comes from the
/// module that loads the record. The loaded block must still run the quaternion
/// path.
#[test]
fn quaternion_rotation_field_survives_record_roundtrip() {
    use crate::mamba3::mamba3::Mamba3Config;
    use crate::mamba3::scan_options::Mamba3ScanOptions;
    use burn::module::Module;
    let device = test_device();
    let cfg = Mamba3Config::new(32)
        .with_state_rank(16)
        .with_expand(2)
        .with_per_head_dim(8)
        .with_rotation(RotationKind::Quaternion4D);

    let block = cfg.init(&device);
    assert_eq!(block.spec.rotation, RotationKind::Quaternion4D);

    // Round-trip the record into a freshly-initialised (same-config) block.
    let record = block.clone().into_record();
    let block2 = cfg.init(&device).load_record(record);
    assert_eq!(block2.spec.rotation, RotationKind::Quaternion4D);

    // The loaded block still runs the quaternion forward.
    let x = Tensor::<3>::random([2, 4, 32], Distribution::Normal(0.0, 1.0), &device);
    let (out, _) = block2.forward(x, None, Mamba3ScanOptions::new(SsdPath::Minimal), None);
    assert_eq!([2, 4, 32], out.dims());
}

/// The chunked `forward` of a quaternion block must equal its recurrent `step`
/// unrolling. This is the same parity guarantee that the abelian path
/// satisfies, here for the non-abelian quaternion rotation. The chunked
/// `quat_cumprod` and the single-step `quat_mul` both feed the unchanged
/// double-ssd SSD scan. Both the left-isoclinic and the full-`SO(4)` kind run
/// it.
fn quaternion_forward_step_parity_kind(kind: RotationKind, rotation_fraction: f64, mimo_rank: usize) {
    use crate::mamba3::mamba3::Mamba3Config;
    use crate::mamba3::scan_options::Mamba3ScanOptions;
    let device = test_device();
    let model = Mamba3Config::new(32)
        .with_state_rank(16)
        .with_expand(2)
        .with_per_head_dim(8)
        .with_mimo_rank(mimo_rank)
        .with_rotation_fraction(rotation_fraction)
        .with_rotation(kind)
        .init(&device);

    let (batch, seq) = (2, 5);
    let input = Tensor::<3>::random([batch, seq, 32], Distribution::Normal(0.0, 1.0), &device);

    // Chunked forward (fresh cache ⇒ double-ssd quaternion pathway).
    let (out_fwd, _cache) = model.forward(input.clone(), None, Mamba3ScanOptions::new(SsdPath::Minimal), None);

    // Recurrent step unrolling from a fresh cache.
    let mut cache = None;
    let mut outs: Vec<Tensor<3>> = Vec::with_capacity(seq);
    for t in 0..seq {
        let x_t = input.clone().narrow(1, t, 1).squeeze_dim::<2>(1); // [batch, d_model]
        let (o, c) = model.step(x_t, cache);
        outs.push(o.unsqueeze_dim::<3>(1));
        cache = Some(c);
    }
    let out_step = Tensor::cat(outs, 1);

    let d = max_abs_diff(out_fwd, out_step);
    assert!(
        d < dtype_tol(1e-3),
        "{kind:?} forward vs step parity (rotation_fraction={rotation_fraction}, mimo_rank={mimo_rank}): {d:.6}"
    );
}

fn quaternion_forward_step_parity(rotation_fraction: f64, mimo_rank: usize) {
    quaternion_forward_step_parity_kind(RotationKind::Quaternion4D, rotation_fraction, mimo_rank);
}

#[test]
fn quaternion_block_forward_step_parity_full_rotation() {
    quaternion_forward_step_parity(1.0, 1);
}

#[test]
fn quaternion_block_forward_step_parity_partial_rotation() {
    quaternion_forward_step_parity(0.5, 1);
}

#[test]
fn quaternion_block_forward_step_parity_quarter_rotation() {
    // state_rank = 16, rotation_fraction = 0.25 ⇒ 1 quaternion block + 12 real dims.
    quaternion_forward_step_parity(0.25, 1);
}

#[test]
fn rotor_block_forward_step_parity_quarter_rotation() {
    quaternion_forward_step_parity_kind(RotationKind::Rotor4D, 0.25, 1);
}

#[test]
fn quaternion_block_forward_step_parity_mimo() {
    quaternion_forward_step_parity(1.0, 2);
}

#[test]
fn rotor_block_forward_step_parity_full_rotation() {
    quaternion_forward_step_parity_kind(RotationKind::Rotor4D, 1.0, 1);
}

#[test]
fn rotor_block_forward_step_parity_partial_rotation() {
    quaternion_forward_step_parity_kind(RotationKind::Rotor4D, 0.5, 1);
}

#[test]
fn rotor_block_forward_step_parity_mimo() {
    quaternion_forward_step_parity_kind(RotationKind::Rotor4D, 1.0, 2);
}

/// Split-prefill continuity for Quaternion4D. A single `forward` over the full
/// sequence must equal a split `forward(prefix)` → `forward(suffix)` that
/// threads the cache across the seam. This exercises the cross-chunk quaternion
/// carry at the block level.
fn quaternion_split_prefill_matches_full_kind(kind: RotationKind) {
    use crate::mamba3::mamba3::Mamba3Config;
    use crate::mamba3::scan_options::Mamba3ScanOptions;
    let device = test_device();
    let model = Mamba3Config::new(32)
        .with_state_rank(16)
        .with_expand(2)
        .with_per_head_dim(8)
        .with_rotation_fraction(0.5)
        .with_rotation(kind)
        .init(&device);

    let (batch, seq, split) = (2, 6, 4);
    let input = Tensor::<3>::random([batch, seq, 32], Distribution::Normal(0.0, 1.0), &device);

    let (out_full, cache_full) = model.forward(input.clone(), None, Mamba3ScanOptions::new(SsdPath::Minimal), None);

    let prefix = input.clone().narrow(1, 0, split);
    let suffix = input.narrow(1, split, seq - split);
    let (out_pre, mid) = model.forward(prefix, None, Mamba3ScanOptions::new(SsdPath::Minimal), None);
    let (out_suf, cache_split) = model.forward(suffix, Some(mid), Mamba3ScanOptions::new(SsdPath::Minimal), None);
    let out_cat = Tensor::cat(vec![out_pre, out_suf], 1);

    let d_out = max_abs_diff(out_full, out_cat);
    assert!(
        d_out < dtype_tol(1e-3),
        "{kind:?} split-prefill output mismatch: {d_out:.6}"
    );

    // The final state must also match. The default scan options select the
    // single-SSD pathway for Quaternion4D too (forward_single_ssd supports it).
    let s_full = cache_full.ssm_bhpr;
    let s_split = cache_split.ssm_bhpr;
    let d_state = max_abs_diff(s_full, s_split);
    assert!(
        d_state < dtype_tol(1e-3),
        "{kind:?} split-prefill final-state mismatch: {d_state:.6}"
    );
}

#[test]
fn quaternion_split_prefill_matches_full() {
    quaternion_split_prefill_matches_full_kind(RotationKind::Quaternion4D);
}

/// The cache carries both `SO(4)` factors across the seam. Only this test would
/// find a right factor that the cache dropped.
#[test]
fn rotor_split_prefill_matches_full() {
    quaternion_split_prefill_matches_full_kind(RotationKind::Rotor4D);
}

/// Gradient parity for Quaternion4D. Backprop through the chunked `forward` and
/// through the recurrent `step` unrolling must agree (same function ⇒ same
/// gradients). So the test checks that the backward path through the quaternion
/// scan matches the recurrent form.
fn quaternion_forward_step_grad_parity_kind(kind: RotationKind) {
    use crate::mamba3::mamba3::Mamba3Config;
    use crate::mamba3::scan_options::Mamba3ScanOptions;
    let device = test_device();
    let model = Mamba3Config::new(32)
        .with_state_rank(16)
        .with_expand(2)
        .with_per_head_dim(8)
        .with_rotation_fraction(1.0)
        .with_rotation(kind)
        .init(&device.clone().autodiff());

    let (batch, seq) = (2, 4);
    let input = Tensor::<3>::random([batch, seq, 32], Distribution::Normal(0.0, 1.0), &device);
    let head = Tensor::<3>::random([batch, seq, 32], Distribution::Normal(0.0, 1.0), &device);

    // Fresh autodiff leaves per path.
    let p_fwd = Param::from_tensor(Tensor::from_inner(input.clone()));
    let p_step = Param::from_tensor(Tensor::from_inner(input));

    // Chunked forward.
    let (out_fwd, _) = model.forward(p_fwd.val(), None, Mamba3ScanOptions::new(SsdPath::Minimal), None);
    let loss_fwd = (out_fwd * Tensor::from_inner(head.clone())).sum();
    let g_fwd = loss_fwd.backward();
    let d_in_fwd = p_fwd.val().grad(&g_fwd).expect("grad input (forward)");
    let d_w_fwd = model
        .in_proj
        .weight
        .val()
        .grad(&g_fwd)
        .expect("grad in_proj (forward)");

    // Recurrent step unrolling.
    let mut cache = None;
    let mut outs: Vec<Tensor<3>> = Vec::with_capacity(seq);
    for t in 0..seq {
        let x_t = p_step.val().narrow(1, t, 1).squeeze_dim::<2>(1);
        let (o, c) = model.step(x_t, cache);
        outs.push(o.unsqueeze_dim::<3>(1));
        cache = Some(c);
    }
    let out_step = Tensor::cat(outs, 1);
    let loss_step = (out_step * Tensor::from_inner(head)).sum();
    let g_step = loss_step.backward();
    let d_in_step = p_step.val().grad(&g_step).expect("grad input (step)");
    let d_w_step = model
        .in_proj
        .weight
        .val()
        .grad(&g_step)
        .expect("grad in_proj (step)");

    let d_in = max_abs_diff(d_in_fwd, d_in_step);
    let d_w = max_abs_diff(d_w_fwd, d_w_step);
    assert!(
        d_in < dtype_tol(1e-2),
        "{kind:?} forward/step input-grad mismatch: {d_in:.6}"
    );
    assert!(
        d_w < dtype_tol(1e-2),
        "{kind:?} forward/step in_proj-grad mismatch: {d_w:.6}"
    );
}

#[test]
fn quaternion_forward_step_grad_parity() {
    quaternion_forward_step_grad_parity_kind(RotationKind::Quaternion4D);
}

#[test]
fn rotor_forward_step_grad_parity() {
    quaternion_forward_step_grad_parity_kind(RotationKind::Rotor4D);
}

/// Every field of a Mamba-3 cache, compared: the state, the tap FIFO, and
/// the cumulative rotation.
///
/// The function compares the rotation that the stored number *represents*, not
/// the number itself. `wrap_angle` reduces mod 2π. So two representatives of one
/// rotation differ by a whole turn whenever the two paths land on opposite
/// sides of the cut. A comparison of `(sin, cos)` ignores that whole turn.
fn assert_cache_parity(
    label: &str,
    a: crate::mamba3::cache::Mamba3Cache,
    b: crate::mamba3::cache::Mamba3Cache,
) {
    let d = max_abs_diff(a.ssm_bhpr, b.ssm_bhpr);
    assert!(d < dtype_tol(VAL_TOL), "{label}: state: {d:.3e}");

    let fifo = "the default carry-over tap keeps its tap FIFO";
    let (fifo_a, fifo_b) = (a.frame.tap_fifo.expect(fifo), b.frame.tap_fifo.expect(fifo));
    let d = max_abs_diff(fifo_a.b_bumhr, fifo_b.b_bumhr);
    assert!(d < dtype_tol(VAL_TOL), "{label}: tap FIFO B: {d:.3e}");
    let d = max_abs_diff(fifo_a.x_buhp, fifo_b.x_buhp);
    assert!(d < dtype_tol(VAL_TOL), "{label}: tap FIFO x: {d:.3e}");

    let (a, b) = (a.frame.rotation.angle(), b.frame.rotation.angle());
    let d = max_abs_diff(a.clone().sin(), b.clone().sin()).max(max_abs_diff(a.cos(), b.cos()));
    assert!(d < dtype_tol(VAL_TOL), "{label}: cumulative rotation: {d:.3e}");
}

/// Full parity (**output, cache and gradients**) for the abelian angle scan,
/// at write lengths on both sides of
/// [`prefix_sum`](crate::mamba3::helpers::prefix_sum)'s blocking threshold.
///
/// `step` scans the `micro_steps` of one token at a time and carries the rest
/// through the cache. So its axis is `u`, below
/// [`scan_block`](crate::mamba3::helpers::scan_block) at any usable `u`, and
/// `step` never takes the blocked branch. That makes `step` an oracle that
/// outlives each algorithm that `forward` can build the prefix with:
/// `Tensor::cumsum`, the blocked scan, or a later replacement. This is the
/// whole point of pinning the contract here, not against the op.
///
/// The cases are the branch cases:
/// - a write axis inside one block,
/// - one that spans several blocks exactly, reached through `micro_steps`,
/// - one with a partial last block.
///
/// `micro_steps` multiplies the axis, and this makes the cost of the scan
/// matter. Every *other* `Complex2D` forward/step test in the crate runs at a
/// write length of 18 or less, i.e. entirely on the unblocked branch. So this
/// test is the one that covers the blocked branch. If a change re-tunes the
/// block rule, the [`scan_block`](crate::mamba3::helpers::scan_block) assertion
/// fails loudly. So the test does not silently lose that coverage.
#[test]
fn complex_angle_scan_forward_step_parity() {
    use crate::mamba3::helpers::scan_block;
    use crate::mamba3::mamba3::Mamba3Config;
    use crate::mamba3::scan_options::Mamba3ScanOptions;

    let device = test_device();
    // (tokens, micro_steps, expected to take the blocked branch)
    for (tokens, micro_steps, blocked) in [(8, 1, false), (16, 2, true), (24, 1, true)] {
        let write_len = tokens * micro_steps;
        let label = format!("tokens={tokens} u={micro_steps} write_len={write_len}");
        assert_eq!(
            blocked,
            scan_block(write_len) < write_len,
            "{label}: the scan's branch moved. Pick the lengths again so that \
             both branches stay covered"
        );

        let model = Mamba3Config::new(32)
            .with_state_rank(16)
            .with_expand(2)
            .with_per_head_dim(8)
            .with_micro_steps(micro_steps)
            .with_rotation(RotationKind::Complex2D)
            .init(&device.clone().autodiff());

        let x = Tensor::<3>::random([2, tokens, 32], Distribution::Normal(0.0, 1.0), &device);
        let head = Tensor::<3>::random([2, tokens, 32], Distribution::Normal(0.0, 1.0), &device);
        // Fresh autodiff leaves per path, so the two backwards are independent.
        let p_fwd = Param::from_tensor(Tensor::from_inner(x.clone()));
        let p_step = Param::from_tensor(Tensor::from_inner(x));

        // Chunked: one scan over the whole write axis.
        let (out_fwd, cache_fwd) = model.forward(p_fwd.val(), None, Mamba3ScanOptions::default(), None);

        // Recurrent: `micro_steps` plain adds per token, no scan anywhere.
        let mut cache = None;
        let mut outs: Vec<Tensor<3>> = Vec::with_capacity(tokens);
        for t in 0..tokens {
            let x_t = p_step.val().narrow(1, t, 1).squeeze_dim::<2>(1);
            let (o, c) = model.step(x_t, cache);
            outs.push(o.unsqueeze_dim::<3>(1));
            cache = Some(c);
        }
        let out_step = Tensor::cat(outs, 1);
        let cache_step = cache.expect("a non-empty sequence");

        // ── Output ───────────────────────────────────────────────────────────
        let d = max_abs_diff(out_fwd.clone(), out_step.clone());
        assert!(d < dtype_tol(VAL_TOL), "{label}: forward vs step output: {d:.3e}");

        // ── State ────────────────────────────────────────────────────────────
        assert_cache_parity(&label, cache_fwd, cache_step);

        // ── Gradients ────────────────────────────────────────────────────────
        let grads_of = |out: Tensor<3>, p: &Param<Tensor<3>>| {
            let g = (out * Tensor::from_inner(head.clone())).sum().backward();
            (
                p.val().grad(&g).expect("grad input"),
                model.in_proj.weight.val().grad(&g).expect("grad in_proj"),
                model.dt_bias_h.val().grad(&g).expect("grad dt_bias_h"),
            )
        };
        let (in_f, w_f, dt_f) = grads_of(out_fwd, &p_fwd);
        let (in_s, w_s, dt_s) = grads_of(out_step, &p_step);
        for (name, d) in [
            ("input", max_rel_diff(in_s, in_f)),
            ("in_proj.weight", max_rel_diff(w_s, w_f)),
            ("dt_bias_h", max_rel_diff(dt_s, dt_f)),
        ] {
            assert!(d < dtype_tol(GRAD_TOL), "{label}: {name} gradient: {d:.3e}");
        }
    }
}

/// The scan's **carry-in**, at full parity. A split prefill whose
/// *continuation* is long enough to take the blocked branch must land exactly
/// where one call does. This holds for the output, every cache field, and the
/// gradients.
///
/// The cached angle enters the scan as its initial value. It rides the block
/// offset and costs no pass of its own. So an error in it (a dropped angle, or
/// a broadcast along the wrong axis) is invisible to any test whose second call
/// is short. The other split-prefill tests continue into calls of 12 write
/// positions or fewer, entirely on the unblocked branch.
#[test]
fn complex_angle_scan_split_prefill_parity() {
    use crate::mamba3::helpers::scan_block;
    use crate::mamba3::mamba3::Mamba3Config;
    use crate::mamba3::scan_options::Mamba3ScanOptions;

    let device = test_device();
    let (head_tokens, tail_tokens) = (6, 24);
    let tokens = head_tokens + tail_tokens;
    assert!(
        scan_block(tail_tokens) < tail_tokens,
        "the continuation must take the blocked branch. Otherwise, the carry-in \
         that this test exercises is not the blocked one. Lengthen the continuation"
    );

    let model = Mamba3Config::new(32)
        .with_state_rank(16)
        .with_expand(2)
        .with_per_head_dim(8)
        .with_rotation(RotationKind::Complex2D)
        .init(&device.clone().autodiff());

    let x = Tensor::<3>::random([2, tokens, 32], Distribution::Normal(0.0, 1.0), &device);
    let head = Tensor::<3>::random([2, tokens, 32], Distribution::Normal(0.0, 1.0), &device);
    // Fresh autodiff leaves per path, so the two backwards are independent.
    let p_whole = Param::from_tensor(Tensor::from_inner(x.clone()));
    let p_split = Param::from_tensor(Tensor::from_inner(x));
    let scan_options = Mamba3ScanOptions::default();

    let (out_whole, cache_whole) = model.forward(p_whole.val(), None, scan_options.clone(), None);

    let xs = p_split.val();
    let (out_a, mid) = model.forward(xs.clone().narrow(1, 0, head_tokens), None, scan_options.clone(), None);
    let (out_b, cache_split) = model.forward(
        xs.narrow(1, head_tokens, tail_tokens),
        Some(mid),
        scan_options.clone(),
        None,
    );
    let out_split = Tensor::cat(vec![out_a, out_b], 1);

    let d = max_abs_diff(out_whole.clone(), out_split.clone());
    assert!(d < dtype_tol(VAL_TOL), "split prefill output: {d:.3e}");
    assert_cache_parity("split prefill", cache_whole, cache_split);

    let grads_of = |out: Tensor<3>, p: &Param<Tensor<3>>| {
        let g = (out * Tensor::from_inner(head.clone())).sum().backward();
        (
            p.val().grad(&g).expect("grad input"),
            model.in_proj.weight.val().grad(&g).expect("grad in_proj"),
            model.dt_bias_h.val().grad(&g).expect("grad dt_bias_h"),
        )
    };
    let (in_w, w_w, dt_w) = grads_of(out_whole, &p_whole);
    let (in_s, w_s, dt_s) = grads_of(out_split, &p_split);
    for (name, d) in [
        ("input", max_abs_diff(in_w, in_s)),
        ("in_proj.weight", max_abs_diff(w_w, w_s)),
        ("dt_bias_h", max_abs_diff(dt_w, dt_s)),
    ] {
        assert!(d < dtype_tol(GRAD_TOL), "split prefill: {name} gradient: {d:.3e}");
    }
}

/// The right factor must be *trainable*, not merely present: gradient has to
/// reach the second half of every head's generator channels. A forward that
/// dropped the right factor (or built it from the same channels as the left)
/// would still pass every value-parity test above. It would fail here.
#[test]
fn rotor_right_factor_channels_receive_gradient() {
    use crate::mamba3::mamba3::Mamba3Config;
    use crate::mamba3::scan_options::Mamba3ScanOptions;
    let device = test_device();
    let cfg = Mamba3Config::new(32)
        .with_state_rank(16)
        .with_expand(2)
        .with_per_head_dim(8)
        .with_rotation(RotationKind::Rotor4D);
    let model = cfg.init(&device.clone().autodiff());

    let x = Tensor::<3>::random([2, 5, 32], Distribution::Normal(0.0, 1.0), &device);
    let (y, _) = model.forward(Tensor::from_inner(x), None, Mamba3ScanOptions::new(SsdPath::Minimal), None);
    let grads = y.sum().backward();
    let g = model
        .in_proj
        .weight
        .val()
        .grad(&grads)
        .expect("grad in_proj");

    // Columns: [… | rotation], and inside it [head][2·blocks][3].
    let [d_model, d_in_proj] = g.dims();
    let (nheads, blocks) = (cfg.nheads(), cfg.spec().num_quat_blocks());
    let rot = g
        .narrow(
            1,
            d_in_proj - cfg.spec().num_rotation_channels(),
            cfg.spec().num_rotation_channels(),
        )
        .reshape([d_model, nheads, 2 * blocks, 3]);
    for (half, name) in [(0, "left"), (blocks, "right")] {
        let m: f32 = rot
            .clone()
            .narrow(2, half, blocks)
            .abs()
            .max()
            .into_scalar();
        assert!(
            m > 1e-8,
            "no gradient reaches the {name} factor's generator channels ({m:e})"
        );
    }
}

// ---------------------------------------------------------------------------
// 9. Cache accumulator variant (step 2): RotationState
// ---------------------------------------------------------------------------

#[test]
fn rotation_state_constructors_and_accessors() {
    let device = test_device();

    let a = RotationState::zeros_angle(2, 3, 4, &device);
    a.sanity();
    assert_eq!(a.clone().angle().dims(), [2, 3, 4]);

    let r = RotationState::identity_rotor(2, 3, 5, &device);
    r.sanity();
    // Both factors stacked along one block axis, both the identity.
    let rt = r.rotor();
    assert_eq!(rt.dims(), [2, 3, 10, 4]);
    let (left, right) = split_rotor(rt);
    assert_eq!(left.dims(), [2, 3, 5, 4]);
    assert_eq!(
        max_abs_diff(left.clone(), right),
        0.0,
        "both rotor factors start at the identity"
    );
    assert_eq!(
        RotationState::identity(RotationKind::Rotor4D, 2, 3, 4, 5, &device)
            .rotor()
            .dims(),
        [2, 3, 10, 4]
    );

    let q = RotationState::identity_quaternion(2, 3, 5, &device);
    q.sanity();
    let qt = q.quaternion();
    assert_eq!(qt.dims(), [2, 3, 5, 4]);
    // Identity quaternion: real part 1, vector part 0.
    let w = qt.clone().narrow(3, 0, 1);
    let xyz = qt.narrow(3, 1, 3);
    assert!(max_abs_diff(w, Tensor::<4>::ones([2, 3, 5, 1], &device)) < dtype_tol(VAL_TOL));
    assert!(max_abs_diff(xyz, Tensor::<4>::zeros([2, 3, 5, 3], &device)) < dtype_tol(VAL_TOL));
}

#[test]
#[should_panic(expected = "expected Quaternion")]
fn rotation_state_wrong_unwrap_panics() {
    let device = test_device();
    let a = RotationState::zeros_angle(1, 1, 1, &device);
    let _ = a.quaternion();
}

/// A bidirectional stack also runs with the quaternion rotation. Its one
/// layer holds a bidirectional block over two Mamba-3 blocks, one for the
/// straight pass and one for the reversed pass.
#[test]
fn quaternion_bidi_forward_runs() {
    use crate::mamba3::mamba3::Mamba3Config;
    use crate::mamba3::scan_options::Mamba3ScanOptions;
    use burn_stack::modules::{BidiBlockConfig, NetworkShape, OutputMergeConfig};
    use crate::family::{MambaBidiLayersConfig, MambaBlockConfig, MambaScanOptions};
    let device = test_device();
    let block = Mamba3Config::new(32)
        .with_state_rank(16)
        .with_expand(2)
        .with_per_head_dim(8)
        .with_rotation_fraction(1.0)
        .with_rotation(RotationKind::Quaternion4D);
    let layers = MambaBidiLayersConfig::new(
        NetworkShape::new(1),
        BidiBlockConfig::new(MambaBlockConfig::Mamba3(block), OutputMergeConfig::Mean),
    )
    .init(&device);

    let (batch, seq) = (2, 5);
    let x = Tensor::<3>::random([batch, seq, 32], Distribution::Normal(0.0, 1.0), &device);
    let (out, _caches) = layers.forward(
        x,
        None,
        MambaScanOptions::Mamba3(Mamba3ScanOptions::new(SsdPath::Minimal)),
        None,
        None,
    );
    assert_eq!([batch, seq, 32], out.dims());
}

// ---------------------------------------------------------------------------
// 10. Gradient parity: factored vs explicit agree on input gradients
// ---------------------------------------------------------------------------

struct Params {
    q_raw: Param<Tensor<5>>,
    alpha: Param<Tensor<3>>,
    x: Param<Tensor<3>>,
    b: Param<Tensor<4>>,
    c: Param<Tensor<4>>,
    init: Param<Tensor<3>>,
}

impl Params {
    fn from_inner(inp: &Inputs, q_raw: Tensor<5>) -> Self {
        Params {
            q_raw: Param::from_tensor(Tensor::from_inner(q_raw)),
            alpha: Param::from_tensor(Tensor::from_inner(inp.alpha.clone())),
            x: Param::from_tensor(Tensor::from_inner(inp.x.clone())),
            b: Param::from_tensor(Tensor::from_inner(inp.b.clone())),
            c: Param::from_tensor(Tensor::from_inner(inp.c.clone())),
            init: Param::from_tensor(Tensor::from_inner(inp.init.clone())),
        }
    }
}

struct Grads {
    d_q: Tensor<5>,
    d_alpha: Tensor<3>,
    d_x: Tensor<3>,
    d_b: Tensor<4>,
    d_c: Tensor<4>,
    d_init: Tensor<3>,
}

fn run_grads(p: &Params, head: Tensor<3>, factored: bool) -> Grads {
    // Normalise inside the graph so q_raw gets a gradient through the unit map.
    let q = quat_normalize(p.q_raw.val());
    let y = if factored {
        factored_recurrence(
            q,
            p.alpha.val(),
            p.x.val(),
            p.b.val(),
            p.c.val(),
            p.init.val(),
        )
    } else {
        explicit_recurrence(
            q,
            p.alpha.val(),
            p.x.val(),
            p.b.val(),
            p.c.val(),
            p.init.val(),
        )
    };
    let loss = (y * Tensor::from_inner(head)).sum();
    let grads = loss.backward();
    Grads {
        d_q: p.q_raw.val().grad(&grads).expect("grad q_raw"),
        d_alpha: p.alpha.val().grad(&grads).expect("grad alpha"),
        d_x: p.x.val().grad(&grads).expect("grad x"),
        d_b: p.b.val().grad(&grads).expect("grad b"),
        d_c: p.c.val().grad(&grads).expect("grad c"),
        d_init: p.init.val().grad(&grads).expect("grad init"),
    }
}

#[test]
fn factored_matches_explicit_grads() {
    let device = test_device();
    let (batch, sequence, nheads, blocks) = (2, 5, 2, 2);
    let inp = random_inputs(batch, sequence, nheads, blocks, true, &device);
    // Re-draw a raw (un-normalised) quaternion so the unit map carries gradient.
    let q_raw = Tensor::<5>::random(
        [batch, sequence, nheads, blocks, 4],
        Distribution::Normal(0.0, 1.0),
        &device,
    );
    let head = Tensor::<3>::random(
        [batch, sequence, nheads],
        Distribution::Normal(0.0, 1.0),
        &device,
    );

    let p_exp = Params::from_inner(&inp, q_raw.clone());
    let p_fac = Params::from_inner(&inp, q_raw);
    let g_exp = run_grads(&p_exp, head.clone(), false);
    let g_fac = run_grads(&p_fac, head, true);

    let pairs = [
        ("q", max_rel_diff(g_fac.d_q, g_exp.d_q)),
        ("alpha", max_rel_diff(g_fac.d_alpha, g_exp.d_alpha)),
        ("x", max_rel_diff(g_fac.d_x, g_exp.d_x)),
        ("b", max_rel_diff(g_fac.d_b, g_exp.d_b)),
        ("c", max_rel_diff(g_fac.d_c, g_exp.d_c)),
        ("init", max_rel_diff(g_fac.d_init, g_exp.d_init)),
    ];
    for (name, d) in pairs {
        assert!(
            d < dtype_tol(GRAD_TOL),
            "grad {name}: factored vs explicit max rel diff = {d:.6} (tol {})", dtype_tol(GRAD_TOL)
        );
    }
}

// ---------------------------------------------------------------------------
// 12. Rotation-disabled ablation (`RotationKind::Real1D`)
// ---------------------------------------------------------------------------

/// Zero the last `n` columns of the block's in-projection (its rotation
/// channels), so the rotation generator is identically zero.
fn without_rotation_channels(
    block: crate::mamba3::mamba3::Mamba3,
) -> crate::mamba3::mamba3::Mamba3 {
    use burn::module::Param;
    let mut block = block;
    let [d_model, d_in_proj] = block.in_proj.weight.dims();
    let keep = d_in_proj - block.spec.num_rotation_channels();
    let w = block.in_proj.weight.val();
    let device = w.device();
    block.in_proj.weight = Param::from_tensor(Tensor::cat(
        vec![
            w.narrow(1, 0, keep),
            Tensor::zeros([d_model, block.spec.num_rotation_channels()], &device),
        ],
        1,
    ));
    block.in_proj.bias = block.in_proj.bias.map(|b| {
        let b = b.val();
        Param::from_tensor(Tensor::cat(
            vec![
                b.narrow(0, 0, keep),
                Tensor::zeros([block.spec.num_rotation_channels()], &device),
            ],
            0,
        ))
    });
    block
}

/// The same block re-labelled as [`RotationKind::Real1D`]. The function
/// **drops** the trailing rotation columns of `in_proj` (it does not zero them).
/// It sets `rotation` and `rotation_dim` of the spec, so every rotation count
/// of the spec goes to zero. The two blocks share every other weight, so they
/// differ in exactly one thing: whether the rotation exists.
fn as_real1d(block: crate::mamba3::mamba3::Mamba3) -> crate::mamba3::mamba3::Mamba3 {
    use burn::module::Param;
    let mut block = block;
    let [_d_model, d_in_proj] = block.in_proj.weight.dims();
    let keep = d_in_proj - block.spec.num_rotation_channels();
    let w = block.in_proj.weight.val();
    block.in_proj.weight = Param::from_tensor(w.narrow(1, 0, keep));
    block.in_proj.bias = block
        .in_proj
        .bias
        .map(|b| Param::from_tensor(b.val().narrow(0, 0, keep)));
    block.spec.rotation = RotationKind::Real1D;
    block.spec.rotation_dim = 0;
    block
}

/// [`RotationKind::Real1D`] is *the* rotation-disabled ablation, and it must be
/// the honest one. Take a block of any kind, and remove its rotation with a zero
/// generator. Then each per-micro-step rotation is the identity. That block
/// has to agree with the `Real1D` block that never projects those channels at
/// all.
///
/// The equality is what makes `Real1D` an ablation rather than a fourth model:
/// it removes the rotation and changes nothing else.
fn real1d_matches_zeroed_rotation(kind: RotationKind) {
    use crate::mamba3::mamba3::Mamba3Config;
    use crate::mamba3::scan_options::Mamba3ScanOptions;
    let device = test_device();
    let block = Mamba3Config::new(32)
        .with_state_rank(16)
        .with_expand(2)
        .with_per_head_dim(8)
        .with_rotation(kind)
        .init(&device);

    let x = Tensor::<3>::random([2, 6, 32], Distribution::Normal(0.0, 1.0), &device);
    let (zeroed, _) = without_rotation_channels(block.clone())
        .forward(x.clone(), None, Mamba3ScanOptions::new(SsdPath::Minimal), None);
    let (real, _) = as_real1d(block).forward(x, None, Mamba3ScanOptions::new(SsdPath::Minimal), None);
    let diff = max_abs_diff(zeroed, real);
    assert!(
        diff < dtype_tol(1e-5),
        "{kind:?} with a zeroed generator differs from Real1D (max diff {diff})"
    );
}

#[test]
fn real1d_matches_zeroed_complex_rotation() {
    real1d_matches_zeroed_rotation(RotationKind::Complex2D);
}

#[test]
fn real1d_matches_zeroed_quaternion_rotation() {
    real1d_matches_zeroed_rotation(RotationKind::Quaternion4D);
}

#[test]
fn real1d_matches_zeroed_rotor_rotation() {
    real1d_matches_zeroed_rotation(RotationKind::Rotor4D);
}

/// `Real1D` spends nothing on a rotation it does not have: no in-projection
/// columns, and a rotation cache field with no accumulator tensor.
#[test]
fn real1d_projects_no_rotation_channels() {
    use crate::mamba3::mamba3::Mamba3Config;
    let base = Mamba3Config::new(32)
        .with_state_rank(16)
        .with_expand(2)
        .with_per_head_dim(8);
    let complex = base.clone();
    let real = base.with_rotation(RotationKind::Real1D);
    assert_eq!(0, real.spec().num_rotation_channels());
    assert_eq!(0, real.rotation_dim());
    assert_eq!(
        complex.d_in_proj() - complex.spec().num_rotation_angles(),
        real.d_in_proj()
    );

    let device = test_device();
    let block = real.init(&device);
    assert!(matches!(
        block.zero_rotation_state(2, &device),
        RotationState::Real(_)
    ));
}

// ---------------------------------------------------------------------------
// 13. The per-micro-step bound: axis, reachability, and the `rotation_range` knob
// ---------------------------------------------------------------------------

/// Read a `[1, n]` tensor back as a `Vec<f32>`.
fn row(t: Tensor<2>) -> Vec<f32> {
    t.into_data().try_into_vec_as::<f32>().unwrap()
}

/// The rotation that the block applies is a turn about the axis that the
/// projection *names*. The bounded generator is parallel to the raw channels
/// whatever their magnitude, and its length alone carries the angle.
///
/// The obvious way to bound a generator is to squash the three channels
/// separately. It fails exactly here. `tanh` compresses large components more
/// than small ones, so the axis would drift toward the diagonal as the
/// projection grows. The reachable set would also be a cube (angle `√3·max`
/// about the diagonal, `max` about a coordinate axis), not a ball.
///
/// f16 cannot show the monotony. At scale 2, `‖r‖ ≈ 4.58` and
/// `1 − tanh(4.58) ≈ 2·10⁻⁴`, but the f16 spacing below 1 is `4.9·10⁻⁴`. So the
/// f16 `tanh` is already 1, the angle is already the bound, and the angle at
/// scale 20 cannot be larger.
#[test]
#[cfg_attr(
    feature = "dev-f16",
    ignore = "f32 only: in f16, tanh(4.58) rounds to 1, so the angle stops growing before scale 20"
)]
fn bounded_generator_keeps_its_axis() {
    let device = test_device();
    let max_angle = 2.0 * std::f64::consts::PI;
    let dir = [2.0f32, -1.0, 0.5];
    let dir_norm = (dir.iter().map(|v| v * v).sum::<f32>()).sqrt();

    let mut last_len = 0.0f32;
    for scale in [0.05f32, 0.5, 2.0, 20.0] {
        let raw: Vec<f32> = dir.iter().map(|v| v * scale).collect();
        let r = Tensor::<1>::from_floats(raw.as_slice(), &device).reshape([1, 3]);
        let g = row(bound_rotation_vector::<2>(r, max_angle));
        let len = g.iter().map(|v| v * v).sum::<f32>().sqrt();

        // same direction as the raw channels
        for (k, gk) in g.iter().enumerate() {
            let expected = dir[k] / dir_norm * len;
            assert!(
                (gk - expected).abs() < dtype_tol(1e-5),
                "axis warped at scale {scale}: {g:?} is not parallel to {dir:?}"
            );
        }
        // magnitude bounded (attained, not exceeded, once tanh saturates) and
        // monotone in the projection's magnitude
        assert!(
            len <= max_angle as f32 + 1e-5,
            "bound exceeded at scale {scale}: {len}"
        );
        assert!(len > last_len, "angle not monotone at scale {scale}");
        last_len = len;
    }
    // the angle approaches the bound, so the whole range is usable
    assert!(
        last_len > 0.99 * max_angle as f32,
        "the bound is never approached: {last_len}"
    );
}

/// Why [`Mamba3Config::rotation_range`](crate::mamba3::mamba3::Mamba3Config::rotation_range)
/// defaults to 2 for the quaternion path.
///
/// A rotation of exactly the bound sits at `tanh`'s asymptote. There, f32 gives
/// a forward value that is exactly right and a gradient that is exactly
/// **zero**. So at `range = 1`, only a training step that the optimiser can
/// never take reaches the half-turn. The half-turn is the single most useful
/// rotation for state-tracking. At `range = 2`, the same half-turn sits at
/// `tanh = 0.5`, in the interior, with a healthy gradient.
///
/// The dead gradient is an exact 0 in f32 only. At the asymptote, the
/// derivative of `tanh` is 0 in f16 too. But the derivative of the direction
/// `r/‖r‖` along `r` is a difference of two terms that are equal in exact
/// arithmetic. In f32 they round to the same value. In f16 the division
/// backward rounds `1/‖r‖²`, and one spacing at 0.1 stays: `dw = −2⁻¹³`.
#[test]
#[cfg_attr(
    feature = "dev-f16",
    ignore = "f32 only: in f16, the direction derivative leaves one rounding spacing (dw = -2^-13), not an exact 0"
)]
fn half_turn_is_reachable_with_a_live_gradient() {
    let device = test_device();
    let pi = std::f64::consts::PI;

    // range = 2: a half-turn at ‖r‖ = atanh(0.5), differentiable.
    let interior = 0.5f64.atanh();
    let r = Param::from_tensor(Tensor::from_inner(
        Tensor::<1>::from_floats([interior as f32, 0.0, 0.0].as_slice(), &device).reshape([1, 3]),
    ));
    let q = quat_from_scaled_axis(bound_rotation_vector::<2>(r.val(), 2.0 * pi));
    let w = row(q.clone().narrow(1, 0, 1))[0];
    assert!(w.abs() < dtype_tol(1e-5), "not a half turn: w = {w}");
    let grads = q.narrow(1, 0, 1).sum().backward();
    let dw = row(r.val().grad(&grads).expect("grad r"))[0];
    assert!(
        dw.abs() > 0.1,
        "the half-turn is not differentiable at range 2: dw/dr = {dw}"
    );

    // range = 1: the same half-turn only at the asymptote, where f32's tanh is
    // exactly 1 and its derivative is exactly 0.
    let saturated = Param::from_tensor(Tensor::from_inner(
        Tensor::<1>::from_floats([10.0f32, 0.0, 0.0].as_slice(), &device).reshape([1, 3]),
    ));
    let q = quat_from_scaled_axis(bound_rotation_vector::<2>(saturated.val(), pi));
    let w = row(q.clone().narrow(1, 0, 1))[0];
    assert!(
        w.abs() < dtype_tol(1e-5),
        "saturated tanh should give a half turn: {w}"
    );
    let grads = q.narrow(1, 0, 1).sum().backward();
    let dw = row(saturated.val().grad(&grads).expect("grad r"))[0];
    assert_eq!(dw, 0.0, "expected a dead gradient at the asymptote");
}

/// `rotation_range = 1.0` must stay bit-for-bit the reference formula
/// `Δ · π · tanh(ϑ)`. So a model that needs the Mamba-3 of the paper and the
/// official kernels can ask for it in one line. (It is not the default. The
/// default is the whole rotation group per unit `Δ`, which keeps the half-turn
/// differentiable.)
#[test]
fn complex_range_one_matches_the_reference_angle() {
    let device = test_device();
    let rot = Tensor::<3>::random([2, 5, 3], Distribution::Normal(0.0, 1.0), &device);
    let dt = Tensor::<3>::random([2, 5, 4], Distribution::Uniform(0.01, 1.0), &device);

    let got = angle_increment::<3, 4>(rot.clone(), dt.clone(), 1.0);
    let reference =
        dt.unsqueeze_dim::<4>(3) * (rot.tanh() * std::f32::consts::PI).unsqueeze_dim::<4>(2);
    let d = max_abs_diff(got, reference);
    assert!(
        d < 1e-6,
        "the default abelian angle drifted from the reference: {d}"
    );
}

/// The knob reaches the block. A non-default `rotation_range` changes the
/// output, and `forward` and `step` still agree under it. They must read the
/// same [`RotationSpec`], not two copies of the formula.
fn rotation_range_is_wired_through(kind: RotationKind) {
    use crate::mamba3::mamba3::Mamba3Config;
    use crate::mamba3::scan_options::Mamba3ScanOptions;
    let device = test_device();
    let base = Mamba3Config::new(32)
        .with_state_rank(16)
        .with_expand(2)
        .with_per_head_dim(8)
        .with_rotation_fraction(1.0)
        .with_rotation(kind);

    let default = base.clone().init(&device);
    let widened = base
        .with_rotation_range(1.37)
        .init(&device)
        .load_record(default.clone().into_record());

    let x = Tensor::<3>::random([2, 6, 32], Distribution::Normal(0.0, 1.0), &device);
    let (y_default, _) = default.forward(x.clone(), None, Mamba3ScanOptions::new(SsdPath::Minimal), None);
    let (y_widened, cache_widened) =
        widened
            .clone()
            .forward(x.clone(), None, Mamba3ScanOptions::new(SsdPath::Minimal), None);
    // A lower bound, so it does not grow with `dtype_tol`. If the block ignores
    // the range, the two runs are the same computation, and `d` is exactly 0 in
    // every dtype. The effect itself is ~1e-2, below the f16 `dtype_tol(1e-4)`.
    let d = max_abs_diff(y_default, y_widened.clone());
    assert!(d > 1e-4, "{kind:?}: the block ignores rotation_range: {d}");

    // forward vs unrolled step under the same non-default range
    let mut cache = None;
    let mut steps = Vec::new();
    for t in 0..x.dims()[1] {
        let (y, c) = widened.step(x.clone().narrow(1, t, 1).squeeze_dim::<2>(1), cache);
        steps.push(y.unsqueeze_dim::<3>(1));
        cache = Some(c);
    }
    let d = max_abs_diff(y_widened, Tensor::cat(steps, 1));
    assert!(
        d < dtype_tol(1e-4),
        "{kind:?}: forward/step disagree at range 1.37: {d}"
    );
    let _ = cache_widened;
}

#[test]
fn rotation_range_is_wired_through_complex() {
    rotation_range_is_wired_through(RotationKind::Complex2D);
}

#[test]
fn rotation_range_is_wired_through_rotor() {
    rotation_range_is_wired_through(RotationKind::Rotor4D);
}

#[test]
fn rotation_range_is_wired_through_quaternion() {
    rotation_range_is_wired_through(RotationKind::Quaternion4D);
}

/// The scan multiplies unit quaternions, so its prefixes must stay unit. On the
/// quaternion path, this property does the job of `wrap_angle` on the abelian
/// side. The test checks it over a long sequence, where the doubling scan
/// composes every prefix out of many factors.
#[test]
fn cumulative_quaternion_stays_unit() {
    let device = test_device();
    let g = Tensor::<5>::random([1, 512, 2, 1, 3], Distribution::Normal(0.0, 1.0), &device);
    let q = quat_from_scaled_axis::<5>(g);
    let (cum, carry) = quat_cumprod(q, None);
    for (name, norms) in [
        ("prefixes", (cum.clone() * cum).sum_dim(4).sqrt()),
        (
            "carry",
            (carry.clone() * carry)
                .sum_dim(3)
                .sqrt()
                .unsqueeze_dim::<5>(0),
        ),
    ] {
        let drift = max_abs_diff(norms.clone(), norms.ones_like());
        assert!(
            drift < dtype_tol(1e-4),
            "{name}: cumulative rotation drifted off the unit sphere by {drift}"
        );
    }
}

/// A partial quaternion rotation must cover whole 4-blocks. Half of a
/// `state_rank` that is not a multiple of 8 is a configuration error, and the
/// block does not round it silently.
#[test]
#[should_panic(expected = "multiple of 4")]
fn quaternion_partial_rotation_must_be_whole_blocks() {
    use crate::mamba3::mamba3::Mamba3Config;
    let device = test_device();
    let _ = Mamba3Config::new(8)
        .with_state_rank(4)
        .with_expand(1)
        .with_per_head_dim(8)
        .with_rotation_fraction(0.5)
        .with_rotation(RotationKind::Quaternion4D)
        .init(&device);
}

/// Bounding the magnitude leaves the **axis** trainable even where the angle is
/// pinned at the bound. `tanh` saturates in the radial direction only, so the
/// gradient can still turn a projection that is long enough to freeze the
/// angle. Squashing each component separately would freeze both at once,
/// because there the axis *is* the three saturated components.
#[test]
fn saturated_generator_keeps_a_live_axis_gradient() {
    let device = test_device();
    // long enough that tanh(‖r‖) is exactly 1.0 in f32
    let raw = Tensor::<1>::from_floats([12.0f32, 6.0, -3.0].as_slice(), &device).reshape([1, 3]);
    let r = Param::from_tensor(Tensor::from_inner(raw));

    let g = bound_rotation_vector::<2>(r.val(), std::f64::consts::PI);
    // the angle is pinned at the bound …
    let len = row((g.clone() * g.clone()).sum_dim(1).sqrt())[0];
    assert!(
        (len - std::f32::consts::PI).abs() < dtype_tol(1e-5),
        "expected a saturated angle, got {len}"
    );
    // … yet the direction still backprops
    let grads = g.sum().backward();
    let dr = row(r.val().grad(&grads).expect("grad r"));
    assert!(
        dr.iter().any(|v| v.abs() > 1e-4),
        "saturated generator has no axis gradient left: {dr:?}"
    );
}

/// A projection large enough to overflow the sum-of-squares must still saturate
/// at the bound, not collapse. At the raw scale, `‖r‖²` overflows for a channel
/// above `√max` of the dtype (`1.8e19` in f32, `256` in f16). Then `max/∞ = 0`
/// would silently mean *no rotation at all*, the opposite of the intended "as
/// far as the bound allows".
///
/// The scales follow the dtype: two below `√max`, and two above it, up to
/// `max/2`.
#[test]
fn bounded_generator_survives_a_huge_projection() {
    let device = test_device();
    let max_angle = 2.0 * std::f64::consts::PI;
    let max = device.settings().float_dtype.finfo().max;
    for scale in [max.powf(0.25), max.powf(0.45), max.powf(0.75), max / 2.0].map(|s| s as f32) {
        let raw = Tensor::<1>::from_floats([scale, -scale * 0.5, 0.0].as_slice(), &device)
            .reshape([1, 3]);
        let g = row(bound_rotation_vector::<2>(raw, max_angle));
        let len = g.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(
            (len - max_angle as f32).abs() < dtype_tol(1e-4),
            "at scale {scale} the generator is {len}, not the bound {max_angle}"
        );
    }
}

/// A generator near `0` keeps a finite gradient, in f32 and in f16, and the
/// value of the quaternion stays `(cos(‖g‖/2), sin(‖g‖/2)·ĝ)`.
///
/// A small `Δ` scales the generator towards `0`. There, the angle stops at the
/// floor of `safe_norm` (`≈ 2e-5` in f16), and `angle²` underflows to `0` in
/// f16. The backward of `sin(angle/2)/angle` (and of `tanh(n)/n`) reads
/// `1/angle²`, so without a floor on the divisor the gradient is `0·∞ = NaN`.
#[test]
fn a_tiny_generator_keeps_the_gradient_finite() {
    let ad = test_device().autodiff();
    let scales = [0.0f32, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2];
    let dir = [1.0f32, -0.5, 0.25];
    let raw: Vec<f32> = scales.iter().flat_map(|s| dir.map(|d| d * s)).collect();
    for dtype in [DType::F32, DType::F16] {
        let g = Param::from_tensor(
            Tensor::<1>::from_floats(raw.as_slice(), &ad)
                .reshape([scales.len(), 3])
                .cast(dtype),
        );
        let q = quat_from_scaled_axis::<2>(bound_rotation_vector::<2>(g.val(), 1.0));
        let got = row(q.clone().cast(DType::F32));
        let grads = (q * Tensor::<1>::from_floats([0.3f32, -0.7, 0.5, 1.1], &ad).cast(dtype).unsqueeze())
            .sum()
            .backward();
        let d_g = row(g.val().grad(&grads).expect("grad g").cast(DType::F32));
        assert!(d_g.iter().all(|v| v.is_finite()), "{dtype:?}: the generator gradient: {d_g:?}");
        // `bound_rotation_vector` is `tanh(n)·r/n ≈ r` here, so `‖g‖ ≈ s·‖dir‖`.
        // The tolerance is that of `dtype`, not that of the test device.
        let tol = if dtype == DType::F16 { 1e-3 } else { 1e-6 };
        for (i, s) in scales.iter().enumerate() {
            let angle = f64::from(*s) * 1.3125f64.sqrt();
            let (sin, cos) = (angle / 2.0).sin_cos();
            let axis = dir.map(|d| f64::from(d) / 1.3125f64.sqrt());
            let want = [cos, sin * axis[0], sin * axis[1], sin * axis[2]];
            for (k, w) in want.iter().enumerate() {
                let d = (f64::from(got[4 * i + k]) - w).abs();
                assert!(d < tol, "{dtype:?}: scale {s}, component {k}: {d:.3e}");
            }
        }
    }
}

/// Each head turns about **its own** axis: the generator channels are laid out
/// `[head][block][xyz]`, and head `h`'s rotation reads head `h`'s channels
/// only. `Δ` still scales per head, but it is not the *only* thing that
/// separates the rotations of two heads.
#[test]
fn quaternion_generators_are_per_head() {
    let device = test_device();
    let (nheads, blocks) = (2, 1);
    // head 0 turns about x, and head 1 about y. This is impossible to express
    // when the heads share the three channels and only Δ differs.
    let raw = [1.0f32, 0.0, 0.0, /* head 1 */ 0.0, 1.0, 0.0];
    let rot = Tensor::<1>::from_floats(raw.as_slice(), &device).reshape([1, nheads * 3 * blocks]);
    let dt = Tensor::<1>::from_floats([1.0f32, 1.0].as_slice(), &device).reshape([1, nheads]);

    let g = generator_increment::<2, 3, 4>(rot, dt, blocks, 1.0); // [1, h, J, 3]
    assert_eq!([1, nheads, blocks, 3], g.dims());
    let v = g
        .reshape([nheads * 3])
        .into_data()
        .try_into_vec_as::<f32>()
        .unwrap();
    let angle = std::f32::consts::PI * 1.0f32.tanh();
    // head 0: (angle, 0, 0)   head 1: (0, angle, 0)
    for (k, expected) in [angle, 0.0, 0.0, 0.0, angle, 0.0].into_iter().enumerate() {
        assert!(
            (v[k] - expected).abs() < dtype_tol(1e-5),
            "channel {k} is {} , expected {expected} (heads are sharing an axis?)",
            v[k]
        );
    }
}

/// A normalised quaternion has an **unbiased** norm, in f32 and in f16: the
/// mean of `|q| − 1` is far below the epsilon of the dtype. A product of `L`
/// factors has the norm `∏|qᵢ|`, so a bias `b` drifts it by `e^(b·L)`, and an
/// unbiased error only by a random walk.
///
/// The inputs of `quat_normalize` are near-unit here (the exp map, and a
/// second normalisation). That is the hard case. At a norm ≈ 1, the f16 grid
/// spacing above 1 is twice the spacing below. There, a division by `√Σq²`
/// would give a mean of `+2e-4` (10% of drift over 512 factors).
#[test]
fn a_normalised_quaternion_has_an_unbiased_norm() {
    let device = test_device();
    let n = 20000;
    let g = Tensor::<2>::random([n, 3], Distribution::Normal(0.0, 1.0), &device);
    let raw = Tensor::<2>::random([n, 4], Distribution::Normal(0.0, 1.0), &device);
    for dtype in [DType::F32, DType::F16] {
        let eps = if dtype == DType::F16 { 9.77e-4 } else { 1.19e-7 };
        for (name, q) in [
            ("exp map", quat_from_scaled_axis::<2>(g.clone().cast(dtype))),
            ("normalised twice", quat_normalize(quat_normalize(raw.clone().cast(dtype)))),
        ] {
            let v = row(q.cast(DType::F32));
            let mean = v
                .chunks(4)
                .map(|c| c.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt() - 1.0)
                .sum::<f64>()
                / n as f64;
            assert!(mean.abs() < eps / 20.0, "{dtype:?}, {name}: mean(|q| − 1) = {mean:+.2e}");
        }
    }
}
