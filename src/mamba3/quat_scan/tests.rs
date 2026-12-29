//! Tests for the memory-efficient quaternion scan. The recompute-backward
//! [`quat_cumprod_recalculated`] must equal the plain-autodiff reference
//! [`quat_cumprod`](crate::mamba3::rotation::quat_cumprod) on **values** and
//! **gradients**. The recompute math is exact for the unit quaternions that the
//! rotation produces. Only the memory profile of the backward differs.

use super::quat_cumprod_recalculated;
use crate::mamba3::rotation::{quat_cumprod, quat_normalize};
use burn_stack::utils::test_helpers::{dtype_tol, max_abs_diff};
use burn::module::Param;
use burn::prelude::*;
use burn::tensor::{Distribution, einsum};
use burn_stack::utils::test_helpers::test_device;

const VAL_TOL: f32 = 1e-4;
const GRAD_TOL: f32 = 1e-3;

#[test]
fn recalculated_matches_quat_cumprod_values() {
    let device = test_device();
    // Non-power-of-two sequence exercises the identity-padded shift edges.
    let (batch, sequence, nheads, blocks) = (2, 13, 3, 2);
    let q = quat_normalize(Tensor::<5>::random(
        [batch, sequence, nheads, blocks, 4],
        Distribution::Normal(0.0, 1.0),
        &device,
    ));

    // Fresh start and a continued (random unit) carry.
    let carry = quat_normalize(Tensor::<4>::random(
        [batch, nheads, blocks, 4],
        Distribution::Normal(0.0, 1.0),
        &device,
    ));
    for init in [None, Some(carry)] {
        let (cum_r, fin_r) = quat_cumprod_recalculated(q.clone(), init.clone());
        let (cum_s, fin_s) = quat_cumprod(q.clone(), init);
        let dc = max_abs_diff(cum_r, cum_s);
        let df = max_abs_diff(fin_r, fin_s);
        assert!(dc < dtype_tol(VAL_TOL), "recalculated vs reference cum: {dc:.6}");
        assert!(
            df < dtype_tol(VAL_TOL),
            "recalculated vs reference final carry: {df:.6}"
        );
    }
}

#[test]
fn recalculated_matches_quat_cumprod_grads() {
    let device = test_device();
    let (batch, sequence, nheads, blocks) = (2, 11, 2, 2);
    let q_raw = Tensor::<5>::random(
        [batch, sequence, nheads, blocks, 4],
        Distribution::Normal(0.0, 1.0),
        &device,
    );
    let init_raw = Tensor::<4>::random(
        [batch, nheads, blocks, 4],
        Distribution::Normal(0.0, 1.0),
        &device,
    );
    let head_bshj4 = Tensor::<5>::random(
        [batch, sequence, nheads, blocks, 4],
        Distribution::Normal(0.0, 1.0),
        &device,
    );

    // Backprop a scalar loss touching BOTH `cum` and `final_carry` through the
    // (normalised) quaternion inputs `q` and the carry `init`. The loss touches
    // `final_carry`, so the test exercises the gradient path of the final-carry
    // slice. Both inputs must receive the same gradient from each scan.
    let grad_for = |recalc: bool| -> (Tensor<5>, Tensor<4>) {
        let pq = Param::from_tensor(Tensor::from_inner(q_raw.clone()));
        let pi = Param::from_tensor(Tensor::from_inner(init_raw.clone()));
        let q = quat_normalize(pq.val());
        let init = quat_normalize(pi.val());
        let (cum_bshj4, final_carry) = if recalc {
            quat_cumprod_recalculated(q, Some(init))
        } else {
            quat_cumprod(q, Some(init))
        };
        // `j` is the quaternion block and `q` is the quaternion component (the
        // `4` of the suffix).
        let loss = einsum!("bshjq,bshjq->", cum_bshj4, Tensor::from_inner(head_bshj4.clone()))
            + final_carry.sum();
        let grads = loss.backward();
        let d_q = pq.val().grad(&grads).expect("grad q");
        let d_init = pi.val().grad(&grads).expect("grad init");
        (d_q, d_init)
    };

    let (dq_r, di_r) = grad_for(true);
    let (dq_s, di_s) = grad_for(false);
    let dq = max_abs_diff(dq_r, dq_s);
    let di = max_abs_diff(di_r, di_s);
    let tol = dtype_tol(GRAD_TOL);
    assert!(
        dq < tol,
        "recalculated vs reference q-grad: {dq:.6} (tol {tol})"
    );
    assert!(
        di < tol,
        "recalculated vs reference init-grad: {di:.6} (tol {tol})"
    );
}
