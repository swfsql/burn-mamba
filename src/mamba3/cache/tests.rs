use super::*;
use crate::mamba3::prelude::*;
use burn::tensor::Distribution;
use burn_stack::modules::{CacheTensors, TensorZip};
use burn_stack::utils::test_helpers::{max_abs_diff, test_device};

const BATCH: usize = 3;

/// A block whose cache holds each optional field: the tap FIFO, a quaternion
/// rotation, the `ln Λ` of a Kalman gain and the tropical register.
fn block(device: &Device) -> Mamba3 {
    Mamba3Config::new(16)
        .with_expand(2)
        .with_per_head_dim(4)
        .with_state_rank(8)
        .with_mimo_rank(2)
        .with_rotation(RotationConfig::quaternion())
        .with_tap_pattern(TapPattern::HorizontalCarryOver)
        .with_gain(Gain::Kalman)
        .with_tropical(Tropical::MaxPlus)
        .init(device)
}

fn random_state(block: &Mamba3, device: &Device) -> Tensor<3> {
    Tensor::random(
        [block.nheads(), block.per_head_dim(), block.spec.state_rank],
        Distribution::Normal(0.0, 1.0),
        device,
    )
}

/// Each field of `a` equals the field of `b`, and the two have one structure.
struct AssertEqual;
impl TensorZip for AssertEqual {
    fn zip<const D: usize>(&mut self, a: Tensor<D>, b: Tensor<D>) -> Tensor<D> {
        assert_eq!(a.dims(), b.dims());
        assert_eq!(max_abs_diff(a.clone(), b), 0.0);
        a
    }
}

/// Each field has autodiff, or each field is plain (`.0`).
struct AssertAutodiff(bool);
impl TensorZip for AssertAutodiff {
    fn zip<const D: usize>(&mut self, a: Tensor<D>, _clone: Tensor<D>) -> Tensor<D> {
        assert_eq!(a.is_autodiff(), self.0);
        a
    }
}

/// Each row of the state is `h₀`. Each other field is that of the fresh cache.
#[test]
fn cache_with_state_puts_the_state_in_each_row() {
    let device = test_device();
    let block = block(&device);
    let h0_hpr = random_state(&block, &device);
    let cache = block.cache_with_state(h0_hpr.clone(), BATCH);
    let [nheads, per_head_dim, state_rank] = h0_hpr.dims();
    assert_eq!([BATCH, nheads, per_head_dim, state_rank], cache.ssm_bhpr.dims());
    for row in 0..BATCH {
        let row_hpr = cache.ssm_bhpr.clone().narrow(0, row, 1).reshape([nheads, per_head_dim, state_rank]);
        assert_eq!(max_abs_diff(row_hpr, h0_hpr.clone()), 0.0, "row {row}");
    }
    let zero = block.fresh_cache(BATCH, &device);
    let frame = &cache.frame;
    assert!(frame.tap_fifo.is_some() && frame.log_precision_bh.is_some() && frame.tropical_bh.is_some());
    assert!(frame.rotation.quats_bhk4.is_some() && frame.rotation.angles_bha.is_none());
    let rest = Mamba3Cache { ssm_bhpr: zero.ssm_bhpr.clone(), ..cache };
    rest.zip_tensors(zero, &mut AssertEqual);
}

/// The cache keeps the graph of the state: each row sends its gradient to
/// `h₀`, so `d(Σ ssm_bhpr) / dh₀ = batch`. Each field takes the autodiff
/// context of `h₀`.
#[test]
fn cache_with_state_keeps_the_graph_of_the_state() {
    let device = test_device().autodiff();
    let block = block(&device);
    let h0_hpr = random_state(&block, &device).detach().require_grad();
    let cache = block.cache_with_state(h0_hpr.clone(), BATCH);
    let cache = cache.clone().zip_tensors(cache, &mut AssertAutodiff(true));
    let grads = cache.ssm_bhpr.sum().backward();
    let d_h0_hpr = Tensor::<3>::from_inner(h0_hpr.grad(&grads).expect("a gradient of h0"));
    let want_hpr = Tensor::<3>::full(h0_hpr.dims(), BATCH as f32, &device);
    assert_eq!(max_abs_diff(d_h0_hpr, want_hpr), 0.0);

    let plain = block.cache_with_state(random_state(&block, &test_device()), BATCH);
    plain.clone().zip_tensors(plain, &mut AssertAutodiff(false));
}

#[test]
#[should_panic(expected = "state_hpr must have the shape [nheads, per_head_dim, state_rank]")]
fn cache_with_state_refuses_a_state_of_another_shape() {
    let device = test_device();
    let block = block(&device);
    let [nheads, per_head_dim, state_rank] = random_state(&block, &device).dims();
    let _ = block.cache_with_state(Tensor::zeros([nheads, state_rank, per_head_dim], &device), BATCH);
}
