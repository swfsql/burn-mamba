use super::*;
use crate::mamba3::cache::Mamba3Cache;
use crate::mamba3::mamba3::{Mamba3, Mamba3Config};
use crate::mamba3::rotation::RotationKind;
use crate::mamba3::scan_options::Mamba3ScanOptions;
use crate::ssd_path::SsdPath;
use burn::tensor::{Distribution, einsum};
use burn_stack::utils::test_helpers::{dtype_tol, max_abs_diff};
use burn_stack::utils::test_helpers::test_device;

const MICRO: usize = 3;

fn cfg(kind: RotationKind, micro_steps: usize) -> Mamba3Config {
    Mamba3Config::new(32)
        .with_state_rank(8)
        .with_expand(2)
        .with_per_head_dim(8)
        .with_rotation(kind.into())
        .with_micro_steps(micro_steps)
}

// ---------------------------------------------------------------------------
// The folding helpers
// ---------------------------------------------------------------------------

/// `unfold_micro_bs` must read a token's micro-steps out in projection order:
/// channel `j·width + c` becomes position `j`, channel `c`.
#[test]
fn unfold_reads_micro_steps_in_order() {
    let device = test_device();
    // [1, 2, 6] = 2 tokens × (3 micro-steps × width 2), values 0..12.
    let t = Tensor::<1, burn::tensor::Int>::arange(0..12, &device).float().reshape([1, 2, 6]);
    let out = unfold_micro_bs(t, 3);
    assert_eq!([1, 6, 2], out.dims());
    let flat: Vec<f32> = out.into_data().try_into_vec_as::<f32>().unwrap();
    // The micro-steps of token 0 are (0,1), (2,3), (4,5). Those of token 1
    // follow.
    assert_eq!(
        vec![0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11.],
        flat
    );
    // …and the single-token form agrees with it.
    let s = Tensor::<1, burn::tensor::Int>::arange(0..6, &device).float().reshape([1, 6]);
    let out = unfold_micro_b(s, 3);
    assert_eq!([1, 3, 2], out.dims());
    let flat: Vec<f32> = out.into_data().try_into_vec_as::<f32>().unwrap();
    assert_eq!(vec![0., 1., 2., 3., 4., 5.], flat);
}

/// `last_micro4` takes the position that the readout is contemporaneous with:
/// the last position of every run of `u`. The read axis of the chunk applies
/// the same rule inside the SSD.
#[test]
fn last_micro_takes_the_read_position() {
    let device = test_device();
    let writes = Tensor::<1, burn::tensor::Int>::arange(0..12, &device)
        .float()
        .reshape([1, 12, 1, 1]);
    let back = last_micro4(writes.clone(), MICRO);
    assert_eq!([1, 4, 1, 1], back.dims());
    let want = Tensor::<1>::from_floats([2., 5., 8., 11.], &device).reshape([1, 4, 1, 1]);
    assert_eq!(0.0, max_abs_diff(back, want));
    // The same positions `crate::mamba3::helpers::read_positions` slices out.
    let reads = crate::mamba3::helpers::read_positions::<4, 5>(writes, 1, MICRO);
    assert_eq!([1, 4, 1, 1], reads.dims());
}

// ---------------------------------------------------------------------------
// Config arithmetic
// ---------------------------------------------------------------------------

/// `micro_steps = 1` must leave the projection width exactly where it was, and
/// `u` must repeat only the per-micro-step sub-projections (`z` and `C` stay
/// put).
#[test]
fn in_proj_repeats_only_the_per_micro_step_sub_projections() {
    for kind in [
        RotationKind::Real1D,
        RotationKind::Complex2D,
        RotationKind::Quaternion4D,
    ] {
        let one = cfg(kind, 1);
        let stock = 2 * one.d_inner()
            + 2 * one.ngroups * one.state_rank * one.mimo_rank
            + 3 * one.nheads()
            + one.spec().num_rotation_channels();
        assert_eq!(stock, one.d_in_proj(), "{kind:?}: u = 1 is stock Mamba-3");

        let u = cfg(kind, MICRO);
        let per_micro = one.d_inner()
            + one.ngroups * one.state_rank * one.mimo_rank
            + 3 * one.nheads()
            + one.spec().num_rotation_channels();
        assert_eq!(
            stock + (MICRO - 1) * per_micro,
            u.d_in_proj(),
            "{kind:?}: each extra micro-step adds one x/B/Δ/A/λ/rotation set"
        );

        // The Muon plan must still tile the whole fused axis.
        let width = u.muon_projections()[0].width();
        assert_eq!(u.d_in_proj(), width, "{kind:?}: muon sub-projections tile in_proj");
    }
}

// ---------------------------------------------------------------------------
// forward ≡ step, on both pathways
// ---------------------------------------------------------------------------

/// Unroll `step` token by token and compare against `forward` over the same
/// sequence. This property pins the fold. `forward` runs the recurrence on the
/// write axis, and `step` runs `u` explicit micro-steps. They must agree on
/// outputs *and* on every cache field.
fn forward_matches_step_double(kind: RotationKind, micro_steps: usize) {
    let device = test_device();
    let config = cfg(kind, micro_steps);
    let model: Mamba3 = config.init(&device);

    let batch = 2;
    let tokens = 5;
    let input = Tensor::<3>::random(
        [batch, tokens, config.d_model],
        Distribution::Normal(0.0, 1.0),
        &device,
    );

    let (out_fwd, cache_fwd) =
        model.forward_double_ssd(input.clone(), None, &Mamba3ScanOptions::default(), None);

    let mut cache = None;
    let mut outs = Vec::new();
    for t in 0..tokens {
        let (o, c) = model.step_double_ssd(input.clone().narrow(1, t, 1).squeeze_dim(1), cache);
        outs.push(o.unsqueeze_dim::<3>(1));
        cache = Some(c);
    }
    let out_step = Tensor::cat(outs, 1);
    let cache_step = cache.unwrap();

    let label = format!("{kind:?} u={micro_steps}");
    assert!(
        max_abs_diff(out_fwd, out_step) < dtype_tol(1e-4),
        "{label}: forward vs unrolled step outputs"
    );
    assert!(
        max_abs_diff(cache_fwd.ssm_bhpr, cache_step.ssm_bhpr) < dtype_tol(1e-4),
        "{label}: final state"
    );
    // The tap FIFO is absent under `TapPattern::None`, in both caches.
    assert_eq!(
        cache_fwd.frame.tap_fifo.is_some(),
        cache_step.frame.tap_fifo.is_some(),
        "{label}: the two paths disagree on whether a tap FIFO exists"
    );
    if let (Some(fwd), Some(step)) = (cache_fwd.frame.tap_fifo, cache_step.frame.tap_fifo) {
        assert!(
            max_abs_diff(fwd.b_bumhr, step.b_bumhr) < dtype_tol(1e-4),
            "{label}: final B of the tap FIFO"
        );
        assert!(
            max_abs_diff(fwd.x_buhp, step.x_buhp) < dtype_tol(1e-4),
            "{label}: final x of the tap FIFO"
        );
    }
}

#[test]
fn forward_matches_step_double_real() {
    forward_matches_step_double(RotationKind::Real1D, 2);
    forward_matches_step_double(RotationKind::Real1D, MICRO);
}

#[test]
fn forward_matches_step_double_complex() {
    forward_matches_step_double(RotationKind::Complex2D, 2);
    forward_matches_step_double(RotationKind::Complex2D, MICRO);
}

#[test]
fn forward_matches_step_double_quaternion() {
    forward_matches_step_double(RotationKind::Quaternion4D, 2);
}

#[test]
fn forward_matches_step_double_rotor() {
    forward_matches_step_double(RotationKind::Rotor4D, 2);
}

/// The same for the single-pass pathway. `step` runs the double-SSD
/// recurrence on its cache. So this test also pins that the two accumulators
/// still coincide at token boundaries when a token is `u` micro-steps long.
fn forward_single_matches_step(kind: RotationKind, micro_steps: usize) {
    let device = test_device();
    let config = cfg(kind, micro_steps);
    let model: Mamba3 = config.init(&device);

    let batch = 2;
    let tokens = 5;
    let input = Tensor::<3>::random(
        [batch, tokens, config.d_model],
        Distribution::Normal(0.0, 1.0),
        &device,
    );

    let (out_fwd, _) = model.forward_single_ssd(input.clone(), None, &Mamba3ScanOptions::default(), None);

    let mut cache: Option<Mamba3Cache> = None;
    let mut outs = Vec::new();
    for t in 0..tokens {
        let (o, c) = model.step(input.clone().narrow(1, t, 1).squeeze_dim(1), cache);
        outs.push(o.unsqueeze_dim::<3>(1));
        cache = Some(c);
    }
    assert!(
        max_abs_diff(out_fwd, Tensor::cat(outs, 1)) < dtype_tol(1e-4),
        "{kind:?} u={micro_steps}: forward_single_ssd vs unrolled step"
    );
}

#[test]
fn forward_single_matches_step_all_kinds() {
    for kind in [
        RotationKind::Real1D,
        RotationKind::Complex2D,
        RotationKind::Quaternion4D,
        RotationKind::Rotor4D,
    ] {
        forward_single_matches_step(kind, 2);
    }
    forward_single_matches_step(RotationKind::Complex2D, MICRO);
}

/// A prefill split at a token boundary must equal the whole one. The cache
/// carries the *last micro-step*, which is exactly what the first micro-step of
/// the next call follows.
#[test]
fn split_prefill_matches_full() {
    let device = test_device();
    for kind in [RotationKind::Complex2D, RotationKind::Quaternion4D] {
        let config = cfg(kind, 2);
        let model: Mamba3 = config.init(&device);
        let (batch, tokens, split) = (2, 6, 4);
        let input = Tensor::<3>::random(
            [batch, tokens, config.d_model],
            Distribution::Normal(0.0, 1.0),
            &device,
        );
        let scan_options = Mamba3ScanOptions::default();

        let (full, _) = model.forward_single_ssd(input.clone(), None, &scan_options, None);
        let (head, cache) =
            model.forward_single_ssd(input.clone().narrow(1, 0, split), None, &scan_options, None);
        let (tail, _) = model.forward_single_ssd(
            input.narrow(1, split, tokens - split),
            Some(cache),
            &scan_options,
            None,
        );
        assert!(
            max_abs_diff(full, Tensor::cat(vec![head, tail], 1)) < dtype_tol(1e-4),
            "{kind:?}: split prefill vs full"
        );
    }
}

// ---------------------------------------------------------------------------
// Gradients reach every micro-step
// ---------------------------------------------------------------------------

/// The third leg of forward ≡ step, alongside the outputs and the cache:
/// backprop through the chunked `forward` and through the unrolled `step` must
/// agree. Same function ⇒ same gradients. So this test would find a fold whose
/// backward disagreed with its own recurrence, and no value test would find it.
/// Two examples are a micro-step whose gradient landed on the wrong position,
/// and a `C` broadcast whose gradient was not summed back over the group.
fn forward_step_grad_parity(kind: RotationKind, micro_steps: usize) {
    let device = test_device();
    let config = cfg(kind, micro_steps);
    let model: Mamba3 = config.init(&device.clone().autodiff());

    let (batch, tokens) = (2, 4);
    let input = Tensor::<3>::random(
        [batch, tokens, config.d_model],
        Distribution::Normal(0.0, 1.0),
        &device,
    );
    let head_bsd = Tensor::<3>::random(
        [batch, tokens, config.d_model],
        Distribution::Normal(0.0, 1.0),
        &device,
    );

    // Fresh autodiff leaves per path.
    let p_fwd = burn::module::Param::from_tensor(Tensor::from_inner(input.clone()));
    let p_step = burn::module::Param::from_tensor(Tensor::from_inner(input));

    let (out_fwd_bsd, _) = model.forward(p_fwd.val(), None, Mamba3ScanOptions::new(SsdPath::Minimal), None);
    let g_fwd = einsum!("bsd,bsd->", out_fwd_bsd, Tensor::from_inner(head_bsd.clone())).backward();

    let mut cache: Option<Mamba3Cache> = None;
    let mut outs = Vec::with_capacity(tokens);
    for t in 0..tokens {
        let (o, c) = model.step(p_step.val().narrow(1, t, 1).squeeze_dim::<2>(1), cache);
        outs.push(o.unsqueeze_dim::<3>(1));
        cache = Some(c);
    }
    let g_step = einsum!("bsd,bsd->", Tensor::cat(outs, 1), Tensor::from_inner(head_bsd)).backward();

    let label = format!("{kind:?} u={micro_steps}");
    let d_in = max_abs_diff(
        p_fwd.val().grad(&g_fwd).expect("grad input (forward)"),
        p_step.val().grad(&g_step).expect("grad input (step)"),
    );
    let weight = model.in_proj.weight.val();
    let d_w = max_abs_diff(
        weight.clone().grad(&g_fwd).expect("grad in_proj (forward)"),
        weight.grad(&g_step).expect("grad in_proj (step)"),
    );
    assert!(d_in < dtype_tol(1e-2), "{label}: forward/step input-grad diff {d_in:.6}");
    assert!(d_w < dtype_tol(1e-2), "{label}: forward/step in_proj-grad diff {d_w:.6}");
}

#[test]
fn forward_step_grad_parity_abelian() {
    for kind in [RotationKind::Real1D, RotationKind::Complex2D] {
        forward_step_grad_parity(kind, 2);
        forward_step_grad_parity(kind, MICRO);
    }
}

#[test]
fn forward_step_grad_parity_non_abelian() {
    forward_step_grad_parity(RotationKind::Quaternion4D, 2);
    forward_step_grad_parity(RotationKind::Rotor4D, 2);
}

/// Every micro-step's slice of the widened `in_proj` must receive gradient.
/// A fold that dropped a micro-step (or read the sub-projections in the wrong
/// order) would leave one of these sub-projections dead. Every value-parity
/// test above would still pass.
#[test]
fn every_micro_step_receives_gradient() {
    let device = test_device();
    let config = cfg(RotationKind::Complex2D, MICRO);
    let model: Mamba3 = config.init(&device.clone().autodiff());

    let (batch, tokens) = (2, 4);
    let input = Tensor::<3>::from_inner(Tensor::random(
        [batch, tokens, config.d_model],
        Distribution::Normal(0.0, 1.0),
        &device,
    ));
    let (out, _) = model.forward_single_ssd(input, None, &Mamba3ScanOptions::default(), None);
    let grads = out.sum().backward();
    let g = model
        .in_proj
        .weight
        .val()
        .grad(&grads)
        .expect("in_proj.weight grad");

    let d_inner = config.d_inner();
    let nheads = config.nheads();
    let bc = config.ngroups * config.state_rank * config.mimo_rank;
    let rot = config.spec().num_rotation_channels();
    // The layout of `Mamba3::in_proj`, without the groups that this config omits.
    let mut at = d_inner;
    for (name, width) in [
        ("x", d_inner),
        ("b_raw", bc),
        ("skip-c", 0),
        ("dd_dt", nheads),
        ("dd_a_raw", nheads),
        ("lambda_raw", nheads),
        ("rotation", rot),
    ] {
        if width == 0 {
            at += bc; // the per-token C sub-projection sits between B and Δ
            continue;
        }
        for j in 0..MICRO {
            let sub_grad = g.clone().narrow(1, at + j * width, width);
            let m = sub_grad.abs().max().into_scalar::<f32>();
            assert!(
                m > 0.0,
                "the `{name}` sub-projection of micro-step {j} received no gradient"
            );
        }
        at += MICRO * width;
    }
    assert_eq!(config.d_in_proj(), at, "walked the whole fused axis");
}
