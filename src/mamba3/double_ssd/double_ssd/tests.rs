use super::*;
use burn::module::Param;
use burn::tensor::Distribution;
use burn_stack::utils::test_helpers::{dtype_tol, test_device};

fn small_config() -> Mamba3Config {
    Mamba3Config::new(32) // d_model = 32
        .with_state_rank(8)
        .with_expand(2)
        .with_per_head_dim(8)
}

fn small_config_mimo() -> Mamba3Config {
    Mamba3Config::new(32)
        .with_state_rank(8)
        .with_expand(2)
        .with_per_head_dim(8)
        .with_mimo_rank(2)
}

/// A bundle of input + model-parameter gradients extracted from one
/// forward+backward run.  Each `check_grads_match` call compares these
/// across two runs that should be mathematically equivalent.
struct RunGrads {
    out: Tensor<3>,
    /// Final state from the returned cache.
    final_ssm: Tensor<4>,
    /// Final tap-FIFO B from the returned cache. It is `None` for
    /// [`TapPattern::None`], which keeps no tap FIFO.
    final_k: Option<Tensor<5>>,
    /// Final tap-FIFO x from the returned cache. It is `None` together with
    /// `final_k`.
    final_v: Option<Tensor<4>>,
    /// Final cumulative rotation angle from the returned cache. It is `None`
    /// for [`RotationKind::Real1D`], which has no accumulator.
    final_angle: Option<Tensor<3>>,
    d_input: Tensor<3>,
    d_in_proj_w: Tensor<2>,
    d_dt_bias: Tensor<1>,
    d_d: Tensor<1>,
    d_b_norm_gamma: Tensor<1>,
    d_c_norm_gamma: Tensor<1>,
    d_b_bias: Tensor<3>,
    d_c_bias: Tensor<3>,
    d_out_proj_w: Tensor<2>,
}

/// Fixed (non-tracked) random "downstream heads". They form a scalar loss from
/// the output **and** every final cache field. So the backward pass exercises
/// both the output and the state path.
struct Heads {
    out: Tensor<3>,
    ssm: Tensor<4>,
    /// `None` when the block is [`TapPattern::None`] and its cache has no tap
    /// slots to attach a loss head to.
    k: Option<Tensor<5>>,
    v: Option<Tensor<4>>,
    /// `None` when the block is [`RotationKind::Real1D`] and its cache has no
    /// rotation accumulator to attach a loss head to.
    angle: Option<Tensor<3>>,
}

/// Build the initial cache passed to both `forward` and the `step`
/// unrolling. With `random = false`, it is zero (the standard fresh start).
/// With `random = true`, every field (state, previous-token B/x, and
/// cumulative rotation angle) holds random values. This exercises parity from
/// an arbitrary initial state.
fn build_init_cache(cfg: &Mamba3Config, batch: usize, random: bool) -> Mamba3Cache {
    let device = test_device();
    let nheads = cfg.nheads();
    let per_head_dim = cfg.per_head_dim;
    let state_rank = cfg.state_rank;
    let mimo_rank = cfg.mimo_rank;
    let num_rotation_angles = cfg.spec().num_rotation_angles();
    let dist = Distribution::Normal(0.0, 1.0);
    let mk4 = |shape: [usize; 4]| {
        let t = if random {
            Tensor::<4>::random(shape, dist, &device)
        } else {
            Tensor::<4>::zeros(shape, &device)
        };
        Tensor::from_inner(t)
    };
    let mk3 = |shape: [usize; 3]| {
        let t = if random {
            Tensor::<3>::random(shape, dist, &device)
        } else {
            Tensor::<3>::zeros(shape, &device)
        };
        Tensor::from_inner(t)
    };
    let mk5 = |shape: [usize; 5]| {
        let t = if random {
            Tensor::<5>::random(shape, dist, &device)
        } else {
            Tensor::<5>::zeros(shape, &device)
        };
        Tensor::from_inner(t)
    };
    // A real-only block has no accumulator. Every other kind exercised here is
    // the abelian one.
    let rotation = if num_rotation_angles == 0 {
        RotationState::real()
    } else {
        RotationState::from_angle(mk3([batch, nheads, num_rotation_angles]))
    };
    // The tap FIFO is as deep as the pattern's lag.
    let slots = cfg.tap_pattern.tap_slots(cfg.micro_steps);
    let tap = slots > 0;
    Mamba3Cache {
        ssm_bhpr: mk4([batch, nheads, per_head_dim, state_rank]),
        frame: Mamba3FrameCache {
            tap_fifo: tap.then(|| TapFifo {
                b_bumhr: mk5([batch, slots, mimo_rank, nheads, state_rank]),
                x_buhp: mk4([batch, slots, nheads, per_head_dim]),
            }),
            rotation,
            log_precision_bh: None,
            tropical_bh: None,
        },
    }
}

/// Compare the output and every final cache field of two runs.
fn assert_outputs_match(label: &str, a: &RunGrads, b: &RunGrads, tol: f32) {
    use burn_stack::utils::test_helpers::max_rel_diff;
    let tol = dtype_tol(tol);
    let checks = [
        ("output", max_rel_diff(b.out.clone(), a.out.clone())),
        (
            "final ssm",
            max_rel_diff(b.final_ssm.clone(), a.final_ssm.clone()),
        ),
    ];
    let checks: Vec<(&str, f32)> = checks
        .into_iter()
        // `TapPattern::None` keeps no tap FIFO to compare.
        .chain(
            a.final_k
                .clone()
                .zip(b.final_k.clone())
                .map(|(x, y)| ("final tap FIFO B", max_rel_diff(y, x))),
        )
        .chain(
            a.final_v
                .clone()
                .zip(b.final_v.clone())
                .map(|(x, y)| ("final tap FIFO x", max_rel_diff(y, x))),
        )
        .chain(
            // `Real1D` has no accumulator to compare.
            a.final_angle
                .clone()
                .zip(b.final_angle.clone())
                .map(|(x, y)| ("final cum_angle", max_rel_diff(y, x))),
        )
        .collect();
    for (name, d) in checks {
        assert!(d < tol, "{label}: {name} max rel diff = {d:.6} (tol {tol})");
    }
}

/// Run a closure that produces an output tensor from a model and an input.
/// The input is a `Param`, so it has its own autodiff leaf. Then derive a
/// scalar loss with a fixed (non-tracked) random "head". Return the gradients
/// of the input and of a representative set of model parameters.
fn run_with_grads(
    model: &Mamba3,
    input: &Param<Tensor<3>>,
    heads: &Heads,
    forward: impl FnOnce(&Mamba3, Tensor<3>) -> (Tensor<3>, Mamba3Cache),
) -> RunGrads {
    let (out_bsd, cache) = forward(model, input.val());
    let out_inner = out_bsd.clone().inner();
    let ssm_bhpr = cache.ssm_bhpr;
    let (k, v) = cache.frame.tap_fifo.map(|f| (f.b_bumhr, f.x_buhp)).unzip();
    let angle = cache.frame.rotation.angles_bha;
    let final_ssm = ssm_bhpr.clone().inner();
    let final_k = k.clone().map(|k| k.inner());
    let final_v = v.clone().map(|v| v.inner());
    let final_angle = angle.clone().map(|a| a.inner());

    // Loss couples the output and every final cache field (each via its own
    // random head) so parameter gradients reflect both output and state.
    // A field the pattern does not keep has no head and contributes no term.
    let out_head_bsd = Tensor::from_inner(heads.out.clone());
    let ssm_head_bhpr = Tensor::from_inner(heads.ssm.clone());
    let k_term = k
        .zip(heads.k.clone())
        .map(|(k_bumhr, head_bumhr)| einsum!("bumhr,bumhr->", k_bumhr, Tensor::from_inner(head_bumhr)));
    let v_term = v
        .zip(heads.v.clone())
        .map(|(v_buhp, head_buhp)| einsum!("buhp,buhp->", v_buhp, Tensor::from_inner(head_buhp)));
    // `Real1D` has no accumulator, hence no head and no term.
    let angle_term = angle.map(|angle_bha| {
        let angle_head_bha = Tensor::from_inner(
            heads
                .angle
                .clone()
                .expect("a rotating kind needs an angle head"),
        );
        einsum!("bha,bha->", angle_bha, angle_head_bha)
    });
    let loss = einsum!("bsd,bsd->", out_bsd, out_head_bsd) + einsum!("bhpr,bhpr->", ssm_bhpr, ssm_head_bhpr);
    let loss = [k_term, v_term, angle_term]
        .into_iter()
        .flatten()
        .fold(loss, |acc, term| acc + term);
    let grads = loss.backward();

    RunGrads {
        out: out_inner,
        final_ssm,
        final_k,
        final_v,
        final_angle,
        d_input: input.val().grad(&grads).expect("grad input"),
        d_in_proj_w: model
            .in_proj
            .weight
            .val()
            .grad(&grads)
            .expect("grad in_proj.weight"),
        d_dt_bias: model.dt_bias_h.val().grad(&grads).expect("grad dt_bias_h"),
        d_d: model.d_h.val().grad(&grads).expect("grad d_h"),
        d_b_norm_gamma: model
            .b_norm
            .gamma
            .val()
            .grad(&grads)
            .expect("grad b_norm.gamma"),
        d_c_norm_gamma: model
            .c_norm
            .gamma
            .val()
            .grad(&grads)
            .expect("grad c_norm.gamma"),
        d_b_bias: model
            .b_bias_hmr
            .val()
            .grad(&grads)
            .expect("grad b_bias_hmr"),
        d_c_bias: model
            .c_bias_hmr
            .val()
            .grad(&grads)
            .expect("grad c_bias_hmr"),
        d_out_proj_w: model
            .out_proj
            .weight
            .val()
            .grad(&grads)
            .expect("grad out_proj.weight"),
    }
}

/// Assert that every entry in `a` and `b` agrees to within `grad_tol`. It
/// prints every comparison, so a failure dump shows the full picture (instead
/// of stopping at the first mismatch).
fn check_grads_match(label: &str, a: &RunGrads, b: &RunGrads, grad_tol: f32) {
    let grad_tol = dtype_tol(grad_tol);
    let mut failures: Vec<String> = Vec::new();
    macro_rules! check {
        ($field:ident, $name:expr) => {{
            let d = burn_stack::utils::test_helpers::max_rel_diff(b.$field.clone(), a.$field.clone());
            eprintln!("{:>40} {:>16} | max rel diff = {:>10.6}", label, $name, d);
            if d >= grad_tol {
                failures.push(format!(
                    "{}: grad of {} max rel diff = {:.6} (tol {})",
                    label, $name, d, grad_tol
                ));
            }
        }};
    }
    check!(d_input, "input");
    check!(d_in_proj_w, "in_proj.weight");
    check!(d_dt_bias, "dt_bias_h");
    check!(d_d, "d_h");
    check!(d_b_norm_gamma, "b_norm.gamma");
    check!(d_c_norm_gamma, "c_norm.gamma");
    check!(d_b_bias, "b_bias_hmr");
    check!(d_c_bias, "c_bias_hmr");
    check!(d_out_proj_w, "out_proj.weight");
    assert!(
        failures.is_empty(),
        "gradient mismatches:\n  {}",
        failures.join("\n  ")
    );
}

/// Build a fresh `Param<Tensor>` from a stable inner tensor.
/// Each run needs a new Param, so that the autodiff leaf has a fresh node.
/// This isolates each backward pass to its own forward graph.
fn param_input(input: &Tensor<3>) -> Param<Tensor<3>> {
    Param::from_tensor(Tensor::from_inner(input.clone()))
}

/// `forward(x)` is mathematically equivalent to repeatedly calling `step`
/// token-by-token from the **same** initial cache. Outputs, every final
/// cache field (state, previous-token B/x, cumulative rotation angle), and
/// parameter gradients must all agree up to float-summation-order noise.
///
/// With `random_init = true` the shared initial cache is random rather than
/// zero. Parity from an arbitrary initial state subsumes the split-prefill
/// (split-vs-full) guarantee. Suppose that `forward` from any state matches
/// the recurrent unrolling from that same state, in outputs *and* final cache.
/// Then a `forward`-produced cache continues correctly when the next call
/// takes it as input.
fn run_step_matches_forward(cfg: Mamba3Config, random_init: bool) {
    run_step_matches_forward_tol(cfg, random_init, 1e-3);
}

/// [`run_step_matches_forward`] with an explicit gradient tolerance.
///
/// Only the `state_rank = 1` rung needs one. QK-norm is then `γ·x/√(x²+ε)`,
/// whose derivative peaks at `γ/√ε ≈ 300`. So a random draw that lands a
/// `B`/`C` channel near zero amplifies fp32 noise by that factor. This does
/// not change the *values* (`|B| = 1` either way), so only this bound moves.
fn run_step_matches_forward_tol(cfg: Mamba3Config, random_init: bool, grad_tol: f32) {
    let device = test_device();
    let model = cfg.init(&device.clone().autodiff());

    let batch = 2;
    let seq_len = 5;
    let d_model = cfg.d_model;
    let nheads = cfg.nheads();
    let per_head_dim = cfg.per_head_dim;
    let state_rank = cfg.state_rank;
    let mimo_rank = cfg.mimo_rank;
    let num_rotation_angles = cfg.spec().num_rotation_angles();
    let slots = cfg.tap_pattern.tap_slots(cfg.micro_steps);
    let normal = Distribution::Normal(0.0, 1.0);

    let input = Tensor::<3>::random([batch, seq_len, d_model], normal, &device);
    let heads = Heads {
        out: Tensor::<3>::random([batch, seq_len, d_model], normal, &device),
        ssm: Tensor::<4>::random([batch, nheads, per_head_dim, state_rank], normal, &device),
        k: (slots > 0).then(|| {
            Tensor::<5>::random(
                [batch, slots, mimo_rank, nheads, state_rank],
                normal,
                &device,
            )
        }),
        v: (slots > 0)
            .then(|| Tensor::<4>::random([batch, slots, nheads, per_head_dim], normal, &device)),
        angle: (num_rotation_angles > 0)
            .then(|| Tensor::<3>::random([batch, nheads, num_rotation_angles], normal, &device)),
    };

    let scan_options = Mamba3ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4));
    let init_cache = build_init_cache(&cfg, batch, random_init);

    let input_fwd = param_input(&input);
    let cache_fwd = init_cache.clone();
    let fwd_scan_options = scan_options.clone();
    let r_fwd = run_with_grads(&model, &input_fwd, &heads, |m, x| {
        m.forward_double_ssd(x, Some(cache_fwd), &fwd_scan_options, None)
    });

    let input_step = param_input(&input);
    let cache_step = init_cache;
    let r_step = run_with_grads(&model, &input_step, &heads, |m, x| {
        let mut cache: Option<Mamba3Cache> = Some(cache_step);
        let mut outs: Vec<Tensor<2>> = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            let token = x.clone().narrow(1, t, 1).squeeze_dim(1);
            let (out_t, new_cache) = m.step_double_ssd(token, cache);
            cache = Some(new_cache);
            outs.push(out_t);
        }
        (Tensor::stack(outs, 1), cache.unwrap())
    });

    assert_outputs_match("step vs forward", &r_fwd, &r_step, 1e-4);
    check_grads_match("step vs forward", &r_fwd, &r_step, grad_tol);

    // ── Guard: the random initial state must actually be consumed ─────
    // Re-run forward from a *zero* initial cache. Its output must differ
    // from the random-init output. Otherwise forward silently ignores the
    // initial state, and forward/step would match trivially.
    if random_init {
        use burn_stack::utils::test_helpers::max_abs_diff;
        let (out_zero, _) = model.forward_double_ssd(
            Tensor::from_inner(input.clone()),
            Some(build_init_cache(&cfg, batch, false)),
            &scan_options,
            None,
        );
        let d = max_abs_diff(r_fwd.out.clone(), out_zero.inner());
        assert!(
            d > dtype_tol(1e-3),
            "random initial state appears ignored: random-init vs zero-init \
             output max abs diff = {d:.6} (expected a clear difference)"
        );
    }
}

// Config variants exercised by the parity tests below.
fn cfg_ngroups2() -> Mamba3Config {
    Mamba3Config::new(32)
        .with_state_rank(8)
        .with_expand(2)
        .with_per_head_dim(16)
        .with_ngroups(2)
}
fn cfg_mimo_ngroups2() -> Mamba3Config {
    cfg_ngroups2().with_mimo_rank(2)
}
fn cfg_rotation_half() -> Mamba3Config {
    Mamba3Config::new(32)
        .with_state_rank(8)
        .with_expand(2)
        .with_per_head_dim(8)
        .with_rotation(RotationConfig::partial(RotationKind::Complex2D, 0.5))
}
fn cfg_rotation_half_mimo() -> Mamba3Config {
    cfg_rotation_half().with_mimo_rank(2)
}
fn cfg_real1d() -> Mamba3Config {
    Mamba3Config::new(32)
        .with_state_rank(8)
        .with_expand(2)
        .with_per_head_dim(8)
        .with_rotation(RotationConfig::real())
}
fn cfg_real1d_mimo() -> Mamba3Config {
    cfg_real1d().with_mimo_rank(2)
}
/// A real transition pairs nothing, so it is the one kind whose `state_rank`
/// may be odd. Here it is the scalar state `state_rank = 1`.
fn cfg_real1d_scalar() -> Mamba3Config {
    cfg_real1d().with_state_rank(1)
}
fn cfg_outproj_norm() -> Mamba3Config {
    Mamba3Config::new(32)
        .with_state_rank(8)
        .with_expand(2)
        .with_per_head_dim(8)
        .with_has_outproj_norm(true)
}
fn cfg_outproj_norm_mimo() -> Mamba3Config {
    cfg_outproj_norm().with_mimo_rank(2)
}
fn cfg_rotation_half_outproj_norm_mimo() -> Mamba3Config {
    Mamba3Config::new(32)
        .with_state_rank(8)
        .with_expand(2)
        .with_per_head_dim(8)
        .with_mimo_rank(2)
        .with_rotation(RotationConfig::partial(RotationKind::Complex2D, 0.5))
        .with_has_outproj_norm(true)
}

#[test]
fn step_matches_forward() {
    run_step_matches_forward(small_config(), false);
}

#[test]
fn step_matches_forward_random_init() {
    run_step_matches_forward(small_config(), true);
}

#[test]
fn step_matches_forward_ngroups2() {
    run_step_matches_forward(cfg_ngroups2(), false);
}

#[test]
fn step_matches_forward_ngroups2_random_init() {
    run_step_matches_forward(cfg_ngroups2(), true);
}

#[test]
fn step_matches_forward_mimo() {
    run_step_matches_forward(small_config_mimo(), false);
}

#[test]
fn step_matches_forward_mimo_random_init() {
    run_step_matches_forward(small_config_mimo(), true);
}

#[test]
fn step_matches_forward_mimo_ngroups2() {
    run_step_matches_forward(cfg_mimo_ngroups2(), false);
}

#[test]
fn step_matches_forward_mimo_ngroups2_random_init() {
    run_step_matches_forward(cfg_mimo_ngroups2(), true);
}

// ── rotation_fraction = 0.5 (partial rotation) ──────────────────────────────

#[test]
fn step_matches_forward_rotation_half() {
    run_step_matches_forward(cfg_rotation_half(), false);
}

#[test]
fn step_matches_forward_rotation_half_random_init() {
    run_step_matches_forward(cfg_rotation_half(), true);
}

#[test]
fn step_matches_forward_rotation_half_mimo() {
    run_step_matches_forward(cfg_rotation_half_mimo(), false);
}

#[test]
fn step_matches_forward_rotation_half_mimo_random_init() {
    run_step_matches_forward(cfg_rotation_half_mimo(), true);
}

// ── RotationKind::Real1D (no rotation: a real transition) ───────────────

#[test]
fn step_matches_forward_real1d() {
    run_step_matches_forward(cfg_real1d(), false);
}

#[test]
fn step_matches_forward_real1d_random_init() {
    run_step_matches_forward(cfg_real1d(), true);
}

#[test]
fn step_matches_forward_real1d_mimo() {
    run_step_matches_forward(cfg_real1d_mimo(), false);
}

#[test]
fn step_matches_forward_real1d_mimo_random_init() {
    run_step_matches_forward(cfg_real1d_mimo(), true);
}

#[test]
fn step_matches_forward_real1d_scalar() {
    run_step_matches_forward_tol(cfg_real1d_scalar(), false, 2e-2);
}

#[test]
fn step_matches_forward_real1d_scalar_random_init() {
    run_step_matches_forward_tol(cfg_real1d_scalar(), true, 2e-2);
}

// ── has_outproj_norm = true (gated RMSNorm) ─────────────────────────────

#[test]
fn step_matches_forward_outproj_norm() {
    run_step_matches_forward(cfg_outproj_norm(), false);
}

#[test]
fn step_matches_forward_outproj_norm_random_init() {
    run_step_matches_forward(cfg_outproj_norm(), true);
}

#[test]
fn step_matches_forward_outproj_norm_mimo() {
    run_step_matches_forward(cfg_outproj_norm_mimo(), false);
}

#[test]
fn step_matches_forward_outproj_norm_mimo_random_init() {
    run_step_matches_forward(cfg_outproj_norm_mimo(), true);
}

// ── Both features combined ──────────────────────────────────────────────

#[test]
fn step_matches_forward_rotation_half_outproj_norm_mimo() {
    run_step_matches_forward(cfg_rotation_half_outproj_norm_mimo(), false);
}

#[test]
fn step_matches_forward_rotation_half_outproj_norm_mimo_random_init() {
    run_step_matches_forward(cfg_rotation_half_outproj_norm_mimo(), true);
}

// ── Split-prefill continuity (split vs full) ────────────────────────────

/// One longer `forward_double_ssd` over the whole sequence equals two
/// consecutive `forward_double_ssd` calls (prefix then suffix) that thread the
/// returned cache between them. Outputs, every final cache field, and
/// parameter gradients all agree. The initial cache is random, so the chaining
/// starts from a non-trivial state.
///
/// `step_matches_forward_random_init` already subsumes this (parity from an
/// arbitrary initial state implies a `forward`-produced cache continues
/// correctly). This test is a direct, explicit check on the double-ssd
/// pathway. A single `Minimal` config suffices: the tests in
/// `double_ssd::ssd::ssd_path::tests` prove the three SSD paths equivalent
/// among themselves.
fn run_split_matches_full(cfg: Mamba3Config) {
    let device = test_device();
    let model = cfg.init(&device.clone().autodiff());

    let batch = 2;
    let seq_len = 6;
    let split = 2;
    let d_model = cfg.d_model;
    let nheads = cfg.nheads();
    let per_head_dim = cfg.per_head_dim;
    let state_rank = cfg.state_rank;
    let mimo_rank = cfg.mimo_rank;
    let num_rotation_angles = cfg.spec().num_rotation_angles();
    let slots = cfg.tap_pattern.tap_slots(cfg.micro_steps);
    let normal = Distribution::Normal(0.0, 1.0);

    let input = Tensor::<3>::random([batch, seq_len, d_model], normal, &device);
    let heads = Heads {
        out: Tensor::<3>::random([batch, seq_len, d_model], normal, &device),
        ssm: Tensor::<4>::random([batch, nheads, per_head_dim, state_rank], normal, &device),
        k: (slots > 0).then(|| {
            Tensor::<5>::random(
                [batch, slots, mimo_rank, nheads, state_rank],
                normal,
                &device,
            )
        }),
        v: (slots > 0)
            .then(|| Tensor::<4>::random([batch, slots, nheads, per_head_dim], normal, &device)),
        angle: (num_rotation_angles > 0)
            .then(|| Tensor::<3>::random([batch, nheads, num_rotation_angles], normal, &device)),
    };

    let scan_options = Mamba3ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4));
    let init_cache = build_init_cache(&cfg, batch, true);

    let input_full = param_input(&input);
    let cache_full = init_cache.clone();
    let full_scan_options = scan_options.clone();
    let r_full = run_with_grads(&model, &input_full, &heads, |m, x| {
        m.forward_double_ssd(x, Some(cache_full), &full_scan_options, None)
    });

    let input_split = param_input(&input);
    let cache_split = init_cache;
    let split_scan_options = scan_options;
    let r_split = run_with_grads(&model, &input_split, &heads, |m, x| {
        let prefix = x.clone().narrow(1, 0, split);
        let suffix = x.narrow(1, split, seq_len - split);
        let (out_prefix, mid) = m.forward_double_ssd(prefix, Some(cache_split), &split_scan_options, None);
        let (out_suffix, last) = m.forward_double_ssd(suffix, Some(mid), &split_scan_options, None);
        (Tensor::cat(vec![out_prefix, out_suffix], 1), last)
    });

    assert_outputs_match("double-ssd split vs full", &r_full, &r_split, 1e-4);
    check_grads_match("double-ssd split vs full", &r_full, &r_split, 1e-3);
}

#[test]
fn split_matches_full() {
    run_split_matches_full(small_config());
}

// ── siso_specialization: performance switch, identical math ─────────────

/// Flipping the `siso_specialization*` flags must not change anything the caller
/// can observe.
///
/// At `mimo_rank == 1`, the decode path swaps two degenerate GEMMs
/// ([`Mamba3::step_readout`], [`helpers::mimo_outer_sum`]) for a reduction plus
/// broadcast multiplies. [`Mamba3Config::siso_specialization_decode`] selects
/// that swap.
///
/// This test unrolls both branches over several steps, so the specialized
/// state feeds the next step. It compares them on outputs, every final cache
/// field, and every gradient. The test flips both flags together, as a caller
/// does. The per-branch comparisons live in the kernel-level tests. The two
/// models share their weights by construction. Only the flags differ.
fn run_siso_specialization_step_parity(cfg: Mamba3Config, random_init: bool) {
    assert_eq!(1, cfg.mimo_rank, "the flags are inert above mimo_rank = 1");
    let device = test_device();
    let specialized = cfg
        .clone()
        .with_siso_specialization(true)
        .with_siso_specialization_decode(true)
        .init(&device.clone().autodiff());
    let general = Mamba3 {
        spec: Mamba3Spec {
            siso_specialization: false,
            siso_specialization_decode: false,
            ..specialized.spec.clone()
        },
        ..specialized.clone()
    };

    let batch = 2;
    let seq_len = 4;
    let d_model = cfg.d_model;
    let nheads = cfg.nheads();
    let per_head_dim = cfg.per_head_dim;
    let state_rank = cfg.state_rank;
    let mimo_rank = cfg.mimo_rank;
    let num_rotation_angles = cfg.spec().num_rotation_angles();
    let slots = cfg.tap_pattern.tap_slots(cfg.micro_steps);
    let normal = Distribution::Normal(0.0, 1.0);

    let input = Tensor::<3>::random([batch, seq_len, d_model], normal, &device);
    let heads = Heads {
        out: Tensor::<3>::random([batch, seq_len, d_model], normal, &device),
        ssm: Tensor::<4>::random([batch, nheads, per_head_dim, state_rank], normal, &device),
        k: (slots > 0).then(|| {
            Tensor::<5>::random(
                [batch, slots, mimo_rank, nheads, state_rank],
                normal,
                &device,
            )
        }),
        v: (slots > 0)
            .then(|| Tensor::<4>::random([batch, slots, nheads, per_head_dim], normal, &device)),
        angle: (num_rotation_angles > 0)
            .then(|| Tensor::<3>::random([batch, nheads, num_rotation_angles], normal, &device)),
    };

    let unroll = |m: &Mamba3, x: Tensor<3>, init: Mamba3Cache| {
        let mut cache = Some(init);
        let mut outs: Vec<Tensor<2>> = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            let token = x.clone().narrow(1, t, 1).squeeze_dim(1);
            let (out_t, new_cache) = m.step_double_ssd(token, cache);
            cache = Some(new_cache);
            outs.push(out_t);
        }
        (Tensor::stack(outs, 1), cache.unwrap())
    };

    let init_cache = build_init_cache(&cfg, batch, random_init);

    let input_spec = param_input(&input);
    let cache_spec = init_cache.clone();
    let r_spec = run_with_grads(&specialized, &input_spec, &heads, |m, x| {
        unroll(m, x, cache_spec)
    });

    let input_gen = param_input(&input);
    let cache_gen = init_cache;
    let r_gen = run_with_grads(&general, &input_gen, &heads, |m, x| unroll(m, x, cache_gen));

    // Same tolerances as the other parity tests here. The two branches are the
    // same math in a different summation order, so they are not bit-identical.
    // A genuine mismatch (wrong axis, wrong broadcast) diverges by O(1), far
    // above these bounds.
    assert_outputs_match("siso vs general step", &r_spec, &r_gen, 1e-4);
    check_grads_match("siso vs general step", &r_spec, &r_gen, 1e-3);
}

#[test]
fn siso_specialization_step_parity() {
    run_siso_specialization_step_parity(small_config(), false);
}

#[test]
fn siso_specialization_step_parity_random_init() {
    run_siso_specialization_step_parity(small_config(), true);
}

#[test]
fn siso_specialization_step_parity_ngroups2() {
    run_siso_specialization_step_parity(cfg_ngroups2(), true);
}

#[test]
fn siso_specialization_step_parity_outproj_norm() {
    run_siso_specialization_step_parity(cfg_outproj_norm(), true);
}
