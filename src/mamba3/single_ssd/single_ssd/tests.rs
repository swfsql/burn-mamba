use super::*;
use crate::mamba3::mamba3::Mamba3Config;
use crate::mamba3::rotation::{RotationConfig, RotationKind, RotationState};
use burn::module::Param;
use burn::tensor::Distribution;
use burn_stack::utils::test_helpers::{dtype_tol, test_device};

fn small_config() -> Mamba3Config {
    Mamba3Config::new(32)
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

/// Build a matched pair of initial caches for cross-pathway parity: the first
/// for `forward_double_ssd` and `step`, the second for `forward_single_ssd`.
/// With `random = true`, the state and cumulative rotation angle are random,
/// but the previous-token K/V history is **zero**. So the boundary-β seed of
/// the single-ssd form is zero, and both forms share the exact same logical
/// initial state. With `random = false`, everything is zero.
fn build_cross_caches(
    cfg: &Mamba3Config,
    batch: usize,
    random: bool,
) -> (Mamba3Cache, Mamba3Cache) {
    let device = test_device();
    let nheads = cfg.nheads();
    let per_head_dim = cfg.per_head_dim;
    let state_rank = cfg.state_rank;
    let mimo_rank = cfg.mimo_rank;
    let num_rotation_angles = cfg.spec().num_rotation_angles();
    let dist = Distribution::Normal(0.0, 1.0);
    let ssm = if random {
        Tensor::<4>::random([batch, nheads, per_head_dim, state_rank], dist, &device)
    } else {
        Tensor::<4>::zeros([batch, nheads, per_head_dim, state_rank], &device)
    };
    // `Real1D` has no accumulator at all. The other kinds exercised here are
    // abelian. The code builds the angle once, so both caches start from the
    // same rotation.
    let angle = (num_rotation_angles > 0).then(|| {
        if random {
            Tensor::<3>::random([batch, nheads, num_rotation_angles], dist, &device)
        } else {
            Tensor::<3>::zeros([batch, nheads, num_rotation_angles], &device)
        }
    });
    let rotation = || match angle.clone() {
        Some(a) => RotationState::from_angle(Tensor::from_inner(a)),
        None => RotationState::real(),
    };
    // Zero tap history so the two cache forms agree logically.
    let slots = cfg.tap_pattern.tap_slots(cfg.micro_steps);
    let k = Tensor::<5>::zeros([batch, slots, mimo_rank, nheads, state_rank], &device);
    let v = Tensor::<4>::zeros([batch, slots, nheads, per_head_dim], &device);
    let frame = |k, v| Mamba3FrameCache {
        tap_fifo: Some(TapFifo { b_bumhr: Tensor::from_inner(k), x_buhp: Tensor::from_inner(v) }),
        rotation: rotation(),
        log_precision_bh: None,
        tropical_bh: None,
    };
    let c3 = Mamba3Cache {
        ssm_bhpr: Tensor::from_inner(ssm.clone()),
        frame: frame(k.clone(), v.clone()),
    };
    let cm = Mamba3Cache { ssm_bhpr: Tensor::from_inner(ssm), frame: frame(k, v) };
    (c3, cm)
}

/// Build an initial [`Mamba3Cache`] for the single-ssd form continuity test.
/// With `random = true` *every* field (including the previous-token K/V
/// history) is random, exercising forward_single_ssd continuation from an arbitrary
/// accumulator.
fn build_single_ssd_cache(cfg: &Mamba3Config, batch: usize, random: bool) -> Mamba3Cache {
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
    // `Real1D` has no accumulator at all. Every other kind exercised here is
    // the abelian one.
    let rotation = if num_rotation_angles == 0 {
        RotationState::real()
    } else {
        RotationState::from_angle(mk3([batch, nheads, num_rotation_angles]))
    };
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

/// Per-run gradient bundle (a subset of params). It mirrors the equivalent
/// struct in `double_ssd::double_ssd::tests`, but it stays local to avoid
/// cross-module visibility.
struct RunGrads {
    out: Tensor<3>,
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

fn run_with_grads(
    model: &Mamba3,
    input: &Param<Tensor<3>>,
    head: &Tensor<3>,
    forward: impl FnOnce(&Mamba3, Tensor<3>) -> Tensor<3>,
) -> RunGrads {
    let out_bsd = forward(model, input.val());
    let out_inner = out_bsd.clone().inner();
    let head_bsd = Tensor::from_inner(head.clone());
    let loss = einsum!("bsd,bsd->", out_bsd, head_bsd);
    let grads = loss.backward();
    RunGrads {
        out: out_inner,
        d_input: input.val().grad(&grads).expect("grad input"),
        d_in_proj_w: model
            .in_proj
            .weight
            .val()
            .grad(&grads)
            .expect("in_proj.weight"),
        d_dt_bias: model.dt_bias_h.val().grad(&grads).expect("dt_bias_h"),
        d_d: model.d_h.val().grad(&grads).expect("d_h"),
        d_b_norm_gamma: model.b_norm.gamma.val().grad(&grads).expect("b_norm.gamma"),
        d_c_norm_gamma: model.c_norm.gamma.val().grad(&grads).expect("c_norm.gamma"),
        d_b_bias: model.b_bias_hmr.val().grad(&grads).expect("b_bias_hmr"),
        d_c_bias: model.c_bias_hmr.val().grad(&grads).expect("c_bias_hmr"),
        d_out_proj_w: model
            .out_proj
            .weight
            .val()
            .grad(&grads)
            .expect("out_proj.weight"),
    }
}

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

fn param_input(input: &Tensor<3>) -> Param<Tensor<3>> {
    Param::from_tensor(Tensor::from_inner(input.clone()))
}

/// Random downstream heads for the single-ssd form continuity loss (output plus
/// every single-ssd cache field).
struct Heads {
    out: Tensor<3>,
    ssm: Tensor<4>,
    k: Tensor<5>,
    v: Tensor<4>,
    /// `None` when the block is [`RotationKind::Real1D`] and its cache has no
    /// rotation accumulator to attach a loss head to.
    angle: Option<Tensor<3>>,
}

/// Add the term of the rotation accumulator to the loss of a run. It is a no-op
/// when the block is [`RotationKind::Real1D`] and there is no accumulator to
/// attach a head to.
fn add_angle_loss(loss: Tensor<1>, angle: Option<Tensor<3>>, heads: &Heads) -> Tensor<1> {
    match angle {
        Some(angle_bha) => {
            let head_bha = heads
                .angle
                .clone()
                .expect("a rotating kind needs an angle head");
            loss + einsum!("bha,bha->", angle_bha, Tensor::from_inner(head_bha))
        }
        None => loss,
    }
}

/// A [`RunGrads`] plus the final single-ssd cache fields, for the continuity test.
struct SingleSsdRun {
    rg: RunGrads,
    final_ssm: Tensor<4>,
    final_k: Tensor<5>,
    final_v: Tensor<4>,
    final_angle: Option<Tensor<3>>,
}

/// Like [`run_with_grads`], but the loss couples the output with every final
/// cache field, and the function returns the final cache for comparison. Both
/// compared runs use `forward_single_ssd`.
fn run_with_grads_single_ssd(
    model: &Mamba3,
    input: &Param<Tensor<3>>,
    heads: &Heads,
    runner: impl FnOnce(&Mamba3, Tensor<3>) -> (Tensor<3>, Mamba3Cache),
) -> SingleSsdRun {
    let (out_bsd, cache) = runner(model, input.val());
    let out_inner = out_bsd.clone().inner();
    let ssm_bhpr = cache.ssm_bhpr;
    // These tests all run a β tap. `TapPattern::None` never reaches this
    // pathway (`forward_single_ssd` delegates to the double-SSD form for it).
    let TapFifo { b_bumhr: k_bumhr, x_buhp: v_buhp } =
        cache.frame.tap_fifo.expect("a β tap keeps its tap FIFO");
    let angle = cache.frame.rotation.angles_bha;
    let final_ssm = ssm_bhpr.clone().inner();
    let final_k = k_bumhr.clone().inner();
    let final_v = v_buhp.clone().inner();
    let final_angle = angle.clone().map(|a| a.inner());

    let out_head_bsd = Tensor::from_inner(heads.out.clone());
    let ssm_head_bhpr = Tensor::from_inner(heads.ssm.clone());
    let k_head_bumhr = Tensor::from_inner(heads.k.clone());
    let v_head_buhp = Tensor::from_inner(heads.v.clone());
    let loss = add_angle_loss(
        einsum!("bsd,bsd->", out_bsd, out_head_bsd)
            + einsum!("bhpr,bhpr->", ssm_bhpr, ssm_head_bhpr)
            + einsum!("bumhr,bumhr->", k_bumhr, k_head_bumhr)
            + einsum!("buhp,buhp->", v_buhp, v_head_buhp),
        angle,
        heads,
    );
    let grads = loss.backward();

    let rg = RunGrads {
        out: out_inner,
        d_input: input.val().grad(&grads).expect("grad input"),
        d_in_proj_w: model
            .in_proj
            .weight
            .val()
            .grad(&grads)
            .expect("in_proj.weight"),
        d_dt_bias: model.dt_bias_h.val().grad(&grads).expect("dt_bias_h"),
        d_d: model.d_h.val().grad(&grads).expect("d_h"),
        d_b_norm_gamma: model.b_norm.gamma.val().grad(&grads).expect("b_norm.gamma"),
        d_c_norm_gamma: model.c_norm.gamma.val().grad(&grads).expect("c_norm.gamma"),
        d_b_bias: model.b_bias_hmr.val().grad(&grads).expect("b_bias_hmr"),
        d_c_bias: model.c_bias_hmr.val().grad(&grads).expect("c_bias_hmr"),
        d_out_proj_w: model
            .out_proj
            .weight
            .val()
            .grad(&grads)
            .expect("out_proj.weight"),
    };
    SingleSsdRun {
        rg,
        final_ssm,
        final_k,
        final_v,
        final_angle,
    }
}

/// Compare output, every final single-ssd cache field, and parameter gradients.
fn check_single_ssd_match(
    label: &str,
    a: &SingleSsdRun,
    b: &SingleSsdRun,
    val_tol: f32,
    grad_tol: f32,
) {
    use burn_stack::utils::test_helpers::max_abs_diff;
    let val_tol = dtype_tol(val_tol);
    let vals = [
        ("output", max_abs_diff(a.rg.out.clone(), b.rg.out.clone())),
        (
            "final ssm",
            max_abs_diff(a.final_ssm.clone(), b.final_ssm.clone()),
        ),
        (
            "final tap FIFO B",
            max_abs_diff(a.final_k.clone(), b.final_k.clone()),
        ),
        (
            "final tap FIFO x",
            max_abs_diff(a.final_v.clone(), b.final_v.clone()),
        ),
    ];
    let vals: Vec<(&str, f32)> = vals
        .into_iter()
        .chain(
            // `Real1D` has no accumulator to compare.
            a.final_angle
                .clone()
                .zip(b.final_angle.clone())
                .map(|(x, y)| ("final cum_angle", max_abs_diff(x, y))),
        )
        .collect();
    for (name, d) in vals {
        assert!(
            d < val_tol,
            "{label}: {name} max abs diff = {d:.6} (tol {val_tol})"
        );
    }
    check_grads_match(label, &a.rg, &b.rg, grad_tol);
}

/// Guard: a random initial state must actually change the forward_single_ssd output
/// (vs a *zero* single-ssd cache). Otherwise the forward silently ignores the
/// initial state, which would make the parity comparisons pass trivially.
fn guard_random_init_consumed(
    random_init: bool,
    model: &Mamba3,
    cfg: &Mamba3Config,
    batch: usize,
    input: &Tensor<3>,
    scan_options: &Mamba3ScanOptions,
    random_out: &Tensor<3>,
) {
    if !random_init {
        return;
    }
    use burn_stack::utils::test_helpers::max_abs_diff;
    let (out_zero, _) = model.forward_single_ssd(
        Tensor::from_inner(input.clone()),
        Some(build_single_ssd_cache(cfg, batch, false)),
        scan_options,
        None,
    );
    let d = max_abs_diff(random_out.clone(), out_zero.inner());
    assert!(
        d > dtype_tol(1e-3),
        "random initial state appears ignored: random-init vs zero-init \
         output max abs diff = {d:.6} (expected a clear difference)"
    );
}

/// forward_single_ssd ≡ forward_double_ssd on values and gradients, from the same
/// initial state. With `random_init = true` the shared logical initial state
/// is random (random state + cumulative rotation angle, and zero previous-token
/// history, so that the single-ssd and double-ssd forms coincide). The output
/// and all parameter gradients must agree. This test does not compare the
/// final cache.
/// `run_forward_single_ssd_split_matches_full` and
/// `run_cross_pathway_continuation_parity` compare it.
fn forward_match(cfg: Mamba3Config, scan_options: Mamba3ScanOptions, random_init: bool) {
    forward_match_tol(cfg, scan_options, random_init, 1e-3);
}

/// [`forward_match`] with an explicit gradient tolerance.
///
/// Only the `state_rank = 1` rung needs one. QK-norm is then `γ·x/√(x²+ε)`,
/// whose derivative peaks at `γ/√ε ≈ 300`. So a random draw that lands a
/// `B`/`C` channel near zero amplifies fp32 noise by that factor. This does
/// not change the *values* (`|B| = 1` either way), so only this bound moves.
fn forward_match_tol(
    cfg: Mamba3Config,
    scan_options: Mamba3ScanOptions,
    random_init: bool,
    grad_tol: f32,
) {
    let device = test_device();
    let model = cfg.init(&device.clone().autodiff());

    let batch = 2;
    let seq_len = 5;
    let d_model = cfg.d_model;
    let normal = Distribution::Normal(0.0, 1.0);

    let input = Tensor::<3>::random([batch, seq_len, d_model], normal, &device);
    let head = Tensor::<3>::random([batch, seq_len, d_model], normal, &device);

    let (c3, cm) = build_cross_caches(&cfg, batch, random_init);

    let input_a = param_input(&input);
    let c3c = c3;
    let a_scan_options = scan_options.clone();
    let r_fwd_double_ssd = run_with_grads(&model, &input_a, &head, |m, x| {
        let (out, _) = m.forward_double_ssd(x, Some(c3c), &a_scan_options, None);
        out
    });

    let input_b = param_input(&input);
    let cmc = cm;
    let single_ssd_b = scan_options.clone();
    let r_fwd_single_ssd = run_with_grads(&model, &input_b, &head, |m, x| {
        let (out, _) = m.forward_single_ssd(x, Some(cmc), &single_ssd_b, None);
        out
    });

    let diff = (r_fwd_double_ssd.out.clone() - r_fwd_single_ssd.out.clone())
        .abs()
        .max()
        .into_scalar::<f32>();
    let tol = dtype_tol(1e-4);
    assert!(
        diff < tol,
        "forward_double_ssd vs forward_single_ssd max absolute difference = {diff:.6} (expected < {tol})"
    );
    check_grads_match(
        "forward_single_ssd vs forward_double_ssd",
        &r_fwd_double_ssd,
        &r_fwd_single_ssd,
        grad_tol,
    );

    guard_random_init_consumed(
        random_init,
        &model,
        &cfg,
        batch,
        &input,
        &scan_options,
        &r_fwd_single_ssd.out,
    );
}

#[test]
fn forward_match_simple() {
    forward_match(small_config(), Mamba3ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)), false);
}

#[test]
fn forward_match_random_init() {
    forward_match(small_config(), Mamba3ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)), true);
}

#[test]
fn forward_match_ngroups2() {
    forward_match(cfg_ngroups2(), Mamba3ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)), false);
}

#[test]
fn forward_match_ngroups2_random_init() {
    forward_match(cfg_ngroups2(), Mamba3ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)), true);
}

#[test]
fn forward_match_mimo() {
    forward_match(small_config_mimo(), Mamba3ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)), false);
}

#[test]
fn forward_match_mimo_random_init() {
    forward_match(small_config_mimo(), Mamba3ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)), true);
}

#[test]
fn forward_match_mimo_ngroups2() {
    forward_match(cfg_mimo_ngroups2(), Mamba3ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)), false);
}

#[test]
fn forward_match_mimo_ngroups2_random_init() {
    forward_match(cfg_mimo_ngroups2(), Mamba3ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)), true);
}

// ── RotationKind::Real1D (no rotation: a real transition) ───────────────

#[test]
fn forward_match_real1d() {
    forward_match(cfg_real1d(), Mamba3ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)), false);
}

#[test]
fn forward_match_real1d_random_init() {
    forward_match(cfg_real1d(), Mamba3ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)), true);
}

#[test]
fn forward_match_real1d_mimo() {
    forward_match(cfg_real1d_mimo(), Mamba3ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)), false);
}

#[test]
fn forward_match_real1d_scalar() {
    forward_match_tol(
        cfg_real1d_scalar(),
        Mamba3ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)),
        false,
        2e-2,
    );
}

#[test]
fn forward_match_real1d_scalar_random_init() {
    forward_match_tol(
        cfg_real1d_scalar(),
        Mamba3ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)),
        true,
        2e-2,
    );
}

/// The largest absolute difference over every tensor of two caches. The cache
/// traversal ([`CacheTensors`](burn_stack::modules::CacheTensors)) visits each
/// field.
fn cache_max_abs_diff(a: Mamba3Cache, b: Mamba3Cache) -> f32 {
    use burn_stack::modules::{CacheTensors, TensorZip};
    use burn_stack::utils::test_helpers::max_abs_diff;
    struct MaxAbsDiff(f32);
    impl TensorZip for MaxAbsDiff {
        fn zip<const D: usize>(&mut self, a: Tensor<D>, b: Tensor<D>) -> Tensor<D> {
            self.0 = self.0.max(max_abs_diff(a.clone(), b));
            a
        }
    }
    let mut diff = MaxAbsDiff(0.0);
    let _ = a.zip_tensors(b, &mut diff);
    diff.0
}

/// `forward` runs the pathway of its scan options. Each pathway of `forward`
/// gives exactly the output and the final cache of the forward of that
/// pathway.
///
/// The block has a β tap (the default tap pattern), and the input has three
/// chunks. So the two pathways run different arithmetic, and their outputs
/// differ by rounding. The test checks this precondition first.
#[test]
fn forward_runs_the_pathway_of_the_scan_options() {
    use burn_stack::utils::test_helpers::max_abs_diff;
    let device = test_device();
    let config = small_config();
    let model = config.init(&device);
    let input = Tensor::<3>::random([2, 12, config.d_model], Distribution::Normal(0.0, 1.0), &device);
    let scan_options = Mamba3ScanOptions::new(SsdPath::SerialRecalculated).with_chunk_len(Some(4));

    let (out_double, cache_double) = model.forward_double_ssd(input.clone(), None, &scan_options, None);
    let (out_single, cache_single) = model.forward_single_ssd(input.clone(), None, &scan_options, None);
    assert!(
        max_abs_diff(out_double.clone(), out_single.clone()) > 0.0,
        "the input cannot tell the two pathways apart: their outputs are equal",
    );

    for (pathway, out_pathway, cache_pathway) in [
        (Pathway::DoubleSsd, out_double, cache_double),
        (Pathway::SingleSsd, out_single, cache_single),
    ] {
        let (out, cache) = model.forward(input.clone(), None, scan_options.clone().with_pathway(pathway), None);
        let d = max_abs_diff(out, out_pathway);
        assert_eq!(d, 0.0, "{pathway:?}: the output of forward differs by {d}");
        let d = cache_max_abs_diff(cache, cache_pathway);
        assert_eq!(d, 0.0, "{pathway:?}: the final cache of forward differs by {d}");
    }
}

/// forward_single_ssd ≡ token-by-token step on values and gradients, from the same
/// initial state (random when `random_init = true`, with zero previous-token
/// history so the single-ssd and recurrent forms coincide).
fn run_forward_single_ssd_matches_step(
    cfg: Mamba3Config,
    single_ssd_scan_options: Mamba3ScanOptions,
    random_init: bool,
) {
    let device = test_device();
    let model = cfg.init(&device.clone().autodiff());

    let batch = 2;
    let seq_len = 5;
    let d_model = cfg.d_model;
    let normal = Distribution::Normal(0.0, 1.0);

    let input = Tensor::<3>::random([batch, seq_len, d_model], normal, &device);
    let head = Tensor::<3>::random([batch, seq_len, d_model], normal, &device);

    let (_c3, cm) = build_cross_caches(&cfg, batch, random_init);

    let input_a = param_input(&input);
    let cmc = cm.clone();
    let single_ssd_a = single_ssd_scan_options.clone();
    let r_fwd_single_ssd = run_with_grads(&model, &input_a, &head, |m, x| {
        let (out, _) = m.forward_single_ssd(x, Some(cmc), &single_ssd_a, None);
        out
    });

    let input_b = param_input(&input);
    let cmc = cm;
    let r_step = run_with_grads(&model, &input_b, &head, |m, x| {
        let mut cache: Option<Mamba3Cache> = Some(cmc);
        let mut outs: Vec<Tensor<2>> = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            let token = x.clone().narrow(1, t, 1).squeeze_dim(1);
            let (out_t, new_cache) = m.step(token, cache);
            cache = Some(new_cache);
            outs.push(out_t);
        }
        Tensor::stack(outs, 1)
    });

    let diff = (r_fwd_single_ssd.out.clone() - r_step.out.clone())
        .abs()
        .max()
        .into_scalar::<f32>();
    let tol = dtype_tol(1e-4);
    assert!(
        diff < tol,
        "forward_single_ssd vs step max absolute difference = {diff:.6} (expected < {tol})"
    );
    check_grads_match(
        "forward_single_ssd vs step",
        &r_fwd_single_ssd,
        &r_step,
        1e-3,
    );

    guard_random_init_consumed(
        random_init,
        &model,
        &cfg,
        batch,
        &input,
        &single_ssd_scan_options,
        &r_fwd_single_ssd.out,
    );
}

#[test]
fn forward_single_ssd_matches_step() {
    run_forward_single_ssd_matches_step(
        small_config(),
        Mamba3ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)),
        false,
    );
}

#[test]
fn forward_single_ssd_matches_step_random_init() {
    run_forward_single_ssd_matches_step(
        small_config(),
        Mamba3ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)),
        true,
    );
}

#[test]
fn forward_single_ssd_matches_step_real1d() {
    run_forward_single_ssd_matches_step(
        cfg_real1d(),
        Mamba3ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)),
        false,
    );
}

#[test]
fn forward_single_ssd_matches_step_mimo() {
    run_forward_single_ssd_matches_step(
        small_config_mimo(),
        Mamba3ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)),
        false,
    );
}

#[test]
fn forward_single_ssd_matches_step_mimo_random_init() {
    run_forward_single_ssd_matches_step(
        small_config_mimo(),
        Mamba3ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)),
        true,
    );
}

/// forward_single_ssd continuation from a **random** initial single-ssd cache:
/// `forward_single_ssd(full, cache) ≡ forward_single_ssd(prefix, cache)` then
/// `forward_single_ssd(suffix, mid_cache)`. Compares outputs, the final single-ssd cache,
/// and gradients. A random initial cache covers the split-prefill
/// continuity guarantee from any starting state (a zero-init split-vs-full test
/// is a special case). The guard at the end checks that the block uses the
/// initial cache (and does not silently ignore it).
fn run_forward_single_ssd_split_matches_full(cfg: Mamba3Config, single_ssd_scan_options: Mamba3ScanOptions) {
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
    let normal = Distribution::Normal(0.0, 1.0);

    let input = Tensor::<3>::random([batch, seq_len, d_model], normal, &device);
    let heads = Heads {
        out: Tensor::<3>::random([batch, seq_len, d_model], normal, &device),
        ssm: Tensor::<4>::random([batch, nheads, per_head_dim, state_rank], normal, &device),
        k: Tensor::<5>::random(
            [
                batch,
                cfg.tap_pattern.tap_slots(cfg.micro_steps),
                mimo_rank,
                nheads,
                state_rank,
            ],
            normal,
            &device,
        ),
        v: Tensor::<4>::random(
            [
                batch,
                cfg.tap_pattern.tap_slots(cfg.micro_steps),
                nheads,
                per_head_dim,
            ],
            normal,
            &device,
        ),
        angle: (num_rotation_angles > 0)
            .then(|| Tensor::<3>::random([batch, nheads, num_rotation_angles], normal, &device)),
    };

    let init_cache = build_single_ssd_cache(&cfg, batch, true);

    let input_full = param_input(&input);
    let cache_full = init_cache.clone();
    let single_ssd_f = single_ssd_scan_options.clone();
    let r_full = run_with_grads_single_ssd(&model, &input_full, &heads, |m, x| {
        m.forward_single_ssd(x, Some(cache_full), &single_ssd_f, None)
    });

    let input_split = param_input(&input);
    let cache_split = init_cache;
    let single_ssd_s = single_ssd_scan_options.clone();
    let r_split = run_with_grads_single_ssd(&model, &input_split, &heads, |m, x| {
        let prefix = x.clone().narrow(1, 0, split);
        let suffix = x.narrow(1, split, seq_len - split);
        let (out_prefix, mid) = m.forward_single_ssd(prefix, Some(cache_split), &single_ssd_s, None);
        let (out_suffix, last) = m.forward_single_ssd(suffix, Some(mid), &single_ssd_s, None);
        (Tensor::cat(vec![out_prefix, out_suffix], 1), last)
    });

    check_single_ssd_match(
        "forward_single_ssd split vs full",
        &r_full,
        &r_split,
        1e-4,
        1e-3,
    );

    // Guard: the random initial single_ssd cache must change the full output.
    {
        use burn_stack::utils::test_helpers::max_abs_diff;
        let (out_zero, _) = model.forward_single_ssd(
            Tensor::from_inner(input.clone()),
            Some(build_single_ssd_cache(&cfg, batch, false)),
            &single_ssd_scan_options,
            None,
        );
        let d = max_abs_diff(r_full.rg.out.clone(), out_zero.inner());
        assert!(
            d > dtype_tol(1e-3),
            "random initial state appears ignored: random-init vs zero-init \
             output max abs diff = {d:.6} (expected a clear difference)"
        );
    }
}

#[test]
fn forward_single_ssd_split_matches_full() {
    run_forward_single_ssd_split_matches_full(
        small_config(),
        Mamba3ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)),
    );
}

#[test]
fn forward_single_ssd_split_matches_full_mimo() {
    run_forward_single_ssd_split_matches_full(
        small_config_mimo(),
        Mamba3ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)),
    );
}

// ── Cross-pathway continuation parity ───────────────────────────────────

/// Like [`run_with_grads_single_ssd`], but the runner returns the four
/// final-cache field tensors directly (so the pathway of the last call does
/// not matter). The loss couples the output with every final-cache field. The
/// function returns the gradients of the input and of representative
/// parameters, with the (inner) output and final-cache values.
#[allow(clippy::type_complexity)]
fn run_cache_fields_with_grads(
    model: &Mamba3,
    input: &Param<Tensor<3>>,
    heads: &Heads,
    runner: impl FnOnce(
        &Mamba3,
        Tensor<3>,
    ) -> (
        Tensor<3>, // out
        Tensor<4>, // ssm_bhpr
        Tensor<5>, // the B of the tap FIFO
        Tensor<4>, // the x of the tap FIFO
        Tensor<3>, // cum_angle_bha
    ),
) -> SingleSsdRun {
    let (out_bsd, ssm_bhpr, k_bumhr, v_buhp, angle) = runner(model, input.val());
    let out_inner = out_bsd.clone().inner();
    let final_ssm = ssm_bhpr.clone().inner();
    let final_k = k_bumhr.clone().inner();
    let final_v = v_buhp.clone().inner();
    let final_angle = Some(angle.clone().inner());

    let out_head_bsd = Tensor::from_inner(heads.out.clone());
    let ssm_head_bhpr = Tensor::from_inner(heads.ssm.clone());
    let k_head_bumhr = Tensor::from_inner(heads.k.clone());
    let v_head_buhp = Tensor::from_inner(heads.v.clone());
    let loss = add_angle_loss(
        einsum!("bsd,bsd->", out_bsd, out_head_bsd)
            + einsum!("bhpr,bhpr->", ssm_bhpr, ssm_head_bhpr)
            + einsum!("bumhr,bumhr->", k_bumhr, k_head_bumhr)
            + einsum!("buhp,buhp->", v_buhp, v_head_buhp),
        Some(angle),
        heads,
    );
    let grads = loss.backward();

    let rg = RunGrads {
        out: out_inner,
        d_input: input.val().grad(&grads).expect("grad input"),
        d_in_proj_w: model
            .in_proj
            .weight
            .val()
            .grad(&grads)
            .expect("in_proj.weight"),
        d_dt_bias: model.dt_bias_h.val().grad(&grads).expect("dt_bias_h"),
        d_d: model.d_h.val().grad(&grads).expect("d_h"),
        d_b_norm_gamma: model.b_norm.gamma.val().grad(&grads).expect("b_norm.gamma"),
        d_c_norm_gamma: model.c_norm.gamma.val().grad(&grads).expect("c_norm.gamma"),
        d_b_bias: model.b_bias_hmr.val().grad(&grads).expect("b_bias_hmr"),
        d_c_bias: model.c_bias_hmr.val().grad(&grads).expect("c_bias_hmr"),
        d_out_proj_w: model
            .out_proj
            .weight
            .val()
            .grad(&grads)
            .expect("out_proj.weight"),
    };
    SingleSsdRun {
        rg,
        final_ssm,
        final_k,
        final_v,
        final_angle,
    }
}

/// Cross-pathway continuation parity. From one shared, fully-random initial
/// cache, two consecutive forward calls split a sequence into prefix+suffix.
/// The cache of the prefix continues its sequence on the other pathway:
///
/// - **A**: `forward_double_ssd(prefix)` → `forward_single_ssd(suffix)`.
/// - **B**: `forward_single_ssd(prefix)` → `forward_double_ssd(suffix)`.
///
/// Both directions must yield the same concatenated output, the same final
/// cache (every field, compared directly), and the same parameter/input
/// gradients. So a cache from one pathway continues its sequence on the other,
/// inside the autodiff graph (see [`crate::mamba3::cache`]). The mid-point
/// cache always carries a non-trivial previous-token K/V history.
fn run_cross_pathway_continuation_parity(cfg: Mamba3Config, scan_options: Mamba3ScanOptions) {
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
    let normal = Distribution::Normal(0.0, 1.0);

    let input = Tensor::<3>::random([batch, seq_len, d_model], normal, &device);
    let heads = Heads {
        out: Tensor::<3>::random([batch, seq_len, d_model], normal, &device),
        ssm: Tensor::<4>::random([batch, nheads, per_head_dim, state_rank], normal, &device),
        k: Tensor::<5>::random(
            [
                batch,
                cfg.tap_pattern.tap_slots(cfg.micro_steps),
                mimo_rank,
                nheads,
                state_rank,
            ],
            normal,
            &device,
        ),
        v: Tensor::<4>::random(
            [
                batch,
                cfg.tap_pattern.tap_slots(cfg.micro_steps),
                nheads,
                per_head_dim,
            ],
            normal,
            &device,
        ),
        angle: (num_rotation_angles > 0)
            .then(|| Tensor::<3>::random([batch, nheads, num_rotation_angles], normal, &device)),
    };

    // Shared, fully-random initial cache fields (including the previous-token
    // K/V history). Both runs start from the exact same logical state.
    let init_ssm = Tensor::<4>::random([batch, nheads, per_head_dim, state_rank], normal, &device);
    let slots = cfg.tap_pattern.tap_slots(cfg.micro_steps);
    let init_k =
        Tensor::<5>::random([batch, slots, mimo_rank, nheads, state_rank], normal, &device);
    let init_v = Tensor::<4>::random([batch, slots, nheads, per_head_dim], normal, &device);
    let init_angle = Tensor::<3>::random([batch, nheads, num_rotation_angles], normal, &device);

    let double_scan_options = scan_options.clone();
    let single_scan_options = scan_options;

    // ── Run A: double → single ───────────────────────────────────────────
    let input_a = param_input(&input);
    let (pd_a, ps_a) = (double_scan_options.clone(), single_scan_options.clone());
    let (ssm_a, k_a, v_a, ang_a) = (
        init_ssm.clone(),
        init_k.clone(),
        init_v.clone(),
        init_angle.clone(),
    );
    let run_a = run_cache_fields_with_grads(&model, &input_a, &heads, move |m, x| {
        let init_double = Mamba3Cache {
            ssm_bhpr: Tensor::from_inner(ssm_a),
            frame: Mamba3FrameCache {
                tap_fifo: Some(TapFifo {
                    b_bumhr: Tensor::from_inner(k_a),
                    x_buhp: Tensor::from_inner(v_a),
                }),
                rotation: RotationState::from_angle(Tensor::from_inner(ang_a)),
                log_precision_bh: None,
                tropical_bh: None,
            },
        };
        let prefix = x.clone().narrow(1, 0, split);
        let suffix = x.narrow(1, split, seq_len - split);
        let (out_prefix, mid_double) = m.forward_double_ssd(prefix, Some(init_double), &pd_a, None);
        let (out_suffix, last) = m.forward_single_ssd(suffix, Some(mid_double), &ps_a, None);
        let out = Tensor::cat(vec![out_prefix, out_suffix], 1);
        let fifo = last.frame.tap_fifo.expect("a β tap keeps its tap FIFO");
        (out, last.ssm_bhpr, fifo.b_bumhr, fifo.x_buhp, last.frame.rotation.angle())
    });

    // ── Run B: single → double ───────────────────────────────────────────
    let input_b = param_input(&input);
    let (pd_b, ps_b) = (double_scan_options, single_scan_options);
    let (ssm_b, k_b, v_b, ang_b) = (init_ssm, init_k, init_v, init_angle);
    let run_b = run_cache_fields_with_grads(&model, &input_b, &heads, move |m, x| {
        let init_single = Mamba3Cache {
            ssm_bhpr: Tensor::from_inner(ssm_b),
            frame: Mamba3FrameCache {
                tap_fifo: Some(TapFifo {
                    b_bumhr: Tensor::from_inner(k_b),
                    x_buhp: Tensor::from_inner(v_b),
                }),
                rotation: RotationState::from_angle(Tensor::from_inner(ang_b)),
                log_precision_bh: None,
                tropical_bh: None,
            },
        };
        let prefix = x.clone().narrow(1, 0, split);
        let suffix = x.narrow(1, split, seq_len - split);
        let (out_prefix, mid_single) = m.forward_single_ssd(prefix, Some(init_single), &ps_b, None);
        let (out_suffix, last) = m.forward_double_ssd(suffix, Some(mid_single), &pd_b, None);
        let out = Tensor::cat(vec![out_prefix, out_suffix], 1);
        let fifo = last.frame.tap_fifo.expect("a β tap keeps its tap FIFO");
        (out, last.ssm_bhpr, fifo.b_bumhr, fifo.x_buhp, last.frame.rotation.angle())
    });

    check_single_ssd_match(
        "cross-pathway continuation parity (double↔single)",
        &run_a,
        &run_b,
        1e-4,
        1e-3,
    );
}

#[test]
fn cross_pathway_continuation_parity() {
    run_cross_pathway_continuation_parity(small_config(), Mamba3ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)));
}

#[test]
fn cross_pathway_continuation_parity_mimo() {
    run_cross_pathway_continuation_parity(small_config_mimo(), Mamba3ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)));
}

#[test]
fn cross_pathway_continuation_parity_ngroups2() {
    run_cross_pathway_continuation_parity(cfg_ngroups2(), Mamba3ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)));
}

#[test]
fn cross_pathway_continuation_parity_mimo_ngroups2() {
    run_cross_pathway_continuation_parity(cfg_mimo_ngroups2(), Mamba3ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)));
}

// ── Quaternion4D on the single-ssd pathway ──────────────────────────────
//
// The single-pass SSD scan is rotation-agnostic (it consumes the rotated
// B̄/C̄). So once `forward_single_ssd` applies the quaternion rotation, it must
// match `forward_double_ssd` (the verified reference pathway) and the recurrent
// `step`. Both runs start from a fresh (None) cache. Each run builds its own
// fresh cache (identity quaternion, zero state/history). These caches are
// logically identical across pathways, so the test needs no manual cross-cache
// construction.

fn cfg_quat() -> Mamba3Config {
    Mamba3Config::new(32)
        .with_state_rank(8)
        .with_expand(2)
        .with_per_head_dim(8)
        .with_rotation(RotationConfig::quaternion())
}

fn cfg_quat_mimo() -> Mamba3Config {
    cfg_quat().with_mimo_rank(2)
}

fn cfg_quat_partial() -> Mamba3Config {
    Mamba3Config::new(32)
        .with_state_rank(16)
        .with_expand(2)
        .with_per_head_dim(8)
        .with_rotation(RotationConfig::partial(RotationKind::Quaternion4D, 0.5))
}

/// Quaternion4D: `forward_single_ssd ≡ forward_double_ssd` on values and
/// gradients, both from a fresh cache.
fn quaternion_single_matches_double(cfg: Mamba3Config, scan_options: Mamba3ScanOptions) {
    let device = test_device();
    let model = cfg.init(&device.clone().autodiff());

    let batch = 2;
    let seq_len = 5;
    let d_model = cfg.d_model;
    let normal = Distribution::Normal(0.0, 1.0);
    let input = Tensor::<3>::random([batch, seq_len, d_model], normal, &device);
    let head = Tensor::<3>::random([batch, seq_len, d_model], normal, &device);

    let double_scan_options = scan_options.clone();
    let r_double = run_with_grads(&model, &param_input(&input), &head, move |m, x| {
        m.forward_double_ssd(x, None, &double_scan_options, None).0
    });
    let single_scan_options = scan_options;
    let r_single = run_with_grads(&model, &param_input(&input), &head, move |m, x| {
        m.forward_single_ssd(x, None, &single_scan_options, None).0
    });

    let diff = (r_double.out.clone() - r_single.out.clone())
        .abs()
        .max()
        .into_scalar::<f32>();
    assert!(
        diff < dtype_tol(1e-4),
        "quaternion forward_single_ssd vs forward_double_ssd max abs diff = {diff:.6}"
    );
    check_grads_match("quaternion single vs double", &r_double, &r_single, 1e-3);
}

/// Quaternion4D: `forward_single_ssd ≡ step` unrolling, both fresh.
fn quaternion_single_matches_step(cfg: Mamba3Config, scan_options: Mamba3ScanOptions) {
    let device = test_device();
    let model = cfg.init(&device.clone().autodiff());

    let batch = 2;
    let seq_len = 5;
    let d_model = cfg.d_model;
    let normal = Distribution::Normal(0.0, 1.0);
    let input = Tensor::<3>::random([batch, seq_len, d_model], normal, &device);
    let head = Tensor::<3>::random([batch, seq_len, d_model], normal, &device);

    let single_scan_options = scan_options;
    let r_single = run_with_grads(&model, &param_input(&input), &head, move |m, x| {
        m.forward_single_ssd(x, None, &single_scan_options, None).0
    });
    let r_step = run_with_grads(&model, &param_input(&input), &head, |m, x| {
        let mut cache: Option<Mamba3Cache> = None;
        let mut outs: Vec<Tensor<2>> = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            let token = x.clone().narrow(1, t, 1).squeeze_dim(1);
            let (out_t, new_cache) = m.step(token, cache);
            cache = Some(new_cache);
            outs.push(out_t);
        }
        Tensor::stack(outs, 1)
    });

    let diff = (r_single.out.clone() - r_step.out.clone())
        .abs()
        .max()
        .into_scalar::<f32>();
    assert!(
        diff < dtype_tol(1e-4),
        "quaternion forward_single_ssd vs step max abs diff = {diff:.6}"
    );
    check_grads_match("quaternion single vs step", &r_single, &r_step, 1e-3);
}

#[test]
fn quaternion_single_matches_double_full_rotation() {
    quaternion_single_matches_double(cfg_quat(), Mamba3ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)));
}

#[test]
fn quaternion_single_matches_double_partial_rotation() {
    quaternion_single_matches_double(
        cfg_quat_partial(),
        Mamba3ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)),
    );
}

#[test]
fn quaternion_single_matches_double_mimo() {
    quaternion_single_matches_double(cfg_quat_mimo(), Mamba3ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)));
}

#[test]
fn quaternion_single_matches_step_full_rotation() {
    quaternion_single_matches_step(cfg_quat(), Mamba3ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)));
}

#[test]
fn quaternion_single_matches_step_mimo() {
    quaternion_single_matches_step(cfg_quat_mimo(), Mamba3ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)));
}

// ── siso_specialization: performance switch, identical math ─────────────

/// Flipping the `siso_specialization*` flags must not change anything the caller
/// can observe on the single-SSD forward.
///
/// At `mimo_rank == 1`, this path takes the specialized branches of two sites:
///
/// - the diagonal γ-correction (`ssd::diag`, inside every SSD path). This
///   includes the recompute backward, which must pick the *same* branch as its
///   forward. The flag of this site is [`Mamba3Config::siso_specialization`].
/// - the boundary-β seed (`helpers::mimo_outer_sum`, the per-token flag).
///
/// The test flips both flags together, so that it covers the two sites. The two
/// models share their weights by construction. Only the flags differ.
fn run_siso_specialization_forward_parity(cfg: Mamba3Config, scan_options: Mamba3ScanOptions) {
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
    let seq_len = 8;
    let d_model = cfg.d_model;
    let nheads = cfg.nheads();
    let per_head_dim = cfg.per_head_dim;
    let state_rank = cfg.state_rank;
    let mimo_rank = cfg.mimo_rank;
    let num_rotation_angles = cfg.spec().num_rotation_angles();
    let normal = Distribution::Normal(0.0, 1.0);

    let input = Tensor::<3>::random([batch, seq_len, d_model], normal, &device);
    let heads = Heads {
        out: Tensor::<3>::random([batch, seq_len, d_model], normal, &device),
        ssm: Tensor::<4>::random([batch, nheads, per_head_dim, state_rank], normal, &device),
        k: Tensor::<5>::random(
            [
                batch,
                cfg.tap_pattern.tap_slots(cfg.micro_steps),
                mimo_rank,
                nheads,
                state_rank,
            ],
            normal,
            &device,
        ),
        v: Tensor::<4>::random(
            [
                batch,
                cfg.tap_pattern.tap_slots(cfg.micro_steps),
                nheads,
                per_head_dim,
            ],
            normal,
            &device,
        ),
        angle: (num_rotation_angles > 0)
            .then(|| Tensor::<3>::random([batch, nheads, num_rotation_angles], normal, &device)),
    };

    // A random initial cache so the boundary-β seed (the other specialized
    // site on this path) is non-zero.
    let init_cache = build_single_ssd_cache(&cfg, batch, true);

    let input_spec = param_input(&input);
    let cache_spec = init_cache.clone();
    let spec_scan_options = scan_options.clone();
    let r_spec = run_with_grads_single_ssd(&specialized, &input_spec, &heads, |m, x| {
        m.forward_single_ssd(x, Some(cache_spec), &spec_scan_options, None)
    });

    let input_gen = param_input(&input);
    let cache_gen = init_cache;
    let gen_scan_options = scan_options;
    let r_gen = run_with_grads_single_ssd(&general, &input_gen, &heads, |m, x| {
        m.forward_single_ssd(x, Some(cache_gen), &gen_scan_options, None)
    });

    // Same tolerances as the other parity tests here. The branches differ only
    // in summation order, while a real mismatch diverges by O(1).
    check_single_ssd_match("siso vs general forward", &r_spec, &r_gen, 1e-4, 1e-3);
}

#[test]
fn siso_specialization_forward_parity_minimal() {
    run_siso_specialization_forward_parity(
        small_config(),
        Mamba3ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)),
    );
}

#[test]
fn siso_specialization_forward_parity_serial() {
    run_siso_specialization_forward_parity(
        small_config(),
        Mamba3ScanOptions::new(SsdPath::Serial).with_chunk_len(Some(4)),
    );
}

/// The recompute backward is the one that could disagree with its own forward:
/// the branch choice has to be carried into the autodiff node's state.
#[test]
fn siso_specialization_forward_parity_serial_recalculated() {
    run_siso_specialization_forward_parity(
        small_config(),
        Mamba3ScanOptions::new(SsdPath::SerialRecalculated).with_chunk_len(Some(4)),
    );
}

#[test]
fn siso_specialization_forward_parity_real1d() {
    run_siso_specialization_forward_parity(
        cfg_real1d(),
        Mamba3ScanOptions::new(SsdPath::SerialRecalculated).with_chunk_len(Some(4)),
    );
}
