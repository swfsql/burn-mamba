use super::*;
use burn::tensor::Distribution;
use burn_stack::utils::test_helpers::{dtype_tol, test_device};

fn small_config() -> Mamba2Config {
    Mamba2Config::new(32)
        .with_state_rank(8)
        .with_expand(2)
        .with_per_head_dim(8)
}

/// A bundle of input + model-parameter gradients extracted from one
/// forward+backward run.  Each `check_grads_match` call compares these
/// across two runs that should be mathematically equivalent.
struct RunGrads {
    out: Tensor<3>,
    /// Final convolution window from the returned cache.
    final_conv: Tensor<3>,
    /// Final state from the returned cache.
    final_ssm: Tensor<4>,
    d_input: Tensor<3>,
    d_in_proj_w: Tensor<2>,
    d_conv1d_w: Tensor<3>,
    d_dt_bias: Tensor<1>,
    d_a_log: Tensor<1>,
    d_d: Tensor<1>,
    d_norm_gamma: Tensor<1>,
    d_out_proj_w: Tensor<2>,
}

/// Fixed (non-tracked) random "downstream heads". They form a scalar loss from
/// the output **and** the final cache. So the backward pass exercises both the
/// output and the state path.
struct Heads {
    out: Tensor<3>,
    conv: Tensor<3>,
    ssm: Tensor<4>,
}

/// Build the initial cache passed to both `forward` and the `step`
/// unrolling. With `random = false`, it is zero (the standard fresh start).
/// With `random = true`, it holds random values. This exercises parity from an
/// arbitrary initial state (conv window + state).
fn build_init_cache(cfg: &Mamba2Config, batch: usize, random: bool) -> Mamba2Cache {
    let device = test_device();
    let conv_dim = cfg.spec().conv_dim();
    let conv_kernel = cfg.conv_kernel;
    let nheads = cfg.nheads();
    let per_head_dim = cfg.per_head_dim;
    let state_rank = cfg.state_rank;
    let (conv, ssm) = if random {
        let dist = Distribution::Normal(0.0, 1.0);
        (
            Tensor::<3>::random([batch, conv_dim, conv_kernel], dist, &device),
            Tensor::<4>::random([batch, nheads, per_head_dim, state_rank], dist, &device),
        )
    } else {
        (
            Tensor::<3>::zeros([batch, conv_dim, conv_kernel], &device),
            Tensor::<4>::zeros([batch, nheads, per_head_dim, state_rank], &device),
        )
    };
    Mamba2Cache {
        conv_bvk: Tensor::from_inner(conv),
        ssm_bhpr: Tensor::from_inner(ssm),
    }
}

/// Compare the output and final cache (conv window + state) of two runs.
fn assert_outputs_match(label: &str, a: &RunGrads, b: &RunGrads, tol: f32) {
    use burn_stack::utils::test_helpers::max_rel_diff;
    let tol = dtype_tol(tol);
    let d_out = max_rel_diff(b.out.clone(), a.out.clone());
    let d_conv = max_rel_diff(b.final_conv.clone(), a.final_conv.clone());
    let d_ssm = max_rel_diff(b.final_ssm.clone(), a.final_ssm.clone());
    assert!(
        d_out < tol,
        "{label}: output max rel diff = {d_out:.6} (tol {tol})"
    );
    assert!(
        d_conv < tol,
        "{label}: final conv window max rel diff = {d_conv:.6} (tol {tol})"
    );
    assert!(
        d_ssm < tol,
        "{label}: final state max rel diff = {d_ssm:.6} (tol {tol})"
    );
}

/// Run a closure that produces an output tensor from a model and an input.
/// The input is a `Param`, so it has its own autodiff leaf. Then derive a
/// scalar loss with a fixed (non-tracked) random "head". Return the gradients
/// of the input and of a representative set of model parameters.
fn run_with_grads(
    model: &Mamba2,
    input: &Param<Tensor<3>>,
    heads: &Heads,
    forward: impl FnOnce(&Mamba2, Tensor<3>) -> (Tensor<3>, Mamba2Cache),
) -> RunGrads {
    let (out_bsd, cache) = forward(model, input.val());
    let out_inner = out_bsd.clone().inner();
    let conv_bvk = cache.conv_bvk;
    let ssm_bhpr = cache.ssm_bhpr;
    let final_conv = conv_bvk.clone().inner();
    let final_ssm = ssm_bhpr.clone().inner();

    // Loss couples the output and the final cache (each via its own random
    // head) so parameter gradients reflect both the output and state paths.
    let out_head_bsd = Tensor::from_inner(heads.out.clone());
    let conv_head_bvk = Tensor::from_inner(heads.conv.clone());
    let ssm_head_bhpr = Tensor::from_inner(heads.ssm.clone());
    let loss = einsum!("bsd,bsd->", out_bsd, out_head_bsd)
        + einsum!("bvk,bvk->", conv_bvk, conv_head_bvk)
        + einsum!("bhpr,bhpr->", ssm_bhpr, ssm_head_bhpr);
    let grads = loss.backward();

    RunGrads {
        out: out_inner,
        final_conv,
        final_ssm,
        d_input: input.val().grad(&grads).expect("grad input"),
        d_in_proj_w: model
            .in_proj
            .weight
            .val()
            .grad(&grads)
            .expect("grad in_proj.weight"),
        d_conv1d_w: model
            .conv1d
            .weight
            .val()
            .grad(&grads)
            .expect("grad conv1d.weight"),
        d_dt_bias: model.dt_bias_h.val().grad(&grads).expect("grad dt_bias_h"),
        d_a_log: model.a_log_h.val().grad(&grads).expect("grad a_log_h"),
        d_d: model.d_h.val().grad(&grads).expect("grad d_h"),
        d_norm_gamma: model
            .norm
            .gamma
            .val()
            .grad(&grads)
            .expect("grad norm.gamma"),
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
    check!(d_conv1d_w, "conv1d.weight");
    check!(d_dt_bias, "dt_bias_h");
    check!(d_a_log, "a_log_h");
    check!(d_d, "d_h");
    check!(d_norm_gamma, "norm.gamma");
    check!(d_out_proj_w, "out_proj.weight");
    assert!(
        failures.is_empty(),
        "gradient mismatches:\n  {}",
        failures.join("\n  ")
    );
}

/// Helper that builds a fresh `Param<Tensor>` from a stable inner tensor.
/// Each run needs a new Param, so that the autodiff leaf has a fresh node.
/// This isolates each backward pass to its own forward graph.
fn param_input(input: &Tensor<3>) -> Param<Tensor<3>> {
    Param::from_tensor(Tensor::from_inner(input.clone()))
}

/// `forward(x)` is mathematically equivalent to repeatedly calling `step`
/// token-by-token from the **same** initial cache. Outputs, the final cache
/// (conv window + state), and parameter gradients must all agree up to
/// float-summation-order noise.
///
/// With `random_init = true` the shared initial cache is random rather than
/// zero. Parity from an arbitrary initial state subsumes the split-prefill
/// (split-vs-full) guarantee. Suppose that `forward` from any state matches
/// the recurrent unrolling from that same state, in outputs *and* final cache.
/// Then a `forward`-produced cache continues correctly when the next call
/// takes it as input.
fn run_step_matches_forward(cfg: Mamba2Config, scan_options: Mamba2ScanOptions, random_init: bool) {
    let device = test_device();
    let model = cfg.init(&device.clone().autodiff());

    let batch = 2;
    // seq_len >= conv_kernel, so the sequence alone sets the final conv
    // window: no column of the initial window stays in it. So the window
    // comparison is well-defined for both zero and random init.
    let seq_len = 5;
    let d_model = cfg.d_model;
    let normal = Distribution::Normal(0.0, 1.0);

    let input = Tensor::<3>::random([batch, seq_len, d_model], normal, &device);
    let heads = Heads {
        out: Tensor::<3>::random([batch, seq_len, d_model], normal, &device),
        conv: Tensor::<3>::random([batch, cfg.spec().conv_dim(), cfg.conv_kernel], normal, &device),
        ssm: Tensor::<4>::random(
            [batch, cfg.nheads(), cfg.per_head_dim, cfg.state_rank],
            normal,
            &device,
        ),
    };

    let init_cache = build_init_cache(&cfg, batch, random_init);

    let input_fwd = param_input(&input);
    let cache_fwd = init_cache.clone();
    let fwd_scan_options = scan_options.clone();
    let r_fwd = run_with_grads(&model, &input_fwd, &heads, |m, x| {
        m.forward(x, Some(cache_fwd), fwd_scan_options, None)
    });

    let input_step = param_input(&input);
    let cache_step = init_cache;
    let r_step = run_with_grads(&model, &input_step, &heads, |m, x| {
        let mut cache: Option<Mamba2Cache> = Some(cache_step);
        let mut outs: Vec<Tensor<2>> = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            let token = x.clone().narrow(1, t, 1).squeeze_dim(1);
            let (out_t, new_cache) = m.step(token, cache);
            cache = Some(new_cache);
            outs.push(out_t);
        }
        (Tensor::stack(outs, 1), cache.unwrap())
    });

    assert_outputs_match("step vs forward", &r_fwd, &r_step, 1e-4);
    // step() and forward() are different reductions of the same SSM, so
    // their per-parameter gradients should also agree, modulo float-
    // summation order noise.
    check_grads_match("step vs forward", &r_fwd, &r_step, 1e-3);

    // ── Guard: the random initial state must actually be consumed ─────
    // Re-run forward from a *zero* initial cache. Its output must differ
    // from the random-init output. Otherwise forward silently ignores the
    // initial state, and forward/step would match trivially.
    if random_init {
        use burn_stack::utils::test_helpers::max_abs_diff;
        let (out_zero, _) = model.forward(
            Tensor::from_inner(input.clone()),
            Some(build_init_cache(&cfg, batch, false)),
            scan_options.clone(),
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

fn cfg_ngroups2() -> Mamba2Config {
    Mamba2Config::new(32)
        .with_state_rank(8)
        .with_expand(2)
        .with_per_head_dim(16)
        .with_ngroups(2)
}

fn cfg_norm_before_gate() -> Mamba2Config {
    Mamba2Config::new(32)
        .with_state_rank(8)
        .with_expand(2)
        .with_per_head_dim(8)
        .with_is_norm_before_gate(true)
}

#[test]
fn step_matches_forward() {
    run_step_matches_forward(small_config(), Mamba2ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)), false);
}

#[test]
fn step_matches_forward_random_init() {
    run_step_matches_forward(small_config(), Mamba2ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)), true);
}

#[test]
fn step_matches_forward_ngroups2() {
    run_step_matches_forward(cfg_ngroups2(), Mamba2ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)), false);
}

#[test]
fn step_matches_forward_ngroups2_random_init() {
    run_step_matches_forward(cfg_ngroups2(), Mamba2ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)), true);
}

// ── is_norm_before_gate = true ───────────────────────────────────────────

#[test]
fn step_matches_forward_norm_before_gate() {
    run_step_matches_forward(
        cfg_norm_before_gate(),
        Mamba2ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)),
        false,
    );
}

#[test]
fn step_matches_forward_norm_before_gate_random_init() {
    run_step_matches_forward(
        cfg_norm_before_gate(),
        Mamba2ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)),
        true,
    );
}

// ── Split-prefill continuity (split vs full) ────────────────────────────

/// One longer `forward` over the whole sequence equals two consecutive
/// `forward` calls (prefix then suffix) that thread the returned cache (conv
/// window + state) between them. Outputs, final cache, and parameter
/// gradients all agree. The initial cache is random, so the chaining starts
/// from a non-trivial state.
///
/// `step_matches_forward_random_init` already subsumes this (parity from an
/// arbitrary initial state implies a `forward`-produced cache continues
/// correctly). This test is a direct, explicit check. A single `Minimal`
/// config suffices: the tests in `mamba2::ssd::ssd_path::tests` prove the
/// three SSD paths equivalent among themselves.
fn run_split_matches_full(cfg: Mamba2Config) {
    let device = test_device();
    let model = cfg.init(&device.clone().autodiff());

    let batch = 2;
    let seq_len = 6;
    let split = 2;
    let d_model = cfg.d_model;
    let normal = Distribution::Normal(0.0, 1.0);

    let input = Tensor::<3>::random([batch, seq_len, d_model], normal, &device);
    let heads = Heads {
        out: Tensor::<3>::random([batch, seq_len, d_model], normal, &device),
        conv: Tensor::<3>::random([batch, cfg.spec().conv_dim(), cfg.conv_kernel], normal, &device),
        ssm: Tensor::<4>::random(
            [batch, cfg.nheads(), cfg.per_head_dim, cfg.state_rank],
            normal,
            &device,
        ),
    };

    let scan_options = Mamba2ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4));
    let init_cache = build_init_cache(&cfg, batch, true);

    let input_full = param_input(&input);
    let cache_full = init_cache.clone();
    let full_scan_options = scan_options.clone();
    let r_full = run_with_grads(&model, &input_full, &heads, |m, x| {
        m.forward(x, Some(cache_full), full_scan_options, None)
    });

    let input_split = param_input(&input);
    let cache_split = init_cache;
    let split_scan_options = scan_options;
    let r_split = run_with_grads(&model, &input_split, &heads, |m, x| {
        let prefix = x.clone().narrow(1, 0, split);
        let suffix = x.narrow(1, split, seq_len - split);
        let (out_prefix, mid) = m.forward(prefix, Some(cache_split), split_scan_options.clone(), None);
        let (out_suffix, last) = m.forward(suffix, Some(mid), split_scan_options, None);
        (Tensor::cat(vec![out_prefix, out_suffix], 1), last)
    });

    assert_outputs_match("split vs full", &r_full, &r_split, 1e-4);
    check_grads_match("split vs full", &r_full, &r_split, 1e-3);
}

#[test]
fn split_matches_full() {
    run_split_matches_full(small_config());
}

// ── Activation bias correction ──────────────────────────────────────────

#[test]
fn step_matches_forward_activation_bias_fixed() {
    run_step_matches_forward(
        small_config().with_activation_bias(Some(ActivationBias::fixed_silu())),
        Mamba2ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)),
        true,
    );
}

#[test]
fn step_matches_forward_activation_bias_adaptive() {
    run_step_matches_forward(
        small_config().with_activation_bias(Some(ActivationBias::Adaptive)),
        Mamba2ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4)),
        true,
    );
}

#[test]
fn activation_bias_changes_output_and_round_trips_config() {
    use burn::config::{Config, config_to_json};
    use burn_stack::utils::test_helpers::max_abs_diff;

    let device = test_device();
    let base_cfg = small_config();
    let base = base_cfg.init(&device);
    let record = base.clone().into_record();
    let x = Tensor::<3>::random([2, 4, base_cfg.d_model], Distribution::Normal(0.0, 1.0), &device);
    let opts = Mamba2ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4));
    let (base_out, _) = base.forward(x.clone(), None, opts.clone(), None);

    for bias in [ActivationBias::fixed_silu(), ActivationBias::Adaptive] {
        let cfg = base_cfg.clone().with_activation_bias(Some(bias));
        let json = config_to_json(&cfg);
        let reloaded = Mamba2Config::load_binary(json.as_bytes()).expect("config reloads");
        assert_eq!(reloaded.activation_bias, Some(bias));

        let model = reloaded.init(&device).load_record(record.clone());
        let (out, _) = model.forward(x.clone(), None, opts.clone(), None);
        assert!(
            max_abs_diff(out, base_out.clone()) > 1e-4,
            "bias {bias:?} must change Mamba2 output"
        );
    }
}
