//! The mechanisms of softmax attention against their direct forms.
//!
//! - **Reduction to Burn.** Equal starts give the rotary table and the
//!   rotated keys of Burn's `RotaryEncoding`.
//! - **Reduction to the attention op.** From a fresh cache, a block is the four
//!   projections around `module::attention`.
//! - **Sliding window.** The output at a token is the last output of the same
//!   weights with no sliding window, on only the last `window` tokens.
//! - **Fast path.** From an empty KV cache, the fast path
//!   (`read_kv_cache = false`) equals the general path in the outputs, in the
//!   cache and in the gradients. The general path is the direct form.
//! - **Rotary state, gradients, no readable pair, overflow, counter limit,
//!   limits, `kv_fill` and Muon.** The overflow and counter-limit tests run on
//!   both paths.
//!
//! The block contracts (`src/family/tests/block_contract.rs`) give the
//! forward/step parity and the window split. The padding tests
//! (`src/padding/tests.rs`) give each padded row against the row alone.

use crate::softmax_attention::prelude::*;
use burn::nn::{RotaryEncoding, RotaryEncodingConfig};
use burn::prelude::*;
use burn::tensor::module::attention;
use burn::tensor::ops::AttentionModuleOptions;
use burn::tensor::{DType, Distribution, FloatDType};
#[cfg(feature = "autodiff")]
use burn::tensor::einsum;
use burn_stack::utils::test_helpers::{dtype_tol, max_abs_diff, max_rel_diff, test_device};

const VAL_TOL: f32 = 1e-4;
#[cfg(feature = "autodiff")]
const GRAD_TOL: f32 = 1e-3;
const D_MODEL: usize = 8;
const N_HEADS: usize = 2;
const HEAD_DIM: usize = D_MODEL / N_HEADS;
/// The rows `L` of the rotary table.
const MAX_WINDOW: usize = 8;
/// 2²⁴, the counter limit.
const LIMIT: f32 = 16_777_216.0;

fn settings(capacity: usize) -> SoftmaxAttentionSettings {
    SoftmaxAttentionSettings::new(D_MODEL, N_HEADS, MAX_WINDOW, capacity)
}

fn causal(capacity: usize, sliding_window: Option<usize>) -> CausalSoftmaxAttentionConfig {
    CausalSoftmaxAttentionConfig::new(settings(capacity)).with_sliding_window(sliding_window)
}

/// The options of the fast path.
fn fast_path() -> SoftmaxAttentionOptions {
    SoftmaxAttentionOptions::new().with_read_kv_cache(false)
}

fn randn<const D: usize>(shape: [usize; D], device: &Device) -> Tensor<D> {
    Tensor::random(shape, Distribution::Normal(0.0, 1.0), device)
}

/// `[batch, s]`, `true` past the length of each row.
fn pad_mask(lens: &[usize], s: usize, device: &Device) -> Tensor<2, Bool> {
    let batch = lens.len();
    let lens: Vec<i64> = lens.iter().map(|&l| l as i64).collect();
    let lens_bs = Tensor::<1, Int>::from_ints(lens.as_slice(), device)
        .reshape([batch, 1])
        .expand([batch, s]);
    Tensor::<1, Int>::arange(0..s as i64, device)
        .reshape([1, s])
        .expand([batch, s])
        .greater_equal(lens_bs)
}

/// The projection `linear` of `x_bsd`, as `[batch, h, s, head_dim]`.
fn heads(linear: &burn::nn::Linear, x_bsd: Tensor<3>) -> Tensor<4> {
    let [batch, s, _] = x_bsd.dims();
    linear.forward(x_bsd).reshape([batch, s, N_HEADS, HEAD_DIM]).swap_dims(1, 2)
}

/// `x_bhsd` with Burn's rotation on its first `w` dims, where `w` is the
/// width of `rope`.
fn burn_rotate(rope: &RotaryEncoding, x_bhsd: Tensor<4>) -> Tensor<4> {
    let w = rope.freq_complex.dims()[1];
    let turned = rope.apply(x_bhsd.clone().narrow(3, 0, w), 0);
    match w == HEAD_DIM {
        true => turned,
        false => Tensor::cat(vec![turned, x_bhsd.narrow(3, w, HEAD_DIM - w)], 3),
    }
}

fn is_all_nan<const D: usize>(t: Tensor<D>) -> bool {
    t.is_nan().all().into_scalar::<bool>()
}

fn is_all_finite<const D: usize>(t: Tensor<D>) -> bool {
    !(t.clone().is_nan().any().into_scalar::<bool>() || t.is_inf().any().into_scalar::<bool>())
}

/// For the starts 0, 3 and 9, the table of the cache equals Burn's
/// `freq_complex` after `shift`. The keys that a window writes equal Burn's
/// `apply` on the projected keys. Two warm forwards (3 tokens, then 6)
/// move the start. This holds with the whole head dim and with a rotary
/// width of 2.
#[test]
fn rotary_state_reduces_to_burn() {
    let device = test_device();
    // Under `dev-f16`, Burn computes its own table in fp16.
    if device.settings().float_dtype != FloatDType::F32 {
        return;
    }
    let tol = dtype_tol(1e-6);
    let (batch, capacity, s) = (2, 32, 5);
    for rotary_width in [None, Some(2)] {
        let config = CausalSoftmaxAttentionConfig::new(settings(capacity).with_rotary_width(rotary_width));
        let block = config.init(&device);
        let w = rotary_width.unwrap_or(HEAD_DIM);
        let mut rope = RotaryEncodingConfig::new(MAX_WINDOW, w).init(&device);
        let mut cache = block.fresh_cache(batch, &device);
        let mut start = 0;
        for (next_start, warm) in [(0, 0), (3, 3), (9, 6)] {
            if warm > 0 {
                cache = block.forward(randn([batch, warm, D_MODEL], &device), Some(cache), SoftmaxAttentionOptions::default(), None).1;
                // `shift` panics when the start does not increase.
                rope.shift(next_start);
            }
            start = next_start;
            let what = format!("rotary width {w}, start {start}");
            for b in 0..batch {
                let got = cache.rope_blw2.clone().narrow(0, b, 1).reshape([MAX_WINDOW, w, 2]);
                let diff = max_abs_diff(got, rope.freq_complex.clone());
                assert!(diff <= tol, "{what}: row {b} of the table differs from Burn by {diff}");
            }
            let x_bsd = randn([batch, s, D_MODEL], &device);
            let want = burn_rotate(&rope, heads(&block.core.key, x_bsd.clone()));
            let (_, after) = block.forward(x_bsd, Some(cache.clone()), SoftmaxAttentionOptions::default(), None);
            let got = after.k_bhcd.narrow(2, start, s);
            let diff = max_rel_diff(got, want);
            assert!(diff <= tol, "{what}: the written keys differ from Burn by {diff}");
        }
        assert_eq!(start, 9);
    }
}

/// From a fresh cache, a block is the four projections around
/// `module::attention`, with Burn's rotation of `q` and `k`.
#[test]
fn a_fresh_call_reduces_to_the_attention_op() {
    let device = test_device();
    let tol = dtype_tol(VAL_TOL);
    let (batch, s) = (2, 6);
    let x_bsd = randn([batch, s, D_MODEL], &device);
    let rope = RotaryEncodingConfig::new(MAX_WINDOW, HEAD_DIM).init(&device);
    let direct = |core: &SoftmaxAttentionCore, is_causal: bool| {
        let q = burn_rotate(&rope, heads(&core.query, x_bsd.clone()));
        let k = burn_rotate(&rope, heads(&core.key, x_bsd.clone()));
        let v = heads(&core.value, x_bsd.clone());
        let options = AttentionModuleOptions { scale: None, softcap: None, is_causal };
        let context = attention(q, k, v, None, None, options).swap_dims(1, 2).reshape([batch, s, D_MODEL]);
        core.output.forward(context)
    };

    let block = causal(16, None).init(&device);
    let (y, _) = block.forward(x_bsd.clone(), None, SoftmaxAttentionOptions::default(), None);
    let diff = max_rel_diff(y, direct(&block.core, true));
    assert!(diff <= tol, "the causal block differs from the attention op by {diff}");

    let block = SoftmaxAttentionConfig::new(settings(16)).init(&device);
    let (y, _) = block.forward(x_bsd.clone(), None, SoftmaxAttentionOptions::default(), None);
    let diff = max_rel_diff(y, direct(&block.core, false));
    assert!(diff <= tol, "`SoftmaxAttention` differs from the attention op by {diff}");
}

/// The sliding window is 3. The output at token `t` is the last output of the
/// same weights with no sliding window. That run starts from a fresh cache,
/// on only the last `min(t + 1, 3)` tokens. The scores read only relative positions, so
/// the two agree. The block runs two windows (4 tokens, then 3) with an
/// attention capacity of 4, so the second window reads the KV cache.
#[test]
fn sliding_window_matches_its_definition() {
    let device = test_device();
    let tol = dtype_tol(VAL_TOL);
    let (batch, window) = (2, 3);
    let block = causal(4, Some(window)).init(&device);
    let no_window = CausalSoftmaxAttention { core: block.core.clone(), sliding_window: None };
    let x_bsd = randn([batch, 7, D_MODEL], &device);
    let (y_first, cache) = block.forward(x_bsd.clone().narrow(1, 0, 4), None, SoftmaxAttentionOptions::default(), None);
    let (y_second, _) = block.forward(x_bsd.clone().narrow(1, 4, 3), Some(cache), SoftmaxAttentionOptions::default(), None);
    let y_bsd = Tensor::cat(vec![y_first, y_second], 1);
    for t in 0..7 {
        let len = (t + 1).min(window);
        let tokens = x_bsd.clone().narrow(1, t + 1 - len, len);
        let (want, _) = no_window.forward(tokens, None, SoftmaxAttentionOptions::default(), None);
        let diff = max_rel_diff(y_bsd.clone().narrow(1, t, 1), want.narrow(1, len - 1, 1));
        assert!(diff <= tol, "token {t}: differs from its definition by {diff}");
    }
}

/// Panic unless the plain state of `cache` has no autodiff and is f32.
fn assert_plain_state(cache: &SoftmaxAttentionCache, what: &str) {
    let tensors = [
        ("kv_count_b", cache.kv_count_b.is_autodiff(), cache.kv_count_b.dtype()),
        ("rope_blw2", cache.rope_blw2.is_autodiff(), cache.rope_blw2.dtype()),
        ("inv_freq_bi", cache.inv_freq_bi.is_autodiff(), cache.inv_freq_bi.dtype()),
        ("start_b", cache.start_b.is_autodiff(), cache.start_b.dtype()),
    ];
    for (name, autodiff, dtype) in tensors {
        assert!(!autodiff, "{what}: `{name}` has autodiff");
        assert_eq!(dtype, DType::F32, "{what}: the dtype of `{name}`");
    }
}

/// On a device with `Balanced` checkpointing, a forward, a `cache_detach` and
/// one more forward do not panic. The plain state stays plain and f32. After
/// the `cache_detach`, `k_bhcd` and `v_bhcd` keep the `Balanced` strategy. A
/// backward from the second forward reaches each weight of the block.
#[cfg(feature = "autodiff")]
#[test]
fn rotary_state_stays_plain_under_checkpointing() {
    use burn::tensor::GradientCheckpointingStrategy as Strategy;
    use burn_stack::modules::cache::cache_detach;
    let device = test_device().autodiff().gradient_checkpointing();
    let block = causal(16, None).init(&device);
    let (_, cache) = block.forward(randn([2, 3, D_MODEL], &device), None, SoftmaxAttentionOptions::default(), None);
    assert_plain_state(&cache, "after the first forward");
    let cache = cache_detach(cache);
    for (name, t) in [("k_bhcd", &cache.k_bhcd), ("v_bhcd", &cache.v_bhcd)] {
        assert_eq!(t.gradient_checkpointing_strategy(), Some(Strategy::Balanced), "`{name}` after `cache_detach`");
    }
    let (y, cache) = block.forward(randn([2, 4, D_MODEL], &device), Some(cache), SoftmaxAttentionOptions::default(), None);
    assert_plain_state(&cache, "after the second forward");
    let grads = y.sum().backward();
    let core = &block.core;
    for (name, linear) in [("query", &core.query), ("key", &core.key), ("value", &core.value), ("output", &core.output)] {
        assert!(linear.weight.val().grad(&grads).is_some(), "`{name}.weight` gets no gradient");
    }
}

/// Without a `cache_detach`, a loss on only the second window gives a gradient
/// to the input of the first window that is not zero.
#[cfg(feature = "autodiff")]
#[test]
fn gradients_go_across_windows() {
    let device = test_device().autodiff();
    let block = causal(16, None).init(&device);
    let x_first = randn([2, 3, D_MODEL], &device).require_grad();
    let (_, cache) = block.forward(x_first.clone(), None, SoftmaxAttentionOptions::default(), None);
    let (y, _) = block.forward(randn([2, 2, D_MODEL], &device), Some(cache), SoftmaxAttentionOptions::default(), None);
    let grads = y.sum().backward();
    let grad = x_first.grad(&grads).expect("the first window gets a gradient");
    let largest = grad.abs().max().into_scalar::<f32>();
    assert!(largest > 0.0, "the gradient of the first window is zero");
}

/// In `SoftmaxAttention`, a row with no real token and an empty KV cache has
/// no readable pair. Its outputs are exactly 0. Each gradient is finite, and
/// the gradient of that row of the input is exactly 0.
#[cfg(feature = "autodiff")]
#[test]
fn a_query_with_no_readable_pair_gives_zero() {
    let device = test_device().autodiff();
    let block = SoftmaxAttentionConfig::new(settings(16)).init(&device);
    let x_bsd = randn([2, 3, D_MODEL], &device).require_grad();
    let pad = pad_mask(&[3, 0], 3, &device);
    let (y_bsd, _) = block.forward(x_bsd.clone(), None, SoftmaxAttentionOptions::default(), Some(pad));
    let empty = y_bsd.clone().narrow(0, 1, 1);
    assert_eq!(empty.abs().max().into_scalar::<f32>(), 0.0, "the outputs of the empty row");
    let grads = einsum!("bsd,bsd->", y_bsd, randn([2, 3, D_MODEL], &device)).backward();
    let grad_x = x_bsd.grad(&grads).expect("the input gets a gradient");
    assert!(is_all_finite(grad_x.clone()), "the gradient of the input is not finite");
    assert_eq!(grad_x.narrow(0, 1, 1).abs().max().into_scalar::<f32>(), 0.0, "the gradient of the empty row");
    let core = &block.core;
    for (name, linear) in [("query", &core.query), ("key", &core.key), ("value", &core.value), ("output", &core.output)] {
        let grad = linear.weight.val().grad(&grads).expect("each weight gets a gradient");
        assert!(is_all_finite(grad), "the gradient of `{name}.weight` is not finite");
    }
}

/// With no sliding window, a forward of more tokens than the attention
/// capacity panics on the host.
#[test]
#[should_panic(expected = "the window of the call has 5 tokens, more than the attention capacity 4 of the KV cache")]
fn a_window_above_the_attention_capacity_panics() {
    let device = test_device();
    let block = causal(4, None).init(&device);
    let _ = block.forward(randn([1, 5, D_MODEL], &device), None, SoftmaxAttentionOptions::default(), None);
}

/// In a debug build, a forward with no sliding window panics on the host when
/// it writes more pairs than the attention capacity. Its NaN does not show.
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "a row writes up to 5 pairs, more than the attention capacity 4")]
fn a_forward_that_overflows_panics_in_a_debug_build() {
    let device = test_device();
    let block = causal(4, None).init(&device);
    let (_, cache) = block.forward(randn([1, 2, D_MODEL], &device), None, SoftmaxAttentionOptions::default(), None);
    let _ = block.forward(randn([1, 3, D_MODEL], &device), Some(cache), SoftmaxAttentionOptions::default(), None);
}

/// With no sliding window and an attention capacity of 4, the step gives
/// finite outputs for tokens 1 to 4, and NaN for token 5.
#[test]
fn the_step_that_overflows_gives_nan() {
    let device = test_device();
    let block = causal(4, None).init(&device);
    let mut cache = block.fresh_cache(2, &device);
    for token in 1..=5 {
        let (y, next) = block.step(randn([2, D_MODEL], &device), Some(cache));
        cache = next;
        match token {
            5 => assert!(is_all_nan(y), "token 5 is not NaN"),
            _ => assert!(is_all_finite(y), "token {token} is not finite"),
        }
    }
}

/// In a batch, only the row that overflows in the step gives NaN. The other
/// row equals that row alone.
#[test]
fn only_the_row_that_overflows_gives_nan() {
    let device = test_device();
    let tol = dtype_tol(VAL_TOL);
    let block = causal(4, None).init(&device);
    let x_bsd = randn([2, 4, D_MODEL], &device);
    let x_bd = randn([2, D_MODEL], &device);
    let pad = pad_mask(&[4, 1], 4, &device);
    let (_, cache) = block.forward(x_bsd.clone(), None, SoftmaxAttentionOptions::default(), Some(pad));
    let (y, _) = block.step(x_bd.clone(), Some(cache));
    assert!(is_all_nan(y.clone().narrow(0, 0, 1)), "row 0 overflows and is not NaN");

    let (_, alone) = block.forward(x_bsd.narrow(0, 1, 1).narrow(1, 0, 1), None, SoftmaxAttentionOptions::default(), None);
    let (y_alone, _) = block.step(x_bd.narrow(0, 1, 1), Some(alone));
    let diff = max_rel_diff(y.narrow(0, 1, 1), y_alone);
    assert!(diff <= tol, "row 1 differs from the row alone by {diff}");
}

/// `cache` with each value of the plain tensor `field` set to `value`.
fn with_counter(mut cache: SoftmaxAttentionCache, field: &str, value: f32) -> SoftmaxAttentionCache {
    let t = match field {
        "start_b" => &mut cache.start_b,
        "kv_count_b" => &mut cache.kv_count_b,
        _ => unreachable!(),
    };
    *t = t.clone().ones_like().mul_scalar(value);
    cache
}

/// With `options`, a forward with `start_b` at 2²⁴ gives NaN in each output,
/// in each kind of block. With `kv_count_b` at 2²⁴, a forward with a sliding
/// window also gives NaN.
fn forwards_at_the_limit_give_nan(options: SoftmaxAttentionOptions, device: &Device) {
    let x_bsd = || randn([2, 2, D_MODEL], device);

    let block = causal(16, None).init(device);
    let cache = with_counter(block.fresh_cache(2, device), "start_b", LIMIT);
    assert!(is_all_nan(block.forward(x_bsd(), Some(cache), options.clone(), None).0), "causal, `start_b`");

    let block = causal(4, Some(4)).init(device);
    let cache = with_counter(block.fresh_cache(2, device), "start_b", LIMIT);
    assert!(is_all_nan(block.forward(x_bsd(), Some(cache), options.clone(), None).0), "sliding window, `start_b`");
    let cache = with_counter(block.fresh_cache(2, device), "kv_count_b", LIMIT);
    assert!(is_all_nan(block.forward(x_bsd(), Some(cache), options.clone(), None).0), "sliding window, `kv_count_b`");

    let block = SoftmaxAttentionConfig::new(settings(16)).init(device);
    let cache = with_counter(block.fresh_cache(2, device), "start_b", LIMIT);
    assert!(is_all_nan(block.forward(x_bsd(), Some(cache), options, None).0), "`SoftmaxAttention`, `start_b`");
}

/// On the general path, each forward of [`forwards_at_the_limit_give_nan`]
/// gives NaN. A step with no sliding window and `kv_count_b` at 2²⁴ also
/// gives NaN.
#[test]
fn a_counter_at_the_limit_gives_nan() {
    let device = test_device();
    forwards_at_the_limit_give_nan(SoftmaxAttentionOptions::default(), &device);

    let block = causal(16, None).init(&device);
    let cache = with_counter(block.fresh_cache(2, &device), "kv_count_b", LIMIT);
    let (y, _) = block.step(randn([2, D_MODEL], &device), Some(cache));
    assert!(is_all_nan(y), "the step, `kv_count_b`");
}

#[test]
#[should_panic(expected = "the window of the call has 9 tokens, more than the 8 rows of the rotary table")]
fn a_window_above_the_rotary_table_panics() {
    let device = test_device();
    let block = causal(16, None).init(&device);
    let _ = block.forward(randn([1, 9, D_MODEL], &device), None, SoftmaxAttentionOptions::default(), None);
}

#[test]
#[should_panic(expected = "`default_attention_capacity` = 4 is less than `sliding_window` = 5")]
fn a_sliding_window_above_the_attention_capacity_panics_in_init() {
    let _ = causal(4, Some(5)).init(&test_device());
}

#[test]
#[should_panic(expected = "the KV cache has the attention capacity 3, less than the sliding window 4")]
fn a_sliding_window_above_the_attention_capacity_panics_in_the_forward() {
    let device = test_device();
    let block = causal(4, Some(4)).init(&device);
    let cache = block.fresh_cache_with_capacity(1, 3, &device);
    let _ = block.forward(randn([1, 2, D_MODEL], &device), Some(cache), SoftmaxAttentionOptions::default(), None);
}

#[test]
#[should_panic(expected = "`rotary_width` = 3 must be even")]
fn an_odd_rotary_width_panics() {
    let _ = CausalSoftmaxAttentionConfig::new(settings(16).with_rotary_width(Some(3))).init(&test_device());
}

#[test]
#[should_panic(expected = "`n_heads` = 4 does not divide `d_model` = 10")]
fn n_heads_that_does_not_divide_d_model_panics() {
    let _ = SoftmaxAttentionConfig::new(SoftmaxAttentionSettings::new(10, 4, MAX_WINDOW, 16)).init(&test_device());
}

/// With an attention capacity of 4 and a sliding window of 4, `kv_fill` gives
/// 3 after 3 tokens and 4 after 7 tokens.
#[test]
fn kv_fill_saturates_at_the_attention_capacity() {
    let device = test_device();
    let block = causal(4, Some(4)).init(&device);
    let (_, cache) = block.forward(randn([1, 3, D_MODEL], &device), None, SoftmaxAttentionOptions::default(), None);
    assert_eq!(cache.kv_fill().into_scalar::<f32>(), 3.0, "after 3 tokens");
    let (_, cache) = block.forward(randn([1, 4, D_MODEL], &device), Some(cache), SoftmaxAttentionOptions::default(), None);
    assert_eq!(cache.kv_fill().into_scalar::<f32>(), 4.0, "after 7 tokens");
}

/// Each config gives exactly the four projection weights as Muon specs.
#[cfg(feature = "optim")]
#[test]
fn each_config_gives_four_muon_specs() {
    use burn_stack::modules::BlockConfig;
    let want = ["core.query.weight", "core.key.weight", "core.value.weight", "core.output.weight"];
    let all = [
        ("CausalSoftmaxAttentionConfig", causal(16, None).muon_projections()),
        ("SoftmaxAttentionConfig", SoftmaxAttentionConfig::new(settings(16)).muon_projections()),
    ];
    for (name, specs) in all {
        let paths: Vec<&str> = specs.iter().map(|spec| spec.path.as_str()).collect();
        assert_eq!(paths, want, "the Muon specs of {name}");
    }
}

// The fast path (`read_kv_cache = false`).

/// The default options select the general path.
#[test]
fn the_default_options_read_the_kv_cache() {
    assert!(SoftmaxAttentionOptions::default().read_kv_cache);
}

/// `t` as one axis.
fn flat<const D: usize>(t: &Tensor<D>) -> Tensor<1> {
    let n = t.shape().num_elements();
    t.clone().reshape([n])
}

/// Panic unless each of the six tensors of `got` agrees with `want` within
/// `tol`.
fn assert_caches_agree(got: &SoftmaxAttentionCache, want: &SoftmaxAttentionCache, tol: f32, what: &str) {
    let fields = [
        ("k_bhcd", flat(&got.k_bhcd), flat(&want.k_bhcd)),
        ("v_bhcd", flat(&got.v_bhcd), flat(&want.v_bhcd)),
        ("kv_count_b", flat(&got.kv_count_b), flat(&want.kv_count_b)),
        ("rope_blw2", flat(&got.rope_blw2), flat(&want.rope_blw2)),
        ("inv_freq_bi", flat(&got.inv_freq_bi), flat(&want.inv_freq_bi)),
        ("start_b", flat(&got.start_b), flat(&want.start_b)),
    ];
    for (name, got, want) in fields {
        let diff = max_rel_diff(got, want);
        assert!(diff <= tol, "{what}: `{name}` differs by {diff}");
    }
}

/// The batch of the tests of the fast path.
#[cfg(feature = "autodiff")]
const BATCH: usize = 3;

/// The gradient of each float parameter of a module, in visiting order.
#[cfg(feature = "autodiff")]
struct ParamGrads<'a> {
    grads: &'a burn::tensor::Gradients,
    out: Vec<Option<Tensor<1>>>,
}

#[cfg(feature = "autodiff")]
impl burn::module::ModuleVisitor for ParamGrads<'_> {
    fn visit_float<const D: usize>(&mut self, param: &burn::module::Param<Tensor<D>>) {
        let leaf = param.val();
        self.out.push(leaf.grad(self.grads).map(|g| flat(&g)));
    }
}

/// The results of one forward and its backward.
#[cfg(feature = "autodiff")]
struct Run {
    y_bsd: Tensor<3>,
    cache: SoftmaxAttentionCache,
    param_grads: Vec<Option<Tensor<1>>>,
    x_grad_bsd: Tensor<3>,
}

/// The fixed random weights of the loss: on the outputs, on `k_bhcd` and on
/// `v_bhcd`.
#[cfg(feature = "autodiff")]
struct LossWeights {
    y_bsd: Tensor<3>,
    k_bhcd: Tensor<4>,
    v_bhcd: Tensor<4>,
}

/// One forward of `block` with `options`, from a new leaf of `x_bsd`, and one
/// backward of its own graph.
#[cfg(feature = "autodiff")]
fn run<B: burn_stack::modules::Block<Cache = SoftmaxAttentionCache, Options = SoftmaxAttentionOptions>>(
    block: &B,
    x_bsd: &Tensor<3>,
    cache: &SoftmaxAttentionCache,
    pad_bs: &Option<Tensor<2, Bool>>,
    weights: &LossWeights,
    options: SoftmaxAttentionOptions,
) -> Run {
    let x_bsd = x_bsd.clone().detach().require_grad();
    let (y_bsd, cache) = block.block_forward(x_bsd.clone(), cache.clone(), options, pad_bs.clone());
    let loss = einsum!("bsd,bsd->", &y_bsd, &weights.y_bsd)
        + einsum!("bhcd,bhcd->", &cache.k_bhcd, &weights.k_bhcd)
        + einsum!("bhcd,bhcd->", &cache.v_bhcd, &weights.v_bhcd);
    let grads = loss.backward();
    let mut param_grads = ParamGrads { grads: &grads, out: Vec::new() };
    block.visit(&mut param_grads);
    let x_grad_bsd = x_bsd.grad(&grads).expect("the input gets a gradient");
    Run { y_bsd, cache, param_grads: param_grads.out, x_grad_bsd }
}

/// The fresh cache of `block`, and a cache with an empty KV cache and an
/// advanced rotary state. The second one keeps the rotary state of a warm
/// cache, and takes the KV cache and `kv_count_b` of a fresh cache.
#[cfg(feature = "autodiff")]
fn empty_kv_caches<B: burn_stack::modules::Block<Cache = SoftmaxAttentionCache, Options = SoftmaxAttentionOptions>>(
    block: &B,
    device: &Device,
) -> [(&'static str, SoftmaxAttentionCache); 2] {
    let fresh = block.fresh_cache(BATCH, device);
    let warm = block
        .block_forward(randn([BATCH, 5, D_MODEL], device), fresh.clone(), SoftmaxAttentionOptions::default(), None)
        .1;
    assert_eq!(warm.start_b.clone().min().into_scalar::<f32>(), 5.0, "the start of the warm cache");
    let advanced = SoftmaxAttentionCache {
        rope_blw2: warm.rope_blw2,
        inv_freq_bi: warm.inv_freq_bi,
        start_b: warm.start_b,
        ..fresh.clone()
    };
    [("the fresh cache", fresh), ("an advanced rotary state", advanced)]
}

/// From each cache of [`empty_kv_caches`], the fast path equals the general
/// path. The outputs and the six cache tensors agree within `VAL_TOL`. The
/// gradients of the parameters and of the input agree within `GRAD_TOL`.
#[cfg(feature = "autodiff")]
fn assert_the_fast_path_equals_the_general_path<
    B: burn_stack::modules::Block<Cache = SoftmaxAttentionCache, Options = SoftmaxAttentionOptions>,
>(
    block: &B,
    s: usize,
    lens: Option<&[usize]>,
    what: &str,
    device: &Device,
) {
    let (val_tol, grad_tol) = (dtype_tol(VAL_TOL), dtype_tol(GRAD_TOL));
    let pad_bs = lens.map(|lens| pad_mask(lens, s, device));
    for (start, cache) in empty_kv_caches(block, device) {
        let what = format!("{what}, from {start}");
        let [_, h, c, head_dim] = cache.k_bhcd.dims();
        let weights = LossWeights {
            y_bsd: randn([BATCH, s, D_MODEL], device),
            k_bhcd: randn([BATCH, h, c, head_dim], device),
            v_bhcd: randn([BATCH, h, c, head_dim], device),
        };
        let x_bsd = randn([BATCH, s, D_MODEL], device);
        let general = run(block, &x_bsd, &cache, &pad_bs, &weights, SoftmaxAttentionOptions::default());
        let fast = run(block, &x_bsd, &cache, &pad_bs, &weights, fast_path());

        let diff = max_rel_diff(fast.y_bsd, general.y_bsd);
        assert!(diff <= val_tol, "{what}: the outputs differ by {diff}");
        assert_caches_agree(&fast.cache, &general.cache, val_tol, &what);
        let diff = max_rel_diff(fast.x_grad_bsd, general.x_grad_bsd);
        assert!(diff <= grad_tol, "{what}: the gradients of the input differ by {diff}");
        assert_eq!(fast.param_grads.len(), general.param_grads.len(), "{what}: the count of parameters");
        for (i, (got, want)) in fast.param_grads.into_iter().zip(general.param_grads).enumerate() {
            match (got, want) {
                (Some(got), Some(want)) => {
                    let diff = max_rel_diff(got, want);
                    assert!(diff <= grad_tol, "{what}: the gradients of parameter {i} differ by {diff}");
                }
                (None, None) => {}
                _ => panic!("{what}: only one path gives a gradient to parameter {i}"),
            }
        }
    }
}

/// The lengths of the rows with right padding, for `s = 7`. The last row has
/// `len_b = 0`.
#[cfg(feature = "autodiff")]
const PAD_LENS: [usize; BATCH] = [7, 3, 0];

/// From an empty KV cache, the fast path equals the general path, in each row
/// of the table of the fast path:
///
/// 1. causal with no sliding window, `s = 7`, with and without right padding,
/// 2. causal with `sliding_window = 4` and `s = 7`, with and without right
///    padding,
/// 3. `SoftmaxAttention` with right padding, with a row of `len_b = 0`,
/// 4. causal with `sliding_window = 4` and `s = 3`, with and without right
///    padding,
/// 5. `SoftmaxAttention` with no padding.
#[cfg(feature = "autodiff")]
#[test]
fn the_fast_path_equals_the_general_path_from_an_empty_kv_cache() {
    let device = test_device().autodiff();
    let block = causal(16, None).init(&device);
    assert_the_fast_path_equals_the_general_path(&block, 7, None, "1. causal", &device);
    assert_the_fast_path_equals_the_general_path(&block, 7, Some(&PAD_LENS), "1. causal, padded", &device);

    let block = causal(16, Some(4)).init(&device);
    assert_the_fast_path_equals_the_general_path(&block, 7, None, "2. sliding window, s = 7", &device);
    let what = "2. sliding window, s = 7, padded";
    assert_the_fast_path_equals_the_general_path(&block, 7, Some(&PAD_LENS), what, &device);

    let block = SoftmaxAttentionConfig::new(settings(16)).init(&device);
    let what = "3. `SoftmaxAttention`, padded";
    assert_the_fast_path_equals_the_general_path(&block, 7, Some(&PAD_LENS), what, &device);

    let block = causal(16, Some(4)).init(&device);
    assert_the_fast_path_equals_the_general_path(&block, 3, None, "4. sliding window, s = 3", &device);
    let what = "4. sliding window, s = 3, padded";
    assert_the_fast_path_equals_the_general_path(&block, 3, Some(&[3, 1, 0]), what, &device);

    let block = SoftmaxAttentionConfig::new(settings(16)).init(&device);
    assert_the_fast_path_equals_the_general_path(&block, 7, None, "5. `SoftmaxAttention`", &device);
}

/// From a warm cache, the fast path reads no pair of an earlier call. So the
/// outputs of the two paths differ, and the six cache tensors still agree.
#[test]
fn the_fast_path_cuts_the_attention_context_of_a_warm_cache() {
    let device = test_device();
    let tol = dtype_tol(VAL_TOL);
    let block = causal(16, None).init(&device);
    let (_, warm) = block.forward(randn([2, 3, D_MODEL], &device), None, SoftmaxAttentionOptions::default(), None);
    let x_bsd = randn([2, 4, D_MODEL], &device);
    let (y_general, general) = block.forward(x_bsd.clone(), Some(warm.clone()), SoftmaxAttentionOptions::default(), None);
    let (y_fast, fast) = block.forward(x_bsd, Some(warm), fast_path(), None);
    let diff = max_rel_diff(y_fast, y_general);
    assert!(diff > tol, "the outputs differ by only {diff}");
    assert_caches_agree(&fast, &general, tol, "a warm cache");
}

/// On the fast path, the padded outputs and the gradients of the padded
/// inputs are exactly 0, in each block kind.
#[cfg(feature = "autodiff")]
#[test]
fn the_fast_path_gives_exact_zeros_at_padding() {
    let device = test_device().autodiff();
    let s = 7;
    let pad_bs = pad_mask(&PAD_LENS, s, &device);
    let real_bsd = pad_bs.clone().bool_not().unsqueeze_dim::<3>(2).expand([BATCH, s, D_MODEL]);
    let blocks = [
        ("causal", causal(16, None).init(&device)),
        ("sliding window", causal(16, Some(4)).init(&device)),
    ];
    let mut zeros = Vec::new();
    for (what, block) in &blocks {
        let x_bsd = randn([BATCH, s, D_MODEL], &device).require_grad();
        let (y_bsd, _) = block.forward(x_bsd.clone(), None, fast_path(), Some(pad_bs.clone()));
        zeros.push((*what, x_bsd, y_bsd));
    }
    let block = SoftmaxAttentionConfig::new(settings(16)).init(&device);
    let x_bsd = randn([BATCH, s, D_MODEL], &device).require_grad();
    let (y_bsd, _) = block.forward(x_bsd.clone(), None, fast_path(), Some(pad_bs));
    zeros.push(("`SoftmaxAttention`", x_bsd, y_bsd));

    for (what, x_bsd, y_bsd) in zeros {
        let padded = y_bsd.clone().mask_fill(real_bsd.clone(), 0.0).abs().max().into_scalar::<f32>();
        assert_eq!(padded, 0.0, "{what}: the padded outputs");
        let grads = einsum!("bsd,bsd->", y_bsd, randn([BATCH, s, D_MODEL], &device)).backward();
        let grad = x_bsd.grad(&grads).expect("the input gets a gradient");
        let padded = grad.mask_fill(real_bsd.clone(), 0.0).abs().max().into_scalar::<f32>();
        assert_eq!(padded, 0.0, "{what}: the gradients of the padded inputs");
    }
}

/// The fast path with no sliding window has the shape assert. A forward of
/// more tokens than the attention capacity panics on the host, although no
/// query reads the KV cache.
#[test]
#[should_panic(expected = "the window of the call has 5 tokens, more than the attention capacity 4 of the KV cache")]
fn a_window_above_the_attention_capacity_panics_on_the_fast_path() {
    let device = test_device();
    let block = causal(4, None).init(&device);
    let _ = block.forward(randn([1, 5, D_MODEL], &device), None, fast_path(), None);
}

/// The fast path with no sliding window has the counter assert. In a debug
/// build, a forward panics on the host when it writes more pairs than the
/// attention capacity.
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "a row writes up to 5 pairs, more than the attention capacity 4")]
fn a_forward_that_overflows_panics_on_the_fast_path_in_a_debug_build() {
    let device = test_device();
    let block = causal(4, None).init(&device);
    let (_, cache) = block.forward(randn([1, 2, D_MODEL], &device), None, fast_path(), None);
    let _ = block.forward(randn([1, 3, D_MODEL], &device), Some(cache), fast_path(), None);
}

/// On the fast path, each forward of [`forwards_at_the_limit_give_nan`] gives
/// NaN.
#[test]
fn a_counter_at_the_limit_gives_nan_on_the_fast_path() {
    forwards_at_the_limit_give_nan(fast_path(), &test_device());
}
