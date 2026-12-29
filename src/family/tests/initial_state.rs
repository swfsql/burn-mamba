//! A learnable initial state `h₀` that the caller gives in a cache, through
//! `cache_with_state` of Mamba-2 and Mamba-3:
//!
//! - A trainable `h₀` in the `cache` of a `forward` gives the same outputs,
//!   final state and gradient of `h₀` on each SSD path.
//! - A trainable `h₀` in the `origin` of a packed call starts each segment.
//!   Each segment gives the outputs that it gives alone from `h₀`, and the
//!   gradient of `h₀` is the sum of the gradients of the segments alone.
//! - A plain `h₀` is a constant start. It gives the outputs of a trainable
//!   `h₀` of the same values, and the weights of the block get a gradient.
//!
//! Each test runs on Mamba-2 and on both pathways of two Mamba-3 settings.

#[cfg(feature = "mamba2")]
use super::m2;
#[cfg(feature = "mamba3")]
use super::m3;
use super::D_MODEL;
use crate::prelude::*;
use burn::module::{ModuleVisitor, Param};
use burn::prelude::*;
use burn::tensor::{Distribution, Gradients, TensorData, einsum};
use burn_stack::utils::test_helpers::{dtype_tol, max_rel_diff, test_device};

const BATCH: usize = 2;
/// The tokens of a `forward`. A chunk holds [`CHUNK_TOKENS`], so a call has
/// a chunk boundary and a padded chunk.
const SEQ: usize = 7;
const CHUNK_TOKENS: usize = 4;
/// The fp32 tolerances of the form-agreement tests.
const VAL_TOL: f32 = 1e-4;
const GRAD_TOL: f32 = 1e-3;
/// The fp32 tolerance of a constant start against a trainable one. The two
/// runs read the same values with the same ops.
const CONSTANT_TOL: f32 = 1e-6;
const PATHS: [SsdPath; 3] = [SsdPath::Minimal, SsdPath::Serial, SsdPath::SerialRecalculated];

/// `(input, cache, origin, ssd_path, pad, reset)` → `(output, cache)`.
type Forward<C> = dyn Fn(
    Tensor<3>,
    Option<C>,
    Option<C>,
    SsdPath,
    Option<Tensor<2, Bool>>,
    Option<Tensor<2, Bool>>,
) -> (Tensor<3>, C);

/// One block setting: its calls, on `test_device().autodiff()`.
struct Case<C> {
    name: String,
    /// `[nheads, per_head_dim, state_rank]`.
    state_dims: [usize; 3],
    /// `cache_with_state(h₀, batch)`.
    with_state: Box<dyn Fn(Tensor<3>, usize) -> C>,
    /// The packed forward, at a chunk of [`CHUNK_TOKENS`] tokens.
    forward: Box<Forward<C>>,
    /// The state of a cache.
    state: fn(&C) -> Tensor<4>,
    /// Whether each float parameter of the block has a gradient in `grads`.
    has_grads: Box<dyn Fn(&Gradients) -> Vec<bool>>,
}

struct HasGrads<'a> {
    grads: &'a Gradients,
    out: Vec<bool>,
}

impl ModuleVisitor for HasGrads<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        self.out.push(param.val().grad(self.grads).is_some());
    }
}

fn has_grads<M: Module>(module: &M, grads: &Gradients) -> Vec<bool> {
    let mut visitor = HasGrads { grads, out: Vec::new() };
    module.visit(&mut visitor);
    visitor.out
}

#[cfg(feature = "mamba2")]
fn mamba2_case() -> Case<Mamba2Cache> {
    let block = m2().init(&test_device().autodiff());
    let (for_state, for_forward, for_grads) = (block.clone(), block.clone(), block.clone());
    Case {
        name: "Mamba-2".to_string(),
        state_dims: [block.nheads(), block.per_head_dim(), block.spec.state_rank],
        with_state: Box::new(move |h0_hpr, batch| for_state.cache_with_state(h0_hpr, batch)),
        forward: Box::new(move |x, cache, origin, ssd_path, pad, reset| {
            let scan_options = Mamba2ScanOptions::new(ssd_path).with_chunk_len(Some(CHUNK_TOKENS));
            for_forward.forward_packed(x, cache, origin, scan_options, pad, reset)
        }),
        state: |cache| cache.ssm_bhpr.clone(),
        has_grads: Box::new(move |grads| has_grads(&for_grads, grads)),
    }
}

/// The base setting, and a setting with MIMO, micro-steps, a lag-`u` tap and
/// a Kalman gain. Each one on both pathways.
#[cfg(feature = "mamba3")]
fn mamba3_cases() -> Vec<Case<Mamba3Cache>> {
    let rich = m3()
        .with_mimo_rank(2)
        .with_micro_steps(2)
        .with_tap_pattern(TapPattern::Vertical)
        .with_gain(Gain::Kalman);
    let mut cases = Vec::new();
    for (setting, config) in [("base", m3()), ("MIMO, u 2, Vertical, Kalman", rich)] {
        for pathway in [Pathway::DoubleSsd, Pathway::SingleSsd] {
            let block = config.init(&test_device().autodiff());
            let (for_state, for_forward, for_grads) = (block.clone(), block.clone(), block.clone());
            cases.push(Case {
                name: format!("Mamba-3, {setting}, {pathway:?}"),
                state_dims: [block.nheads(), block.per_head_dim(), block.spec.state_rank],
                with_state: Box::new(move |h0_hpr, batch| for_state.cache_with_state(h0_hpr, batch)),
                forward: Box::new(move |x, cache, origin, ssd_path, pad, reset| {
                    let scan_options = Mamba3ScanOptions::new(ssd_path)
                        .with_chunk_len(Some(CHUNK_TOKENS * for_forward.spec.micro_steps))
                        .with_pathway(pathway);
                    for_forward.forward_packed(x, cache, origin, scan_options, pad, reset)
                }),
                state: |cache| cache.ssm_bhpr.clone(),
                has_grads: Box::new(move |grads| has_grads(&for_grads, grads)),
            });
        }
    }
    cases
}

/// Run `check` on each case of each enabled family.
macro_rules! on_each_case {
    ($check:ident) => {
        #[cfg(feature = "mamba2")]
        $check(&mamba2_case());
        #[cfg(feature = "mamba3")]
        for case in mamba3_cases() {
            $check(&case);
        }
    };
}

fn normal<const D: usize>(dims: [usize; D], std: f64, device: &Device) -> Tensor<D> {
    Tensor::random(dims, Distribution::Normal(0.0, std), device)
}

/// A leaf of the values `h0_hpr`, with a graph of its own.
fn leaf(h0_hpr: &Tensor<3>) -> Tensor<3> {
    h0_hpr.clone().detach().require_grad()
}

fn grad_of(leaf_hpr: &Tensor<3>, grads: &Gradients) -> Tensor<3> {
    Tensor::from_inner(leaf_hpr.grad(grads).expect("a gradient of h0"))
}

fn assert_close<const D: usize>(got: Tensor<D>, want: Tensor<D>, f32_tol: f32, what: &str) {
    let diff = max_rel_diff(got, want);
    assert!(diff < dtype_tol(f32_tol), "{what}: max rel diff = {diff:.3e}");
}

fn assert_not_zero(grad_hpr: Tensor<3>, what: &str) {
    let max = grad_hpr.abs().max().into_scalar::<f32>();
    assert!(max > 0.0, "{what}: the gradient of h0 is zero");
}

fn check_cache_start<C>(case: &Case<C>) {
    let device = test_device().autodiff();
    let h0_hpr = normal(case.state_dims, 0.5, &device);
    let x_bsd = normal([BATCH, SEQ, D_MODEL], 1.0, &device);
    let [nheads, per_head_dim, state_rank] = case.state_dims;
    let w_y_bsd = normal([BATCH, SEQ, D_MODEL], 1.0, &test_device());
    let w_state_bhpr = normal([BATCH, nheads, per_head_dim, state_rank], 1.0, &test_device());
    let runs: Vec<_> = PATHS
        .iter()
        .map(|&ssd_path| {
            let leaf_hpr = leaf(&h0_hpr);
            let start = (case.with_state)(leaf_hpr.clone(), BATCH);
            let (y_bsd, cache) = (case.forward)(x_bsd.clone(), Some(start), None, ssd_path, None, None);
            let state_bhpr = (case.state)(&cache);
            let loss = einsum!("bsd,bsd->", &y_bsd, &w_y_bsd) + einsum!("bhpr,bhpr->", &state_bhpr, &w_state_bhpr);
            let grad_hpr = grad_of(&leaf_hpr, &loss.backward());
            (ssd_path, y_bsd, state_bhpr, grad_hpr)
        })
        .collect();
    let (_, y_min_bsd, state_min_bhpr, grad_min_hpr) = &runs[0];
    assert_not_zero(grad_min_hpr.clone(), &case.name);
    for (ssd_path, y_bsd, state_bhpr, grad_hpr) in &runs[1..] {
        let what = |part: &str| format!("{}, Minimal vs {ssd_path:?}: {part}", case.name);
        assert_close(y_bsd.clone(), y_min_bsd.clone(), VAL_TOL, &what("outputs"));
        assert_close(state_bhpr.clone(), state_min_bhpr.clone(), VAL_TOL, &what("final state"));
        assert_close(grad_hpr.clone(), grad_min_hpr.clone(), GRAD_TOL, &what("gradient of h0"));
    }
}

/// A trainable `h₀` in the `cache` of a `forward` gives the same outputs,
/// final state and gradient of `h₀` on each SSD path. The gradient is not
/// zero.
#[test]
fn a_trainable_initial_state_in_the_cache_agrees_on_each_ssd_path() {
    on_each_case!(check_cache_start);
}

/// The segments of each packed row, in tokens. Each segment starts at a
/// chunk start, with a reset. Pad tokens fill a segment up to the next chunk
/// start.
const SEGMENTS: [&[usize]; 2] = [&[5, 4], &[4, 6]];

fn check_origin_start<C>(case: &Case<C>) {
    let device = test_device().autodiff();
    let rows = SEGMENTS.len();
    // `(row, start, len)` of each segment.
    let mut segments = Vec::new();
    for (row, lens) in SEGMENTS.iter().enumerate() {
        let mut start = 0;
        for &len in lens.iter() {
            segments.push((row, start, len));
            start += len.next_multiple_of(CHUNK_TOKENS);
        }
    }
    let row_len = segments.iter().map(|&(_, start, len)| start + len.next_multiple_of(CHUNK_TOKENS)).max().unwrap();
    let mut pad = vec![true; rows * row_len];
    let mut reset = vec![false; rows * row_len];
    for &(row, start, len) in &segments {
        pad[row * row_len + start..row * row_len + start + len].fill(false);
        reset[row * row_len + start] = true;
    }
    let mask = |flags: Vec<bool>| Tensor::<2, Bool>::from_data(TensorData::new(flags, [rows, row_len]), &device);

    let h0_hpr = normal(case.state_dims, 0.5, &device);
    let x_bsd = normal([rows, row_len, D_MODEL], 1.0, &device);
    let segment_x = |&(row, start, len): &(usize, usize, usize)| x_bsd.clone().narrow(0, row, 1).narrow(1, start, len);
    let weights: Vec<_> = segments.iter().map(|&(_, _, len)| normal([1, len, D_MODEL], 1.0, &test_device())).collect();

    let mut packed_grads_hpr = Vec::new();
    for ssd_path in [SsdPath::Serial, SsdPath::SerialRecalculated] {
        let what = |part: String| format!("{}, {ssd_path:?}: {part}", case.name);
        let packed_leaf_hpr = leaf(&h0_hpr);
        let origin = (case.with_state)(packed_leaf_hpr.clone(), rows);
        let (y_bsd, _) = (case.forward)(
            x_bsd.clone(),
            None,
            Some(origin),
            ssd_path,
            Some(mask(pad.clone())),
            Some(mask(reset.clone())),
        );
        let alone_leaf_hpr = leaf(&h0_hpr);
        let mut loss_packed = Tensor::<1>::zeros([1], &device);
        let mut loss_alone = Tensor::<1>::zeros([1], &device);
        for (k, (segment, w_bsd)) in segments.iter().zip(&weights).enumerate() {
            let &(row, start, len) = segment;
            let start_cache = (case.with_state)(alone_leaf_hpr.clone(), 1);
            let (y_alone_bsd, _) =
                (case.forward)(segment_x(segment), Some(start_cache), None, ssd_path, None, None);
            let y_packed_bsd = y_bsd.clone().narrow(0, row, 1).narrow(1, start, len);
            let outputs = what(format!("segment {k}'s outputs"));
            assert_close(y_packed_bsd.clone(), y_alone_bsd.clone(), VAL_TOL, &outputs);
            loss_packed = loss_packed + einsum!("bsd,bsd->", y_packed_bsd, w_bsd);
            loss_alone = loss_alone + einsum!("bsd,bsd->", y_alone_bsd, w_bsd);
        }
        let grad_packed_hpr = grad_of(&packed_leaf_hpr, &loss_packed.backward());
        let grad_alone_hpr = grad_of(&alone_leaf_hpr, &loss_alone.backward());
        assert_not_zero(grad_packed_hpr.clone(), &what("packed".to_string()));
        let gradient = what("gradient of h0, packed vs alone".to_string());
        assert_close(grad_packed_hpr.clone(), grad_alone_hpr, GRAD_TOL, &gradient);
        packed_grads_hpr.push(grad_packed_hpr);
    }
    assert_close(
        packed_grads_hpr[1].clone(),
        packed_grads_hpr[0].clone(),
        GRAD_TOL,
        &format!("{}: gradient of h0, Serial vs SerialRecalculated", case.name),
    );
}

/// A trainable `h₀` in the `origin` of a packed call starts each segment. Each
/// row starts with a reset. Each segment gives the outputs that it gives alone
/// from `cache_with_state(h₀)`. The gradient of `h₀` is that of the segments
/// alone, it agrees between `Serial` and `SerialRecalculated`, and it is not
/// zero.
#[test]
fn a_trainable_initial_state_in_the_origin_starts_each_segment() {
    on_each_case!(check_origin_start);
}

fn check_constant_start<C>(case: &Case<C>) {
    let device = test_device().autodiff();
    let h0_hpr = normal(case.state_dims, 0.5, &device);
    let x_bsd = normal([BATCH, SEQ, D_MODEL], 1.0, &device);
    let w_bsd = normal([BATCH, SEQ, D_MODEL], 1.0, &test_device());
    for ssd_path in PATHS {
        let what = format!("{}, {ssd_path:?}", case.name);
        let constant = (case.with_state)(h0_hpr.clone().without_autodiff(), BATCH);
        assert!(!(case.state)(&constant).is_autodiff(), "{what}: the constant start has autodiff");
        let (y_constant_bsd, _) = (case.forward)(x_bsd.clone(), Some(constant), None, ssd_path, None, None);
        assert!(y_constant_bsd.is_tracked(), "{what}: the outputs have no graph");
        let grads = einsum!("bsd,bsd->", &y_constant_bsd, &w_bsd).backward();
        let present = (case.has_grads)(&grads);
        assert!(present.iter().all(|&p| p), "{what}: a parameter has no gradient: {present:?}");

        let trainable = (case.with_state)(leaf(&h0_hpr), BATCH);
        let (y_trainable_bsd, _) = (case.forward)(x_bsd.clone(), Some(trainable), None, ssd_path, None, None);
        let outputs = format!("{what}: constant vs trainable outputs");
        assert_close(y_constant_bsd, y_trainable_bsd, CONSTANT_TOL, &outputs);
    }
}

/// A plain `h₀` (no autodiff) in the `cache` of a block on autodiff is a
/// constant start. The forward gives the outputs of a trainable `h₀` of the
/// same values, and each weight of the block gets a gradient.
#[test]
fn a_constant_initial_state_gives_the_outputs_of_a_trainable_one() {
    on_each_case!(check_constant_start);
}
