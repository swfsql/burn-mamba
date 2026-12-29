//! A right-padded call is each of its rows run alone. This holds for:
//!
//! - the outputs of a row's real tokens,
//! - every field of its returned cache,
//! - the gradients of a loss over both, with respect to every parameter, to
//!   the input and to every tensor of the incoming cache.
//!
//! Each call continues an unpadded one, so the cache that it reads is not
//! fresh. The tensors of that cache are new leaves, and the padded call and
//! the calls of the single rows read the same leaves. A row with no real token
//! at all must return that cache untouched.
//!
//! One more check covers the rotation of Mamba-3, in a padded call and in a
//! packed call. A row whose last segment has no real token returns its start
//! rotation, with no difference. The full gradient goes to that start
//! rotation.
//!
//! For softmax attention, one more check covers the padded positions. The
//! padded outputs and the gradients of the padded inputs are exactly 0.

#[cfg(feature = "mamba1")]
use crate::mamba1::prelude::*;
#[cfg(feature = "mamba2")]
use crate::mamba2::prelude::*;
#[cfg(feature = "mamba3")]
use crate::mamba3::prelude::*;
#[cfg(feature = "softmax-attention")]
use crate::softmax_attention::prelude::*;
use burn::module::{ModuleVisitor, Param};
use burn::prelude::*;
use burn::tensor::{Distribution, Gradients, einsum};
use burn_stack::modules::{CacheTensors, TensorZip};
#[cfg(feature = "mamba3")]
use burn_stack::modules::{LatentNetworkBuilder, LayersBuilder};
#[cfg(feature = "mamba3")]
use burn_stack::utils::ClassLatent;
use burn_stack::utils::test_helpers::{dtype_tol, max_abs_diff};
use burn_stack::utils::test_helpers::test_device;

const D_MODEL: usize = 16;
const VAL_TOL: f32 = 1e-4;
const GRAD_TOL: f32 = 1e-3;

/// Row lengths of the padded call: one full row, a short one, one with no
/// real token, and one a single token long.
const LENS: [usize; 4] = [7, 3, 0, 1];
/// Tokens of the unpadded call before it.
const PREFIX: usize = 4;

/// `[batch, padded]`, `true` past each row's length.
fn pad_mask(lens: &[usize], padded: usize, device: &Device) -> Tensor<2, Bool> {
    let batch = lens.len();
    let lens: Vec<i32> = lens.iter().map(|&l| l as i32).collect();
    let lens_bs = Tensor::<1, Int>::from_ints(lens.as_slice(), device)
        .reshape([batch, 1])
        .expand([batch, padded]);
    Tensor::<1, Int>::arange(0..padded as i64, device)
        .reshape([1, padded])
        .expand([batch, padded])
        .greater_equal(lens_bs)
}

/// A cache field as `[batch, everything else]`.
fn rows<const D: usize>(t: &Tensor<D>) -> Tensor<2> {
    let batch = t.dims()[0];
    let n = t.shape().num_elements() / batch;
    t.clone().reshape([batch, n])
}

fn assert_close<const D: usize>(got: Tensor<D>, want: Tensor<D>, tol: f32, what: &str) {
    let scale = 1.0 + want.clone().abs().max().into_scalar::<f32>();
    let diff = max_abs_diff(got, want);
    assert!(diff <= dtype_tol(tol) * scale, "{what}: differs by {diff} (scale {scale})");
}

/// The gradient of every float parameter of a module, or of every tensor of a
/// cache, in visiting order.
struct Collect<'a> {
    grads: &'a Gradients,
    out: Vec<Option<Tensor<1>>>,
}

impl Collect<'_> {
    fn push<const D: usize>(&mut self, leaf: &Tensor<D>) {
        let n = leaf.shape().num_elements();
        self.out.push(leaf.grad(self.grads).map(|g| g.reshape([n])));
    }
}

impl ModuleVisitor for Collect<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        self.push(&param.val());
    }
}

impl TensorZip for Collect<'_> {
    fn zip<const D: usize>(&mut self, a: Tensor<D>, _b: Tensor<D>) -> Tensor<D> {
        self.push(&a);
        a
    }
}

fn param_grads<M: Module>(module: &M, grads: &Gradients) -> Vec<Option<Tensor<1>>> {
    let mut collect = Collect {
        grads,
        out: Vec::new(),
    };
    module.visit(&mut collect);
    collect.out
}

/// The gradient of the input `x`, then of every tensor of `cache`, in the order
/// of its cache traversal.
fn input_and_cache_grads<C: CacheTensors>(x: &Tensor<3>, cache: &C, grads: &Gradients) -> Vec<Option<Tensor<1>>> {
    let mut collect = Collect {
        grads,
        out: Vec::new(),
    };
    collect.push(x);
    let _ = cache.clone().zip_tensors(cache.clone(), &mut collect);
    collect.out
}

/// `cache` with every autodiff tensor as a new leaf that keeps its gradient.
/// A tensor with no autodiff stays as it is.
fn cache_leaves<C: CacheTensors>(cache: C) -> C {
    struct Leaf;
    impl TensorZip for Leaf {
        fn zip<const D: usize>(&mut self, a: Tensor<D>, _b: Tensor<D>) -> Tensor<D> {
            match a.is_autodiff() {
                true => a.detach().require_grad(),
                false => a,
            }
        }
    }
    cache.clone().zip_tensors(cache, &mut Leaf)
}

/// Row `b` of `cache`, with the batch axis kept.
fn cache_row<C: CacheTensors>(cache: &C, b: usize) -> C {
    struct Row(usize);
    impl TensorZip for Row {
        fn zip<const D: usize>(&mut self, a: Tensor<D>, _b: Tensor<D>) -> Tensor<D> {
            a.narrow(0, self.0, 1)
        }
    }
    cache.clone().zip_tensors(cache.clone(), &mut Row(b))
}

/// Compare the gradients of the two runs, item by item. `what` names item `i`.
fn assert_grads_close(
    padded: Vec<Option<Tensor<1>>>,
    alone: Vec<Option<Tensor<1>>>,
    what: impl Fn(usize) -> String,
) {
    assert_eq!(padded.len(), alone.len());
    for (i, (p, a)) in padded.into_iter().zip(alone).enumerate() {
        let what = what(i);
        match (p, a) {
            (Some(p), Some(a)) => assert_close(p, a, GRAD_TOL, &format!("{what}'s gradient")),
            (None, None) => {}
            (p, a) => panic!(
                "{what}: gradient present padded {} / alone {}",
                p.is_some(),
                a.is_some()
            ),
        }
    }
}

/// Run a padded call (after an unpadded prefix one) and each row's own call.
/// Compare each row's outputs, cache fields (`fields`) and the gradients of a
/// loss over both. The gradients are those of the parameters, of the input and
/// of every tensor of the incoming cache.
///
/// `fields` gives the values to compare. The gradients of the incoming cache
/// come from its traversal ([`CacheTensors`]), so they need no list of fields.
fn check_each_row_alone<C: CacheTensors, M: Module>(
    module: &M,
    forward: impl Fn(Tensor<3>, Option<C>, Option<Tensor<2, Bool>>) -> (Tensor<3>, C),
    fields: impl Fn(&C) -> Vec<Tensor<2>>,
) {
    let device = test_device().autodiff();
    let batch = LENS.len();
    let padded = *LENS.iter().max().unwrap();
    let normal = Distribution::Normal(0.0, 1.0);
    let x0 = Tensor::<3>::random([batch, PREFIX, D_MODEL], normal, &device);
    let x = Tensor::<3>::random([batch, padded, D_MODEL], normal, &device).require_grad();

    // Both runs read these leaves. The two losses then share no graph step, so
    // each one can have its own backward.
    let cache0 = cache_leaves(forward(x0, None, None).1);
    let (y_bsd, cache) = forward(x.clone(), Some(cache0.clone()), Some(pad_mask(&LENS, padded, &device)));
    let fields_padded = fields(&cache);
    let weight_y_bsd = Tensor::<3>::random([1, padded, D_MODEL], normal, &device);
    // In the loss seeds, the subscript `i` is the flattened axis of a cache field.
    let weights_c: Vec<Tensor<2>> = fields_padded
        .iter()
        .map(|f| Tensor::random([1, f.dims()[1]], normal, &device))
        .collect();

    let mut loss_padded = Tensor::<1>::zeros([1], &device);
    let mut loss_alone = Tensor::<1>::zeros([1], &device);
    for (b, &len) in LENS.iter().enumerate() {
        let cache0_b = cache_row(&cache0, b);
        let cache_b = match len {
            0 => cache0_b,
            _ => {
                let (y_b_bsd, cache_b) =
                    forward(x.clone().narrow(0, b, 1).narrow(1, 0, len), Some(cache0_b), None);
                let y_own_bsd = y_bsd.clone().narrow(0, b, 1).narrow(1, 0, len);
                assert_close(y_own_bsd.clone(), y_b_bsd.clone(), VAL_TOL, &format!("row {b}'s outputs"));
                let weight_bsd = weight_y_bsd.clone().narrow(1, 0, len);
                loss_padded = loss_padded + einsum!("bsd,bsd->", y_own_bsd, &weight_bsd);
                loss_alone = loss_alone + einsum!("bsd,bsd->", y_b_bsd, weight_bsd);
                cache_b
            }
        };
        let fields_b = fields(&cache_b);
        assert_eq!(fields_padded.len(), fields_b.len());
        for (k, ((f, f_b_bi), w_bi)) in fields_padded.iter().zip(fields_b).zip(&weights_c).enumerate() {
            let f_own_bi = f.clone().narrow(0, b, 1);
            assert_close(f_own_bi.clone(), f_b_bi.clone(), VAL_TOL, &format!("row {b}'s cache field {k}"));
            assert_eq!(
                f_own_bi.is_autodiff(),
                f_b_bi.is_autodiff(),
                "row {b}'s cache field {k}: autodiff padded {} / alone {}",
                f_own_bi.is_autodiff(),
                f_b_bi.is_autodiff(),
            );
            if f_own_bi.is_autodiff() {
                loss_padded = loss_padded + einsum!("bi,bi->", f_own_bi, w_bi);
                loss_alone = loss_alone + einsum!("bi,bi->", f_b_bi, w_bi);
            }
        }
    }
    let grads_padded = loss_padded.backward();
    let grads_alone = loss_alone.backward();
    // A Mamba-3 angle needs no wrap here: the two runs read the same angle.
    assert_grads_close(
        input_and_cache_grads(&x, &cache0, &grads_padded),
        input_and_cache_grads(&x, &cache0, &grads_alone),
        |i| match i {
            0 => "the input".to_string(),
            _ => format!("incoming cache tensor {}", i - 1),
        },
    );
    assert_grads_close(
        param_grads(module, &grads_padded),
        param_grads(module, &grads_alone),
        |i| format!("parameter {i}"),
    );
}

#[cfg(feature = "mamba1")]
#[test]
fn padded_mamba1_is_each_row_alone() {
    let device = test_device().autodiff();
    let block = Mamba1Config::new(D_MODEL)
        .with_state_rank(8)
        .with_conv_kernel(4)
        .init(&device);
    check_each_row_alone(
        &block,
        |x, cache, pad| block.forward(x, cache, pad),
        |c: &Mamba1Cache| vec![rows(&c.conv_bik), rows(&c.ssm_bir)],
    );
}

#[cfg(feature = "mamba2")]
#[test]
fn padded_mamba2_is_each_row_alone() {
    let device = test_device().autodiff();
    let block = Mamba2Config::new(D_MODEL)
        .with_state_rank(8)
        .with_per_head_dim(8)
        .init(&device);
    for ssd_path in [SsdPath::Minimal, SsdPath::SerialRecalculated] {
        let scan_options = Mamba2ScanOptions::new(ssd_path).with_chunk_len(Some(4));
        check_each_row_alone(
            &block,
            |x, cache, pad| block.forward(x, cache, scan_options.clone(), pad),
            |c: &Mamba2Cache| vec![rows(&c.conv_bvk), rows(&c.ssm_bhpr)],
        );
    }
}

/// Every field of a softmax attention cache. The four tensors of the plain
/// state carry no gradient, so the two runs agree on no gradient for them.
#[cfg(feature = "softmax-attention")]
fn softmax_attention_fields(c: &SoftmaxAttentionCache) -> Vec<Tensor<2>> {
    vec![
        rows(&c.k_bhcd),
        rows(&c.v_bhcd),
        rows(&c.kv_count_b),
        rows(&c.rope_blw2),
        rows(&c.inv_freq_bi),
        rows(&c.start_b),
    ]
}

/// A padded call of `forward` gives exactly 0 at each padded output, and
/// exactly 0 in the gradient of each padded input.
#[cfg(feature = "softmax-attention")]
fn check_padded_positions_are_zero(
    forward: impl Fn(Tensor<3>, Option<Tensor<2, Bool>>) -> Tensor<3>,
) {
    let device = test_device().autodiff();
    let batch = LENS.len();
    let padded = *LENS.iter().max().unwrap();
    let normal = Distribution::Normal(0.0, 1.0);
    let x = Tensor::<3>::random([batch, padded, D_MODEL], normal, &device).require_grad();
    let pad = pad_mask(&LENS, padded, &device);
    let y_bsd = forward(x.clone(), Some(pad.clone()));
    let grads = einsum!("bsd,bsd->", &y_bsd, Tensor::<3>::random([batch, padded, D_MODEL], normal, &device)).backward();
    let grad_x = Tensor::from_inner(x.grad(&grads).expect("the input has a gradient"));
    let pad_bsd = pad.unsqueeze_dim::<3>(2).expand([batch, padded, D_MODEL]);
    let at_padding = |t: Tensor<3>| t.mask_fill(pad_bsd.clone().bool_not(), 0.0).abs().max().into_scalar::<f32>();
    assert_eq!(at_padding(y_bsd), 0.0, "the padded outputs");
    assert_eq!(at_padding(grad_x), 0.0, "the gradients of the padded inputs");
}

/// Softmax attention, in three settings. Each one has 2 heads and 8 rows of
/// the rotary table:
///
/// - the causal block with no sliding window and an attention capacity of 16,
/// - the causal block with a sliding window of 4 and an attention capacity of
///   4,
/// - `SoftmaxAttention` with an attention capacity of 16.
#[cfg(feature = "softmax-attention")]
#[test]
fn padded_softmax_attention_is_each_row_alone() {
    let device = test_device().autodiff();
    let settings = |capacity| SoftmaxAttentionSettings::new(D_MODEL, 2, 8, capacity);
    let options = SoftmaxAttentionOptions::default;
    for sliding_window in [None, Some(4)] {
        let capacity = sliding_window.unwrap_or(16);
        let block = CausalSoftmaxAttentionConfig::new(settings(capacity))
            .with_sliding_window(sliding_window)
            .init(&device);
        check_each_row_alone(
            &block,
            |x, cache, pad| block.forward(x, cache, options(), pad),
            softmax_attention_fields,
        );
        check_padded_positions_are_zero(|x, pad| block.forward(x, None, options(), pad).0);
    }
    let block = SoftmaxAttentionConfig::new(settings(16)).init(&device);
    check_each_row_alone(
        &block,
        |x, cache, pad| block.forward(x, cache, options(), pad),
        softmax_attention_fields,
    );
    check_padded_positions_are_zero(|x, pad| block.forward(x, None, options(), pad).0);
}

/// Every field of a Mamba-3 cache, from either pathway.
#[cfg(feature = "mamba3")]
macro_rules! mamba3_fields {
    ($c:expr) => {{
        let c = $c;
        let mut out = vec![rows(&c.ssm_bhpr)];
        let frame = &c.frame;
        if let Some(fifo) = &frame.tap_fifo {
            out.push(rows(&fifo.b_bumhr));
            out.push(rows(&fifo.x_buhp));
        }
        // On the circle: `θ` and `θ ± 2π` are the same rotation, and two
        // runs can put an angle near `±π` on the two sides of the wrap.
        if let Some(t) = &frame.rotation.angles_bha {
            out.push(rows(&Tensor::cat(vec![t.clone().cos(), t.clone().sin()], 2)));
        }
        if let Some(t) = &frame.rotation.quats_bhk4 {
            out.push(rows(t));
        }
        out.extend(frame.log_precision_bh.as_ref().map(rows));
        out.extend(frame.tropical_bh.as_ref().map(rows));
        out
    }};
}

#[cfg(feature = "mamba3")]
fn mamba3(
    rotation: RotationConfig,
    tap_pattern: TapPattern,
    micro_steps: usize,
    mimo_rank: usize,
    gain: Gain,
    tropical: Tropical,
) -> Mamba3Config {
    Mamba3Config::new(D_MODEL)
        .with_state_rank(16)
        .with_per_head_dim(8)
        .with_rotation(rotation)
        .with_tap_pattern(tap_pattern)
        .with_micro_steps(micro_steps)
        .with_mimo_rank(mimo_rank)
        .with_gain(gain)
        .with_tropical(tropical)
}

/// Both pathways over a spread of the block's dials:
///
/// - every tap pattern family (none, lag 1, lag `u`, two taps, a lag-1 tap that
///   closes at token boundaries),
/// - every rotation kind (plus a mixed layout), `u > 1`, MIMO, and both positive systems,
/// - chunks short enough that the real tokens span several.
#[cfg(feature = "mamba3")]
#[test]
fn padded_mamba3_is_each_row_alone() {
    use {Gain as G, RotationConfig as RC, TapPattern as T, Tropical as Tr};
    let device = test_device().autodiff();
    let configs = [
        mamba3(RC::complex(), T::HorizontalCarryOver, 1, 1, G::Projected, Tr::None),
        mamba3(RC::quaternion(), T::Vertical, 3, 2, G::Kalman, Tr::MaxPlus),
        mamba3(RC::rotor(), T::VerticalPlusHorizontalCarryOver, 2, 1, G::KalmanProjectedNoise, Tr::None),
        mamba3(RC::real(), T::None, 2, 2, G::Projected, Tr::MaxPlus),
        mamba3(RC::blocks([1, 1, 2, -1]), T::HorizontalInToken, 3, 1, G::Kalman, Tr::None),
    ];
    let all_scan_options = [
        Mamba3ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(6)),
        Mamba3ScanOptions::new(SsdPath::Serial).with_chunk_len(Some(6)),
        Mamba3ScanOptions::new(SsdPath::SerialRecalculated).with_chunk_len(Some(6)),
    ];
    for (i, config) in configs.iter().enumerate() {
        let block = config.init(&device);
        let scan_options = all_scan_options[i % all_scan_options.len()].clone();
        check_each_row_alone(
            &block,
            |x, cache, pad| block.forward_double_ssd(x, cache, &scan_options, pad),
            |c: &Mamba3Cache| mamba3_fields!(c),
        );
        check_each_row_alone(
            &block,
            |x, cache, pad| block.forward_single_ssd(x, cache, &scan_options, pad),
            |c: &Mamba3Cache| mamba3_fields!(c),
        );
    }
}

/// Makes each rotation tensor of `cache` a new leaf that takes gradients.
/// Returns those leaves in the order of [`rotation_rows`].
#[cfg(feature = "mamba3")]
fn rotation_leaves(cache: &mut Mamba3Cache) -> Vec<Tensor<2>> {
    fn leaf<const D: usize>(t: &mut Tensor<D>) -> Tensor<2> {
        let leaf = rows(t).detach().require_grad();
        *t = leaf.clone().reshape(t.dims());
        leaf
    }
    let rotation = &mut cache.frame.rotation;
    let quats = rotation.quats_bhk4.as_mut().map(leaf);
    let angles = rotation.angles_bha.as_mut().map(leaf);
    quats.into_iter().chain(angles).collect()
}

/// Each rotation tensor of a cache, `[batch, everything else]`: the
/// quaternions, then the angles. An angle stays an angle, so a turn of `2π` is
/// a difference.
#[cfg(feature = "mamba3")]
fn rotation_rows(cache: &Mamba3Cache) -> Vec<Tensor<2>> {
    let rotation = &cache.frame.rotation;
    let quats = rotation.quats_bhk4.as_ref().map(rows);
    let angles = rotation.angles_bha.as_ref().map(rows);
    quats.into_iter().chain(angles).collect()
}

/// A row is empty when its last segment has no real token. The call returns
/// the start rotation of that row untouched, in value and in gradient. The
/// start rotation is that of the origin for a row with a reset, else that of
/// the incoming cache.
///
/// Row 1 of each call is empty, and row 0 is full:
///
/// - padded: row 1 holds only padding, with no reset,
/// - packed: row 1 has real tokens in its first chunk. It has a reset at its
///   second chunk, which holds only padding.
///
/// The loss is `sum(w · rotation)` over row 1, so the gradient of its start
/// rotation is `w`.
///
/// The layouts are each pure kind that turns, and two mixed layouts. A mixed
/// layout holds the quaternions and the angles together, and the test checks
/// each of the two tensors.
#[cfg(feature = "mamba3")]
#[test]
fn empty_row_returns_its_start_rotation() {
    const CHUNK: usize = 2;
    const TOKENS: usize = 2 * CHUNK;
    const MICRO_STEPS: usize = 2;
    let device = test_device().autodiff();
    let normal = Distribution::Normal(0.0, 1.0);
    // `Minimal` takes no resets.
    let scan_options = Mamba3ScanOptions::new(SsdPath::Serial).with_chunk_len(Some(CHUNK * MICRO_STEPS));
    // Each layout, and the names of the rotation tensors that its cache holds.
    let layouts: [(RotationConfig, &[&str]); 5] = [
        (RotationConfig::complex(), &["angles"]),
        (RotationConfig::quaternion(), &["quaternions"]),
        (RotationConfig::rotor(), &["quaternions"]),
        (RotationConfig::blocks([1, 1, 2, -1]), &["quaternions", "angles"]),
        (RotationConfig::blocks([0, 1, -1, 0]), &["quaternions", "angles"]),
    ];
    for (rotation, names) in layouts {
        // Single-SSD delegates to double-SSD for a pattern with no tap.
        let block =
            mamba3(rotation, TapPattern::Vertical, MICRO_STEPS, 1, Gain::Projected, Tropical::None).init(&device);
        for (pathway, packed) in [
            (Pathway::DoubleSsd, false),
            (Pathway::DoubleSsd, true),
            (Pathway::SingleSsd, false),
            (Pathway::SingleSsd, true),
        ] {
            let what = format!("{rotation:?}, {pathway:?}, packed {packed}");
            let forward = match pathway {
                Pathway::DoubleSsd => Mamba3::forward_double_ssd_packed,
                Pathway::SingleSsd => Mamba3::forward_single_ssd_packed,
            };
            let warm_cache = || {
                let x0 = Tensor::<3>::random([2, PREFIX, D_MODEL], normal, &device);
                forward(&block, x0, None, None, &scan_options, None, None).1
            };
            let (mut incoming, mut origin) = (warm_cache(), warm_cache());
            let (incoming_leaves, origin_leaves) = (rotation_leaves(&mut incoming), rotation_leaves(&mut origin));

            let x = Tensor::<3>::random([2, TOKENS, D_MODEL], normal, &device);
            let (start_leaves, cache) = if packed {
                let pad = pad_mask(&[TOKENS, CHUNK], TOKENS, &device);
                // The first padded token of row 1 is the reset.
                let reset = Tensor::<1, Int>::arange(0..(2 * TOKENS) as i64, &device)
                    .equal_elem((TOKENS + CHUNK) as i64)
                    .reshape([2, TOKENS]);
                let (_, cache) =
                    forward(&block, x, Some(incoming), Some(origin), &scan_options, Some(pad), Some(reset));
                (&origin_leaves, cache)
            } else {
                let pad = pad_mask(&[TOKENS, 0], TOKENS, &device);
                let (_, cache) = forward(&block, x, Some(incoming), None, &scan_options, Some(pad), None);
                (&incoming_leaves, cache)
            };

            let got: Vec<Tensor<2>> = rotation_rows(&cache).into_iter().map(|t| t.narrow(0, 1, 1)).collect();
            assert_eq!(got.len(), names.len(), "{what}: the rotation tensors of the returned cache");
            assert_eq!(start_leaves.len(), names.len(), "{what}: the rotation tensors of the start cache");
            let weights: Vec<Tensor<2>> = got.iter().map(|t| Tensor::random(t.dims(), normal, &device)).collect();
            // The subscript `i` is the flattened axis of a rotation tensor (see `rotation_rows`).
            let loss = got.iter().zip(&weights).fold(Tensor::<1>::zeros([1], &device), |loss, (t_bi, w_bi)| {
                loss + einsum!("bi,bi->", t_bi, w_bi)
            });
            let grads = loss.backward();
            for (i, (got, w)) in got.into_iter().zip(weights).enumerate() {
                let what = format!("{what}, {}", names[i]);
                let start_leaf = &start_leaves[i];
                let start_grad =
                    Tensor::from_inner(start_leaf.grad(&grads).expect("the start rotation has a gradient"));
                assert_close(
                    start_grad.narrow(0, 1, 1),
                    w,
                    GRAD_TOL,
                    &format!("{what}: the gradient of the start rotation"),
                );
                if packed && let Some(grad) = incoming_leaves[i].grad(&grads) {
                    let largest = grad.abs().max().into_scalar::<f32>();
                    assert!(largest <= dtype_tol(GRAD_TOL), "{what}: the incoming rotation has a gradient of {largest}");
                }
                let diff = max_abs_diff(got, start_leaf.clone().narrow(0, 1, 1));
                assert_eq!(diff, 0.0, "{what}: the rotation of the empty row moves");
            }
        }
    }
}

/// The test runs a network whose stack closes every sequence with an `End`
/// latent. A real block in it runs on each row's positions, gathered into
/// that row's order. The block sees the `End` right after the row's own last
/// token. Its tap reads that token, not the padding that the batch-wide `End`
/// follows.
#[cfg(feature = "mamba3")]
#[test]
fn padded_mamba3_network_closes_each_row_at_its_own_end() {
    let device = test_device().autodiff();
    let block = mamba3(
        RotationConfig::quaternion(),
        TapPattern::Vertical,
        2,
        1,
        Gain::Kalman,
        Tropical::MaxPlus,
    );
    let net = LatentNetworkBuilder {
        input_size: D_MODEL,
        layers: LayersBuilder {
            class_latents: vec![ClassLatent::Start, ClassLatent::End],
            ..LayersBuilder::new(2, block)
        },
        output_size: 3,
        final_norm: true,
        class_tokens: Vec::new(),
    }
    .init(&device);
    let scan_options = Mamba3ScanOptions::new(SsdPath::SerialRecalculated).with_chunk_len(Some(4));

    let lens = [6, 2, 4];
    let batch = lens.len();
    let padded = 6;
    let x = Tensor::<3>::random([batch, padded, D_MODEL], Distribution::Normal(0.0, 1.0), &device);
    let (y, caches) = net.forward(
        x.clone(),
        None,
        scan_options.clone(),
        None,
        Some(pad_mask(&lens, padded, &device)),
    );
    // Positions: `Start`, the tokens, then `End`. Batch-wide, `End` comes
    // after the padding.
    assert_eq!(y.dims()[1], padded + 2);
    for (b, &len) in lens.iter().enumerate() {
        let (y_b, caches_b) =
            net.forward(x.clone().narrow(0, b, 1).narrow(1, 0, len), None, scan_options.clone(), None, None);
        let y_own = Tensor::cat(
            vec![
                y.clone().narrow(0, b, 1).narrow(1, 0, 1 + len),
                y.clone().narrow(0, b, 1).narrow(1, padded + 1, 1),
            ],
            1,
        );
        assert_close(y_own, y_b, VAL_TOL, &format!("row {b}'s positions"));
        for (l, (c, c_b)) in caches.iter().zip(&caches_b).enumerate() {
            for (k, (f, f_b)) in mamba3_fields!(c).into_iter().zip(mamba3_fields!(c_b)).enumerate() {
                let what = format!("row {b}, layer {l}, cache field {k}");
                assert_close(f.narrow(0, b, 1), f_b, VAL_TOL, &what);
            }
        }
    }
}
