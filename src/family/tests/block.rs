//! Tests of what only the enum [`MambaBlock`] can break:
//!
//! - the derives, the records and the path segment of a variant,
//! - exact outputs, and the class markers through the enum,
//! - the fresh cache of Mamba-3,
//! - an H-Net with stages of one family and a main stack of another,
//! - the mismatch panics and the rule of two Mamba families in one stack.
//!
//! `block_contract.rs` runs the block contracts on the enum.

// With one family enabled, the enum has one variant, and each `let .. else`
// here is irrefutable.
#![allow(irrefutable_let_patterns)]

use super::D_MODEL;
#[cfg(feature = "mamba1")]
use super::m1;
#[cfg(feature = "mamba2")]
use super::m2;
#[cfg(all(feature = "mamba2", feature = "mamba3", feature = "optim"))]
use super::m2_of_width;
#[cfg(feature = "mamba3")]
use super::m3;
use crate::prelude::*;
use burn::module::{ModuleMapper, ModuleVisitor, Param};
use burn::prelude::*;
use burn::tensor::Distribution;
#[cfg(all(feature = "mamba2", feature = "mamba3", feature = "optim"))]
use burn::tensor::einsum;
use burn_stack::modules::TensorZip;
use burn_stack::utils::ClassCursors;
use burn_stack::utils::test_helpers::{dtype_tol, max_abs_diff, max_rel_diff, test_device};
#[cfg(all(feature = "mamba2", feature = "mamba3"))]
use std::panic::{AssertUnwindSafe, catch_unwind};

const TOL: f32 = 1e-4;

/// Each enabled family: its tag, its block config and its scan options.
fn families() -> Vec<(&'static str, MambaBlockConfig, MambaScanOptions)> {
    vec![
        #[cfg(feature = "mamba1")]
        ("Mamba1", MambaBlockConfig::Mamba1(m1()), MambaScanOptions::Mamba1),
        #[cfg(feature = "mamba2")]
        ("Mamba2", MambaBlockConfig::Mamba2(m2()), MambaScanOptions::mamba2_default()),
        #[cfg(feature = "mamba3")]
        ("Mamba3", MambaBlockConfig::Mamba3(m3()), MambaScanOptions::mamba3_default()),
    ]
}

fn latent_shape(n_real: usize) -> LatentShape {
    LatentShape::new(3, 5, NetworkShape::new(n_real))
}

fn input(batch: usize, seq: usize, device: &Device) -> Tensor<3> {
    Tensor::random([batch, seq, 3], Distribution::Normal(0.0, 1.0), device)
}

/// The path and the shape of each parameter.
#[derive(Default)]
struct ParamShapes {
    path: Vec<String>,
    shapes: Vec<(String, Vec<usize>)>,
}

impl ModuleVisitor for ParamShapes {
    fn enter_module(&mut self, name: &str, _container_type: &str) {
        self.path.push(name.to_string());
    }
    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.path.pop();
    }
    fn visit_float<const N: usize>(&mut self, param: &Param<Tensor<N>>) {
        self.shapes.push((self.path.join("."), param.val().shape().dims::<N>().to_vec()));
    }
}

/// The path and the shape of each float parameter of `module`, in the order
/// of the visit.
pub(super) fn param_shapes(module: &impl Module) -> Vec<(String, Vec<usize>)> {
    let mut visitor = ParamShapes::default();
    module.visit(&mut visitor);
    visitor.shapes
}

struct Jitter;

impl ModuleMapper for Jitter {
    fn map_float<const N: usize>(&mut self, param: Param<Tensor<N>>) -> Param<Tensor<N>> {
        param.map(|t| {
            let noise = Tensor::random(t.shape(), Distribution::Normal(0.0, 0.05), &t.device());
            t + noise
        })
    }
}

/// The largest relative difference over each tensor pair of two caches.
pub(super) fn cache_diff<C: CacheTensors>(a: C, b: C) -> f32 {
    struct MaxDiff(f32);
    impl TensorZip for MaxDiff {
        fn zip<const N: usize>(&mut self, a: Tensor<N>, b: Tensor<N>) -> Tensor<N> {
            self.0 = self.0.max(max_rel_diff(a.clone(), b));
            a
        }
    }
    let mut z = MaxDiff(0.0);
    a.zip_tensors(b, &mut z);
    z.0
}

// ---------------------------------------------------------------------------
// The derives
// ---------------------------------------------------------------------------

/// The `Module` surface of a network over the enum, for each family.
#[test]
fn module_surface() {
    let device = test_device();
    for (tag, block, scan_options) in families() {
        let net: MambaLatentNet = latent_shape(2).init(block, &device);
        assert!(net.num_params() > 0, "{tag}");
        assert!(!format!("{net}").is_empty(), "{tag}: Display");
        assert!(!format!("{net:?}").is_empty(), "{tag}: Debug");
        assert!(!net.devices().is_empty(), "{tag}: devices");
        let moved = net.clone().fork(&device).to_device(&device).no_grad();
        let x = input(2, 6, &device);
        let (a, _) = net.forward(x.clone(), None, scan_options.clone(), None, None);
        let (b, _) = moved.forward(x.clone(), None, scan_options.clone(), None, None);
        assert_eq!(max_abs_diff(a.clone(), b), 0.0, "{tag}: clone, fork, to_device");
        let jittered = net.clone().map(&mut Jitter);
        let (c, _) = jittered.forward(x, None, scan_options, None, None);
        assert!(max_abs_diff(a, c) > 0.0, "{tag}: a mapper reaches the block");
    }
}

/// A variant adds one path segment, and nothing else. A family-typed network
/// has the same parameters.
fn assert_only_the_variant_segment_differs<C: BlockConfig>(
    family: C,
    tagged: MambaBlockConfig,
    variant: &str,
) {
    let device = test_device();
    let shape = latent_shape(2);
    let tagged_shapes = param_shapes(&shape.init(tagged, &device));
    let family_shapes = param_shapes(&shape.init(family, &device));
    assert_eq!(tagged_shapes.len(), family_shapes.len(), "{variant}");
    let segment = format!(".{variant}");
    for ((tagged_path, tagged_dims), (family_path, family_dims)) in tagged_shapes.iter().zip(&family_shapes) {
        assert_eq!(&tagged_path.replace(&segment, ""), family_path);
        assert_eq!(tagged_dims, family_dims, "{tagged_path}");
    }
    let under_block = format!("block.{variant}.");
    assert!(tagged_shapes.iter().any(|(path, _)| path.contains(&under_block)), "{tagged_shapes:?}");
}

#[test]
fn param_paths_add_only_the_variant() {
    #[cfg(feature = "mamba1")]
    assert_only_the_variant_segment_differs(m1(), MambaBlockConfig::Mamba1(m1()), "Mamba1");
    #[cfg(feature = "mamba2")]
    assert_only_the_variant_segment_differs(m2(), MambaBlockConfig::Mamba2(m2()), "Mamba2");
    #[cfg(feature = "mamba3")]
    assert_only_the_variant_segment_differs(m3(), MambaBlockConfig::Mamba3(m3()), "Mamba3");
}

/// A record of one family does not load into a block of another.
#[test]
#[cfg(all(feature = "mamba2", feature = "mamba3"))]
fn record_of_another_family_panics() {
    let device = test_device();
    let shape = latent_shape(1);
    let a: MambaLatentNet = shape.init(MambaBlockConfig::Mamba2(m2()), &device);
    let b: MambaLatentNet = shape.init(MambaBlockConfig::Mamba3(m3()), &device);
    let record = a.into_record();
    let result = catch_unwind(AssertUnwindSafe(move || b.load_record(record)));
    assert!(result.is_err(), "a record of another family must not load");
}

// ---------------------------------------------------------------------------
// The enum changes no math
// ---------------------------------------------------------------------------

/// The enum and the family block give the same bytes.
#[test]
fn block_output_is_exact() {
    let device = test_device();
    let x = Tensor::<3>::random([2, 6, D_MODEL], Distribution::Normal(0.0, 1.0), &device);
    #[cfg(feature = "mamba1")]
    {
        let block = BlockConfig::init_block(&m1(), &device);
        let tagged = MambaBlock::Mamba1(block.clone());
        let (want, _) = block.block_forward(x.clone(), block.fresh_cache(2, &device), (), None);
        let (got, _) = tagged.block_forward(x.clone(), tagged.fresh_cache(2, &device), MambaScanOptions::Mamba1, None);
        assert_eq!(max_abs_diff(want, got), 0.0);
    }
    #[cfg(feature = "mamba2")]
    {
        let block = BlockConfig::init_block(&m2(), &device);
        let tagged = MambaBlock::Mamba2(block.clone());
        let (want, _) =
            block.block_forward(x.clone(), block.fresh_cache(2, &device), Mamba2ScanOptions::default(), None);
        let (got, _) =
            tagged.block_forward(x.clone(), tagged.fresh_cache(2, &device), MambaScanOptions::mamba2_default(), None);
        assert_eq!(max_abs_diff(want, got), 0.0);
    }
    #[cfg(feature = "mamba3")]
    {
        let block = BlockConfig::init_block(&m3(), &device);
        let tagged = MambaBlock::Mamba3(block.clone());
        let (want, _) =
            block.block_forward(x.clone(), block.fresh_cache(2, &device), Mamba3ScanOptions::default(), None);
        let (got, _) = tagged.block_forward(x, tagged.fresh_cache(2, &device), MambaScanOptions::mamba3_default(), None);
        assert_eq!(max_abs_diff(want, got), 0.0);
    }
}

/// A network over the enum, with the weights of a family-typed network, gives
/// the same bytes and the same gradients.
#[test]
#[cfg(feature = "mamba3")]
fn network_output_and_gradients_are_exact() {
    let device = test_device().autodiff();
    let shape = latent_shape(2);
    let family_net = shape.init(m3(), &device);
    let mut tagged_net: MambaLatentNet = shape.init(MambaBlockConfig::Mamba3(m3()), &device);
    tagged_net.in_proj = family_net.in_proj.clone();
    tagged_net.out_proj = family_net.out_proj.clone();
    for (tagged, family) in tagged_net.layers.real_layers.iter_mut().zip(&family_net.layers.real_layers) {
        tagged.norm = family.norm.clone();
        tagged.block = MambaBlock::Mamba3(family.block.clone());
    }
    let x = input(2, 6, &device);
    let (want, _) = family_net.forward(x.clone(), None, Mamba3ScanOptions::default(), None, None);
    let (got, _) = tagged_net.forward(x, None, MambaScanOptions::mamba3_default(), None, None);
    assert_eq!(max_abs_diff(want.clone(), got.clone()), 0.0, "values");
    let grads_want = want.sum().backward();
    let grads_got = got.sum().backward();
    // The parameters are the same tensors, in two graphs.
    let MambaBlock::Mamba3(block) = &tagged_net.layers.real_layers[0].block else { unreachable!() };
    let want = family_net.layers.real_layers[0].block.in_proj.weight.val().grad(&grads_want).unwrap();
    let got = block.in_proj.weight.val().grad(&grads_got).unwrap();
    assert_eq!(max_abs_diff(want, got), 0.0, "gradients");
}

// ---------------------------------------------------------------------------
// The caches
// ---------------------------------------------------------------------------

/// The fresh cache of a Mamba-3 block in the enum has the tag of the Mamba-3
/// family.
#[test]
#[cfg(feature = "mamba3")]
fn the_fresh_cache_of_mamba3_has_the_mamba3_tag() {
    let device = test_device();
    let block = MambaBlock::Mamba3(BlockConfig::init_block(&m3(), &device));
    let zero = block.fresh_cache(3, &device);
    assert!(
        matches!(zero, MambaCache::Mamba3(_)),
        "the fresh cache of Mamba-3 must have the Mamba-3 tag",
    );
}

// ---------------------------------------------------------------------------
// The class markers
// ---------------------------------------------------------------------------

/// The enum runs a class latent of the stack and a class token of the network.
/// A `prime` emits both, and each `step` after it gives what `forward` gives,
/// in the outputs and in the final caches.
#[test]
fn prime_and_class_tokens_through_the_enum() {
    let device = test_device();
    for (tag, block, scan_options) in families() {
        let shape = LatentShape::new(3, 5, NetworkShape::new(2).with_class_latents(vec![ClassLatent::Start]))
            .with_class_tokens(vec![ClassToken::Start]);
        let net: MambaLatentNet = shape.init(block, &device);
        let (batch, seq) = (2, 3);
        let x = input(batch, seq, &device);

        // The stack latent is below the class token of the network, so the
        // positions are `S N u0 u1 u2`.
        let (whole, caches_forward) = net.forward(x.clone(), None, scan_options, None, None);
        assert_eq!(whole.dims(), [batch, seq + 2, 5], "{tag}");
        let at = |p: usize| whole.clone().narrow(1, p, 1).squeeze_dim::<2>(1);

        let mut class = ClassCursors::new(seq);
        let (primed, mut caches) = net.prime(batch, None, Some(&mut class));
        let d = max_rel_diff(primed.expect("the prime must emit the two markers"), at(1));
        assert!(d < dtype_tol(TOL), "{tag}: the prime differs by {d}");
        assert_eq!((class.network, class.stack), (1, 2), "{tag}");
        for t in 0..seq {
            let xt = x.clone().narrow(1, t, 1).squeeze_dim::<2>(1);
            let (y, c) = net.step(xt, caches, Some(&mut class));
            caches = Some(c);
            let d = max_rel_diff(y, at(t + 2));
            assert!(d < dtype_tol(TOL), "{tag}: step {t} differs by {d}");
        }
        let d = cache_diff(caches_forward, caches.unwrap());
        assert!(d < dtype_tol(TOL), "{tag}: the final caches differ by {d}");
    }
}

// ---------------------------------------------------------------------------
// The H-Net
// ---------------------------------------------------------------------------

/// One network type holds stages of one family and a main stack of another.
#[test]
#[cfg(all(feature = "mamba2", feature = "mamba3", feature = "optim"))]
fn hnet_mixes_stage_and_main_family() {
    use burn::optim::{AdamWConfig, GradientsParams};
    use burn_stack::modules::hnet::{HNetShape, HNetStageShape, HNetVocabShape, StepMode};
    use burn_stack::optim::FallbackConfig;

    const VOCAB: usize = 11;
    let device = test_device().autodiff();
    let wide = MambaBlockConfig::Mamba3(m3());
    let narrow = MambaBlockConfig::Mamba2(m2_of_width(8));
    let stack = || NetworkShape::new(2);
    let shape = HNetShape::new(vec![HNetStageShape::with_stacks(stack(), stack())], stack());
    let config = MambaHNetVocabNetConfig::new(
        HNetVocabShape::new(shape, VOCAB).with_missing_lm_head(true),
        vec![narrow],
        wide,
    );
    let net: MambaHNetVocabNet = config.init(&device);

    let pairs: Vec<i64> = (0..16i64).flat_map(|i| [(i * 7 + 3) % VOCAB as i64, i % 2]).collect();
    let x = Tensor::<1, Int>::from_ints(pairs.as_slice(), &device).reshape([2, 8, 2]);
    let scan_options = (MambaScanOptions::mamba2_default(), MambaScanOptions::mamba3_default());
    let (whole, _, routing) = net.forward(x.clone(), None, scan_options, None);

    let mut caches = None;
    for t in 0..8 {
        let (y, c, _) = net.step(x.clone().narrow(1, t, 1).squeeze_dim(1), caches, StepMode::Masked);
        caches = Some(c);
        let d = max_rel_diff(y, whole.clone().narrow(1, t, 1).squeeze_dim(1));
        assert!(d < dtype_tol(TOL), "position {t} differs by {d}");
    }

    let plan = config.muon_plan();
    let report = plan.describe(&net);
    assert!(report.contains("muon["), "{report}");
    let mut optim = plan.build(&FallbackConfig::AdamW(AdamWConfig::new()), &muon_config(0.0));
    let loss = whole.sum() + routing[0].ratio_loss(3.0).sum();
    let grads = GradientsParams::from_grads(loss.backward(), &net);
    let _net = optim.step(1e-3, net, grads);
}

/// In `End` mode with `Cosine` or `Predictor` routers, `forward` matches
/// `step` unrolled across both step modes, and `forward_opened` matches
/// `prime` followed by `step`.
#[test]
#[cfg(all(feature = "mamba2", feature = "mamba3", feature = "optim"))]
fn hnet_end_mode_matches_step_for_cosine_and_predictor() {
    use burn::optim::{AdamWConfig, GradientsParams};
    use burn_stack::modules::hnet::{
        HNetShape, HNetStageShape, HNetVocabShape, Router, RouterKind, RoutingMode, StepMode,
    };
    use burn_stack::optim::FallbackConfig;

    const VOCAB: usize = 11;
    const BATCH: usize = 2;
    const SEQ: usize = 8;
    let device = test_device().autodiff();
    device.seed(42);
    let scan_options = (MambaScanOptions::mamba2_default(), MambaScanOptions::mamba3_default());
    let pairs: Vec<i64> = (0..(BATCH * SEQ) as i64).flat_map(|i| [(i * 7 + 3) % VOCAB as i64, i % 2]).collect();
    let x = Tensor::<1, Int>::from_ints(pairs.as_slice(), &device).reshape([BATCH, SEQ, 2]);

    for (tag, router_kind) in [("Cosine", RouterKind::Cosine), ("Predictor", RouterKind::Predictor)] {
        let wide = MambaBlockConfig::Mamba3(m3());
        let narrow = MambaBlockConfig::Mamba2(m2_of_width(8));
        let stack = || NetworkShape::new(2);
        let stage_shape = HNetStageShape::with_stacks(stack(), stack())
            .with_routing_mode(RoutingMode::End)
            .with_router_kind(router_kind)
            .with_learnable_init_smooth(true);
        let hnet_shape = HNetShape::new(vec![stage_shape], stack());
        let config = MambaHNetVocabNetConfig::new(
            HNetVocabShape::new(hnet_shape, VOCAB)
                .with_missing_lm_head(true)
                .with_n_start_embeddings(2)
                .with_force_end_on_start(true),
            vec![narrow],
            wide,
        );
        let mut net: MambaHNetVocabNet = config.init(&device);
        // Draw non-zero predictor and initial-smooth weights so both kept and
        // non-kept positions run through the inner Mamba-3 main stack.
        if let Router::Predictor(pred) = &mut net.hnet.stages[0].router {
            pred.proj.weight = pred.proj.weight.clone().map(|w| {
                Tensor::random(w.shape(), Distribution::Normal(0.0, 0.8), &w.device())
                    .set_require_grad(w.is_require_grad())
            });
            pred.proj.bias = pred.proj.bias.clone().map(|b| {
                b.map(|t| Tensor::full(t.shape(), 0.15, &t.device()).set_require_grad(t.is_require_grad()))
            });
        }
        if let Some(init_smooth) = &mut net.hnet.stages[0].init_smooth {
            *init_smooth = init_smooth.clone().map(|v| {
                Tensor::random(v.shape(), Distribution::Normal(0.0, 0.2), &v.device())
                    .set_require_grad(v.is_require_grad())
            });
        }

        let (whole, caches_fwd, routing) = net.forward(x.clone(), None, scan_options.clone(), None);
        let fwd_kept: Vec<i64> = routing[0].kept_bs.clone().int().into_data().try_into_vec_as().unwrap();
        assert!(
            fwd_kept.iter().any(|&v| v != 0) && fwd_kept.iter().any(|&v| v == 0),
            "{tag}: test must exercise both kept and non-kept positions",
        );

        for mode in [StepMode::Masked, StepMode::Gathered] {
            let mut caches = None;
            let mut step_kept = vec![0i64; BATCH * SEQ];
            for t in 0..SEQ {
                let (y, c, r) = net.step(x.clone().narrow(1, t, 1).squeeze_dim(1), caches, mode);
                caches = Some(c);
                let d = max_rel_diff(y, whole.clone().narrow(1, t, 1).squeeze_dim(1));
                assert!(d < dtype_tol(TOL), "{tag}/{mode:?}: position {t} differs by {d}");
                let k_b: Vec<i64> = r[0].kept_bs.clone().int().into_data().try_into_vec_as().unwrap();
                for b in 0..BATCH {
                    step_kept[b * SEQ + t] = k_b[b];
                }
            }
            assert_eq!(step_kept, fwd_kept, "{tag}/{mode:?}: kept_bs mismatch");
            let cd = cache_diff(caches_fwd.clone(), caches.unwrap());
            assert!(cd < dtype_tol(TOL), "{tag}/{mode:?}: final caches differ by {cd}");
        }

        // `forward_opened` matches `prime` followed by `step` under `force_end_on_start`.
        let (opened, caches_opened, _) = net.forward_opened(x.clone(), scan_options.clone(), None);
        let n_start = net.n_start();
        let (primed, mut caches) = net.prime(BATCH, StepMode::Masked).expect("start embeddings exist");
        let pd = max_rel_diff(primed, opened.clone().narrow(1, n_start - 1, 1).squeeze_dim(1));
        assert!(pd < dtype_tol(TOL), "{tag}: prime differs by {pd}");
        for t in 0..SEQ {
            let (y, c, _) = net.step(x.clone().narrow(1, t, 1).squeeze_dim(1), Some(caches), StepMode::Masked);
            caches = c;
            let d = max_rel_diff(y, opened.clone().narrow(1, n_start + t, 1).squeeze_dim(1));
            assert!(d < dtype_tol(TOL), "{tag}: opened step {t} differs by {d}");
        }
        let cd = cache_diff(caches_opened, caches);
        assert!(cd < dtype_tol(TOL), "{tag}: opened final caches differ by {cd}");

        let plan = config.muon_plan();
        let report = plan.describe(&net);
        assert!(report.contains("muon["), "{tag}: {report}");
        assert!(
            !report.lines().any(|line| line.contains("muon[") && (line.contains("router") || line.contains("init_smooth"))),
            "{tag}: router and init_smooth must stay on the fallback optimizer:\n{report}",
        );
        let mut optim = plan.build(&FallbackConfig::AdamW(AdamWConfig::new()), &muon_config(0.0));
        let loss = whole.sum() + routing[0].ratio_loss(3.0).sum();
        let grads = GradientsParams::from_grads(loss.backward(), &net);
        let _net = optim.step(1e-3, net, grads);
    }
}

/// Per-stage [`ChunkCap`](burn_stack::modules::hnet::ChunkCap) bounds kept
/// positions on a Mamba-2/Mamba-3 H-Net and masks the overflow tail in
/// `routing[0].pad_bs`. The unmasked prefix matches an uncapped shorter run,
/// and `forward_with_caps` or `forward_opened_with_caps` disables the cap.
#[test]
#[cfg(all(feature = "mamba2", feature = "mamba3", feature = "optim"))]
fn hnet_chunk_cap_truncates_and_matches_mamba_prefix() {
    use burn::optim::{AdamWConfig, GradientsParams};
    use burn_stack::modules::hnet::{
        ChunkCap, HNetShape, HNetStageShape, HNetVocabShape, Router, RouterKind, RoutingMode,
    };
    use burn_stack::optim::FallbackConfig;

    const VOCAB: usize = 11;
    const BATCH: usize = 2;
    const SEQ: usize = 12;
    let device = test_device().autodiff();
    device.seed(7);
    let scan_options = (MambaScanOptions::mamba2_default(), MambaScanOptions::mamba3_default());
    let pairs: Vec<i64> = (0..(BATCH * SEQ) as i64).flat_map(|i| [(i * 5 + 1) % VOCAB as i64, i % 2]).collect();
    let x = Tensor::<1, Int>::from_ints(pairs.as_slice(), &device).reshape([BATCH, SEQ, 2]);

    let wide = MambaBlockConfig::Mamba3(m3());
    let narrow = MambaBlockConfig::Mamba2(m2_of_width(8));
    let stack = || NetworkShape::new(2);
    let stage_shape = HNetStageShape::with_stacks(stack(), stack())
        .with_routing_mode(RoutingMode::End)
        .with_router_kind(RouterKind::MlpPredictor)
        .with_chunk_cap(Some(ChunkCap::PerRow(3)));
    let hnet_shape = HNetShape::new(vec![stage_shape], stack());
    let config = MambaHNetVocabNetConfig::new(
        HNetVocabShape::new(hnet_shape, VOCAB)
            .with_missing_lm_head(true)
            .with_n_start_embeddings(2)
            .with_force_end_on_start(true),
        vec![narrow],
        wide,
    );
    let mut net: MambaHNetVocabNet = config.init(&device);
    if let Router::MlpPredictor(r) = &mut net.hnet.stages[0].router {
        r.fc2.bias = r.fc2.bias.clone().map(|b| {
            b.map(|t| Tensor::full(t.shape(), 1.5, &t.device()).set_require_grad(t.is_require_grad()))
        });
    }

    // Default cap truncates overflowing rows. `&[None]` disables it.
    let (y_cap, _, r_cap) = net.forward(x.clone(), None, scan_options.clone(), None);
    let pad = r_cap[0].pad_bs.clone().expect("default cap must mark truncated tail");
    let pad_vec: Vec<i64> = pad.clone().int().into_data().try_into_vec_as().unwrap();
    let kept_vec: Vec<i64> = r_cap[0].kept_bs.clone().int().into_data().try_into_vec_as().unwrap();
    for b in 0..BATCH {
        let row_pad = &pad_vec[b * SEQ..(b + 1) * SEQ];
        let row_kept = &kept_vec[b * SEQ..(b + 1) * SEQ];
        let len = row_pad.iter().position(|&v| v != 0).unwrap_or(SEQ);
        assert!(len > 0 && len < SEQ, "row {b}: expected truncation, got len={len}");
        assert!(row_pad[len..].iter().all(|&v| v != 0), "row {b}: pad must be right padding");
        assert_eq!(row_kept.iter().filter(|&&v| v != 0).count(), 3, "row {b}: kept count");
        assert!(row_kept[len..].iter().all(|&v| v == 0), "row {b}: masked tail must not keep");

        let (y_ref, _, _) = net.forward_with_caps(
            x.clone().narrow(0, b, 1).narrow(1, 0, len),
            None,
            scan_options.clone(),
            None,
            &[None],
        );
        let d = max_rel_diff(y_cap.clone().narrow(0, b, 1).narrow(1, 0, len), y_ref);
        assert!(d < dtype_tol(TOL), "row {b}: capped prefix differs from uncapped by {d}");
    }

    // `forward_opened` respects the default cap and `forward_opened_with_caps(..., &[None])` disables it.
    let (opened_cap_bsd, _, r_open_cap) = net.forward_opened(x.clone(), scan_options.clone(), None);
    assert_eq!(r_open_cap[0].pad_bs.as_ref().expect("opened cap pads tail").dims(), [BATCH, SEQ + 2]);
    let (_, _, r_open_uncap) = net.forward_opened_with_caps(x.clone(), scan_options.clone(), None, &[None]);
    assert!(r_open_uncap[0].pad_bs.is_none(), "override &[None] disables cap");

    // `force_keep_all` exercises the stage cap even when the router bias is strongly negative.
    net.hnet.force_keep_all = true;
    if let Router::MlpPredictor(r) = &mut net.hnet.stages[0].router {
        r.fc2.bias = r.fc2.bias.clone().map(|b| {
            b.map(|t| Tensor::full(t.shape(), -10.0, &t.device()).set_require_grad(t.is_require_grad()))
        });
    }
    let (_, _, r_forced) = net.forward(x, None, scan_options, None);
    let forced_kept: Vec<i64> = r_forced[0].kept_bs.clone().int().into_data().try_into_vec_as().unwrap();
    for b in 0..BATCH {
        assert_eq!(forced_kept[b * SEQ..(b + 1) * SEQ].iter().filter(|&&v| v != 0).count(), 3);
    }
    net.hnet.force_keep_all = false;

    // Masked backward and optimizer step succeed cleanly.
    let plan = config.muon_plan();
    let mut optim = plan.build(&FallbackConfig::AdamW(AdamWConfig::new()), &muon_config(0.0));
    let real_bs = r_open_cap[0].pad_bs.clone().unwrap().bool_not().float();
    let loss = einsum!("bsd,bs->", opened_cap_bsd, real_bs) + r_open_cap[0].ratio_loss(3.0).sum();
    let grads = GradientsParams::from_grads(loss.backward(), &net);
    let _net = optim.step(1e-3, net, grads);
}

// ---------------------------------------------------------------------------
// The mismatch rules
// ---------------------------------------------------------------------------

#[test]
#[should_panic(expected = "the family of the scan options does not match the block")]
#[cfg(all(feature = "mamba2", feature = "mamba3"))]
fn wrong_scan_options_panic() {
    let device = test_device();
    let net: MambaLatentNet = latent_shape(1).init(MambaBlockConfig::Mamba3(m3()), &device);
    let _ = net.forward(input(2, 6, &device), None, MambaScanOptions::mamba2_default(), None, None);
}

#[test]
#[should_panic(expected = "the cache family does not match the block")]
#[cfg(all(feature = "mamba2", feature = "mamba3"))]
fn wrong_cache_panics() {
    let device = test_device();
    let a: MambaLatentNet = latent_shape(1).init(MambaBlockConfig::Mamba2(m2()), &device);
    let b: MambaLatentNet = latent_shape(1).init(MambaBlockConfig::Mamba3(m3()), &device);
    let x = input(2, 6, &device);
    let (_, caches) = a.forward(x.clone(), None, MambaScanOptions::mamba2_default(), None, None);
    let _ = b.forward(x, Some(caches), MambaScanOptions::mamba3_default(), None, None);
}

/// A hand-built stack of two Mamba families panics at its first `forward`,
/// because [`MambaScanOptions`] is one value. A `step` takes no options, and
/// each virtual layer starts from the fresh cache of its own real layer. So a
/// `step` with no cache runs, and it equals a `step` from the fresh cache of
/// each block.
#[test]
#[cfg(all(feature = "mamba2", feature = "mamba3"))]
fn two_mamba_families_in_one_stack() {
    let device = test_device();
    let mut net: MambaLatentNet = latent_shape(2).init(MambaBlockConfig::Mamba3(m3()), &device);
    net.layers.real_layers[0].block = MambaBlock::Mamba2(BlockConfig::init_block(&m2(), &device));
    let x = input(2, 6, &device);
    let x0 = x.clone().narrow(1, 0, 1).squeeze_dim(1);

    let forward = catch_unwind(AssertUnwindSafe(|| net.forward(x, None, MambaScanOptions::mamba3_default(), None, None)));
    assert!(forward.is_err(), "a stack of two Mamba families must panic at its first forward");

    let (y_fresh, _) = net.step(x0.clone(), None, None);
    let caches: Vec<MambaCache> =
        net.layers.real_layers.iter().map(|layer| layer.block.fresh_cache(2, &device)).collect();
    let (y, _) = net.step(x0, Some(caches), None);
    assert_eq!(y.dims(), [2, 5]);
    assert_eq!(max_abs_diff(y_fresh, y), 0.0, "a step with no cache and a step from the fresh caches");
}
