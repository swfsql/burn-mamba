//! A whole hybrid network: a [`MambaHybridVocabNet`] with 2 Mamba-3 real
//! layers `M1, M2` and 2 causal softmax attention real layers `T1, T2`.
//!
//! The layer schedule runs 7 virtual layers in the order
//! `[M1, M2, T1, M1, M2, M1, T2]`. The feed-forward mask gives the
//! feed-forward to the attention layers only. The block contracts run on each
//! variant of the block alone (`block_contract.rs`). These tests check what
//! only the whole network shows:
//!
//! - each virtual layer starts from the fresh cache of its own real layer, in
//!   the vocab network and in the latent network,
//! - the forward equals the step unrolled, and the windows go through the
//!   caches,
//! - the config survives a JSON round trip, and the record of the network
//!   loads into the network of the parsed config,
//! - the parameter paths hold the variant,
//! - the Muon plan selects each block weight and each feed-forward weight
//!   once,
//! - the network takes no packed rows and no gradient horizon,
//! - the attention layers read their half of the options.
//!
//! The second part tests a whole hybrid H-Net ([`MambaHybridHNetVocabNet`]):
//! 2 stages and a main stack, each stack with Mamba-3 real layers and
//! attention real layers. The tests run two routings: the cosine router in
//! `Start` mode, and the MLP predictor in `End` mode. They check that:
//!
//! - the forward equals the step unrolled in both step modes, and the windows
//!   go through the caches,
//! - from fresh caches, the fast path of attention gives the logits and the
//!   ratio losses of the general path,
//! - each stack reads its half of the options of the H-Net,
//! - each padded row gives what it gives alone,
//! - the config survives a JSON round trip,
//! - the parameter paths hold the variant, and the Muon plan selects each
//!   block weight of each stack once,
//! - `from_mamba` gives the network of the Mamba config.
//!
//! Each comparison uses `dtype_tol(TOL)`.

use super::block::{cache_diff, param_shapes};
use super::{D_MODEL, m3, m3_of_width};
use crate::prelude::*;
use burn::config::config_to_json;
use burn::prelude::*;
use burn::tensor::Distribution;
use burn_stack::modules::hnet::{
    HNetCaches, HNetShape, HNetStageBlocks, HNetStageShape, HNetVocabShape, Router, RouterKind, Routing, RoutingMode,
    StepMode,
};
use burn_stack::modules::{CacheTensors, EitherBlock, EitherBlockConfig, EitherCache, Layers, TensorZip};
use burn_stack::utils::Packed;
use burn_stack::utils::test_helpers::{dtype_tol, max_rel_diff, test_device};

/// The fp32 tolerance of each comparison. A comparison passes it through
/// `dtype_tol`.
const TOL: f32 = 1e-4;
/// The vocabulary size of the network.
const VOCAB: usize = 20;
/// The rows of each input.
const BATCH: usize = 2;
/// The positions of each input. They fit in the rotary table (16 rows) and in
/// the attention capacity (32).
const SEQ: usize = 12;
/// The real layer of each virtual layer: `[M1, M2, T1, M1, M2, M1, T2]`.
const SCHEDULE: [usize; 7] = [0, 1, 2, 0, 1, 0, 3];
/// The variant of the cache of each virtual layer under [`SCHEDULE`].
const VARIANTS: [char; 7] = ['L', 'L', 'R', 'L', 'L', 'L', 'R'];
/// The feed-forward mask: only the attention layers have the feed-forward.
const MLP_LAYERS: [bool; 4] = [false, false, true, true];

/// A Mamba real layer: the base Mamba-3 setting in a [`MambaBlock`].
fn mamba() -> MambaHybridBlockConfig {
    MambaHybridBlockConfig::Left(MambaBlockConfig::Mamba3(m3()))
}

/// An attention real layer: 2 heads, a rotary table of 16 rows and an
/// attention capacity of 32.
fn attention() -> MambaHybridBlockConfig {
    attention_of_width(D_MODEL)
}

/// An attention real layer of width `d_model`: 2 heads, a rotary table of 16
/// rows and an attention capacity of 32. Both cover the longest sequence of
/// the tests: a warm window of 4 positions and then [`SEQ`] positions.
fn attention_of_width(d_model: usize) -> MambaHybridBlockConfig {
    MambaHybridBlockConfig::Right(CausalSoftmaxAttentionConfig::new(SoftmaxAttentionSettings::new(d_model, 2, 16, 32)))
}

/// The stack: 4 real layers, 7 virtual layers under [`SCHEDULE`], and the
/// feed-forward on the real layers of [`MLP_LAYERS`].
fn stack() -> NetworkShape {
    NetworkShape::new(4)
        .with_n_virtual_layers(Some((7, Schedule::Custom(SCHEDULE.to_vec()))))
        .with_mlp(Some(GatedMlpConfig::new(D_MODEL, 32)))
        .with_mlp_layers(Some(MLP_LAYERS.to_vec()))
}

/// The config of the hybrid network: `[M, M, T, T]` over [`stack`].
fn config() -> MambaHybridVocabNetConfig {
    MambaHybridVocabNetConfig::new(VocabShape::new(VOCAB, stack()), vec![mamba(), mamba(), attention(), attention()])
}

/// The options of the network. The attention layers read the KV cache when
/// `read_kv_cache` is `true`. The Mamba-3 layers run the `SerialRecalculated`
/// path with a chunk length of 4.
fn options_with(read_kv_cache: bool) -> MambaHybridOptions {
    let scan = Mamba3ScanOptions::new(SsdPath::SerialRecalculated).with_chunk_len(Some(4));
    (MambaScanOptions::Mamba3(scan), SoftmaxAttentionOptions::new().with_read_kv_cache(read_kv_cache))
}

/// The options of the network, with the default attention options (the
/// general path).
fn options() -> MambaHybridOptions {
    options_with(true)
}

/// Token pairs `[BATCH, SEQ, 2]`: a vocab id and a flag at each position.
fn tokens(device: &Device) -> Tensor<3, Int> {
    let pairs: Vec<i64> = (0..(BATCH * SEQ) as i64).flat_map(|i| [(i * 7 + 3) % VOCAB as i64, i % 2]).collect();
    Tensor::<1, Int>::from_ints(pairs.as_slice(), device).reshape([BATCH, SEQ, 2])
}

/// The variant of each cache: `L` or `R`.
fn variants(caches: &[MambaHybridCache]) -> Vec<char> {
    caches
        .iter()
        .map(|cache| match cache {
            EitherCache::Left(_) => 'L',
            EitherCache::Right(_) => 'R',
        })
        .collect()
}

/// Panic unless `got` is within `dtype_tol(TOL)` of `want` ([`max_rel_diff`]).
fn assert_close<const D: usize>(got: Tensor<D>, want: Tensor<D>, what: &str) {
    let diff = max_rel_diff(got, want);
    assert!(diff <= dtype_tol(TOL), "{what}: the difference is {diff}");
}

/// Panic unless each cache in `got` has the variant of its cache in `want`,
/// and each of its tensors is within `dtype_tol(TOL)` of the tensor in `want`.
fn assert_close_caches(got: Vec<MambaHybridCache>, want: Vec<MambaHybridCache>, what: &str) {
    assert_eq!(variants(&got), variants(&want), "{what}: the variants of the caches differ");
    for (i, (got, want)) in got.into_iter().zip(want).enumerate() {
        let diff = cache_diff(got, want);
        assert!(diff <= dtype_tol(TOL), "{what}: the cache of virtual layer {i} differs by {diff}");
    }
}

/// The path of each float parameter of `module`, in the order of the visit.
fn param_paths(module: &impl Module) -> Vec<String> {
    param_shapes(module).into_iter().map(|(path, _)| path).collect()
}

/// Each virtual layer starts from the fresh cache of its own real layer, not
/// from that of real layer 0.
#[test]
fn a_hybrid_network_starts_each_layer_from_its_own_cache() {
    let device = test_device();
    let net = config().init(&device);
    assert_eq!(variants(&net.layers.fresh_caches(BATCH, &device)), VARIANTS);
}

/// The latent config builds each real layer from its own block config. Its
/// Muon plan scopes the specs of each attention layer to that layer.
#[test]
fn the_latent_config_builds_each_real_layer_from_its_own_config() {
    let device = test_device();
    let config = MambaHybridLatentNetConfig::new(LatentShape::new(3, 5, stack()), config().blocks);
    let net = config.init(&device);
    assert_eq!(variants(&net.layers.fresh_caches(BATCH, &device)), VARIANTS);
    let x = Tensor::<3>::random([BATCH, SEQ, 3], Distribution::Normal(0.0, 1.0), &device);
    let (y, _) = net.forward(x, None, options(), None, None);
    assert_eq!(y.dims(), [BATCH, SEQ, 5]);

    #[cfg(feature = "optim")]
    {
        let plan = config.muon_plan();
        let scopes: Vec<&[String]> =
            plan.specs.iter().filter(|spec| spec.path == "core.query.weight").map(|spec| spec.within.as_slice()).collect();
        let want: [&[String]; 2] = [&["real_layers.2.".to_string()], &["real_layers.3.".to_string()]];
        assert_eq!(scopes, want, "the scopes of the specs of `core.query.weight`");
    }
}

/// The forward of the network equals its step unrolled, in the logits and in
/// the caches. Both runs start from no caches.
#[test]
fn a_hybrid_network_forward_equals_step_unrolled() {
    let device = test_device();
    let net = config().init(&device);
    let x = tokens(&device);

    let (want, want_caches) = net.forward(x.clone(), None, options(), None, None);
    let mut caches = None;
    for t in 0..SEQ {
        let (logits, c) = net.step(x.clone().narrow(1, t, 1).squeeze_dim(1), caches, None);
        assert_close(logits, want.clone().narrow(1, t, 1).squeeze_dim(1), &format!("the logits of position {t}"));
        caches = Some(c);
    }
    assert_close_caches(caches.expect("the steps give caches"), want_caches, "the forward and the step unrolled");
}

/// A forward of 12 positions equals a forward of 5 positions and then of 7
/// positions, through the caches. The attention layers read the KV cache.
#[test]
fn a_hybrid_network_splits_into_windows_through_the_caches() {
    let device = test_device();
    let net = config().init(&device);
    let x = tokens(&device);

    let (want, want_caches) = net.forward(x.clone(), None, options(), None, None);
    let (first, caches) = net.forward(x.clone().narrow(1, 0, 5), None, options(), None, None);
    let (second, got_caches) = net.forward(x.narrow(1, 5, 7), Some(caches), options(), None, None);

    assert_close(Tensor::cat(vec![first, second], 1), want, "one window and two windows");
    assert_close_caches(got_caches, want_caches, "one window and two windows");
}

/// The config survives a JSON round trip. The record of the network loads
/// into the network of the parsed config, and the two networks give the same
/// logits.
#[test]
fn a_hybrid_config_json_round_trip_keeps_the_network() {
    let device = test_device();
    let config = config();
    let json = config_to_json(&config);
    let parsed = MambaHybridVocabNetConfig::load_binary(json.as_bytes()).expect("the JSON of a config parses");
    assert_eq!(config_to_json(&parsed), json);
    assert!(json.contains("\"Left\"") && json.contains("\"Right\""), "the JSON holds each variant: {json}");
    assert_eq!(parsed.shape.stack.mlp_layers.as_deref(), Some(MLP_LAYERS.as_slice()));

    let net = config.init(&device);
    let loaded = parsed.init(&device).load_record(net.clone().into_record());
    let x = tokens(&device);
    let (want, _) = net.forward(x.clone(), None, options(), None, None);
    let (got, _) = loaded.forward(x, None, options(), None, None);
    assert_close(got, want, "the network and the network of the parsed config");
}

/// Each parameter path of a block holds the variant of its real layer. A
/// Mamba path also holds the family of the Mamba block.
#[test]
fn the_parameter_paths_of_a_hybrid_network_hold_the_variant() {
    let device = test_device();
    let paths = param_paths(&config().init(&device));
    for want in [
        "layers.real_layers.0.block.Left.Mamba3.in_proj.weight",
        "layers.real_layers.1.block.Left.Mamba3.in_proj.weight",
        "layers.real_layers.2.block.Right.core.query.weight",
        "layers.real_layers.3.block.Right.core.query.weight",
    ] {
        assert!(paths.iter().any(|path| path == want), "no parameter has the path {want}: {paths:?}");
    }
    for (real, variant) in [(0, "Left"), (1, "Left"), (2, "Right"), (3, "Right")] {
        let block = format!("layers.real_layers.{real}.block.");
        let in_block: Vec<&String> = paths.iter().filter(|path| path.starts_with(&block)).collect();
        assert!(!in_block.is_empty(), "real layer {real} has no block parameter");
        let prefix = format!("{block}{variant}.");
        for path in in_block {
            assert!(path.starts_with(&prefix), "{path} does not hold the variant {variant}");
        }
    }
}

/// The Muon plan selects each block weight and each feed-forward weight with
/// exactly one spec, and it selects no I/O weight. The test reads the paths
/// and the owners of the report of [`MuonPlan::describe`].
#[cfg(feature = "optim")]
#[test]
fn the_muon_plan_of_a_hybrid_network_selects_each_weight_once() {
    let device = test_device();
    let config = config();
    let plan = config.muon_plan();
    let report = plan.describe(&config.init(&device));
    // Each row of the report: the rank, the path, the shape, the count in
    // parentheses and the owner.
    let rows: Vec<(&str, &str)> = report
        .lines()
        .filter(|line| line.trim_start().starts_with(|c: char| c.is_ascii_digit()))
        .map(|line| {
            let path = line.split_whitespace().nth(1).expect("a row has a path");
            let (_, owner) = line.split_once(")  ").expect("a row has an owner after its count");
            (path, owner)
        })
        .collect();
    let n_specs = |path: &str| {
        plan.specs.iter().filter(|spec| spec.predicates().iter().all(|predicate| path.contains(predicate.as_str()))).count()
    };
    let assert_on_muon_once = |path: &str| {
        let (_, owner) = rows.iter().find(|(row, _)| *row == path).unwrap_or_else(|| panic!("no row of the report has the path {path}: {report}"));
        assert!(owner.starts_with("muon["), "{path} is on {owner}");
        assert_eq!(n_specs(path), 1, "{path} has {} specs", n_specs(path));
    };

    for real in [0, 1] {
        for weight in ["in_proj.weight", "out_proj.weight"] {
            assert_on_muon_once(&format!("layers.real_layers.{real}.block.Left.Mamba3.{weight}"));
        }
    }
    for real in [2, 3] {
        for weight in ["query", "key", "value", "output"] {
            assert_on_muon_once(&format!("layers.real_layers.{real}.block.Right.core.{weight}.weight"));
        }
    }
    for weight in ["mlp.fc1.weight", "mlp.fc2.weight"] {
        let got: Vec<&str> = rows.iter().map(|(path, _)| *path).filter(|path| path.ends_with(weight)).collect();
        let want: Vec<String> = [2, 3].map(|real| format!("layers.real_layers.{real}.{weight}")).to_vec();
        assert_eq!(got, want, "the real layers with {weight}");
        for path in got {
            assert_on_muon_once(path);
        }
    }
    // The LM head reuses the embedding, so the network has no `lm_head`.
    for io in ["embedding.weight", "flag_head.weight"] {
        assert!(rows.iter().any(|(path, _)| *path == io), "no row of the report has the path {io}: {report}");
    }
    for (path, owner) in &rows {
        assert!(n_specs(path) <= 1, "{path} has {} specs", n_specs(path));
        if ["embedding.", "lm_head.", "flag_head."].iter().any(|io| path.starts_with(io)) {
            assert_eq!((n_specs(path), *owner), (0, "fallback"), "{path} is an I/O weight");
        }
    }
}

/// Softmax attention takes no packed rows. So the stack has no reset
/// alignment, and its packed forward panics. The message names real layer 2,
/// the first attention layer.
#[test]
#[should_panic(expected = "real layer 2 takes no packed rows")]
fn a_hybrid_network_takes_no_packed_rows() {
    let device = test_device();
    let net = config().init(&device);
    assert_eq!(net.layers.reset_align(&options()), None);
    let packed = Packed::from_starts(&[vec![0, 4], vec![0]], 4, 0, SEQ, &device);
    let _ = net.forward_packed(tokens(&device), None, None, options(), &packed);
}

/// Softmax attention refuses a gradient horizon. So the config of a hybrid
/// network with a horizon panics at `init`.
#[test]
#[should_panic(expected = "does not support a gradient horizon")]
fn a_hybrid_network_refuses_a_gradient_horizon() {
    let device = test_device();
    let stack = stack().with_grad_horizon(Some(GradHorizon::last(2, 7)));
    let config = MambaHybridVocabNetConfig { shape: VocabShape::new(VOCAB, stack), ..config() };
    let _ = config.init(&device);
}

/// The attention layers read the second half of the options. From fresh
/// caches, the fast path (`read_kv_cache = false`) gives the logits of the
/// general path. From a warm cache, the fast path reads no pair of the earlier
/// window, so the logits differ.
#[test]
fn the_attention_layers_of_a_hybrid_network_read_their_own_options() {
    let device = test_device();
    let net = config().init(&device);
    let x = tokens(&device);

    let (general, _) = net.forward(x.clone(), None, options_with(true), None, None);
    let (fast, _) = net.forward(x.clone(), None, options_with(false), None, None);
    assert_close(fast, general, "the fast path and the general path from fresh caches");

    let (_, warm) = net.forward(x.clone().narrow(1, 0, 5), None, options(), None, None);
    let rest = x.narrow(1, 5, 7);
    let (general, _) = net.forward(rest.clone(), Some(warm.clone()), options_with(true), None, None);
    let (fast, _) = net.forward(rest, Some(warm), options_with(false), None, None);
    let diff = max_rel_diff(fast, general);
    assert!(diff > dtype_tol(TOL), "from a warm cache, the two paths differ by only {diff}");
}

// ---------------------------------------------------------------------------
// A whole hybrid H-Net
// ---------------------------------------------------------------------------

/// The width of each stage of the hybrid H-Net, outermost first. Stage 1 is
/// wider, so the H-Net holds a width vector.
const HNET_WIDTHS: [usize; 2] = [8, D_MODEL];
/// The width of the main stack of the hybrid H-Net.
const HNET_MAIN_WIDTH: usize = D_MODEL;
/// The layout of the encoder and of the decoder of each stage: `M` is a Mamba
/// real layer, and `T` is an attention real layer. The decoder of a stage
/// mirrors its encoder, and stage 1 mirrors stage 0. So a swap of two lists
/// changes the layout.
const HNET_STAGE_LAYOUTS: [(&str, &str); 2] = [("MT", "TM"), ("TM", "MT")];
/// The layout of the main stack.
const HNET_MAIN_LAYOUT: &str = "MMT";
/// The schedule of the main stack: `[M0, M1, T2, M0]`. The Mamba real layer
/// 0 has 2 applications.
const HNET_MAIN_SCHEDULE: [usize; 4] = [0, 1, 2, 0];
/// The variant of the fresh cache of each virtual layer of the main stack
/// under [`HNET_MAIN_SCHEDULE`].
const HNET_MAIN_VARIANTS: [char; 4] = ['L', 'L', 'R', 'L'];
/// The two settings of the routing of each test: the cosine router in `Start`
/// mode, and the MLP predictor in `End` mode (as in `hnet-stories`).
const HNET_ROUTINGS: [(RoutingMode, RouterKind); 2] =
    [(RoutingMode::Start, RouterKind::Cosine), (RoutingMode::End, RouterKind::MlpPredictor)];

/// One block config of width `d_model` for each real layer of `layout`.
fn hybrid_blocks(layout: &str, d_model: usize) -> Vec<MambaHybridBlockConfig> {
    layout
        .chars()
        .map(|layer| match layer {
            'M' => MambaHybridBlockConfig::Left(MambaBlockConfig::Mamba3(m3_of_width(d_model))),
            'T' => attention_of_width(d_model),
            _ => panic!("the layer `{layer}` is neither M nor T"),
        })
        .collect()
}

/// The shape of the hybrid H-Net: 2 stages and a main stack. Each stage has 2
/// real layers in its encoder and in its decoder. The main stack has 3 real
/// layers under [`HNET_MAIN_SCHEDULE`]. Each stage routes in `mode` with
/// `router`.
fn hnet_shape(mode: RoutingMode, router: RouterKind) -> HNetVocabShape {
    let stage = || {
        HNetStageShape::with_stacks(NetworkShape::new(2), NetworkShape::new(2))
            .with_routing_mode(mode)
            .with_router_kind(router)
    };
    let main = NetworkShape::new(3)
        .with_n_virtual_layers(Some((HNET_MAIN_SCHEDULE.len(), Schedule::Custom(HNET_MAIN_SCHEDULE.to_vec()))));
    HNetVocabShape::new(HNetShape::new(vec![stage(), stage()], main), VOCAB)
}

/// The config of the hybrid H-Net: [`HNET_STAGE_LAYOUTS`] at [`HNET_WIDTHS`],
/// and [`HNET_MAIN_LAYOUT`] at [`HNET_MAIN_WIDTH`].
fn hnet_config(mode: RoutingMode, router: RouterKind) -> MambaHybridHNetVocabNetConfig {
    let stage_blocks = HNET_WIDTHS
        .into_iter()
        .zip(HNET_STAGE_LAYOUTS)
        .map(|(d_model, (encoder, decoder))| HNetStageBlocks {
            encoder: hybrid_blocks(encoder, d_model),
            decoder: Some(hybrid_blocks(decoder, d_model)),
        })
        .collect();
    MambaHybridHNetVocabNetConfig::new(
        hnet_shape(mode, router),
        stage_blocks,
        hybrid_blocks(HNET_MAIN_LAYOUT, HNET_MAIN_WIDTH),
    )
}

/// The layout of `layers`: `M` for each `Left` real layer, and `T` for each
/// `Right` real layer.
fn layout_of(layers: &Layers<MambaHybridBlock>) -> String {
    let layer = |block: &MambaHybridBlock| match block {
        EitherBlock::Left(_) => 'M',
        EitherBlock::Right(_) => 'T',
    };
    layers.real_layers.iter().map(|real| layer(&real.block)).collect()
}

/// Panic unless each stack of `net` has its layout, and the fresh caches of
/// the main stack have the variants of [`HNET_MAIN_VARIANTS`].
fn assert_hnet_layout(net: &MambaHybridHNetVocabNet, device: &Device) {
    for (s, (stage, (encoder, decoder))) in net.hnet.stages.iter().zip(HNET_STAGE_LAYOUTS).enumerate() {
        assert_eq!(layout_of(&stage.encoder), encoder, "the layout of the encoder of stage {s}");
        let stage_decoder = stage.decoder.as_ref().expect("each stage of the hybrid H-Net has a decoder");
        assert_eq!(layout_of(stage_decoder), decoder, "the layout of the decoder of stage {s}");
    }
    assert_eq!(layout_of(&net.hnet.main.layers), HNET_MAIN_LAYOUT, "the layout of the main stack");
    assert_eq!(variants(&net.hnet.fresh_caches(BATCH, device).main), HNET_MAIN_VARIANTS);
}

/// The hybrid H-Net of [`hnet_config`]. Its MLP predictors start with an
/// output bias of 0, not −0.4. So each stage keeps some positions and drops
/// others. The build checks the layout of each stack ([`assert_hnet_layout`]).
fn hnet_net(mode: RoutingMode, router: RouterKind, device: &Device) -> MambaHybridHNetVocabNet {
    let mut net = hnet_config(mode, router).init(device);
    for stage in &mut net.hnet.stages {
        if let Router::MlpPredictor(predictor) = &mut stage.router {
            predictor.fc2.bias = predictor.fc2.bias.clone().map(|b| {
                b.map(|t| Tensor::zeros(t.shape(), &t.device()).set_require_grad(t.is_require_grad()))
            });
        }
    }
    assert_hnet_layout(&net, device);
    net
}

/// The options of the hybrid H-Net: [`options_with`] for the stage stacks and
/// for the main stack.
fn hnet_options(read_kv_cache: bool) -> (MambaHybridOptions, MambaHybridOptions) {
    (options_with(read_kv_cache), options_with(read_kv_cache))
}

/// Token pairs `[batch, seq, 2]`: a vocab id and a flag at each position.
fn hnet_tokens(batch: usize, seq: usize, device: &Device) -> Tensor<3, Int> {
    let pairs: Vec<i64> = (0..(batch * seq) as i64).flat_map(|i| [(i * 7 + 3) % VOCAB as i64, i % 2]).collect();
    Tensor::<1, Int>::from_ints(pairs.as_slice(), device).reshape([batch, seq, 2])
}

/// Panic unless each stage of `routing` keeps some positions and drops
/// others.
fn assert_each_stage_keeps_some(routing: &[Routing], what: &str) {
    for (s, stage) in routing.iter().enumerate() {
        let kept: Vec<bool> = stage.kept_bs.clone().into_data().try_into_vec_as().expect("the decisions read back");
        assert!(kept.iter().any(|&k| k) && kept.iter().any(|&k| !k), "{what}: stage {s} keeps {kept:?}");
    }
}

/// Panic unless the caches `got` are within `dtype_tol(TOL)` of `want`
/// ([`cache_diff`]).
fn assert_close_hnet_caches(got: HNetCaches<MambaHybridBlock, MambaHybridBlock>, want: HNetCaches<MambaHybridBlock, MambaHybridBlock>, what: &str) {
    let diff = cache_diff(got, want);
    assert!(diff <= dtype_tol(TOL), "{what}: the caches differ by {diff}");
}

/// The forward of the hybrid H-Net equals its step unrolled, in the logits
/// and in the caches. The cases are both routings and both step modes. Both
/// runs start from no caches.
#[test]
fn a_hybrid_hnet_forward_equals_step_unrolled() {
    let device = test_device();
    device.seed(3);
    let x = hnet_tokens(BATCH, SEQ, &device);
    for (mode, router) in HNET_ROUTINGS {
        let net = hnet_net(mode, router, &device);
        let (want, want_caches, routing) = net.forward(x.clone(), None, hnet_options(true), None);
        assert_each_stage_keeps_some(&routing, &format!("{mode:?}"));
        for step_mode in [StepMode::Masked, StepMode::Gathered] {
            let tag = format!("{mode:?}, {step_mode:?}");
            let mut caches = None;
            for t in 0..SEQ {
                let (logits, c, _) = net.step(x.clone().narrow(1, t, 1).squeeze_dim(1), caches, step_mode);
                assert_close(logits, want.clone().narrow(1, t, 1).squeeze_dim(1), &format!("{tag}: the logits of position {t}"));
                caches = Some(c);
            }
            assert_close_hnet_caches(caches.expect("the steps give caches"), want_caches.clone(), &tag);
        }
    }
}

/// A forward of 12 positions equals a forward of 5 positions and then of 7
/// positions, through the caches, for both routings. The attention layers read
/// the KV cache (the general path).
#[test]
fn a_hybrid_hnet_splits_into_windows_through_the_caches() {
    let device = test_device();
    device.seed(3);
    let x = hnet_tokens(BATCH, SEQ, &device);
    for (mode, router) in HNET_ROUTINGS {
        let net = hnet_net(mode, router, &device);
        let (want, want_caches, routing) = net.forward(x.clone(), None, hnet_options(true), None);
        assert_each_stage_keeps_some(&routing, &format!("{mode:?}"));
        let (first, caches, _) = net.forward(x.clone().narrow(1, 0, 5), None, hnet_options(true), None);
        let (second, got_caches, _) = net.forward(x.clone().narrow(1, 5, 7), Some(caches), hnet_options(true), None);
        let tag = format!("{mode:?}: one window and two windows");
        assert_close(Tensor::cat(vec![first, second], 1), want, &tag);
        assert_close_hnet_caches(got_caches, want_caches, &tag);
    }
}

/// From fresh caches, the fast path of attention gives the logits and the
/// ratio losses of the general path, for both routings. The fast path is
/// `read_kv_cache = false` in both halves of the options. `hnet-stories`
/// trains on the fast path.
#[test]
fn a_hybrid_hnet_fast_path_from_fresh_caches_equals_the_general_path() {
    let device = test_device();
    device.seed(3);
    let x = hnet_tokens(BATCH, SEQ, &device);
    for (mode, router) in HNET_ROUTINGS {
        let net = hnet_net(mode, router, &device);
        let (general, _, general_routing) = net.forward(x.clone(), None, hnet_options(true), None);
        let (fast, _, fast_routing) = net.forward(x.clone(), None, hnet_options(false), None);
        assert_each_stage_keeps_some(&general_routing, &format!("{mode:?}"));
        assert_close(fast, general, &format!("{mode:?}: the logits of the fast path and of the general path"));
        for (s, (fast, general)) in fast_routing.iter().zip(&general_routing).enumerate() {
            assert_close(
                fast.ratio_loss(3.0),
                general.ratio_loss(3.0),
                &format!("{mode:?}: the ratio loss of stage {s} of the fast path and of the general path"),
            );
        }
    }
}

/// The stacks of the stages read the first half of the options, and the main
/// stack reads the second half. From a warm cache, the fast path of attention
/// reads no pair of the earlier window. So the fast path in either half gives
/// other logits than the general path.
///
/// Each stack holds attention, so this test does not find a swap of the two
/// halves. It finds a half that no stack reads.
///
/// The routing is `Start` mode with the cosine router. In that mode, the
/// output of the main stack at a kept position reaches the logits of that
/// position. In `End` mode, a chunk that ends late in the window reaches no
/// logit of the window.
#[test]
fn each_stack_of_a_hybrid_hnet_reads_its_own_options() {
    let device = test_device();
    device.seed(3);
    let x = hnet_tokens(BATCH, SEQ, &device);
    let net = hnet_net(RoutingMode::Start, RouterKind::Cosine, &device);
    let (_, warm, routing) = net.forward(x.clone().narrow(1, 0, 6), None, hnet_options(true), None);
    assert_each_stage_keeps_some(&routing, "the warm window");
    let rest = x.narrow(1, 6, SEQ - 6);
    let (general, _, routing) = net.forward(rest.clone(), Some(warm.clone()), hnet_options(true), None);
    assert_each_stage_keeps_some(&routing, "the window after the warm window");
    for (half, options) in [
        ("the stages", (options_with(false), options_with(true))),
        ("the main stack", (options_with(true), options_with(false))),
    ] {
        let (fast, _, _) = net.forward(rest.clone(), Some(warm.clone()), options, None);
        let diff = max_rel_diff(fast, general.clone());
        assert!(diff > dtype_tol(TOL), "the fast path in the options of {half} changes the logits by only {diff}");
    }
}

/// `[batch, padded]`: `true` past the length of each row.
fn right_pad(lens: &[usize], padded: usize, device: &Device) -> Tensor<2, Bool> {
    let lens: Vec<i64> = lens.iter().map(|&len| len as i64).collect();
    let lens_bs = Tensor::<1, Int>::from_ints(lens.as_slice(), device).reshape([lens.len(), 1]).expand([lens.len(), padded]);
    Tensor::<1, Int>::arange(0..padded as i64, device)
        .reshape([1, padded])
        .expand([lens.len(), padded])
        .greater_equal(lens_bs)
}

/// Row `b` of `caches`, with the batch axis kept.
fn cache_row<C: CacheTensors>(caches: &C, b: usize) -> C {
    struct Row(usize);
    impl TensorZip for Row {
        fn zip<const D: usize>(&mut self, a: Tensor<D>, _b: Tensor<D>) -> Tensor<D> {
            a.narrow(0, self.0, 1)
        }
    }
    caches.clone().zip_tensors(caches.clone(), &mut Row(b))
}

/// Each row of a right-padded batch gives what it gives alone, from a warm
/// cache and from no cache, for both routings. A row with no real token keeps
/// its incoming cache, or its row of the fresh caches.
#[test]
fn a_hybrid_hnet_padded_rows_match_each_row_alone() {
    const LENS: [usize; 3] = [SEQ, 5, 0];
    let device = test_device();
    device.seed(3);
    let x = hnet_tokens(LENS.len(), SEQ, &device);
    let pad = right_pad(&LENS, SEQ, &device);
    for (mode, router) in HNET_ROUTINGS {
        let net = hnet_net(mode, router, &device);
        let (_, warm, _) = net.forward(hnet_tokens(LENS.len(), 4, &device), None, hnet_options(true), None);
        let fresh = net.hnet.fresh_caches(LENS.len(), &device);
        for (incoming, start) in [(Some(warm), "from a warm cache"), (None, "from no cache")] {
            let (logits, caches, routing) =
                net.forward(x.clone(), incoming.clone(), hnet_options(true), Some(pad.clone()));
            assert_each_stage_keeps_some(&routing, &format!("{mode:?}, {start}"));
            for (b, len) in LENS.into_iter().enumerate() {
                let tag = format!("{mode:?}, {start}, row {b}");
                let incoming_b = incoming.as_ref().map(|c| cache_row(c, b));
                if len == 0 {
                    let want = incoming_b.unwrap_or_else(|| cache_row(&fresh, b));
                    assert_close_hnet_caches(cache_row(&caches, b), want, &tag);
                    continue;
                }
                let x_b = x.clone().narrow(0, b, 1).narrow(1, 0, len);
                let (want, want_caches, _) = net.forward(x_b, incoming_b, hnet_options(true), None);
                assert_close(logits.clone().narrow(0, b, 1).narrow(1, 0, len), want, &tag);
                assert_close_hnet_caches(cache_row(&caches, b), want_caches, &tag);
            }
        }
    }
}

/// The config survives a JSON round trip. Under one seed, the config and the
/// parsed config build networks with the same layout, the same parameter
/// paths and the same logits.
#[test]
fn a_hybrid_hnet_config_json_round_trip_keeps_the_network() {
    let device = test_device();
    let config = hnet_config(RoutingMode::End, RouterKind::MlpPredictor);
    let json = config_to_json(&config);
    let parsed = MambaHybridHNetVocabNetConfig::load_binary(json.as_bytes()).expect("the JSON of a config parses");
    assert_eq!(config_to_json(&parsed), json);
    assert!(json.contains("\"Left\"") && json.contains("\"Right\""), "the JSON holds each variant: {json}");

    let net = seeded(5, &device, || config.init(&device));
    let loaded = seeded(5, &device, || parsed.init(&device));
    assert_hnet_layout(&loaded, &device);
    assert_eq!(param_paths(&loaded), param_paths(&net), "the parameter paths");
    let x = hnet_tokens(BATCH, SEQ, &device);
    let (want, _, _) = net.forward(x.clone(), None, hnet_options(true), None);
    let (got, _, _) = loaded.forward(x, None, hnet_options(true), None);
    assert_close(got, want, "the network and the network of the parsed config");
}

/// The module of `init`, built after `device.seed(seed)`. A parameter of Burn
/// draws its value at its first read, not at `init`. So this function reads
/// each parameter before it returns, and the seed sets each value.
fn seeded<M: Module>(seed: u64, device: &Device, init: impl FnOnce() -> M) -> M {
    device.seed(seed);
    let module = init();
    let _ = param_paths(&module);
    module
}

/// The prefix of the parameters of each real layer of each stack of the
/// hybrid H-Net, with the layout of that stack.
fn hnet_stacks() -> Vec<(String, &'static str)> {
    let mut stacks = Vec::new();
    for (s, (encoder, decoder)) in HNET_STAGE_LAYOUTS.into_iter().enumerate() {
        stacks.push((format!("hnet.stages.{s}.encoder.real_layers."), encoder));
        stacks.push((format!("hnet.stages.{s}.decoder.real_layers."), decoder));
    }
    stacks.push(("hnet.main.layers.real_layers.".to_string(), HNET_MAIN_LAYOUT));
    stacks
}

/// The parameter paths of the block of each real layer of each stack hold the
/// variant of that layer. A Mamba path also holds the family of the Mamba
/// block.
#[test]
fn the_parameter_paths_of_a_hybrid_hnet_hold_the_variant() {
    let device = test_device();
    let paths = param_paths(&hnet_config(RoutingMode::End, RouterKind::MlpPredictor).init(&device));
    for (stack, layout) in hnet_stacks() {
        for (i, layer) in layout.chars().enumerate() {
            let block = format!("{stack}{i}.block.");
            let (variant, want) = match layer {
                'M' => ("Left", format!("{block}Left.Mamba3.in_proj.weight")),
                _ => ("Right", format!("{block}Right.core.query.weight")),
            };
            assert!(paths.contains(&want), "no parameter has the path {want}: {paths:?}");
            let prefix = format!("{block}{variant}.");
            for path in paths.iter().filter(|path| path.starts_with(&block)) {
                assert!(path.starts_with(&prefix), "{path} does not hold the variant {variant}");
            }
        }
    }
}

/// The Muon plan selects each block weight of each stack with exactly one
/// spec: the attention projections and the Mamba projections. It selects no
/// I/O weight and no router weight. The test reads the paths and the owners
/// of the report of [`MuonPlan::describe`].
#[cfg(feature = "optim")]
#[test]
fn the_muon_plan_of_a_hybrid_hnet_selects_each_weight_once() {
    let device = test_device();
    let config = hnet_config(RoutingMode::End, RouterKind::MlpPredictor);
    let plan = config.muon_plan();
    let report = plan.describe(&config.init(&device));
    // Each row of the report: the rank, the path, the shape, the count in
    // parentheses and the owner.
    let rows: Vec<(&str, &str)> = report
        .lines()
        .filter(|line| line.trim_start().starts_with(|c: char| c.is_ascii_digit()))
        .map(|line| {
            let path = line.split_whitespace().nth(1).expect("a row has a path");
            let (_, owner) = line.split_once(")  ").expect("a row has an owner after its count");
            (path, owner)
        })
        .collect();
    let n_specs = |path: &str| {
        plan.specs.iter().filter(|spec| spec.predicates().iter().all(|predicate| path.contains(predicate.as_str()))).count()
    };
    let assert_on_muon_once = |path: &str| {
        let (_, owner) = rows.iter().find(|(row, _)| *row == path).unwrap_or_else(|| panic!("no row of the report has the path {path}: {report}"));
        assert!(owner.starts_with("muon["), "{path} is on {owner}");
        assert_eq!(n_specs(path), 1, "{path} has {} specs", n_specs(path));
    };

    for (stack, layout) in hnet_stacks() {
        for (i, layer) in layout.chars().enumerate() {
            let block = format!("{stack}{i}.block.");
            match layer {
                'M' => {
                    for weight in ["in_proj.weight", "out_proj.weight"] {
                        assert_on_muon_once(&format!("{block}Left.Mamba3.{weight}"));
                    }
                }
                _ => {
                    for weight in ["query", "key", "value", "output"] {
                        assert_on_muon_once(&format!("{block}Right.core.{weight}.weight"));
                    }
                }
            }
        }
    }
    for io in ["embedding.weight", "lm_head.weight", "flag_head.weight"] {
        assert!(rows.iter().any(|(path, _)| *path == io), "no row of the report has the path {io}: {report}");
    }
    for (path, owner) in &rows {
        assert!(n_specs(path) <= 1, "{path} has {} specs", n_specs(path));
        if ["embedding.", "lm_head.", "flag_head."].iter().any(|io| path.starts_with(io)) || path.contains(".router.") {
            assert_eq!((n_specs(path), *owner), (0, "fallback"), "{path} is an I/O weight or a router weight");
        }
    }
}

/// `from_mamba` of a [`MambaHNetVocabNetConfig`] gives the same network with
/// each block in the `Left` variant. It has the same parameter count, with
/// and without decoders. Under one seed, it also gives the same logits.
#[test]
fn from_mamba_gives_the_same_network_in_the_left_variant() {
    let device = test_device();
    let mamba = |d_model| MambaBlockConfig::Mamba3(m3_of_width(d_model));
    let config = MambaHNetVocabNetConfig::new(
        hnet_shape(RoutingMode::End, RouterKind::MlpPredictor),
        HNET_WIDTHS.map(mamba).to_vec(),
        mamba(HNET_MAIN_WIDTH),
    );
    let hybrid = MambaHybridHNetVocabNetConfig::from_mamba(&config);
    let is_left = |blocks: &[MambaHybridBlockConfig]| blocks.len() == 1 && matches!(blocks[0], EitherBlockConfig::Left(_));
    for (s, stage) in hybrid.stage_blocks.iter().enumerate() {
        assert!(is_left(&stage.encoder), "the encoder list of stage {s}: {stage}");
        assert!(stage.decoder.as_deref().is_some_and(is_left), "the decoder list of stage {s}: {stage}");
    }
    assert!(is_left(&hybrid.main_blocks), "the main list");

    let want_net = seeded(7, &device, || config.init(&device));
    let got_net = seeded(7, &device, || hybrid.init(&device));
    assert_eq!(got_net.num_params(), want_net.num_params(), "the parameter counts");
    let x = hnet_tokens(BATCH, SEQ, &device);
    // The Mamba network takes the Mamba half of the options of each stack.
    let (want, _, _) = want_net.forward(x.clone(), None, (options().0, options().0), None);
    let (got, _, _) = got_net.forward(x, None, hnet_options(true), None);
    assert_close(got, want, "the Mamba network and the network of `from_mamba`");

    // Stages with no decoder give lists with no decoder.
    let mut shape = config.shape.clone();
    for stage in &mut shape.hnet.stages {
        stage.decoder = None;
    }
    let config = MambaHNetVocabNetConfig { shape, ..config };
    let hybrid = MambaHybridHNetVocabNetConfig::from_mamba(&config);
    assert!(hybrid.stage_blocks.iter().all(|stage| stage.decoder.is_none()), "the decoder lists of stages with no decoder");
    assert_eq!(hybrid.init(&device).num_params(), config.init(&device).num_params(), "the parameter counts with no decoder");
}
