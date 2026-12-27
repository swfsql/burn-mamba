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
//! Each comparison uses `dtype_tol(TOL)`.

use super::block::{cache_diff, param_shapes};
use super::{D_MODEL, m3};
use crate::prelude::*;
use burn::config::config_to_json;
use burn::prelude::*;
use burn::tensor::Distribution;
use burn_stack::modules::EitherCache;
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
    MambaHybridBlockConfig::Right(CausalSoftmaxAttentionConfig::new(SoftmaxAttentionSettings::new(D_MODEL, 2, 16, 32)))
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
