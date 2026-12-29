//! Unit tests for `hnet-stories`: `show_chunks` marker placement, CLI routing
//! flags, and model config wiring. A small hybrid config
//! ([`tiny_hybrid_config`]) tests the attention layers: the two paths of
//! attention, the attention capacity and the learning rate of each stack.

use crate::cli::ModelFlags;
use crate::dataset::{TinyStoriesBatch, TinyStoriesBatcher, TinyStoriesItem, VOCAB, VOCAB_SIZE};
use crate::inference::{
    CHUNK_PROBE_STORIES, PhraseUnits, ProbeRouting, name_mention_lines, phrase_unit_lines, phrase_units,
    repeated_names, show_chunks, valid_probe_picks, word_occurrences,
};
use crate::model::{HNetStoriesConfig, model_config};
use crate::training::{RatioAnneal, Settings, check_training_capacity};
use crate::{Bucketing, TinyStoriesConfig};
use burn::config::{Config, config_to_json};
use burn::data::dataloader::batcher::Batcher;
use burn::module::{Module, ModuleVisitor, Param, ParamId};
use burn::prelude::*;
use burn::train::ClassificationOutput;
use burn_mamba::prelude::{
    CausalSoftmaxAttentionConfig, Mamba3Config, Mamba3ScanOptions, MambaBlockConfig, MambaHNetVocabNetConfig, MambaHybridBlockConfig,
    MambaHybridHNetVocabNet, MambaHybridHNetVocabNetConfig, MambaScanOptions, SoftmaxAttentionOptions,
    SoftmaxAttentionSettings,
};
use burn_stack::examples::tiny_stories::lm::{LmExample, lm_output};
use burn_stack::modules::hnet::{
    HNetShape, HNetStageBlocks, HNetStageShape, HNetVocabShape, RouterKind, RoutingMode, StepMode,
};
use burn_stack::modules::{EitherBlock, EitherCache, NetworkShape};
use burn_stack::utils::test_helpers::{dtype_tol, max_rel_diff, panic_text, test_device};
use burn_stack::utils::{ClassCursors, Schedule};
use pico_args::Arguments;
use std::ffi::OsString;
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Build a tiny Mamba-3 H-Net vocab network with `n_stages` stages and no
/// start embeddings, for deterministic `show_chunks` checks.
fn tiny_hnet(
    n_stages: usize,
    routing_mode: RoutingMode,
    router_kind: RouterKind,
    force_last: bool,
) -> MambaHybridHNetVocabNet {
    let device = test_device();
    let block = || {
        MambaBlockConfig::Mamba3(
            Mamba3Config::new(16).with_expand(2).with_per_head_dim(4).with_state_rank(4),
        )
    };
    let stack = || NetworkShape::new(1);
    let stages = (0..n_stages)
        .map(|_| {
            HNetStageShape::with_stacks(stack(), stack())
                .with_routing_mode(routing_mode)
                .with_router_kind(router_kind)
                .with_force_last(force_last)
        })
        .collect();
    let shape = HNetVocabShape::new(HNetShape::new(stages, stack()), VOCAB_SIZE)
        .with_pad_vocab_size_multiple(1)
        .with_missing_lm_head(true)
        .with_n_start_embeddings(0);
    let config = MambaHNetVocabNetConfig::new(shape, vec![block(); n_stages], block());
    MambaHybridHNetVocabNetConfig::from_mamba(&config).init(&device)
}

fn tiny_settings(n_stages: usize) -> Settings {
    let general = SoftmaxAttentionOptions::new();
    Settings {
        hnet_options: (
            (MambaScanOptions::mamba3_default(), general.clone()),
            (MambaScanOptions::mamba3_default(), general),
        ),
        step_mode: StepMode::Masked,
        capture: false,
        show_chunks: true,
        chunk_log: 0,
        ratio_targets: vec![4.0; n_stages],
        ratio_weights: vec![0.3; n_stages],
        ratio_anneal: None,
        step_offset: 0,
        cab_weight: 0.0,
        lr_multipliers: vec![1.0; n_stages + 1],
    }
}

/// `show_chunks` places marks before kept positions in `Start` mode and after
/// kept positions in `End` mode, stacking `‖` when two stages keep the same
/// position.
#[test]
fn show_chunks_marks_before_in_start_mode_and_after_in_end_mode() {
    let device = test_device();

    // Start mode forces position 0 kept on a fresh row, so the first mark
    // must precede the first character.
    let start_net = tiny_hnet(1, RoutingMode::Start, RouterKind::Cosine, false);
    let start_out = show_chunks(&start_net, &tiny_settings(1), &device, &[], "hello");
    assert!(
        start_out.starts_with('|'),
        "Start mode must mark before position 0, got {start_out:?}",
    );

    // At init, Predictor gives p = 0.5 everywhere (not kept), and `force_last`
    // forces only the last position kept. End mode must mark after that character.
    let end1 = tiny_hnet(1, RoutingMode::End, RouterKind::Predictor, true);
    let end1_out = show_chunks(&end1, &tiny_settings(1), &device, &[], "hello");
    assert_eq!(end1_out, "hello|", "1-stage End mode must mark after the chunk end");

    // With 2 stages, stage 0 keeps only the last character and stage 1 receives
    // length 1 with `force_last`, so both stages keep the last character (`‖`).
    let end2 = tiny_hnet(2, RoutingMode::End, RouterKind::Predictor, true);
    let end2_out = show_chunks(&end2, &tiny_settings(2), &device, &[], "hello");
    assert_eq!(end2_out, "hello‖", "2-stage End mode must stack marks after the chunk end");
}

fn parse_model_flags(args: &[&str]) -> ModelFlags {
    let os_args: Vec<OsString> = args.iter().map(OsString::from).collect();
    let mut pargs = Arguments::from_vec(os_args);
    let flags = ModelFlags::parse(&mut pargs);
    assert!(pargs.finish().is_empty(), "unexpected leftover flags");
    flags
}

/// Save and load `config`, and check that a second save gives the same JSON.
/// `serde_json` can read a float 1 ulp off (it has no `float_roundtrip`
/// feature here), so the first load can move a computed float such as an
/// MGR depth bias.
fn json_round_trip(config: &HNetStoriesConfig) -> HNetStoriesConfig {
    let load = |json: &str| HNetStoriesConfig::load_binary(json.as_bytes()).expect("config JSON must parse");
    let json = config_to_json(&load(&config_to_json(config)));
    let parsed = load(&json);
    assert_eq!(config_to_json(&parsed), json);
    parsed
}

/// A config JSON with no ratio-anneal keys (the schema before the anneal)
/// loads with no anneal.
#[test]
fn config_json_without_anneal_keys_loads_with_no_anneal() {
    let config = model_config(&parse_model_flags(&["--stages", "2"]));
    let json = config_to_json(&config);
    let old: String = json
        .lines()
        .filter(|line| !line.contains("\"ratio_weights_end\"") && !line.contains("\"ratio_anneal_steps\""))
        .collect::<Vec<_>>()
        .join("\n");
    assert_ne!(old, json, "the JSON must hold the anneal keys before the filter");
    let parsed = HNetStoriesConfig::load_binary(old.as_bytes()).expect("an old config JSON must parse");
    assert!(parsed.ratio_weights_end.is_none());
    assert!(parsed.ratio_anneal_steps.is_none());
}

/// The cosine anneal holds the start weights up to `start`, is at the mean
/// halfway, and holds the end weights from `end` on.
#[test]
fn ratio_anneal_is_cosine_from_start_to_end_weights() {
    let anneal = RatioAnneal { end_weights: vec![0.03, 0.01], start: 300, end: 1500 };
    let start = [0.3, 0.01];
    let close = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-12);
    assert!(close(&anneal.weights(&start, 0), &start));
    assert!(close(&anneal.weights(&start, 300), &start));
    assert!(close(&anneal.weights(&start, 900), &[0.165, 0.01]));
    assert!(close(&anneal.weights(&start, 1500), &[0.03, 0.01]));
    assert!(close(&anneal.weights(&start, 5000), &[0.03, 0.01]));
    let w = anneal.weights(&start, 600)[0];
    assert!(w < 0.3 && w > 0.165, "{w}");
}

/// The default CLI flags give the 2-stage config of the search, with 984,479
/// parameters. Its routing is `End` mode and the `MlpPredictor` router, with
/// a learnable initial smooth vector, gated dechunking and a forced end on
/// the start embeddings.
#[test]
fn default_model_flags_give_the_two_stage_config() {
    let device = test_device();
    let flags = parse_model_flags(&[]);
    assert_eq!(
        flags,
        ModelFlags {
            stages: 2,
            routing_mode: RoutingMode::End,
            router_kind: RouterKind::MlpPredictor,
            learnable_init_smooth: true,
            force_end_on_start: true,
        }
    );

    let config = model_config(&flags);
    let parsed = json_round_trip(&config);
    let shape = &parsed.model.shape;
    assert_eq!(shape.hnet.stages.len(), 2);
    for stage in &shape.hnet.stages {
        assert_eq!(stage.routing_mode, RoutingMode::End);
        assert_eq!(stage.router_kind, RouterKind::MlpPredictor);
        assert!(stage.learnable_init_smooth && stage.gated_dechunk);
    }
    let layers = |s: &NetworkShape| (s.n_real_layers, s.n_applied_layers());
    let [stage0, stage1] = [&shape.hnet.stages[0], &shape.hnet.stages[1]];
    assert_eq!((layers(&stage0.encoder), layers(stage0.decoder.as_ref().unwrap())), ((1, 2), (2, 2)));
    assert_eq!((layers(&stage1.encoder), layers(stage1.decoder.as_ref().unwrap())), ((2, 2), (1, 2)));
    assert_eq!(layers(&shape.hnet.main), (2, 6));
    assert_eq!(shape.hnet.chunk_multiple, 32);
    assert_eq!(shape.n_start_embeddings, 4);
    assert!(shape.force_end_on_start && !shape.missing_lm_head);
    assert_eq!(parsed.ratio_targets, [3.0, 2.0]);
    assert_eq!(parsed.ratio_weights.as_deref(), Some(&[0.03, 0.01][..]));
    assert_eq!(parsed.lr_multipliers, [1.2, 1.1, 1.0]);
    assert_each_block_is_left(&parsed);
    assert_eq!(parsed.model.init(&device).num_params(), 984_479);
}

/// Panic unless each block config of each stack of `config` is a Mamba-3
/// block in the `Left` variant. Each stage has a decoder list.
fn assert_each_block_is_left(config: &HNetStoriesConfig) {
    let model = &config.model;
    assert_eq!(model.stage_blocks.len(), model.shape.hnet.stages.len());
    let mut blocks: Vec<&MambaHybridBlockConfig> = model.main_blocks.iter().collect();
    for stage in &model.stage_blocks {
        let decoder = stage.decoder.as_ref().expect("each stage of a default has a decoder");
        blocks.extend(stage.encoder.iter().chain(decoder));
    }
    assert!(!blocks.is_empty());
    for block in blocks {
        assert!(
            matches!(block, MambaHybridBlockConfig::Left(MambaBlockConfig::Mamba3(_))),
            "a block of a default is not a Mamba-3 block in the Left variant: {block}"
        );
    }
}

/// `--stages 1` gives the 1-stage config of the search: 998,776 parameters
/// and the `DeltaMlp` router in `End` mode.
#[test]
fn one_stage_flag_gives_the_one_stage_config() {
    let device = test_device();
    let flags = parse_model_flags(&["--stages", "1"]);
    assert_eq!((flags.routing_mode, flags.router_kind), (RoutingMode::End, RouterKind::DeltaMlp));
    let parsed = json_round_trip(&model_config(&flags));
    assert_eq!(parsed.model.shape.hnet.stages.len(), 1);
    assert_eq!(parsed.model.shape.hnet.stages[0].router_kind, RouterKind::DeltaMlp);
    assert_eq!(parsed.model.shape.hnet.main.n_applied_layers(), 5);
    assert_eq!((parsed.ratio_targets.as_slice(), parsed.lr_multipliers.as_slice()), (&[1.25][..], &[1.118, 1.0][..]));
    let shape = &parsed.model.shape;
    let layers = |s: &NetworkShape| (s.n_real_layers, s.n_applied_layers());
    let stage0 = &shape.hnet.stages[0];
    assert_eq!((layers(&stage0.encoder), layers(stage0.decoder.as_ref().unwrap())), ((1, 2), (1, 2)));
    assert_eq!(layers(&shape.hnet.main), (5, 5));
    assert_each_block_is_left(&parsed);
    assert_eq!(parsed.model.init(&device).num_params(), 998_776);
}

/// The width of each stack of [`tiny_hybrid_config`].
const TINY_WIDTH: usize = 16;

/// The attention capacity `c` and the rotary rows `L` of each attention layer
/// of [`tiny_hybrid_config`].
const TINY_CAPACITY: usize = 32;

/// The start embeddings of [`tiny_hybrid_config`].
const TINY_N_START: usize = 2;

/// The `chunk_multiple` of [`tiny_hybrid_config`].
const TINY_CHUNK_MULTIPLE: usize = 4;

/// A Mamba-3 block of [`tiny_hybrid_config`].
fn tiny_mamba() -> MambaHybridBlockConfig {
    MambaHybridBlockConfig::Left(MambaBlockConfig::Mamba3(
        Mamba3Config::new(TINY_WIDTH).with_expand(2).with_per_head_dim(4).with_state_rank(4),
    ))
}

/// A causal attention block of [`tiny_hybrid_config`]: 2 heads, `c` and `L`
/// as given.
fn tiny_attention(capacity: usize, rows: usize) -> MambaHybridBlockConfig {
    let settings = SoftmaxAttentionSettings::new(TINY_WIDTH, 2, rows, capacity);
    MambaHybridBlockConfig::Right(CausalSoftmaxAttentionConfig::new(settings))
}

/// A small hybrid H-Net and its recipe. Each stack holds an attention layer:
///
/// - each of the 2 stages: the encoder `[M, T]`, the decoder `[T, M]`,
/// - the main stack: the real layers `[M, T]` under `Schedule::Custom([0, 1, 0])`.
///
/// Each attention layer has `c` = `L` = [`TINY_CAPACITY`]. The stages route in
/// `Start` mode with the cosine router, so each stage keeps some positions at
/// init.
fn tiny_hybrid_config() -> HNetStoriesConfig {
    let stage = || {
        HNetStageShape::with_stacks(NetworkShape::new(2), NetworkShape::new(2))
            .with_routing_mode(RoutingMode::Start)
            .with_router_kind(RouterKind::Cosine)
    };
    let main = NetworkShape::new(2).with_n_virtual_layers(Some((3, Schedule::Custom(vec![0, 1, 0]))));
    let hnet = HNetShape::new(vec![stage(), stage()], main).with_chunk_multiple(TINY_CHUNK_MULTIPLE);
    let shape = HNetVocabShape::new(hnet, VOCAB_SIZE)
        .with_pad_vocab_size_multiple(1)
        .with_n_start_embeddings(TINY_N_START)
        .with_force_end_on_start(false);
    let attention = || tiny_attention(TINY_CAPACITY, TINY_CAPACITY);
    let stage_blocks = (0..2)
        .map(|_| HNetStageBlocks { encoder: vec![tiny_mamba(), attention()], decoder: Some(vec![attention(), tiny_mamba()]) })
        .collect();
    let model = MambaHybridHNetVocabNetConfig::new(shape, stage_blocks, vec![tiny_mamba(), attention()]);
    HNetStoriesConfig::new(model, vec![2.0, 2.0], vec![1.0, 2.0, 3.0])
}

/// The batch of `texts`, padded to whole windows of `seq_len` characters.
fn stories_batch(texts: &[&str], seq_len: usize) -> TinyStoriesBatch {
    let items = texts.iter().map(|text| TinyStoriesItem { tokens: VOCAB.encode_cased(text) }).collect();
    TinyStoriesBatcher::new(seq_len).batch(items, &test_device())
}

/// `[batch, positions, VOCAB_SIZE]`: the logits of `output` in the rows of
/// `batch` rows.
fn logits_of(output: &ClassificationOutput, batch: usize) -> Tensor<3> {
    let [rows, vocab] = output.output.dims();
    output.output.clone().reshape([batch, rows / batch, vocab])
}

/// Panic unless `got` is within `dtype_tol(1e-4)` of `want`.
fn assert_close<const D: usize>(got: Tensor<D>, want: Tensor<D>, what: &str) {
    let diff = max_rel_diff(got, want);
    assert!(diff <= dtype_tol(1e-4), "{what}: the relative difference is {diff}");
}

/// A small hybrid config survives the JSON round trip and builds, with an
/// attention layer in each stack. `Settings` runs a padded training batch from
/// fresh caches on the fast path of attention. This forward gives the logits
/// and the loss of the forward on the general path (`read_kv_cache = true`).
#[test]
fn a_hybrid_config_trains_from_fresh_caches_as_on_the_general_path() {
    let device = test_device();
    device.seed(5);
    let parsed = json_round_trip(&tiny_hybrid_config());
    let net = parsed.model.init(&device);
    let attention_layers: usize = net
        .hnet
        .stages
        .iter()
        .flat_map(|stage| [&stage.encoder, stage.decoder.as_ref().unwrap()])
        .chain([&net.hnet.main.layers])
        .map(|layers| layers.real_layers.iter().filter(|l| matches!(l.block, EitherBlock::Right(_))).count())
        .sum();
    assert_eq!(attention_layers, 5, "one attention layer in each stack");

    let settings = tiny_settings(2);
    let batch = stories_batch(&["Tom saw a big dog. It ran.", "Mia ran."], 25);
    assert!(batch.scored.iter().any(|&n| n < batch.seq_len), "the batch has padding");
    let fast = settings.forward_window(&net, batch.clone(), None, &mut ClassCursors::stream(), None);

    let [rows, seq_len, _] = batch.inputs.dims();
    let scored: Vec<i32> = batch.scored.iter().map(|&n| n as i32).collect();
    let pad = Tensor::<1, Int>::arange(0..seq_len as i64, &device).reshape([1, seq_len]).expand([rows, seq_len]).greater_equal(
        Tensor::<1, Int>::from_ints(scored.as_slice(), &device).reshape([rows, 1]).expand([rows, seq_len]),
    );
    let (logits, _, routing) = net.forward_opened(batch.inputs.clone(), settings.hnet_options.clone(), Some(pad));
    for (s, stage) in routing.iter().enumerate() {
        let kept: Vec<bool> = stage.kept_bs.clone().into_data().try_into_vec_as().unwrap();
        assert!(kept.iter().any(|&k| k) && kept.iter().any(|&k| !k), "stage {s} keeps {kept:?}");
    }
    let general = lm_output(logits, batch.inputs.clone(), batch.targets.clone(), &batch.scored);
    assert_close(logits_of(&fast.output, rows), logits_of(&general, rows), "the logits");
    assert_close(fast.output.loss, general.loss, "the LM loss");
}

/// The options of a forward from fresh caches set `read_kv_cache = false` in
/// both halves (the fast path). They keep the scan options of each
/// half. The equality test above cannot see the path, because both paths give
/// the same logits from fresh caches.
#[test]
fn the_fresh_options_take_the_fast_path_in_both_halves() {
    let mut settings = tiny_settings(2);
    let scan = |chunk_len| MambaScanOptions::Mamba3(Mamba3ScanOptions::new(Default::default()).with_chunk_len(chunk_len));
    settings.hnet_options.0.0 = scan(Some(4));
    settings.hnet_options.1.0 = scan(Some(8));
    let chunk_len = |options: &MambaScanOptions| match options {
        MambaScanOptions::Mamba3(options) => options.chunk_len,
        _ => panic!("the scan options of this test are Mamba-3 options"),
    };
    let ((stage_scan, stage_attention), (main_scan, main_attention)) = settings.fresh_options();
    assert!(!stage_attention.read_kv_cache && !main_attention.read_kv_cache);
    assert_eq!((chunk_len(&stage_scan), chunk_len(&main_scan)), (Some(4), Some(8)));
    let ((_, stage_general), (_, main_general)) = &settings.hnet_options;
    assert!(stage_general.read_kv_cache && main_general.read_kv_cache, "the carried caches read the KV cache");
}

/// A story in two windows through the carried caches gives the logits of the
/// story in one window. The second window runs the general path of attention,
/// so it reads the KV pairs of the first window.
#[test]
fn a_story_in_two_windows_gives_the_logits_of_one_window() {
    let device = test_device();
    device.seed(5);
    let net = tiny_hybrid_config().model.init(&device);
    let settings = tiny_settings(2);
    // 17 characters each: 16 scored positions, 2 windows of 8.
    let texts = ["Tom saw a big dog", "Mia ran to a cat."];
    let mut class = ClassCursors::stream();
    let whole = settings.forward_window(&net, stories_batch(&texts, 16), None, &mut class, None);
    let windows = stories_batch(&texts, 8);
    assert_eq!(windows.num_windows(), 2);
    let first = settings.forward_window(&net, windows.window(0), None, &mut class, None);
    let second = settings.forward_window(&net, windows.window(1), Some(first.caches), &mut class, None);
    let split = Tensor::cat(vec![logits_of(&first.output, 2), logits_of(&second.output, 2)], 1);
    assert_close(split, logits_of(&whole.output, 2), "two windows and one window");
}

/// The attention capacity check of a training run panics on a hybrid config whose `c`
/// or `L` is less than the longest training sequence. The message names the
/// stack, the real layer, the two values and `--attn-capacity`.
/// `set_attention_capacity` (`--attn-capacity`) lifts it.
///
/// The longest sequence is the start embeddings and the characters, rounded up
/// to `chunk_multiple`. A bucket of 40 characters gives `40 + 2 → 44`. With
/// no bucketing, 3 windows of 16 characters give `48 + 2 → 52`.
#[test]
fn the_training_capacity_check_names_the_layer_and_attn_capacity_lifts_it() {
    let device = test_device();
    let mut training = crate::training_recipe(crate::OptimizerKind::MuonAdamW, burn::tensor::DType::F32);
    training.bucketing = Some(Bucketing::new(vec![16, 40], 100));
    training.sample_chars = 8;
    let check = |config: &HNetStoriesConfig, training: &TinyStoriesConfig| {
        let net = config.model.init(&device);
        catch_unwind(AssertUnwindSafe(|| check_training_capacity(&net, training)))
            .err()
            .map(|payload| panic_text(&*payload).expect("the panic has a text"))
    };

    let mut config = tiny_hybrid_config();
    let text = check(&config, &training).expect("c = 32 is less than 44");
    for word in ["the encoder of stage 0, real layer 1", "c = 32", "L = 32", "--attn-capacity 44"] {
        assert!(text.contains(word), "the message does not name {word:?}: {text}");
    }
    config.set_attention_capacity(44);
    assert_eq!(check(&config, &training), None);

    training.bucketing = None;
    (training.seq_len, training.run_len) = (16, 3);
    let text = check(&config, &training).expect("the KV cache of a run of 3 windows holds 50 pairs");
    assert!(text.contains("--attn-capacity 52"), "{text}");
    config.set_attention_capacity(52);
    assert_eq!(check(&config, &training), None);

    // `L` less than a window, with a large `c`.
    training.run_len = 1;
    config.model.main_blocks[1] = tiny_attention(64, 16);
    let text = check(&config, &training).expect("L = 16 is less than 20");
    assert!(text.contains("the main stack, real layer 1") && text.contains("L = 16"), "{text}");

    // A config with no attention layer passes.
    assert_eq!(check(&model_config(&parse_model_flags(&[])), &training), None);
}

/// `c` and `L` are fields of the spec, not parameters. The test loads a
/// checkpoint of a network with `c = L = 32` into the network of a config with
/// `--attn-capacity 64`. Then the fresh caches of each attention layer have 64
/// slots and 64 rotary rows. The parameters come from the checkpoint.
#[test]
fn attn_capacity_reaches_the_fresh_caches_after_a_load() {
    let device = test_device();
    device.seed(5);
    // A parameter of Burn draws its value at its first read. So the test reads
    // the weight before the record takes it.
    let query = |net: &MambaHybridHNetVocabNet| match &net.hnet.main.layers.real_layers[1].block {
        EitherBlock::Right(attention) => attention.core.query.weight.val(),
        EitherBlock::Left(_) => panic!("real layer 1 of the main stack is an attention layer"),
    };
    let saved = tiny_hybrid_config().model.init(&device);
    let want = query(&saved);
    let mut config = tiny_hybrid_config();
    config.set_attention_capacity(64);
    device.seed(6);
    let loaded = config.model.init(&device).load_record(saved.into_record());
    assert_close(query(&loaded), want, "a weight of the checkpoint");

    let caches = loaded.hnet.fresh_caches(1, &device);
    let stage_caches = caches.stages.into_iter().flat_map(|stage| stage.encoder.into_iter().chain(stage.decoder));
    let attention: Vec<_> = stage_caches
        .chain(caches.main)
        .filter_map(|cache| match cache {
            EitherCache::Right(cache) => Some(cache),
            EitherCache::Left(_) => None,
        })
        .collect();
    // 2 stages × 2 stacks, and the main stack applies its attention layer once.
    assert_eq!(attention.len(), 5);
    for cache in attention {
        assert_eq!((cache.k_bhcd.dims()[2], cache.rope_blw2.dims()[1]), (64, 64));
    }
}

/// Each parameter of a stack takes the learning rate of that stack: `λˢ` for
/// stage `s`, `λᴹ` for the main stack. That includes the attention layers,
/// whose paths hold the `Right` segment after the prefix of the stack.
#[test]
fn each_attention_layer_takes_the_learning_rate_of_its_stack() {
    let device = test_device();
    let net = tiny_hybrid_config().model.init(&device);
    let mut settings = tiny_settings(2);
    settings.lr_multipliers = vec![1.0, 2.0, 3.0];
    let rates = settings.learning_rates(1.0);
    let mut params = ParamPaths::default();
    net.visit(&mut params);
    let mut attention = 0;
    for (id, path) in params.params {
        let want = match () {
            _ if path.starts_with("hnet.stages.1.") => 2.0,
            _ if path.starts_with("hnet.main.") => 3.0,
            _ => 1.0,
        };
        assert_eq!(rates.lr_from_param(id, Some(&path)), want, "the learning rate of {path}");
        attention += usize::from(path.contains(".block.Right.core.query.weight"));
    }
    assert_eq!(attention, 5, "the query weight of each attention layer");
}

/// The id and the path of each float parameter of a module.
#[derive(Default)]
struct ParamPaths {
    path: Vec<String>,
    params: Vec<(ParamId, String)>,
}

impl ModuleVisitor for ParamPaths {
    fn enter_module(&mut self, name: &str, _container_type: &str) {
        self.path.push(name.to_string());
    }
    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.path.pop();
    }
    fn visit_float<const N: usize>(&mut self, param: &Param<Tensor<N>>) {
        self.params.push((param.id, self.path.join(".")));
    }
}

/// The routing flags override the defaults on every stage. `Start` mode
/// defaults to the `Cosine` router and never forces an end on the start
/// embeddings. The sizes stay those of the search.
#[test]
fn routing_flags_override_the_routing_of_every_stage() {
    let device = test_device();

    let start = parse_model_flags(&["--routing-mode", "start"]);
    assert_eq!((start.routing_mode, start.router_kind), (RoutingMode::Start, RouterKind::Cosine));
    assert!(start.learnable_init_smooth && !start.force_end_on_start);

    let start_cosine = parse_model_flags(&["--routing-mode", "start", "--router-kind", "cosine"]);
    assert_eq!(start_cosine, start);
    let config = model_config(&start_cosine);
    let parsed = json_round_trip(&config);
    for stage in &parsed.model.shape.hnet.stages {
        assert_eq!((stage.routing_mode, stage.router_kind), (RoutingMode::Start, RouterKind::Cosine));
    }
    assert!(!parsed.model.shape.force_end_on_start);
    assert_eq!(parsed.model.init(&device).num_params(), config.model.init(&device).num_params());

    let end_pred = parse_model_flags(&[
        "--stages",
        "1",
        "--router-kind",
        "predictor",
        "--no-learnable-init-smooth",
        "--no-force-end-on-start",
    ]);
    assert_eq!(
        end_pred,
        ModelFlags {
            stages: 1,
            routing_mode: RoutingMode::End,
            router_kind: RouterKind::Predictor,
            learnable_init_smooth: false,
            force_end_on_start: false,
        }
    );
    let parsed = json_round_trip(&model_config(&end_pred));
    let stage = &parsed.model.shape.hnet.stages[0];
    assert_eq!(stage.router_kind, RouterKind::Predictor);
    assert!(!stage.learnable_init_smooth && !parsed.model.shape.force_end_on_start);
}

/// The recipe of a new run is that of the search. It has Muon + AdamW and the
/// length buckets. Its LR schedule is a warmup, `4·10⁻³`, `10⁻³`, then a
/// cosine to the floor before `TRAINING_STEPS`.
#[test]
fn training_recipe_matches_the_search() {
    let config = crate::training_recipe(crate::OptimizerKind::MuonAdamW, burn::tensor::DType::F32);
    assert_eq!(config.training.optimizer.kind(), crate::OptimizerKind::MuonAdamW);
    let bucketing = config.bucketing.as_ref().expect("the recipe buckets the stories");
    assert_eq!((bucketing.buckets.as_slice(), bucketing.batch_chars), (&[1024, 1536, 2048, 3072, 4160][..], 7450));
    assert!(config.pack.is_none());
    let lr = |step| config.training.lr.get_lr(step);
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-12 * b.abs().max(1e-12);
    for (step, want) in [(64, 2e-3), (128, 4e-3), (4629, 4e-3), (4630, 1e-3), (8000, 1e-3), (9440, 1e-5)] {
        assert!(close(lr(step), want), "lr({step}) = {}, want {want}", lr(step));
    }
    assert!(close(lr(crate::TRAINING_STEPS - 1), 1e-5));
}

/// Invalid routing flag values and incompatible combinations panic on parse.
#[test]
fn invalid_routing_flags_panic() {
    for bad in [
        &["--routing-mode", "start", "--router-kind", "predictor"][..],
        &["--routing-mode", "start", "--router-kind", "mlp-predictor"][..],
        &["--stages", "3"][..],
        &["--routing-mode", "invalid"][..],
        &["--router-kind", "invalid"][..],
    ] {
        assert!(catch_unwind(|| parse_model_flags(bad)).is_err(), "expected panic for {bad:?}");
    }
}

/// `Lines` units keep each `\n` and skip empty lines. `Sentences` units run
/// from the key to the end of the sentence, plus the space after it.
#[test]
fn phrase_units_cut_lines_and_key_sentences() {
    let lines = "ab.\ncd.\n\nef";
    let cut: Vec<&str> = phrase_units(lines, PhraseUnits::Lines).into_iter().map(|r| &lines[r]).collect();
    assert_eq!(cut, ["ab.\n", "cd.\n", "ef"]);

    let text = "One day, the bird sang. Mia ran. Then the bird sang loud! The bird sang";
    let cut: Vec<&str> =
        phrase_units(text, PhraseUnits::Sentences("bird sang")).into_iter().map(|r| &text[r]).collect();
    assert_eq!(cut, ["bird sang. ", "bird sang loud! ", "bird sang"]);
}

/// A name occurrence is a whole word: `Tim` does not match inside `Timmy`.
#[test]
fn word_occurrences_match_whole_words() {
    assert_eq!(word_occurrences("Tim met Timmy. Tim's hat. ATim", "Tim"), [0, 15]);
}

/// A key of several words matches where its words follow each other as whole
/// words, with one space between them. It does not match inside a longer word
/// (`Bayside`, `ANew`), across a sentence end (`Borvexila. Bay`) or across two
/// spaces.
#[test]
fn word_occurrences_match_whole_word_keys_of_several_words() {
    let text = "New Borvexila Bay. At New Borvexila Bayside, ANew Borvexila Bay, New Borvexila. Bay and \
                New  Borvexila Bay ran to New Borvexila Bay!";
    assert_eq!(word_occurrences(text, "New Borvexila Bay"), [0, 114]);
}

/// The 3 multi-word probe stories have 400 to 700 characters. Each holds its
/// key (3 words or more) at least 6 times. At least 2 mentions are inside a
/// sentence: the last character before the mention (spaces excluded) is not
/// `.`, `!` or `?`.
#[test]
fn multiword_probe_stories_repeat_their_key_inside_sentences() {
    let multiword: Vec<_> = CHUNK_PROBE_STORIES.iter().filter(|s| s.0.starts_with("ts_multiword_")).collect();
    let labels: Vec<&str> = multiword.iter().map(|s| s.0).collect();
    assert_eq!(labels, ["ts_multiword_place", "ts_multiword_title", "ts_multiword_thing"]);
    for &&(label, text, keys) in &multiword {
        assert!((400..=700).contains(&text.len()), "{label}: {} characters", text.len());
        assert_eq!(keys.len(), 1, "{label}");
        let key = keys[0];
        assert!(key.split(' ').count() >= 3, "{label}: {key:?}");
        let mentions = word_occurrences(text, key);
        // The rule of the ticket. `repeated_names` also counts `"` and `\n`
        // as a sentence start, and this test does not need them.
        let inside = mentions.iter().filter(|&&start| {
            let before = text.as_bytes()[..start].iter().rev().find(|&&b| b != b' ');
            before.is_some_and(|b| !matches!(b, b'.' | b'!' | b'?'))
        });
        assert!(mentions.len() >= 6, "{label}: {} mentions of {key:?}", mentions.len());
        assert!(inside.count() >= 2, "{label}: fewer than 2 mentions of {key:?} inside a sentence");
    }
}

/// `repeated_names` keeps a name with enough mentions inside sentences. It
/// drops words that start sentences (`She`), words that also occur in lower
/// case (`The`), and words with too few mentions.
#[test]
fn repeated_names_select_character_names() {
    let story = "Mia had a cat named Bob. She loved Bob. The cat saw Mia. Then Bob ran to Mia. \
                 She said, \"Bob!\" The end. Mia and Bob hid in the box. She hugged Mia.";
    // Mentions: Bob 5 (4 inside sentences), Mia 5 (3 inside), She 3 (0 inside),
    // The 2 (also as `the`).
    assert_eq!(repeated_names(story, 5), [("Bob".to_owned(), 5), ("Mia".to_owned(), 5)]);
    assert_eq!(repeated_names(story, 6), Vec::<(String, usize)>::new());
}

/// `valid_probe_picks` puts the longest names first and keeps each name once.
#[test]
fn valid_probe_picks_prefer_long_distinct_names() {
    let story = |name: &str| format!("{name} ran. I saw {name}. We met {name}. Go to {name}. Hi {name}.");
    let stories = vec![story("Tom"), story("Clementine"), story("Tom"), "No names here.".to_owned(), story("Lily")];
    let picks = valid_probe_picks(&stories, 2);
    assert_eq!(picks, [(1, "Clementine".to_owned(), 5), (4, "Lily".to_owned(), 5)]);
    let picks = valid_probe_picks(&stories, 10);
    assert_eq!(picks.iter().map(|p| p.0).collect::<Vec<_>>(), [1, 4, 0]);
}

/// `ProbeRouting` counts the kept positions of a range. It counts the
/// boundaries inside a word, but not on its last character in `End` mode. It
/// marks `┆` for stage 0 only and `│` for stage 1.
#[test]
fn probe_routing_counts_and_marks_end_mode() {
    // "ab cd " with stage 0 keeping `a`, ` ` (2) and ` ` (5), and stage 1
    // keeping the last space only.
    let r = ProbeRouting {
        chars: "ab cd ".chars().map(String::from).collect(),
        modes: vec![RoutingMode::End, RoutingMode::End],
        kept: vec![
            vec![true, false, true, false, false, true],
            vec![false, false, false, false, false, true],
        ],
        prob: vec![vec![None; 6]; 2],
        bits: vec![0.0; 6],
    };
    assert_eq!(r.render(0..6), "a┆b ┆cd │");
    assert_eq!((r.kept_in(0, 0..6), r.kept_in(1, 0..6)), (3, 1));
    // The word `ab` (0..2): stage 0 cuts it after `a`. The word `cd` (3..5):
    // no stage cuts it.
    assert_eq!((r.splits_in(0, 0..2), r.splits_in(0, 3..5), r.splits_in(1, 0..2)), (1, 0, 0));
}

/// `name_spans` and `unit_spans` give positions, not byte offsets, when a
/// position has more than one byte (`½` has 2). `splits_in` gives 0 for a
/// range of 0 or 1 positions, also at position 0 in `End` mode.
#[test]
fn probe_routing_spans_are_positions_and_short_ranges_have_no_splits() {
    let routing = |text: &[&str], modes: Vec<RoutingMode>| ProbeRouting {
        chars: text.iter().map(|c| c.to_string()).collect(),
        kept: vec![vec![true; text.len()]; modes.len()],
        prob: vec![vec![None; text.len()]; modes.len()],
        bits: vec![0.0; text.len()],
        modes,
    };
    let r = routing(&["½", "B", "o", "b", " ", "a", " ", "B", "o", "b", "."], vec![RoutingMode::End]);
    assert_eq!(r.name_spans("Bob"), [1..4, 7..10]);
    let r = routing(&["½", "a", "\n", "b", "\n"], vec![RoutingMode::End, RoutingMode::Start]);
    assert_eq!(r.unit_spans(PhraseUnits::Lines), [0..3, 3..5]);
    for stage in 0..2 {
        assert_eq!([r.splits_in(stage, 0..0), r.splits_in(stage, 0..1), r.splits_in(stage, 4..5)], [0, 0, 0]);
    }
    // Each stage keeps every position: a 3-position word has 2 inner boundaries.
    assert_eq!([r.splits_in(0, 0..3), r.splits_in(1, 0..3)], [2, 2]);
}

/// `name_spans` of a key of several words gives the position range of each
/// mention. On the first mention, cut as `New␣│B┆orvexila␣│Bay│`, `splits_in`
/// in `End` mode counts the cuts after the two inner spaces (and the stage-0
/// cut after `B`). The cut after `Bay` does not count.
#[test]
fn probe_routing_spans_of_a_key_of_several_words_count_the_inner_cuts() {
    let text = "½New Borvexila Bay and New Borvexila Bay.";
    let chars: Vec<String> = text.chars().map(String::from).collect();
    let n = chars.len();
    let mut kept = vec![vec![false; n]; 2];
    // Stage 1 keeps the space after `New` (4), the space after `Borvexila` (14)
    // and the `y` of `Bay` (17). Stage 0 keeps them and the `B` of `Borvexila`.
    for p in [4, 14, 17] {
        kept[1][p] = true;
    }
    kept[0] = kept[1].clone();
    kept[0][5] = true;
    let r = ProbeRouting { chars, modes: vec![RoutingMode::End; 2], kept, prob: vec![vec![None; n]; 2], bits: vec![0.0; n] };
    assert_eq!(r.name_spans("New Borvexila Bay"), [1..18, 23..40]);
    assert_eq!(r.render(1..18), "New │B┆orvexila │Bay│");
    assert_eq!([r.splits_in(0, 1..18), r.splits_in(1, 1..18)], [3, 2]);
    assert_eq!([r.splits_in(0, 23..40), r.splits_in(1, 23..40)], [0, 0]);
}

/// The value of `key=` in `line`, up to the first character of `stops`.
fn field<'a>(line: &'a str, key: &str, stops: &[char]) -> &'a str {
    let (_, rest) = line.split_once(key).unwrap_or_else(|| panic!("no {key:?} in {line:?}"));
    rest.split(stops).next().unwrap()
}

/// The values of the list `bits=[a, b, …]` at the end of `line`.
fn bits_list_of(line: &str) -> Vec<f64> {
    let (_, rest) = line.rsplit_once(" bits=[").unwrap_or_else(|| panic!("no bits list in {line:?}"));
    let list = rest.strip_suffix(']').unwrap_or_else(|| panic!("the bits list ends {line:?}"));
    list.split(", ").map(|b| b.parse().unwrap()).collect()
}

/// The bits of each character of a probe text agree with the validation loss
/// (`lm_output`) of the text, on a small hybrid H-Net with start embeddings:
///
/// - The sum of the first `k + 1` bits is the loss of `lm_output` over its
///   first `k + 1` scored positions. So character `t` has the loss of the
///   readout before it.
/// - The mean of all the bits is the loss of the validation window.
///
/// The mention lines and the unit lines give the mean bits of each span. The
/// bits of a mention are in its parenthesis, and its probability list stays
/// the last item of the line.
#[test]
fn probe_bits_are_the_validation_loss_of_each_character() {
    let device = test_device();
    device.seed(5);
    let net = tiny_hybrid_config().model.init(&device);
    let settings = tiny_settings(2);
    let text = "Bob ran. Bob sat. Bob hid.";
    let n = text.len();
    let r = ProbeRouting::route(&net, &settings, &device, text);
    assert_eq!(r.bits.len(), n);
    assert!(r.bits.iter().all(|b| b.is_finite() && *b > 0.0), "bits {:?}", r.bits);

    // One window of `n − 1` scored positions. `lm_output` also scores the
    // first character, from the last start embedding.
    let batch = stories_batch(&[text], n - 1);
    assert_eq!((batch.num_windows(), batch.scored.as_slice()), (1, [n - 1].as_slice()));
    let (logits, _, _) = net.forward_opened(batch.inputs.clone(), settings.fresh_options(), None);
    let ln2 = std::f64::consts::LN_2;
    let want: Vec<f32> = (0..n)
        .map(|k| {
            let output = lm_output(logits.clone(), batch.inputs.clone(), batch.targets.clone(), &[k]);
            let loss: Vec<f64> = output.loss.into_data().try_into_vec_as().unwrap();
            ((k + 1) as f64 * loss[0] / ln2) as f32
        })
        .collect();
    let got: Vec<f32> = r.bits.iter().scan(0.0, |sum, b| {
        *sum += b;
        Some(*sum as f32)
    }).collect();
    let tensor = |v: &[f32]| Tensor::<1>::from_floats(v, &device);
    assert_close(tensor(&got), tensor(&want), "the summed bits of each prefix");
    let window = settings.forward_window(&net, batch, None, &mut ClassCursors::stream(), None);
    let mean = r.mean_bits(0..n) * ln2;
    assert_close(Tensor::<1>::from_floats([mean as f32], &device), window.output.loss, "the mean bits");

    let spans = r.name_spans("Bob");
    assert_eq!(spans, [0..3, 9..12, 18..21]);
    let lines = name_mention_lines(&r, "Bob");
    assert_eq!(lines.len(), 2 + spans.len());
    assert_eq!(lines[0], "  name=Bob:");
    for (k, span) in spans.iter().enumerate() {
        let line = &lines[1 + k];
        assert!(line.starts_with(&format!("    occ#{} [@", k + 1)), "{line:?}");
        let inside = field(line, "  (", &[')']);
        let items: Vec<&str> = inside.split(' ').collect();
        assert!(items.len() == 3 && items[0].starts_with("s0_splits=") && items[1].starts_with("s1_splits="), "{line:?}");
        assert_eq!(items[2], format!("bits={:.3}", r.mean_bits(span.clone())));
        // The probability list is the last bracket of the line.
        assert!(line.ends_with(']') && line.rfind('[') > line.rfind(')'), "{line:?}");
    }
    let summary = lines.last().unwrap();
    assert!(summary.starts_with("    per occurrence: s0_splits=["), "{summary:?}");
    let want: Vec<f64> = spans.iter().map(|s| format!("{:.3}", r.mean_bits(s.clone())).parse().unwrap()).collect();
    assert_eq!(bits_list_of(summary), want);

    let units = r.unit_spans(PhraseUnits::Sentences("Bob "));
    assert_eq!(units, [0..9, 9..18, 18..26]);
    let lines = phrase_unit_lines(&r, &units);
    assert_eq!(lines.len(), 1 + units.len());
    for (k, unit) in units.iter().enumerate() {
        let line = &lines[k];
        assert!(line.starts_with(&format!("  unit#{} [@", k + 1)), "{line:?}");
        assert!(line.find("s1_chunks=") < line.find(" bits="), "{line:?}");
        let bits = field(line, " bits=", &[' ']);
        assert_eq!(bits, format!("{:.3}", r.mean_bits(unit.clone())));
        assert!(line.contains(&format!(" bits={bits}  \"")), "{line:?}");
    }
    let summary = lines.last().unwrap();
    assert!(summary.starts_with("    per unit: s0_chunks=["), "{summary:?}");
    let want: Vec<f64> = units.iter().map(|s| format!("{:.3}", r.mean_bits(s.clone())).parse().unwrap()).collect();
    assert_eq!(bits_list_of(summary), want);
    for line in name_mention_lines(&r, "Bob").iter().chain(&lines) {
        println!("{line}");
    }
}
