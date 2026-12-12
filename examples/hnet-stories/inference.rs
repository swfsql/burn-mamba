//! Sampling from the trained H-Net, the chunk view, the context-use measure
//! ([`context_use`]) and the long-story bits ([`long_stories`]).
//!
//! [`generate`] opens a story in one of two ways:
//!
//! 1. With no prompt, one [`prime`](MambaHNetVocabNet::prime) steps the start
//!    embeddings of the network. Their last output already gives the
//!    distribution of the first character.
//! 2. With a prompt, one [`forward_opened`](MambaHNetVocabNet::forward_opened)
//!    runs the start embeddings and the prompt chunkwise (the prefill).
//!
//! Each generated character then costs one [`step`](MambaHNetVocabNet::step):
//! O(state) per character. The decode loop is the shared
//! [`decode`](burn_stack::examples::tiny_stories::sample::decode). A masked
//! step runs the same launches at every call, so the loop can replay it from a
//! recording. A gathered step reads the decisions on the host, so it runs
//! eagerly.
//!
//! **The chunk view** (`-- --show-chunks`). `forward` from a cache equals
//! `step` unrolled, so the decisions of the decode are those of one `forward`
//! over the finished story. [`show_chunks`] runs that `forward` and marks each
//! kept position: before the character in `Start` mode and after it in `End`
//! mode.

use crate::AppArgs;
use crate::dataset::{VOCAB, pair};
use crate::model::HNetStoriesConfig;
use crate::training::Settings;
use burn::prelude::*;
use burn_mamba::prelude::MambaHNetVocabNet;
use burn_stack::examples::tiny_stories::sample::decode;
use burn_stack::modules::hnet::{RoutingMode, StepMode};
use burn_stack::utils::ClassCursors;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Load the trained H-Net and measure its context use over the first
/// `n_stories` validation stories, `batch` sequences per `forward` (see
/// [`crate::common::context`]). Each sequence opens with the start embeddings
/// (one `forward_opened`), as the validation scores the first window of a
/// story. The start embeddings are the lead positions of the measure.
pub fn context_use(
    model_config: HNetStoriesConfig,
    device: Device,
    app_args: &AppArgs,
    settings: &Settings,
    n_stories: usize,
    batch: usize,
) {
    let model: MambaHNetVocabNet = app_args
        .load_model(&model_config, &device)
        .expect("no trained model in the artifacts directory: train first (--training)");
    let logits_of = |x: Tensor<3, Int>| model.forward_opened(x, settings.scan_options.clone(), None).0;
    crate::common::context::context_use(&logits_of, &device, &app_args.artifacts_path, n_stories, batch);
}

/// Load the trained H-Net and score the long validation stories and the first
/// `valid_stories` validation stories over their whole length, `batch`
/// stories per `forward` (see [`crate::common::long_stories`]). Each story
/// opens with the start embeddings, as in [`context_use`].
pub fn long_stories(
    model_config: HNetStoriesConfig,
    device: Device,
    app_args: &AppArgs,
    settings: &Settings,
    valid_stories: usize,
    batch: usize,
) {
    let model: MambaHNetVocabNet = app_args
        .load_model(&model_config, &device)
        .expect("no trained model in the artifacts directory: train first (--training)");
    let logits_of = |x: Tensor<3, Int>| model.forward_opened(x, settings.scan_options.clone(), None).0;
    let artifacts = &app_args.artifacts_path;
    crate::common::long_stories::long_stories(&logits_of, &device, artifacts, valid_stories, batch);
}

/// Temperatures sampled by [`infer`], from near-greedy to loose.
const TEMPERATURES: &[f64] = &[0.5, 0.8, 1.0];

/// Characters generated per sample by [`infer`].
const SAMPLE_CHARS: usize = 600;

/// Prompts that [`infer`] continues without a `--prompt` flag.
const PROMPTS: &[&str] = &[
    "Once upon a time, there was a little girl named Lily. She",
    "Tom and his dog went to the park. They",
];

/// The temperature of the prompted continuations without a `--temperature`
/// flag.
pub const PROMPT_TEMPERATURE: f64 = 0.8;

/// The prompted continuations of [`infer`] (`--prompt`, `--continuations`,
/// `--temperature`).
pub struct Prompting {
    /// The prompts. Empty selects [`PROMPTS`].
    pub prompts: Vec<String>,
    /// The continuations of each prompt, each with its own seed.
    pub continuations: usize,
    /// The sampling temperature of the continuations.
    pub temperature: f64,
}

/// Load the trained H-Net and print one story per temperature, plus one
/// continuation of each prompt.
pub fn infer(
    model_config: HNetStoriesConfig,
    device: Device,
    app_args: &AppArgs,
    settings: &Settings,
    prompting: &Prompting,
) {
    let model: MambaHNetVocabNet = app_args
        .load_model(&model_config, &device)
        .expect("no trained model in the artifacts directory: train first (--training)");
    for (i, &temperature) in TEMPERATURES.iter().enumerate() {
        let story = generate(&model, settings, &device, None, SAMPLE_CHARS, temperature, i as u64);
        println!("--- story (temperature {temperature}) ---\n{story}\n");
    }
    let prompts: Vec<String> = match prompting.prompts.is_empty() {
        true => PROMPTS.iter().map(|p| p.to_string()).collect(),
        false => prompting.prompts.clone(),
    };
    for (i, prompt) in prompts.iter().enumerate() {
        for c in 0..prompting.continuations {
            let seed = 100 + (i * prompting.continuations + c) as u64;
            let text = generate(&model, settings, &device, Some(prompt), SAMPLE_CHARS, prompting.temperature, seed);
            println!("--- continuation {c} of prompt {i} (temperature {}) ---\n{prompt}{text}\n", prompting.temperature);
        }
    }
}

/// Sample `n_chars` characters of one story, after `prompt` when there is one.
/// Returns only the generated characters (with the chunk marks of
/// [`show_chunks`] under `--show-chunks`).
pub fn generate(
    model: &MambaHNetVocabNet,
    settings: &Settings,
    device: &Device,
    prompt: Option<&str>,
    n_chars: usize,
    temperature: f64,
    seed: u64,
) -> String {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let prompt_tokens = prompt.map(|p| VOCAB.encode_cased(p)).unwrap_or_default();
    let (logits, caches) = match prompt {
        None => model.prime(1, settings.step_mode).expect("the network has no start embeddings. Pass a prompt."),
        Some(prompt) => {
            assert!(!prompt_tokens.is_empty(), "the prompt has no character inside the alphabet: {prompt:?}");
            let (logits, caches, _) =
                model.forward_opened(tokens(&prompt_tokens, device), settings.scan_options.clone(), None);
            let last = logits.dims()[1] - 1;
            (logits.narrow(1, last, 1).squeeze_dim::<2>(1), caches)
        }
    };
    let capture = settings.capture && settings.step_mode == StepMode::Masked;
    // SAFETY: `step` reads only `model` (borrowed for the whole call) and its
    // arguments, so every buffer that a captured step reads stays the same.
    let text = unsafe {
        decode(
            device,
            logits,
            caches,
            ClassCursors::stream(),
            n_chars,
            temperature,
            &mut rng,
            capture,
            |token, caches, _class| {
                let (logits, caches, _) = model.step(token, Some(caches), settings.step_mode);
                (logits, caches)
            },
        )
    };
    match settings.show_chunks {
        true => show_chunks(model, settings, device, &prompt_tokens, &text),
        false => text,
    }
}

/// The pairs `[1, len, 2]` of `tokens`.
fn tokens(tokens: &[u8], device: &Device) -> Tensor<3, Int> {
    let pairs: Vec<i32> = tokens.iter().flat_map(|&t| pair(t)).collect();
    Tensor::<1, Int>::from_ints(pairs.as_slice(), device).reshape([1, tokens.len(), 2])
}

/// `text` (generated after `prompt_tokens`), with a mark at each kept
/// position. Stages in `Start` mode mark before the character (chunk start),
/// and stages in `End` mode mark after it (chunk end). The mark is `|` for one
/// stage, `‖` for two stages, and `⦀` for deeper stacks.
///
/// It runs one `forward_opened` over the start embeddings, the prompt and the
/// text. Stage `s + 1` routes the positions that stage `s` kept.
pub fn show_chunks(
    model: &MambaHNetVocabNet,
    settings: &Settings,
    device: &Device,
    prompt_tokens: &[u8],
    text: &str,
) -> String {
    let text_tokens = VOCAB.encode_cased(text);
    let all: Vec<u8> = prompt_tokens.iter().chain(&text_tokens).copied().collect();
    if all.is_empty() {
        return String::new();
    }
    let (_, _, routing) = model.forward_opened(tokens(&all, device), settings.scan_options.clone(), None);
    let n_start = model.n_start();
    // The positions (of the whole opened sequence) that each stage routes.
    let mut positions: Vec<usize> = (0..n_start + all.len()).collect();
    let mut start_depth = vec![0usize; positions.len()];
    let mut end_depth = vec![0usize; positions.len()];
    for (stage, r) in model.hnet.stages.iter().zip(&routing) {
        let kept: Vec<bool> = r.kept_bs.clone().int().into_data().iter::<i64>().map(|v| v != 0).collect();
        positions = positions.iter().zip(&kept).filter(|(_, b)| **b).map(|(&p, _)| p).collect();
        let depth = match stage.routing_mode {
            RoutingMode::Start => &mut start_depth,
            RoutingMode::End => &mut end_depth,
        };
        for &p in &positions {
            depth[p] += 1;
        }
    }
    let push_mark = |out: &mut String, d: usize| match d {
        0 => {}
        1 => out.push('|'),
        2 => out.push('‖'),
        _ => out.push('⦀'),
    };
    let mut out = String::new();
    for (i, &token) in text_tokens.iter().enumerate() {
        let idx = n_start + prompt_tokens.len() + i;
        push_mark(&mut out, start_depth[idx]);
        out.push_str(&VOCAB.decode(&[token]));
        push_mark(&mut out, end_depth[idx]);
    }
    out
}

/// Built-in probe stories for testing in-context tokenization of repeated names
/// (both TinyStories-style novel names and Cartesia's Fig 11 example).
const CHUNK_PROBE_STORIES: &[(&str, &str, &[&str])] = &[
    (
        "ts_borvexila",
        "Once upon a time, there was a little girl named Borvexila. Borvexila loved to play in the sunny garden. One day, Borvexila found a shiny blue ball under a big tree. Borvexila picked up the ball and ran to show her mom. Her mom smiled at Borvexila and said they could play together. Borvexila was very happy.",
        &["Borvexila"],
    ),
    (
        "ts_mipralune",
        "Once upon a time, there was a small bear named Mipralune. Mipralune lived in a cozy cave near the river. Every morning, Mipralune went to look for sweet berries. One day, Mipralune met a friendly rabbit in the woods. The rabbit asked Mipralune to share the berries. Mipralune was happy to share with the rabbit.",
        &["Mipralune"],
    ),
    (
        "cartesia_borvexila",
        "Here is the borvexila. I found a borvexila near the door. The borvexila was blue. I had never seen a borvexila before. Here is the borvexila.",
        &["borvexila"],
    ),
    (
        "ts_dual_names",
        "Once upon a time, a boy named Velnorith had a little dog named Krixel. Velnorith and Krixel liked to walk to the park. At the park, Krixel chased a red butterfly while Velnorith laughed. Then Velnorith threw a stick and Krixel brought it back. Velnorith hugged Krixel and they walked home together.",
        &["Velnorith", "Krixel"],
    ),
    (
        "ts_bartholomew",
        "Once upon a time, there was a kind boy named Bartholomew. Bartholomew had a red kite that flew high in the sky. One windy day, Bartholomew took his kite to the big hill. Bartholomew ran fast and watched the kite dance in the clouds. His friends cheered for Bartholomew because he was so good at flying it. Bartholomew smiled and shared his kite with everyone.",
        &["Bartholomew"],
    ),
    (
        "ts_lily_common",
        "Once upon a time, there was a little girl named Lily. Lily liked to paint pictures of flowers. One day, Lily painted a big yellow sun and gave it to her dad. Her dad hugged Lily and put the picture on the wall. Lily felt proud and happy.",
        &["Lily"],
    ),
];

/// Inspect stage-0 and stage-1 chunking, per-character probabilities, and
/// repeated-name grouping on built-in probe stories.
pub fn chunk_probe(
    model_config: HNetStoriesConfig,
    device: Device,
    app_args: &AppArgs,
    settings: &Settings,
) {
    let model: MambaHNetVocabNet = app_args
        .load_model(&model_config, &device)
        .expect("no trained model in the artifacts directory: train first (--training)");
    let n_stages = model.hnet.stages.len();
    let n_start = model.n_start();

    for &(label, text, names) in CHUNK_PROBE_STORIES {
        let text_tokens = VOCAB.encode_cased(text);
        let decoded: Vec<String> = text_tokens.iter().map(|&t| VOCAB.decode(&[t])).collect();
        let len = text_tokens.len();
        let (_, _, routing) = model.forward_opened(tokens(&text_tokens, &device), settings.scan_options.clone(), None);

        // Track per-stage kept flags and probabilities mapped back to the full
        // opened sequence `[0 .. n_start + len)`.
        let total_len = n_start + len;
        let mut stage_kept: Vec<Vec<bool>> = vec![vec![false; total_len]; n_stages];
        let mut stage_prob: Vec<Vec<Option<f32>>> = vec![vec![None; total_len]; n_stages];
        let mut positions: Vec<usize> = (0..total_len).collect();
        for (s, r) in routing.iter().enumerate() {
            let kept: Vec<bool> = r.kept_bs.clone().int().into_data().iter::<i64>().map(|v| v != 0).collect();
            let probs: Vec<f32> = r.prob_bs.clone().into_data().iter::<f32>().collect();
            let mut next_pos = Vec::new();
            for ((&pos, &k), &p) in positions.iter().zip(&kept).zip(&probs) {
                stage_prob[s][pos] = Some(p);
                if k {
                    stage_kept[s][pos] = true;
                    next_pos.push(pos);
                }
            }
            positions = next_pos;
        }

        // Count kept positions inside the story text (excluding start embeddings).
        let text_counts: Vec<usize> = (0..n_stages)
            .map(|s| stage_kept[s][n_start..].iter().filter(|&&b| b).count())
            .collect();
        let counts_str: Vec<String> = text_counts
            .iter()
            .enumerate()
            .map(|(s, &c)| {
                let ratio = if c > 0 { format!("{:.2}", len as f64 / c as f64) } else { "inf".into() };
                format!("s{s}={c} ({ratio} ch/chk)")
            })
            .collect();

        // Render segmented text (Cartesia notation: `┆` stage-0 only, `│` stage-1+).
        let mut rendered = String::new();
        for (i, ch) in decoded.iter().enumerate() {
            let idx = n_start + i;
            let mut start_d = 0usize;
            let mut end_d = 0usize;
            for (s, stage) in model.hnet.stages.iter().enumerate() {
                if stage_kept[s][idx] {
                    match stage.routing_mode {
                        RoutingMode::Start => start_d += 1,
                        RoutingMode::End => end_d += 1,
                    }
                }
            }
            match start_d {
                0 => {}
                1 => rendered.push('┆'),
                _ => rendered.push('│'),
            }
            rendered.push_str(ch);
            match end_d {
                0 => {}
                1 => rendered.push('┆'),
                _ => rendered.push('│'),
            }
        }
        println!("=== chunk-probe: {label} ({len} chars; {}) ===", counts_str.join(", "));
        println!("{rendered}");

        // Analyze each target name's occurrences in the decoded text.
        let full_decoded: String = decoded.concat();
        for &name in names {
            let mut search_from = 0usize;
            let mut occ = 0usize;
            println!("  name={name}:");
            while let Some(rel) = full_decoded[search_from..].find(name) {
                let start_char = search_from + rel;
                let end_char = start_char + name.len();
                occ += 1;
                // Count internal kept marks strictly inside the name (excluding
                // the last char in End mode, or excluding the first char in Start
                // mode, so 0 internal marks means the whole name is 1 chunk!).
                let mut internal_counts = Vec::new();
                for (s, stage) in model.hnet.stages.iter().enumerate() {
                    let span = match stage.routing_mode {
                        RoutingMode::End => start_char..end_char.saturating_sub(1),
                        RoutingMode::Start => (start_char + 1)..end_char,
                    };
                    let internal = span.filter(|&c| stage_kept[s][n_start + c]).count();
                    internal_counts.push(internal);
                }
                // Build short marked slice of the name + 1 trailing char (space/punct).
                let show_end = (end_char + 1).min(len);
                let mut seg = String::new();
                let mut probs_desc = Vec::new();
                for c in start_char..show_end {
                    let idx = n_start + c;
                    let mut start_d = 0usize;
                    let mut end_d = 0usize;
                    for (s, stage) in model.hnet.stages.iter().enumerate() {
                        if stage_kept[s][idx] {
                            match stage.routing_mode {
                                RoutingMode::Start => start_d += 1,
                                RoutingMode::End => end_d += 1,
                            }
                        }
                    }
                    if start_d == 1 {
                        seg.push('┆');
                    } else if start_d >= 2 {
                        seg.push('│');
                    }
                    seg.push_str(&decoded[c]);
                    if end_d == 1 {
                        seg.push('┆');
                    } else if end_d >= 2 {
                        seg.push('│');
                    }
                    let p0 = stage_prob[0][idx].map_or("-".into(), |v| format!("{v:.2}"));
                    let p1 = if n_stages > 1 {
                        stage_prob[1][idx].map_or("".into(), |v| format!("/{v:.2}"))
                    } else {
                        String::new()
                    };
                    probs_desc.push(format!("{}:{p0}{p1}", decoded[c]));
                }
                let ic: Vec<String> = internal_counts
                    .iter()
                    .enumerate()
                    .map(|(s, &n)| format!("s{s}_splits={n}"))
                    .collect();
                println!("    occ#{occ} [@{start_char:3}]: \"{seg}\"  ({})  [{}]", ic.join(" "), probs_desc.join(" "));
                search_from = end_char;
            }
        }
        println!();
    }
}
