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
