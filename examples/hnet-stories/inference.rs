//! Sampling from the trained H-Net, the chunk view, the chunk probe
//! ([`chunk_probe`]), the context-use measure ([`context_use`]) and the
//! long-story bits ([`long_stories`]).
//!
//! [`generate`] opens a story in one of two ways:
//!
//! 1. With no prompt, one [`prime`](MambaHybridHNetVocabNet::prime) steps the start
//!    embeddings of the network. Their last output already gives the
//!    distribution of the first character.
//! 2. With a prompt, one [`forward_opened`](MambaHybridHNetVocabNet::forward_opened)
//!    runs the start embeddings and the prompt chunkwise (the prefill).
//!
//! Each generated character then costs one [`step`](MambaHybridHNetVocabNet::step):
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
//!
//! **The chunk probe** (`-- --chunk-probe`). [`chunk_probe`] runs one
//! `forward` over each probe text and marks the kept positions of each stage.
//! It counts the boundaries inside each mention of a repeated name, and the
//! chunks of each repetition of a repeated phrase (Cartesia Fig 11). A name
//! can be one word or an entity of several words (`New Borvexila Bay`). It also
//! probes validation stories that repeat a character name
//! (`-- --chunk-probe-valid <N>`).
//!
//! The same `forward` gives the loss of each character in bits
//! (`position_bits`). The probe prints the mean bits of each mention and of
//! each repetition. A lower value at a later mention shows that the model
//! copies the earlier mention.
//!
//! **Attention.** The network is a hybrid H-Net. Each `forward_opened` here
//! starts from fresh caches, so it takes the fast path of attention
//! ([`Settings::fresh_options`]). The step of an attention layer reads its KV
//! cache. Before its first call, each evaluation that knows its longest input
//! checks the attention capacity of the network
//! ([`check_sequence_capacity`]): a sample, the chunk probe,
//! `--context-use` and `--long-stories`. `--attn-capacity` sets the attention
//! capacity.

use crate::AppArgs;
use crate::common::context::{CONTINUATION, PROMPT, cased_log_probs};
use crate::dataset::{FIRST_LETTER, Split, VOCAB, VOCAB_SIZE, pair, stories};
use crate::model::{HNetStoriesConfig, check_sequence_capacity, has_attention};
use crate::training::Settings;
use burn::prelude::*;
use burn_mamba::prelude::MambaHybridHNetVocabNet;
use burn_stack::examples::tiny_stories::sample::decode;
use burn_stack::modules::hnet::{RoutingMode, StepMode};
use burn_stack::utils::ClassCursors;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::collections::{HashMap, HashSet};
use std::ops::Range;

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
    let model: MambaHybridHNetVocabNet = app_args
        .load_model(&model_config, &device)
        .expect("no trained model in the artifacts directory: train first (--training)");
    check_sequence_capacity(&model, PROMPT + CONTINUATION, "--context-use");
    let logits_of = |x: Tensor<3, Int>| model.forward_opened(x, settings.fresh_options(), None).0;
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
    let model: MambaHybridHNetVocabNet = app_args
        .load_model(&model_config, &device)
        .expect("no trained model in the artifacts directory: train first (--training)");
    if has_attention(&model) {
        let longest = crate::common::long_stories::longest_input(valid_stories);
        check_sequence_capacity(&model, longest, "--long-stories");
    }
    let logits_of = |x: Tensor<3, Int>| model.forward_opened(x, settings.fresh_options(), None).0;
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
    let model: MambaHybridHNetVocabNet = app_args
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
    model: &MambaHybridHNetVocabNet,
    settings: &Settings,
    device: &Device,
    prompt: Option<&str>,
    n_chars: usize,
    temperature: f64,
    seed: u64,
) -> String {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let prompt_tokens = prompt.map(|p| VOCAB.encode_cased(p)).unwrap_or_default();
    // The KV cache of a step holds each earlier pair, and `show_chunks` runs
    // one forward over the prompt and the sample.
    let what = format!("A sample of {n_chars} characters after a prompt of {} characters", prompt_tokens.len());
    check_sequence_capacity(model, prompt_tokens.len() + n_chars, &what);
    let (logits, caches) = match prompt {
        None => model.prime(1, settings.step_mode).expect("the network has no start embeddings. Pass a prompt."),
        Some(prompt) => {
            assert!(!prompt_tokens.is_empty(), "the prompt has no character inside the alphabet: {prompt:?}");
            let (logits, caches, _) =
                model.forward_opened(tokens(&prompt_tokens, device), settings.fresh_options(), None);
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
    model: &MambaHybridHNetVocabNet,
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
    let (_, _, routing) = model.forward_opened(tokens(&all, device), settings.fresh_options(), None);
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
/// (both TinyStories-style novel names and Cartesia's Fig 11 example). Each
/// entry is `(label, text, keys)`. A key is a name of one word or an entity of
/// several words (see [`word_occurrences`]).
pub const CHUNK_PROBE_STORIES: &[(&str, &str, &[&str])] = &[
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
    // A key of 3 words or more. A stage that cuts after the space of each word
    // gives several chunks at the first mention, so it can merge them later.
    (
        "ts_multiword_place",
        "Once upon a time, there was a little town called New Borvexila Bay. New Borvexila Bay had a long beach with soft white sand. Every summer, Tom and his mom went to New Borvexila Bay to swim in the warm water. One day, Tom found a big red shell on the beach of New Borvexila Bay. He showed it to his mom and said, \"I love New Borvexila Bay!\" His mom smiled and gave him a hug. When the sun went down, they walked home. Tom knew he would come back to New Borvexila Bay soon.",
        &["New Borvexila Bay"],
    ),
    (
        "ts_multiword_title",
        "Once upon a time, there was a brave man named Captain Zorbly Vantrell. Captain Zorbly Vantrell had a big blue boat and a little green bird. Every morning, Captain Zorbly Vantrell sailed his boat across the sea. One day, a storm came and the waves were very big. The bird was scared, but Captain Zorbly Vantrell held it close. When the sun came back, the children on the shore waved to Captain Zorbly Vantrell. They all cheered, and Captain Zorbly Vantrell smiled at them.",
        &["Captain Zorbly Vantrell"],
    ),
    (
        "ts_multiword_thing",
        "Once upon a time, a little girl named Mia lived near a dark forest. Her grandma gave her the Glimmerfen Moon Lantern. Mia loved the Glimmerfen Moon Lantern very much. At night, Mia held the Glimmerfen Moon Lantern up high, and it glowed like the moon. One night, Mia lost her way in the forest. She was scared, but the Glimmerfen Moon Lantern showed her the path. A small owl saw the Glimmerfen Moon Lantern and flew down to say hello. Mia and the owl walked home together. Mia put the Glimmerfen Moon Lantern by her bed and fell asleep with a smile.",
        &["the Glimmerfen Moon Lantern"],
    ),
];

/// How [`phrase_units`] cuts a phrase probe text into the units that the probe
/// counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhraseUnits {
    /// Each line that is not empty, with its `\n`.
    Lines,
    /// Each occurrence of the key. A unit starts at the key and stops at the
    /// end of its sentence (`.`, `!` or `?`). It includes the space or `\n`
    /// after that mark.
    Sentences(&'static str),
}

/// Built-in probe texts that repeat one phrase (Cartesia Fig 11, "Repeated
/// formats"). Each entry is `(label, text, units)`. At each repetition, stage 1
/// can merge the phrase into fewer chunks. The probe counts the chunks of each
/// unit.
const PHRASE_PROBE_STORIES: &[(&str, &str, PhraseUnits)] = &[
    (
        // The first 8 lines of the "Repeated formats" text of
        // `../papers/hnet/cartesia/data/chunks/in-context.md`.
        "cartesia_order_numbers",
        "The order number that is ready for collection is 1000.\n\
         The order number that is ready for collection is 1001.\n\
         The order number that is ready for collection is 1005.\n\
         The order number that is ready for collection is 1002.\n\
         The order number that is ready for collection is 1004.\n\
         The order number that is ready for collection is 1003.\n\
         The order number that is ready for collection is 1002.\n\
         The order number that is ready for collection is 1008.\n",
        PhraseUnits::Lines,
    ),
    (
        // A refrain in the TinyStories style, 8 times. The words before the
        // refrain change, and two refrains change one word (`sad`, `happy`).
        "ts_blue_bird_refrain",
        "Once upon a time, the little blue bird sang a sweet song in the tall green tree. \
         Every morning, the little blue bird sang a sweet song in the tall green tree. \
         A kind girl named Mia heard it and smiled. \
         When the sun came up, the little blue bird sang a sweet song in the tall green tree. \
         The next day, the little blue bird sang a sweet song in the tall green tree. \
         One rainy day, the little blue bird sang a sad song in the tall green tree. \
         Mia gave it some seeds, and the little blue bird sang a sweet song in the tall green tree. \
         Then the sun came out, and the little blue bird sang a happy song in the tall green tree. \
         At night, the little blue bird sang a sweet song in the tall green tree. \
         Mia and the little blue bird were best friends.",
        PhraseUnits::Sentences("little blue bird sang a "),
    ),
];

/// The validation stories that [`chunk_probe`] reads without a
/// `--chunk-probe-valid` flag.
pub const CHUNK_PROBE_VALID: usize = 5;

/// The validation probe selects a story only if a name in it has at least this
/// number of mentions.
const MIN_NAME_MENTIONS: usize = 5;

/// The minimum number of letters in a name of the validation probe.
const MIN_NAME_LEN: usize = 3;

/// The maximum length (in characters) of a story of the validation probe. This
/// keeps the printed stories short.
const MAX_VALID_PROBE_CHARS: usize = 1500;

/// The cuts of `text` into units (see [`PhraseUnits`]), as byte ranges.
pub fn phrase_units(text: &str, units: PhraseUnits) -> Vec<Range<usize>> {
    let bytes = text.as_bytes();
    match units {
        PhraseUnits::Lines => {
            let mut out = Vec::new();
            let mut start = 0;
            for (k, &b) in bytes.iter().enumerate() {
                if b == b'\n' {
                    if k > start {
                        out.push(start..k + 1);
                    }
                    start = k + 1;
                }
            }
            if start < bytes.len() {
                out.push(start..bytes.len());
            }
            out
        }
        PhraseUnits::Sentences(key) => text
            .match_indices(key)
            .map(|(start, _)| {
                let stop = bytes[start..]
                    .iter()
                    .position(|b| matches!(b, b'.' | b'!' | b'?'))
                    .map_or(bytes.len(), |k| start + k + 1);
                let end = match bytes.get(stop) {
                    Some(b' ' | b'\n') => stop + 1,
                    _ => stop,
                };
                start..end
            })
            .collect(),
    }
}

/// The words of `text`: `(start, word)` for each maximal run of ASCII letters.
fn letter_words(text: &str) -> Vec<(usize, &str)> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut k = 0;
    while k < bytes.len() {
        if !bytes[k].is_ascii_alphabetic() {
            k += 1;
            continue;
        }
        let start = k;
        while k < bytes.len() && bytes[k].is_ascii_alphabetic() {
            k += 1;
        }
        out.push((start, &text[start..k]));
    }
    out
}

/// The start of each occurrence of `key` in `text` as whole words. A key holds
/// one word or several words, and it starts and ends with a letter. An
/// occurrence is a run of words of `text` that equal the words of the key, with
/// the same characters between them (for example one space). A letter before
/// or after an occurrence cancels it, so `Tim` does not match `Timmy`, and
/// `New Borvexila Bay` does not match `New Borvexila Bayside`. A key that does
/// not start and end with a letter causes a panic.
pub fn word_occurrences(text: &str, key: &str) -> Vec<usize> {
    let letter = |b: Option<&u8>| b.is_some_and(u8::is_ascii_alphabetic);
    let (first, last) = (key.as_bytes().first(), key.as_bytes().last());
    assert!(letter(first) && letter(last), "a key must start and end with a letter: {key:?}");
    // The characters of `s` between word `j - 1` and word `j` of `words`.
    fn gap<'a>(s: &'a str, words: &[(usize, &str)], j: usize) -> &'a str {
        &s[words[j - 1].0 + words[j - 1].1.len()..words[j].0]
    }
    let key_words = letter_words(key);
    let same_words = |run: &[(usize, &str)]| run.iter().zip(&key_words).all(|(w, k)| w.1 == k.1);
    let same_gaps = |run: &[(usize, &str)]| (1..run.len()).all(|j| gap(text, run, j) == gap(key, &key_words, j));
    let words = letter_words(text);
    words.windows(key_words.len()).filter(|run| same_words(run) && same_gaps(run)).map(|run| run[0].0).collect()
}

/// The character names of `story` with at least `min_count` mentions, as
/// `(name, mentions)`. The names with the most mentions come first. A name is
/// a word of at least [`MIN_NAME_LEN`] letters: one upper-case letter, then
/// only lower-case letters. Two more rules remove the words that start a
/// sentence, such as `The` and `She`:
///
/// 1. The word never occurs in lower case in the story.
/// 2. At least 2 mentions are inside a sentence. A mention is at the start of
///    a sentence if it starts the story, or if the last character before it
///    (spaces excluded) is `.`, `!`, `?`, `"` or `\n`.
pub fn repeated_names(story: &str, min_count: usize) -> Vec<(String, usize)> {
    let bytes = story.as_bytes();
    let words = letter_words(story);
    let lower: HashSet<&str> =
        words.iter().filter(|(_, w)| w.bytes().all(|b| b.is_ascii_lowercase())).map(|&(_, w)| w).collect();
    // `(mentions, mentions inside a sentence)` of each capitalized word.
    let mut counts: HashMap<&str, (usize, usize)> = HashMap::new();
    for &(start, w) in &words {
        let mut letters = w.bytes();
        let capitalized = w.len() >= MIN_NAME_LEN
            && letters.next().is_some_and(|b| b.is_ascii_uppercase())
            && letters.all(|b| b.is_ascii_lowercase());
        if !capitalized {
            continue;
        }
        let before = bytes[..start].iter().rev().find(|&&b| b != b' ');
        let inside = before.is_some_and(|&b| !matches!(b, b'.' | b'!' | b'?' | b'"' | b'\n'));
        let entry = counts.entry(w).or_default();
        entry.0 += 1;
        entry.1 += inside as usize;
    }
    let mut out: Vec<(String, usize)> = counts
        .into_iter()
        .filter(|(w, (n, inside))| *n >= min_count && *inside >= 2 && !lower.contains(w.to_ascii_lowercase().as_str()))
        .map(|(w, (n, _))| (w.to_owned(), n))
        .collect();
    out.sort_by(|a, b| b.1.cmp(&a.1).then(b.0.len().cmp(&a.0.len())).then(a.0.cmp(&b.0)));
    out
}

/// The stories of the validation probe, as `(story index, name, mentions)`.
/// Each story has at most [`MAX_VALID_PROBE_CHARS`] characters and a name of
/// at least [`MIN_NAME_MENTIONS`] mentions (its first name of
/// [`repeated_names`]). The longest names come first, because a long name
/// starts with more chunks and so can merge more. A name occurs only once in
/// the result. Returns at most `n` stories.
pub fn valid_probe_picks(stories: &[String], n: usize) -> Vec<(usize, String, usize)> {
    let mut picks: Vec<(usize, String, usize)> = stories
        .iter()
        .enumerate()
        .filter(|(_, story)| story.len() <= MAX_VALID_PROBE_CHARS)
        .filter_map(|(k, story)| {
            let first = repeated_names(story, MIN_NAME_MENTIONS).into_iter().next();
            first.map(|(name, count)| (k, name, count))
        })
        .collect();
    picks.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then(b.2.cmp(&a.2)).then(a.0.cmp(&b.0)));
    let mut seen = HashSet::new();
    picks.into_iter().filter(|(_, name, _)| seen.insert(name.clone())).take(n).collect()
}

/// The routing of one probe text, on the positions of the text (without the
/// start embeddings).
pub struct ProbeRouting {
    /// The characters of the text, one per position.
    pub chars: Vec<String>,
    /// The routing mode of each stage.
    pub modes: Vec<RoutingMode>,
    /// `kept[s][c]`: stage `s` keeps position `c`.
    pub kept: Vec<Vec<bool>>,
    /// `prob[s][c]`: the boundary probability of stage `s` at position `c`.
    /// It is `None` where stage `s` does not route `c` (an earlier stage did
    /// not keep `c`).
    pub prob: Vec<Vec<Option<f32>>>,
    /// `bits[c]`: the loss of character `c` in bits (see [`position_bits`]).
    pub bits: Vec<f64>,
}

/// The loss of each character of `text_tokens` in bits, from the `logits`
/// `[1, lead + n, VOCAB_SIZE + 1]` of one `forward_opened` over the `n`
/// characters. The `lead` start embeddings come first, and `lead` must be at
/// least 1.
///
/// Convention: the loss of character `t` scores the readout of opened position
/// `lead + t − 1` against character `t`. That readout reads only the start
/// embeddings and the characters `0..t`. So the readout of the last start
/// embedding scores character 0, and the readout of the last character scores
/// nothing.
///
/// The loss of a character is the loss of the validation (`lm_output`). It is
/// the cross-entropy of the id, plus the cross-entropy of the case flag when
/// the character is a letter. The function divides that loss by `ln 2`.
pub fn position_bits(logits: Tensor<3>, text_tokens: &[u8]) -> Vec<f64> {
    let n = text_tokens.len();
    let [1, out_len, width] = logits.dims() else {
        panic!("the logits of one text are [1, lead + n, VOCAB_SIZE + 1]: {:?}", logits.dims())
    };
    assert_eq!(width, VOCAB_SIZE + 1, "the logits are the vocab logits and the case logit");
    assert!(out_len > n, "no start embedding: no readout scores character 0");
    let lead = out_len - n;
    let device = logits.device();
    let log_p_1nv = cased_log_probs(logits.narrow(1, lead - 1, n));
    // Per character: the column of its id, the column of its case, and whether
    // the case counts (a letter).
    let (mut id_cols, mut case_cols, mut letters) = (Vec::new(), Vec::new(), Vec::new());
    for &t in text_tokens {
        let [id, flag] = pair(t);
        id_cols.push(id);
        case_cols.push(VOCAB_SIZE as i32 + flag);
        letters.push(f32::from(u8::from(id as usize >= FIRST_LETTER)));
    }
    let column = |cols: Vec<i32>| Tensor::<1, Int>::from_ints(cols.as_slice(), &device).reshape([1, n, 1]);
    let id_1n = log_p_1nv.clone().gather(2, column(id_cols)).reshape([1, n]);
    let case_1n = log_p_1nv.gather(2, column(case_cols)).reshape([1, n]);
    let letter_1n = Tensor::<1>::from_floats(letters.as_slice(), &device).reshape([1, n]);
    let nats: Vec<f64> = (id_1n + case_1n * letter_1n).neg().into_data().try_into_vec_as().unwrap();
    nats.into_iter().map(|nats| nats / std::f64::consts::LN_2).collect()
}

impl ProbeRouting {
    /// Run one `forward_opened` over the start embeddings and `text`. Stage
    /// `s + 1` routes the positions that stage `s` keeps. The logits of that
    /// `forward` give the bits of each character ([`position_bits`]).
    pub fn route(model: &MambaHybridHNetVocabNet, settings: &Settings, device: &Device, text: &str) -> Self {
        let text_tokens = VOCAB.encode_cased(text);
        let chars: Vec<String> = text_tokens.iter().map(|&t| VOCAB.decode(&[t])).collect();
        let (logits, _, routing) = model.forward_opened(tokens(&text_tokens, device), settings.fresh_options(), None);
        let bits = position_bits(logits, &text_tokens);
        let n_start = model.n_start();
        let total = n_start + chars.len();
        let mut kept = vec![vec![false; total]; routing.len()];
        let mut prob = vec![vec![None; total]; routing.len()];
        // The positions (of the whole opened sequence) that stage `s` routes.
        let mut positions: Vec<usize> = (0..total).collect();
        for (s, r) in routing.iter().enumerate() {
            let stage_kept: Vec<bool> = r.kept_bs.clone().int().into_data().iter::<i64>().map(|v| v != 0).collect();
            let stage_prob: Vec<f32> = r.prob_bs.clone().into_data().iter::<f32>().collect();
            let mut next = Vec::new();
            for ((&p, &k), &q) in positions.iter().zip(&stage_kept).zip(&stage_prob) {
                prob[s][p] = Some(q);
                if k {
                    kept[s][p] = true;
                    next.push(p);
                }
            }
            positions = next;
        }
        Self {
            chars,
            modes: model.hnet.stages.iter().map(|stage| stage.routing_mode).collect(),
            kept: kept.into_iter().map(|k| k[n_start..].to_vec()).collect(),
            prob: prob.into_iter().map(|p| p[n_start..].to_vec()).collect(),
            bits,
        }
    }

    /// The mean bits per character of the positions in `range`.
    pub fn mean_bits(&self, range: Range<usize>) -> f64 {
        let n = range.len() as f64;
        self.bits[range].iter().sum::<f64>() / n
    }

    /// The text of the positions, and the position of each byte offset of that
    /// text (`0..=len`). A position can have more than one byte, so a byte
    /// offset is not always a position.
    fn text_and_positions(&self) -> (String, Vec<usize>) {
        let mut text = String::new();
        let mut positions = Vec::new();
        for (p, c) in self.chars.iter().enumerate() {
            text.push_str(c);
            positions.extend(std::iter::repeat_n(p, c.len()));
        }
        positions.push(self.chars.len());
        (text, positions)
    }

    /// The position range of each whole-word mention of `name`, a name of one
    /// word or several words (see [`word_occurrences`]).
    pub fn name_spans(&self, name: &str) -> Vec<Range<usize>> {
        let (text, positions) = self.text_and_positions();
        let spans = word_occurrences(&text, name).into_iter().map(|start| start..start + name.len());
        spans.map(|bytes| positions[bytes.start]..positions[bytes.end]).collect()
    }

    /// The position range of each unit of the text (see [`phrase_units`]).
    pub fn unit_spans(&self, units: PhraseUnits) -> Vec<Range<usize>> {
        let (text, positions) = self.text_and_positions();
        let spans = phrase_units(&text, units).into_iter();
        spans.map(|bytes| positions[bytes.start]..positions[bytes.end]).collect()
    }

    /// The number of positions in `range` that stage `stage` keeps (the chunks
    /// of the stage that end, or start, in `range`).
    pub fn kept_in(&self, stage: usize, range: Range<usize>) -> usize {
        self.kept[stage][range].iter().filter(|&&k| k).count()
    }

    /// The boundaries of stage `stage` inside the word at `range`. In `End`
    /// mode the last character does not count, and in `Start` mode the first
    /// character does not count. So 0 means that no boundary of the stage cuts
    /// the word. A word of 0 or 1 positions has no inner boundary. A name of
    /// several words cut after each space, as `New␣│Borvexila␣│Bay│`, has 2
    /// boundaries in `End` mode.
    pub fn splits_in(&self, stage: usize, range: Range<usize>) -> usize {
        if range.len() <= 1 {
            return 0;
        }
        let inner = match self.modes[stage] {
            RoutingMode::End => range.start..range.end - 1,
            RoutingMode::Start => range.start + 1..range.end,
        };
        self.kept_in(stage, inner)
    }

    /// The text of `range`, with a mark at each kept position (Cartesia
    /// notation). The mark is `┆` if only stage 0 keeps the position, and `│`
    /// if a deeper stage also keeps it. A `Start` stage marks before the
    /// character, and an `End` stage marks after it.
    pub fn render(&self, range: Range<usize>) -> String {
        let mark = |depth: usize| match depth {
            0 => "",
            1 => "┆",
            _ => "│",
        };
        let mut out = String::new();
        for c in range {
            let (mut start_depth, mut end_depth) = (0, 0);
            for (s, mode) in self.modes.iter().enumerate() {
                if self.kept[s][c] {
                    match mode {
                        RoutingMode::Start => start_depth += 1,
                        RoutingMode::End => end_depth += 1,
                    }
                }
            }
            out.push_str(mark(start_depth));
            out.push_str(&self.chars[c]);
            out.push_str(mark(end_depth));
        }
        out
    }
}

/// Print the header line of a probe text (its length, and the chunks and
/// characters per chunk of each stage), then the marked text.
fn print_probe_text(label: &str, r: &ProbeRouting) {
    let len = r.chars.len();
    let counts: Vec<String> = (0..r.kept.len())
        .map(|s| {
            let c = r.kept_in(s, 0..len);
            let ratio = if c > 0 { format!("{:.2}", len as f64 / c as f64) } else { "inf".into() };
            format!("s{s}={c} ({ratio} ch/chk)")
        })
        .collect();
    println!("=== chunk-probe: {label} ({len} chars; {}) ===", counts.join(", "));
    println!("{}", r.render(0..len));
}

/// `[a, b, …]`: the values of `bits`, with 3 decimals.
fn bits_list(bits: &[f64]) -> String {
    let values: Vec<String> = bits.iter().map(|b| format!("{b:.3}")).collect();
    format!("[{}]", values.join(", "))
}

/// Print the lines of [`name_mention_lines`].
fn print_name_mentions(r: &ProbeRouting, name: &str) {
    for line in name_mention_lines(r, name) {
        println!("{line}");
    }
}

/// The probe lines of the mentions of `name`. A line for each mention shows
/// these items:
///
/// 1. The marked name and the character after it.
/// 2. The boundaries of each stage inside the name (`sN_splits`).
/// 3. The mean bits per character of the name (`bits`). The name does not
///    include the character after it.
/// 4. The probabilities of stage 0 and stage 1 on each character. This list
///    is the last item of the line.
///
/// The last line gives the `sN_splits` of each stage and the `bits` over all
/// the mentions.
pub fn name_mention_lines(r: &ProbeRouting, name: &str) -> Vec<String> {
    let n_stages = r.kept.len();
    let mut per_mention: Vec<Vec<usize>> = vec![Vec::new(); n_stages];
    let mut bits_per_mention = Vec::new();
    let mut lines = vec![format!("  name={name}:")];
    for (k, Range { start, end }) in r.name_spans(name).into_iter().enumerate() {
        let splits: Vec<usize> = (0..n_stages).map(|s| r.splits_in(s, start..end)).collect();
        let bits = r.mean_bits(start..end);
        let show_end = (end + 1).min(r.chars.len());
        let probs: Vec<String> = (start..show_end)
            .map(|c| {
                let p0 = r.prob[0][c].map_or("-".into(), |v| format!("{v:.2}"));
                let p1 = match n_stages > 1 {
                    true => r.prob[1][c].map_or(String::new(), |v| format!("/{v:.2}")),
                    false => String::new(),
                };
                format!("{}:{p0}{p1}", r.chars[c])
            })
            .collect();
        let split_str: Vec<String> = splits.iter().enumerate().map(|(s, n)| format!("s{s}_splits={n}")).collect();
        let seg = r.render(start..show_end);
        lines.push(format!(
            "    occ#{} [@{start:3}]: \"{seg}\"  ({} bits={bits:.3})  [{}]",
            k + 1,
            split_str.join(" "),
            probs.join(" "),
        ));
        for (s, n) in splits.into_iter().enumerate() {
            per_mention[s].push(n);
        }
        bits_per_mention.push(bits);
    }
    let summary: Vec<String> = per_mention.iter().enumerate().map(|(s, v)| format!("s{s}_splits={v:?}")).collect();
    lines.push(format!("    per occurrence: {} bits={}", summary.join(" "), bits_list(&bits_per_mention)));
    lines
}

/// Print the lines of [`phrase_unit_lines`].
fn print_phrase_units(r: &ProbeRouting, units: &[Range<usize>]) {
    for line in phrase_unit_lines(r, units) {
        println!("{line}");
    }
}

/// The probe lines of the units of a phrase probe. A line for each unit shows
/// these items:
///
/// 1. The chunks of each stage that end (or start) in the unit (`sN_chunks`).
/// 2. The mean bits per character of the unit (`bits`).
/// 3. The marked unit (`⏎` for `\n`).
///
/// The last line gives the `sN_chunks` of each stage and the `bits` over all
/// the units.
pub fn phrase_unit_lines(r: &ProbeRouting, units: &[Range<usize>]) -> Vec<String> {
    let n_stages = r.kept.len();
    let mut per_unit: Vec<Vec<usize>> = vec![Vec::new(); n_stages];
    let mut bits_per_unit = Vec::new();
    let mut lines = Vec::new();
    for (k, range) in units.iter().enumerate() {
        let counts: Vec<usize> = (0..n_stages).map(|s| r.kept_in(s, range.clone())).collect();
        let count_str: Vec<String> = counts.iter().enumerate().map(|(s, c)| format!("s{s}_chunks={c:2}")).collect();
        let bits = r.mean_bits(range.clone());
        let seg = r.render(range.clone()).replace('\n', "⏎");
        lines.push(format!(
            "  unit#{} [@{:3}] {:2} ch  {} bits={bits:.3}  \"{seg}\"",
            k + 1,
            range.start,
            range.len(),
            count_str.join(" "),
        ));
        for (s, c) in counts.into_iter().enumerate() {
            per_unit[s].push(c);
        }
        bits_per_unit.push(bits);
    }
    let summary: Vec<String> = per_unit.iter().enumerate().map(|(s, v)| format!("s{s}_chunks={v:?}")).collect();
    lines.push(format!("    per unit: {} bits={}", summary.join(" "), bits_list(&bits_per_unit)));
    lines
}

/// Load the trained H-Net and print the chunks of each stage on the probe
/// texts:
///
/// 1. The built-in name stories ([`CHUNK_PROBE_STORIES`]): the boundaries
///    inside each mention of each name.
/// 2. The built-in phrase stories ([`PHRASE_PROBE_STORIES`]): the chunks of
///    each repetition of the phrase.
/// 3. `valid_stories` validation stories that repeat a character name (see
///    [`valid_probe_picks`]): the boundaries inside each mention of the name.
///    0 skips this part.
///
/// Each mention and each repetition also shows its mean bits per character
/// ([`position_bits`]).
pub fn chunk_probe(
    model_config: HNetStoriesConfig,
    device: Device,
    app_args: &AppArgs,
    settings: &Settings,
    valid_stories: usize,
) {
    let model: MambaHybridHNetVocabNet = app_args
        .load_model(&model_config, &device)
        .expect("no trained model in the artifacts directory: train first (--training)");
    let built_in_texts = CHUNK_PROBE_STORIES.iter().map(|s| s.1).chain(PHRASE_PROBE_STORIES.iter().map(|s| s.1));
    let longest_built_in = built_in_texts.map(|text| VOCAB.encode_cased(text).len()).max().unwrap_or(0);
    let longest_valid = if valid_stories > 0 { MAX_VALID_PROBE_CHARS } else { 0 };
    check_sequence_capacity(&model, longest_built_in.max(longest_valid), "--chunk-probe");
    let route = |text: &str| ProbeRouting::route(&model, settings, &device, text);

    for &(label, text, names) in CHUNK_PROBE_STORIES {
        let r = route(text);
        print_probe_text(label, &r);
        for &name in names {
            print_name_mentions(&r, name);
        }
        println!();
    }

    for &(label, text, units) in PHRASE_PROBE_STORIES {
        let r = route(text);
        print_probe_text(label, &r);
        print_phrase_units(&r, &r.unit_spans(units));
        println!();
    }

    if valid_stories == 0 {
        return;
    }
    let all = stories(Split::Valid, Split::Valid.capacity());
    let picks = valid_probe_picks(&all, valid_stories);
    println!(
        "=== valid-probe: {} of {} validation stories (at most {MAX_VALID_PROBE_CHARS} chars, a name with \
         {MIN_NAME_MENTIONS}+ mentions, the longest names first) ===\n",
        picks.len(),
        all.len(),
    );
    for (index, name, count) in picks {
        let r = route(&all[index]);
        print_probe_text(&format!("valid#{index} {name} ({count} mentions)"), &r);
        print_name_mentions(&r, &name);
        println!();
    }
}
