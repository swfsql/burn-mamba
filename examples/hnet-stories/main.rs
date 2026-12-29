//! # TinyStories character-level H-Net
//!
//! An auto-regressive H-Net (Hwang, Wang & Gu, 2025) over single
//! **characters** of the [TinyStories-GPT4-clean] corpus, the corpus of the
//! `tiny-stories` example. The model learns where its chunks start or end.
//! Each stage keeps the marked positions, runs its inner H-Net on that shorter
//! sequence, and expands the result back. The network is a hybrid H-Net: a
//! `model_config.json` can put causal softmax attention layers in any stack.
//! Every stack of the two defaults is Mamba-3.
//!
//! The default is a 2-stage H-Net of 984,479 parameters ([`model`]), and
//! [`training_recipe`] trains it in [`TRAINING_STEPS`] steps. A parameter
//! search below 1,000,000 parameters chose both. Its second stage cuts after
//! the space of a word (`word␣│`), but it keeps a new word whole from its
//! first mention, unlike the Cartesia H-Net.
//!
//! [TinyStories-GPT4-clean]: https://huggingface.co/datasets/karpathy/tinystories-gpt4-clean
//!
//! - Training scores every position of a window against its next character.
//!   It also adds the ratio loss of each stage, which steers the mean chunk
//!   length toward a target. Each stage trains at its own learning rate.
//! - The first window of a story opens with learnable start embeddings, not
//!   a separator character. So an unprompted sample needs no seed character.
//! - Inference prefills an optional prompt with one chunkwise `forward`, then
//!   samples one character per `step`. `-- --show-chunks` marks each kept
//!   position.
//!
//! The example's own flags ([`cli`]) go after the trailing `--`. The run
//! writes the H-Net recipe into the `model_config.json` of the artifacts. The
//! recipe is the model, the targets, the weight of the ratio loss and the
//! learning-rate multipliers. So a resumed run keeps it:
//!
//! ```bash
//! # train the default (downloads the 673MB parquet once, if not cached yet),
//! # then sample with the chunks marked
//! cargo run --release --example hnet-stories --features backend-cuda -- --training --inference \
//!     -b 9600 -- --grad-checkpointing --show-chunks
//! # the 1-stage H-Net
//! cargo run --release --example hnet-stories --features backend-cuda -- --training \
//!     -b 9600 -- --stages 1 --grad-checkpointing
//! ```

#![allow(clippy::let_and_return)]
#![allow(clippy::module_inception)]

pub use common::{
    cli::AppArgs,
    tiny_stories::dataset,
    tiny_stories::lm::{Bucketing, FrontierGate, TinyStoriesConfig},
    training::{
        ConstantLr, CosineAnnealingLr, LinearLr, Lr, LrLink, OptimizerConfig, OptimizerKind, TrainingConfig,
    },
};
use burn_stack::optim::{FallbackConfig, muon_config};

/// The example's own flags.
pub mod cli;
/// Sampling from the trained H-Net, and the chunk view.
pub mod inference;
/// The example's model config: the H-Net and its training recipe.
pub mod model;
/// Training entry point.
pub mod training;

/// Shared example infrastructure (included by path).
#[path = "../common/mod.rs"]
pub mod common;

#[cfg(test)]
mod tests;

/// Wire up the device, configs, and the train/infer flow.
pub fn launch(app_args: &AppArgs) {
    let cli = cli::Cli::parse(app_args);
    app_args.create_artifact_dir();

    // `Device::default()` resolves to the enabled `backend-*` feature (and it
    // honours the `BURN_DEVICE` env override). `configure_dtype` installs
    // fp16/i32 when `dev-f16` is on.
    let mut device = burn::prelude::Device::default();
    common::device::configure_dtype(&mut device);
    let autodiff_device = cli.training_step_flags.training_device(&device);
    let dtype = burn::tensor::Tensor::<1>::zeros([1], &device).dtype();

    let loaded = app_args.load_training_config::<TinyStoriesConfig>();
    let mut config = loaded.unwrap_or_else(|| {
        println!("Initializing new training config");
        training_recipe(app_args.optimizer_or(OptimizerKind::MuonAdamW), dtype)
    });
    cli.overrides.apply(&mut config);
    assert!(
        config.pack.is_none(),
        "an H-Net takes no packed rows: its chunks would move the resets. Use --no-pack"
    );
    app_args.override_training_config(&mut config.training, dtype);
    let mut model_config = app_args.load_model_config().unwrap_or_else(|| {
        println!("Initializing new model config");
        model::model_config(&cli.model)
    });
    app_args.save_training_config(&config);
    app_args.save_model_config(&model_config);
    // `--attn-capacity` acts on this run only, so the saved config keeps its
    // values. It acts before each build of the network, and before each load
    // of a checkpoint into it.
    if let Some(capacity) = cli.attn_capacity {
        model_config.set_attention_capacity(capacity);
    }

    let settings = training::Settings::new(&model_config, &cli, app_args.capture());
    cli.training_step_flags.start_profile();

    if app_args.training {
        let flags = &cli.training_step_flags;
        training::train(config.clone(), model_config.clone(), autodiff_device, app_args, settings.clone(), flags);
    }

    if app_args.inference {
        inference::infer(model_config.clone(), device.clone(), app_args, &settings, &cli.prompting);
    }

    if cli.context_use {
        let n_stories = cli.context_stories.unwrap_or(config.valid_stories);
        inference::context_use(model_config.clone(), device.clone(), app_args, &settings, n_stories, cli.context_batch);
    }

    if cli.long_stories {
        inference::long_stories(model_config.clone(), device.clone(), app_args, &settings, config.valid_stories, cli.context_batch);
    }

    if cli.chunk_probe {
        inference::chunk_probe(model_config, device, app_args, &settings, cli.chunk_probe_valid);
    }

    if !app_args.inference && !app_args.training && !cli.context_use && !cli.long_stories && !cli.chunk_probe {
        common::cli::print_nothing_to_run();
    }
}

/// The training steps of [`training_recipe`]. The LR schedule ends its decay
/// at step 9,440 and then stays at its floor, so a run stops here with
/// `-b 9600`. An epoch of the bucketed corpus has more training steps.
pub const TRAINING_STEPS: usize = 9600;

/// The weight decay of AdamW and of Muon.
const WEIGHT_DECAY: f32 = 0.1;

/// The training config of a new run: the recipe of the parameter search.
///
/// - **Optimizer.** `kind` (Muon on the hidden weight matrices of every
///   stack and AdamW on everything else, unless `--adamw` or `--sgd`), with
///   a weight decay of 0.1.
/// - **Batches.** One batch holds stories of similar length (buckets of
///   1024, 1536, 2048, 3072 and 4160 characters), about 7450 scored
///   characters per batch. A batch is one window, so a story is never cut
///   and the state never carries between windows. A training step is one
///   batch.
/// - **LR schedule.** A linear warmup to `4·10⁻³` over 128 steps, `4·10⁻³`
///   to step 4,630, `10⁻³` to step 8,000, then a cosine to `10⁻⁵` over 1,440
///   steps. It is the base rate: the stages multiply it by `λˢ`.
pub fn training_recipe(kind: OptimizerKind, dtype: burn::tensor::DType) -> TinyStoriesConfig {
    let mut optimizer = OptimizerConfig::of(kind, dtype);
    if let FallbackConfig::AdamW(adamw) = &optimizer.fallback {
        optimizer.fallback = FallbackConfig::AdamW(adamw.clone().with_weight_decay(WEIGHT_DECAY));
    }
    if optimizer.muon.is_some() {
        optimizer.muon = Some(muon_config(WEIGHT_DECAY));
    }
    let lr = Lr::Chain(vec![
        LrLink::new(0, Lr::Linear(LinearLr::new(0.0, 4e-3, 128))),
        LrLink::new(4630, Lr::Constant(ConstantLr::new().with_lr(1e-3))),
        LrLink::new(
            8000,
            Lr::CosineAnnealing(
                CosineAnnealingLr::new(1440).with_max_lr(1e-3).with_min_lr(1e-5).with_warmup_training_steps(0),
            ),
        ),
    ]);
    TinyStoriesConfig::new(
        TrainingConfig::new(optimizer)
            .with_num_epochs(1)
            // a bucketed batch takes its stories from `batch_chars`, not from
            // the batch size
            .with_batch_size(10)
            .with_num_workers(2)
            .with_lr(lr),
    )
    .with_seq_len(1024)
    .with_run_len(1)
    .with_frontier(FrontierGate::Always)
    .with_train_stories(262_144)
    .with_bucketing(Some(Bucketing::new(vec![1024, 1536, 2048, 3072, 4160], 7450)))
}

fn main() {
    let app_args = AppArgs::parse(common::ARTIFACT_PREFIX).unwrap();
    launch(&app_args);
}
