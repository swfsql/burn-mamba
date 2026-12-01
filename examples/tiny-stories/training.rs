//! Training of the character-level TinyStories LM. [`train`] builds the
//! model, the optimizer, the window dataloaders and the contrast feed. Then
//! it calls [`train_epochs`], the LM loop of
//! `burn_stack::examples::tiny_stories::lm`, shared with `hnet-stories`. The
//! loop runs the training steps, the validations and the checkpoints. It
//! samples a story at every validation point, so the text shows how the
//! model improves.
//!
//! The Mamba part here is [`Settings`], which implements [`LmExample`]:
//!
//! - The forward of a window scores **every** position of the window against
//!   its next character. A batch of packed rows runs through the packed
//!   forward.
//! - The extra pass is the contrast (see [`crate::contrast`]).
//! - The sampler is [`crate::inference::generate`].
//!
//! The loop trains a *run* of windows. It carries the caches of the network, a
//! `Vec<MambaCache>`, from each window into the next (see "Runs, carried state,
//! and the frontier" in [`lm`]).

pub use crate::common::{
    cli::AppArgs,
    model::ModelConfigExt,
    tiny_stories::lm::TinyStoriesConfig,
    training::{TrainingConfig, metric_current},
};
use crate::common::cli::TrainingStepFlags;
use crate::contrast::{self, ContrastConfig, Feed};
use crate::dataset::{PackLayout, TinyStoriesBatch};
use burn::prelude::*;
use burn::train::ClassificationOutput;
use burn_mamba::prelude::*;
use burn_stack::examples::tiny_stories::lm::{self, LmExample, LmModel, LmWindow, dataloaders_for, train_epochs};
use burn_stack::utils::ClassCursors;

/// Run the full training routine. Load or initialize the model and the
/// optimizer, then train for the configured number of epochs, with validations,
/// samples and checkpoints on the way. With `contrast` enabled, each training
/// step also trains the shared-suffix contrast (see [`crate::contrast`]).
/// `flags` gives the VRAM cap and its cleanup period to the loop.
pub fn train(
    config: TinyStoriesConfig,
    model_config: MambaVocabNetConfig,
    training_device: Device,
    app_args: &AppArgs,
    settings: Settings,
    flags: &TrainingStepFlags,
    contrast: ContrastConfig,
) {
    training_device.seed(config.training.seed);

    // load (or init and save) model and optim
    let net: MambaVocabNet = app_args.load_or_save_model(&model_config, &training_device);
    println!("Number of parameters: {}", net.num_params());
    let muon_plan = ModelConfigExt::muon_plan(&model_config);
    if config.training.optimizer.muon.is_some() {
        // The weights that Muon trains (and where the fused ones split).
        print!("{}", muon_plan.describe(&net));
    }
    let (optim, progress) = app_args.load_or_save_optim(config.training.optimizer.init(&muon_plan));

    // Create the dataloaders (downloading the corpus on the first run). A
    // packed row starts each story at a chunk start of the blocks, and opens
    // it with a slot per class latent.
    let layout = match config.pack {
        None => PackLayout::default(),
        Some(_) => {
            let scan_options = &settings.scan_options;
            let chunk = net.layers.real_layers[0].block.reset_align(scan_options).unwrap_or_else(|| {
                panic!("Mamba-1 and a Minimal SSD path take no packed rows: the scan options are {scan_options:?}")
            });
            let align = settings.pack_align.unwrap_or(chunk);
            assert!(
                align.is_multiple_of(chunk),
                "--pack-align {align} is not a multiple of the chunk length ({chunk} tokens)"
            );
            PackLayout { align, lead: net.layers.class_latents.len() }
        }
    };
    let (dataloader_train, dataloader_valid) =
        dataloaders_for(&config, &training_device, &progress, layout);
    if contrast.enabled() {
        // A shuffle of its own, from the resume point of the LM order.
        let seed = progress.shuffle_seed(config.training.seed) ^ CONTRAST_SEED;
        let feed = Feed::new(
            contrast,
            config.train_stories,
            seed,
            progress.training_step + 1,
            Some(&app_args.artifacts_path),
        );
        contrast::init(feed);
    }

    train_epochs(
        LmModel { net, example: settings },
        &config,
        optim,
        progress,
        dataloader_train,
        dataloader_valid,
        app_args,
        &training_device,
        flags,
    );
}

/// How the network runs, in training and inference alike.
#[derive(Clone, Debug)]
pub struct Settings {
    /// The scan options of every chunkwise `forward` (`--ssd-path`,
    /// `--ssd-chunk-len`, `--pathway`).
    pub scan_options: MambaScanOptions,
    /// `--pack-align`, in tokens: each story of a packed row starts at a
    /// multiple of it. It must be a multiple of the chunk length, because a
    /// reset must be at a chunk start. `None` aligns to the chunk. A value
    /// larger than the chunk keeps the packing of a longer chunk, so a
    /// shorter chunk (less memory) trains on the same rows.
    pub pack_align: Option<usize>,
    /// Whether decode steps and prefill windows replay as captured steps
    /// (`--eager` runs them eagerly).
    pub capture: bool,
}

/// Mixed into the seed of the contrast, so that its order differs from the
/// order of the LM batches.
const CONTRAST_SEED: u64 = 0xC047_7A57;

impl LmExample for Settings {
    type Network = MambaVocabNet;
    type Caches = Vec<MambaCache>;

    /// [`forward_lm`](Self::forward_lm), with no extra loss.
    fn forward_window(
        &self,
        net: &MambaVocabNet,
        batch: TinyStoriesBatch,
        caches: Option<Vec<MambaCache>>,
        class: &mut ClassCursors,
        _window: Option<u64>,
    ) -> LmWindow<Vec<MambaCache>> {
        let (output, caches) = self.forward_lm(net, batch, caches, class);
        LmWindow { output, extra_loss: None, caches }
    }

    /// The contrast, when the feed runs at this training step
    /// ([`Feed::pass`]). Its LM term divides by `positions`, the positions of
    /// the LM window. The contrast has a forward of its own: it does not read
    /// the caches of the window.
    fn extra_pass(&self, net: &MambaVocabNet, device: &Device, positions: usize) -> Option<Tensor<1>> {
        let feed = contrast::FEED.get()?;
        feed.lock().unwrap().pass(net, &self.scan_options, device, positions)
    }

    /// The end of the training step of the feed. The loop calls it after the
    /// end of the window. So the read of the readouts waits for the device,
    /// as the metric reads of the loop do.
    fn end_training_step(&self) {
        if let Some(feed) = contrast::FEED.get() {
            feed.lock().unwrap().end_training_step();
        }
    }

    fn generate(
        &self,
        net: &MambaVocabNet,
        device: &Device,
        prompt: Option<&str>,
        n_chars: usize,
        temperature: f64,
        seed: u64,
    ) -> String {
        crate::inference::generate(net, self, device, prompt, n_chars, temperature, seed, None)
    }
}

impl Settings {
    /// Forward the LM `net` from `caches` (`None` ⇒ a zero state), and score
    /// every **real** position of the window against its next character. In
    /// the window that opened the story, also score the readout of the class
    /// latents against the first character (see
    /// [`lm_output`](burn_stack::examples::tiny_stories::lm::lm_output)).
    /// Return the final state of the window too.
    ///
    /// `class` is the cursor of the run: it splices the latents into the first
    /// window of a story, and into no other window.
    ///
    /// A batch of packed rows (`--pack`) runs through the packed forward
    /// instead. Each story starts at its reset, and its latents are in its
    /// opening slots, so `class` does not apply.
    pub fn forward_lm(
        &self,
        net: &MambaVocabNet,
        batch: TinyStoriesBatch,
        caches: Option<Vec<MambaCache>>,
        class: &mut ClassCursors,
    ) -> (ClassificationOutput, Vec<MambaCache>) {
        let TinyStoriesBatch {
            inputs,
            targets,
            scored,
            packed,
            ..
        } = batch;
        if let Some(packed) = packed {
            let (logits, caches) = net.forward_packed(
                inputs,
                caches,
                None,
                self.scan_options.clone(),
                &packed.layout,
            );
            return (lm::lm_output_packed(logits, targets, packed.score_bs), caches);
        }
        let (logits, caches) =
            net.forward(inputs.clone(), caches, self.scan_options.clone(), Some(class), None);
        (lm::lm_output(logits, inputs, targets, &scored), caches)
    }
}
