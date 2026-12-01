//! Training of the character-level H-Net. [`train`] builds the model, the
//! optimizer and the window dataloaders. Then it calls [`train_epochs`], the
//! LM loop of `burn_stack::examples::tiny_stories::lm`, shared with
//! `tiny-stories`. The H-Net part is [`Settings`], which implements
//! [`LmExample`]:
//!
//! - A window runs from the carried caches. The first window of a story has
//!   none. It opens the story with the start embeddings of the network
//!   (`forward_opened`). `lm_output` scores the last of them against the
//!   first character.
//! - The extra loss of a window is `α` times the ratio loss of each stage. The
//!   loss that back-propagates is the next-character loss plus this extra
//!   loss. The metrics (nats and bits per character) report the
//!   next-character loss alone.
//! - The optimizer update gives each stage its own learning rate: the rate of
//!   the LR schedule times `λˢ` (see [`crate::model::lr_multipliers`]).

pub use crate::common::{cli::AppArgs, tiny_stories::lm::TinyStoriesConfig};
use crate::cli::Cli;
use crate::common::cli::TrainingStepFlags;
use crate::dataset::{PackLayout, TinyStoriesBatch};
use crate::model::HNetStoriesConfig;
use burn::lr_scheduler::module_lr_scheduler::{ModuleLearningRate, ModuleLrScheduler};
use burn::module::ParamGroup;
use burn::prelude::*;
use burn::train::ClassificationOutput;
use burn_mamba::prelude::*;
use burn_stack::examples::tiny_stories::lm::{self, LmExample, LmModel, LmWindow, dataloaders_for, train_epochs};
use burn_stack::modules::ModelConfigExt;
use burn_stack::modules::hnet::{HNetCaches, Routing, StepMode};
use burn_stack::utils::ClassCursors;

/// The caches of the H-Net.
type Caches = HNetCaches<MambaBlock, MambaBlock>;

/// Run the full training routine. Load or initialize the model and the
/// optimizer, then train for the configured number of epochs, with
/// validations, samples and checkpoints on the way. `flags` gives the VRAM cap
/// and its cleanup period to the loop.
pub fn train(
    config: TinyStoriesConfig,
    model_config: HNetStoriesConfig,
    training_device: Device,
    app_args: &AppArgs,
    settings: Settings,
    flags: &TrainingStepFlags,
) {
    training_device.seed(config.training.seed);

    let net: MambaHNetVocabNet = app_args.load_or_save_model(&model_config, &training_device);
    println!("Number of parameters: {}", net.num_params());
    let muon_plan = ModelConfigExt::muon_plan(&model_config);
    if config.training.optimizer.muon.is_some() {
        print!("{}", muon_plan.describe(&net));
    }
    let (optim, progress) = app_args.load_or_save_optim(config.training.optimizer.init(&muon_plan));

    let (dataloader_train, dataloader_valid) =
        dataloaders_for(&config, &training_device, &progress, PackLayout::default());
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

/// How the network runs and trains, in training and inference alike.
#[derive(Clone, Debug)]
pub struct Settings {
    /// The scan options of every chunkwise `forward`: (the stages, the main
    /// stack), from `--ssd-path`, `--ssd-chunk-len`, `--pathway`,
    /// `--main-ssd-path`, `--main-ssd-chunk-len` and `--main-pathway`.
    pub scan_options: (MambaScanOptions, MambaScanOptions),
    /// `--step-mode`: how a decode step runs the inner H-Net of a stage.
    pub step_mode: StepMode,
    /// Whether decode steps replay a recording (`--eager` runs them
    /// eagerly). Only a masked step can.
    pub capture: bool,
    /// `--show-chunks`: mark the chunk starts in each sample.
    pub show_chunks: bool,
    /// `--chunk-log`: print the chunk ratios once per this many training
    /// windows (`0` never).
    pub chunk_log: usize,
    /// `Nˢ` of each stage.
    pub ratio_targets: Vec<f64>,
    /// `α`.
    pub ratio_weight: f64,
    /// `λˢ` of each stage, then of the main stack.
    pub lr_multipliers: Vec<f64>,
}

impl Settings {
    /// The settings of the network of `config`, with the flags of this
    /// invocation.
    pub fn new(config: &HNetStoriesConfig, cli: &Cli, capture: bool) -> Self {
        let n_stages = config.model.stage_blocks.len();
        assert_eq!(config.ratio_targets.len(), n_stages, "one ratio target per stage");
        assert_eq!(config.lr_multipliers.len(), n_stages + 1, "one LR multiplier per stage, then the main stack");
        let mut blocks = config.model.stage_blocks.iter().chain([&config.model.main_block]);
        assert!(
            blocks.all(|block| matches!(block, MambaBlockConfig::Mamba3(_))),
            "this example runs Mamba-3 in every stack"
        );
        Self {
            scan_options: cli.scan_options.clone(),
            step_mode: cli.step_mode,
            capture,
            show_chunks: cli.show_chunks,
            chunk_log: cli.chunk_log,
            ratio_targets: config.ratio_targets.clone(),
            ratio_weight: config.ratio_weight,
            lr_multipliers: config.lr_multipliers.clone(),
        }
    }

    /// One window of `net`: the logits, scored against the next characters,
    /// the caches, and the routing of each stage.
    fn forward_lm(
        &self,
        net: &MambaHNetVocabNet,
        batch: TinyStoriesBatch,
        caches: Option<Caches>,
    ) -> (ClassificationOutput, Caches, Vec<Routing>) {
        let TinyStoriesBatch { inputs, targets, scored, packed, .. } = batch;
        assert!(packed.is_none(), "an H-Net takes no packed rows");
        let [batch_size, seq_len, 2] = inputs.dims() else { unreachable!() };
        // The positions past the scored count of a row are padding.
        let pad = scored.iter().any(|&n| n < seq_len).then(|| {
            let device = inputs.device();
            let scored: Vec<i32> = scored.iter().map(|&n| n as i32).collect();
            Tensor::<1, Int>::arange(0..seq_len as i64, &device)
                .reshape([1, seq_len])
                .expand([batch_size, seq_len])
                .greater_equal(
                    Tensor::<1, Int>::from_ints(scored.as_slice(), &device)
                        .reshape([batch_size, 1])
                        .expand([batch_size, seq_len]),
                )
        });
        // A window with no carried cache is the first of its story.
        let (logits, caches, routing) = match caches {
            None => net.forward_opened(inputs.clone(), self.scan_options.clone(), pad),
            Some(caches) => net.forward(inputs.clone(), Some(caches), self.scan_options.clone(), pad),
        };
        (lm::lm_output(logits, inputs, targets, &scored), caches, routing)
    }

    /// `α · Σₛ L_ratioˢ`, `[1]`.
    fn ratio_loss(&self, routing: &[Routing]) -> Tensor<1> {
        routing
            .iter()
            .zip(&self.ratio_targets)
            .map(|(r, &target)| r.ratio_loss(target))
            .reduce(|a, b| a + b)
            .expect("an H-Net of this example has at least one stage")
            * self.ratio_weight
    }
}

/// Print the chunk ratio `F` of each stage (the share of its positions that start
/// a chunk), against its target `1/Nˢ`.
fn log_chunks(routing: &[Routing], targets: &[f64]) {
    let stages: Vec<String> = routing
        .iter()
        .zip(targets)
        .enumerate()
        .map(|(s, (r, target))| {
            let (f, g) = r.fractions();
            format!(
                "L{}/L{s} = {:.3} (target {:.3}, mean p {:.3})",
                s + 1,
                f.into_scalar::<f32>(),
                1.0 / target,
                g.into_scalar::<f32>()
            )
        })
        .collect();
    println!("chunks: {}", stages.join(", "));
}

impl LmExample for Settings {
    type Network = MambaHNetVocabNet;
    type Caches = Caches;

    /// The forward of the window, with the ratio loss as its extra loss.
    /// The forward of training window `w` prints the chunk ratios when `w` is
    /// a multiple of `--chunk-log`. A validation does not print them.
    ///
    /// The class cursors are not used: the start embeddings open the first
    /// window of each story, which is the window with no carried cache.
    fn forward_window(
        &self,
        net: &MambaHNetVocabNet,
        batch: TinyStoriesBatch,
        caches: Option<Caches>,
        _class: &mut ClassCursors,
        window: Option<u64>,
    ) -> LmWindow<Caches> {
        let (output, caches, routing) = self.forward_lm(net, batch, caches);
        if window.is_some_and(|w| self.chunk_log > 0 && w % self.chunk_log as u64 == 0) {
            log_chunks(&routing, &self.ratio_targets);
        }
        let extra_loss = Some(self.ratio_loss(&routing));
        LmWindow { output, extra_loss, caches }
    }

    /// The rate `lr · λˢ` for the parameters of each stage, and `lr · λᴹ` for
    /// those of the main stack. The embedding and the heads take the rate of
    /// stage 0.
    fn learning_rates(&self, lr: f64) -> ModuleLearningRate {
        let multipliers = &self.lr_multipliers;
        let n_stages = multipliers.len() - 1;
        let mut rates = ModuleLrScheduler::new(lr * multipliers[0]);
        for (s, multiplier) in multipliers.iter().enumerate().skip(1) {
            let scope = match s == n_stages {
                true => "hnet.main.".to_string(),
                false => format!("hnet.stages.{s}."),
            };
            rates = rates.with_group(ParamGroup::from_predicate(scope), lr * multiplier);
        }
        rates.step()
    }

    fn generate(
        &self,
        net: &MambaHNetVocabNet,
        device: &Device,
        prompt: Option<&str>,
        n_chars: usize,
        temperature: f64,
        seed: u64,
    ) -> String {
        crate::inference::generate(net, self, device, prompt, n_chars, temperature, seed)
    }
}
