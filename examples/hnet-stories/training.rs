//! Training of the character-level H-Net. [`train`] builds the model, the
//! optimizer and the window dataloaders. Then it calls [`train_epochs`], the
//! LM loop of `burn_stack::examples::tiny_stories::lm`, shared with
//! `tiny-stories`. The network is a hybrid H-Net
//! ([`MambaHybridHNetVocabNet`]). The H-Net part is [`Settings`], which
//! implements [`LmExample`]:
//!
//! - A window runs from the carried caches. The first window of a story has
//!   none. It opens the story with the start embeddings of the network
//!   (`forward_opened`). `lm_output` scores the last of them against the
//!   first character.
//! - The options of a forward are [`Settings::hnet_options`]: the stages, then
//!   the main stack. A forward from fresh caches runs the fast path of
//!   attention ([`Settings::fresh_options`]). It is exact from an empty KV
//!   cache, and it costs `s × s` scores, not `s × (c + s)`. A forward from
//!   carried caches runs the general path, so a window reads the KV pairs of
//!   the earlier windows of its story.
//! - Before the first window, [`train`] checks the attention capacity of the
//!   network against the longest training sequence
//!   ([`check_training_capacity`]).
//! - The extra loss of a window is `α` times the ratio loss of each stage. The
//!   loss that back-propagates is the next-character loss plus this extra
//!   loss. The metrics (nats and bits per character) report the
//!   next-character loss alone.
//! - The optimizer update gives each stage its own learning rate: the rate of
//!   the LR schedule times `λˢ` (see
//!   [`HNetStoriesConfig::lr_multipliers`](crate::model::HNetStoriesConfig::lr_multipliers)).

pub use crate::common::{cli::AppArgs, tiny_stories::lm::TinyStoriesConfig};
use crate::cli::Cli;
use crate::common::cli::TrainingStepFlags;
use crate::dataset::{PackLayout, TinyStoriesBatch, VOCAB_SIZE};
use crate::model::{HNetStoriesConfig, attention_positions, check_attention_capacity};
use burn::lr_scheduler::module_lr_scheduler::{ModuleLearningRate, ModuleLrScheduler};
use burn::module::ParamGroup;
use burn::prelude::*;
use burn::tensor::activation::softmax;
use burn::train::ClassificationOutput;
use burn_mamba::prelude::*;
use burn_stack::examples::tiny_stories::lm::{self, LmExample, LmModel, LmWindow, dataloaders_for, train_epochs};
use burn_stack::modules::ModelConfigExt;
use burn_stack::modules::hnet::{HNetCaches, Routing, StepMode};
use burn_stack::utils::ClassCursors;

/// The caches of the H-Net.
type Caches = HNetCaches<MambaHybridBlock, MambaHybridBlock>;

/// The options of the H-Net: the stages, then the main stack.
pub type HNetOptions = (MambaHybridOptions, MambaHybridOptions);

/// Panic unless each attention layer of `net` covers the longest sequence of
/// a training run of `config` (see [`check_attention_capacity`]):
///
/// - A window is as long as the largest bucket, or `seq_len` with no
///   bucketing. A sample of the training (`sample_chars`) can be longer.
/// - With no bucketing and `run_len > 1`, the caches carry through the
///   `run_len` windows of a story. So the KV cache holds the pairs of the
///   whole run.
///
/// A network with no attention layer passes.
pub fn check_training_capacity(net: &MambaHybridHNetVocabNet, config: &TinyStoriesConfig) {
    let samples = config.sample_chars;
    let (window, run, what) = match &config.bucketing {
        Some(bucketing) => {
            let longest = *bucketing.buckets.iter().max().expect("a bucketed run has at least one bucket");
            let what = format!("A training run (a bucket of {longest} characters, samples of {samples} characters)");
            (longest, longest, what)
        }
        None => {
            let (seq_len, run_len) = (config.seq_len, config.run_len);
            let what = format!(
                "A training run (--run-len {run_len} windows of --seq-len {seq_len} characters, samples of \
                 {samples} characters)"
            );
            (seq_len, seq_len.saturating_mul(run_len), what)
        }
    };
    let (window, run) = (window.max(samples), run.max(samples));
    check_attention_capacity(net, attention_positions(net, run), attention_positions(net, window), &what);
}

/// Run the full training routine. Load or initialize the model and the
/// optimizer, then train for the configured number of epochs, with
/// validations, samples and checkpoints on the way. `flags` gives the VRAM cap
/// and its cleanup period to the loop.
pub fn train(
    config: TinyStoriesConfig,
    model_config: HNetStoriesConfig,
    training_device: Device,
    app_args: &AppArgs,
    mut settings: Settings,
    flags: &TrainingStepFlags,
) {
    training_device.seed(config.training.seed);

    let net: MambaHybridHNetVocabNet = app_args.load_or_save_model(&model_config, &training_device);
    check_training_capacity(&net, &config);
    println!("Number of parameters: {}", net.num_params());
    let muon_plan = ModelConfigExt::muon_plan(&model_config);
    if config.training.optimizer.muon.is_some() {
        print!("{}", muon_plan.describe(&net));
    }
    let (optim, progress) = app_args.load_or_save_optim(config.training.optimizer.init(&muon_plan));
    // The window count of `train_epochs` starts at 0 in each call. A resumed
    // run adds its steps to it, so that the ratio-weight anneal continues.
    settings.step_offset = progress.training_step as u64;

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
    /// The options of a chunkwise `forward` from carried caches: (the
    /// stages, the main stack). The Mamba halves come from `--ssd-path`,
    /// `--ssd-chunk-len`, `--pathway`, `--main-ssd-path`,
    /// `--main-ssd-chunk-len` and `--main-pathway`. The attention halves run
    /// the general path (`read_kv_cache = true`). A forward from fresh caches
    /// takes [`Self::fresh_options`].
    pub hnet_options: HNetOptions,
    /// `--step-mode`: how a decode step runs the inner H-Net of a stage.
    pub step_mode: StepMode,
    /// Whether decode steps replay a recording (`--eager` runs them
    /// eagerly). Only a masked step can.
    pub capture: bool,
    /// `--show-chunks`: mark the kept positions in each sample.
    pub show_chunks: bool,
    /// `--chunk-log`: print the chunk ratios once per this many training
    /// windows (`0` never).
    pub chunk_log: usize,
    /// `Nˢ` of each stage.
    pub ratio_targets: Vec<f64>,
    /// Per-stage ratio loss weights `[α⁰, …]`. With `ratio_anneal`, these
    /// are the weights at the start of the anneal.
    pub ratio_weights: Vec<f64>,
    /// The optional cosine anneal of the ratio loss weights.
    pub ratio_anneal: Option<RatioAnneal>,
    /// The training step of window 0 of this `train_epochs` call: `0` for a
    /// new run, the saved step count for a resumed run.
    pub step_offset: u64,
    /// Optional SOMBRERO-style next-character surprisal auxiliary loss weight on stage 0.
    pub cab_weight: f64,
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
        let ratio_weights = match &config.ratio_weights {
            Some(ws) => {
                assert_eq!(ws.len(), n_stages, "one ratio weight per stage");
                ws.clone()
            }
            None => vec![config.ratio_weight; n_stages],
        };
        let ratio_anneal = match (&config.ratio_weights_end, &config.ratio_anneal_steps) {
            (None, None) => None,
            (Some(end_weights), Some(steps)) => {
                assert_eq!(end_weights.len(), n_stages, "one end ratio weight per stage");
                let &[start, end] = steps.as_slice() else {
                    panic!("ratio_anneal_steps must be [start, end]");
                };
                assert!(start < end, "ratio_anneal_steps must have start < end");
                Some(RatioAnneal { end_weights: end_weights.clone(), start: start as u64, end: end as u64 })
            }
            _ => panic!("set ratio_weights_end and ratio_anneal_steps together"),
        };
        let mut blocks = config.blocks();
        let mamba3_or_attention = |block: &MambaHybridBlockConfig| match block {
            MambaHybridBlockConfig::Left(mamba) => matches!(mamba, MambaBlockConfig::Mamba3(_)),
            MambaHybridBlockConfig::Right(_) => true,
        };
        assert!(blocks.all(mamba3_or_attention), "this example runs Mamba-3 in each Mamba layer");
        let (stage_scan, main_scan) = cli.scan_options.clone();
        let general = SoftmaxAttentionOptions::new();
        Self {
            hnet_options: ((stage_scan, general.clone()), (main_scan, general)),
            step_mode: cli.step_mode,
            capture,
            show_chunks: cli.show_chunks,
            chunk_log: cli.chunk_log,
            ratio_targets: config.ratio_targets.clone(),
            ratio_weights,
            ratio_anneal,
            step_offset: 0,
            cab_weight: config.cab_weight,
            lr_multipliers: config.lr_multipliers.clone(),
        }
    }

    /// The options of a forward from fresh caches: [`Self::hnet_options`]
    /// with the fast path of attention (`read_kv_cache = false`) in both
    /// halves. From an empty KV cache, the fast path gives the outputs of the
    /// general path.
    pub fn fresh_options(&self) -> HNetOptions {
        let ((stage_scan, stage_attention), (main_scan, main_attention)) = self.hnet_options.clone();
        (
            (stage_scan, stage_attention.with_read_kv_cache(false)),
            (main_scan, main_attention.with_read_kv_cache(false)),
        )
    }

    /// One window of `net`: the logits, scored against the next characters,
    /// the caches, the routing of each stage, and optional CAB surprisal loss.
    fn forward_lm(
        &self,
        net: &MambaHybridHNetVocabNet,
        batch: TinyStoriesBatch,
        caches: Option<Caches>,
    ) -> (ClassificationOutput, Caches, Vec<Routing>, Option<Tensor<1>>) {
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
        // A window with no carried cache is the first of its story. It starts
        // from fresh caches, so it takes the fast path of attention. A later
        // window reads the KV pairs of the earlier windows.
        let (logits, caches, routing) = match caches {
            None => net.forward_opened(inputs.clone(), self.fresh_options(), pad.clone()),
            Some(caches) => net.forward(inputs.clone(), Some(caches), self.hnet_options.clone(), pad.clone()),
        };
        let cab_loss = (self.cab_weight > 0.0).then(|| {
            let [_, out_len, _] = logits.dims();
            let lead = out_len - seq_len;
            let logits_char = logits.clone().detach().narrow(1, lead, seq_len).narrow(2, 0, VOCAB_SIZE);
            let probs_primary = softmax(logits_char, 2);
            let target_ids = targets.clone().narrow(2, 0, 1);
            let p_target = probs_primary.gather(2, target_ids).reshape([batch_size, seq_len]);
            let surprisal = p_target.neg() + 1.0;
            let p0 = routing[0].prob_bs.clone().narrow(1, lead, seq_len);
            let sq_err = (surprisal - p0).square();
            let loss = match &pad {
                None => sq_err.mean(),
                Some(pad_bs) => {
                    let real = pad_bs.clone().bool_not().float();
                    burn::tensor::einsum!("bs,bs->", sq_err, &real) / real.sum().clamp_min(1.0)
                }
            };
            loss * self.cab_weight
        });
        (lm::lm_output(logits, inputs, targets, &scored), caches, routing, cab_loss)
    }

    /// `αˢ` of each stage at training step `step`. With no anneal, or with no
    /// step (a validation), the start weights.
    pub fn ratio_weights_at(&self, step: Option<u64>) -> Vec<f64> {
        match (&self.ratio_anneal, step) {
            (Some(anneal), Some(step)) => anneal.weights(&self.ratio_weights, step),
            _ => self.ratio_weights.clone(),
        }
    }

    /// `Σₛ αˢ · L_ratioˢ`, `[1]`, with the weights `weights`.
    fn ratio_loss(&self, routing: &[Routing], weights: &[f64]) -> Tensor<1> {
        routing
            .iter()
            .zip(&self.ratio_targets)
            .zip(weights)
            .map(|((r, &target), &weight)| r.ratio_loss(target) * weight)
            .reduce(|a, b| a + b)
            .expect("an H-Net of this example has at least one stage")
    }
}

/// A cosine anneal of the ratio loss weights over the training steps
/// `[start, end)`.
///
/// ```text
///   u = (step − start) / (end − start), clamped to [0, 1]
///   αˢ(step) = αˢ_end + (αˢ_start − αˢ_end) · ½ (1 + cos(π u))
/// ```
///
/// The step is the step count of the run (see [`Settings::step_offset`]).
/// It is the step of the LR schedule when no frontier gate stops a run early.
/// A gate that skips steps puts the anneal behind the schedule by that count.
#[derive(Clone, Debug)]
pub struct RatioAnneal {
    /// `αˢ_end` of each stage.
    pub end_weights: Vec<f64>,
    /// The first step of the anneal.
    pub start: u64,
    /// The step from which the weights are `end_weights`.
    pub end: u64,
}

impl RatioAnneal {
    /// The weight of each stage at `step`, from the start weights
    /// `start_weights`.
    pub fn weights(&self, start_weights: &[f64], step: u64) -> Vec<f64> {
        let u = (step.saturating_sub(self.start) as f64 / (self.end - self.start) as f64).min(1.0);
        let keep = 0.5 * (1.0 + (std::f64::consts::PI * u).cos());
        start_weights.iter().zip(&self.end_weights).map(|(&a, &b)| b + (a - b) * keep).collect()
    }
}

/// Print the kept ratio `F` of each stage (the share of kept positions),
/// against its target `1/Nˢ`, plus mean kept positions per story. With an
/// anneal, also print the ratio loss weights `α` of this step.
fn log_chunks(window: u64, routing: &[Routing], targets: &[f64], weights: Option<&[f64]>) {
    let stages: Vec<String> = routing
        .iter()
        .zip(targets)
        .enumerate()
        .map(|(s, (r, target))| {
            let (f, g) = r.fractions();
            let [batch, _] = r.kept_bs.dims();
            let kept_per_row = r.kept_bs.clone().float().sum().into_scalar::<f32>() / batch as f32;
            format!(
                "L{}/L{s} = {:.3} (target {:.3}, mean p {:.3}, kept/row {:.1})",
                s + 1,
                f.into_scalar::<f32>(),
                1.0 / target,
                g.into_scalar::<f32>(),
                kept_per_row,
            )
        })
        .collect();
    let alphas = match weights {
        Some(ws) => {
            let ws: Vec<String> = ws.iter().map(|w| format!("{w:.4}")).collect();
            format!(", α = [{}]", ws.join(", "))
        }
        None => String::new(),
    };
    println!("chunks@{window}: {}{alphas}", stages.join(", "));
}

impl LmExample for Settings {
    type Network = MambaHybridHNetVocabNet;
    type Caches = Caches;

    /// The forward of the window, with the ratio loss as its extra loss.
    /// The forward of training window `w` prints the chunk ratios when `w` is
    /// a multiple of `--chunk-log`. A validation does not print them.
    ///
    /// The class cursors are not used: the start embeddings open the first
    /// window of each story, which is the window with no carried cache.
    fn forward_window(
        &self,
        net: &MambaHybridHNetVocabNet,
        batch: TinyStoriesBatch,
        caches: Option<Caches>,
        _class: &mut ClassCursors,
        window: Option<u64>,
    ) -> LmWindow<Caches> {
        let (output, caches, routing, cab_loss) = self.forward_lm(net, batch, caches);
        let weights = self.ratio_weights_at(window.map(|w| self.step_offset + w));
        if let Some(w) = window
            && self.chunk_log > 0
            && w % self.chunk_log as u64 == 0
        {
            let annealed = self.ratio_anneal.is_some().then_some(weights.as_slice());
            log_chunks(w, &routing, &self.ratio_targets, annealed);
        }
        let mut extra = self.ratio_loss(&routing, &weights);
        if let Some(cab) = cab_loss {
            extra = extra + cab;
        }
        LmWindow { output, extra_loss: Some(extra), caches }
    }

    /// The rate `lr · λˢ` for the parameters of each stage, and `lr · λᴹ` for
    /// those of the main stack. The embedding and the heads take the rate of
    /// stage 0. A group holds each parameter whose path contains its prefix.
    /// The `Left` and `Right` segments of a block come after the prefix of
    /// the stack, so an attention layer takes the rate of its stack.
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
        net: &MambaHybridHNetVocabNet,
        device: &Device,
        prompt: Option<&str>,
        n_chars: usize,
        temperature: f64,
        seed: u64,
    ) -> String {
        crate::inference::generate(net, self, device, prompt, n_chars, temperature, seed)
    }
}
