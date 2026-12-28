//! The example's own flags, forwarded after the trailing `--`:
//! - the corpus knobs (`Overrides`, shared with `tiny-stories`),
//! - the flags of a training step (`TrainingStepFlags`: the profiler, the VRAM
//!   cap, the gradient checkpointing),
//! - the scan options,
//! - the shape of a new model,
//! - the log of the chunk ratios during training (`--chunk-log`),
//! - the sampling (`--step-mode`, `--show-chunks` and the prompted
//!   continuations),
//! - the context-use measure and the long-stories measure,
//! - the attention capacity of a run (`--attn-capacity`).

use crate::common::cli::{AppArgs, TrainingStepFlags, finish_extra};
use crate::common::context::BATCH;
use crate::common::{parse_pathway, parse_ssd_chunk_len, parse_ssd_path};
use crate::common::tiny_stories::lm::Overrides;
use crate::inference::{CHUNK_PROBE_VALID, PROMPT_TEMPERATURE, Prompting};
use burn_mamba::prelude::{Mamba3ScanOptions, MambaScanOptions};
use burn_stack::modules::hnet::{RouterKind, RoutingMode, StepMode};

/// `-- --help`, below the corpus knobs.
const HELP: &str = concat!(
    "    --ssd-path <P>         The SSD path of every chunkwise forward of the stages: recalc (default), serial or minimal\n",
    "    --ssd-chunk-len <L>    The chunk length of every chunkwise forward of the stages, in write positions (default 32)\n",
    "    --pathway <P>          The pathway of every chunkwise forward of the stages: single (default) or double\n",
    "    --main-ssd-path <P>    The SSD path of the main stack (default: that of --ssd-path)\n",
    "    --main-ssd-chunk-len <L>  The chunk length of the main stack, in write positions (default: that of --ssd-chunk-len)\n",
    "    --main-pathway <P>     The pathway of the main stack (default: that of --pathway)\n",
    "    --stages <N>           A new model: the number of stages, 1 or 2 (default 2)\n",
    "    --routing-mode <M>     A new model: the routing mode of every stage, end (default) or start\n",
    "    --router-kind <K>      A new model: the router kind of every stage: cosine, predictor, scaled-cosine, linear-predictor, mlp-predictor or delta-mlp.\n",
    "                           Default: mlp-predictor with 2 stages, delta-mlp with 1 stage, cosine in start mode. The predictor kinds require end mode\n",
    "    --no-learnable-init-smooth  A new model: start the smoothing of every stage from zero, not from a learnable vector\n",
    "    --no-force-end-on-start  A new model: do not force a chunk end on the last start embedding at stage 0 (start mode never forces it)\n",
    "    --step-mode <M>        How a decode step runs the inner H-Net of a stage: masked (default, capturable) or gathered (only rows with a kept position, read on the host)\n",
    "    --show-chunks          Mark kept positions in each sample: before the character in start mode, after in end mode (| for one stage, ‖ for two)\n",
    "    --chunk-log <N>        Print the chunk ratios of each stage once per N training windows (default 100, 0 never)\n",
    "    --prompt <TEXT>        At inference, continue TEXT instead of the built-in prompts. Give the flag again for each prompt\n",
    "    --continuations <N>    At inference, the number of continuations of each prompt, each with its own seed (default 1)\n",
    "    --temperature <T>      At inference, the sampling temperature of the prompted continuations (default 0.8)\n",
    "    --context-use          Measure how much the trained model uses the earlier part of the validation stories\n",
    "    --context-batch <N>    With --context-use or --long-stories, the sequences per forward (default 4)\n",
    "    --context-stories <N>  With --context-use, read the first N validation stories (default: the stories of the validation loss)\n",
    "    --long-stories         Score whole validation stories: those longer than 2048 characters (per segment of 1024 characters), and those of the validation loss\n",
    "    --chunk-probe          Inspect stage-0/stage-1 chunking, probabilities, and in-context repeated-name grouping on built-in probe stories\n",
    "    --chunk-probe-valid <N>  With --chunk-probe, also probe N validation stories that repeat a character name (default 5, 0 skips them)\n",
    "    --attn-capacity <N>    Set the attention capacity and the rotary rows of each attention layer to N for this run (default: the values of the model config)",
);

/// The default chunk length of the chunkwise forward of every stack
/// (`--ssd-chunk-len`). The search measured its VRAM and speed with it.
pub const SSD_CHUNK_LEN: usize = 32;

/// The shape of a new model (a saved model config ignores these). The sizes
/// come from [`model_config`](crate::model::model_config). These flags set
/// only the number of stages and the routing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelFlags {
    /// `--stages`: 2 (default) or 1.
    pub stages: usize,
    /// `--routing-mode`: `End` (default) or `Start`.
    pub routing_mode: RoutingMode,
    /// `--router-kind`. The default depends on the mode and on the stages:
    /// `MlpPredictor` (2 stages) or `DeltaMlp` (1 stage) in `End` mode,
    /// `Cosine` in `Start` mode.
    pub router_kind: RouterKind,
    /// A learnable initial smooth vector in every stage (default). Off with
    /// `--no-learnable-init-smooth`.
    pub learnable_init_smooth: bool,
    /// Force a chunk end on the last start embedding (default in `End`
    /// mode). Off with `--no-force-end-on-start`, and always off in `Start`
    /// mode.
    pub force_end_on_start: bool,
}

impl ModelFlags {
    /// Parse the new-model flags from `pargs`.
    pub fn parse(pargs: &mut pico_args::Arguments) -> Self {
        let stages = pargs.opt_value_from_str("--stages").unwrap().unwrap_or(2);
        assert!(matches!(stages, 1 | 2), "--stages must be 1 or 2");
        let routing_mode = pargs
            .opt_value_from_fn("--routing-mode", |value: &str| match value {
                "start" => Ok(RoutingMode::Start),
                "end" => Ok(RoutingMode::End),
                other => Err(format!("--routing-mode must be 'start' or 'end', got {other:?}")),
            })
            .unwrap()
            .unwrap_or(RoutingMode::End);
        let end_mode = routing_mode == RoutingMode::End;
        let default_router = match (end_mode, stages) {
            (false, _) => RouterKind::Cosine,
            (true, 1) => RouterKind::DeltaMlp,
            (true, _) => RouterKind::MlpPredictor,
        };
        let router_kind = pargs
            .opt_value_from_fn("--router-kind", |value: &str| match value {
                "cosine" => Ok(RouterKind::Cosine),
                "predictor" => Ok(RouterKind::Predictor),
                "scaled-cosine" => Ok(RouterKind::ScaledCosine),
                "linear-predictor" => Ok(RouterKind::LinearPredictor),
                "mlp-predictor" => Ok(RouterKind::MlpPredictor),
                "delta-mlp" => Ok(RouterKind::DeltaMlp),
                other => Err(format!(
                    "--router-kind must be 'cosine', 'predictor', 'scaled-cosine', 'linear-predictor', 'mlp-predictor', or 'delta-mlp', got {other:?}"
                )),
            })
            .unwrap()
            .unwrap_or(default_router);
        let learnable_init_smooth = !pargs.contains("--no-learnable-init-smooth");
        let force_end_on_start = end_mode && !pargs.contains("--no-force-end-on-start");
        let needs_end = matches!(
            router_kind,
            RouterKind::Predictor | RouterKind::LinearPredictor | RouterKind::MlpPredictor
        );
        assert!(
            !needs_end || end_mode,
            "--router-kind {router_kind:?} requires --routing-mode end",
        );
        Self { stages, routing_mode, router_kind, learnable_init_smooth, force_end_on_start }
    }
}

/// The parsed flags.
pub struct Cli {
    /// The corpus knobs, applied onto the training config.
    pub overrides: Overrides,
    /// `--profile`, `--max-vram`, `--grad-checkpointing`.
    pub training_step_flags: TrainingStepFlags,
    /// `--ssd-path`, `--ssd-chunk-len`, `--pathway`, `--main-ssd-path`,
    /// `--main-ssd-chunk-len` and `--main-pathway`: the scan options of the
    /// stages and of the main stack.
    pub scan_options: (MambaScanOptions, MambaScanOptions),
    /// The shape of a new model.
    pub model: ModelFlags,
    /// `--step-mode`.
    pub step_mode: StepMode,
    /// `--show-chunks`.
    pub show_chunks: bool,
    /// `--chunk-log`: `0` never prints.
    pub chunk_log: usize,
    /// `--prompt` (repeatable), `--continuations` and `--temperature`.
    pub prompting: Prompting,
    /// `--context-use`: run
    /// [`context_use`](crate::common::context::context_use).
    pub context_use: bool,
    /// `--context-batch`: the sequences per `forward` of `--context-use` and
    /// of `--long-stories`.
    pub context_batch: usize,
    /// `--context-stories`: the validation stories that `--context-use` reads
    /// (`None`: the stories of the validation loss).
    pub context_stories: Option<usize>,
    /// `--long-stories`: run
    /// [`long_stories`](crate::common::long_stories::long_stories).
    pub long_stories: bool,
    /// `--chunk-probe`: inspect chunking and in-context name grouping on probe
    /// stories.
    pub chunk_probe: bool,
    /// `--chunk-probe-valid`: the validation stories that `--chunk-probe`
    /// probes (`0`: none).
    pub chunk_probe_valid: usize,
    /// `--attn-capacity`: the attention capacity `c` and the rotary rows `L`
    /// of each attention layer in this run (see
    /// [`HNetStoriesConfig::set_attention_capacity`](crate::model::HNetStoriesConfig::set_attention_capacity)).
    /// `None` keeps the values of the model config.
    pub attn_capacity: Option<usize>,
}

impl Cli {
    /// Parse the arguments forwarded after `--`.
    pub fn parse(app_args: &AppArgs) -> Self {
        let help = format!(
            "hnet-stories' own flags (after --):\n{}\n{}\n{HELP}",
            Overrides::HELP,
            TrainingStepFlags::HELP
        );
        let mut pargs = app_args.extra(&help);
        let overrides = Overrides::parse(&mut pargs);
        let training_step_flags = TrainingStepFlags::parse(&mut pargs);
        let stage_ssd_path = pargs.opt_value_from_fn("--ssd-path", parse_ssd_path).unwrap().unwrap_or_default();
        let stage_chunk_len =
            pargs.opt_value_from_fn("--ssd-chunk-len", parse_ssd_chunk_len).unwrap().or(Some(SSD_CHUNK_LEN));
        let stage_pathway = pargs.opt_value_from_fn("--pathway", parse_pathway).unwrap().unwrap_or_default();
        let main_ssd_path =
            pargs.opt_value_from_fn("--main-ssd-path", parse_ssd_path).unwrap().unwrap_or(stage_ssd_path);
        let main_chunk_len =
            pargs.opt_value_from_fn("--main-ssd-chunk-len", parse_ssd_chunk_len).unwrap().or(stage_chunk_len);
        let main_pathway =
            pargs.opt_value_from_fn("--main-pathway", parse_pathway).unwrap().unwrap_or(stage_pathway);
        let stage_scan_options = Mamba3ScanOptions::new(stage_ssd_path)
            .with_chunk_len(stage_chunk_len)
            .with_pathway(stage_pathway);
        let main_scan_options =
            Mamba3ScanOptions::new(main_ssd_path).with_chunk_len(main_chunk_len).with_pathway(main_pathway);
        let scan_options =
            (MambaScanOptions::Mamba3(stage_scan_options), MambaScanOptions::Mamba3(main_scan_options));
        let model = ModelFlags::parse(&mut pargs);
        let step_mode = pargs
            .opt_value_from_fn("--step-mode", |value: &str| match value {
                "masked" => Ok(StepMode::Masked),
                "gathered" => Ok(StepMode::Gathered),
                other => Err(format!("--step-mode must be 'masked' or 'gathered', got {other:?}")),
            })
            .unwrap()
            .unwrap_or_default();
        let show_chunks = pargs.contains("--show-chunks");
        let chunk_log = pargs.opt_value_from_str("--chunk-log").unwrap().unwrap_or(100);
        let prompting = Prompting {
            prompts: pargs.values_from_str("--prompt").unwrap(),
            continuations: pargs.opt_value_from_str("--continuations").unwrap().unwrap_or(1),
            temperature: pargs
                .opt_value_from_str("--temperature")
                .unwrap()
                .unwrap_or(PROMPT_TEMPERATURE),
        };
        assert!(prompting.continuations >= 1, "--continuations must be at least 1");
        let context_use = pargs.contains("--context-use");
        let context_batch = pargs.opt_value_from_str("--context-batch").unwrap().unwrap_or(BATCH);
        assert!(context_batch >= 1, "--context-batch must be at least 1");
        let context_stories: Option<usize> = pargs.opt_value_from_str("--context-stories").unwrap();
        assert!(context_stories != Some(0), "--context-stories must be at least 1");
        let long_stories = pargs.contains("--long-stories");
        let chunk_probe = pargs.contains("--chunk-probe");
        let chunk_probe_valid =
            pargs.opt_value_from_str("--chunk-probe-valid").unwrap().unwrap_or(CHUNK_PROBE_VALID);
        let attn_capacity: Option<usize> = pargs.opt_value_from_str("--attn-capacity").unwrap();
        assert!(attn_capacity != Some(0), "--attn-capacity must be at least 1");
        finish_extra(pargs);
        Self {
            overrides,
            training_step_flags,
            scan_options,
            model,
            step_mode,
            show_chunks,
            chunk_log,
            prompting,
            context_use,
            context_batch,
            context_stories,
            long_stories,
            chunk_probe,
            chunk_probe_valid,
            attn_capacity,
        }
    }
}
