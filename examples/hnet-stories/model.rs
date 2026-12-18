//! The model config of the `hnet-stories` example: a character-level H-Net of
//! Mamba-3 stacks below 1,000,000 parameters, and the recipe that trains it.
//! See [`model_config`].
//!
//! A parameter search chose both configs here (cased TinyStories, the
//! training recipe of `main.rs`, `< 1M` parameters, `< 3.6 GiB` of VRAM on
//! CUDA):
//!
//! - **2 stages** (the default, 984,479 parameters): 3 characters per stage-0
//!   chunk and 2 stage-0 chunks per stage-1 chunk (6× in total). The router
//!   of each stage reads one position (`MlpPredictor`) and ends a chunk after
//!   it (`End` mode). Stage 1 cuts after the space of a word (`word␣│`).
//! - **1 stage** (`--stages 1`, 998,776 parameters): 1.25 characters per
//!   chunk, a `DeltaMlp` router, and a deeper main stack.
//!
//! All sizes are fixed here. The routing flags of [`ModelFlags`] change only
//! the routing fields of every stage.

use crate::cli::ModelFlags;
use crate::dataset::VOCAB_SIZE;
use burn::prelude::*;
use burn_mamba::prelude::{
    Mamba3Config, Mamba3Untied, MambaBlockConfig, MambaHNetVocabNet, MambaHNetVocabNetConfig, RotationKind,
};
use burn_stack::modules::hnet::{HNetShape, HNetStageShape, HNetVocabShape};
use burn_stack::modules::{LayerUntied, ModelConfigExt, MultiGateResidualConfig, NetworkShape, ResidualsConfig};
use burn_stack::utils::Schedule;

/// The width of every stage and of the main stack. Equal widths need no
/// width projection between the stages.
const WIDTH: usize = 128;

/// The residual streams of the Multi-Gate Residuals of every stack.
const N_STREAM: usize = 4;

/// The learnable start embeddings that open every story (see
/// `HNetVocabNetwork`). The output of the last one is scored against the
/// first character.
const N_START_EMBEDDINGS: usize = 4;

/// The untied parameters of every stage block: each virtual layer has its
/// own copy of these.
const STAGE_UNTIED: [Mamba3Untied; 6] = [
    Mamba3Untied::InProjTail,
    Mamba3Untied::DtBias,
    Mamba3Untied::D,
    Mamba3Untied::BNorm,
    Mamba3Untied::CNorm,
    Mamba3Untied::OutNorm,
];

/// The untied parameters of the main block of the 2-stage config. It keeps
/// `in_proj` whole (tied).
const MAIN_UNTIED: [Mamba3Untied; 5] =
    [Mamba3Untied::DtBias, Mamba3Untied::D, Mamba3Untied::BNorm, Mamba3Untied::CNorm, Mamba3Untied::OutNorm];

/// The H-Net and its training recipe: what a run saves as its model config.
#[derive(Config, Debug)]
pub struct HNetStoriesConfig {
    /// The network.
    pub model: MambaHNetVocabNetConfig,
    /// `Nˢ`: the target mean chunk length of each stage (see `ratio_loss`).
    pub ratio_targets: Vec<f64>,
    /// `α`: the weight of the ratio loss of each stage, beside the language
    /// model loss (the reference value).
    #[config(default = 0.03)]
    pub ratio_weight: f64,
    /// Optional per-stage ratio loss weights `[α⁰, α¹]`, overriding
    /// `ratio_weight` when present.
    #[config(default = "None")]
    pub ratio_weights: Option<Vec<f64>>,
    /// Optional per-stage ratio loss weights at the end of the anneal (see
    /// `ratio_anneal_steps`). `None` keeps the weights constant.
    #[config(default = "None")]
    pub ratio_weights_end: Option<Vec<f64>>,
    /// `[start, end)`: the training steps of the cosine anneal from the ratio
    /// loss weights to `ratio_weights_end`. Before `start` the weights are
    /// the start weights. From `end` on they are `ratio_weights_end`. It must
    /// be present when `ratio_weights_end` is present.
    #[config(default = "None")]
    pub ratio_anneal_steps: Option<Vec<usize>>,
    /// Optional SOMBRERO-style next-character surprisal auxiliary loss weight
    /// on stage 0 (`0.0` disables it).
    #[config(default = 0.0)]
    pub cab_weight: f64,
    /// `λˢ`: the learning-rate multiplier of each stage, then of the main
    /// stack. The embedding and the heads take that of stage 0.
    pub lr_multipliers: Vec<f64>,
}

impl ModelConfigExt for HNetStoriesConfig {
    type Model = MambaHNetVocabNet;
    fn init(&self, device: &Device) -> Self::Model {
        self.model.init(device)
    }
    fn muon_plan(&self) -> burn_stack::optim::MuonPlan {
        self.model.muon_plan()
    }
}

/// A Mamba-3 block at width [`WIDTH`]. `rotation_fraction · state_rank` must
/// be a multiple of 4 under `Quaternion4D` (it rotates whole 4-blocks).
fn mamba3(
    state_rank: usize,
    expand: usize,
    per_head_dim: usize,
    rotation: RotationKind,
    rotation_fraction: f64,
    untied: &[Mamba3Untied],
) -> MambaBlockConfig {
    MambaBlockConfig::Mamba3(
        Mamba3Config::new(WIDTH)
            .with_state_rank(state_rank)
            .with_expand(expand)
            .with_per_head_dim(per_head_dim)
            .with_ngroups(1)
            .with_mimo_rank(1)
            .with_rotation(rotation)
            .with_rotation_fraction(rotation_fraction)
            .with_has_proj_bias(true)
            .with_has_outproj_norm(true)
            .with_untied(untied.to_vec()),
    )
}

/// A stack of `real` real layers that applies them `applied` times
/// (`applied > real`: the real layers cycle, and each virtual layer has its
/// own pre-norm gain). The stack joins its layers with Multi-Gate Residuals,
/// one per virtual layer. The gates start biased towards carry by the depth
/// rule of the MGR paper when the stack has more joins than streams.
fn stack(real: usize, applied: usize) -> NetworkShape {
    assert!(applied >= real && applied >= 2, "a stack applies at least 2 layers, each real layer at least once");
    let n_mixing_layers = applied.saturating_sub(N_STREAM - 1);
    let init_bias =
        if n_mixing_layers > 0 { MultiGateResidualConfig::depth_init_bias(n_mixing_layers) } else { 0.0 };
    let shared = applied > real;
    NetworkShape::new(real)
        .with_n_virtual_layers(shared.then_some((applied, Schedule::Cyclic)))
        .with_residuals(ResidualsConfig::MultiGate {
            n_stream: N_STREAM,
            init_bias,
            init_bias_offset: 0.0,
            per_virtual_layer: true,
        })
        .with_untied(if shared { vec![LayerUntied::Norm] } else { Vec::new() })
}

/// A stage of `flags`, with its encoder and decoder stacks. The decoder
/// merges its residual with a learned gate (`gated_dechunk`, `2·σ(0) = 1` at
/// init).
fn stage(flags: &ModelFlags, encoder: NetworkShape, decoder: NetworkShape) -> HNetStageShape {
    HNetStageShape::with_stacks(encoder, decoder)
        .with_routing_mode(flags.routing_mode)
        .with_router_kind(flags.router_kind)
        .with_learnable_init_smooth(flags.learnable_init_smooth)
        .with_gated_dechunk(true)
}

/// The vocab network around `hnet`. The LM head is untied from the
/// embedding, the softmax is exactly `VOCAB_SIZE`-way (see `tiny-stories`),
/// and every parameter takes the Burn init.
fn vocab_shape(flags: &ModelFlags, hnet: HNetShape) -> HNetVocabShape {
    HNetVocabShape::new(hnet, VOCAB_SIZE)
        .with_pad_vocab_size_multiple(1)
        .with_missing_lm_head(false)
        .with_head_init(None)
        .with_n_start_embeddings(N_START_EMBEDDINGS)
        .with_force_end_on_start(flags.force_end_on_start)
}

/// The character-level H-Net with `flags.stages` stages, and its recipe.
///
/// | Part | 2 stages (default) | 1 stage |
/// |---|---|---|
/// | stage 0 encoder / decoder | 1 real layer ×2 / 2 real layers | 1 real layer ×2 / 1 real layer ×2 |
/// | stage 0 block | rank 96, head 32, `Quaternion4D` 0.042 | rank 128, head 16, `Real1D` |
/// | stage 1 encoder / decoder | 2 real layers / 1 real layer ×2 | – |
/// | stage 1 block | rank 64, head 32, `Quaternion4D` 0.0625 | – |
/// | main stack | 2 real layers ×6 (virtual) | 5 real layers |
/// | main block | expand 1, rank 48, head 16, `Quaternion4D` 0.084 | expand 2, rank 64, head 16, `Quaternion4D` 0.0625 |
/// | router | `MlpPredictor`, `End` | `DeltaMlp`, `End` |
/// | `Nˢ` / `αˢ` | 3, 2 / 0.03, 0.01 | 1.25 / 0.3 |
/// | `λˢ` | 1.2, 1.1, 1.0 | 1.118, 1.0 |
///
/// Every width is 128, and every stage block has `expand = 2`. `×2` is a
/// real layer that the stack applies twice. The routing fields come from
/// `flags`.
///
/// Notes on the 2-stage config:
/// - The second real layer of the stage-1 encoder makes the stage-1 cuts
///   fall after the space of a word (`word␣│`). The stage-1 router reads only
///   that encoder.
/// - `expand = 1` in the main stack frees the parameters of the extra stage
///   layers. In the search, a stage layer gained more than the main width
///   that paid for it.
/// - `α⁰ = 0.03` is the reference value. Early in training, stage 1 then
///   keeps almost no chunk for 10–20 steps while stage 0 is active. After
///   that, stage 1 recovers.
///
/// The 1-stage multipliers are the heuristic of the paper,
/// `λ⁰ = √(Dᴹ/D⁰ · N⁰) = √1.25`. The 2-stage multipliers are smaller than the
/// heuristic (`√6`, `√2`). The search did not tune them.
pub fn model_config(flags: &ModelFlags) -> HNetStoriesConfig {
    match flags.stages {
        1 => {
            let stages = vec![stage(flags, stack(1, 2), stack(1, 2))];
            let hnet = HNetShape::new(stages, stack(5, 5)).with_chunk_multiple(64);
            let model = MambaHNetVocabNetConfig::new(
                vocab_shape(flags, hnet),
                vec![mamba3(128, 2, 16, RotationKind::Real1D, 1.0, &STAGE_UNTIED)],
                mamba3(64, 2, 16, RotationKind::Quaternion4D, 0.0625, &[]),
            );
            HNetStoriesConfig::new(model, vec![1.25], vec![1.118, 1.0]).with_ratio_weights(Some(vec![0.3]))
        }
        2 => {
            let stages = vec![
                stage(flags, stack(1, 2), stack(2, 2)),
                stage(flags, stack(2, 2), stack(1, 2)),
            ];
            let hnet = HNetShape::new(stages, stack(2, 6)).with_chunk_multiple(32);
            let model = MambaHNetVocabNetConfig::new(
                vocab_shape(flags, hnet),
                vec![
                    mamba3(96, 2, 32, RotationKind::Quaternion4D, 0.042, &STAGE_UNTIED),
                    mamba3(64, 2, 32, RotationKind::Quaternion4D, 0.0625, &STAGE_UNTIED),
                ],
                mamba3(48, 1, 16, RotationKind::Quaternion4D, 0.084, &MAIN_UNTIED),
            );
            HNetStoriesConfig::new(model, vec![3.0, 2.0], vec![1.2, 1.1, 1.0])
                .with_ratio_weights(Some(vec![0.03, 0.01]))
        }
        n => panic!("--stages must be 1 or 2, got {n}"),
    }
}
