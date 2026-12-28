//! # Hybrid stacks: Mamba layers and softmax attention layers in one stack
//!
//! A hybrid stack is a layer stack whose real layers hold blocks of more than
//! one family. Its block is [`MambaHybridBlock`], an
//! [`EitherBlock`](burn_stack::modules::EitherBlock) of burn-stack:
//!
//! - `Left` holds a [`MambaBlock`],
//! - `Right` holds a
//!   [`CausalSoftmaxAttention`](crate::softmax_attention::prelude::CausalSoftmaxAttention).
//!
//! `docs/adr/0016-a-hybrid-stack-is-a-layer-stack-of-either-blocks.md` records
//! the decision. The module header of `burn_stack::modules::either` gives the
//! rules of the variants, the options and the caches.
//!
//! **The configs.** [`MambaHybridLatentNetConfig`] and
//! [`MambaHybridVocabNetConfig`] are the pair `{ shape, blocks }`. `blocks`
//! holds one [`MambaHybridBlockConfig`] for each real layer, or one config for
//! all the real layers. The variant of each config selects the family of its
//! real layer. The `Left` configs can hold different Mamba sizes, but the
//! `Left` layers of one stack hold one Mamba family, because
//! [`MambaScanOptions`] is one value.
//!
//! **The hybrid H-Net.** [`MambaHybridHNetVocabNet`] is an H-Net whose stacks
//! are hybrid stacks: each encoder, each decoder and the main stack. Its
//! config [`MambaHybridHNetVocabNetConfig`] holds one list of block configs
//! for each stack, with the list rule above.
//! [`MambaHybridHNetVocabNetConfig::from_mamba`] gives the network of a
//! [`MambaHNetVocabNetConfig`] with each block in the `Left` variant.
//!
//! **The options.** The options of a hybrid stack are [`MambaHybridOptions`],
//! the pair `(MambaScanOptions, SoftmaxAttentionOptions)`. A `Left` layer
//! reads the first half, and a `Right` layer reads the second half. The
//! options of the hybrid H-Net are the pair
//! `(MambaHybridOptions, MambaHybridOptions)`. The stacks of the stages read
//! the first value, and the main stack reads the second value.
//!
//! **The caches.** Each virtual layer starts from the fresh cache of its own
//! real layer. So a cache of a hybrid stack is a [`MambaHybridCache`] of the
//! variant of its real layer.
//!
//! **Packed rows and the gradient horizon.** Softmax attention takes no packed
//! rows and refuses a gradient horizon. So a hybrid stack with an attention
//! layer takes no packed rows, and its config takes no gradient horizon.

use crate::prelude::*;
use burn::config::Config;
use burn::prelude::*;
use burn_stack::modules::{
    EitherBlock, EitherBlockConfig, EitherCache, HNetStageBlocks, HNetVocabNetwork, HNetVocabShape, LatentNetwork,
    ModelConfigExt, VocabNetwork,
};

/// The block of a hybrid stack: a [`MambaBlock`] (`Left`) or a
/// [`CausalSoftmaxAttention`] (`Right`).
pub type MambaHybridBlock = EitherBlock<MambaBlock, CausalSoftmaxAttention>;
/// The cache of a [`MambaHybridBlock`]: a [`MambaCache`] (`Left`) or a
/// [`SoftmaxAttentionCache`] (`Right`).
pub type MambaHybridCache = EitherCache<MambaCache, SoftmaxAttentionCache>;
/// The options of a [`MambaHybridBlock`]. A `Left` block reads the
/// [`MambaScanOptions`], and a `Right` block reads the
/// [`SoftmaxAttentionOptions`].
pub type MambaHybridOptions = (MambaScanOptions, SoftmaxAttentionOptions);
/// The config of a [`MambaHybridBlock`]. Its variant selects the family.
pub type MambaHybridBlockConfig = EitherBlockConfig<MambaBlockConfig, CausalSoftmaxAttentionConfig>;
/// A latent network over a hybrid stack.
pub type MambaHybridLatentNet = LatentNetwork<MambaHybridBlock>;
/// A vocab network over a hybrid stack.
pub type MambaHybridVocabNet = VocabNetwork<MambaHybridBlock>;
/// A hybrid H-Net: an H-Net over hybrid stacks. Each encoder, each decoder
/// and the main stack can hold Mamba layers and attention layers.
pub type MambaHybridHNetVocabNet = HNetVocabNetwork<MambaHybridBlock, MambaHybridBlock>;

/// The serializable config of a [`MambaHybridLatentNet`].
///
/// The rules of the config:
///
/// - `blocks` holds one config for each real layer, or one config for all
///   the real layers. A list of another length panics at the build.
/// - The variant of each config selects the family of its real layer: `Left`
///   for a Mamba block, and `Right` for causal softmax attention.
/// - The options of the network are [`MambaHybridOptions`], the pair
///   `(MambaScanOptions, SoftmaxAttentionOptions)`.
#[derive(Config, Debug)]
pub struct MambaHybridLatentNetConfig {
    /// Everything about the network except its blocks.
    pub shape: LatentShape,
    /// One block config for each real layer, or one config for all the real
    /// layers.
    pub blocks: Vec<MambaHybridBlockConfig>,
}

impl MambaHybridLatentNetConfig {
    /// Allocate and initialise the network on `device`. Each real layer has
    /// the family of its block config.
    pub fn init(&self, device: &Device) -> MambaHybridLatentNet {
        self.shape.init_of(self.blocks.clone(), device)
    }

    /// The [`MuonPlan`] of this network: the specs of each real layer, scoped
    /// to that layer. See [`NetworkShape::muon_plan_of`].
    #[cfg(feature = "optim")]
    pub fn muon_plan(&self) -> MuonPlan {
        self.shape.stack.muon_plan_of(&self.blocks)
    }
}

/// The serializable config of a [`MambaHybridVocabNet`].
///
/// The rules of the config:
///
/// - `blocks` holds one config for each real layer, or one config for all
///   the real layers. A list of another length panics at the build.
/// - The variant of each config selects the family of its real layer: `Left`
///   for a Mamba block, and `Right` for causal softmax attention.
/// - The options of the network are [`MambaHybridOptions`], the pair
///   `(MambaScanOptions, SoftmaxAttentionOptions)`.
#[derive(Config, Debug)]
pub struct MambaHybridVocabNetConfig {
    /// Everything about the network except its blocks.
    pub shape: VocabShape,
    /// One block config for each real layer, or one config for all the real
    /// layers.
    pub blocks: Vec<MambaHybridBlockConfig>,
}

impl MambaHybridVocabNetConfig {
    /// Allocate and initialise the language model on `device`. Each real
    /// layer has the family of its block config.
    pub fn init(&self, device: &Device) -> MambaHybridVocabNet {
        self.shape.init_of(self.blocks.clone(), device)
    }

    /// The [`MuonPlan`] of this network: the specs of each real layer, scoped
    /// to that layer. See [`NetworkShape::muon_plan_of`].
    #[cfg(feature = "optim")]
    pub fn muon_plan(&self) -> MuonPlan {
        self.shape.stack.muon_plan_of(&self.blocks)
    }
}

/// The serializable config of a [`MambaHybridHNetVocabNet`].
///
/// The rules of the config:
///
/// - `stage_blocks` holds one [`HNetStageBlocks`] for each stage, outermost
///   first. Its `encoder` list builds the encoder of the stage, and its
///   `decoder` list builds the decoder. `main_blocks` builds the main stack.
/// - Each list holds one config for each real layer of its stack, or one
///   config for all the real layers of its stack. A list of another length
///   panics at the build.
/// - The variant of each config selects the family of its real layer: `Left`
///   for a Mamba block, and `Right` for causal softmax attention.
/// - The options of the network are the pair
///   `(MambaHybridOptions, MambaHybridOptions)`. The stacks of the stages read
///   the first [`MambaHybridOptions`], and the main stack reads the second.
/// - A stage can keep each position. So with no sliding window, the attention
///   capacity and the rotary rows of each attention config must cover the
///   longest outermost sequence, in each stack.
#[derive(Config, Debug)]
pub struct MambaHybridHNetVocabNetConfig {
    /// The stacks, the vocabulary and the knobs of the chunking.
    pub shape: HNetVocabShape,
    /// The block config lists of each stage, outermost first. The configs of
    /// a stage set the width of the stage.
    pub stage_blocks: Vec<HNetStageBlocks<MambaHybridBlockConfig>>,
    /// The block configs of the main stack: one config for each real layer,
    /// or one config for all the real layers.
    pub main_blocks: Vec<MambaHybridBlockConfig>,
}

impl MambaHybridHNetVocabNetConfig {
    /// The config of the network of `config`, with each block config in the
    /// `Left` variant. Each stage takes the block config of its stage for each
    /// real layer of its encoder and of its decoder. The main stack takes the
    /// main block config for each real layer.
    pub fn from_mamba(config: &MambaHNetVocabNetConfig) -> Self {
        let stages = &config.shape.hnet.stages;
        let stage_blocks = config
            .stage_blocks
            .iter()
            .enumerate()
            .map(|(s, block)| {
                // A config with more blocks than stages keeps its count, so
                // `init` panics on it as the Mamba config does.
                let has_decoder = stages.get(s).is_some_and(|stage| stage.decoder.is_some());
                HNetStageBlocks::uniform(MambaHybridBlockConfig::Left(block.clone()), has_decoder)
            })
            .collect();
        Self::new(config.shape.clone(), stage_blocks, vec![MambaHybridBlockConfig::Left(config.main_block.clone())])
    }

    /// Allocate and initialise the network on `device`. Each real layer has
    /// the family of its block config.
    pub fn init(&self, device: &Device) -> MambaHybridHNetVocabNet {
        self.shape.init_of(&self.stage_blocks, &self.main_blocks, device)
    }

    /// The [`MuonPlan`] of this network: the specs of each real layer of each
    /// stack, scoped to that layer. See `HNetVocabShape::muon_plan_of` of
    /// `burn-stack`.
    #[cfg(feature = "optim")]
    pub fn muon_plan(&self) -> MuonPlan {
        self.shape.muon_plan_of(&self.stage_blocks, &self.main_blocks)
    }
}

// In method-call syntax, an inherent method has priority over a trait method.
// So `self.init(..)` calls the inherent method above, and these impls do not
// recurse.

impl ModelConfigExt for MambaHybridLatentNetConfig {
    type Model = MambaHybridLatentNet;
    fn init(&self, device: &Device) -> Self::Model {
        self.init(device)
    }
    #[cfg(feature = "optim")]
    fn muon_plan(&self) -> MuonPlan {
        self.muon_plan()
    }
}

impl ModelConfigExt for MambaHybridVocabNetConfig {
    type Model = MambaHybridVocabNet;
    fn init(&self, device: &Device) -> Self::Model {
        self.init(device)
    }
    #[cfg(feature = "optim")]
    fn muon_plan(&self) -> MuonPlan {
        self.muon_plan()
    }
}

impl ModelConfigExt for MambaHybridHNetVocabNetConfig {
    type Model = MambaHybridHNetVocabNet;
    fn init(&self, device: &Device) -> Self::Model {
        self.init(device)
    }
    #[cfg(feature = "optim")]
    fn muon_plan(&self) -> MuonPlan {
        self.muon_plan()
    }
}
