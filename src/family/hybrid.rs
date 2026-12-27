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
//! **The options.** The options of a hybrid stack are [`MambaHybridOptions`],
//! the pair `(MambaScanOptions, SoftmaxAttentionOptions)`. A `Left` layer
//! reads the first half, and a `Right` layer reads the second half.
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
use burn_stack::modules::{EitherBlock, EitherBlockConfig, EitherCache, LatentNetwork, ModelConfigExt, VocabNetwork};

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
