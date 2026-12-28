//! # burn-mamba — Mamba-1/2/3 selective state space models on Burn
//!
//! An experimental implementation of the
//! [Mamba-1](https://arxiv.org/abs/2312.00752),
//! [Mamba-2](https://arxiv.org/abs/2405.21060), and
//! [Mamba-3](https://arxiv.org/abs/2603.15569) SSM architectures on top of the
//! [Burn](https://github.com/tracel-ai/burn/) deep learning framework. It also
//! has a softmax attention family, with the rotary position embedding of Burn
//! (ADR-0013).
//!
//! The crate ports the official CUDA/Triton kernels to standard, portable Burn
//! tensor operations. It has **no custom kernels**, so the same code runs on
//! every backend (CPU, WGPU, CUDA, Metal, LibTorch, …).
//!
//! ## Module families
//!
//! Each Mamba family has its own module and supplies one causal block. The block
//! implements [`Block`](burn_stack::modules::Block) and
//! [`CausalBlock`](burn_stack::modules::CausalBlock):
//!
//! - [`mamba1`] — the original selective SSM (conv1d + sequential selective
//!   scan).
//! - [`mamba2`] — Structured State Space Duality (SSD). It recasts the
//!   recurrence as a chunkwise algorithm made of matrix multiplications.
//! - [`mamba3`] — SSD with trapezoidal discretisation, a complex-valued state
//!   transition (a data-dependent rotation of B/C), and MIMO rank expansion.
//!
//! The softmax attention family ([`softmax_attention`]) is not a Mamba family.
//! It supplies two blocks: a causal block that implements both traits, and a
//! block without the causal mask that implements only
//! [`Block`](burn_stack::modules::Block). These blocks are not arms of
//! `MambaBlock`.
//!
//! The block-agnostic [`burn_stack`] crate holds everything around the block.
//! It holds the Pre-LN [`Layer`](burn_stack::modules::Layer), the
//! (virtual-)layer [`Layers`](burn_stack::modules::Layers) stack,
//! the bidirectional block [`BidiBlock`](burn_stack::modules::BidiBlock) and
//! latent/vocab networks. It also holds multi-gate
//! residuals, class tokens, LR and virtual-layer schedules, and the Muon
//! parameter groups. The [`family`] module holds `MambaBlock`, one enum over
//! the three blocks, which selects a family at run time. A layer stack can mix
//! a Mamba family and softmax attention (ADR-0016). The `family::hybrid`
//! module holds the types and the configs of such a hybrid stack, and of an
//! H-Net over hybrid stacks.
//!
//! ## Two execution modes
//!
//! Every causal block of this crate, and each layer and network over it, has a
//! parallel `forward()` (training and prompt prefill) and a recurrent `step()`
//! (token-by-token decoding). A bidirectional stack and the softmax attention
//! block without the causal mask have only the `forward()`. A
//! `forward()` over a sequence equals `step()` unrolled token by token from the
//! same initial cache. The test suites assert this parity on outputs, final
//! cache, and gradients.
//!
//! ## The backend is a run-time value
//!
//! Burn pins the high-level `Tensor`, and so every `Module`, to its global
//! `Dispatch` backend. So the types of this crate have no backend parameter
//! (`Mamba2`, `Mamba2Cache`, … have no `<B>`). The `Device` of a tensor
//! selects the backend at run time, and it also sets autodiff and the dtype.
//! Only the internals of the custom backwards stay generic over a backend `B`.
//! These are the primitive wrapper `F<B, D>`, the `Backward<B, _>` nodes, and
//! the `Autodiff<B>` impls of the `…BackendExt` traits.

#![warn(missing_docs)]
#![allow(clippy::let_and_return)]
#![allow(clippy::module_inception)]

/// Mamba-1: the original selective state space model.
#[cfg(feature = "mamba1")]
pub mod mamba1;
/// Mamba-2: Structured State Space Duality (SSD).
#[cfg(feature = "mamba2")]
pub mod mamba2;
/// Mamba-3: trapezoidal SSD with a complex-valued state transition
/// (a data-dependent rotation) and MIMO.
#[cfg(feature = "mamba3")]
pub mod mamba3;
/// Softmax attention: a causal block and a block without the causal mask,
/// with the rotary position embedding of Burn.
#[cfg(feature = "softmax-attention")]
pub mod softmax_attention;

/// Convenience re-exports: `use burn_mamba::prelude::*;` brings the enabled
/// model families and their public types into scope.
pub mod prelude {
    #[cfg(feature = "mamba1")]
    pub use crate::mamba1::{self, prelude::*};

    #[cfg(feature = "mamba2")]
    pub use crate::mamba2::{self, prelude::*};

    #[cfg(feature = "mamba3")]
    pub use crate::mamba3::{self, prelude::*};

    #[cfg(feature = "softmax-attention")]
    pub use crate::softmax_attention::{self, prelude::*};

    // The run-time family choice (this crate).
    #[cfg(any(feature = "mamba1", feature = "mamba2", feature = "mamba3"))]
    pub use crate::family::{
        MambaBidiLayers, MambaBidiLayersConfig, MambaBlock, MambaBlockConfig, MambaCache,
        MambaHNetVocabNet, MambaHNetVocabNetConfig, MambaLatentNet, MambaLatentNetConfig,
        MambaScanOptions, MambaVocabNet, MambaVocabNetConfig,
    };
    #[cfg(all(feature = "softmax-attention", any(feature = "mamba1", feature = "mamba2", feature = "mamba3")))]
    pub use crate::family::{
        MambaHybridBlock, MambaHybridBlockConfig, MambaHybridCache, MambaHybridHNetVocabNet,
        MambaHybridHNetVocabNetConfig, MambaHybridLatentNet, MambaHybridLatentNetConfig, MambaHybridOptions,
        MambaHybridVocabNet, MambaHybridVocabNetConfig,
    };

    // The block-generic composition layer (`burn-stack`).
    pub use burn_stack::modules::{
        BidiBlockConfig, LatentShape, NetworkShape, OutputMergeConfig, VocabShape,
    };
    pub use burn_stack::prelude::*;
}

#[cfg(any(feature = "mamba1", feature = "mamba2", feature = "mamba3"))]
pub mod family;

pub mod packing;
mod padding;
#[cfg(any(feature = "mamba1", feature = "mamba2", feature = "mamba3"))]
mod row_end;
#[cfg(any(
    feature = "mamba1",
    feature = "mamba2",
    feature = "mamba3",
    feature = "softmax-attention"
))]
mod spec_check;
/// The SSD path: the method that computes the chunkwise SSD scan of Mamba-2
/// and Mamba-3.
#[cfg(any(feature = "mamba2", feature = "mamba3"))]
pub mod ssd_path;
/// The standard SSD scan on primitives: the forward and the analytic backward
/// that Mamba-2 and the double-SSD pathway of Mamba-3 call.
#[cfg(any(feature = "mamba2", feature = "mamba3"))]
pub mod standard_ssd;

/// Re-export of the block-generic composition crate this one builds on, so a
/// dependent can reach `Layer`/`Layers`/networks without naming it separately.
pub use burn_stack;
