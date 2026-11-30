//! # Mamba-1
//!
//! The original selective state space model. Mamba-1 runs a **sequential
//! selective scan**. It has no SSD and no backend-extension trait.
//!
//! - [`mamba1`](crate::mamba1::mamba1) — the selective-SSM block.
//! - [`cache`](crate::mamba1::cache) — the conv window and the state that
//!   the block carries between calls.
//! - [`spec`](crate::mamba1::spec) — the block spec: the sizes and the
//!   settings of one block, apart from its parameters.
//!
//! The layers, the networks and the bidirectional stacks are the
//! family-generic types in [`burn_stack::modules`]. [`crate::family`] selects
//! the block at run time.

pub mod cache;
pub mod mamba1;
pub mod spec;

/// Public re-exports for Mamba-1.
pub mod prelude {
    use super::*;
    pub use cache::Mamba1Cache;
    pub use mamba1::{Mamba1, Mamba1Config, Mamba1Untied};
    pub use spec::Mamba1Spec;
}
