//! # Mamba-2
//!
//! Structured State Space Duality (SSD). Mamba-2 recasts the recurrence of the
//! plant as a chunkwise algorithm made of batched matrix multiplications.
//! This form uses tensor cores in training, and it stays exactly equal to the
//! recurrent form that decoding uses. See [`mamba2`](crate::mamba2::mamba2) for
//! the full SSD math.
//!
//! - [`mamba2`](crate::mamba2::mamba2) — the SSD block.
//! - [`cache`](crate::mamba2::cache) — the conv window and the state that
//!   the block carries between calls.
//! - [`scan_options`](crate::mamba2::scan_options) — the scan options: the
//!   SSD path and the chunk length.
//! - [`spec`](crate::mamba2::spec) — the block spec: the sizes and the
//!   settings of one block, apart from its parameters.
//! - [`ssd`](crate::mamba2::ssd) — the pluggable chunkwise SSD paths
//!   (Minimal / Serial / SerialRecalculated) and the backend extension trait.
//!
//! The layers, the networks and the bidirectional stacks are the
//! family-generic types in [`burn_stack::modules`]. [`crate::family`] selects
//! the block at run time.

pub mod cache;
pub mod mamba2;
pub mod scan_options;
pub mod spec;
pub mod ssd;

/// Public re-exports for Mamba-2.
pub mod prelude {
    use super::*;
    pub use crate::ssd_path::SsdPath;
    pub use cache::Mamba2Cache;
    pub use mamba2::{Mamba2, Mamba2Config, Mamba2Untied};
    pub use scan_options::Mamba2ScanOptions;
    pub use spec::Mamba2Spec;
    pub use ssd::Mamba2BackendExt;
    pub use ssd::Mamba2SsdInput;
}
