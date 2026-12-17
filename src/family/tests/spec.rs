//! The block spec of each family (ADR-0012), two tests for each family:
//!
//! - **Tiled**: an untie choice tiles a parameter for 3 applications. A
//!   direct read of a size on the stored tiled block then panics.
//! - **Mismatch**: the test replaces `in_proj` with a `Linear` that has one
//!   more output channel. The full check at the start of the forward then
//!   panics. Only the full check reads the width of `in_proj`, so only the
//!   full check gives this message.
//!
//! Each test has the `cfg` of its family, so this file compiles with each
//! family alone.

#[cfg(feature = "mamba1")]
use super::m1;
#[cfg(feature = "mamba2")]
use super::m2;
#[cfg(feature = "mamba3")]
use super::m3;
#[cfg(any(feature = "mamba1", feature = "mamba2", feature = "mamba3"))]
use burn::nn::{Linear, LinearConfig};
#[cfg(any(feature = "mamba1", feature = "mamba2", feature = "mamba3"))]
use burn::prelude::*;
#[cfg(any(feature = "mamba1", feature = "mamba2", feature = "mamba3"))]
use burn_stack::utils::test_helpers::test_device;
#[cfg(any(feature = "mamba1", feature = "mamba2", feature = "mamba3"))]
use burn_stack::utils::untied;

/// A `Linear` with the input width of `in_proj` and one more output channel.
#[cfg(any(feature = "mamba1", feature = "mamba2", feature = "mamba3"))]
fn wider(in_proj: &Linear, device: &Device) -> Linear {
    let [d_model, width] = in_proj.weight.dims();
    LinearConfig::new(d_model, width + 1).init(device)
}

/// A small input of the forward, `x_bsd`: `[1, 4, d_model]`.
#[cfg(any(feature = "mamba1", feature = "mamba2", feature = "mamba3"))]
fn small_input(d_model: usize, device: &Device) -> Tensor<3> {
    Tensor::random([1, 4, d_model], burn::tensor::Distribution::Normal(0.0, 1.0), device)
}

/// `Mamba1Untied::ALog` tiles `a_log`. `fresh_cache` on the stored tiled block
/// reads `a_log`, and it panics.
#[test]
#[cfg(feature = "mamba1")]
#[should_panic(expected = "A tiled block runs only through")]
fn mamba1_fresh_cache_of_a_tiled_block_panics() {
    use crate::mamba1::prelude::Mamba1Untied;
    let device = test_device();
    let block = m1().with_untied(vec![Mamba1Untied::ALog]).init(&device);
    let params = block.untied_params();
    let block = untied::tile(block, &params, 3);
    let _ = block.fresh_cache(1, &device);
}

/// `Mamba2Untied::ALog` tiles `a_log_h`. `nheads()` on the stored tiled block
/// reads `a_log_h`, and it panics.
#[test]
#[cfg(feature = "mamba2")]
#[should_panic(expected = "A tiled block runs only through")]
fn mamba2_nheads_of_a_tiled_block_panics() {
    use crate::mamba2::prelude::Mamba2Untied;
    let device = test_device();
    let block = m2().with_untied(vec![Mamba2Untied::ALog]).init(&device);
    let params = block.untied_params();
    let block = untied::tile(block, &params, 3);
    let _ = block.nheads();
}

/// `Mamba3Untied::D` tiles `d_h`. `nheads()` on the stored tiled block reads
/// `d_h`, and it panics.
#[test]
#[cfg(feature = "mamba3")]
#[should_panic(expected = "A tiled block runs only through")]
fn mamba3_nheads_of_a_tiled_block_panics() {
    use crate::mamba3::prelude::Mamba3Untied;
    let device = test_device();
    let block = m3().with_untied(vec![Mamba3Untied::D]).init(&device);
    let params = block.untied_params();
    let block = untied::tile(block, &params, 3);
    let _ = block.nheads();
}

/// The forward of Mamba-1 checks the width of `in_proj` against the spec.
#[test]
#[cfg(feature = "mamba1")]
#[should_panic(expected = "`in_proj.weight` has shape")]
fn mamba1_forward_checks_the_width_of_in_proj() {
    let device = test_device();
    let config = m1();
    let mut block = config.init(&device);
    block.in_proj = wider(&block.in_proj, &device);
    let x_bsd = small_input(config.d_model, &device);
    let _ = block.forward(x_bsd, None, None);
}

/// The forward of Mamba-2 checks the width of `in_proj` against the spec.
#[test]
#[cfg(feature = "mamba2")]
#[should_panic(expected = "`in_proj.weight` has shape")]
fn mamba2_forward_checks_the_width_of_in_proj() {
    use crate::mamba2::prelude::Mamba2ScanOptions;
    let device = test_device();
    let config = m2();
    let mut block = config.init(&device);
    block.in_proj = wider(&block.in_proj, &device);
    let x_bsd = small_input(config.d_model, &device);
    let _ = block.forward(x_bsd, None, Mamba2ScanOptions::default(), None);
}

/// The forward of Mamba-3 checks the width of `in_proj` against the spec.
#[test]
#[cfg(feature = "mamba3")]
#[should_panic(expected = "`in_proj.weight` has shape")]
fn mamba3_forward_checks_the_width_of_in_proj() {
    use crate::mamba3::prelude::Mamba3ScanOptions;
    let device = test_device();
    let config = m3();
    let mut block = config.init(&device);
    block.in_proj = wider(&block.in_proj, &device);
    let x_bsd = small_input(config.d_model, &device);
    let _ = block.forward(x_bsd, None, Mamba3ScanOptions::default(), None);
}
