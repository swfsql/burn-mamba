//! # The Mamba-1 block spec
//!
//! [`Mamba1Spec`] holds the sizes and the settings of one [`Mamba1`] block,
//! apart from its parameters. [`Mamba1Config::spec`] computes it, and the
//! block keeps it in [`Mamba1::spec`]. The block reads each size from its
//! spec.
//!
//! [`Mamba1::check_spec`] checks the spec against the parameters (ADR-0012).

use crate::mamba1::prelude::*;
use crate::spec_check::check_shape;
use burn_stack::modules::ActivationBias;

/// The sizes and the settings of one [`Mamba1`] block, apart from its
/// parameters. [`Mamba1Config::spec`] computes it.
#[derive(Debug, Clone, PartialEq)]
pub struct Mamba1Spec {
    /// The inner (expanded) channel width, after the override of
    /// [`Mamba1Config::d_inner`].
    pub d_inner: usize,
    /// The rank of the Δ projection, after the override of
    /// [`Mamba1Config::dt_rank`].
    pub dt_rank: usize,
    /// The size of the `r` axis of the state.
    pub state_rank: usize,
    /// The length of the causal convolution window.
    pub conv_kernel: usize,
    /// The parameters held once per application instead of tied
    /// ([`Mamba1Config::untied`]).
    pub untied: Vec<Mamba1Untied>,
    /// Optional post-activation bias correction for the SiLU activations
    /// ([`Mamba1Config::activation_bias`]).
    pub activation_bias: Option<ActivationBias>,
}

impl Mamba1Spec {
    /// The output width of [`Mamba1::in_proj`]: `2 · d_inner` (`[x | res]`).
    pub fn d_in_proj(&self) -> usize {
        2 * self.d_inner
    }
}

impl Mamba1 {
    /// The full check of the spec. It compares each fact of [`Self::spec`]
    /// with one parameter that carries it, and the width of `in_proj` with
    /// [`Mamba1Spec::d_in_proj`]. It reads `Param::lazy_shape`, so it draws no
    /// lazy parameter.
    ///
    /// The end of [`Mamba1Config::init`] and the start of [`Self::forward`]
    /// and [`Self::step`] run it.
    ///
    /// # Panics
    /// If a shape differs from the spec. A stored tiled block (see
    /// [`burn_stack::utils::untied`]) can have such a shape.
    pub fn check_spec(&self) {
        let spec = &self.spec;
        check_shape("d", &self.d.lazy_shape(), &[(0, "d_inner", spec.d_inner)]);
        check_shape("a_log", &self.a_log.lazy_shape(), &[(1, "state_rank", spec.state_rank)]);
        check_shape(
            "conv1d.weight",
            &self.conv1d.weight.lazy_shape(),
            &[(2, "conv_kernel", spec.conv_kernel)],
        );
        check_shape("dt_proj.weight", &self.dt_proj.weight.lazy_shape(), &[(0, "dt_rank", spec.dt_rank)]);
        check_shape(
            "in_proj.weight",
            &self.in_proj.weight.lazy_shape(),
            &[(1, "d_in_proj()", spec.d_in_proj())],
        );
    }
}
