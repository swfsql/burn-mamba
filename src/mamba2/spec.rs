//! # The Mamba-2 block spec
//!
//! [`Mamba2Spec`] holds the sizes and the settings of one [`Mamba2`] block,
//! apart from its parameters. [`Mamba2Config::spec`] computes it, and the
//! block keeps it in [`Mamba2::spec`]. The spec stores the base facts, and
//! each count is a method. So no stored count can disagree with another one.
//!
//! [`Mamba2::check_spec`] checks the spec against the parameters (ADR-0012).

use crate::mamba2::prelude::*;
use crate::spec_check::{check_in_proj, check_shape};
use burn_stack::modules::ActivationBias;

/// The sizes and the settings of one [`Mamba2`] block, apart from its
/// parameters. [`Mamba2Config::spec`] computes it.
#[derive(Debug, Clone, PartialEq)]
pub struct Mamba2Spec {
    /// The number of SSM heads.
    ///
    /// Paper: `H`. Python: `nheads`.
    pub nheads: usize,
    /// The width of each head.
    ///
    /// Paper: `P`. Python: `headdim`.
    pub per_head_dim: usize,
    /// The size of the `r` axis of the state `h ∈ ℝ^{state_rank×per_head_dim}`
    /// of each head.
    ///
    /// Paper: `N`. Python: `d_state`.
    pub state_rank: usize,
    /// The number of B/C groups for grouped SSM heads (as in grouped-query
    /// attention). `ngroups` divides `nheads`. The `nheads/ngroups` heads of a
    /// group share the same B and C projections, but each head has its own
    /// X, A and Z projections.
    ///
    /// Paper: `G`. Python: `ngroups`.
    pub ngroups: usize,
    /// The length of the causal convolution window.
    ///
    /// Python: `d_conv`.
    pub conv_kernel: usize,
    /// The hard clamp of Δ after the softplus: `Δ ∈ [dt_limit.0, dt_limit.1]`.
    ///
    /// It prevents degenerate discretisations. At Δ → 0, Ā → 1 and the state
    /// never decays. At Δ → ∞, Ā → 0 and each token erases the state.
    pub dt_limit: (f64, f64),
    /// The parameters held once per application instead of tied
    /// ([`Mamba2Config::untied`]).
    pub untied: Vec<Mamba2Untied>,
    /// Optional post-activation bias correction for the SiLU activations
    /// ([`Mamba2Config::activation_bias`]).
    pub activation_bias: Option<ActivationBias>,
}

impl Mamba2Spec {
    /// `d_inner = nheads · per_head_dim`, the inner (expanded) channel width.
    pub fn d_inner(&self) -> usize {
        self.nheads * self.per_head_dim
    }

    /// `conv_dim = d_inner + 2 · ngroups · state_rank`.
    ///
    /// The depthwise convolution processes `x`, `B` and `C` concatenated:
    /// `d_inner` channels for x, and `ngroups · state_rank` channels each for
    /// B and C.
    pub fn conv_dim(&self) -> usize {
        self.d_inner() + 2 * self.ngroups * self.state_rank
    }

    /// The output width of the in-projection, `[z | xbc | dt_raw]`:
    /// `d_inner + conv_dim + nheads`.
    pub fn d_in_proj(&self) -> usize {
        self.d_inner() + self.conv_dim() + self.nheads
    }

    /// The width of the trailing Δ sub-projection, `nheads`. Under
    /// [`Mamba2Untied::InProjTail`], it is in [`Mamba2::in_proj_tail`].
    pub fn d_in_proj_tail(&self) -> usize {
        self.nheads
    }
}

impl Mamba2 {
    /// The full check of the spec. It compares each fact of [`Self::spec`]
    /// with one parameter that carries it, and the widths of `in_proj` and
    /// `in_proj_tail` with the spec. It reads `Param::lazy_shape`, so it
    /// draws no lazy parameter.
    ///
    /// The end of [`Mamba2Config::init`] and the start of
    /// [`Self::forward_packed`] and [`Self::step`] run it.
    ///
    /// # Panics
    /// If a shape differs from the spec. A stored tiled block (see
    /// [`burn_stack::utils::untied`]) can have such a shape.
    pub fn check_spec(&self) {
        let spec = &self.spec;
        check_shape("a_log_h", &self.a_log_h.lazy_shape(), &[(0, "nheads", spec.nheads)]);
        check_shape("norm.gamma", &self.norm.gamma.lazy_shape(), &[(0, "d_inner()", spec.d_inner())]);
        check_shape(
            "conv1d.weight",
            &self.conv1d.weight.lazy_shape(),
            &[(0, "conv_dim()", spec.conv_dim()), (2, "conv_kernel", spec.conv_kernel)],
        );
        check_in_proj(
            &self.in_proj,
            self.in_proj_tail.as_ref(),
            spec.d_in_proj(),
            spec.d_in_proj_tail(),
            spec.untied.contains(&Mamba2Untied::InProjTail),
        );
    }
}
