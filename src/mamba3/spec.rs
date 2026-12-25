//! # The Mamba-3 block spec
//!
//! [`Mamba3Spec`] holds the sizes and the settings of one [`Mamba3`] block,
//! apart from its parameters. [`Mamba3Config::spec`] computes it, and the
//! block keeps it in [`Mamba3::spec`]. The spec stores the base facts, and
//! each count is a method. So no stored count can disagree with another one.
//! A formula whose inputs are only on the config stays on the config, for
//! example [`Mamba3Config::rotation_dim`].
//!
//! The in-projection layout (`Mamba3Spec::in_proj_layout`), the
//! discretisation ([`Mamba3Spec::tap_pattern_spec`]) and the rotation
//! ([`Mamba3Spec::rotation_spec`]) read the sizes and the settings together,
//! from this one value.
//!
//! [`Mamba3::check_spec`] checks the spec against the parameters (ADR-0012).

use crate::mamba3::in_proj_layout::InProjLayout;
use crate::mamba3::prelude::*;
use crate::mamba3::rotation::RotationSpec;
use crate::mamba3::tap_pattern::TapPatternSpec;
use crate::spec_check::{check_in_proj, check_shape};
use burn_stack::modules::ActivationBias;

/// The sizes and the settings of one [`Mamba3`] block, apart from its
/// parameters. [`Mamba3Config::spec`] computes it.
#[derive(Debug, Clone, PartialEq)]
pub struct Mamba3Spec {
    /// The number of SSM heads.
    ///
    /// Paper: `H`. Python: `nheads`.
    pub nheads: usize,

    /// The width of each head.
    ///
    /// Paper: `P`. Python: `headdim`.
    pub per_head_dim: usize,

    /// The size of the `r` axis of the state.
    ///
    /// Paper: `N`. Python: `d_state`.
    pub state_rank: usize,

    /// The number of B/C groups. It divides `nheads`.
    ///
    /// Paper: `G`. Python: `num_bc_heads`.
    pub ngroups: usize,

    /// The MIMO rank. `1` is SISO (standard Mamba-3).
    ///
    /// Paper: `R`. Python: `mimo_rank`.
    pub mimo_rank: usize,

    /// The micro-steps per token: the `u` of MambaProduct, the dial that
    /// DeltaProduct turns (see [`Mamba3Config::micro_steps`] and
    /// [`crate::mamba3::product`]). `1` is stock Mamba-3.
    pub micro_steps: usize,

    /// The resolved transition rotation of the block ([`RotationSpec`]):
    /// how many `Rotor4D`, `Quaternion4D`, `Complex2D` and `Real1D` blocks
    /// occupy `state_rank`, and the micro-step angle bound.
    pub rotation: RotationSpec,

    /// The earlier sample(s) that the `β` tap of the trapezoid reads
    /// ([`TapPattern`]).
    pub tap_pattern: TapPattern,

    /// The hard clamp of Δ after the softplus.
    pub dt_limit: (f64, f64),

    /// The minimum absolute value of A: `A ∈ (−∞, −a_floor]`.
    pub a_floor: f64,

    /// How the block forms the decay ([`Gain`]).
    pub gain: Gain,

    /// Whether each head carries a tropical register ([`Tropical`]).
    pub tropical: Tropical,

    /// Whether the `mimo_rank == 1` specialized *chunkwise* kernel is on (see
    /// [`Mamba3Config::siso_specialization`]).
    ///
    /// A speed setting: both branches compute the same values and gradients.
    pub siso_specialization: bool,

    /// Whether the `mimo_rank == 1` specialized *per-token* kernels are on
    /// (see [`Mamba3Config::siso_specialization_decode`]). A speed setting,
    /// with the opposite backend preference.
    pub siso_specialization_decode: bool,

    /// The parameters held once per application instead of tied
    /// ([`Mamba3Config::untied`]).
    pub untied: Vec<Mamba3Untied>,

    /// Optional post-activation bias correction for the output gate SiLU
    /// ([`Mamba3Config::activation_bias`]).
    pub activation_bias: Option<ActivationBias>,
}

impl Mamba3Spec {
    /// `d_inner = nheads · per_head_dim`, the inner (expanded) channel width.
    pub fn d_inner(&self) -> usize {
        self.nheads * self.per_head_dim
    }

    /// The width of one B or C projection: `ngroups · state_rank · mimo_rank`.
    pub fn bc_width(&self) -> usize {
        self.ngroups * self.state_rank * self.mimo_rank
    }

    /// The rotated `state_rank` entries: `4·r + 4·q + 2·c`. It is `0` for a
    /// real-only block.
    pub fn rotation_dim(&self) -> usize {
        self.rotation.rotation_dim()
    }

    /// The number of `Complex2D` rotation angles (`complex_blocks`). It is `0`
    /// when `Complex2D` has no blocks.
    ///
    /// Python: `num_rope_angles`.
    pub fn num_rotation_angles(&self) -> usize {
        self.rotation.complex_blocks
    }

    /// The number of `Quaternion4D` 4-blocks (`quat_blocks`).
    pub fn num_quat_blocks(&self) -> usize {
        self.rotation.quat_blocks
    }

    /// The number of `Rotor4D` 4-blocks (`rotor_blocks`).
    pub fn num_rotor_blocks(&self) -> usize {
        self.rotation.rotor_blocks
    }

    /// The number of in-projection channels of the rotation, per micro-step:
    /// `nheads · 3 · (2·rotor_blocks + quat_blocks) + complex_blocks`.
    ///
    /// - When all rotating kinds have zero blocks (pure `Real1D`), this is `0`,
    ///   and the `rotation` channel group is absent from `in_proj`.
    /// - `Complex2D` adds `complex_blocks` angle channels shared across heads
    ///   and scaled per head by `Δ`.
    /// - `Rotor4D` and `Quaternion4D` add `nheads · 3 · (2·r + q)` per-head
    ///   quaternion-generator channels, passed through
    ///   [`quat_from_scaled_axis`](crate::mamba3::rotation::quat_from_scaled_axis).
    ///   See
    ///   [`generator_increment`](crate::mamba3::rotation::generator_increment).
    pub fn num_rotation_channels(&self) -> usize {
        self.rotation.total_channels(self.nheads)
    }

    /// The number of quaternion factors in the shared quaternion scan:
    /// `2 · rotor_blocks + quat_blocks`.
    pub fn num_rotation_blocks(&self) -> usize {
        self.rotation.quat_stack_blocks()
    }

    /// The table of the channel groups that the block projects.
    ///
    /// # Panics
    /// If a group that the block projects has a width of zero.
    pub(crate) fn in_proj_layout(&self) -> InProjLayout {
        InProjLayout::new(self)
    }

    /// The output width of the in-projection: the sum of the channel groups
    /// in the layout of [`Mamba3::in_proj`].
    pub fn d_in_proj(&self) -> usize {
        self.in_proj_layout().d_in_proj()
    }

    /// The width of the channel groups from `dd_dt` on, in the layout of
    /// [`Mamba3::in_proj`]. [`Mamba3Untied::InProjTail`] moves them into
    /// [`Mamba3::in_proj_tail`].
    pub fn d_in_proj_tail(&self) -> usize {
        self.in_proj_layout().d_in_proj_tail()
    }

    /// All that the discretisation needs, in one place: the tap pattern, the
    /// micro-steps and the two clamps. The micro-steps are the period of the
    /// token boundaries, where a tap can close. Each site that computes the
    /// masses of the trapezoid ([`Mamba3::forward`], [`Mamba3::step`]) uses
    /// this.
    pub fn tap_pattern_spec(&self) -> TapPatternSpec {
        TapPatternSpec {
            pattern: self.tap_pattern,
            micro_steps: self.micro_steps,
            dt_limit: self.dt_limit,
            a_floor: self.a_floor,
        }
    }

    /// All that the rotation needs, in one place: the block counts and the
    /// bound of one micro-step. Each site that computes the rotation of one
    /// micro-step ([`Mamba3::forward`], [`Mamba3::step`]) uses this.
    pub fn rotation_spec(&self) -> RotationSpec {
        self.rotation
    }

    /// Whether the specialized `mimo_rank == 1` **per-token** kernels run:
    /// the block is SISO **and** [`Self::siso_specialization_decode`] is
    /// `true`.
    ///
    /// The chunkwise counterpart is [`Self::siso_specialization`]. It goes to
    /// its kernel as a field of the SSD input bundle, not through a method.
    ///
    /// It is only a speed choice (see
    /// [`Mamba3Config::siso_specialization_decode`]).
    pub fn use_siso_decode_kernels(&self) -> bool {
        self.mimo_rank == 1 && self.siso_specialization_decode
    }
}

impl Mamba3 {
    /// The full check of the spec. It compares each fact of [`Self::spec`]
    /// with one parameter that carries it, and the widths of `in_proj` and
    /// `in_proj_tail` with the spec. It reads `Param::lazy_shape`, so it
    /// draws no lazy parameter.
    ///
    /// The end of [`Mamba3Config::init`] and the start of
    /// [`Self::forward_packed`] and [`Self::step`] run it.
    ///
    /// # Panics
    /// If a shape differs from the spec. A stored tiled block (see
    /// [`burn_stack::utils::untied`]) can have such a shape.
    pub fn check_spec(&self) {
        let spec = &self.spec;
        check_shape("d_h", &self.d_h.lazy_shape(), &[(0, "nheads", spec.nheads)]);
        check_shape(
            "out_proj.weight",
            &self.out_proj.weight.lazy_shape(),
            &[(0, "d_inner()", spec.d_inner())],
        );
        check_shape(
            "b_bias_hmr",
            &self.b_bias_hmr.lazy_shape(),
            &[(1, "mimo_rank", spec.mimo_rank), (2, "state_rank", spec.state_rank)],
        );
        let layout = spec.in_proj_layout();
        check_in_proj(
            &self.in_proj,
            self.in_proj_tail.as_ref(),
            layout.d_in_proj(),
            layout.d_in_proj_tail(),
            spec.untied.contains(&Mamba3Untied::InProjTail),
        );
    }
}
