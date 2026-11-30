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

    /// The transition rotation that the block applies to `B`/`C`
    /// ([`RotationKind`]).
    pub rotation: RotationKind,

    /// The rotation dimension: the number of B/C entries that turn
    /// ([`Mamba3Config::rotation_dim`]). It is even and `≤ state_rank`. The
    /// rotation turns only the first `rotation_dim` entries of B/C. It is `0`
    /// for [`RotationKind::Real1D`], which rotates nothing.
    pub rotation_dim: usize,

    /// How far one micro-step can rotate, in half-turns per unit `Δ` (see
    /// [`Mamba3Config::rotation_range`]).
    pub rotation_range: f64,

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

    /// The number of rotation angles: `rotation_dim / 2`, one for each pair of
    /// entries. It is `0` for [`RotationKind::Real1D`]. The config checks that
    /// each rotating kind turns at least one pair, so this is `> 0` wherever
    /// the block reads it.
    ///
    /// Python: `num_rope_angles`.
    pub fn num_rotation_angles(&self) -> usize {
        self.rotation_dim / 2
    }

    /// The number of **state** quaternion blocks of the quaternion kinds:
    /// `rotation_dim / 4`. For them, the config checks that it is a whole
    /// number above zero. It is `0` for [`RotationKind::Real1D`]. Nothing
    /// reads it for [`RotationKind::Complex2D`].
    pub fn num_quat_blocks(&self) -> usize {
        self.rotation_dim / 4
    }

    /// The number of in-projection channels of the rotation, per micro-step,
    /// for each [`RotationKind`]:
    ///
    /// - [`Real1D`](RotationKind::Real1D): none. The rotation sub-projections
    ///   of `in_proj` are absent, not of zero width (Burn has no zero-width
    ///   tensors).
    /// - [`Complex2D`](RotationKind::Complex2D): `num_rotation_angles` angle
    ///   channels, shared across heads and scaled per head by `Δ`, as in the
    ///   reference.
    /// - [`Quaternion4D`](RotationKind::Quaternion4D) /
    ///   [`Rotor4D`](RotationKind::Rotor4D):
    ///   `nheads · 3 · num_rotation_blocks` quaternion-generator channels. This
    ///   is one axis·angle generator **per head** and block, sent through
    ///   [`quat_from_scaled_axis`](crate::mamba3::rotation::quat_from_scaled_axis).
    ///   For `Rotor4D`, it is also one generator per *factor*: one for the left
    ///   quaternion and one for the right. For a non-abelian transition, the
    ///   axis holds the expressiveness. Heads that share one axis and differ
    ///   only in `Δ` track one word at different speeds, not different words.
    ///   See
    ///   [`generator_increment`](crate::mamba3::rotation::generator_increment).
    pub fn num_rotation_channels(&self) -> usize {
        match self.rotation {
            // A real transition has no rotation to parameterise.
            RotationKind::Real1D => 0,
            RotationKind::Complex2D => self.num_rotation_angles(),
            // Three generator channels per (head, block) and **per factor**:
            // one factor for Quaternion4D, two for Rotor4D.
            RotationKind::Quaternion4D | RotationKind::Rotor4D => self.nheads * 3 * self.num_rotation_blocks(),
        }
    }

    /// The number of quaternion blocks of the rotation projection and of its
    /// cumulative scan: [`Self::num_quat_blocks`] times
    /// [`RotationKind::quat_factors`]. That is `2 · blocks` for
    /// [`RotationKind::Rotor4D`], whose left and right factors share one
    /// stacked block axis.
    pub fn num_rotation_blocks(&self) -> usize {
        self.num_quat_blocks() * self.rotation.quat_factors()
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

    /// All that the rotation needs, in one place: the algebra,
    /// `rotation_dim`, and the bound of one micro-step. Each site that
    /// computes the rotation of one micro-step ([`Mamba3::forward`],
    /// [`Mamba3::step`]) uses this.
    pub fn rotation_spec(&self) -> RotationSpec {
        RotationSpec {
            kind: self.rotation,
            rotation_dim: self.rotation_dim,
            range: self.rotation_range,
        }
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
