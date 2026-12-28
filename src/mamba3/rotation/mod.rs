//! # The transition rotation — from real, through `SO(2)`, to `SO(4)`
//!
//! This module owns the data-dependent rotation of the Mamba-3 transition:
//!
//! - the four [`RotationKind`]s,
//! - the mixed [`RotationConfig`] selector,
//! - the resolved [`RotationSpec`],
//! - the cache accumulator ([`RotationState`]),
//! - the one entry point that applies them to `B`/`C` ([`rotate_bc_forward`]).
//!
//! The data-dependent rotation of Mamba-3 gives a **complex-valued** SSM. The
//! state transition factors as a per-head scalar decay times a block-diagonal
//! of `2×2` rotations (paper Prop. *Complex-to-Real SSM Equivalence*).
//! `SO(2) ≅ U(1)` is **abelian**, so the cumulative rotation collapses to a
//! sum of angles, and `B`/`C` absorb it (the "RoPE trick", Prop. *Complex SSM,
//! Data-Dependent RoPE Equivalence*). See
//! [`crate::mamba3::rotation::rope_trick::apply_rope_trick`].
//!
//! The next rung of the ladder is a **quaternion** (`k = 4`) rotational state:
//! the rotation of the transition is in the left-isoclinic subgroup
//! `SU(2) ⊂ SO(4)` instead of `SO(2)`. Unit quaternions under multiplication
//! are `SU(2)`, which is **non-abelian** and has non-solvable finite subgroups
//! (the binary icosahedral group `2I = SL(2,5)`, a double cover of `A₅`). By
//! Barrington's theorem, this lifts the state-tracking that the block can
//! reach from the solvable/`TC⁰` regime (parity, mod-k) toward `NC¹`, which
//! abelian rotations provably cannot reach.
//!
//! ## What survives, what changes
//!
//! The key fact follows from telescoping and orthogonality only, **without**
//! commutativity: the *factoring* of the RoPE trick survives intact. With the
//! **ordered** cumulative rotation `Pₜ = Rₜ Rₜ₋₁ ⋯ R₁`,
//!
//! ```text
//!   Cₜᵀ (Rₜ⋯Rᵢ₊₁) Bᵢ  =  (Pₜᵀ Cₜ)ᵀ (Pᵢᵀ Bᵢ)  =  C̄ₜᵀ B̄ᵢ ,
//! ```
//!
//! so the scalar-decay SSD scan (`L ⊙ C̄B̄ᵀ`) is **unchanged**. Only the
//! projections `B̄ᵢ = Pᵢᵀ Bᵢ`, `C̄ₜ = Pₜᵀ Cₜ` turn.
//!
//! The closed-form sum of angles does not survive. The cumulative rotation
//! comes from an **associative scan over the per-micro-step quaternions**
//! ([`quat_cumprod`]). A product of unit quaternions is again a unit
//! quaternion, so the scan needs no `wrap_angle`. Its rounding drift is small,
//! and [`rotate_bc_forward`] renormalises the prefixes. The cross-chunk carry
//! is one quaternion per block/head, the analogue of [`RotationState::angles_bha`].
//!
//! `SO(2)` ([`apply_rope_trick`]) is the abelian collapse. If each
//! quaternion has one fixed axis, they commute, and [`quat_cumprod`] reduces to
//! a sum of half-angles (asserted in the tests).
//!
//! The collapse holds up to the sign of the generators. `Complex2D` applies
//! `R(+θ)` to `B`/`C`, as the official kernels do. The quaternion kinds apply
//! `conj(Qₜ)`, the direction of the paper. A quaternion kind has no sign flip
//! that absorbs this difference, because `conj(Qₜ)` reverses the order of the
//! factors. So the direct form above is correct only with `conj(Qₜ)`.
//!
//! A person or a tool that compares weights across these kinds must know this.
//! The header of [`crate::mamba3::mamba3`], section 2, gives the direction of
//! `Complex2D`.
//!
//! ## Pipeline (the `k = 4` instantiation of the rotation block)
//!
//! ```text
//!   unit quaternion qₜ per micro-step  (materialise from the in-projection; caller)
//!        │  quat_cumprod (assoc. scan, + cross-chunk carry)
//!        ▼
//!   cumulative rotation Qₜ
//!        │  rotate_state_rank_blocks(B, conj(Qₜ)) , rotate_state_rank_blocks(C, conj(Qₜ))
//!        ▼
//!   B̄, C̄  ──►  standard scalar-decay SSD  (unchanged)
//! ```
//!
//! For [`RotationKind::Rotor4D`], the same pipeline runs with the two factors
//! stacked along the block axis. The last step becomes the two-sided
//! `rotate_state_rank_blocks_two_sided(B, conj(Qₜ), Tₜ)`.
//!
//! ## `SO(4)`: the whole rotation group of a block ([`RotationKind::Rotor4D`])
//!
//! `SU(2)` is only half of the rotations of a 4-block. The general element of
//! `SO(4) ≅ (SU(2)×SU(2))/±1` is the **two-sided** product
//!
//! ```text
//!   Rₜ(v) = qₜ ⊗ v ⊗ p̄ₜ            (a rotor; left factor q, right factor p)
//! ```
//!
//! and everything above survives it, because the factoring uses only "the
//! per-micro-step maps compose, and each is orthogonal". Composing,
//!
//! ```text
//!   Pₜ(v) = Qₜ ⊗ v ⊗ T̄ₜ ,   Qₜ = qₜ⊗⋯⊗q₁ ,  Tₜ = pₜ⊗⋯⊗p₁
//!   Pₜ⁻¹(v) = Qₜ* ⊗ v ⊗ Tₜ    ⇒   B̄ᵢ = Qᵢ* ⊗ Bᵢ ⊗ Tᵢ ,  C̄ₜ likewise
//! ```
//!
//! The conjugation reverses the right-hand order **twice**. So `T` accumulates
//! by the *same* left fold as `Q`: one [`quat_cumprod`] over a doubled block
//! axis, not a second, reversed scan. The cost over
//! [`Quaternion4D`](RotationKind::Quaternion4D) is twice the generator
//! channels, twice the block axis of the scan, and one extra [`quat_mul`] per
//! `B`/`C` application. The SSD scan is still unchanged.
//!
//! Why do this, when the left and right factors *commute* with each other and
//! so add no "more non-abelianness"? Left multiplication is **isoclinic**:
//! `L_q` turns both invariant planes of the block by the same angle. So `SU(2)`
//! cannot give two independent plane angles, and it does not contain the
//! abelian `SO(2)²` rotation that it generalises. The right factor opens the
//! maximal torus (plane angles `a−b`, `a+b` for the half-angles of `q`, `p`),
//! so the ladder `Complex2D ⊂ Rotor4D ⊃ Quaternion4D` is real.
//!
//! `Rotor4D` also contains the adjoint action `v ↦ q ⊗ v ⊗ q̄`, a faithful
//! `SO(3)` on the imaginary part of the block. So `Rotor4D` can track a group
//! like `A₅` as itself, not through its double cover `2I`, where `±g` are one
//! element but two different states.
//! Also, as a representation of `SU(2)×SU(2)`, `ℍ` is the irreducible tensor
//! product `(½,½)`, not `(½,0) ⊕ (0,½)`: no arrangement of left-only blocks
//! reproduces it.
//!
//! `SO(4)` is the ceiling for `k = 4` (the largest norm-preserving transition
//! group of a block). `k = 4` is the last rung with a cheap closed form: at
//! `k = 8` the octonions are non-associative, and the scan itself breaks.
//!
//! ## The bottom rung: [`RotationKind::Real1D`]
//!
//! `k = 1`, the trivial group: no rotation, a purely real transition. It is the
//! ablation that the ladder is measured against. It is *structural*, not a
//! zeroed knob: a real-only block projects no rotation channels, carries empty
//! accumulators in [`RotationState`], and passes `B`/`C` to the SSD scan
//! unchanged. Any dimensions left unused by the rotating blocks fall back to
//! `Real1D`, so every `state_rank >= 1` (including odd ranks) is valid.
//!
//! ## Mixing kinds across `state_rank`
//!
//! [`RotationConfig`] assigns `state_rank` across all four kinds in canonical
//! order `[Rotor4D, Quaternion4D, Complex2D, Real1D]`, either by
//! [`Proportions`](RotationConfig::Proportions) or by explicit
//! [`Blocks`](RotationConfig::Blocks). Along the `state_rank` axis, active
//! slices sit in that same order:
//!
//! ```text
//!   [ Rotor4D (4·r) | Quaternion4D (4·q) | Complex2D (2·c) | Real1D (rem) ]
//! ```
//!
//! Any kind with zero blocks is skipped completely: no in-projection channels,
//! no cache tensor, and no scan or rotation ops. `Rotor4D` and `Quaternion4D`
//! share one stacked quaternion scan of `2·r + q` blocks (`r` left factors, `r`
//! right factors, then `q` quaternion factors), because every scan op acts
//! independently on each block index.
//!
//! Quaternion layout: the last axis has size 4 and holds `(w, x, y, z)`, with
//! `w` the real part. [`Mamba3`](crate::mamba3::mamba3::Mamba3) selects a
//! layout with [`RotationConfig`] and applies it through one [`RotationSpec`].
//! The SSD kernels do not depend on the rotation.

/// The RoPE trick of [`RotationKind::Complex2D`]: the pairwise rotation that
/// `B`/`C` absorb.
pub mod rope_trick;

use crate::mamba3::helpers;
use crate::mamba3::helpers::prefix_sum;
use crate::mamba3::rotation::rope_trick::{apply_rope_trick, apply_rope_trick_partial};
use burn::module::Module;
use burn::prelude::*;
use burn::tensor::einsum;

// ---------------------------------------------------------------------------
// Rotation kind, config, spec and cache accumulator
// ---------------------------------------------------------------------------

/// Which rotational-state algebra acts on a slice of `state_rank` in the
/// data-dependent transition rotation that `B`/`C` absorb.
///
/// - [`Real1D`](RotationKind::Real1D) — the trivial group (1D per block): no
///   rotation. The transition is the plain scalar decay, a **real** SSM. A
///   real-only block projects no rotation channels and caches no tensors.
/// - [`Complex2D`](RotationKind::Complex2D) — the abelian `SO(2)`/complex
///   rotation (2D per block): cumulative *angles* (a prefix sum), applied by
///   [`apply_rope_trick`].
/// - [`Quaternion4D`](RotationKind::Quaternion4D) — the non-abelian
///   `SU(2) ⊂ SO(4)` quaternion rotation (4D per block): a cumulative *product*
///   by [`quat_cumprod`], applied by [`rotate_state_rank_blocks`].
/// - [`Rotor4D`](RotationKind::Rotor4D) — the **whole** rotation group of a
///   4-block, `SO(4) ≅ (SU(2)×SU(2))/±1` (4D per block): a *two-sided*
///   quaternion product `v ↦ q ⊗ v ⊗ p̄`. Two per-micro-step quaternions per
///   block (left and right factors), stacked into the shared quaternion scan.
///
/// The kinds are a ladder, `Real1D ⊂ Complex2D ⊂ Rotor4D` and
/// `Real1D ⊂ Quaternion4D ⊂ Rotor4D`, where the middle two are incomparable.
/// Left multiplication is isoclinic: `L_q` turns both invariant planes of a
/// 4-block by the same angle, so `Quaternion4D` cannot express two independent
/// per-pair angles. The right factor of `Rotor4D` opens the full maximal torus
/// and every element of `SO(4)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum RotationKind {
    /// No rotation: a real transition (1D per block, the trivial group).
    Real1D,
    /// Abelian complex (`SO(2)`) rotation (2D per block). The default.
    #[default]
    Complex2D,
    /// Non-abelian quaternion (`SU(2)`, left-isoclinic) rotation (4D per block).
    Quaternion4D,
    /// Full `SO(4)` rotation of each 4-block: two-sided `v ↦ q ⊗ v ⊗ p̄`.
    Rotor4D,
}

impl RotationKind {
    /// State dimensions occupied by one block of this kind (`4`, `4`, `2`, `1`).
    pub const fn block_dim(self) -> usize {
        match self {
            RotationKind::Rotor4D | RotationKind::Quaternion4D => 4,
            RotationKind::Complex2D => 2,
            RotationKind::Real1D => 1,
        }
    }

    /// How many cumulative-rotation quaternions the accumulator holds per
    /// (head, 4-block): one for [`Quaternion4D`](RotationKind::Quaternion4D),
    /// **two** for [`Rotor4D`](RotationKind::Rotor4D) (the left and right
    /// factors). Meaningless for non-quaternion kinds, where it is 1.
    pub const fn quat_factors(self) -> usize {
        match self {
            RotationKind::Rotor4D => 2,
            RotationKind::Real1D | RotationKind::Complex2D | RotationKind::Quaternion4D => 1,
        }
    }
}

/// Block widths along `state_rank`, in canonical order
/// `[Rotor4D, Quaternion4D, Complex2D, Real1D]`.
const BLOCK_DIMS: [usize; 4] = [4, 4, 2, 1];

/// Assigns the `state_rank` dimensions of a Mamba-3 block across the four
/// [`RotationKind`]s in canonical order
/// `[Rotor4D, Quaternion4D, Complex2D, Real1D]`.
///
/// Two specifications are available:
///
/// - [`Proportions`](RotationConfig::Proportions): relative weights over
///   `state_rank` (normalised by their sum). For example,
///   `[0.125, 0.125, 0.25, 0.5]` gives 12.5% `Rotor4D`, 12.5% `Quaternion4D`,
///   25% `Complex2D` and 50% `Real1D`. `[1.0, 1.0, 1.0, 1.0]` splits the
///   dimension space equally across all four kinds. `[0.0, 0.1, 0.0, 0.0]`
///   puts 100% into `Quaternion4D`. A `0.0` weight skips that kind.
/// - [`Blocks`](RotationConfig::Blocks): exact block counts for each kind. For
///   example, `[1, 0, 4, -1]` gives one `Rotor4D` block, skips `Quaternion4D`,
///   uses four `Complex2D` blocks, and fills the rest with `Real1D`. At most
///   one entry may be `-1` (at any position) to fill the remaining space with
///   as many whole blocks of that kind as fit. A `0` skips that kind.
///
/// In both forms, any unused dimensions left over after whole blocks fit go to
/// `Real1D`, even when `Real1D` is set to `0` or `0.0`. When every dimension is
/// consumed by rotating kinds, `Real1D` has zero entries.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum RotationConfig {
    /// Relative dimension shares for `[Rotor4D, Quaternion4D, Complex2D, Real1D]`.
    Proportions([f64; 4]),
    /// Explicit block counts for `[Rotor4D, Quaternion4D, Complex2D, Real1D]`.
    /// At most one entry may be `-1` to fill the remaining `state_rank`.
    Blocks([isize; 4]),
}

impl Default for RotationConfig {
    fn default() -> Self {
        Self::complex()
    }
}

impl From<RotationKind> for RotationConfig {
    fn from(kind: RotationKind) -> Self {
        Self::pure(kind)
    }
}

impl RotationConfig {
    /// Construct a [`Proportions`](Self::Proportions) rotation config.
    pub const fn proportions(weights: [f64; 4]) -> Self {
        Self::Proportions(weights)
    }

    /// Construct a [`Blocks`](Self::Blocks) rotation config.
    pub const fn blocks(counts: [isize; 4]) -> Self {
        Self::Blocks(counts)
    }

    /// Pure `Real1D` (no rotation): `Blocks([0, 0, 0, -1])`.
    pub const fn real() -> Self {
        Self::Blocks([0, 0, 0, -1])
    }

    /// Full `Complex2D` rotation: `Blocks([0, 0, -1, 0])`.
    pub const fn complex() -> Self {
        Self::Blocks([0, 0, -1, 0])
    }

    /// Full `Quaternion4D` rotation: `Blocks([0, -1, 0, 0])`.
    pub const fn quaternion() -> Self {
        Self::Blocks([0, -1, 0, 0])
    }

    /// Full `Rotor4D` rotation: `Blocks([-1, 0, 0, 0])`.
    pub const fn rotor() -> Self {
        Self::Blocks([-1, 0, 0, 0])
    }

    /// Fill `state_rank` with a single [`RotationKind`] (unused remainder goes
    /// to `Real1D`).
    pub const fn pure(kind: RotationKind) -> Self {
        match kind {
            RotationKind::Rotor4D => Self::rotor(),
            RotationKind::Quaternion4D => Self::quaternion(),
            RotationKind::Complex2D => Self::complex(),
            RotationKind::Real1D => Self::real(),
        }
    }

    /// Put `fraction` of `state_rank` in `kind` and `1.0 - fraction` in
    /// `Real1D`. `fraction` must be in `[0.0, 1.0]`. A fraction of `0.0` skips
    /// `kind` and leaves all dimensions to `Real1D`.
    pub fn partial(kind: RotationKind, fraction: f64) -> Self {
        assert!(
            fraction.is_finite() && (0.0..=1.0).contains(&fraction),
            "rotation fraction must be in [0.0, 1.0], got {fraction}"
        );
        let rest = 1.0 - fraction;
        match kind {
            RotationKind::Real1D => Self::real(),
            RotationKind::Rotor4D => Self::Proportions([fraction, 0.0, 0.0, rest]),
            RotationKind::Quaternion4D => Self::Proportions([0.0, fraction, 0.0, rest]),
            RotationKind::Complex2D => Self::Proportions([0.0, 0.0, fraction, rest]),
        }
    }

    /// Resolve this config against `state_rank` and `range` into concrete block
    /// counts ([`RotationSpec`]).
    ///
    /// # Panics
    /// - If `state_rank == 0` or `range` is not positive and finite.
    /// - Under [`Proportions`](Self::Proportions): if any weight is negative,
    ///   non-finite, or all four weights are zero.
    /// - Under [`Blocks`](Self::Blocks): if any count is `< -1`, more than one
    ///   entry is `-1`, or the explicit blocks exceed `state_rank`.
    pub fn resolve(self, state_rank: usize, range: f64) -> RotationSpec {
        assert!(state_rank > 0, "state_rank must be positive");
        assert!(
            range.is_finite() && range > 0.0,
            "rotation_range must be positive and finite"
        );
        match self {
            Self::Proportions(weights) => {
                for w in weights {
                    assert!(
                        w.is_finite() && w >= 0.0,
                        "rotation proportion must be finite and non-negative, got {w}"
                    );
                }
                let max_w = weights.iter().copied().fold(0.0_f64, f64::max);
                assert!(max_w > 0.0, "at least one rotation proportion must be positive");
                // Rescale by max_w so summing cannot overflow or underflow.
                let norm = weights.map(|w| w / max_w);
                let sum: f64 = norm.iter().sum();

                let mut blocks = [0usize; 3];
                for i in 0..3 {
                    if norm[i] > 0.0 {
                        // Small epsilon avoids losing an exact integer block to
                        // f64 rounding (e.g. 28 * (1/7) / 4 = 0.9999999999999999).
                        let raw = (state_rank as f64 * norm[i]) / (sum * BLOCK_DIMS[i] as f64);
                        blocks[i] = (raw + 1e-12).floor() as usize;
                    }
                }
                let used = blocks[0] * 4 + blocks[1] * 4 + blocks[2] * 2;
                debug_assert!(used <= state_rank);
                RotationSpec {
                    rotor_blocks: blocks[0],
                    quat_blocks: blocks[1],
                    complex_blocks: blocks[2],
                    real_dims: state_rank - used,
                    range,
                    sharing: RotationSharing::default(),
                }
            }
            Self::Blocks(counts) => {
                let mut fill_idx: Option<usize> = None;
                let mut blocks = [0usize; 4];
                for (i, &c) in counts.iter().enumerate() {
                    assert!(c >= -1, "rotation block count must be >= -1, got {c}");
                    if c == -1 {
                        assert!(fill_idx.is_none(), "at most one rotation entry can be -1");
                        fill_idx = Some(i);
                    } else {
                        blocks[i] = c as usize;
                    }
                }
                let used: usize = (0..4)
                    .map(|i| {
                        blocks[i]
                            .checked_mul(BLOCK_DIMS[i])
                            .expect("rotation block dimensions overflow")
                    })
                    .sum();
                assert!(
                    used <= state_rank,
                    "explicit rotation blocks need {used} dims, which exceeds state_rank = {state_rank}"
                );
                let mut rem = state_rank - used;
                if let Some(idx) = fill_idx {
                    let fit = rem / BLOCK_DIMS[idx];
                    blocks[idx] = fit;
                    rem -= fit * BLOCK_DIMS[idx];
                }
                // Any unused dimensions go to Real1D, even when its count is 0.
                blocks[3] += rem;
                RotationSpec {
                    rotor_blocks: blocks[0],
                    quat_blocks: blocks[1],
                    complex_blocks: blocks[2],
                    real_dims: blocks[3],
                    range,
                    sharing: RotationSharing::default(),
                }
            }
        }
    }
}

/// How `in_proj` shares a rotation kind's generators across SSM heads.
///
/// The three modes trade projection channels for head independence. Every mode
/// scales the bounded generators by per-head `Δ`. Shared 4D generators stay
/// non-abelian across time because their input-dependent axis changes at each
/// micro-step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum HeadSharing {
    /// One generator set shared across all heads.
    #[default]
    Shared,
    /// One generator set per B/C group (`ngroups`), repeated across the heads
    /// of each group.
    PerGroup,
    /// One generator set per head (`nheads`).
    PerHead,
}

impl HeadSharing {
    /// Number of projected generator sets across heads (`1`, `ngroups`, or
    /// `nheads`).
    pub const fn count(self, nheads: usize, ngroups: usize) -> usize {
        match self {
            Self::Shared => 1,
            Self::PerGroup => ngroups,
            Self::PerHead => nheads,
        }
    }
}

/// Head-sharing mode for each rotating [`RotationKind`].
///
/// Defaults to [`HeadSharing::PerHead`] for `Rotor4D` and `Quaternion4D`, and
/// [`HeadSharing::Shared`] for `Complex2D` (matching the reference Mamba-3
/// kernels).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RotationSharing {
    /// Head sharing for [`RotationKind::Rotor4D`] generators.
    pub rotor: HeadSharing,
    /// Head sharing for [`RotationKind::Quaternion4D`] generators.
    pub quaternion: HeadSharing,
    /// Head sharing for [`RotationKind::Complex2D`] angles.
    pub complex: HeadSharing,
}

impl Default for RotationSharing {
    fn default() -> Self {
        Self {
            rotor: HeadSharing::PerHead,
            quaternion: HeadSharing::PerHead,
            complex: HeadSharing::Shared,
        }
    }
}

impl RotationSharing {
    /// Apply one [`HeadSharing`] mode to every rotating kind.
    pub const fn all(mode: HeadSharing) -> Self {
        Self {
            rotor: mode,
            quaternion: mode,
            complex: mode,
        }
    }

    /// Project every rotating kind per head (`nheads` sets).
    pub const fn per_head() -> Self {
        Self::all(HeadSharing::PerHead)
    }

    /// Project every rotating kind per B/C group (`ngroups` sets).
    pub const fn per_group() -> Self {
        Self::all(HeadSharing::PerGroup)
    }

    /// Share one generator set across all heads for every rotating kind.
    pub const fn shared() -> Self {
        Self::all(HeadSharing::Shared)
    }

    /// Set the sharing mode of [`RotationKind::Rotor4D`].
    pub const fn with_rotor(mut self, mode: HeadSharing) -> Self {
        self.rotor = mode;
        self
    }

    /// Set the sharing mode of [`RotationKind::Quaternion4D`].
    pub const fn with_quaternion(mut self, mode: HeadSharing) -> Self {
        self.quaternion = mode;
        self
    }

    /// Set the sharing mode of [`RotationKind::Complex2D`].
    pub const fn with_complex(mut self, mode: HeadSharing) -> Self {
        self.complex = mode;
        self
    }
}

/// Resolved rotation block counts and micro-step angle bound for one Mamba-3
/// block. It is part of the block spec.
///
/// Along `state_rank`, the slices lie in canonical order:
/// `[Rotor4D (4·r) | Quaternion4D (4·q) | Complex2D (2·c) | Real1D (rem)]`.
/// [`Mamba3Spec::rotation_spec`](crate::mamba3::spec::Mamba3Spec::rotation_spec)
/// returns it, and [`rotate_bc_forward`], the one site that computes the
/// per-micro-step rotation, takes it. `step` calls it too, so `forward` and
/// `step` cannot drift apart here.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RotationSpec {
    /// Number of `Rotor4D` 4-blocks (`4 · rotor_blocks` state entries).
    pub rotor_blocks: usize,
    /// Number of `Quaternion4D` 4-blocks (`4 · quat_blocks` state entries).
    pub quat_blocks: usize,
    /// Number of `Complex2D` 2-blocks (`2 · complex_blocks` state entries).
    pub complex_blocks: usize,
    /// Number of unrotated `Real1D` entries.
    pub real_dims: usize,
    /// The per-micro-step matrix-phase bound in half-turns (`π`) per unit `Δ`
    /// ([`Mamba3Config::rotation_range`](crate::mamba3::mamba3::Mamba3Config::rotation_range)):
    /// `Complex2D` bounds `|θ| < range · π · Δ`, and each 4D quaternion factor
    /// bounds `‖g‖ < 2 · range · π · Δ` (half-angle `‖g‖/2 < range · π · Δ`).
    pub range: f64,
    /// Per-family head-sharing modes for `Rotor4D`, `Quaternion4D`, and
    /// `Complex2D`
    /// ([`Mamba3Config::rotation_sharing`](crate::mamba3::mamba3::Mamba3Config::rotation_sharing)).
    pub sharing: RotationSharing,
}

impl RotationSpec {
    /// Return a copy of this spec with [`Self::sharing`] set to `sharing`.
    pub const fn with_sharing(mut self, sharing: RotationSharing) -> Self {
        self.sharing = sharing;
        self
    }
    /// State dimensions covered by `Rotor4D` blocks (`4 · rotor_blocks`).
    pub const fn rotor_dims(&self) -> usize {
        self.rotor_blocks * 4
    }

    /// State dimensions covered by `Quaternion4D` blocks (`4 · quat_blocks`).
    pub const fn quat_dims(&self) -> usize {
        self.quat_blocks * 4
    }

    /// State dimensions covered by `Complex2D` blocks (`2 · complex_blocks`).
    pub const fn complex_dims(&self) -> usize {
        self.complex_blocks * 2
    }

    /// Total rotated `state_rank` entries (`4·r + 4·q + 2·c`).
    pub const fn rotation_dim(&self) -> usize {
        self.rotor_dims() + self.quat_dims() + self.complex_dims()
    }

    /// Total `state_rank` covered by this spec (`rotation_dim + real_dims`).
    pub const fn state_rank(&self) -> usize {
        self.rotation_dim() + self.real_dims
    }

    /// Number of stacked quaternion factors in the shared quaternion scan:
    /// `2 · rotor_blocks + quat_blocks`.
    ///
    /// Layout along the block axis: `[rotor_left (r) | rotor_right (r) | quat (q)]`.
    pub const fn quat_stack_blocks(&self) -> usize {
        2 * self.rotor_blocks + self.quat_blocks
    }

    /// Whether any 4D quaternion kind (`Rotor4D` or `Quaternion4D`) is active.
    pub const fn has_quats(&self) -> bool {
        self.quat_stack_blocks() > 0
    }

    /// Whether `Complex2D` is active.
    pub const fn has_angles(&self) -> bool {
        self.complex_blocks > 0
    }

    /// Whether no rotating kind is active (pure `Real1D`).
    pub const fn is_real_only(&self) -> bool {
        !self.has_quats() && !self.has_angles()
    }

    /// Per-micro-step `Rotor4D` generator channels:
    /// `sharing.rotor.count(nheads, ngroups) · 3 · (2 · rotor_blocks)`.
    pub const fn rotor_channels(&self, nheads: usize, ngroups: usize) -> usize {
        self.sharing.rotor.count(nheads, ngroups) * 3 * (2 * self.rotor_blocks)
    }

    /// Per-micro-step `Quaternion4D` generator channels:
    /// `sharing.quaternion.count(nheads, ngroups) · 3 · quat_blocks`.
    pub const fn quaternion_channels(&self, nheads: usize, ngroups: usize) -> usize {
        self.sharing.quaternion.count(nheads, ngroups) * 3 * self.quat_blocks
    }

    /// Total per-micro-step 4D generator channels (`Rotor4D + Quaternion4D`).
    pub const fn quat_channels(&self, nheads: usize, ngroups: usize) -> usize {
        self.rotor_channels(nheads, ngroups) + self.quaternion_channels(nheads, ngroups)
    }

    /// Per-micro-step `Complex2D` angle channels:
    /// `sharing.complex.count(nheads, ngroups) · complex_blocks`.
    pub const fn angle_channels(&self, nheads: usize, ngroups: usize) -> usize {
        self.sharing.complex.count(nheads, ngroups) * self.complex_blocks
    }

    /// Total per-micro-step rotation channels in `in_proj`:
    /// `quat_channels(nheads, ngroups) + angle_channels(nheads, ngroups)`.
    pub const fn total_channels(&self, nheads: usize, ngroups: usize) -> usize {
        self.quat_channels(nheads, ngroups) + self.angle_channels(nheads, ngroups)
    }
}

/// The cumulative-rotation accumulator that a Mamba-3 cache carries between
/// calls.
///
/// Each active rotation family keeps its own optional tensor, and any absent
/// family holds `None` (no allocation, no scan, no transfer):
///
/// - `quats_bhk4`: stacked unit quaternions `[batch, nheads, 2·r + q, 4]` for
///   `Rotor4D` (left factors `0..r`, right factors `r..2·r`) and `Quaternion4D`
///   (`2·r..2·r + q`). `None` when `r == 0` and `q == 0`.
/// - `angles_bha`: abelian cumulative angles `[batch, nheads, c]` for
///   `Complex2D`. `None` when `c == 0`.
///
/// When both fields are `None`, the block is pure `Real1D`.
/// [`RotationState::identity`] builds the fresh accumulator for any
/// [`RotationSpec`].
#[derive(Module, Debug)]
pub struct RotationState {
    /// Stacked cumulative unit quaternions `[batch, nheads, 2·r + q, 4]`.
    pub quats_bhk4: Option<Tensor<4>>,
    /// Abelian cumulative rotation angles `[batch, nheads, c]`.
    pub angles_bha: Option<Tensor<3>>,
}

impl RotationState {
    /// The empty accumulator of a pure `Real1D` block.
    pub fn real() -> Self {
        Self {
            quats_bhk4: None,
            angles_bha: None,
        }
    }

    /// Build a [`RotationState`] from its optional quaternion and angle tensors.
    pub fn new(quats_bhk4: Option<Tensor<4>>, angles_bha: Option<Tensor<3>>) -> Self {
        Self {
            quats_bhk4,
            angles_bha,
        }
    }

    /// Build an angle-only accumulator (`Complex2D`).
    pub fn from_angle(angles_bha: Tensor<3>) -> Self {
        Self {
            quats_bhk4: None,
            angles_bha: Some(angles_bha),
        }
    }

    /// Build a quaternion-only accumulator (`Quaternion4D` or `Rotor4D`).
    pub fn from_quats(quats_bhk4: Tensor<4>) -> Self {
        Self {
            quats_bhk4: Some(quats_bhk4),
            angles_bha: None,
        }
    }

    /// Zero-initialised abelian angle accumulator
    /// `[batch, nheads, num_rotation_angles]`.
    pub fn zeros_angle(
        batch: usize,
        nheads: usize,
        num_rotation_angles: usize,
        device: &Device,
    ) -> Self {
        Self::from_angle(Tensor::zeros([batch, nheads, num_rotation_angles], device))
    }

    /// Identity quaternion tensor `[batch, nheads, stack_blocks, 4]`
    /// (every entry is `(1, 0, 0, 0)`).
    pub fn identity_quats(
        batch: usize,
        nheads: usize,
        stack_blocks: usize,
        device: &Device,
    ) -> Tensor<4> {
        let w = Tensor::ones([batch, nheads, stack_blocks, 1], device);
        let xyz = Tensor::zeros([batch, nheads, stack_blocks, 3], device);
        Tensor::cat(vec![w, xyz], 3)
    }

    /// Identity-initialised quaternion accumulator `[batch, nheads, blocks, 4]`.
    pub fn identity_quaternion(
        batch: usize,
        nheads: usize,
        blocks: usize,
        device: &Device,
    ) -> Self {
        Self::from_quats(Self::identity_quats(batch, nheads, blocks, device))
    }

    /// Identity-initialised `SO(4)` accumulator `[batch, nheads, 2·blocks, 4]`.
    pub fn identity_rotor(batch: usize, nheads: usize, blocks: usize, device: &Device) -> Self {
        Self::from_quats(Self::identity_quats(batch, nheads, 2 * blocks, device))
    }

    /// The identity accumulator for `spec`. This is the one place that builds
    /// the rotation state of a fresh cache, for every pathway.
    pub fn identity(
        spec: RotationSpec,
        batch: usize,
        nheads: usize,
        device: &Device,
    ) -> Self {
        let quats_bhk4 = spec
            .has_quats()
            .then(|| Self::identity_quats(batch, nheads, spec.quat_stack_blocks(), device));
        let angles_bha = spec
            .has_angles()
            .then(|| Tensor::zeros([batch, nheads, spec.complex_blocks], device));
        Self {
            quats_bhk4,
            angles_bha,
        }
    }

    /// Check that this accumulator holds neither angles nor quaternions, and
    /// return it. Panics if either tensor is present.
    pub fn expect_real(self) -> Self {
        assert!(
            self.quats_bhk4.is_none() && self.angles_bha.is_none(),
            "RotationState holds active accumulators, expected Real"
        );
        self
    }

    /// Unwrap the abelian angle accumulator. Panics if absent.
    pub fn angle(self) -> Tensor<3> {
        self.angles_bha
            .expect("RotationState holds no angles, expected Angle")
    }

    /// Unwrap the stacked quaternion accumulator. Panics if absent.
    pub fn quats(self) -> Tensor<4> {
        self.quats_bhk4
            .expect("RotationState holds no quaternions, expected Quaternion/Rotor")
    }

    /// Run the [`NaN`/`Inf` guards](burn_stack::modules::misc::sanity) on every
    /// held tensor.
    pub fn sanity(&self) {
        if let Some(a) = &self.angles_bha {
            burn_stack::modules::sanity(a);
        }
        if let Some(q) = &self.quats_bhk4 {
            burn_stack::modules::sanity(q);
        }
    }
}

// ---------------------------------------------------------------------------
// Quaternion algebra on the trailing `(w, x, y, z)` axis
// ---------------------------------------------------------------------------

/// Hamilton product `a ⊗ b` of two quaternion tensors.
///
/// Both inputs have shape `[..., 4]`, with the last axis ordered
/// `(w, x, y, z)`. The product is component-wise and broadcasts over the
/// leading dims. Quaternion multiplication is **non-commutative**
/// (`a ⊗ b ≠ b ⊗ a` in general) but associative.
///
/// With `ℝ⁴` identified with the quaternions, left-multiplication `v ↦ a ⊗ v`
/// is exactly the action of the `4×4` rotation matrix [`quat_to_rot4`]`(a)`.
/// So this is also how a rotation is *applied* to a state/`B`/`C` block (see
/// [`rotate_state_rank_blocks`]).
pub fn quat_mul<const D: usize>(a: Tensor<D>, b: Tensor<D>) -> Tensor<D> {
    let n = D - 1;
    let aw = a.clone().narrow(n, 0, 1);
    let ax = a.clone().narrow(n, 1, 1);
    let ay = a.clone().narrow(n, 2, 1);
    let az = a.narrow(n, 3, 1);
    let bw = b.clone().narrow(n, 0, 1);
    let bx = b.clone().narrow(n, 1, 1);
    let by = b.clone().narrow(n, 2, 1);
    let bz = b.narrow(n, 3, 1);

    // Hamilton product (each term is shape [..., 1]).
    let w = aw.clone() * bw.clone()
        - ax.clone() * bx.clone()
        - ay.clone() * by.clone()
        - az.clone() * bz.clone();
    let x = aw.clone() * bx.clone() + ax.clone() * bw.clone() + ay.clone() * bz.clone()
        - az.clone() * by.clone();
    let y = aw.clone() * by.clone() - ax.clone() * bz.clone()
        + ay.clone() * bw.clone()
        + az.clone() * bx.clone();
    let z = aw * bz + ax * by - ay * bx + az * bw;

    Tensor::cat(vec![w, x, y, z], n)
}

/// Quaternion conjugate `q* = (w, −x, −y, −z)` (shape `[..., 4]`).
///
/// For a **unit** quaternion, `q* = q⁻¹`, and the rotation matrix satisfies
/// `Lₚ⋆ = Lₚᵀ = Lₚ⁻¹`. So the rotation by the *inverse* cumulative rotation
/// (`B̄ = Pᵀ B`) is `rotate_state_rank_blocks(B, conj(Q))`.
pub fn quat_conj<const D: usize>(q: Tensor<D>) -> Tensor<D> {
    let n = D - 1;
    let w = q.clone().narrow(n, 0, 1);
    let xyz = q.narrow(n, 1, 3);
    Tensor::cat(vec![w, -xyz], n)
}

/// Normalise quaternions to unit norm along the last axis (shape `[..., 4]`).
///
/// The block normalises each materialised quaternion here, so it is a real
/// unit quaternion (an element of `SU(2)`). A tiny floor guards the zero
/// quaternion.
pub fn quat_normalize<const D: usize>(q: Tensor<D>) -> Tensor<D> {
    let n = D - 1;
    // Clamp the sum-of-squares *before* `sqrt`. At a zero quaternion the
    // forward `sqrt(0)=0` is fine, but the `sqrt` backward is `1/(2·0)=∞`, and
    // `∞·(2·0)=NaN`. A pre-`sqrt` clamp puts the degenerate point in the flat
    // region of `clamp_min`, so its gradient is a finite 0. A unit quaternion
    // (sumsq=1) is unchanged. The floor also sets a positive lower bound on
    // `norm` for the division.
    //
    // The floor is the dtype-aware `div_eps` on the *sum-of-squares* (a norm
    // floor of `√div_eps`). It must be a representable normal in the working
    // dtype. In f16 a `div_eps²`-sized floor (~5e-7) would underflow below the
    // min-normal (~6.1e-5) and silently do nothing. So the floor on the
    // squared quantity is `div_eps` itself, which is above the denormal floor
    // of each format by construction.
    //
    // The division runs on `1.5·q`. For a near-unit `q` (every use here), the
    // norm is then ≈ 1.5, in the middle of a binade. At a norm ≈ 1, the grid
    // spacing above 1 is twice the spacing below. So in f16, `√Σq²` rounds to
    // exactly 1 for each true norm in `[1 − 1.2e-4, 1 + 4.9e-4)`, the
    // division does nothing there, and the output norm has a mean of
    // `1 + 2e-4`. A product of `L` such factors drifts by `e^(2e-4·L)`: 10% at
    // `L = 512`. At 1.5 the rounding is unbiased, and the norm of a product
    // is a random walk (≈ 0.7% at 512).
    let eps = burn_stack::utils::div_eps(q.dtype());
    let q = q * 1.5;
    let norm = (q.clone() * q.clone()).sum_dim(n).clamp_min(2.25 * eps).sqrt();
    q / norm
}

/// Euclidean norm over the last axis, computed **scale-free** so it cannot
/// overflow. The function divides the components by their (detached) largest
/// magnitude before the squaring, and it multiplies the result by the same
/// magnitude.
///
/// A square of the raw components is the obvious way, and the wrong one here,
/// because the inputs are raw in-projection channels. `‖r‖²` overflows f32 at
/// `|r| ≈ 2e19` and **f16 at `|r| ≈ 250`**, an ordinary activation. The
/// overflow is silent. `∞` divides back to `0`, so a very large generator
/// would give *no* rotation. This is the opposite of the intended "turn as far
/// as the bound allows". The fp16 path of
/// [`RmsNorm`](burn_stack::modules::RmsNorm) uses the same trick for the same
/// reason.
///
/// A `div_eps` floor applies to the sum of squares before the `sqrt`. So a
/// zero vector is in the flat region of `clamp_min` and backpropagates a
/// finite `0`, not the singular `1/(2·0)` of `sqrt`.
///
/// # Shapes
/// - `t`  : `[..., n]`
/// - out  : `[..., 1]`
pub(crate) fn safe_norm<const D: usize>(t: Tensor<D>) -> Tensor<D> {
    let n = D - 1;
    let eps = burn_stack::utils::div_eps(t.dtype());
    // Detached: the rescaling is a numerical device, not part of the function
    // that autodiff differentiates (`d‖t‖/dt = t̂` either way).
    let scale = t.clone().abs().max_dim(n).detach() + eps; // [..., 1]
    let unit = t / scale.clone(); // components ≤ 1
    (unit.clone() * unit).sum_dim(n).clamp_min(eps).sqrt() * scale
}

/// Materialise a unit quaternion from a **scaled rotation vector** `g ∈ ℝ³`
/// (axis · angle) with the exponential map. This is the data-dependent
/// "materialise `Rₜ`" step, the analogue of the `Complex2D` angle
/// `Δₜ · range·π·tanh(ϑₜ)`.
///
/// With `‖g‖ = angle` and the axis `ĝ = g / angle`, it returns the unit
/// quaternion `q = (cos(angle/2), sin(angle/2)·ĝ)`. A vanishing `g` maps to the
/// identity `(1, 0, 0, 0)`. So when a small `Δₜ` (the step size) scales `g`,
/// the rotation is near the identity: a small step size barely turns the
/// state. The `sin(angle/2)/angle` factor is the numerically stable form
/// of the per-component scale near `g = 0` (otherwise `0/0`).
///
/// # Shapes
/// - `g` : `[..., 3]`
/// - out : `[..., 4]` (ordered `(w, x, y, z)`), unit norm.
pub fn quat_from_scaled_axis<const D: usize>(g: Tensor<D>) -> Tensor<D> {
    let n = D - 1;
    // `safe_norm` guards the origin (a zero generator would otherwise hit the
    // singular `sqrt` backward and give NaN). It also keeps the sum of squares
    // from an overflow at large `g`.
    let angle = safe_norm(g.clone()); // [..., 1]
    let w = (angle.clone() * 0.5).cos(); // [..., 1]
    // sin(angle/2) / angle = ½·(1 − angle²/24 + …) → 1/2 as angle → 0 (no
    // rotation). The backward of the division reads `1/angle²`. Near the
    // floor of `safe_norm`, `angle²` underflows to 0 in f16 (`angle ≈ 2e-5`),
    // and the gradient becomes `0·∞ = NaN`. So the division reads the angle
    // floored at `√div_eps`, where `angle² = div_eps` is a normal number. The
    // change of the value is at most `div_eps/24` (relative), which is below
    // the epsilon of the dtype.
    let floored = angle.clamp_min(burn_stack::utils::div_eps(g.dtype()).sqrt());
    let scale = (floored.clone() * 0.5).sin() / floored; // [..., 1]
    let v = g * scale; // [..., 3]
    quat_normalize(Tensor::cat(vec![w, v], n))
}

/// Bound the **magnitude** of a rotation vector and keep its direction:
/// returns `max_angle · tanh(‖r‖) · r̂`.
///
/// This is the quaternion counterpart of the abelian `range·π·tanh(ϑ)`, with a
/// deliberate difference. A squash of each of the three raw channels
/// *separately* would bound the rotation vector to a **cube**. The reachable
/// angle would then depend on the axis (`max_angle` about a coordinate axis,
/// but `√3·max_angle` about the diagonal). Worse, a per-component `tanh` also
/// moves the *direction*, so the axis that a projection selects would depend
/// on the size of the projection. A bound on the norm keeps the axis exactly
/// `r̂` and makes the angle a function of `‖r‖` only, so axis and angle are
/// independent knobs.
///
/// Near `r = 0` the map is `≈ max_angle · r` (the `tanh(n)/n → 1` limit). The
/// sum-of-squares floor is the same pre-`sqrt` clamp as in
/// [`quat_from_scaled_axis`]. It puts the degenerate point in the flat region
/// of `clamp_min`, with the correct finite gradient.
///
/// # Shapes
/// - `r`  : `[..., 3]`
/// - out  : `[..., 3]`, with `‖out‖ ≤ max_angle` (attained once `tanh` saturates).
pub fn bound_rotation_vector<const D: usize>(r: Tensor<D>, max_angle: f64) -> Tensor<D> {
    // `tanh(n)/n = 1 − n²/3 + …`: the same floor as the division in
    // `quat_from_scaled_axis` keeps `n²` a normal number in the backward. The
    // change of the value is at most `div_eps/3` (relative).
    let norm = safe_norm(r.clone()).clamp_min(burn_stack::utils::div_eps(r.dtype()).sqrt()); // [..., 1]
    let scale = norm.clone().tanh() * max_angle / norm;
    r * scale
}

/// Materialise the `4×4` orthogonal matrix of left-multiplication by `q`.
///
/// Maps `q` of shape `[..., 4]` to `[..., 4, 4]` such that, for `v` of shape
/// `[..., 4]`, `Lq · v == quat_mul(q, v)`.  Concretely (rows = output coords,
/// cols = input coords, all in `(w, x, y, z)` order):
///
/// ```text
///   ⎡ w  -x  -y  -z ⎤
///   ⎢ x   w  -z   y ⎥
///   ⎢ y   z   w  -x ⎥
///   ⎣ z  -y   x   w ⎦
/// ```
///
/// For a unit `q` this is orthogonal with `det = 1` (a left-isoclinic
/// rotation). It exists mainly for verification. The cheap way to apply a
/// rotation is [`rotate_state_rank_blocks`] (a quaternion product, no `4×4`
/// matrix). `DR` must equal `D + 1`.
pub fn quat_to_rot4<const D: usize, const DR: usize>(q: Tensor<D>) -> Tensor<DR> {
    assert_eq!(D + 1, DR, "quat_to_rot4 maps rank D to rank D+1");
    let n = D - 1;
    let w = q.clone().narrow(n, 0, 1);
    let x = q.clone().narrow(n, 1, 1);
    let y = q.clone().narrow(n, 2, 1);
    let z = q.narrow(n, 3, 1);

    // Each row is a [..., 4] tensor (the four column entries).
    let row0 = Tensor::cat(vec![w.clone(), -x.clone(), -y.clone(), -z.clone()], n);
    let row1 = Tensor::cat(vec![x.clone(), w.clone(), -z.clone(), y.clone()], n);
    let row2 = Tensor::cat(vec![y.clone(), z.clone(), w.clone(), -x.clone()], n);
    let row3 = Tensor::cat(vec![z, -y, x, w], n);

    // Stack the rows along a freshly inserted row axis → [..., 4, 4].
    Tensor::cat(
        vec![
            row0.unsqueeze_dim::<DR>(n),
            row1.unsqueeze_dim::<DR>(n),
            row2.unsqueeze_dim::<DR>(n),
            row3.unsqueeze_dim::<DR>(n),
        ],
        n,
    )
}

// ---------------------------------------------------------------------------
// Rotation application on the state_rank axis
// ---------------------------------------------------------------------------

/// Apply a per-block quaternion rotation to the `state_rank` axis of `v`.
///
/// `v` has shape `[..., state_rank]` with `state_rank = 4·J`, seen as `J`
/// independent quaternion blocks. `q` has shape `[..., J, 4]` (one unit
/// quaternion per block, the same leading dims as `v`). Returns `q ⊗ v` per
/// block (the rotation `L_q` within each `4`-block), reshaped back to
/// `[..., state_rank]`.
///
/// This generalises the per-pair `2×2` rotation of `Complex2D` to per-block
/// `4×4`.
/// To absorb the *inverse* cumulative rotation into `B`/`C` (`B̄ = Pᵀ B`), pass
/// `q = conj(Qcum)`: `rotate_state_rank_blocks(b, conj(qcum))`.
///
/// `DB` must equal `D + 1` (the block-split inserts the `J` axis).
pub fn rotate_state_rank_blocks<const D: usize, const DB: usize>(
    v: Tensor<D>,
    q: Tensor<DB>,
) -> Tensor<D> {
    assert_eq!(
        D + 1,
        DB,
        "rotate_state_rank_blocks splits one axis into (J, 4)"
    );
    let dims = v.dims();
    let state_rank = dims[D - 1];
    assert_eq!(
        state_rank % 4,
        0,
        "state_rank must be a multiple of 4 (quaternion blocks)"
    );
    let blocks = state_rank / 4;

    // Build the block-split shape [..., J, 4] (rank DB) and the flat shape
    // [..., state_rank] (rank D) for the round trip.
    let mut split_shape = [0usize; DB];
    split_shape[..D - 1].copy_from_slice(&dims[..D - 1]);
    split_shape[DB - 2] = blocks;
    split_shape[DB - 1] = 4;

    let v_blocks = v.reshape(split_shape); // [..., J, 4]
    let rotated = quat_mul(q, v_blocks); // L_q applied per block
    rotated.reshape(dims) // [..., state_rank]
}

/// Apply a per-block **two-sided** quaternion rotation to the `state_rank` axis
/// of `v`: `v ↦ ql ⊗ v ⊗ qr` per 4-block.
///
/// This is the general `SO(4)` element ([`RotationKind::Rotor4D`]). Pass
/// `qr = (1,0,0,0)` to get [`rotate_state_rank_blocks`]. To absorb the
/// *inverse* cumulative rotation into `B`/`C` (`B̄ = P⁻¹B` with
/// `P(v) = Q v T̄`), pass `ql = conj(Q)`, `qr = T`. The conjugate is on the
/// **left** factor only.
///
/// Shapes as [`rotate_state_rank_blocks`]: `v` is `[..., state_rank]`, both
/// quaternions `[..., J, 4]`, and `DB = D + 1`.
pub fn rotate_state_rank_blocks_two_sided<const D: usize, const DB: usize>(
    v: Tensor<D>,
    ql: Tensor<DB>,
    qr: Tensor<DB>,
) -> Tensor<D> {
    assert_eq!(
        D + 1,
        DB,
        "rotate_state_rank_blocks_two_sided splits one axis into (J, 4)"
    );
    let dims = v.dims();
    let state_rank = dims[D - 1];
    assert_eq!(
        state_rank % 4,
        0,
        "state_rank must be a multiple of 4 (quaternion blocks)"
    );

    let mut split_shape = [0usize; DB];
    split_shape[..D - 1].copy_from_slice(&dims[..D - 1]);
    split_shape[DB - 2] = state_rank / 4;
    split_shape[DB - 1] = 4;

    let v_blocks = v.reshape(split_shape); // [..., J, 4]
    quat_mul(quat_mul(ql, v_blocks), qr).reshape(dims)
}

/// Split a stacked `Rotor4D` quaternion tensor `[..., 2·J, 4]` into its
/// `(left, right)` factors, each `[..., J, 4]`.
pub fn split_rotor<const D: usize>(q: Tensor<D>) -> (Tensor<D>, Tensor<D>) {
    let stacked = q.dims()[D - 2];
    assert_eq!(stacked % 2, 0, "a Rotor accumulator stacks two factors");
    let blocks = stacked / 2;
    (
        q.clone().narrow(D - 2, 0, blocks),
        q.narrow(D - 2, blocks, blocks),
    )
}

// ---------------------------------------------------------------------------
// Cumulative rotation scan (the associative, non-abelian replacement for cumsum)
// ---------------------------------------------------------------------------

/// Cumulative (ordered, left-accumulating) quaternion product along the
/// write axis, with a cross-chunk carry.
///
/// This is the non-abelian analogue of the cumulative *sum of angles* of
/// `Complex2D`. Complex rotations compose by adding angles. Quaternions compose
/// by multiplication, which depends on the order, so a real scan is necessary.
///
/// # Shapes
/// - `q_bshj4` : `[batch, sequence, nheads, J, 4]` per-micro-step **unit**
///   quaternions (block count `J = state_rank / 4`).
/// - `init`    : optional carry `[batch, nheads, J, 4]` — the cumulative
///   rotation at the end of the previous chunk (identity `(1,0,0,0)` for a fresh
///   start).
/// - returns `(cum, final_carry)` where `cum` is `[batch, sequence, nheads, J, 4]`
///   with `cum[:, t] = qₜ ⊗ qₜ₋₁ ⊗ ⋯ ⊗ q₀ ⊗ init` (newest on the left, matching
///   `Pₜ = Rₜ ⋯ R₁`), and `final_carry` `[batch, nheads, J, 4]` is `cum[:, −1]`
///   to thread into the next chunk.
///
/// A run over a split sequence, with `final_carry` passed between the parts,
/// is exactly equal to a run over the whole sequence (asserted in the tests).
/// This is the split-prefill / streaming guarantee for the rotation
/// accumulator.
///
/// The implementation is a **Hillis–Steele** inclusive associative scan. The
/// quaternion product is associative (but not commutative), so a log-depth
/// scan applies if the operand order stays newest-on-left. Each doubling round
/// is one full-tensor [`quat_mul`] plus a sequence shift. So the *sequential
/// dependency depth* is `O(log sequence)`, not the `O(sequence)` of a
/// token-by-token loop. The scan gives the same values from a few large
/// batched kernels, instead of thousands of small serialized ones, and with a
/// shallow autodiff graph. A sequential reference (`quat_cumprod_sequential`
/// in the tests module) is the test oracle, asserted equal on values **and**
/// gradients.
pub fn quat_cumprod(q_bshj4: Tensor<5>, init: Option<Tensor<4>>) -> (Tensor<5>, Tensor<4>) {
    let [batch, sequence, nheads, blocks, _four] = q_bshj4.dims();
    let device = q_bshj4.device();

    // Pure prefix product Pₜ = qₜ ⊗ qₜ₋₁ ⊗ ⋯ ⊗ q₀ by Hillis–Steele doubling.
    // Invariant after each round with offset `d`: a[t] holds the product of the
    // window [t .. max(t-2d+1, 0)] (newest on the left). After ⌈log₂ sequence⌉
    // doublings the window covers [t .. 0], i.e. a[t] = Pₜ.
    let mut a = q_bshj4;
    let mut offset = 1usize;
    while offset < sequence {
        // shifted[t] = a[t-offset] for t ≥ offset, else the identity quaternion
        // (1,0,0,0). So the first `offset` prefixes pass through unchanged
        // (a ⊗ identity = a).
        let ident = {
            let w = Tensor::ones([batch, offset, nheads, blocks, 1], &device);
            let xyz = Tensor::zeros([batch, offset, nheads, blocks, 3], &device);
            Tensor::cat(vec![w, xyz], 4)
        };
        let shifted = Tensor::cat(vec![ident, a.clone()], 1).narrow(1, 0, sequence);
        // Recent block (a) on the left, older block (shifted) on the right.
        a = quat_mul(a, shifted);
        offset *= 2;
    }
    // One renormalisation, as in `quat_scan`'s primitive scan. The scan detaches
    // the norm, so the gradient stays that of the plain product, as the
    // recompute backward computes it. On `1.5·a`, as in `quat_normalize`.
    let a = a * 1.5;
    let norm = (a.clone() * a.clone()).sum_dim(4).sqrt().detach();
    let a = a / norm;

    // Fold the cross-chunk carry once: cumₜ = Pₜ ⊗ init. `init` (the previous
    // chunk's final cumulative rotation) is the oldest factor, hence on the
    // right. A missing carry is the identity and needs no multiply.
    let cum = match init {
        Some(init_bhj4) => {
            assert_eq!([batch, nheads, blocks, 4], init_bhj4.dims());
            quat_mul(a, init_bhj4.unsqueeze_dim::<5>(1)) // [batch, 1, nheads, J, 4] broadcasts over seq
        }
        None => a,
    };

    let final_carry = cum.clone().narrow(1, sequence - 1, 1).squeeze_dim::<4>(1); // [batch, nheads, J, 4]
    (cum, final_carry)
}

// ---------------------------------------------------------------------------
// Partial block rotation
// ---------------------------------------------------------------------------

/// Apply a per-block quaternion rotation to the first `rotation_dim` entries
/// of the `state_rank` axis (a multiple of 4). The rest is unchanged. The
/// quaternion analogue of [`apply_rope_trick_partial`].
///
/// `q` has one quaternion per rotated block (`rotation_dim / 4` of them).
/// `DB` must equal `D + 1`.
pub fn rotate_blocks_partial<const D: usize, const DB: usize>(
    v: Tensor<D>,
    q: Tensor<DB>,
    rotation_dim: usize,
) -> Tensor<D> {
    let r = v.dims()[D - 1];
    debug_assert!(
        rotation_dim > 0,
        "a quaternion kind always turns at least one block. A real transition is RotationKind::Real1D"
    );
    if rotation_dim == r {
        rotate_state_rank_blocks::<D, DB>(v, q)
    } else {
        let head = v.clone().narrow(D - 1, 0, rotation_dim);
        let tail = v.narrow(D - 1, rotation_dim, r - rotation_dim);
        let head_rot = rotate_state_rank_blocks::<D, DB>(head, q);
        Tensor::cat(vec![head_rot, tail], D - 1)
    }
}

/// Two-sided counterpart of [`rotate_blocks_partial`]: rotates the first
/// `rotation_dim` entries of the `state_rank` axis by `v ↦ ql ⊗ v ⊗ qr`. The
/// rest is unchanged.
pub fn rotate_blocks_two_sided_partial<const D: usize, const DB: usize>(
    v: Tensor<D>,
    ql: Tensor<DB>,
    qr: Tensor<DB>,
    rotation_dim: usize,
) -> Tensor<D> {
    let r = v.dims()[D - 1];
    debug_assert!(rotation_dim > 0, "see rotate_blocks_partial");
    if rotation_dim == r {
        rotate_state_rank_blocks_two_sided::<D, DB>(v, ql, qr)
    } else {
        let head = v.clone().narrow(D - 1, 0, rotation_dim);
        let tail = v.narrow(D - 1, rotation_dim, r - rotation_dim);
        let head_rot = rotate_state_rank_blocks_two_sided::<D, DB>(head, ql, qr);
        Tensor::cat(vec![head_rot, tail], D - 1)
    }
}

// ---------------------------------------------------------------------------
// Reduction of an angle modulo 2π
// ---------------------------------------------------------------------------

/// Reduce angles modulo `2π` into `[−π, π]`, leaving the autodiff graph intact.
///
/// `sin`/`cos` are `2π`-periodic, so a subtraction of an integer multiple of
/// `2π` does not change the rotation. In f16 and bf16, the dtype cannot hold
/// `2π`, so the subtraction is in two parts (`helpers::sub_periods`).
/// Otherwise, each wrap of the decode cache would lose `1.9·10⁻³` per turn.
///
/// `|angle| ≤ π` keeps precision in low-bit floats. About
/// half of the representable `f16` values are in `|x| ≤ 1`, and the periodic
/// `sin`/`cos` lose accuracy only when the argument drifts to large
/// magnitudes. The same applies to the cumulative angle accumulator. Without
/// this, it would grow without bound over a long sequence or many decode
/// steps.
///
/// The wrap does not remove the rounding of the angle itself. In f16, the
/// spacing at `|angle| ≈ π` is `2⁻⁹ ≈ 2·10⁻³`, and each decode step rounds the
/// sum again. So a long f16 decode drifts: in a numpy simulation, 4096
/// micro-steps of 1–2.5 rad drift by 0.18–0.82 rad. Only an f32 angle scan and an f32
/// angle cache remove this drift.
///
/// The integer multiple `k` is `detach`ed, so autodiff sees it as a constant:
/// `d/dx (x − k·2π) = 1`, and the backward pass is the same as for the
/// unwrapped angle.
pub fn wrap_angle<const D: usize>(angles: Tensor<D>) -> Tensor<D> {
    let two_pi = 2.0 * std::f32::consts::PI;
    let k = (angles.clone().detach() * (1.0f32 / two_pi)).round();
    helpers::sub_periods(angles, k, two_pi)
}

// ---------------------------------------------------------------------------
// Per-micro-step rotation increments (the single definition every site derives from)
// ---------------------------------------------------------------------------

/// The abelian per-micro-step angle increment `θ̂ₜ = Δₜ · range·π·tanh(ϑₜ)`, one per
/// head and rotation pair.
///
/// `DP1 = D + 1`: the function inserts the head axis before the pair axis, so a
/// sequence-shaped call (`rot [b, s, a]`, `dt [b, s, h]`) yields `[b, s, h, a]`
/// and a single-token call (`rot [b, a]`, `dt [b, h]`) yields `[b, h, a]`.
pub fn angle_increment<const D: usize, const DP1: usize>(
    rot: Tensor<D>,
    dt: Tensor<D>,
    range: f64,
) -> Tensor<DP1> {
    assert_eq!(D + 1, DP1, "angle_increment inserts the head axis");
    let bounded = rot.tanh() * (range * std::f64::consts::PI);
    einsum!("...h,...a->...ha", dt, bounded)
}

/// Grouped abelian angle increment supporting [`HeadSharing::Shared`]
/// (`groups = 1`), [`HeadSharing::PerGroup`] (`groups = ngroups`), and
/// [`HeadSharing::PerHead`] (`groups = nheads`).
///
/// `rot` has trailing width `groups · blocks`. Each group repeats across
/// `nheads / groups` heads, and per-head `Δ` scales the bounded angles:
/// `θ̂_{t,h,k} = Δ_{t,h} · range·π·tanh(ϑ_{t,g(h),k})`.
///
/// `DP1 = D + 1`, `DP2 = D + 2`: a sequence call (`rot [b, s, g·a]`,
/// `dt [b, s, h]`) yields `[b, s, h, a]`.
pub fn angle_increment_grouped<const D: usize, const DP1: usize, const DP2: usize>(
    rot: Tensor<D>,
    dt: Tensor<D>,
    blocks: usize,
    groups: usize,
    range: f64,
) -> Tensor<DP1> {
    assert_eq!(D + 1, DP1, "angle_increment_grouped splits (g·a) into (h, a)");
    assert_eq!(D + 2, DP2, "angle_increment_grouped needs DP2 = D + 2 for group expansion");
    let dims = rot.dims();
    let nheads = dt.dims()[D - 1];
    assert!(
        groups > 0 && nheads % groups == 0,
        "rotation angle groups ({groups}) must divide nheads ({nheads})"
    );
    assert_eq!(
        dims[D - 1],
        groups * blocks,
        "Complex2D projects one angle channel per (group, complex block)"
    );
    let mut split = [0usize; DP1];
    split[..D - 1].copy_from_slice(&dims[..D - 1]);
    split[DP1 - 2] = groups;
    split[DP1 - 1] = blocks;
    let bounded = rot.reshape(split).tanh() * (range * std::f64::consts::PI);
    let per_head = if groups == 1 || groups == nheads {
        bounded
    } else {
        let rep = nheads / groups;
        let mut exp = [0usize; DP2];
        exp[..D - 1].copy_from_slice(&dims[..D - 1]);
        exp[D - 1] = groups;
        exp[D] = rep;
        exp[D + 1] = blocks;
        let mut flat = [0usize; DP1];
        flat[..D - 1].copy_from_slice(&dims[..D - 1]);
        flat[DP1 - 2] = nheads;
        flat[DP1 - 1] = blocks;
        bounded.unsqueeze_dim::<DP2>(D).expand(exp).reshape(flat)
    };
    einsum!("...h,...ha->...ha", dt, per_head)
}

/// Per-head quaternion rotation vector `gₜ = Δₜ · 2·range·π·tanh(‖r‖)·r̂`
/// (feed it to [`quat_from_scaled_axis`]).
///
/// Because [`quat_from_scaled_axis`] forms `cos(‖gₜ‖/2)` and `sin(‖gₜ‖/2)`,
/// the factor of `2` aligns the quaternion matrix phase `‖gₜ‖/2` with the
/// abelian phase bound `Δₜ · range·π·tanh(ϑₜ)` of [`angle_increment`].
///
/// The bound acts on the norm, not on each component, so the axis stays
/// `r̂` (see [`bound_rotation_vector`]).
///
/// This helper implements the [`HeadSharing::PerHead`] case (`nheads · 3 · J`
/// channels). See [`generator_increment_grouped`] for [`HeadSharing::Shared`]
/// and [`HeadSharing::PerGroup`]. Shared or grouped 4D generators remain
/// non-abelian across time because `r̂ₜ` varies with every input token.
/// Per-head projections additionally decouple head axes and rotation gating
/// from positive `Δ`.
///
/// `DP1 = D + 1`, `DP2 = D + 2`: a sequence call (`rot [b, s, h·3·J]`,
/// `dt [b, s, h]`) yields `[b, s, h, J, 3]`.
pub fn generator_increment<const D: usize, const DP1: usize, const DP2: usize>(
    rot: Tensor<D>,
    dt: Tensor<D>,
    blocks: usize,
    range: f64,
) -> Tensor<DP2> {
    assert_eq!(D + 1, DP1, "generator_increment splits (3·J) into (J, 3)");
    assert_eq!(
        D + 2,
        DP2,
        "generator_increment also splits off the head axis"
    );
    let dims = rot.dims();
    let nheads = dt.dims()[D - 1];
    assert_eq!(
        dims[D - 1],
        nheads * 3 * blocks,
        "the rotation channels are three generators per (head, quaternion block)"
    );
    // [..., h·3·J] → [..., h, J, 3]
    let mut split = [0usize; DP2];
    split[..D - 1].copy_from_slice(&dims[..D - 1]);
    split[DP2 - 3] = nheads;
    split[DP2 - 2] = blocks;
    split[DP2 - 1] = 3;
    let bounded =
        bound_rotation_vector::<DP2>(rot.reshape(split), 2.0 * range * std::f64::consts::PI);
    // Δ is per head: broadcast it over (J, 3). In the subscripts, `j` is the
    // quaternion block (`J`) and `k` is the generator component (`3`).
    einsum!("...hjk,...h->...hjk", bounded, dt)
}

/// Grouped quaternion rotation vector `gₜ = Δₜ · 2·range·π·tanh(‖r‖)·r̂`
/// supporting [`HeadSharing::Shared`] (`groups = 1`),
/// [`HeadSharing::PerGroup`] (`groups = ngroups`), and
/// [`HeadSharing::PerHead`] (`groups = nheads`).
///
/// `rot` has trailing width `groups · 3 · blocks`. Each group repeats across
/// `nheads / groups` heads, and per-head `Δ` scales the bounded rotation
/// vectors (half-angle `‖gₜ‖/2` bounded by `Δₜ · range · π`).
///
/// `DP1 = D + 1`, `DP2 = D + 2`, `DP3 = D + 3`: a sequence call
/// (`rot [b, s, g·3·J]`, `dt [b, s, h]`) yields `[b, s, h, J, 3]`.
pub fn generator_increment_grouped<
    const D: usize,
    const DP1: usize,
    const DP2: usize,
    const DP3: usize,
>(
    rot: Tensor<D>,
    dt: Tensor<D>,
    blocks: usize,
    groups: usize,
    range: f64,
) -> Tensor<DP2> {
    assert_eq!(D + 1, DP1, "generator_increment_grouped needs DP1 = D + 1");
    assert_eq!(D + 2, DP2, "generator_increment_grouped needs DP2 = D + 2");
    assert_eq!(D + 3, DP3, "generator_increment_grouped needs DP3 = D + 3");
    let dims = rot.dims();
    let nheads = dt.dims()[D - 1];
    assert!(
        groups > 0 && nheads % groups == 0,
        "rotation generator groups ({groups}) must divide nheads ({nheads})"
    );
    assert_eq!(
        dims[D - 1],
        groups * 3 * blocks,
        "4D rotation projects three generators per (group, quaternion factor)"
    );
    let mut split = [0usize; DP2];
    split[..D - 1].copy_from_slice(&dims[..D - 1]);
    split[DP2 - 3] = groups;
    split[DP2 - 2] = blocks;
    split[DP2 - 1] = 3;
    let bounded =
        bound_rotation_vector::<DP2>(rot.reshape(split), 2.0 * range * std::f64::consts::PI);
    let per_head = if groups == 1 || groups == nheads {
        bounded
    } else {
        let rep = nheads / groups;
        let mut exp = [0usize; DP3];
        exp[..D - 1].copy_from_slice(&dims[..D - 1]);
        exp[D - 1] = groups;
        exp[D] = rep;
        exp[D + 1] = blocks;
        exp[D + 2] = 3;
        let mut flat = [0usize; DP2];
        flat[..D - 1].copy_from_slice(&dims[..D - 1]);
        flat[DP2 - 3] = nheads;
        flat[DP2 - 2] = blocks;
        flat[DP2 - 1] = 3;
        bounded.unsqueeze_dim::<DP3>(D).expand(exp).reshape(flat)
    };
    // `j` is the quaternion block (`J`) and `k` is the generator component (`3`).
    einsum!("...hjk,...h->...hjk", per_head, dt)
}

// ---------------------------------------------------------------------------
// Forward / step rotation of B and C (shared by both SSD pathways)
// ---------------------------------------------------------------------------

/// Rotate `B`/`C` for a **full sequence** by the data-dependent transition
/// rotation described by `spec`. Returns the rotated projections and the new
/// cumulative [`RotationState`] for the cache. `step` calls it too, with the
/// `u` positions of its token.
///
/// Active kinds act on contiguous slices of `state_rank` in canonical order:
/// `[Rotor4D (4·r) | Quaternion4D (4·q) | Complex2D (2·c) | Real1D (rem)]`.
/// Any kind with zero blocks is skipped: no channels, no scan and no cache
/// tensor.
///
/// - When `spec` is real-only (`r = q = c = 0`), `B`, `C` and the empty
///   accumulator return unchanged, and `rot_bsa` is `None`.
/// - When `r > 0` or `q > 0`, one shared quaternion scan runs over `2·r + q`
///   stacked factors (`r` left rotor factors, `r` right rotor factors, then `q`
///   quaternion factors).
/// - When `c > 0`, the abelian angle scan runs over `c` angles. When only
///   `Complex2D` (and optional `Real1D`) is active, [`apply_rope_trick_partial`]
///   preserves the reference MIMO half-and-half pair distance (`state_rank/2`).
///   When mixed with 4D blocks, `Complex2D` pairs within its `2·c` slice.
///
/// `B` turns at every position of the write axis, because it writes at all of
/// them. `C` turns only where it is **read**: one position per `read_stride`
/// (`micro_steps`, where `1` keeps the two axes equal). The cumulative rotation
/// covers the whole write axis either way. `C` takes a stride slice of it. See
/// [the read axis](crate::mamba3::product).
///
/// The `mimo_rank` axis is **broadcast**, never indexed: no rotation count has
/// it, in any branch. The `M` ranks share one state, so they share its
/// transition (`info/mamba-3/mimo-as-batch.md` §7).
///
/// `segments` is `(start_bs, origin)` for a packed row, or `None`. `start_bs`
/// (`[batch, sequence]`) is the first position of the segment of each position
/// (`-1` before the first reset of the row). Each segment turns from the
/// `origin` rotation. Its cumulative rotation is that of the whole row,
/// relative to the one before its first position, on top of `origin`
/// (`θₜ − θₛ₋₁ + θ₀`, or `Tₜ ⊗ T̄ₛ₋₁ ⊗ P`). The positions before the first
/// reset continue from `prev`. The returned accumulator is that of the last
/// segment.
///
/// # Shapes
/// - `rot_bsa` : `[batch, sequence, num_rotation_channels]`: contiguous slices
///   `[Rotor4D | Quaternion4D | Complex2D]` sized by `spec.sharing` and
///   `(nheads, ngroups)`. `None` when `spec` is real-only.
/// - `dt_bsh`  : `[batch, sequence, nheads]` (`Δ`).
/// - `b_bsmhr` : `[batch, sequence, mimo_rank, nheads, state_rank]`.
/// - `c_btmhr` : `[batch, sequence / read_stride, mimo_rank, nheads, state_rank]`.
#[allow(clippy::too_many_arguments)]
pub fn rotate_bc_forward(
    rot_bsa: Option<Tensor<3>>,
    dt_bsh: Tensor<3>,
    prev: RotationState,
    b_bsmhr: Tensor<5>,
    c_btmhr: Tensor<5>,
    read_stride: usize,
    ngroups: usize,
    spec: RotationSpec,
    segments: Option<(&Tensor<2, Int>, RotationState)>,
) -> (Tensor<5>, Tensor<5>, RotationState) {
    let [batch, sequence, mimo_rank, nheads, state_rank] = b_bsmhr.dims();
    let tokens = c_btmhr.dims()[1];
    assert_eq!(
        spec.state_rank(),
        state_rank,
        "RotationSpec state_rank mismatch: spec has {}, B has {state_rank}",
        spec.state_rank()
    );
    assert!(
        ngroups > 0 && nheads % ngroups == 0,
        "ngroups ({ngroups}) must be positive and divide nheads ({nheads})"
    );

    if spec.is_real_only() {
        assert!(rot_bsa.is_none(), "a real-only block projects no rotation channels");
        if let Some((_, origin)) = segments {
            let _ = origin.expect_real();
        }
        return (b_bsmhr, c_btmhr, prev.expect_real());
    }

    let rot_bsa = rot_bsa.expect("a rotating spec projects rotation channels");
    let quat_stack = spec.quat_stack_blocks();
    let rotor_ch = spec.rotor_channels(nheads, ngroups);
    let quat_only_ch = spec.quaternion_channels(nheads, ngroups);
    let quat_ch = rotor_ch + quat_only_ch;
    let angle_ch = spec.angle_channels(nheads, ngroups);
    let total_ch = quat_ch + angle_ch;
    assert_eq!(
        rot_bsa.dims()[2],
        total_ch,
        "rotation channel width mismatch"
    );

    let take_ch = |off: usize, w: usize| -> Option<Tensor<3>> {
        if w == 0 {
            None
        } else if off == 0 && w == total_ch {
            Some(rot_bsa.clone())
        } else {
            Some(rot_bsa.clone().narrow(2, off, w))
        }
    };
    let rot_rotor = take_ch(0, rotor_ch);
    let rot_quat_only = take_ch(rotor_ch, quat_only_ch);
    let rot_angle = take_ch(quat_ch, angle_ch);

    let (start_bs, origin_quats, origin_angles) = match segments {
        Some((start_bs, origin)) => (Some(start_bs), origin.quats_bhk4, origin.angles_bha),
        None => (None, None, None),
    };

    let range = spec.range;
    let rotate_pairwise = mimo_rank == 1;

    // ── Shared quaternion scan (Rotor4D + Quaternion4D) ──────────────────────
    let (rotor_factors, quat_conj_bshq4, new_quats) = if quat_stack > 0 {
        let prev_q_bhk4 = prev
            .quats_bhk4
            .expect("RotationState holds no quaternions for an active 4D rotation");
        assert_eq!(
            prev_q_bhk4.dims()[2],
            quat_stack,
            "cache/block quaternion stack mismatch"
        );
        let g_r = rot_rotor.map(|rr| {
            let groups = spec.sharing.rotor.count(nheads, ngroups);
            generator_increment_grouped::<3, 4, 5, 6>(
                rr,
                dt_bsh.clone(),
                2 * spec.rotor_blocks,
                groups,
                range,
            )
        });
        let g_q = rot_quat_only.map(|rq| {
            let groups = spec.sharing.quaternion.count(nheads, ngroups);
            generator_increment_grouped::<3, 4, 5, 6>(
                rq,
                dt_bsh.clone(),
                spec.quat_blocks,
                groups,
                range,
            )
        });
        let g_bshk3 = match (g_r, g_q) {
            (Some(gr), Some(gq)) => Tensor::cat(vec![gr, gq], 3),
            (Some(gr), None) => gr,
            (None, Some(gq)) => gq,
            (None, None) => unreachable!(),
        };
        let q_step_bshk4 = quat_from_scaled_axis::<5>(g_bshk3);
        let (cum_bshk4, final_bhk4) = crate::mamba3::quat_scan::quat_cumprod_recalculated(
            q_step_bshk4,
            Some(prev_q_bhk4.clone()),
        );
        let (cum_bshk4, final_bhk4) = match start_bs {
            None => (cum_bshk4, final_bhk4),
            Some(start_bs) => {
                let dims = cum_bshk4.dims();
                let prev_b1hk4 = prev_q_bhk4.unsqueeze_dim::<5>(1);
                let origin_q_bhk4 = origin_quats
                    .expect("origin RotationState holds no quaternions for an active 4D rotation");
                assert_eq!(
                    origin_q_bhk4.dims()[2],
                    quat_stack,
                    "origin/block quaternion stack mismatch"
                );
                let origin_b1hk4 = origin_q_bhk4.unsqueeze_dim::<5>(1);
                let before_bshk4 = Tensor::cat(vec![prev_b1hk4, cum_bshk4.clone()], 1);
                let base_bshk4 = at_segment_start(before_bshk4, start_bs);
                let local_bshk4 = quat_mul(
                    quat_mul(cum_bshk4.clone(), quat_conj(base_bshk4)),
                    origin_b1hk4.expand(dims),
                )
                .mask_where(before_first_reset(start_bs, dims), cum_bshk4);
                let final_bhk4 = local_bshk4
                    .clone()
                    .narrow(1, sequence - 1, 1)
                    .squeeze_dim::<4>(1);
                (local_bshk4, final_bhk4)
            }
        };
        let cum_bshk4 = quat_normalize(cum_bshk4);
        let final_bhk4 = quat_normalize(final_bhk4);

        let r = spec.rotor_blocks;
        let q = spec.quat_blocks;
        let rotor_factors = if r > 0 {
            let left = quat_conj(cum_bshk4.clone().narrow(3, 0, r));
            let right = cum_bshk4.clone().narrow(3, r, r);
            Some((left, right))
        } else {
            None
        };
        let quat_conj_bshq4 = if q > 0 {
            let raw = if r == 0 {
                cum_bshk4
            } else {
                cum_bshk4.narrow(3, 2 * r, q)
            };
            Some(quat_conj(raw))
        } else {
            None
        };
        (rotor_factors, quat_conj_bshq4, Some(final_bhk4))
    } else {
        assert!(
            prev.quats_bhk4.is_none(),
            "RotationState holds quaternions for a block with no 4D rotation"
        );
        assert!(
            origin_quats.is_none(),
            "origin RotationState holds quaternions for a block with no 4D rotation"
        );
        (None, None, None)
    };

    // ── Abelian angle scan (Complex2D) ───────────────────────────────────────
    let (cum_angles_bsha, new_angles) = if let Some(rot_angle_bsa) = rot_angle {
        let prev_angle_bha = prev
            .angles_bha
            .expect("RotationState holds no angles for an active Complex2D rotation");
        assert_eq!(
            prev_angle_bha.dims()[2],
            spec.complex_blocks,
            "cache/block rotation angle count mismatch"
        );
        let angle_groups = spec.sharing.complex.count(nheads, ngroups);
        let raw_angles_bsha = angle_increment_grouped::<3, 4, 5>(
            rot_angle_bsa,
            dt_bsh,
            spec.complex_blocks,
            angle_groups,
            range,
        );
        let prev_angle_b1ha = prev_angle_bha.unsqueeze_dim::<4>(1);
        let cum_angles_bsha = prefix_sum::<4, 5>(
            raw_angles_bsha,
            1,
            Some(prev_angle_b1ha.clone()),
            Some(std::f32::consts::TAU),
        );
        let cum_angles_bsha = match start_bs {
            None => cum_angles_bsha,
            Some(start_bs) => {
                let dims = cum_angles_bsha.dims();
                let origin_angle_bha = origin_angles
                    .expect("origin RotationState holds no angles for an active Complex2D rotation");
                assert_eq!(
                    origin_angle_bha.dims()[2],
                    spec.complex_blocks,
                    "origin/block rotation angle count mismatch"
                );
                let origin_angle_b1ha = origin_angle_bha.unsqueeze_dim::<4>(1);
                let before_bsha =
                    Tensor::cat(vec![prev_angle_b1ha, cum_angles_bsha.clone()], 1);
                let shift_bsha = (at_segment_start(before_bsha, start_bs) - origin_angle_b1ha)
                    .mask_fill(before_first_reset(start_bs, dims), 0.0);
                cum_angles_bsha - shift_bsha
            }
        };
        let last = wrap_angle(
            cum_angles_bsha
                .clone()
                .narrow(1, sequence - 1, 1)
                .squeeze_dim::<3>(1),
        );
        (Some(cum_angles_bsha), Some(last))
    } else {
        assert!(
            prev.angles_bha.is_none(),
            "RotationState holds angles for a block with no Complex2D rotation"
        );
        assert!(
            origin_angles.is_none(),
            "origin RotationState holds angles for a block with no Complex2D rotation"
        );
        (None, None)
    };

    let state = RotationState::new(new_quats, new_angles);

    // B and C each take their own broadcast of the cumulative angles, and both
    // branches below use these two tensors. So the backward adds the angle
    // cotangents of B, C and the final state in one order for every spec. A
    // mixed spec then gives the same gradients as its single-kind slices, to
    // the last bit. A shared broadcast for B and C changes the order of the
    // sum, and in f16 the result can change by one ulp.
    let (angles_b, angles_c) = match cum_angles_bsha {
        Some(ang) => {
            let b_a = ang
                .clone()
                .unsqueeze_dim::<5>(2)
                .expand([batch, sequence, mimo_rank, nheads, spec.complex_blocks]);
            let c_a = helpers::read_positions::<4, 5>(ang, 1, read_stride)
                .unsqueeze_dim::<5>(2)
                .expand([batch, tokens, mimo_rank, nheads, spec.complex_blocks]);
            (Some(b_a), Some(c_a))
        }
        None => (None, None),
    };

    // ── Pure Complex2D (+ optional Real1D): keep reference MIMO half-and-half ─
    if !spec.has_quats() {
        let b = apply_rope_trick_partial::<5>(
            b_bsmhr,
            angles_b.expect("Complex2D is active"),
            spec.complex_dims(),
            rotate_pairwise,
        );
        let c = apply_rope_trick_partial::<5>(
            c_btmhr,
            angles_c.expect("Complex2D is active"),
            spec.complex_dims(),
            rotate_pairwise,
        );
        return (b, c, state);
    }

    // ── Apply active slices in canonical order [Rotor4D | Quat4D | Complex2D | Real1D]
    let over_mimo_q = |q_bshj4: Tensor<5>, blocks: usize| {
        q_bshj4
            .unsqueeze_dim::<6>(2)
            .expand([batch, sequence, mimo_rank, nheads, blocks, 4])
    };
    let over_mimo_q_read = |q_bshj4: Tensor<5>, blocks: usize| {
        helpers::read_positions::<5, 6>(q_bshj4, 1, read_stride)
            .unsqueeze_dim::<6>(2)
            .expand([batch, tokens, mimo_rank, nheads, blocks, 4])
    };

    let (rotor_b, rotor_c) = match rotor_factors {
        Some((left, right)) => {
            let r = spec.rotor_blocks;
            let c_pair = (
                over_mimo_q_read(left.clone(), r),
                over_mimo_q_read(right.clone(), r),
            );
            let b_pair = (over_mimo_q(left, r), over_mimo_q(right, r));
            (Some(b_pair), Some(c_pair))
        }
        None => (None, None),
    };
    let (quat_b, quat_c) = match quat_conj_bshq4 {
        Some(conj) => {
            let q = spec.quat_blocks;
            let c_q = over_mimo_q_read(conj.clone(), q);
            let b_q = over_mimo_q(conj, q);
            (Some(b_q), Some(c_q))
        }
        None => (None, None),
    };

    let b = apply_mixed_slices(b_bsmhr, rotor_b, quat_b, angles_b, spec, rotate_pairwise);
    let c = apply_mixed_slices(c_btmhr, rotor_c, quat_c, angles_c, spec, rotate_pairwise);
    (b, c, state)
}

/// Apply all active rotation algebras to contiguous slices of the `state_rank`
/// axis (axis 4) in canonical order `[Rotor4D | Quaternion4D | Complex2D | Real1D]`.
/// Skips every zero-width slice and avoids `narrow`/`cat` when a single kind
/// fills the whole axis.
fn apply_mixed_slices(
    v: Tensor<5>,
    rotor_lr: Option<(Tensor<6>, Tensor<6>)>,
    quat_conj: Option<Tensor<6>>,
    angles: Option<Tensor<5>>,
    spec: RotationSpec,
    rotate_pairwise: bool,
) -> Tensor<5> {
    let state_rank = v.dims()[4];
    let mut parts: Vec<Tensor<5>> = Vec::with_capacity(4);
    let mut offset = 0usize;

    let take_slice = |v: &Tensor<5>, offset: usize, width: usize| {
        if offset == 0 && width == state_rank {
            v.clone()
        } else {
            v.clone().narrow(4, offset, width)
        }
    };

    if let Some((ql, qr)) = rotor_lr {
        let w = spec.rotor_dims();
        let slice = take_slice(&v, offset, w);
        parts.push(rotate_state_rank_blocks_two_sided::<5, 6>(slice, ql, qr));
        offset += w;
    }
    if let Some(q) = quat_conj {
        let w = spec.quat_dims();
        let slice = take_slice(&v, offset, w);
        parts.push(rotate_state_rank_blocks::<5, 6>(slice, q));
        offset += w;
    }
    if let Some(ang) = angles {
        let w = spec.complex_dims();
        let slice = take_slice(&v, offset, w);
        parts.push(apply_rope_trick::<5>(slice, ang, rotate_pairwise));
        offset += w;
    }
    if spec.real_dims > 0 {
        parts.push(take_slice(&v, offset, spec.real_dims));
    }

    if parts.len() == 1 {
        parts.pop().unwrap()
    } else {
        Tensor::cat(parts, 4)
    }
}

/// The entry of `before` at the start of the segment of each position.
/// `before` is `[batch, 1 + sequence, …]`: the carried value, then the value
/// at each position. So index `s` holds the value just before position `s`.
///
/// `start_bs` is `-1` before the first reset of the row. Those positions read
/// index 0 (the carried value), and the caller replaces them (see
/// [`before_first_reset`]).
fn at_segment_start<const D: usize>(before: Tensor<D>, start_bs: &Tensor<2, Int>) -> Tensor<D> {
    let mut dims = before.dims();
    dims[1] -= 1;
    let idx = start_bs.clone().clamp_min(0);
    before.gather(1, broadcast_rows(idx, dims))
}

/// `true` at the positions before the first reset of their row, broadcast to
/// `dims` (`[batch, sequence, …]`).
fn before_first_reset<const D: usize>(start_bs: &Tensor<2, Int>, dims: [usize; D]) -> Tensor<D, Bool> {
    let [batch, sequence] = start_bs.dims();
    let mut shape = [1usize; D];
    shape[0] = batch;
    shape[1] = sequence;
    start_bs.clone().lower_elem(0).reshape(shape).expand(dims)
}

/// A `[batch, sequence]` tensor broadcast to `dims` (`[batch, sequence, …]`).
fn broadcast_rows<const D: usize>(t_bs: Tensor<2, Int>, dims: [usize; D]) -> Tensor<D, Int> {
    let [batch, sequence] = t_bs.dims();
    let mut shape = [1usize; D];
    shape[0] = batch;
    shape[1] = sequence;
    t_bs.reshape(shape).expand(dims)
}

#[cfg(all(test, feature = "_dev-test"))]
mod tests;
