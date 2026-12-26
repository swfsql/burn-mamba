//! # The transition rotation — from real, through `SO(2)`, to `SO(4)`
//!
//! This module owns the data-dependent rotation of the Mamba-3 transition:
//!
//! - the four [`RotationKind`]s,
//! - their cache accumulator ([`RotationState`]),
//! - their per-micro-step definition ([`RotationSpec`]),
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
//! is one quaternion per block/head, the analogue of [`RotationState::Angle`].
//!
//! `SO(2)` ([`apply_rope_trick`](rope_trick::apply_rope_trick)) is the abelian
//! collapse. If each quaternion has one fixed axis, they commute, and
//! [`quat_cumprod`] reduces to a sum of half-angles (asserted in the tests).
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
//! zeroed knob: the in-projection has no rotation channels, the cache holds no
//! accumulator ([`RotationState::Real`]), and `B`/`C` reach the SSD scan
//! unchanged. So to switch the rotation off, select the *kind*.
//! `rotation_fraction` only narrows a rotation that exists. `Real1D` is also
//! the one kind that makes no pairs, so it is the only one that accepts an
//! **odd** `state_rank`, down to the scalar state `state_rank = 1`.
//!
//! Quaternion layout: the last axis has size 4 and holds `(w, x, y, z)`, with
//! `w` the real part. A `state_rank` of `r = 4·J` is `J` independent quaternion
//! blocks. The rotation acts within each block, exactly as the `SO(2)` rotation
//! acts within each `2`-pair. [`Mamba3`](crate::mamba3::mamba3::Mamba3)
//! selects a kind with [`RotationKind`] and applies it through one
//! [`RotationSpec`]. The SSD kernels do not depend on the kind.

/// The RoPE trick of [`RotationKind::Complex2D`]: the pairwise rotation that
/// `B`/`C` absorb.
pub mod rope_trick;

use crate::mamba3::helpers;
use crate::mamba3::helpers::prefix_sum;
use crate::mamba3::rotation::rope_trick::apply_rope_trick_partial;
use burn::module::Module;
use burn::prelude::*;

// ---------------------------------------------------------------------------
// Rotation kind (config switch) and cache accumulator variant
// ---------------------------------------------------------------------------

/// Which rotational-state algebra the block uses for the data-dependent
/// transition rotation that `B`/`C` absorb.
///
/// - [`Real1D`](RotationKind::Real1D) — the trivial group: no rotation. The
///   transition is the plain scalar decay, a **real** SSM (the transition of
///   Mamba-2 under the trapezoid of Mamba-3). The in-projection has *no*
///   rotation channels, and the cache holds no accumulator
///   ([`RotationState::Real`]). This is the rotation ablation, which is why
///   `rotation_fraction` has no `0.0` setting.
/// - [`Complex2D`](RotationKind::Complex2D) — the abelian `SO(2)`/complex
///   rotation of Mamba-3: cumulative *angles* (a prefix sum), applied by
///   [`apply_rope_trick`](crate::mamba3::rotation::rope_trick::apply_rope_trick).
///   The default.
/// - [`Quaternion4D`](RotationKind::Quaternion4D) — the non-abelian
///   `SU(2) ⊂ SO(4)` quaternion rotation: a cumulative *product* by
///   [`quat_cumprod`], applied by [`rotate_state_rank_blocks`]. Richer
///   state-tracking. It uses the [`RotationState::Quaternion`] accumulator.
/// - [`Rotor4D`](RotationKind::Rotor4D) — the **whole** rotation group of a
///   4-block, `SO(4) ≅ (SU(2)×SU(2))/±1`: a *two-sided* quaternion product
///   `v ↦ q ⊗ v ⊗ p̄`. Two per-micro-step quaternions instead of one (twice the
///   generator channels, one scan over a doubled block axis). It uses the
///   [`RotationState::Rotor`] accumulator.
///
/// The kinds are a ladder, `Real1D ⊂ Complex2D ⊂ Rotor4D` and
/// `Real1D ⊂ Quaternion4D ⊂ Rotor4D`, but the middle two are
/// **incomparable**, which is why `Rotor4D` exists. Left multiplication is
/// *isoclinic*: `L_q` turns both invariant planes of the block by the same
/// angle (`L_i` sends `1↦i` **and** `j↦k`). So `Quaternion4D` cannot express
/// two independent per-pair angles: it does not contain the abelian rotation
/// that it generalises. The right factor opens the full maximal torus (plane
/// angles `a−b` and `a+b` for half-angles `a`, `b`), and with it every element
/// of `SO(4)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum RotationKind {
    /// No rotation: a real transition (the trivial group). No rotation
    /// channels, no cumulative accumulator, `B`/`C` go through unchanged.
    Real1D,
    /// Abelian complex (`SO(2)`) rotation. The default.
    #[default]
    Complex2D,
    /// Non-abelian quaternion (`SU(2)`, left-isoclinic) rotation.
    Quaternion4D,
    /// The full `SO(4)` rotation of each 4-block: two-sided `v ↦ q ⊗ v ⊗ p̄`.
    Rotor4D,
}

impl RotationKind {
    /// How many cumulative-rotation quaternions the accumulator holds per
    /// (head, 4-block): one for [`Quaternion4D`](RotationKind::Quaternion4D),
    /// **two** for [`Rotor4D`](RotationKind::Rotor4D) (the left and right
    /// factors). Meaningless for the non-quaternion kinds
    /// ([`Complex2D`](RotationKind::Complex2D) accumulates angles,
    /// [`Real1D`](RotationKind::Real1D) accumulates nothing), where it is 1.
    ///
    /// The factors are stacked along one block axis. So every quaternion
    /// primitive (the generator split, [`quat_from_scaled_axis`], the
    /// [`quat_cumprod`] scan, [`quat_normalize`]) runs **once** over
    /// `quat_factors · blocks` blocks and needs no `Rotor4D` branch. Only the
    /// *application* to `B`/`C` is different.
    pub fn quat_factors(self) -> usize {
        match self {
            RotationKind::Rotor4D => 2,
            RotationKind::Real1D | RotationKind::Complex2D | RotationKind::Quaternion4D => 1,
        }
    }
}

/// Everything the rotation needs from the block: which algebra, how much of
/// `state_rank` it turns, and how far one micro-step can turn it. It is a part
/// of the block spec.
///
/// [`Mamba3Spec::rotation_spec`](crate::mamba3::spec::Mamba3Spec::rotation_spec)
/// makes it, and [`rotate_bc_forward`], the one site that computes the
/// per-micro-step rotation, takes it. `step` calls it too (its token is a sequence of
/// `micro_steps` positions), so `forward` and `step` cannot drift apart here.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RotationSpec {
    /// Which rotational-state algebra ([`RotationKind`]).
    pub kind: RotationKind,
    /// How many leading `state_rank` entries turn (see
    /// [`Mamba3Config::rotation_fraction`](crate::mamba3::mamba3::Mamba3Config::rotation_fraction)).
    /// For the quaternion kinds this is a multiple of 4. For
    /// [`RotationKind::Real1D`] it is `0`, and nothing reads it.
    pub rotation_dim: usize,
    /// The per-micro-step rotation bound in half-turns per unit `Δ`
    /// ([`Mamba3Config::rotation_range`](crate::mamba3::mamba3::Mamba3Config::rotation_range)):
    /// one micro-step turns by at most `range · π · Δ`.
    pub range: f64,
}

/// The stateless payload of [`RotationState::Real`]: a [`Module`] with no
/// tensors. So the cache field of a real transition allocates nothing and
/// converts between backends by `Clone`.
#[derive(Module, Debug, Default)]
pub struct NoRotation;

/// The cumulative-rotation accumulator that a Mamba-3 cache carries between
/// calls: the variant that matches the [`RotationKind`] of the block.
///
/// - [`Real`](RotationState::Real) — nothing: a real transition has no
///   cumulative rotation to carry.
/// - [`Angle`](RotationState::Angle) — abelian per-pair cumulative rotation
///   angle, shape `[batch, nheads, num_rotation_angles]`.
/// - [`Quaternion`](RotationState::Quaternion) — per-block cumulative unit
///   quaternion, shape `[batch, nheads, blocks, 4]`, from [`quat_cumprod`].
/// - [`Rotor`](RotationState::Rotor) — both `SO(4)` factors, shape
///   `[batch, nheads, 2·blocks, 4]`.
///
/// This is the cache-level counterpart of [`RotationKind`].
/// [`RotationState::identity`] builds the fresh accumulator of any kind.
#[derive(Module, Debug)]
pub enum RotationState {
    /// The empty accumulator of [`RotationKind::Real1D`]: a real transition
    /// composes nothing between calls. It holds a [`NoRotation`] only because
    /// the Burn `Module` derive takes exactly one field per enum variant.
    Real(NoRotation),
    /// Abelian cumulative rotation angle, shape
    /// `[batch, nheads, num_rotation_angles]`.
    Angle(Tensor<3>),
    /// Quaternion cumulative rotation, shape `[batch, nheads, blocks, 4]`.
    Quaternion(Tensor<4>),
    /// `SO(4)` cumulative rotation, shape `[batch, nheads, 2·blocks, 4]`: the
    /// left factors `Qₜ = qₜ⊗⋯⊗q₁` in the first `blocks` entries of the block
    /// axis, the right factors `Tₜ = pₜ⊗⋯⊗p₁` in the second (see
    /// [`split_rotor`]).
    ///
    /// One tensor, not two, so the scan, the normalisation and the cache
    /// plumbing stay single-call. The conjugation in `v ↦ q v p̄` reverses the
    /// right-hand order **twice**, so `T` accumulates with the same left-fold
    /// as `Q`, and no reversed scan is necessary.
    Rotor(Tensor<4>),
}

impl RotationState {
    /// The empty accumulator of [`RotationKind::Real1D`].
    pub fn real() -> Self {
        RotationState::Real(NoRotation)
    }

    /// Zero-initialised abelian angle accumulator
    /// `[batch, nheads, num_rotation_angles]`.
    pub fn zeros_angle(
        batch: usize,
        nheads: usize,
        num_rotation_angles: usize,
        device: &Device,
    ) -> Self {
        RotationState::Angle(Tensor::zeros([batch, nheads, num_rotation_angles], device))
    }

    /// Identity-initialised quaternion accumulator `[batch, nheads, blocks, 4]`
    /// (every block is the identity quaternion `(1, 0, 0, 0)`).
    pub fn identity_quaternion(
        batch: usize,
        nheads: usize,
        blocks: usize,
        device: &Device,
    ) -> Self {
        let w = Tensor::ones([batch, nheads, blocks, 1], device);
        let xyz = Tensor::zeros([batch, nheads, blocks, 3], device);
        RotationState::Quaternion(Tensor::cat(vec![w, xyz], 3))
    }

    /// The variant's name, for assertion messages.
    fn variant(&self) -> &'static str {
        match self {
            RotationState::Real(_) => "Real",
            RotationState::Angle(_) => "Angle",
            RotationState::Quaternion(_) => "Quaternion",
            RotationState::Rotor(_) => "Rotor",
        }
    }

    /// Check that this is the empty [`Real`](RotationState::Real) accumulator,
    /// and return it. Panics on any other variant, so a cache built for a
    /// rotating kind cannot go into a [`Real1D`](RotationKind::Real1D) block.
    pub fn expect_real(self) -> Self {
        match self {
            RotationState::Real(_) => self,
            other => panic!("RotationState is {}, expected Real", other.variant()),
        }
    }

    /// Unwrap the abelian angle accumulator. Panics on any other variant.
    pub fn angle(self) -> Tensor<3> {
        match self {
            RotationState::Angle(a) => a,
            other => panic!("RotationState is {}, expected Angle", other.variant()),
        }
    }

    /// Identity-initialised `SO(4)` accumulator `[batch, nheads, 2·blocks, 4]`
    /// (both factors of every block are the identity quaternion `(1, 0, 0, 0)`).
    pub fn identity_rotor(batch: usize, nheads: usize, blocks: usize, device: &Device) -> Self {
        let w = Tensor::ones([batch, nheads, 2 * blocks, 1], device);
        let xyz = Tensor::zeros([batch, nheads, 2 * blocks, 3], device);
        RotationState::Rotor(Tensor::cat(vec![w, xyz], 3))
    }

    /// The identity accumulator for `kind`. This is the one place that builds
    /// the rotation state of a fresh cache, for every pathway.
    pub fn identity(
        kind: RotationKind,
        batch: usize,
        nheads: usize,
        num_rotation_angles: usize,
        num_quat_blocks: usize,
        device: &Device,
    ) -> Self {
        match kind {
            RotationKind::Real1D => RotationState::real(),
            RotationKind::Complex2D => {
                RotationState::zeros_angle(batch, nheads, num_rotation_angles, device)
            }
            RotationKind::Quaternion4D => {
                RotationState::identity_quaternion(batch, nheads, num_quat_blocks, device)
            }
            RotationKind::Rotor4D => {
                RotationState::identity_rotor(batch, nheads, num_quat_blocks, device)
            }
        }
    }

    /// Unwrap the quaternion accumulator. Panics on any other variant.
    pub fn quaternion(self) -> Tensor<4> {
        match self {
            RotationState::Quaternion(q) => q,
            other => panic!("RotationState is {}, expected Quaternion", other.variant()),
        }
    }

    /// Unwrap the `SO(4)` accumulator (`[batch, nheads, 2·blocks, 4]`, both
    /// factors stacked). Panics on any other variant.
    pub fn rotor(self) -> Tensor<4> {
        match self {
            RotationState::Rotor(q) => q,
            other => panic!("RotationState is {}, expected Rotor", other.variant()),
        }
    }

    /// The stacked quaternion accumulator for `kind`, and the number of
    /// **state** 4-blocks it covers: half its block axis for
    /// [`RotationKind::Rotor4D`], which stacks two factors there.
    ///
    /// Panics on a variant that the kind does not use. The two variants have
    /// the same rank and differ only in the length of one axis. Without the
    /// check, a mismatched cache would be silently reinterpreted.
    fn quat_stack(self, kind: RotationKind) -> (Tensor<4>, usize) {
        match (kind, self) {
            (RotationKind::Quaternion4D, RotationState::Quaternion(q)) => {
                let blocks = q.dims()[2];
                (q, blocks)
            }
            (RotationKind::Rotor4D, RotationState::Rotor(q)) => {
                let stacked = q.dims()[2];
                assert_eq!(stacked % 2, 0, "a Rotor accumulator stacks two factors");
                (q, stacked / 2)
            }
            (kind, other) => panic!(
                "RotationState is {}, which is not {kind:?}'s accumulator",
                other.variant()
            ),
        }
    }

    /// Run the [`NaN`/`Inf` guards](burn_stack::modules::misc::sanity) on the held tensor.
    pub fn sanity(&self) {
        match self {
            RotationState::Real(_) => {}
            RotationState::Angle(a) => burn_stack::modules::sanity(a),
            RotationState::Quaternion(q) | RotationState::Rotor(q) => burn_stack::modules::sanity(q),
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

/// Split a stacked [`RotationState::Rotor`] accumulator `[..., 2·J, 4]` into
/// its `(left, right)` factors, each `[..., J, 4]`.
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
// Partial block rotation (rotation_fraction support)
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
    dt.unsqueeze_dim::<DP1>(D) * bounded.unsqueeze_dim::<DP1>(D - 1)
}

/// The quaternion per-micro-step rotation vector
/// `gₜ = Δₜ · range·π·tanh(‖r‖)·r̂`, one per head and quaternion block (feed it to [`quat_from_scaled_axis`]).
///
/// The bound is on the magnitude, not on each component, so the axis is
/// exactly the direction of the projection (see [`bound_rotation_vector`]).
///
/// Unlike the abelian [`angle_increment`], the block projects the generators
/// **per head**: `rot` has `nheads · 3 · J` channels. So every head turns about
/// its own data-dependent axis, instead of one shared axis with only a
/// different `Δ`. A shared axis would make the rotations of the heads a
/// one-parameter family. The abelian path can accept that: its rotations
/// commute, so a per-head angle is the only freedom. For a non-abelian
/// transition, the axis *is* the expressive part. Two heads that turn about
/// different axes track different words, which is why there is more than one
/// head.
///
/// `DP1 = D + 1`, `DP2 = D + 2`: a sequence-shaped call (`rot [b, s, h·3·J]`,
/// `dt [b, s, h]`) yields `[b, s, h, J, 3]` and a single-token call
/// (`rot [b, h·3·J]`, `dt [b, h]`) yields `[b, h, J, 3]`.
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
    let bounded = bound_rotation_vector::<DP2>(rot.reshape(split), range * std::f64::consts::PI);
    // Δ is per head: broadcast it over (J, 3)
    bounded * dt.unsqueeze_dim::<DP1>(D).unsqueeze_dim::<DP2>(D + 1)
}

// ---------------------------------------------------------------------------
// Forward / step rotation of B and C (shared by both SSD pathways)
// ---------------------------------------------------------------------------

/// Rotate `B`/`C` for a **full sequence** by the data-dependent transition
/// rotation. Returns the rotated projections and the new cumulative
/// [`RotationState`] for the cache. `step` calls it too, with the `u`
/// positions of its token.
///
/// Branches on [`RotationKind`]:
/// - [`Real1D`](RotationKind::Real1D): nothing happens. The function returns
///   `B`/`C` and the (empty) accumulator as they are. `rot` is `None` there,
///   because the block projects no rotation channels.
/// - [`Complex2D`](RotationKind::Complex2D): the abelian rotation of the
///   reference. The cumulative angle (`helpers::prefix_sum`, continued from `prev`),
///   then [`apply_rope_trick_partial`].
/// - [`Quaternion4D`](RotationKind::Quaternion4D): the per-micro-step unit quaternion
///   [`quat_from_scaled_axis`] (the in-projection generators, scaled per head
///   by `Δ`), composed by [`quat_cumprod`] from the cached quaternion. Then
///   `rotate(·, conj(Qₜ))` on the first `4·blocks` state-rank entries of
///   `B`/`C`.
/// - [`Rotor4D`](RotationKind::Rotor4D): the same scan over both stacked
///   factors, then the two-sided `Q* ⊗ · ⊗ T`.
///
/// `B` turns at every position of the write axis, because it writes at
/// all of them. `C` turns only where it is **read**: one position per
/// `read_stride` (`micro_steps`, where `1` keeps the two axes equal). The
/// cumulative rotation covers the whole write axis either way. `C` takes a
/// stride slice of it. See [the read axis](crate::mamba3::product).
///
/// The `mimo_rank` axis is **broadcast**, never indexed: no rotation count has
/// it, in any branch. This is necessary, not a convenience. The `M` ranks
/// share one state, so they share its transition, and per-rank angles have no
/// state-space preimage (`info/mamba-3/mimo-as-batch.md` §7).
///
/// `segments` is `(start_bs, origin)` for a packed row, or `None`. `start_bs`
/// (`[batch, sequence]`) is the first position of the segment of each
/// position (`-1` before the first reset of the row). Each segment turns from
/// the `origin` rotation. Its cumulative rotation is that of the whole row,
/// relative to the one before its first position, on top of `origin`
/// (`θₜ − θₛ₋₁ + θ₀`, or `Tₜ ⊗ T̄ₛ₋₁ ⊗ P`). The positions before the first
/// reset continue from `prev`. The returned accumulator is that of the last
/// segment.
///
/// # Shapes
/// - `rot_bsa` : `[batch, sequence, num_rotation_channels]`: the in-projection
///   rotation channels (angles for Complex2D, quaternion generators for the
///   quaternion kinds). `None` for Real1D, which projects none.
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
    spec: RotationSpec,
    segments: Option<(&Tensor<2, Int>, RotationState)>,
) -> (Tensor<5>, Tensor<5>, RotationState) {
    let [batch, sequence, mimo_rank, nheads, _state_rank] = b_bsmhr.dims();
    let tokens = c_btmhr.dims()[1];
    let RotationSpec {
        kind,
        rotation_dim,
        range,
    } = spec;
    // Only `Real1D` projects no rotation channels, and it never reads them.
    let rot = |r: Option<Tensor<3>>| r.expect("a rotating kind projects rotation channels");
    match kind {
        RotationKind::Real1D => (b_bsmhr, c_btmhr, prev.expect_real()),
        RotationKind::Complex2D => {
            let rot_bsa = rot(rot_bsa);
            let prev_angle_bha = prev.angle();
            let num_rotation_angles = prev_angle_bha.dims()[2];
            let raw_angles_bsha = angle_increment::<3, 4>(rot_bsa, dt_bsh, range);
            // The abelian scan is blocked (the quaternion scan below is
            // log-depth). It is *not* `Tensor::cumsum`, whose cost is
            // quadratic in the write length here. The angle of the cache
            // is the carry-in of the scan, so it joins the block offset and
            // needs no add of its own. The scan is on the circle: its carry
            // stays in `[−π, π]` for any length, so the f32 rounding does not
            // grow with the call. See [`prefix_sum`].
            let prev_angle_b1ha = prev_angle_bha.unsqueeze_dim::<4>(1);
            let cum_angles_bsha = prefix_sum::<4, 5>(
                raw_angles_bsha,
                1,
                Some(prev_angle_b1ha.clone()),
                Some(std::f32::consts::TAU),
            );
            // A packed row: each segment turns from the origin angle. So its
            // angle moves by the difference between that angle and the one
            // before its first position. All of them are bounded (the scan is
            // on the circle), so the difference loses no precision.
            let cum_angles_bsha = match segments {
                None => cum_angles_bsha,
                Some((start_bs, origin)) => {
                    let dims = cum_angles_bsha.dims();
                    let origin_angle_b1ha = origin.angle().unsqueeze_dim::<4>(1);
                    let before_bsha =
                        Tensor::cat(vec![prev_angle_b1ha, cum_angles_bsha.clone()], 1);
                    let shift_bsha = (at_segment_start(before_bsha, start_bs) - origin_angle_b1ha)
                        .mask_fill(before_first_reset(start_bs, dims), 0.0);
                    cum_angles_bsha - shift_bsha
                }
            };
            let cum_angles_bsmha = cum_angles_bsha.clone().unsqueeze_dim::<5>(2).expand([
                batch,
                sequence,
                mimo_rank,
                nheads,
                num_rotation_angles,
            ]);
            let rotate_pairwise = mimo_rank == 1;
            let b = apply_rope_trick_partial::<5>(
                b_bsmhr,
                cum_angles_bsmha.clone(),
                rotation_dim,
                rotate_pairwise,
            );
            // `C` reads at one write position per token, so it turns by the
            // cumulative angle of that position only. That is `u`× less work
            // than a turn of a broadcast copy at every micro-step.
            let cum_angles_btmha =
                helpers::read_positions::<5, 6>(cum_angles_bsmha, 1, read_stride);
            let c = apply_rope_trick_partial::<5>(
                c_btmhr,
                cum_angles_btmha,
                rotation_dim,
                rotate_pairwise,
            );
            let last = wrap_angle(
                cum_angles_bsha
                    .narrow(1, sequence - 1, 1)
                    .squeeze_dim::<3>(1),
            );
            (b, c, RotationState::Angle(last))
        }
        RotationKind::Quaternion4D | RotationKind::Rotor4D => {
            // `stack` is the generator/scan block axis: `blocks` for
            // Quaternion4D, `2·blocks` for Rotor4D (left factors, then right).
            // Everything up to the *application* is factor-agnostic and runs
            // once over the whole stack.
            let (prev_q_bhk4, blocks) = prev.quat_stack(kind);
            let stack = prev_q_bhk4.dims()[2];
            // `rotation_dim` covers a whole number of quaternion blocks, and
            // the cache holds exactly that many.
            assert_eq!(rotation_dim, blocks * 4, "cache/block rotation_dim mismatch");
            // Generators [b,s,h,stack,3]: the raw channels, bounded to an
            // angle of at most `range·π` (see `generator_increment`) and scaled
            // per head by Δ. The bound is necessary: an unbounded `g = rot·Δ`
            // overflows f32 to `inf` for a large in-projection activation, and
            // the `cos(∞)` in `quat_from_scaled_axis` then gives a forward NaN.
            let g_bshk3 = generator_increment::<3, 4, 5>(rot(rot_bsa), dt_bsh, stack, range);
            let q_step_bshk4 = quat_from_scaled_axis::<5>(g_bshk3);
            // Memory-efficient scan: a custom recompute backward (it saves only
            // the leaf inputs), not the intermediates of the scan. Equal to
            // [`quat_cumprod`] on values and gradients (asserted in tests).
            let (cum_bshk4, final_bhk4) = crate::mamba3::quat_scan::quat_cumprod_recalculated(
                q_step_bshk4,
                Some(prev_q_bhk4.clone()),
            );
            // A packed row: each segment turns from the origin rotation `P`.
            // Its cumulative rotation is `Tₜ ⊗ T̄ₛ₋₁ ⊗ P`: the carry comes in on
            // the right (the oldest factor), so `T̄ₛ₋₁` cancels the rotation
            // before the segment there. Both factors of a rotor fold the same
            // way, so this holds for the whole stack.
            let (cum_bshk4, final_bhk4) = match segments {
                None => (cum_bshk4, final_bhk4),
                Some((start_bs, origin)) => {
                    let dims = cum_bshk4.dims();
                    let prev_b1hk4 = prev_q_bhk4.unsqueeze_dim::<5>(1);
                    let (origin_q_bhk4, _) = origin.quat_stack(kind);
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
            // Renormalise the prefixes. In exact arithmetic, a product of unit
            // quaternions is a unit quaternion. The scan renormalises its
            // prefix product, but the carry and the segments of a packed row
            // add multiplies after it. A non-unit rotation rescales B/C
            // instead of only turning them. `forward` and `step` both come
            // here, so they stay numerically alike and orthogonal.
            let cum_bshk4 = quat_normalize(cum_bshk4);
            let over_mimo = |q_bshj4: Tensor<5>| {
                q_bshj4
                    .unsqueeze_dim::<6>(2)
                    .expand([batch, sequence, mimo_rank, nheads, blocks, 4])
            };
            // `C`'s copy, at the one write position per token it reads at.
            let over_mimo_read = |q_bshj4: Tensor<5>| {
                helpers::read_positions::<5, 6>(q_bshj4, 1, read_stride)
                    .unsqueeze_dim::<6>(2)
                    .expand([batch, tokens, mimo_rank, nheads, blocks, 4])
            };
            // B̄ = P⁻¹B: rotate by the inverse cumulative rotation, per block,
            // broadcast over the mimo_rank axis.
            let (b, c) = match kind {
                RotationKind::Rotor4D => {
                    // P(v) = Q v T̄  ⇒  P⁻¹(v) = Q* v T (conjugate on the left
                    // factor only).
                    let (left, right) = split_rotor(cum_bshk4);
                    let left = quat_conj(left);
                    let (ql_read, qr_read) =
                        (over_mimo_read(left.clone()), over_mimo_read(right.clone()));
                    let (ql, qr) = (over_mimo(left), over_mimo(right));
                    (
                        rotate_blocks_two_sided_partial::<5, 6>(b_bsmhr, ql, qr, rotation_dim),
                        rotate_blocks_two_sided_partial::<5, 6>(
                            c_btmhr, ql_read, qr_read, rotation_dim,
                        ),
                    )
                }
                _ => {
                    let conj_bshk4 = quat_conj(cum_bshk4);
                    let conj_btmhj4 = over_mimo_read(conj_bshk4.clone());
                    let conj_bsmhj4 = over_mimo(conj_bshk4);
                    (
                        rotate_blocks_partial::<5, 6>(b_bsmhr, conj_bsmhj4, rotation_dim),
                        rotate_blocks_partial::<5, 6>(c_btmhr, conj_btmhj4, rotation_dim),
                    )
                }
            };
            let final_bhk4 = quat_normalize(final_bhk4);
            let state = match kind {
                RotationKind::Rotor4D => RotationState::Rotor(final_bhk4),
                _ => RotationState::Quaternion(final_bhk4),
            };
            (b, c, state)
        }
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
