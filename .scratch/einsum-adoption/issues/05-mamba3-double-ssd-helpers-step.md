# 05: einsum! in the Mamba-3 double SSD, the helpers and the double-SSD step

Repo: burn-mamba

Status: resolved

Blocked by: 04-mamba2-tensor-paths-and-notation.md

Spec: `../spec.md`

**What to build:** the `Tensor` code of the Mamba-3 double SSD (minimal and
serial forms), the MIMO helpers and the double-SSD decode step writes each
contraction, broadcast scale and reorder as one `einsum!` call. It uses the
subscripts of `docs/notation.md` "Einsum subscripts" (ticket 04). Outputs,
final caches and gradients do not change.

## Context

Ticket 04 added the notation rules and the coding standard, and converted
Mamba-2. Ticket 06 converts the single SSD, and ticket 11 the `F` code of the
recalculated paths. The pin does not move.

## Sites

From `inventory/M2.md` (nothing was compiled, so check each equation):

- [x] Double-SSD serial and minimal: M2-01 (`CB`), M2-02 (chunk state), M2-03
  (state scan, the same code as M1-07), M2-04 (state-to-output, at its
  double-SSD locations), M2-05 (intra-chunk).
- [x] Fused or unfused: where the code calls a shared `standard_ssd` kernel,
  keep the fused operands. Elsewhere, take the unfused operands and drop the
  fuse reshapes (spec, "Fused shared kernels"). Say which one each site uses in
  a short comment only where the choice is not obvious.
- [x] Helpers: M2-11 `build_v_with_mimo` (ellipsis: write the output type),
  M2-12 `mimo_outer_sum_mimo`, M2-24 `qk_norm_expand_bias`.
- [x] Decode step: M2-14 (`step_double_ssd` write), M2-15
  (`step_readout_mimo`).
- [x] Reorders: M2-22 (`Δ` layout permutes, at their double-SSD and helper
  locations).
- [x] The broadcast scales with no sum in this code (M2, "Not candidates", the
  "Broadcast scales" bullet: `x * beta_bsh1`, `x * gamma_bsh1`).
- [x] The doc comments at `mimo_outer_sum` and `step_readout_mimo` keep the
  math formula. Their einsum strings go, because the code now is that einsum.

Keep as they are: M2-13 `mimo_outer_sum_siso` and M2-16 `step_readout_siso`.
`einsum!` lowers a contracted singleton axis to `matmul`, which removes the
point of the twin (spec, "Excluded sites"). State this in one line in the doc
comment of each twin, so that a reader does not convert it later.

## Tests

Seams (`docs/agents/testing.md`): "Form agreement" (D-paths:
`paths_agree*` in `src/mamba3/double_ssd/ssd/ssd_path/tests.rs`),
"Forward/step parity" (`src/mamba3/double_ssd/double_ssd/tests.rs`) and
"Mechanism against its direct form" (`src/mamba3/helpers/tests.rs`: its
`reference` oracle stays hand-written).

- [x] Change the minimal and the serial forms in separate commits. Change the
  step in its own commit.
- [x] All existing tests pass at their existing tolerances (see ticket 04,
  "Tests", for a failure by tolerance).
- [x] `cargo test --lib -- --test-threads=1`, `./scripts/check.sh` and
  `cargo test --examples -j 1 -- --test-threads=1` pass.

## References

- Math reference: the header of `src/mamba3/mamba3.rs`. Shape letters and
  subscripts: `docs/notation.md`.
- `einsum!`: `../burn/crates/burn-tensor/src/einsum_macros.rs`, lowering in
  `../burn/crates/burn-tensor/src/tensor/api/einsum/execution.rs`.
- Burn autodiff rules: `../burn-stack/docs/burn/autodiff-semantics.md` §1 and
  §11.

## Comments

- Commits:
  - `9e7538e`: the minimal form.
  - `253fa51`: the serial form.
  - `7fe2e66`: the β and γ scales of the forward.
  - `5a1ef67`: the helpers and a new test.
  - `33680ce`: the decode step.
  - `896553d`: the review fixes.
- No tolerance changed. No public signature changed, so the version stays.
- At `896553d`, these pass: `cargo test --lib -- --test-threads=1` (411
  passed, 3 ignored), `cargo test --examples -j 1 -- --test-threads=1`, and
  `./scripts/check.sh` with its prose step.
- Choices that differ from the inventory:
  - K2 (`k2_ssd_bmm`) keeps its fused output and its two fuse reshapes,
    because the single-SSD serial K5 also reads that layout. K5 splits the
    fused CB to `cb_bnhtmlM`, so K3, K5 and the minimal form take the unfused
    operands. Ticket 06 can unfuse K2 when it converts its K5.
  - The step write keeps the `mimo_outer_sum` call over the fused `u·m` axis,
    so that the SISO twin still runs at `u·m = 1`. Only the mass scale is an
    `einsum!`.
  - The `α_total` scale of the carried state in the step is also an
    `einsum!` (`"bh,bhpr->bhpr"`). Its `sum_dim` over `u` stays.
  - `build_v_with_mimo` has no `insert_dim` argument. The rank axis always
    goes before `nheads`. `helpers` is `pub(crate)`.
  - `build_v_with_mimo_matches_the_direct_product` is a new test. M2-11 had
    no direct test.
- Open: under `--features dev-f16`, the Mamba-3 lib tests pass, except
  `mamba3::rotation::tests::mixed_rotate_bc_matches_independent_slices_values_and_grads`.
  This failure is in code that this ticket did not change. It fails in 35 of
  40 runs alone at `33680ce`, and in 17 of 20 runs at `68c11d2` (before this
  ticket).
- Cause of the open failure: the `dt` gradient is 100 to 270 in size, so one fp16 ULP is
  0.0625 to 0.125. The check is an absolute difference against
  `dtype_tol(1e-3)` ≈ 0.0496, less than one ULP. The relative difference was
  6e-5 to 9e-4. A fix with `max_rel_diff` (`CODING_STANDARDS.md`: values that
  can grow large) changes the tolerance, so it waits for the user.
- Resolved in `59402a9`, with no tolerance change and no test change:
  - Cause: the Complex2D-only branch of `rotate_bc_forward` gave one
    broadcast of the cumulative angles to both B and C. The mixed branch gave
    B and C their own broadcasts. So the backward added the angle cotangents
    in another order. In f16, `rot_c`, `prev_c` and `dt` then differed by one
    ULP between the two sides. The quaternion paths agreed to the last bit.
  - Evidence: against an f32 reference with the same inputs, the two sides
    had the same error (`dt` at most 1.9 at a size of 340). Neither side was
    less accurate. With separate broadcasts in both branches, the two sides
    agree to the last bit in f32 and in f16, on every leaf.
  - Sizes: `dt` multiplies all 11 rotation increments of a head (bound
    `2π·1.75` or `π·1.75` per unit `Δ`). Each increment reaches all later
    positions and the final state. This is the exact gradient, not a missing
    normalization. `range = 1.75` adds a factor of 1.75 (at 1.0, the maximum
    is 180 and 6 of 20 draws still fail).
  - The test is unseeded. A seed is not part of the fix.
  - At `59402a9`: the test passes 20 of 20 runs under `dev-f16`.
    `cargo test --lib` passes (411 passed, 3 ignored). The `dev-f16` Mamba-3
    lib tests pass (263 passed, 5 ignored). `./scripts/check.sh` passes.
