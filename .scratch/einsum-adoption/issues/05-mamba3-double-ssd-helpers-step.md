# 05: einsum! in the Mamba-3 double SSD, the helpers and the double-SSD step

Repo: burn-mamba

Status: ready-for-agent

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

- [ ] Double-SSD serial and minimal: M2-01 (`CB`), M2-02 (chunk state), M2-03
  (state scan, the same code as M1-07), M2-04 (state-to-output, at its
  double-SSD locations), M2-05 (intra-chunk).
- [ ] Fused or unfused: where the code calls a shared `standard_ssd` kernel,
  keep the fused operands. Elsewhere, take the unfused operands and drop the
  fuse reshapes (spec, "Fused shared kernels"). Say which one each site uses in
  a short comment only where the choice is not obvious.
- [ ] Helpers: M2-11 `build_v_with_mimo` (ellipsis: write the output type),
  M2-12 `mimo_outer_sum_mimo`, M2-24 `qk_norm_expand_bias`.
- [ ] Decode step: M2-14 (`step_double_ssd` write), M2-15
  (`step_readout_mimo`).
- [ ] Reorders: M2-22 (`Δ` layout permutes, at their double-SSD and helper
  locations).
- [ ] The broadcast scales with no sum in this code (M2, "Not candidates", the
  "Broadcast scales" bullet: `x * beta_bsh1`, `x * gamma_bsh1`).
- [ ] The doc comments at `mimo_outer_sum` and `step_readout_mimo` keep the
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

- [ ] Change the minimal and the serial forms in separate commits. Change the
  step in its own commit.
- [ ] All existing tests pass at their existing tolerances (see ticket 04,
  "Tests", for a failure by tolerance).
- [ ] `cargo test --lib -- --test-threads=1`, `./scripts/check.sh` and
  `cargo test --examples -j 1 -- --test-threads=1` pass.

## References

- Math reference: the header of `src/mamba3/mamba3.rs`. Shape letters and
  subscripts: `docs/notation.md`.
- `einsum!`: `../burn/crates/burn-tensor/src/einsum_macros.rs`, lowering in
  `../burn/crates/burn-tensor/src/tensor/api/einsum/execution.rs`.
- Burn autodiff rules: `../burn-stack/docs/burn/autodiff-semantics.md` §1 and
  §11.

## Comments
