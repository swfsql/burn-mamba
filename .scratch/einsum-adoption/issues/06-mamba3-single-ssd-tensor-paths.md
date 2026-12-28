# 06: einsum! in the Mamba-3 single SSD Tensor paths

Repo: burn-mamba

Status: ready-for-agent

Blocked by: 04-mamba2-tensor-paths-and-notation.md

Spec: `../spec.md`

**What to build:** the `Tensor` code of the Mamba-3 single SSD (minimal and
serial forms, the diagonal correction, the token band, the packed per-chunk
seeds) writes each contraction and broadcast scale as one `einsum!` call. It
uses the subscripts of `docs/notation.md` "Einsum subscripts". Outputs, final
caches and gradients do not change.

## Context

Ticket 04 added the notation rules and the coding standard. Ticket 05
converted the double SSD and the helpers. If it has landed, reuse its choices
for the shared contractions (M2-04 at the single-SSD locations). Ticket 11
converts the `F` code of the recalculated paths. The pin does not move.

## Sites

From `inventory/M2.md` (nothing was compiled, so check each equation):

- [ ] M2-04 (state-to-output) at its single-SSD locations, if ticket 05 left
  them.
- [ ] M2-06 (strict-lower intra-chunk, serial and minimal).
- [ ] M2-07 `y_diag_correction_mimo`.
- [ ] M2-08 `y_diag_correction_siso`: only the scale part. The `qk` dot stays
  as `mul` + `sum_dim` (spec, "Excluded sites").
- [ ] M2-09 `token_band_correction` (`J` = taps).
- [ ] M2-10 the per-chunk seeds of `forward_single_ssd_packed` (partial).
- [ ] The broadcast scales with no sum in this code (M2, "Not candidates", the
  "Broadcast scales" bullet: `b * scale_bnlh11` at its `Tensor` locations,
  `v_prev * nu_head`). Skip the ones in `F` code (ticket 11).
- [ ] Fused or unfused operands: as ticket 05 (spec, "Fused shared kernels").

## Tests

Seams (`docs/agents/testing.md`): "Form agreement" (S-paths:
`single_ssd_paths_agree*` in `src/mamba3/single_ssd/ssd/ssd_path/tests.rs`,
and `src/mamba3/single_ssd/single_ssd/tests.rs`), "Forward/step parity"
(`src/mamba3/single_ssd/single_ssd/tests.rs`) and "Mechanism against its
direct form" (`src/mamba3/single_ssd/token_band/tests.rs`: its `reference`
oracle M2-25 stays hand-written).

- [ ] Change the minimal and the serial forms in separate commits.
- [ ] All existing tests pass at their existing tolerances (see ticket 04,
  "Tests", for a failure by tolerance).
- [ ] `cargo test --lib -- --test-threads=1`, `./scripts/check.sh` and
  `cargo test --examples -j 1 -- --test-threads=1` pass.

## References

- Math reference: the header of `src/mamba3/mamba3.rs`. Subscripts:
  `docs/notation.md`.
- `einsum!`: `../burn/crates/burn-tensor/src/einsum_macros.rs`, lowering in
  `../burn/crates/burn-tensor/src/tensor/api/einsum/execution.rs`.
- Burn autodiff rules: `../burn-stack/docs/burn/autodiff-semantics.md` §1 and
  §11.

## Comments
