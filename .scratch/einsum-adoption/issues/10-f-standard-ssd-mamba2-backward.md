# 10: f_einsum! in the standard SSD kernels and the Mamba-2 combined backward

Repo: burn-mamba

Status: ready-for-agent

Blocked by: ../burn-stack/.scratch/einsum-adoption/issues/03-f-einsum.md, 04-mamba2-tensor-paths-and-notation.md

Spec: `../spec.md`

**What to build:** the `F<B, D>` code of the standard SSD kernels (the K2-K5
forwards and their analytic backwards) and of the Mamba-2 combined backward.
It writes each contraction, multi-axis reduction and reorder as one
`burn_stack::f_einsum!` call, with the subscripts of `docs/notation.md`. The
kernels keep their fused operands. Outputs and gradients do not change.

## Context

burn-stack ticket 03 added `f_einsum!`: each call site plans its equation
once, and the plan runs on the primitives of `B`. Its `## Comments` give the
pushed commit. Ticket 04 converted the `Tensor` twins of these kernels
(M1-01..08). Mamba-3 also calls these kernels, so the Mamba-3 tests check this
ticket too. Ticket 11 converts the Mamba-3 `F` code.

### Pin

- [ ] Move both `rev` values of burn-stack in `Cargo.toml` to the pushed commit
  of burn-stack ticket 03. Follow "The burn-stack pin" of
  `docs/agents/issue-tracker.md`: other sessions are active, so do not leave
  the `[patch]` on in a commit. Run `cargo check` to update `Cargo.lock`.
- [ ] burn-stack stays at 0.54.0 and the change adds API only, so burn-mamba's
  version does not change.

## Sites

From `inventory/M1.md` (each entry gives the equation with fused subscripts
`T`, `L`. Nothing was compiled, so check each one):

- [ ] K2: M1-14 (forward), M1-15 (backward).
- [ ] K3: M1-16 (forward, and the extended form), M1-17 (backward matmuls),
  M1-18 (backward reductions).
- [ ] K4: M1-19 (backward reduction, and `combined_backward.rs`).
- [ ] K5: M1-20 (BLUE forward), M1-21 (ORANGE and combine), M1-22 (BLUE
  backward), M1-23 (backward matmuls), M1-24 (`scatter_fused_read_d_da` and
  the intra-chunk reductions), M1-25 (K5 layout swaps).
- [ ] Mamba-2 combined backward: M1-26 (`d_d_h`), M1-27 (`d_dt`, `d_a`).
- [ ] The `Δ` layout permutes of M1-13 that are on `F`.
- [ ] Keep the operand order of the inventory in calls with three or more
  operands. Each backward takes its large tensors by value: keep that, and
  clone only where a tensor is read again (the module header of
  `src/standard_ssd/kernels.rs`).

## Tests

Seams (`docs/agents/testing.md`): "Form agreement" for Mamba-2
(`src/mamba2/ssd/ssd_path/tests.rs`: the serial-recalculated gradients
against the minimal form) and for Mamba-3 (the D-paths and S-paths tests), and
`src/mamba2/ssd/serial_recalculated/combined_backward/tests.rs`.

- [ ] Change the forward kernels and the backward kernels in separate commits:
  form agreement checks each against the unchanged other half and against the
  minimal form.
- [ ] All existing tests pass at their existing tolerances. If a test fails
  only by tolerance, record the test, the old and new differences and the
  reason under `## Comments`, and ask the user before loosening it.
- [ ] `cargo test --lib -- --test-threads=1`, `./scripts/check.sh` and
  `cargo test --examples -j 1 -- --test-threads=1` pass.
- [ ] `./scripts/check.sh` builds only `backend-flex`, so it does not compile
  the custom backward of the `cubecl` and `fusion` paths. Run these too, with
  no warnings: `cargo check --tests --features "backend-cpu,fusion"` and
  `cargo check --tests --features "backend-wgpu,fusion"`. First run them at the
  base commit: if one fails there, report it and do not count it against
  this ticket.

## References

- `src/standard_ssd/kernels.rs` module header, `src/standard_ssd/combined_backward.rs`.
- `../burn-stack/src/utils/fprim.rs` (`F`, `f_einsum!`) and its tests.
- Math reference: the header of `src/mamba2/mamba2.rs`.
- Burn autodiff rules: `../burn-stack/docs/burn/autodiff-semantics.md` §6, §7
  (the graph and its memory) and §11: this math runs inside a `Backward` on the
  inner backend.

## Comments
