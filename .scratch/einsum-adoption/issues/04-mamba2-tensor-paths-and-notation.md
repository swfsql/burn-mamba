# 04: einsum! in the Mamba-2 Tensor paths, the notation rules and the coding standard

Repo: burn-mamba

Status: ready-for-agent

Blocked by: ../burn-stack/.scratch/einsum-adoption/issues/01-tensor-sites-and-coding-standard.md

Spec: `../spec.md`

**What to build:** the `Tensor` code of Mamba-2 (the minimal and serial SSD
forms, the decode step, the packed forward) writes each contraction, broadcast
scale and axis reorder as one `einsum!` call with shape-suffix subscripts.
`docs/notation.md` gives the subscripts of a suffix that repeats a letter, and
`CODING_STANDARDS.md` gives the einsum rule. Outputs, final caches and
gradients do not change.

## Context

burn-stack tickets 01-03 come first: 01 wrote the einsum rule in burn-stack's
`CODING_STANDARDS.md`. This is the first burn-mamba ticket. Tickets 05-09
convert the rest of the `Tensor` code, and tickets 10-11 the `F<B, D>` code
after burn-stack ticket 03 (`f_einsum!`). This ticket needs no burn-stack API,
so the pin does not move.

## Notation and standard

- [ ] `docs/notation.md`: a short section after the table, "Einsum
  subscripts". A subscript is the suffix of the operand name. A repeated label
  inside one operand is a diagonal in einsum, so a suffix that repeats a letter
  for two axes uses these subscripts (spec, "Repeated letters"):
  - intra-chunk target `t`, source `l`. Where a shared kernel keeps
    `chunk_len·mimo_rank` fused, target `T` = `t·m`, source `L` = `l·m`.
  - Mamba-3 MIMO read rank `m`, write rank `M`.
  - the chunk-to-chunk state scan `K`, `N` (each `nchunks + 1`).
  - token-band taps `J`.
  Names keep their suffixes. Only the subscripts differ.
- [ ] `CODING_STANDARDS.md`, `## Code`: the einsum rule, as in burn-stack's
  standard (ticket 01). It adds the burn-mamba exceptions: the SISO twins
  (spec, "Excluded sites") and the oracles. It points at the new notation
  section.

## Sites

From `inventory/M1.md` (each entry gives the equation, the lowering and the
oracle. Nothing was compiled, so check each equation):

- [ ] Serial form: M1-01 (K2 `CB`), M1-02 (K3 chunk state), M1-03 (K5 BLUE),
  M1-04 (K5 ORANGE).
- [ ] Minimal form: M1-05 (`Y_diag`, two calls), M1-06 (chunk state), M1-07
  (state scan, `K`/`N`), M1-08 (`Y_off`).
- [ ] Decode step: M1-09 (conv dot), M1-10 (`dtbx_bhpr`), M1-11 (`ch_bhp`).
- [ ] Reorders: M1-12 (packed forward), M1-13 (`Δ` layout permutes, at their
  `Tensor` locations only. The `F` ones are ticket 10).
- [ ] The broadcast scales with no sum in Mamba-2 `Tensor` code (M1, "Not
  candidates worth noting", the "Broadcast scales" bullet): the `D` skip, the
  `Δ·A` and `Δ·B` scales, the K1 `a_decay`, the step `dta_bhpr`, e.g.
  `einsum!("h,bnlhp->bnlhp", ..)`. Skip the ones inside `F` code (ticket 10).
- [ ] In calls with three or more operands, keep the operand order of the
  inventory, so that no intermediate is larger than now (spec, "Operand
  order").
- [ ] A comment that cites an einsum for code that is now that einsum goes.

Out of this ticket: M1-14..27 (on `F`, ticket 10), M1-28 (an oracle, stays),
M1-29 (ticket 09).

## Tests

Seams (`docs/agents/testing.md`): "Form agreement"
(`src/mamba2/ssd/ssd_path/tests.rs`: the minimal form is the oracle of the
serial and serial-recalculated forms, including gradients) and
"Forward/step parity" (`src/mamba2/mamba2/tests.rs`).

- [ ] Change the minimal form and the serial form in separate commits, so that
  form agreement checks each against the other unchanged form.
- [ ] Change the decode step (M1-09..11) in its own commit: forward/step parity
  checks it against the forward.
- [ ] All existing tests pass at their existing tolerances. If a test fails
  only by tolerance, record the test, the old and new differences and the
  reason under `## Comments`, and ask the user before loosening it.
- [ ] `cargo test --lib -- --test-threads=1` and `./scripts/check.sh` pass.
  `cargo test --examples -j 1 -- --test-threads=1` passes.

## References

- Math reference: the header of `src/mamba2/mamba2.rs`. Shape letters:
  `docs/notation.md`.
- `einsum!`: `../burn/crates/burn-tensor/src/einsum_macros.rs`. Lowering:
  `../burn/crates/burn-tensor/src/tensor/api/einsum/execution.rs`.
- Burn autodiff rules: `../burn-stack/docs/burn/autodiff-semantics.md` §1 and
  §11 (form agreement checks gradients).

## Comments
