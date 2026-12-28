# 06: einsum! in the Mamba-3 single SSD Tensor paths

Repo: burn-mamba

Status: resolved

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

- [x] M2-04 (state-to-output) at its single-SSD locations, if ticket 05 left
  them.
- [x] M2-06 (strict-lower intra-chunk, serial and minimal).
- [x] M2-07 `y_diag_correction_mimo`.
- [x] M2-08 `y_diag_correction_siso`: only the scale part. The `qk` dot stays
  as `mul` + `sum_dim` (spec, "Excluded sites").
- [x] M2-09 `token_band_correction` (`J` = taps).
- [x] M2-10 the per-chunk seeds of `forward_single_ssd_packed` (partial).
- [x] The broadcast scales with no sum in this code (M2, "Not candidates", the
  "Broadcast scales" bullet: `b * scale_bnlh11` at its `Tensor` locations,
  `v_prev * nu_head`). Skip the ones in `F` code (ticket 11).
- [x] Fused or unfused operands: as ticket 05 (spec, "Fused shared kernels").

## Tests

Seams (`docs/agents/testing.md`): "Form agreement" (S-paths:
`single_ssd_paths_agree*` in `src/mamba3/single_ssd/ssd/ssd_path/tests.rs`,
and `src/mamba3/single_ssd/single_ssd/tests.rs`), "Forward/step parity"
(`src/mamba3/single_ssd/single_ssd/tests.rs`) and "Mechanism against its
direct form" (`src/mamba3/single_ssd/token_band/tests.rs`: its `reference`
oracle M2-25 stays hand-written).

- [x] Change the minimal and the serial forms in separate commits.
- [x] All existing tests pass at their existing tolerances (see ticket 04,
  "Tests", for a failure by tolerance).
- [x] `cargo test --lib -- --test-threads=1`, `./scripts/check.sh` and
  `cargo test --examples -j 1 -- --test-threads=1` pass.

## References

- Math reference: the header of `src/mamba3/mamba3.rs`. Subscripts:
  `docs/notation.md`.
- `einsum!`: `../burn/crates/burn-tensor/src/einsum_macros.rs`, lowering in
  `../burn/crates/burn-tensor/src/tensor/api/einsum/execution.rs`.
- Burn autodiff rules: `../burn-stack/docs/burn/autodiff-semantics.md` §1 and
  §11.

## Comments

- Commits:
  - `2ec5611`: the minimal form.
  - `2f4854c`: the serial form.
  - `d492d0b`: the diagonal correction.
  - `845f4d9` and `e5a9846`: the token band.
  - `7898c20`: the packed seeds and the ν scale.
  - `048dac2`: the K4 chunk decay of the Mamba-3 serial form.
  - `6529ea6`: the review fixes.
- No tolerance changed. No public signature changed, so the version stays.
- At `6529ea6`, these pass: `cargo test --lib -- --test-threads=1` (411
  passed, 3 ignored), `cargo test --examples -j 1 -- --test-threads=1`,
  `./scripts/check.sh` with its prose step, and the Mamba-3 lib tests with
  `--features dev-f16` (263 passed, 5 ignored).
- Choices that differ from the inventory:
  - `k2_ssd_bmm` keeps its fused output. So `k2_ssd_bmm`, `k5_ssd_chunk_scan`
    and `k5_single_ssd_chunk_scan` keep their `pub` signatures. The serial
    K5 splits the fused CB to `cb_bnhtmlM`, as the double-SSD K5 does. The
    cost is a fuse and split round-trip of CB. An unfused K2 (rank 7) is an
    option for later, with a minor version bump.
  - The diagonal correction scales the Gram matrix by γ before the product
    with V, in both branches (`c, b, gamma, v` and `qk, gamma, v`). The
    intermediate is then `m × M` per head, not `m × p`. M2-07 kept the old
    order.
  - The token band is one call, `"btmhr,btJMhr,btJh,btJMhp->btmhp"`. The
    weight scales the Gram matrix, not V.
  - The minimal form also converts the `Δ` permute (M2-22) at its
    single-SSD location.
- One site that the ticket does not list is now `einsum!`: the K4 chunk
  decay of the Mamba-3 serial form (`"bh,bhpr->bhpr"`, as the Mamba-2 twin
  of ticket 04).
- Left over: the strict decay block of the serial and the minimal form is
  almost the same code. A shared helper is optional.
