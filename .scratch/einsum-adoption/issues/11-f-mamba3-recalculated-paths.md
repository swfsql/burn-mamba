# 11: f_einsum! in the Mamba-3 recalculated paths

Repo: burn-mamba

Status: ready-for-agent

Blocked by: 10-f-standard-ssd-mamba2-backward.md, 06-mamba3-single-ssd-tensor-paths.md

Spec: `../spec.md`

**What to build:** the `F<B, D>` code of the Mamba-3 single-SSD
serial-recalculated path (its K5 chunk scan, the diagonal correction forward
and backward, the combined backward) writes each contraction, reduction and
reorder as one `f_einsum!` call. Outputs and gradients do not change. This is
the last ticket of the spec.

## Context

Ticket 10 moved the pin to burn-stack ticket 03 and converted the shared
standard SSD kernels. Ticket 06 converted the `Tensor` twins of these sites
(M2-06, M2-07). The pin does not move again.

## Sites

From `inventory/M2.md` (nothing was compiled, so check each equation):

- [ ] M2-17 `k5_single_ssd_chunk_scan` (as M2-04 and M2-06, with
  `scale_bnlh`).
- [ ] M2-18 `y_diag_correction_mimo` on `F`, and M2-19 its backward (eight
  equations, `m` read rank, `M` write rank).
- [ ] M2-20 the SISO forward and backward on `F`: only the scale parts. The two
  `sum_dim` dots stay (spec, "Excluded sites").
- [ ] M2-21 `d_scale_k3`, `d_origin`.
- [ ] M2-23 the `d_y` layout reorder.
- [ ] The broadcast scales with no sum on `F` in these files (M2, "Not
  candidates", the `b * scale_bnlh11` locations in `s_rec/`).

## Tests

Seams (`docs/agents/testing.md`): "Form agreement" (S-paths:
`single_ssd_paths_agree*`, gradients included) and the tests of
`src/mamba3/single_ssd/ssd/serial_recalculated/diag/tests.rs`.

- [ ] Change the forward kernels and the backward kernels in separate commits.
- [ ] All existing tests pass at their existing tolerances (see ticket 10,
  "Tests", for a failure by tolerance).
- [ ] `cargo test --lib -- --test-threads=1`, `./scripts/check.sh` and
  `cargo test --examples -j 1 -- --test-threads=1` pass.
- [ ] The `cubecl` and `fusion` builds of ticket 10, "Tests", pass with no
  warnings.

## After this ticket

- [ ] Under `## Comments`, list for the user the sites of the spec section
  "Out of Scope" (the changed lowerings) that the tickets touched, so that the
  example re-runs know where to look for a slowdown. Add these two items:
  - `normed_score` (burn-stack) makes a `[1]` tensor for `scale` at each call.
    Watch it on the GPU and fusion backends, inside `MultiGateResidual`.
  - The unfused Mamba-3 `einsum!` calls make intermediates of rank 8 or 9
    (minimal and serial K5, `diag`, `token_band`). `check.sh` runs only
    `backend-flex`. Check their behavior and cost on CubeCL, CUDA and
    LibTorch in the benchmark runs.

## References

- `src/mamba3/single_ssd/ssd/serial_recalculated/` headers. Math reference:
  the header of `src/mamba3/mamba3.rs`.
- `../burn-stack/src/utils/fprim.rs` (`F`, `f_einsum!`).
- Burn autodiff rules: `../burn-stack/docs/burn/autodiff-semantics.md` §6, §7
  and §11.

## Comments
