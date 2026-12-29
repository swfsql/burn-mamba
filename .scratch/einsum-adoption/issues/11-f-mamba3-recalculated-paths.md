# 11: f_einsum! in the Mamba-3 recalculated paths

Repo: burn-mamba

Status: resolved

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

- [x] M2-17 `k5_single_ssd_chunk_scan` (as M2-04 and M2-06, with
  `scale_bnlh`).
- [x] M2-18 `y_diag_correction_mimo` on `F`, and M2-19 its backward (eight
  equations, `m` read rank, `M` write rank).
- [x] M2-20 the SISO forward and backward on `F`: only the scale parts. The two
  `sum_dim` dots stay (spec, "Excluded sites").
- [x] M2-21 `d_scale_k3`, `d_origin`.
- [x] M2-23 the `d_y` layout reorder.
- [x] The broadcast scales with no sum on `F` in these files (M2, "Not
  candidates", the `b * scale_bnlh11` locations in `s_rec/`).

## Tests

Seams (`docs/agents/testing.md`): "Form agreement" (S-paths:
`single_ssd_paths_agree*`, gradients included) and the tests of
`src/mamba3/single_ssd/ssd/serial_recalculated/diag/tests.rs`.

- [x] Change the forward kernels and the backward kernels in separate commits.
- [x] All existing tests pass at their existing tolerances (see ticket 10,
  "Tests", for a failure by tolerance).
- [x] `cargo test --lib -- --test-threads=1`, `./scripts/check.sh` and
  `cargo test --examples -j 1 -- --test-threads=1` pass.

## After this ticket

- [x] Under `## Comments`, list for the user the sites of the spec section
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

- Commits:
  - `5f5cee3`: Mamba-3 single-SSD recalculated forward `F` kernels (M2-17,
    M2-18, M2-20 forward scales, K3 `b * scale`).
  - `092000e`: Mamba-3 single-SSD recalculated backward `F` kernels (M2-19,
    M2-20 backward scales, M2-21, M2-22 `d_scale_lower` permute, backward
    `b * scale` and `d_b_k3`). M2-23 (`d_y` natural layout) landed in
    ticket 10 (`4d794c9`).
  - `965bee3`: doc review fixes (`y_diag_correction_backward_siso` and
    `k5_single_ssd_chunk_scan`).
- No tolerance changed. No public signature changed, so the version stays.
- At `5f5cee3`, `cargo check` and `cargo test --lib -- --test-threads=1`
  passed (412 passed, 3 ignored). At `092000e`, `./scripts/check.sh` passed
  with zero warnings (412 lib tests, 80 example tests, per-family builds,
  docs, host paths, prose) and
  `cargo run --example reset-majority -- --training --inference` passed.
  At `965bee3`, `ste-lint.py`, `cargo check` and both `cargo doc` builds
  passed with zero warnings.
- Performance watch list for the example and benchmark re-runs (sites of
  spec "Out of Scope" touched across tickets 01-11):
  - Broadcast `mul` + `sum` to `matmul` (burn-stack ticket 01): S1-01
    `normed_score`, S1-02 `MultiGateResidual::pool`, S1-03
    `Residuals::close_span`, S1-04 `cos_distance` (1x1 matmuls), S1-12
    `CrossEntropyLoss::forward`, S1-13 `Routing::fractions`.
  - Broadcast `mul` + `sum` to `matmul` (Mamba-2 ticket 04): M1-02 K3 chunk
    state, M1-04 K5 ORANGE, M1-09 `Mamba2::step` conv dot (decode hot path),
    M1-11 `Mamba2::step` `ch_bhp` readout (decode hot path).
  - Broadcast `mul` + `sum` to `matmul` (Mamba-3 ticket 07 and Mamba-1
    ticket 08): M3-01 `plant_tail` MIMO merge, M4-02 Mamba-1 scan readout,
    M4-05 `Mamba1::step` conv dot (decode hot path), M4-07 Mamba-1 step
    readout.
  - Broadcast `mul` + `sum` to `matmul` (standard SSD and Mamba-2 `F`
    backward, ticket 10): M1-18 K3 `d_decay`, M1-19 K4 `d_decay_bhn`, M1-22
    K5 BLUE `d_da`, M1-24 K5 `d_scale` (`bnhTL,bnhTL->bnhL`, permutes both
    score-sized operands on the Mamba-3 single-SSD path), M1-26 `d_d_h`,
    M1-27 `d_dt` and `d_a`.
  - Broadcast `mul` + `sum` to `matmul` (Mamba-3 single-SSD `F` backward,
    ticket 11): M2-19 `y_diag_correction_backward_mimo` `d_gamma`
    (`1x(m*p)x1` matmul with `h`/`m` permutes), M2-21 `d_scale_k3`
    (`1x(m*r)x1` matmul with `h`/`m` permutes, runs at every `mimo_rank`
    including SISO).
  - Test loss seeds (burn-stack ticket 02 and burn-mamba ticket 09): S1-17,
    S1-18, M1-29, M2-27, M3-10, M4-10, M4-11 (tests only).
  - Extra permutes from canonical axis order: S1-05 and S1-06 `smooth`,
    M3-01 `plant_tail` MIMO merge (5-D), and other sites whose output axis
    order differs from operand order. In `k5_single_ssd_chunk_scan` LOWER
    (M2-17), the aligned layout `b n t m h p M l` puts `M` before `l` and
    can add one CB-sized copy while shrinking the decay by `mimo_rank^2`.
  - `mimo_outer_sum_mimo` (ticket 05) at `mimo_rank == 1` keeps its matmul
    form. The SISO twins (`mimo_outer_sum_siso`, `step_readout_siso`, and
    the `qk`/`dyv` dots of `y_diag_correction_siso` and its `F` twin) stay
    hand-written.
  - `normed_score` (burn-stack) makes a `[1]` tensor for `scale` at each
    call. Watch it on the GPU and fusion backends, inside
    `MultiGateResidual`.
  - The unfused Mamba-3 `einsum!` and `f_einsum!` calls make intermediates
    of rank 8 or 9 (minimal and serial K5, `serial_recalculated` K5 LOWER,
    `diag`, `token_band`). `check.sh` runs only `backend-flex`. Check their
    behavior and cost on CubeCL, CUDA and LibTorch in the benchmark runs.
