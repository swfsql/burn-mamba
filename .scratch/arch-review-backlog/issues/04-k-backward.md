# 04: One K1–K3 backward for both pathways

Status: resolved

Blocked by: `10-one-standard-ssd-scan.md`

From the architecture review of 2026-11-03. Line numbers are those of commit
`42ca3d0e`. Not compiled.

**Files:** `src/mamba3/double_ssd/ssd/serial_recalculated/combined_backward.rs:256-306,412-543`,
`src/mamba3/single_ssd/ssd/serial_recalculated/combined_backward.rs:418-539`.

**Problem:** 566 lines hide a difference of a few terms: `y_diag`, `scale`, the strict
mask and the seeds. Normalised, 194 of 271 double-SSD lines occur in single-SSD.

The forward K1–K4 and `k4_ssd_state_passing_backward` are already shared. The K1 suffix
sum, the K2 backward and BLUE are copies. K3 differs only in `k_scaled` and the
`d_scale` split. A K3 fix needs two edits (`e43b32e3`, `0ac8e539`). Single-SSD lacks
three `san` guards that double-SSD has (`d_c_blue`, `diff`, `d_da_blue`).

**Direction:** The K1, K2, K3 and BLUE backwards move beside their forwards in
`double_ssd/ssd/serial_recalculated/serial_recalculated.rs`. Each
`combined_backward` becomes a short assembly.

**ADR-0007 holds:** each fast form still meets autodiff on its own simple form.

**Cost:** Helpers must take tensors by value and drop them at the same points. A
clone that a caller holds raises the GPU peak. The user checks it with `./bench.sh`.

**A later step, worth exploring:** Mamba-2 and the Mamba-3 copy of the standard SSD scan
share one implementation. By reading, with no numeric check, the Mamba-3 kernels compute
the Mamba-2 K1–K5 at `m = 1` and `u = 1`, with `v = dt·x` and `da = dt·A`, plus the D
skip. It needs a Mamba-2 bench by the user, and the fast form stops mirroring
`_mamba_chunk_scan_combined_bwd` line by line.

## Comments

### Triage notes

**Decisions of the maintainer:**

- K5 can join the shared math in principle, but the maintainer is not sure that it can.
  The implementing agent decides, under the conditions of the brief.
- A code read replaces a measurement of the peak memory.
- The Mamba-2 step comes before this ticket, or in the same change. Triage selected
  "before". See `10-one-standard-ssd-scan.md`, which also holds the numeric check.

**Checks against the code:**

- The line numbers above still hold. After `42ca3d0e`, one doc line changed in each
  file.
- No shared K1, K2, K3 or BLUE backward exists. Only `k4_ssd_state_passing_backward` is
  shared. `.out-of-scope/` does not exist.
- The overlap reproduces approximately: 182 of 231 normalised lines, with a
  normalisation close to that of the review. See `tmp/triage-04/overlap.py`.
- BLUE, K2 and K1 are the same math in both files, apart from the `san` guards. K3
  differs only in `k_scaled` and the `d_scale` split.
- ADR-0007 holds. `Minimal` against `SerialRecalculated` compares every gradient of each
  pathway, for SISO, MIMO, one chunk and a read stride. The single-SSD case includes
  `d_scale` and `d_gamma`. The autodiff forms do not use the shared code.
- The **Direction** moves 173 of 564 double-SSD lines and 144 of 566 single-SSD lines.
  Each `combined_backward` stays above 400 lines. So K1–K3 and BLUE alone do not give a
  short assembly.

**Corrections to the text above:**

- `./bench.sh` reports time and `./kernels.sh` reports launches. Neither reports peak
  memory.
- `e43b32e3` and `0ac8e539` are the batching and read-axis refactors. They show lockstep
  edits, and they are not K3 fixes.
- Single-SSD lacks five `san` guards, not three. The other two are `d_da_orange` and
  `d_da`. Later guards cover both.

### Agent brief

**Category:** enhancement

**Summary:** One K1, K2, K3 and BLUE backward serves both Mamba-3 pathways. K5 joins
them if the conditions below hold. This brief replaces the **Direction** and the
**Cost** above. Ticket 10 replaces the **later step**.

**Current behaviour:**

- The two Mamba-3 `combined_backward` functions hold copies of the K1, K2, K3 and BLUE
  backwards.
- The two K5 chunk-group passes also hold copies, around a term that differs: ORANGE on
  double-SSD and LOWER on single-SSD.

**Desired behaviour:**

- Each of the K1, K2, K3 and BLUE backwards exists once, beside its forward, in the
  module that ticket 10 creates. `k3_ssd_chunk_state_extended` is beside
  `k3_ssd_chunk_state`.
- Each `combined_backward` assembles those functions and adds only the terms of its
  pathway.
- The K5 pass follows the decision below.
- The outputs, the final caches and the gradients of every family and SSD path stay the
  same.

**Key interfaces:** The names follow `k4_ssd_state_passing_backward`, and the agent can
change them.

| Function | Takes | Returns |
|---|---|---|
| `k1_ssd_chunk_cumsum_backward` | `d_da_cumsum_bhnl` | `d_da_bnlh` |
| `k2_ssd_bmm_backward` | `d_cb_bnhTMLM`, `c_bntmhr`, `b_bnlmhr` | `d_c_bntmhr`, `d_b_bnlmhr` |
| `k3_ssd_chunk_state_backward` | `d_intra_chunk_state_bnhpr`, the K3 intermediates, `v_bnlmhp`, the K3 input projection | `d_v_bnlmhp`, the gradient of that projection, `d_da_cumsum_bhnl` |
| BLUE, for one chunk group | `d_y_bnhTMp`, `da_cumsum_bnhTM`, `c_bnhTMr`, `chunk_input_state_bnhpr`, `read_stride` | `d_chunk_input_state_bnhpr`, `d_c_bnhTMr`, `d_da_bnhl` |

Double-SSD gives `b_bnlmhr` to K3. Single-SSD gives `k_scaled_bnlmhr`, and it splits the
returned gradient into `d_b` and `d_scale` itself.

**The K5 decision:** Think about this before you write code. The maintainer is not sure
that K5 can move.

By reading, and not compiled:

- These parts are the same in both pathways:
  - the group slices and the `da_cumsum` setup
  - the decay with its mask
  - the split of `d_da` into its target and source terms
- ORANGE has mask diagonal 1. LOWER has mask diagonal 0.
- LOWER has a `scale` per source position and returns `d_scale`. With no scale, its
  statements reduce to those of ORANGE: `prod` is `w`, and `d_prod` is `d_w`.

Share the K5 pass only if all of these conditions hold:

1. Double-SSD holds no extra score-shaped tensor and no extra clone of one.
2. Each pathway keeps its operations and their order.
3. The function takes the scale and the mask diagonal as plain arguments, with no
   callback.
4. The result is easier to read than the two copies.

If a condition fails, keep the ORANGE and LOWER math in each pathway. Share only the
parts that are the same. Write the failed condition in the ticket. Both outcomes meet
this brief.

**Constraints:**

- A function takes each large tensor by value. A caller clones a tensor only if the
  caller reads that tensor again.
- The shared functions keep the `san` guards of double-SSD. Single-SSD gains them under
  `check-nan` and `check-inf` only.
- The forward K5 of each pathway stays separate.

**Acceptance criteria:**

- [x] No Mamba-3 `combined_backward` holds the body of a K1, K2, K3 or BLUE backward.
- [x] The K5 pass is shared, or the ticket states which condition failed.
- [x] `cargo test --lib -- --test-threads=1` passes with no change to an expected value
      or a tolerance.
- [x] A temporary mutation of each shared function fails tests of both pathways. Each
      mutation is reverted.
- [x] `cargo test --examples -j 1 -- --test-threads=1` and `./scripts/check.sh` pass.
- [x] `cargo check` and `cargo doc --all --no-deps` give no warnings.
- [x] The module headers name the new place of the backwards. The File Map is current.

**Benches:** The agent stops after the last commit, because only the user runs the
benches. The reports in the repo before the first commit of this ticket are the
baseline. After the runs, compare the reports with
`scripts/compare_reports.py <the commit before this ticket> --changed '*/mamba[23]*'`.

- No launch count rises in the `cuda` column of `kernels.md`.
- The time stays within run noise, as the user judges it. After ticket 10, this change
  reaches Mamba-2 and Mamba-3, so only the `mamba1` rows show the noise of the run.
- The peak memory has no measurement. The maintainer accepted a code read: by-value
  functions can only free a tensor earlier, because `combined_backward` holds `v`, `b`,
  `c` and `da` until it returns.

**Out of scope:**

- The move of the math out of the `mamba3` module, and the Mamba-2 chain rule. Ticket 10
  does them.
- The DIAG backward of single-SSD.
- `Minimal`, `Serial` and `step`.

### Implementation state

**Commit:** one commit. It holds the fixes of the review. The base is `dd786989`.

**Where the code is:** `src/standard_ssd/kernels.rs` holds `k1_ssd_chunk_cumsum_backward`,
`k2_ssd_bmm_backward`, `k3_ssd_chunk_state_backward`, `k5_blue_backward` and
`k5_ssd_chunk_scan_backward`, each beside its forward. `src/standard_ssd/combined_backward.rs`
falls from 522 to 226 lines. The single-SSD `combined_backward.rs` falls from 565 to 296
lines. It keeps DIAG, the K3 split into `d_b` and `d_scale`, and the seeds.

**The K5 decision: K5 is shared.** All four conditions hold.

1. Double-SSD holds no extra score-shaped tensor and no extra clone. With `scale: None`,
   `prod` is `w` and `d_prod` is `d_w`, so the statements are those of ORANGE.
2. Each pathway keeps its K5 operations and their order. The Spec review walked both old
   passes against the new one and found no moved statement inside K5.
3. The function takes `scale_bnlh: Option<_>` and `mask_diagonal: i64`, with no callback.
4. One pass with two small `match` blocks replaces two copies of about 160 lines. This
   condition is a judgement.

**Differences from the brief:**

- `k2_ssd_bmm_backward` and `k3_ssd_chunk_state_backward` take the projection on the fused
  axis (`b_bnLMhr`, `k_bnLMhr`), not `b_bnlmhr`. So double-SSD keeps its one reshape of
  `b`. In CubeCL, a reshape that cannot update only the strides costs a copy (by reading
  `burn-cubecl/src/ops/base.rs`). The launch gate is the reason.
- `k5_blue_backward` also takes `mimo_rank`, to split the fused read axis.
- One statement moved outside K5: in K3 of both pathways, the reshape of `b` or `k_scaled`
  now comes before the reshape of `v`. The two reshapes do not depend on each other.

**The notes of ticket 10:** `k3_decay` holds the decay of the two K3 forms. The two forms
stay separate, because the plain form holds no clone of the intermediates during its
matmul. `expand_causal_mask` holds the K5 mask expansion for the K5 backward and the two
K5 forwards. `k5_da_cumsum_on_chunk_axes` does the same for the fused cumsum. These helpers
keep the operations of each forward. The two forward K5 functions stay separate.

**Tests:** `cargo test --lib` gives 390 passed, 0 failed and 4 ignored. This is the count of
the base. No expected value or tolerance changed. `./scripts/check.sh` exits with 0 on the
tree of the commit.

**Mutation check:** one sign flip for each output of each shared function, selected at run
time. All were reverted. The table counts the failed tests by module name. A test of
another module is in the total only.

| Mutation (a sign flip of) | Failed | Double-SSD | Single-SSD | Mamba-2 |
|---|---|---|---|---|
| None (control) | 0 | 0 | 0 | 0 |
| The K1 backward | 33 | 8 | 8 | 8 |
| `scatter_chunk_end` | 25 | 8 | 8 | 7 |
| `d_c` of K2 | 31 | 8 | 8 | 7 |
| `d_b` of K2 | 31 | 8 | 8 | 7 |
| `split_fused_axis` | 32 | 8 | 8 | 8 |
| The exponent of `k3_decay` | 54 | 8 | 8 | 9 |
| `d_v`, `d_k`, `d_da_cumsum` of K3 | 25 each | 8 each | 8 each | 7 each |
| `da_cumsum_bhnLM` and `da_cumsum_bhnTM` | 72 each | 8 each | 8 each | 9 each |
| BLUE `d_chunk_input_state` | 25 | 8 | 8 | 7 |
| BLUE `d_c` | 22 | 7 | 7 | 6 |
| BLUE `d_da` | 23 | 7 | 7 | 7 |
| `mask_diagonal` + 1 | 34 | 8 | 8 | 9 |
| `expand_causal_mask` | 92 | 9 | 3 | 12 |
| The intra-chunk `d_v` | 32 | 8 | 8 | 8 |
| `d_cb` | 31 | 8 | 8 | 7 |
| The intra-chunk `d_da` | 32 | 8 | 8 | 8 |
| `d_scale` | 15 | 0 | 8 | 0 |
| `scatter_fused_read_d_da` | 32 | 8 | 8 | 8 |

`d_scale` fails no double-SSD test because double-SSD gives no scale. The first run came
before three edits that keep the math: `expand_causal_mask` moved into `kernels.rs`,
`d_scale` became a second return value, and `scatter_fused_read_d_da` joined two copies.
The last row is a separate run for that helper.

**The review:** Standards and Spec ran one after the other. Both found the same defect: the
single-SSD headers named the old place of the backwards. The commit fixes it, and:

- the shape suffix `x_bnhXMq`, which used letters outside the Notation table
- the duplicate scatter of `d_da`, now `scatter_fused_read_d_da`
- `scale_terms`, now `w_factors`
- the glossary entry of the standard SSD scan and a note on the accumulator
- "keeps its peak memory", which compared with nothing in the code

**Judgement calls of the review, left open:**

- The pairs `(k3_decay, k3_decayed_v)` and `(da_cumsum_bhnLM, da_cumsum_bhnTM)` travel
  together. The interface table of this brief passes them as separate arguments.
- The expansion of `da_cumsum` to the fused axis occurs in `k3_decay` and in
  `k5_da_cumsum_on_chunk_axes`. It is one chain of three operations.

**Benches:** only the user runs them. The base is `dd786989`. After `./bench.sh` and
`./kernels.sh`, run `scripts/compare_reports.py dd786989 --changed '*/mamba[23]*'`.

### Bench result

The maintainer accepted the result.

The numbers come from one run of `./bench.sh` and one run of `./kernels.sh` (three fusion
runs) after `356df97e`, against the reports of `dd786989`. Each Mamba-2 and Mamba-3 cell
reaches the changed code, so only the three `mamba1` cells show the noise of the run.

- **Launches, `cuda`:** all 27 counts are the same.
- **Launches, `cuda + fusion + autotune`:** 21 of 27 counts are the same. `train` `mamba2`
  falls from 315 to 314. `train` `mamba3/siso-double-ssd` falls from 604 to 602. Four ranges
  overlap. No count rises.
- **Time**, the change of the new time against the old time. A row of changed cells shows
  the geometric mean of 8 cells and the range:

  | | flex | cuda | cuda + fusion + autotune |
  |---|---|---|---|
  | `forward`, changed | −1.6% (−8.0 to +10.0) | −1.4% (−6.2 to +0.9) | +2.4% (−6.9 to +10.2) |
  | `forward`, `mamba1` | +0.3% | −1.0% | −11.5% |
  | `train`, changed | +21.3% (−1.9 to +54.6) | +1.9% (−4.2 to +28.0) | −5.3% (−17.0 to +15.4) |
  | `train`, `mamba1` | +0.9% | +3.4% | +2.3% |
  | `step`, changed | +0.9% (−9.4 to +9.2) | +1.8% (−6.4 to +8.3) | −2.7% (−11.6 to +12.0) |
  | `step`, `mamba1` | +5.5% | −3.1% | −5.7% |

- **Peak memory:** no measurement. Neither report holds it. The maintainer accepted this
  gate on the code read of the brief.

**The flex column and the allocator:**

The `train` cells of flex rose in the report, up to +54.6% on `rotor4d`. 7 of the 8 changed
cells are above their range in the last five reports. The GPU columns show no such rise. An
A/B showed that this commit does not cause the rise, and that the allocator moves these
cells.

The A/B ran both commits in one session, in alternation, two rounds each, on the build of
the reports. It ran six `train` cases in two settings:

- **default:** the glibc malloc, as the reports ran it.
- **`notrim`:** `MALLOC_TRIM_THRESHOLD_=17179869184` and `MALLOC_MMAP_MAX_=0`. The process
  keeps its freed pages.

Flex `train`, the mean of two rounds, in ms:

| case | default: `dd786989` | default: `356df97e` | change | `notrim`: `dd786989` | `notrim`: `356df97e` | change |
|---|---|---|---|---|---|---|
| `mamba2` | 106.0 | 107.4 | +1.3% | 90.7 | 92.5 | +1.9% |
| `siso` | 154.3 | 155.1 | +0.5% | 106.9 | 109.2 | +2.2% |
| `mimo-rank4` | 578.2 | 556.9 | −3.7% | 315.5 | 318.4 | +0.9% |
| `quaternion4d` | 316.6 | 317.9 | +0.4% | 257.4 | 258.2 | +0.3% |
| `rotor4d` | 517.1 | 529.0 | +2.3% | 443.5 | 442.3 | −0.3% |
| `siso-double-ssd` | 174.3 | 182.1 | +4.5% | 130.8 | 138.1 | +5.6% |

- The same commit differs by up to about 4.4% between its two rounds.
- The heap settings alone make `dd786989` 14% to 45% faster on these cases.
- In the default setting, `dd786989` is 15% to 47% slower than its own report. So the rise
  in the report does not come from the code of this commit.
- With `notrim`, `dd786989` is within 5% of its report on five of the six cases.
  `mimo-rank4` is 25% faster than its report.

**The mechanism, by reading:** Flex allocates each tensor from the global allocator and
has no buffer pool (burn-flex 0.22.1). This crate, burn-stack and burn-flex set no global
allocator. Under the defaults of glibc, the `mmap` threshold moves with the frees of the
process, and the top of the heap returns to the system. So a flex cell can depend on the
cells that ran before it and on the order of the allocations. This commit changes that
order: `combined_backward` drops `cb` and `d_y` at the end of the K5 pass.

**Not measured:** no run counted page faults, and no run isolated the history of the
process. The A/B leaves out `mamba1` and the other cells, so its default setting is not
comparable with the reports.

**The consequence:** the flex run of `bench.sh` keeps its freed pages from now on, with the
two settings above. The GPU runs keep the defaults. The flex column of the next report is
not comparable with the reports before this change.
