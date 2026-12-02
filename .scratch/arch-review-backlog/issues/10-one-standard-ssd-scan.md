# 10: One standard SSD scan on primitives for Mamba-2 and double-SSD

Status: resolved

Blocked by: None

From candidate 3 of the architecture review (`tmp/arch-review/batch-b1.md`) and the
triage of ticket 04.

**Problem:** The standard SSD scan exists twice on primitives. Mamba-2 holds the scan
as its five kernels. The Mamba-3 copy has the same structure and two more axes:
`mimo_rank` and the read axis. The double-SSD pathway calls that copy once for each term
of the trapezoid. A K4 or reset fix needs a second derivation. The batching of
`e43b32e3` reached only the Mamba-3 copy, so Mamba-2 still walks K5 chunk by chunk.

## Comments

### Triage notes

**Decisions of the maintainer:**

- The standard SSD scan starts in Mamba-2, as one SSD call. Mamba-3 based double-SSD on
  that scan because of the trapezoid: one SSD call for each term. The single-SSD pathway
  came after double-SSD.
- This step comes before ticket 04, or in the same change. Triage selected "before",
  for the reasons below. One session can still do both tickets in order.
- `./bench.sh` and `./kernels.sh` already cover Mamba-2.
- The maintainer accepted a code read for the peak memory of ticket 04. Triage applies
  the same gate here. The maintainer did not decide this ticket separately.

**Checks against the code:**

- A throwaway probe compared the public functions of the crate, in
  `tmp/triage-04/probe/`:
  - One side is the Mamba-2 forward and `combined_backward`.
  - The other side is one SSD call of the double-SSD code, reduced to the Mamba-2 case.
    That case has `m = 1`, `u = 1`, `v = dt·x` and `da = dt·A`. The side adds the chain
    rule and the `D` skip.
  - On `flex` at fp32, the worst relative difference is 7.1e-7. The probe covers 10
    cases (5 shapes, each with and without resets), `y`, the final state and all 8
    gradients. A control showed that the comparison sees a 1% error.
- So this ticket needs no new math.
- `src/mamba2/` cannot call `src/mamba3/`. Each family is a separate feature, and
  `scripts/check.sh` builds each family alone. The Mamba-3 copy of the scan needs a home
  outside `src/mamba3/`.
- `mimo_rank` and the read axis are not the reason for double-SSD. The single-SSD
  pathway has both axes. `mimo_rank` is in the first Mamba-3 commit (`2bc33821`), before
  the trapezoid (`69ed6310`).
- The shared helpers of ticket 04 go to the same home. In the other order, those
  helpers move twice.
- This order also keeps the time gate clean: the `mamba1` and `mamba3` rows show the
  noise of the run.
- The peak memory by reading:
  - The K5 working set grows from one chunk to half of the chunks.
    `Mamba3SsdPath::backward_chunk_group` gives the bound: about six score-shaped
    tensors at half width stay under about four at full width in the forward K5.
  - The forward K5 of Mamba-2 also runs at full width.
  - `e43b32e3` measured this change on Mamba-3: 1847 MiB as a walk, 1685 MiB in halves.
  - The shared function holds `v` and `decayed_v`, where Mamba-2 holds `b_scaled`. These
    tensors are much smaller than a score tensor.
- `oracle_da_local_matches_einsum_minus_ddt_dt` reads two test-only fields. At the
  level of `v`, the identity is `d_da_local = Σₚ out·d_y − Σₚ d_v_orange·v`, because
  `d_dt_orange·dt = Σₚ d_v_orange·x·dt`. The probe did not run this identity.

### Agent brief

**Category:** enhancement

**Summary:** Mamba-2 and double-SSD call one standard SSD scan on primitives. That scan
has the axes of the Mamba-3 copy: `mimo_rank` and the read axis. Mamba-2 keeps only its
chain rule and its `D` skip.

**Current behaviour:**

- Mamba-2 holds the standard SSD scan on primitives: K1–K5, the extended K3 and the
  analytic backward.
- That backward walks K5 and K4 chunk by chunk.
- The `mamba3` module holds a copy of that scan, with `mimo_rank` and the read axis. A
  build with only the `mamba2` feature does not compile that module.

**Desired behaviour:**

1. One module outside the three family modules holds the standard SSD scan on primitives,
   with `mimo_rank` and the read axis. It compiles when `mamba2` or `mamba3` is on. It holds:
   - the forward K1–K5 and `k3_ssd_chunk_state_extended`
   - `k4_ssd_state_passing_backward` and `cat_chunk_groups`
   - `combined_backward` with `CombinedGrads`
   - the `prim` read-axis helpers, `chunk_tokens` and `backward_chunk_group`
2. Double-SSD calls that module. Its operations and their order do not change.
3. The forward of Mamba-2 forms `v_bnlhp = dt·x` and `da_bnlh = dt·a_decay`, calls the
   module with a length-1 `m` axis and `read_stride = 1`, and adds `D·x`.
4. The backward of Mamba-2 calls the shared `combined_backward` with the same inputs,
   then applies the chain rule:
   - `d_x = d_v·dt + d_y·D`
   - `d_dt = Σₚ d_v·x + d_da·a_decay`
   - `d_a_decay = Σ_{b,n,l} d_da·dt`
   - `d_d = Σ_{b,n,l,p} d_y·x`
   - `d_b`, `d_c`, `d_initial_state` and `d_origin` are the values of the shared
     function, with no `m` axis.
5. The outputs, the final caches and the gradients of every family and SSD path stay
   the same.

**Key interfaces:**

- `Mamba2BackendExt` and the `RecomputeOp` of Mamba-2 keep their inputs.
- `Mamba3DoubleSsdBackendExt` keeps its signature.
- The two `CombinedGrads` of Mamba-2 and double-SSD stay separate types.

**Constraints:**

- The `mamba2` feature does not imply `mamba3`.
- The module stays in this crate (ADR-0002).
- The docs of the module name the standard SSD scan and its two callers. They do not
  describe Mamba-2 as a case of double-SSD.
- The name of the module does not use "core". `GLOSSARY.md` lists "SSD core" under
  `_Avoid_`. A new term goes to `GLOSSARY.md` through `/domain-modeling`.
- A function takes each large tensor by value. A caller clones a tensor only if the
  caller reads that tensor again.
- The length-1 `m` axis exists only at the call into the module.
- `Minimal` and `Serial` of Mamba-2 do not change. They are the check of ADR-0007.
- `oracle_da_local_matches_einsum_minus_ddt_dt` stays, with the identity at the level
  of `v`. Its test-only fields move to the shared `CombinedGrads`.

**Acceptance criteria:**

- [x] `src/mamba2/` holds no primitive K1–K5 and no reverse per-chunk loop.
- [x] The `combined_backward` of Mamba-2 holds only the forming of `v` and `da`, the
      call, the chain rule and the `D` skip.
- [x] `cargo test --lib -- --test-threads=1` passes with no change to an expected value
      or a tolerance, and the oracle test runs.
- [x] A temporary mutation of each line of the chain rule fails at least one Mamba-2
      test. Each mutation is reverted.
- [x] `cargo test --examples -j 1 -- --test-threads=1` and `./scripts/check.sh` pass.
      `./scripts/check.sh` builds each family alone.
- [x] `cargo check` and `cargo doc --all --no-deps` give no warnings.
- [x] The module headers of Mamba-2 do not say that this path mirrors `ssd_combined.py`.
- [x] An ADR records the trade-off: the fast form of Mamba-2 does not mirror
      `_mamba_chunk_scan_combined_bwd` line by line.
- [x] The File Map of `CLAUDE.md` names the new module.

**Benches:** The agent stops after the last commit, because only the user runs the
benches. The reports in the repo before the first commit of this ticket are the
baseline.

- The kernel count of `train` `mamba2` in the `cuda` column of `kernels.md` does not
  rise.
- The forward of Mamba-2 changes its operations, so the `forward` `mamba2` count can
  change. The user judges that change.
- The counts of `mamba1` and of every `mamba3` row in the `cuda` column do not change.
- The time of `mamba2` stays within run noise or improves, as the user judges it.
- The peak memory has no measurement. The maintainer accepted a code read on ticket 04,
  and the notes above give the reading for this ticket.

**Out of scope:**

- The shared K1–K3 and BLUE backwards of ticket 04.
- The single-SSD pathway.
- `step`, `Minimal` and `Serial` of every family.

### Implementation state

**Commit:** one commit. It holds the fixes of the review. The new module is
`src/standard_ssd/`: `kernels.rs` (the forward K1–K5, `forward`, the extended K3, the K4
backward), `combined_backward.rs` (with `CombinedGrads`), `read_axis.rs` (the `prim`
helpers) and `mod.rs` (`chunk_tokens`, `backward_chunk_group`).

**Names:** `Mamba3SsdPath::chunk_tokens`, `Mamba3SsdPath::backward_chunk_group` and
`mamba3::helpers::prim` are gone, with no pass-through. Single-SSD changes only in its
imports, these calls and its docs.

**Tests:** `cargo test --lib` gives 390 passed, 0 failed and 4 ignored. This is the count
of `d304fccf`. No expected value or tolerance changed. The oracle test keeps its name and
calls the shared `combined_backward`, with the identity at the level of `v`.
`the_backward_walk_is_two_iterations` moved to `src/standard_ssd/tests.rs`. A build with
only `mamba2` and `optim` gives 86 passed, and it runs the oracle.

**Mutation check:** one sign flip for each term, selected at run time. All were reverted.

| Mutation (a sign flip of) | Failed tests |
|---|---|
| Each of the two terms of `d_x`, each of the two terms of `d_dt` | 6 each, `paths_agree*` |
| `d_a_decay`, `d_d`, `d_b`, `d_c` | 6 each, `paths_agree*` |
| `d_initial_state` | 8 |
| `d_origin` | 1, `packed_mamba2_streams_are_the_batch_of_their_sequences` |
| The ORANGE part of the test-only `d_da_local` | 1, the oracle test |
| None (control) | 0 |

**The review:** both reviews gave the same two findings, and the commit fixes them. The
shared code named its mask for double-SSD, and six clones were at the last read of their
tensors. The removal of those clones changes no operation.

**Judgement calls of the review, left open:**

- `k3_ssd_chunk_state` and `k3_ssd_chunk_state_extended` have the same body. The K5 mask
  expansion occurs twice. Ticket 04 is the place for both.
- `restarts: Option<(F<B, 2>, F<B, 4>)>` recurs as a positional pair, as it did before.

**A gap outside this ticket:** `cargo test --lib --no-default-features --features
mamba2,backend-flex` does not compile. The `muon_*` methods in `src/family/` are missing,
because the dev-dependency enables `optim` in burn-stack only. `./scripts/check.sh` runs
only `cargo check` for each family alone, so it does not see this.

### Bench result

The maintainer accepted the result.

The numbers come from one run of `./bench.sh` and one run of `./kernels.sh` (three
fusion runs) after `5d2b3125`, against the reports of `d304fccf`. Only `forward` and
`train` of Mamba-2 and of `siso-double-ssd` reach the changed code. `step` and the other
7 cases of each section (`mamba1` and the other Mamba-3 cases) show the noise of the run.

- **Kernels, `cuda`:** `train` `mamba2` falls from 555 to 438 (−21%). `forward` `mamba2`
  rises from 105 to 107. 0 of the 24 counts of `mamba1` and of the Mamba-3 rows changed.
- **Kernels, `cuda + fusion + autotune`:** `train` `mamba2` falls from 366 to 315.
  `forward` `mamba2` rises from 78 to 80. `train` `mamba3/siso-double-ssd` rises from 600
  to 604, and the two values do not overlap. It is the only Mamba-3 case that runs the
  changed backward. The six removed clones are the likely cause, but one run does not
  isolate them. `forward` of `mamba3/quaternion4d` (286–288) and `mamba3/rotor4d`
  (362–364) are now ranges, and each range holds the old value.
- **Time**, the change of the new time against the old time. The 7 cases show the
  geometric mean and the range:

  | | flex | cuda | cuda + fusion + autotune |
  |---|---|---|---|
  | `train` `mamba2` | −0.9% | −15.3% | −0.8% |
  | `train`, 7 cases | 0.0% (−4.0 to +3.4) | −0.3% (−20.4 to +6.8) | +7.5% (−4.3 to +20.7) |
  | `forward` `mamba2` | −3.2% | +7.1% | +18.6% |
  | `forward`, 7 cases | +3.9% (−0.7 to +8.2) | +3.8% (+1.3 to +5.1) | +12.2% (+2.8 to +17.5) |
  | `step` `mamba2` | −3.0% | +11.0% | +13.8% |
  | `step`, 7 cases | +1.7% (−2.7 to +6.4) | +5.8% (+2.0 to +10.4) | +4.3% (−10.6 to +14.1) |

- **Peak memory:** no measurement. Neither report holds it. The maintainer accepted this
  gate on the code read of the notes above.

**Open points:**

- `forward` of Mamba-2 is above the highest of the 7 cases on `cuda` and with fusion. The 2
  extra kernels are about 2% of its count. The `step` of Mamba-2 has no code change and
  rose by 11.0% on `cuda` in the same run. One run cannot separate this change from noise.
- The −15.3% of `train` `mamba2` on `cuda` is not a measured gain. `train` of
  `mamba3/siso` has no code change and moved by −20.4% in the same column. The kernel
  count is the reliable number.
- The 7 cases are slower in `forward` and `step` on both GPU columns.
