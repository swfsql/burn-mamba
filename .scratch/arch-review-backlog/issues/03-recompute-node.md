# 03: One recompute node

Status: resolved

Blocked by: `../burn-stack/.scratch/arch-review-backlog/issues/06-recompute-node.md`

From the architecture review of 2026-11-03. Line numbers are those of commit
`42ca3d0e`. Not compiled.

**Files:** `src/mamba2/ssd/serial_recalculated/backward.rs:29-351`,
`src/mamba3/{double,single}_ssd/ssd/serial_recalculated/backward.rs`,
`../burn-stack/src/utils/combined_grad.rs:24-76`.

**Problem:** The three `backward.rs` hold 1,040 lines and no math. Normalised, 180 of
190 double-SSD lines occur in single-SSD, and 139 in Mamba-2. One input costs about
20 mentions. The author keeps `prepare([...])`, `ops.parents`, `State` and the const
`N` in order by hand. `47c7dd10` (one Burn interface change) edited all three.

**Direction:** One generic node module owns the prepare step, both `OpsKind` arms,
the pair flatten and split, and the gradient consume and register. Each plant keeps
its inputs, constants, inner forward call and `combined_backward` call.
`combined_grad` folds into the module.

**Open:** Which crate owns the module. Only these three files call `combined_grad`,
but burn-stack ADR-0001 names it as plumbing. Split this ticket by repo at triage.

**Cost:** `Backward<B, const N>` needs `Send + Debug + Sized + 'static`. A zero-size
plant type fits. A closure does not, because it is not `Debug`. Static dispatch adds
no run cost. The `UnTracked` arm runs `float_cat` with no gradient to serve, and one
module can remove that copy.

ADR-0007 is not affected, because the node holds no math.

## Comments

### Triage notes

**Decisions of the maintainer:**

- burn-stack owns the node. burn-stack ADR-0001 names this plumbing, and Mamba-2 and
  Mamba-3 are two families. This ticket keeps the burn-mamba half. The burn-stack half
  is `../burn-stack/.scratch/arch-review-backlog/issues/06-recompute-node.md`.
- Each op declares named inputs. So the order of the parents exists in one place, and
  a missing gradient is a compile error.

**Checks against the code:**

- The line numbers above still hold. No commit changed the three files after
  `42ca3d0e`.
- The overlap reproduces approximately: 175 of 177 and 136 of 177 lines, with a
  normalisation close to that of the review.
- A throwaway probe compiled the generic node on Burn 0.22.1, and its tests passed. The
  node matched plain autodiff with all inputs tracked, each input tracked alone and no
  input tracked, under two checkpoint strategies. See `tmp/triage-03/probe/`.
- The **Cost** above is wrong on one point. One module cannot remove the `float_cat` of
  the `UnTracked` arm at no cost. `OpsPrep<UnTracked>::finish` consumes the prep and
  returns one tensor. burn-stack ADR-0003 runs untracked regions on the inner backend,
  so the arm is rare.
- `47c7dd10` also edited `src/mamba3/quat_scan/backward.rs`.

### Agent brief

**Category:** enhancement

**Summary:** Move the three SSD recompute backwards to the recompute node of burn-stack.
This brief replaces the **Direction**, the **Open** point and the **Cost** above.

**Current behaviour:**

- The `Autodiff<B, C>` impls of `Mamba2BackendExt`, `Mamba3DoubleSsdBackendExt` and
  `Mamba3SingleSsdBackendExt` hold 1,040 lines and no math.
- One differentiable input costs about 20 mentions.
- Each impl computes every `shape_*` and `flat_len_*` value by hand.
- 22 reshapes change a saved input to the shape that it has.
- `State` holds `restarts`, and on single-SSD the seeds, as `Option`.

**Desired behaviour:** Each impl is one call of `recompute_pair` and one `RecomputeOp`
impl at module level. The outputs, the final caches and the gradients of every pathway
and SSD path stay the same.

**Key interfaces:** `RecomputeOp`, `recompute_inputs!` and `recompute_pair` come from
the burn-stack ticket.

| Op | `N` | Named inputs | `Extra` |
|---|---|---|---|
| Mamba-2 | 8 | `x`, `dt_discretized`, `b`, `c`, `d`, `initial_state`, `a_decay`, `origin` | `keep_bn`, `resets` |
| Double-SSD | 6 | `v`, `da`, `b`, `c`, `initial_state`, `origin` | `read_stride`, `keep_bn`, `resets` |
| Single-SSD | 9 | `v`, `da`, `b`, `c`, `gamma`, `scale`, `initial_state`, `seed`, `origin` | `read_stride`, `siso_specialization`, `keep_bn`, `resets`, `seeded` |

The field names keep their shape suffixes.

**Constraints:**

- `keep_bn` goes in `Extra`, because it takes no gradient and is not a parent.
- `origin_bhpr` and `seed_bnhpr` stay parents. Their placeholders hold one element, so
  the node saves them at no real cost.
- The backward of an op passes `origin` to `combined_backward` only when `resets` is
  `true`. It passes `seed` only when `seeded` is `true`. Each returns `None` otherwise.
- The backward of an op wraps the saved inputs with `F::new` and does no reshape.
- The backward of an op takes its inputs by value, and it holds no extra clone. A clone
  that a caller holds raises the GPU peak.

**Acceptance criteria:**

- [x] The three modules do not name `prepare`, `OpsKind`, `Gradients` or `Checkpointer`.
- [x] `combined_grad` does not occur in this repo.
- [x] No `shape_*` or `flat_len_*` value remains in the three modules.
- [x] A new differentiable input costs one field, one use in `forward`, one use in
      `backward`, one gradient and one argument of the call.
- [x] `cargo test --lib -- --test-threads=1` passes with no change to an expected value
      or a tolerance. The form agreement tests and the packed-stream tests are the
      check on the wiring.
- [x] `cargo test --examples -j 1 -- --test-threads=1` and `./scripts/check.sh` pass.
- [x] `cargo check` and `cargo doc --all --no-deps` give no warnings.
- [x] Both `rev` values name a pushed burn-stack commit that holds the node, and the
      `[patch]` is a comment. `docs/agents/issue-tracker.md` gives the steps.
- [x] The module headers of the three files cite the new node.

**Benches:** The agent stops after the last commit, because only the user runs the
benches. The reports in the repo before the first commit of this ticket are the
baseline. The user runs `./bench.sh` and `./kernels.sh` after the last commit.

- No launch count rises in the `cuda` column of `kernels.md`.
- The time and the peak memory stay within run noise, as the user judges it. The
  families that the change does not touch show the noise of the run.

**Out of scope:**

- `src/mamba3/quat_scan/backward.rs`. It has one output.
- The removal of the `float_cat` of the `UnTracked` arm.
- The shared math of ticket 04.
- The trait deletions and the `#[extension_type]` trial of ticket 05.

### Implementation state

**Commit:** one commit. It holds the fixes of the review. `combined_grad` occurs only in
this ticket. The three modules hold 371 lines, and each module holds `N` once, in its
`RecomputeOp` impl.

**Pin:** both `rev` values name burn-stack `eba3d077`.

**Tests:** `cargo test --lib` gives 390 passed, 0 failed and 4 ignored. This is the same
set of tests as on `f5cb7f76`. No test file changed.

**Mutation check:** each mutation was reverted after its run.

| Mutation | Failed tests |
|---|---|
| Swap the `b` and `c` gradients of all three ops | 35, in each family |
| Drop the resets from the backward of all three ops | 5, packed-stream tests |
| Drop the resets from the single-SSD backward only | 3 |
| Drop the seeds from the single-SSD backward | 3 |

**One assert moved:** the old wrapper called `chunk_tokens`, which asserts that
`read_stride` divides `chunk_len`. The forward now reaches that condition through the
assert of `read_positions`, with a different message. Valid input is not affected.

### Bench result

The maintainer accepted the result.

The numbers come from one run of `./bench.sh` and one run of `./kernels.sh` (three
fusion runs) after `9c9b7cf9`, against the reports of `f5cb7f76`. Only `train` of
Mamba-2 and Mamba-3 reaches the node. These are 8 cases. The other 19 cases of each
column show the noise of the run.

- **Launches, `cuda`:** 0 of the 27 counts changed.
- **Launches, `cuda + fusion + autotune`:** 24 of the 27 counts are the same, and these
  include the 8 cases. Three cells are now ranges, because the report comes from 3 runs:
  `train` `mamba1` (3755–4011), `step` `mamba3/mimo-rank4` (66–67) and `step`
  `mamba3/quaternion4d` (171–172). The change does not reach them. Each range holds the
  old value.
- **Time**, the change of the new time against the old time:

  | | flex | cuda | cuda + fusion + autotune |
  |---|---|---|---|
  | 8 cases, geometric mean | −0.7% | −0.8% | −0.9% |
  | 8 cases, range | −4.7% to +4.2% | −4.5% to +4.4% | −10.6% to +9.5% |
  | 19 other cases, geometric mean | +1.0% | −0.6% | −2.5% |
  | 19 other cases, range | −6.6% to +6.0% | −4.5% to +3.0% | −15.4% to +13.1% |

- **Peak memory:** no measurement. Neither report holds it. The maintainer accepted this
  gate on a reading of the code. The node saves the same tensors as the old code, and
  also the one-element placeholders of a call with no resets or no seeds.

**Open point:** `train` of `mamba3/siso` on `cuda` rose by 4.4%, and the highest change
of the 19 other cells of that column is +3.0%. Its launch count did not change. One run
cannot separate this change from noise.
