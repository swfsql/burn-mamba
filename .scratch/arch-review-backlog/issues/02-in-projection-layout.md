# 02: One in-projection layout

Status: resolved

Blocked by: None

From the architecture review of 2026-11-03. Line numbers are those of commit
`42ca3d0e`.

**Files:** `src/mamba3/mamba3.rs:501-577,1276-1294,1316-1386`,
`src/mamba3/double_ssd/double_ssd/mod.rs:138-181,678-733`,
`src/mamba3/single_ssd/single_ssd/mod.rs:180-225`.

**Problem:** The order of the channel groups is in code at 6 sites: 3 splits,
`split_positive`, `d_in_proj_tail` and `muon_projections`. It is in prose at 7 more.
`Δ, A, λ, μ, noise, a, b` all have width `u·nheads`, so a swap gives no shape error.
A zero-width group "would silently vanish" (`D:146-149`). `assert_plan_fits` checks
only width sums. A grep found no test that ties the Muon order to the split order.

**Direction:** One ordered description of the channel groups, derived from the
config: name, width, axis, optimizer, head or tail. The widths, the Muon plan and a
split into named streams read it.

**Tests:** Each group reaches its stream. The Muon names match the split.

**Cost:** The same tensor ops. `split_into` has a fixed arity, so optional groups
keep `narrow`.

## Comments

### Agent brief

**Category:** enhancement

**Summary:** Put the channel groups of the Mamba-3 in-projection into one table. The
widths, the Muon plan and the split read this table. This brief replaces the
**Direction** and the **Cost** above. The site counts above are older than ticket 01.

**Current behaviour:**

- Two places hold the order of the groups: `split_in_proj` with `split_positive`, and
  `muon_projections`. Seven places in the docs repeat the layout.
- Three places hold the presence condition of each optional group: its
  `*_channels_total` method, `d_in_proj_tail` and `muon_projections`.
- No test ties the Muon plan to the layout. The tests check membership, counts and
  the width sum. A swap of `rotation` and `kalman_noise` in `muon_projections` should
  pass all the tests. Muon then updates the noise channels, and the fallback
  optimizer updates the rotation channels.

**Desired behaviour:** One table holds the order, the width, the axis, the optimizer
and the head-or-tail place of each group. A new optional group costs one table row
and one `InProjStreams` field. The outputs, the final caches and the gradients of
every pathway and SSD path stay the same.

**Key interfaces:** `src/mamba3/in_proj_layout.rs` holds the table. Its items are
`pub(crate)`.

- **An entry** has a group key, a name, a width, the axis, the optimizer and the
  head-or-tail place. The key is an enum with one variant for each group. The width
  counts the channels of one micro-step, or of the token for a per-token group.
- **The table** lists the entries of the groups that the block projects, in layout
  order. Each entry has a width above zero. `Mamba3Config` and `Mamba3` hold the same
  scalars, so each one can build the table.
- **`d_in_proj` and `d_in_proj_tail`** sum the widths of the table.
- **`muon_projections`** makes one `SubProjection` for each micro-step of a group.
  Under `Mamba3Untied::InProjTail`, the tail entries go to `in_proj_tail.weight`.
- **`split_in_proj`** calls `split_with_sizes` once, with the widths of the table. It
  takes each part by its group key. `InProjStreams` keeps one field for each stream.

**Constraints:**

- The order of the groups does not change. Some tests edit a weight by position, for
  example `append_dead_sub_projections`.
- The presence conditions do not change:
  - `lambda_raw`: `tap_pattern.has_beta_tap()`
  - `mu_raw`: `tap_pattern.has_two_taps(u)`
  - `rotation`: `num_rotation_channels > 0`
  - `kalman_noise`: `gain.projects_noise()`
  - `tropical_a` and `tropical_b`: `tropical.is_on()`
- `d_in_proj`, `d_in_proj_tail` and `muon_projections` stay public.
- `documented_layout` in the split tests does not read the table. It stays the
  expected value.

**Deletions:** Delete the five `*_channels_total` methods, `split_positive` and
`split_trailing`. Only the split and the tests call them. A test that needs the width
of a group reads the table.

**Names:** Old configs, records and tensor data do not have to load under the new
code (user decision). So a rename needs no migration. This permits a rename, but it
does not request one.

- Each tensor keeps its descriptive name and its shape suffix (`CLAUDE.md`, Notation).
  The fields of `InProjStreams` do not change.
- Do not shorten a name. A new name must describe its value as well as the old name.
- One group has one name in the table, the Muon plan, the doc of `Mamba3::in_proj` and
  `documented_layout`. Use these names, in layout order:

  `z`, `x`, `b_raw`, `c_raw`, `dd_dt`, `dd_a_raw`, `lambda_raw`, `mu_raw`, `rotation`,
  `kalman_noise`, `tropical_a`, `tropical_b`

- Each of these names is in the code today. Most are the stem of the stream field.
  `rotation` and `kalman_noise` are the longer names of the Muon plan.

**Order of work:** Make two commits.

1. Give the groups the names above in `muon_projections`, `documented_layout` and the
   doc of `Mamba3::in_proj`. Add the Muon test.
2. Add the table and its readers. Make the deletions and update the docs.

**Benches:** The agent stops after commit 2, because only the user runs the benches.
The reports of commit `0c1efac8` are the reports before the change. The user runs
`./bench.sh` and `./kernels.sh` after commit 2.

- The single split stays when no launch count rises and the time stays within run
  noise, as the user judges it.
- If the split fails that condition, change only the body of the split. Separate the
  optional groups from the end with `narrow`. Split the fixed groups with `split_into`.
  These are the ops of the code before this ticket.

**Tests:** Expected values come from the definitions, not from the code
(`docs/agents/testing.md`).

- **The Muon test:** Add it beside `documented_layout` in
  `src/mamba3/plant_frame/tests.rs`, under `#[cfg(feature = "optim")]`. Expand
  `documented_layout` by micro-step. Compare it entry by entry with the
  sub-projections of the `in_proj` specs: the order, the name, the width and the Muon
  flag. `z`, `x`, `b_raw`, `c_raw` and `rotation` are Muon groups. Each other group
  uses the fallback optimizer.
- **The cases of the Muon test:** All optional groups on, each optional group off,
  `u = 1`, the tied tail and `Mamba3Untied::InProjTail`.
- **The mutation check:** In commit 1, swap `rotation` and `kalman_noise` in
  `muon_projections` as a throwaway edit. The Muon test must fail. Do not commit this
  swap.
- **The split tests and the `d_in_proj` tests** stay. Only their group names change.
- **The throwaway check:** Before the first code change, capture the outputs, final
  caches and gradients on `flex` with a fixed seed. Use the configs of the parity
  tests, both pathways, `forward` and `step`. After each commit, compare them bit by
  bit. Keep this check in `tmp/` with a `.discard` tag. Do not commit it.

**Docs in the same change:**

- Add **Channel group** to `GLOSSARY.md` through `/domain-modeling`. Proposed text:
  "One named part of the output of the in-projection. A per-micro-step group holds
  `u` sub-projections. A per-token group holds one."
- Add the File Map line of the new file.
- Keep the full layout only in the doc of `Mamba3::in_proj`. Each other copy links to
  it: the header of `src/mamba3/product/mod.rs`, `Mamba3Untied::InProjTail`,
  `project_in`, `d_in_proj`, `d_in_proj_tail` and `muon_projections`.
- Update each comment that names a deleted item. `docs/source-terms.md` names
  `Mamba3::lambda_channels_total`. The header of `src/mamba3/helpers.rs` names
  `split_trailing`.

**Acceptance criteria:**

- [x] Only the table lists the groups. `split_in_proj`, `d_in_proj`, `d_in_proj_tail`
  and `muon_projections` read it.
- [x] Only the table holds the presence condition of an optional group.
- [x] The deleted items are gone, and no doc names them.
- [x] The Muon test passes in each case, and the mutation check made it fail.
- [x] The split tests pass. `documented_layout` does not read the table.
- [x] The throwaway check passes after each commit.
- [x] `./scripts/check.sh` passes with no warnings.
- [x] `cargo run --example reset-majority -- --training --inference` runs.
- [x] This ticket records the bench result.

**Out of scope:**

- The layouts of Mamba-1 and Mamba-2.
- A new order of the groups.
- Any change to `../burn-stack`.
- The open points at the end of `01-plant-frame.md`.

### Implementation state

**Commits:** `149dc508` is commit 1 and `28c056af` is commit 2. Commit 2 also holds the
fixes of the review.

**Throwaway check:** it compared 3,313 entries against `b59457bd`. The entries are the
outputs, the final caches and the parameter gradients, and the widths and flags of the
Muon plan. They cover 21 configs, both pathways, `forward` over two calls, `step` and
the three SSD paths. All entries were bit-exact after commit 1 and after commit 2.

**Mutation check:** the swap of `rotation` and `kalman_noise` in `muon_projections`
failed the three new Muon tests. The other 387 lib tests passed, so no older test
caught this swap.

**Review:** the fixes are in commit 2. These findings did not cause a change:

- `noise_bsh` keeps its name, because the fields of `InProjStreams` do not change.
- `proj_btd` keeps its name, because each tensor keeps its name.

### Bench result

**Decision:** the single split stays. The condition "no launch count rises" does not
hold for two counts, and the user kept the split with the numbers below.

The numbers come from one run of `./bench.sh` and `./kernels.sh` after commit 2, against
the reports of `0c1efac8`.

- **Mamba-3 launches:** 40 of the 42 counts fall. Two counts rise, both in `train` with
  fusion and autotune: `mamba3/quaternion4d` from 743 to 749, and `mamba3/rotor4d` from
  872 to 875. Without fusion, these two cases fall by 5.
- **Mamba-1 and Mamba-2 launches (code unchanged):** 11 of the 12 counts stay. `mamba1`
  `train` with fusion and autotune falls from 4011 to 3755.
- **Time**, geometric mean of the change for the 7 Mamba-3 cases. The brackets give
  Mamba-1 and Mamba-2 (code unchanged):

  | | flex | cuda | cuda + fusion + autotune |
  |---|---|---|---|
  | `forward` | −2.1% (−3.5%) | +1.2% (−1.1%) | −3.1% (−5.2%) |
  | `train` | +1.1% (−2.4%) | −0.6% (−0.6%) | −2.9% (−3.8%) |
  | `step` | +1.7% (+0.5%) | −3.6% (+0.8%) | −1.8% (−3.6%) |

**Open points for a later ticket:**

- The cause of the two launch rises is not known. `kernels.sh` states that the tuner can
  change a `cuda-fusion` count between runs. No repeat run measured the variance of these
  two counts. These two cases are also in the open points of `01-plant-frame.md`.
- `step` on `flex` rises by 0.9% to 2.4% in each of the 7 Mamba-3 cases. The cause is
  not known. The split does fewer `narrow` ops than the code before this ticket.
