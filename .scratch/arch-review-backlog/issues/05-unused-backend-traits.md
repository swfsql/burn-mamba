# 05: Delete the backend traits with no bound site

Status: resolved

Blocked by: None

From the architecture review of 2026-11-03. Line numbers are those of commit
`42ca3d0e`.

**Files:** `src/mamba3/mod.rs:94-114`, `src/mamba2/ssd/serial_recalculated/serial_recalculated.rs:396`,
`src/mamba3/double_ssd/ssd/serial_recalculated/serial_recalculated.rs:155`,
`src/mamba3/single_ssd/ssd/serial_recalculated/serial_recalculated.rs:200`,
`src/mamba3/quat_scan/quat_scan.rs:224`.

**Problem:** 9 traits sit at this seam, but only 2 adapters are real: the default
body and `Autodiff`. Every plain impl is empty. Five public traits have no bound site
in `src`, `examples`, `benches` or burn-stack: 4 `…AutodiffBackendExt`, and
`Mamba3BackendExt`.

**Direction:** Delete the five traits. If nothing else calls
`decl_autodiff_backend_ext!`, delete it from burn-stack too. Before that, ask the
user whether a project outside these two repos names it.

**Also worth trying:** `#[extension_type]` for the optional inputs. Today they pass
as a placeholder plus a `bool` (`Restarts::op_inputs`, `seed_bnhpr` with `seeded`).

No memory or speed cost. The burn-stack half of the backend list is in
`../burn-stack/.scratch/arch-review-backlog/issues/01-backend-list.md`.

## Comments

### Triage notes

**Decisions of the maintainer:**

- No project outside burn-mamba and burn-stack names the five traits or
  `decl_autodiff_backend_ext!`. Delete all of them.
- The `#[extension_type]` experiment stays in this ticket. The agent tries it after the
  deletion, and it reverts the experiment if it fails. The brief defines a failure.
- A new burn-stack ticket deletes the macro:
  `../burn-stack/.scratch/arch-review-backlog/issues/07-autodiff-marker-macro.md`. This
  ticket blocks it.

**Checks against the code** (at `c7ad24c5`, after tickets 01–04 and 10):

- The claim holds. The five traits have no methods. Their names occur only at their
  definitions, at their macro calls, in the empty blanket impl of `Mamba3BackendExt` for
  `Autodiff<B, C>` and in the prelude re-exports. No code in `src`, `examples`, `benches`
  or burn-stack bounds on them.
- The types of this crate have no backend parameter (the header of `src/lib.rs`). So no
  caller can bound a block on a marker. The doc of `decl_autodiff_backend_ext!` gives
  that bound as the reason for the markers.
- After this ticket, no code in either repo calls `decl_autodiff_backend_ext!`. The test
  of the recompute node in burn-stack calls only `impl_backend_ext_for_burn_backends!`.
- No code does this deletion already. `.out-of-scope/` does not exist.
- The recompute node takes a fixed set of tracked inputs (`RecomputeOp<B, N>`).
  `origin_bhpr` and `seed_bnhpr` are tracked inputs, because they get gradients. So an
  `Autodiff` impl can still need a placeholder for a missing input.
- Tests reach both arms of each optional input through `SerialRecalculated`, with
  gradients. `packed_mamba2_streams_are_the_batch_of_their_sequences` and
  `packed_mamba3_streams_are_the_batch_of_their_sequences` give restarts, and single-SSD
  seeds in packed mode. The `ssd_path` tests give neither.
- `./scripts/check.sh` compiles only flex. It does not compile the `Cube` arm of
  `#[backend_extension]` or the `Fusion` impls.

**Corrections to the text above:**

- Tickets 04 and 10 moved the line numbers of **Files**. The brief names items, not
  lines.
- `Mamba3QuatScanBackendExt` is one of the four extension traits that stay. It has no
  marker trait and no optional input.
- "No memory or speed cost" holds for the deletion. If the experiment stays, a plain
  backend fills no placeholder on the `None` path. That can lower the launch counts a
  little.

### Agent brief

**Category:** enhancement

**Summary:** Delete the five marker traits that no code bounds on (Part 1). Then try
`#[extension_type]` for the optional inputs of the three SSD ops (Part 2). Keep Part 2
only if the conditions below hold.

**Current behaviour:**

- Four extension traits send each custom backward to `Autodiff<B>`:
  `Mamba2BackendExt`, `Mamba3DoubleSsdBackendExt`, `Mamba3SingleSsdBackendExt` and
  `Mamba3QuatScanBackendExt`. A plain backend uses the default body.
- Five more public traits have no methods, and no code bounds on them:
  - `Mamba2AutodiffBackendExt`, `Mamba3DoubleSsdAutodiffBackendExt`,
    `Mamba3SingleSsdAutodiffBackendExt` and `Mamba3AutodiffBackendExt`. Each one comes
    from a call of burn-stack's `decl_autodiff_backend_ext!`.
  - `Mamba3BackendExt`. It has a call of `impl_backend_ext_for_burn_backends!`, and an
    empty blanket impl for `Autodiff<B, C>` in the module `mamba3::backwards`.
  - The preludes re-export all five.
- The three SSD ops (`ssd_serial_recalculated`, `double_ssd_serial_recalculated` and
  `single_ssd_serial_recalculated`) take each optional input as tensors plus a `bool`:
  - The restarts of a packed row: `keep_bn`, `origin_bhpr` and `resets`.
    `Restarts::op_inputs` makes them. All three ops take them.
  - The boundary seeds: `seed_bnhpr` and `seeded`. Only the single-SSD op takes them.
  - When the input is `None`, each tensor is a placeholder with each dimension 1. The
    op does not read it.

**Desired behaviour, Part 1 (the deletion, required):**

- The five traits are gone, with their macro calls, the blanket impl, the module
  `mamba3::backwards` and their re-exports.
- The four extension traits and their `Autodiff` impls do not change.
- No doc names a deleted trait. A doc that calls a marker the "backend capability
  required to run Mamba-3" goes too.
- No code in this repo calls `decl_autodiff_backend_ext!`. This ticket does not change
  burn-stack, and it does not move the burn-stack pin.

**Desired behaviour, Part 2 (the experiment):**

- Each of the three ops takes each optional input as one value. Its type derives Burn's
  `ExtensionType`, and the argument has `#[extension_type]`. An example is an enum with
  a `None` variant and a variant that holds `keep_bn` and `origin_bhpr`. The agent
  selects the type and its name. The three ops use the same restarts type.
- The `bool` of each optional input leaves the op signature. The callers of the ops do
  not make placeholders.
- A placeholder can stay inside an `Autodiff` impl, because the recompute node needs a
  fixed set of tracked inputs. A placeholder at any other place counts as a failure.
- Not checked: Burn documents structs and enums of primitives, and empty variants. No
  one checked an `#[extension_type]` enum with the `Autodiff` and `Cube` arms of
  `#[backend_extension]`.

**Keep Part 2 only if all of these conditions hold:**

1. `cargo check` and `cargo check --features backend-cuda,fusion` give no warnings. The
   second build compiles the `Cube` arm and the `Fusion` impls. It does not need a GPU.
   Run it in the background, because it compiles the CUDA backend.
2. All tests pass, with no change to an expected value or a tolerance.
3. It needs no change in burn-stack or in Burn.
4. Each of the three ops has fewer parameters than before.

If a condition fails, revert all of Part 2. Write the failed condition in the ticket,
with the short form of the compiler error if there is one. Both outcomes meet this
brief.

**Constraints:**

- Part 1 and Part 2 are separate commits. Part 1 comes first, so a revert of Part 2 does
  not touch Part 1.
- Part 2 keeps each tensor of a `Some` input on the same path as before: the same
  primitives reach the forward and the recompute node.

**Acceptance criteria:**

- [x] `rg 'AutodiffBackendExt|Mamba3BackendExt|decl_autodiff_backend_ext'` over `src`,
      `examples`, `benches`, `docs`, `info` and the Markdown files at the repo root
      finds nothing.
- [x] Part 2 stays and meets the four conditions, or Part 2 is reverted and the ticket
      states the failed condition.
- [x] `cargo test --lib -- --test-threads=1` passes, with no change to an expected value
      or a tolerance.
- [x] `./scripts/check.sh` passes.
- [x] `cargo check --features backend-cuda,fusion` gives no warnings, after the last
      commit.
- [x] The docs of the changed items describe the code as it is, for example the doc of
      `Restarts::op_inputs`. The File Map is current.

**Benches:** Part 1 changes no code path, so it needs no bench. If Part 2 is reverted,
the ticket needs no bench. If Part 2 stays, the agent stops after the last commit,
because only the user runs the benches. After the runs, compare the reports with
`scripts/compare_reports.py <the commit before this ticket> --changed '*/mamba[23]*'`.

- No launch count rises in the `cuda` column of `kernels.md`.
- The time stays within run noise, as the user judges it. Only the `mamba1` rows show
  the noise of the run.

**Out of scope:**

- The four extension traits, their `Autodiff` impls and the recompute node.
- `impl_backend_ext_for_burn_backends!` and the backend lists. Burn-stack ticket 01 has
  them.
- burn-stack and the pin. Burn-stack ticket 07 deletes `decl_autodiff_backend_ext!`.
- `Mamba3QuatScanBackendExt`: it has no optional input.
- New tests. The packed-row tests and the `ssd_path` tests reach both arms of each
  optional input.

### Implementation state

**Commits:** two. The base is `8302ec8c`.

1. `7d563a87`: Part 1, the deletion.
2. The next commit: Part 2. It holds the fixes of the review.

**Part 1:** the five marker traits are gone, with their macro calls, the blanket impl,
the module `mamba3::backwards` and their re-exports. The doc "Backend capability required
to run Mamba-3" went with `Mamba3BackendExt`. No code in this repo calls
`decl_autodiff_backend_ext!`.

**Part 2 stays. All four conditions hold.**

1. `cargo check` and `cargo check --features backend-cuda,fusion` give no warnings. The
   second build compiles the `Cube` arm of `#[backend_extension]` with the two enums.
2. `cargo test --lib` gives 390 passed, 0 failed and 4 ignored. This is the count of the
   base. No test file changed.
3. Burn-stack and Burn did not change. The pin did not move.
4. The parameters: Mamba-2 has 8 (10 before), double-SSD has 7 (9 before) and single-SSD
   has 11 (14 before).

**Where the code is:**

- `src/packing.rs`: `OpRestarts<B>` is `None` or `Some { keep_bn, origin_bhpr }`.
  `Restarts::op_inputs` makes an `OpRestarts<Dispatch>`. The three ops take it.
- `src/mamba3/single_ssd/ssd/serial_recalculated/serial_recalculated.rs`: `OpSeeds<B>` is
  `None` or `Some { seed_bnhpr }`.
- Each enum has `into_option` (the `Option` that the scan takes), `from_recompute` and an
  `into_recompute` on `Autodiff<B, C>`. A doc gives the reason for the enums: Burn has no
  `ExtensionType` for `Option`, and the orphan rule stops this crate from adding one.

**Placeholders:** only the `into_recompute` of the two enums makes one, through
`packing::placeholder`. Both take only `Autodiff<B, C>` tensors, so only the three
`Autodiff` impls can make a placeholder. The callers of the ops and the default bodies make
none. The `Extra` of each recompute node holds `keep_bn: Option<_>` in place of a tensor and
a `bool`. So the `Autodiff` impl makes no placeholder for `keep_bn`.

The tensors that a call with no resets makes for its optional inputs:

| Device | Mamba-2, double-SSD | Single-SSD |
|---|---|---|
| Plain, before | 2 | 3 |
| Plain, now | 0 | 0 |
| Autodiff, before | 2 | 3 |
| Autodiff, now | 1 | 2 |

**Review findings that did not change the code:**

- `OpRestarts` keeps the word of `Restarts`. The burn-stack glossary has "_Avoid_: restart"
  for the mark of a reset. A rename of `Restarts` is outside this ticket.
- `Restarts::op_inputs` keeps its name. Its value holds two inputs of the op.
- `placeholder` stays in `src/packing.rs`. It replaces only the inputs of a packed call.
- No prelude holds `OpRestarts` or `OpSeeds`. Their paths are
  `burn_mamba::packing::OpRestarts` and
  `burn_mamba::mamba3::single_ssd::ssd::serial_recalculated::OpSeeds`.

**Benches:** the maintainer did not run them. The change is unlikely to cost speed: a
missing input makes fewer tensors than before, and a `Some` input takes the same path.
