# 17: The README copy of the `--valid-batches` help

Status: resolved

Blocked by: ../burn-stack/.scratch/arch-review-backlog/issues/03-session-flow.md

From the triage of burn-stack ticket 03
(`../burn-stack/.scratch/arch-review-backlog/issues/03-session-flow.md`). That ticket
corrects the doc of `Cadence::valid_batches` and two texts of the `HELP` text of
burn-stack. `examples/README.md` has a copy of `HELP`, so the copy needs the same
two changes. Each ticket changes one repo, so this change has its own ticket.

## Agent Brief

**Category:** enhancement
**Summary:** Make the CLI help block of the examples README equal to the `HELP` text
of the pinned burn-stack.

**Current behavior:**
The examples README has a "CLI Help Message" block. It is a copy of `HELP`, the
`--help` text of the shared flags in `burn_stack::examples::cli`. In that copy:

- the flag line says `--valid-batches <N>     The batches that a periodic validation reads`,
- the `BEHAVIOR OVERVIEW` list does not say that a full validation reads the whole
  split.

**Desired behavior:**
The burn-stack pin is at a pushed commit that has ticket 03. The "CLI Help Message"
block of the README is equal to the `HELP` text at that pin.

**Key interfaces:**

- The burn-stack pin: the two `rev` values in `Cargo.toml`, one in
  `[dependencies]` and one in `[dev-dependencies]`. The "Changes in both repos"
  section of `docs/agents/issue-tracker.md` gives the steps of a pin move.
- The `--help` output of an example prints `HELP` with no change, for example
  `cargo run --example reset-majority -- --help`.

**Acceptance criteria:**

- [ ] Both `rev` values name the same pushed burn-stack commit, and that commit has
      ticket 03. The `[patch]` is commented out. `cargo check` passes, and
      `Cargo.lock` agrees with the pin.
- [ ] If the new pin is a new minor version of burn-stack, the minor version of this
      crate increases (see the "Commits" rule of `CLAUDE.md`).
- [ ] The "CLI Help Message" block is equal to the `--help` output, line for line.
      If other lines of the block also differ, they change too.
- [ ] The block has the flag line
      `--valid-batches <N>     The batches that a validation reads (not a full validation)`.
- [ ] The `BEHAVIOR OVERVIEW` list of the block has the sentence "Some examples
      also run a full validation at each epoch end, which reads the whole split."
- [ ] `./scripts/check.sh` passes.

**Out of scope:**

- A change to `HELP`. burn-stack owns that text.
- A change to the validations of the examples. With `--valid-batches N`, the final
  validation of reset and tally stays capped. The "The decision on `valid_batches`"
  section of burn-stack ticket 03 gives the reason.

## Comments

### Implementation notes

BASE is `0e77b81`.

- Both `rev` values name burn-stack `2f1fc06`, the commit of ticket 03. It is on
  `origin/main`. The `[patch]` stays commented out. `cargo check` changed only the
  `source` line of `burn-stack` in `Cargo.lock`.
- The version of burn-stack is 0.46.0 at the old pin `2f0065d` and at `2f1fc06`. So
  the version of this crate stays 0.90.0.
- Two lines of the "CLI Help Message" block change: the `--valid-batches` sentence
  of `BEHAVIOR OVERVIEW`, and the flag line. A diff with `HELP` at `2f1fc06` found
  no other line that differs.
- No other text of this repo calls `--valid-batches` the cap of a periodic
  validation only. The text "0: no periodic validation" is the flag line of
  `--valid-every`.
- The ticket has no test seam, so `tdd` did not run. The diff with the `--help`
  output is the check of the block.
- The pin also brings two burn-stack commits that change code:
  - `390f01e`: six block contracts add noise to each float parameter before they
    run a block or a stack. The block contracts of
    `src/family/tests/block_contract.rs` pass with this noise.
  - `9286932`: `LatentNetwork` enters the inner marker level through one method of
    `ClassCursors`. The method is `pub(crate)`, so the public API stays the same.
    Each call of `LatentNetwork::forward` runs this method. The lib test
    `padding::tests::padded_mamba3_network_closes_each_row_at_its_own_end` calls it,
    and it passes. The hnet-stories example also runs this code, but it has no test.

### Test results

- `cargo run --example reset-majority -- --help`: the output and the block differ
  only at the end. The output has one more empty line, because `HELP` ends with a
  newline and `println!` adds one.
- `./scripts/check.sh` passes, with no warning. The lib tests: 324 passed, 0 failed,
  3 ignored. The tests of the examples: 56 passed, 0 failed, 2 ignored.
- The coverage of the check: lines 6965 of 7032 (99.0%), branches 181 of 194
  (93.3%), conditions 84 of 97 (86.6%).

### Review

`/mattpocock-skills:code-review` ran on `git diff 0e77b81`, with one Standards agent
and then one Spec agent. The Spec agent found each acceptance criterion met.

Fixed:

- `tmp/t17/` had no tag. `tmp/t17.discard` is the tag.
- These notes named only one of the burn-stack commits that change code. They name
  `9286932` too.

Not changed:

- The acceptance boxes stay `[ ]`, as in tickets 11-16, 20 and 21.
- The coverage has no base report. The ticket has no coverage gate.
- The block is a copy of `HELP` that a person updates. A test that compares the block
  with `HELP` can find a stale copy at a pin move. This ticket does not ask for that
  test, so the test needs its own ticket.
