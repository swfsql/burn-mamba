# 16: The `R` of the `reset` ladder is a symbol, not a Reset

Status: resolved

Blocked by: None

From the triage of ticket 14 (`14-horizontal-reset-term.md`). Ticket 14 renames the tap
patterns that use "reset" for a tap. The maintainer put the `reset` ladder of the
examples out of the scope of ticket 14, and asked for this doc-only ticket.

## Triage notes

**Decisions of the maintainer:**

- Do not rename the ladder, its examples or its symbol `R`.
- The README of the ladder states that `R` is a symbol of the input, not a **Reset**.

**Checks against the code** (at `40af69da`):

- In `../burn-stack/GLOSSARY.md`, a **Reset** is the mark on the first token of a
  segment. A packed call (`forward_packed`) receives this mark beside the input. The
  block then starts the segment from the start state.
- Each rung reads a stream that contains the symbol `R`. At each position, it reports
  what the other symbols did since the last `R`.
- Each rung is a Mamba-3 block. The block erases its state on `R` through its
  data-dependent `A` (`A(R) ≈ −20`). The hand-built solutions set this value, and
  training finds it.
- No rung makes a packed call. No file of the ladder names `forward_packed` or a
  segment.
- The section "The shared shape" of the ladder README calls `R` "a reset `R`". No
  sentence of the README tells it apart from a **Reset**.
- "reset" is on about 600 lines of the ladder. It is also in six example names of
  `Cargo.toml`, in a command of `CLAUDE.md` and in the folders of the runs.
- The `spinor-product` section says "packed two symbols per token". This is not a
  packed call.

## Agent brief

**Category:** enhancement

**Summary:** The README of the `reset` ladder states that its `R` is a symbol of the
input, not a **Reset** of a packed call.

**Current behaviour:**

- The ladder README calls `R` "a reset". It does not say that the block gets no
  **Reset** mark. A reader who knows the glossaries can think that a rung makes a packed
  call.

**Desired behaviour:**

- Where the ladder README first introduces `R`, in the section "The shared shape", it
  states these three facts:
  1. `R` is a symbol of the input stream, as the other symbols are.
  2. No rung makes a packed call, so the block gets no **Reset** mark.
  3. The block erases its state on `R` by itself, through its data-dependent `A`.
- The new text uses the term **Reset** as the burn-stack glossary defines it. It has no
  link to a path outside this repo.
- The new text has at most three sentences.

**Constraints:**

- Change only the ladder README. Do not change another file.
- Do not rename an example, a symbol, a constant or a folder.
- Do not change the other text of the README.

**Acceptance criteria:**

- [ ] The section "The shared shape" of `examples/reset/README.md` states the three
      facts of **Desired behaviour**, in at most three sentences.
- [ ] `git diff --stat` shows only `examples/reset/README.md`.
- [ ] `./scripts/check.sh` passes. Its prose check covers the README.

**Benches:** none. No code changes.

**Out of scope:**

- A rename of the ladder, of its six examples, of its symbol `R` or of the constant
  `RESET`.
- The words "packed two symbols per token" in the `spinor-product` section.
- The tap patterns that use "reset": ticket 14.
- The docs and the code of burn-stack.

## Comments

### Implementation state

A new paragraph of three sentences comes after the first paragraph of "The shared shape".
That first paragraph introduces `R`. Each sentence states one fact of **Desired behaviour**,
in the same order.

**All the acceptance criteria hold.**

1. The section "The shared shape" of `examples/reset/README.md` states the three facts in
   three sentences.
2. `git diff --stat` shows only `examples/reset/README.md`. The commit also holds this
   ticket file.
3. `./scripts/check.sh` passes. The README has 15 hard STE violations, the same as on
   `origin/main`. The new paragraph has none. No Rust file includes the README.

**Review findings that did not change the text:**

- "through its data-dependent `A`" stays. A trained block can also erase through a large
  `Δ`, but the brief gives this phrase, and the rotor note of the README uses it.
- "**Reset** mark" stays. The brief gives this phrase.
- "makes a packed call (`forward_packed`)" stays. "packed call" is a term of `GLOSSARY.md`.
- The README calls `R` "a reset" in other sections. **Constraints** keeps that text.
