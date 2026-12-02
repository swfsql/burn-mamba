# 09: Sweep: the tickets

Status: resolved

Blocked by: 01, 02, 03, 04, 05, 06, 07, 08, `.scratch/ste-lint-misses/` 01 and 02 (the linter)

Spec: `../spec.md`. Follow its method, its text that does not change and its
kept findings.

**Context:** ticket 01 extends the prose step of `scripts/check.sh` to
`.scratch/`. Tickets 02–08 sweep the rest of burn-mamba and write their
records under `## Comments` here. This ticket goes last, so it also reads those
records.

**What to build:** the prose of the tickets and the specs follows the
`asd-ste100` skill.

- Scope: all of `.scratch/`, resolved tickets and the tickets of this sweep
  included, 55 files before this sweep.
- At the start: 46 hard findings and 109 advisory findings. The tickets of
  this sweep add their own findings, if any.
- `## Comments` and `## Answer` are records. A history phrase there stays only
  as a "Ticket record" (spec, "Kept findings").
- Keep the state of each checkbox, each `Status:` line and each `Blocked by:`
  line. The title of a ticket is a heading.

**References:**

- The spec sections "The method of a batch", "Text that does not change" and
  "Kept findings".
- The terms: `GLOSSARY.md`, `../burn-stack/GLOSSARY.md`, ADR-0008 for a
  quoted source word, and `docs/source-terms.md` before a source word.
- `docs/agents/issue-tracker.md`: the shape of a ticket.
- Prior art: `../burn-stack/.scratch/glossary-followups/issues/02-prose-sweep.md`.

- [x] `## Comments` gives the count of hard findings before and after.
- [x] The linter finds zero hard findings in the scope, except the kept
      findings that `## Comments` lists.
- [x] `## Comments` lists the false positives of the whole sweep in one place,
      with the tickets of 02–08 as the source.
- [x] `./scripts/check.sh` passes. Run it in the background.

## Comments

A line number of an old phrase is its line at `67bbe13a`. A line number of a
new phrase is its line in this change. A path of a ticket is relative to
`.scratch/`.

### The counts

The linter runs with `--enable history --parts docs,comments,messages` on the
67 tracked `.md` files of the scope. The scope has no `.rs` file, so it has no
message string.

| Findings | Before | After |
|---|---|---|
| Hard | 48 | 0 |
| Advisory | 171 | 149 |

The ticket gives 55 files, 46 hard findings and 109 advisory findings at
`9a8958ec`. A probe lints these 55 files at `9a8958ec` on the installed
linter. It finds 46 hard and 112 advisory findings. So the changes of the
linter after the count of the ticket add 3 advisory findings.

After `9a8958ec`, the scope gets 12 new files: the spec, the 9 tickets of this
sweep and the 2 tickets of `.scratch/ste-lint-misses/`. These files add 2 hard
findings and 58 advisory findings. The record of the pin move in arch-review
ticket 19 adds 1 advisory finding.

The advisory findings that stay are of these kinds:

- the AI marker line that the skills write, and its variants (51 lines).
- in the records of tickets 02–08, a quote of old text or of a match of the
  linter,
- a passive that tells a state, for example `is shared` for the K5 pass
  (arch-review ticket 04),
- a passive whose actor the record does not name, for example the revert of
  each mutation of a mutation check,
- the false positives of
  [The false positives of the linter](#the-false-positives-of-the-linter).

### The kept findings

No hard finding stays. The first commit of this ticket (`ace414bb`) keeps two
false positives. The user then selects a rewrite of both.

| Location | Rule | Match | New words |
|---|---|---|---|
| `arch-review-backlog/issues/01-plant-frame.md:178` | `synonym-rotation` | `launches` and `starts` (`:64`) | "`step` kernels", "kernel count" and "kernel counts" |
| `arch-review-backlog/issues/10-one-standard-ssd-scan.md:216` | `synonym-rotation` | `Launches` and `starts` (`:24`) | "Kernels", "kernel count" and "extra kernels" |

The reasons:

- In each file, `launches` is a noun: the kernel launches that `./kernels.sh`
  counts. `starts` tells the first line of a part of the plant frame, or the
  first family of the standard SSD scan. So the linter misreads the pair.
- In `kernels.md`, each cell is the number of GPU kernels of one iteration of
  a case. So "kernel count" keeps the meaning, as "kernels" does in ticket 03.
- Each file gives the new words to each use of the noun.

Ticket 08 keeps the same misread in `README.md:272`.

### The false positives of the linter

The tickets of this sweep give these misreads of the linter. Each item names
its source ticket. Where a ticket rewrites the text, its record gives the old
text.

Hard findings:

1. Synonym rotation of the verb `start` and the noun `launch`:
   - ticket 02: `src/mamba3/double_ssd/ssd/serial.rs:263`, which ticket 03
     rewrites,
   - ticket 03: `src/mamba3/positive/scan.rs:247` and `:256`, rewritten,
   - ticket 07: `examples/tiny-stories/inference.rs:30` (kept) and
     `examples/tiny-stories/README.md:90` (rewritten),
   - ticket 08: `README.md:272` (kept),
   - this ticket: arch-review tickets 01 and 10, rewritten (see
     [The kept findings](#the-kept-findings)).
2. A section banner or a shape map joins the next sentence:
   - ticket 02: the banners of `src/mamba3/double_ssd/double_ssd/mod.rs:409`
     and `:549`, and the shape map of `src/mamba3/single_ssd/ssd/diag.rs:88`
     (all three kept),
   - ticket 05: a probe with the banner of Step 3 of `src/mamba2/mamba2.rs`.
3. A phrasal verb across a code span. The linter reads the span as a gap of
   spaces. Ticket 03: `src/mamba3/positive/tests.rs:840` and
   `src/mamba3/rotation/mod.rs:490`, rewritten.
4. A phrasal verb with a noun as its verb: `run into`, where `run` is a noun.
   Ticket 06: `examples/reset/majority/tests.rs:278` (kept).
5. The strict cap on a JSON template. Ticket 07:
   `examples/common/context.rs:547` (kept).
6. A sentence ends at the period of an abbreviation or of an author initial:
   - ticket 04: `Prop.` in `src/mamba3/mamba3.rs:51`. That paragraph stays at
     the cap of 6 sentences, so only a probe file of ticket 04 gives a
     finding.
   - ticket 08: five reference items of the `info/` notes (kept).
7. Synonym rotation of two different actions. Ticket 08, both kept:
   - `erases` and `removes` in `info/mamba-3/architecture-deltas.md:101`,
   - `stop` and `terminates` in `info/mamba-3/trapezoid-as-integration.md:343`.
8. The history rule reads a quote of one of its banned phrases. The spec
   ("Further Notes") names `CLAUDE.md:65` at `9a8958ec`. Ticket 08 gives that
   rule other words.

Advisory findings:

- An adjective or a noun after `is` or `are` reads as a passive:
  - ticket 05: `run-time state` (`src/family/block.rs:42`) and
    `is batched matrix multiplications` (`src/mamba2/mamba2.rs:631`),
  - ticket 07: `a gap is elapsed time` (`examples/tally/README.md:198`,
    `examples/tally/drift/dataset.rs:15`),
  - this ticket: `are run-time state`
    (`arch-review-backlog/issues/18-pathway-option.md:41`), `is run-time`
    (`arch-review-backlog/issues/23-one-cache-stack.md:164`), `are tracked
    inputs` (`arch-review-backlog/issues/05-unused-backend-traits.md:59`) and
    `is Feed-forward` (`third-party-terms/issues/03-source-terms-doc.md:113`).
- A passive across a code span. Ticket 04: the span `u` between `is` and
  `staggered` (`src/mamba3/mamba3.rs:879`).
- A technical phrasal verb across two sentences. Ticket 06:
  `examples/reset/rotor/tests.rs:21`.
- `has` before a number reads as a compound tense. This ticket: `has seven` in
  `arch-review-backlog/issues/22-ssd-path-struct.md:226` and in the record of
  ticket 06.

The misses of the linter are in "For the linter" of tickets 06, 07 and 08.

### Choices of the sweep

- **History phrases in records.** A record of a fix gives the old state and
  the current state. For example, container-tests ticket 02 says that the
  module header "said that each setting changes one value. The fixed header
  does not say it."
- **A quote of a banned phrase.** In place of the quote, the text names the
  commit that holds the phrase:
  - arch-review ticket 23: the old verb of the `expect` message is in this
    ticket at `bf81d7cd`,
  - the spec: the example of a past passive is the comment of the zero-pad
    columns of `src/mamba2/mamba2.rs:955` at `9a8958ec`.
- **A quote of current code.** Arch-review ticket 13 quoted the comment of
  three `summ.py` files, and the comment has a semicolon. The record gives the
  line of the comment and its word "restarts".
- **The minor version.** Arch-review tickets 13, 14 and 15 say that the first
  commit that breaks the public API "bumps the minor version of the crate".
  These are the words of `CLAUDE.md`.
- **One verb for one action.** Each file uses one of `delete` and `remove`:
  - arch-review ticket 01 and container-tests ticket 04 take `delete`, the
    verb of most of their uses,
  - arch-review ticket 20 takes `delete`, the word of the coverage report for
    a changed line,
  - arch-review ticket 24 takes `remove`, the verb of its other two uses,
  - third-party-terms ticket 04 takes `delete`, the verb of its instruction in
    the body,
  - in arch-review ticket 02, the optional groups of the in-projection
    "separate" from the end. That sentence names a split, not a deletion.
- **Motion verbs.** The phrasal verbs of motion become `decreases`, `returns`
  or `bumps`. The last item of glossary ticket 01 says "The work found no new
  term and no new decision".
- **Lists.** Twelve long sentences become lists. Examples are the uses of
  "Step", "Slot" and "Row" in glossary ticket 04, and the summary of
  arch-review ticket 11.
- **Paragraphs.** Six long paragraphs split by topic. In arch-review ticket 19,
  the proposed glossary text becomes a block quote. In third-party-terms
  ticket 04, the answer to question 1 gets its own paragraph.
- **Active voice.** A passive with a clear actor becomes active. Examples are
  "This work amends ADR-0007", "This ticket blocks ticket 07", "The change
  deletes …" and "`## Comments` lists …".
- No term of the two glossaries changes.

The git history of this ticket gives each old phrase of this section.

### The copies

- The sentence on the minor version under **Desired behaviour** has one copy
  in each of arch-review tickets 13, 14 and 15. All three copies get the same
  words. Ticket 13 also has a shorter sentence on the minor version in its
  decisions. It gets the same verb, with this ticket as the actor.
- No changed paragraph has a copy in burn-stack. A search of
  `../burn-stack/.scratch/` finds none of the changed phrases.

### Docs that disagree with the code

The sweep finds no doc that disagrees with the code. It checks these facts of
the changed paragraphs:

- Line 27 of the three `summ.py` files holds the comment that arch-review
  ticket 13 names.
- `SSM/modules/mamba2.py:281` calls `squeeze(1)` on the input of `step`. So
  Mamba-2 deletes the axis there, as third-party-terms ticket 04 says.
- `src/mamba2/mamba2.rs:955` at `9a8958ec` holds a passive in the past tense.

### The review

The two agents of `/mattpocock-skills:code-review` read `git diff 67bbe13a`,
one after the other. Their reports are `tmp/ste-sweep-09/review-standards.md`
and `tmp/ste-sweep-09/review-spec.md`. This change holds the fixes of their
findings:

- The record of the code spans had a phrasal verb.
- Arch-review ticket 13 makes this ticket the actor of the version bump. Its
  record of the `summ.py` comment keeps the second half of the comment: the
  script sums the span of each segment.
- Three ragged wraps join, in arch-review ticket 01, container-tests ticket 05
  and glossary ticket 04.
- Arch-review ticket 20 says `deleted lines`, the words of the coverage
  report.
- Arch-review ticket 22 gives a commit hint in place of its quote of a
  phrasal verb, as ticket 23 does.
- The record states the cause of the 3 advisory findings as a change of the
  linter. It gives the probe of `Prop.` and the quote of `CLAUDE.md:65` among
  the false positives.

These findings stay:

- `delete` names the change of an axis in arch-review ticket 01 and in
  third-party-terms ticket 04. Each file uses one verb for the act of taking
  a part away, so the linter finding is not a false positive.
- In third-party-terms ticket 04, answers 2 and 3 stay in the paragraphs of
  their questions. These paragraphs have no finding.
- The code spans of tickets 02–08 (see
  [The decisions of the user](#the-decisions-of-the-user)).

### The decisions of the user

1. The records of tickets 02–08 cite old phrases and linter matches in code
   spans. A probe lints these tickets with each code span as plain text. Apart
   from the two rules of length, it finds 24 more hard findings. The user
   keeps these code spans, because the spec permits a quote in backticks
   ("Quoted word"). Burn-stack ticket 05 makes the other choice.
2. At `ace414bb`, the two findings of arch-review tickets 01 and 10 stay as
   false positives, as in tickets 07 and 08. The user then selects a rewrite
   of both, so that the scope has zero hard findings.

### For the linter

Three suggestions. Each one agrees with STE.

1. Suggestion 1 of ticket 07 also clears the findings of arch-review tickets
   01 and 10 at `ace414bb`. It counts a rotation only when both words are
   verbs.
2. In `has seven tests`, the verb `has` is a simple present. A suggestion: do
   not read `has` or `had` before a number as a compound tense.
3. Suggestion 2 of ticket 05 also clears `is run-time` and `is Feed-forward`:
   do not read a word in a hyphenated compound as a participle.

### The check

`./scripts/check.sh` passes on the final tree (exit 0). The log has no warning
and no failed test.

### Work files

`tmp/ste-sweep-09/` holds these files:

- the file list of the scope, and the lint reports before and after,
- the lint, show and width scripts,
- the probe of `9a8958ec` and the probe of the code spans,
- the review briefs and the review reports,
- the log of `./scripts/check.sh` and the commit message.
