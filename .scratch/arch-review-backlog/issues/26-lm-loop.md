# 26: The LM examples implement `LmExample` on their settings

Status: resolved

Blocked by: `../burn-stack/.scratch/arch-review-backlog/issues/15-lm-loop.md`, `25-contrast-lm-positions.md`

This ticket is the burn-mamba half of burn-stack ticket 15. That ticket was split by
repo at its triage. Its **Triage notes** give the checks against the code and the
decisions of the maintainer, with the rejected options.

**Files:** `examples/tiny-stories/` (`training.rs`, `main.rs`, `contrast.rs`,
`inference.rs`, `context.rs`, `cli.rs`, and the tests of `contrast/`, `inference/`
and `context/`), `examples/hnet-stories/` (`training.rs`, `main.rs`, `inference.rs`),
`Cargo.toml`, `Cargo.lock`.

## Agent brief

**Category:** enhancement

**Summary:** tiny-stories and hnet-stories move to the new LM loop of burn-stack.
Each example implements `LmExample` on its settings type, which is renamed from `Run`
to `Settings`. The loop gives the training step, the epoch loop and Burn's traits.

**Context:** The order of the tickets:

1. `25-contrast-lm-positions.md` (this repo): the LM term of the contrast divides by
   `batch_size · seq_len`. Its gate runs `run-t25` are the base of the gate of this
   ticket.
2. burn-stack ticket 15: `LmExample`, `LmWindow`, the pair `LmModel<E>` (with Burn's
   `TrainStep` and `InferenceStep`) and `train_epochs`. The trait `LmModel` of today
   goes, and `epoch_train` and `epoch_valid` become private. Its commits are pushed,
   at burn-stack version 0.47.0 (or the next minor version, if another ticket took
   it).
3. This ticket. Each burn-mamba commit builds against the pin, so this ticket starts
   after the push of ticket 15.

**Current behavior:**

- Each example has a `Wrap(net, Run)` that implements the trait `LmModel` of
  burn-stack. Each impl repeats the training step: the VRAM cleanup and check, the
  `prof` timers, the backward, the optimizer update, `save_model` and `cache_detach`.
- Each example counts its training windows in a process static `TRAIN_WINDOWS`.
  hnet-stories also prints its chunk ratios (`--chunk-log`) from that count.
- `Run` holds the settings of the network and of the run. It also holds
  `max_vram_mib` and `vram_cleanup_every`, which only the training step reads.
- hnet-stories adds its ratio loss to the loss of the backward, and gives each stage
  its own learning rate (`ModuleLrScheduler` with one `ParamGroup` for each stage).
- tiny-stories runs the contrast after the backward, through the global `FEED`. It
  calls `Feed::end_training_step(readouts)` after `prof::window_end`. The count of
  the LM positions is the function of ticket 25.
- tiny-stories implements Burn's `TrainStep` and `InferenceStep` on `Wrap`. Nothing
  calls them.
- The `train()` of each example repeats the same epoch loop. It opens the session
  and the frontier, and runs the initial validation. Each epoch ends with the save
  and the full validation, and the loop stops at the budget.

**Desired behavior:**

- Each run of each example gives the same values as at the commit of ticket 25. The
  gate of the acceptance criteria checks this exactly.
- `Run` is renamed `Settings` in both examples: the type, each use, the tests and
  the docs. In the docs, a *run* is the windows of one story (`run_len`,
  `--run-len`). The struct used the word in another sense.
- `Settings` has no VRAM fields. `train()` gives the VRAM cap and its cleanup period
  of `TrainingStepFlags` to `train_epochs`.
- Each example implements `LmExample` on its `Settings`:
  - **tiny-stories**: `Network = MambaVocabNet`, `Caches = Vec<MambaCache>`.
    `forward_window` is the forward of today (packed rows, or the class cursor),
    with no extra loss. `extra_pass` is the contrast: when the feed runs, it gives
    the contrast loss, with the `positions` of the loop as the LM positions.
    `end_training_step` ends the training step of the feed. `generate` calls the
    sampler of the example.
  - **hnet-stories**: `Network = MambaHNetVocabNet`,
    `Caches = HNetCaches<MambaBlock, MambaBlock>`. `forward_window` is the forward
    of today, with the ratio loss as its extra loss. It prints the chunk ratios when
    `window` is `Some(w)`, `chunk_log > 0` and `w % chunk_log == 0`. So a
    validation never prints them. `learning_rates` gives the groups of today.
    `generate` calls the sampler of the example.
- `Feed::end_training_step` takes no argument. The feed keeps the readouts of the
  last contrast pass until that call.
- The `train()` of each example keeps its setup (the model, the Muon plan, the
  optimizer, the pack layout, the dataloaders, the contrast feed). Then it calls
  `train_epochs` with `LmModel { net, example: settings }`.

**Key interfaces:**

- **The pin**: both `rev` values of burn-stack in `Cargo.toml` are the pushed commit
  of burn-stack ticket 15. The `[patch]` is a comment.
- `LmExample`, `LmWindow`, `LmModel<E>` and `train_epochs` of
  `burn_stack::examples::tiny_stories::lm`, as burn-stack ticket 15 gives them.
- `Settings` of each example, and `Settings::new` of hnet-stories.
- `Feed` of the contrast: its readouts, `end_training_step`.

**Move or removal:**

These move to burn-stack, where ticket 15 gives them:

- the training step, the window count, and the VRAM cleanup and check,
- the detach of the carried caches, and the save,
- the epoch loop, and the impls of Burn's traits,
- the count of the LM positions: the loop gives `positions`. The check that the old way and the new way agree is the
gate of the acceptance criteria, against the base runs `run-t25` of ticket 25.

These items go:

- `Wrap` and its impls in both examples. This includes `TrainStep` and
  `InferenceStep` of tiny-stories, and the header sentence that names them.
- Both `TRAIN_WINDOWS` statics.
- `max_vram_mib` and `vram_cleanup_every` of `Settings`.
- The function of ticket 25 that counts the LM positions, and its test. The test 4 of
  burn-stack ticket 15 checks the positions that the loop gives.

**Names that stay:**

| Name | What it is |
|---|---|
| `Wrap` of `examples/mnist-class/` and `examples/tally/shared/` | The wrappers of other examples. No change. |
| `InferenceStep` impls of mnist-class and tally | No change. |
| `LmModel` | The pair of burn-stack (`LmModel { net, example }`). The examples use it. |
| `forward_lm` | It can stay as a method of `Settings`, or its body can move into `forward_window`. |
| `run_len`, `--run-len`, the *run* of the docs | The windows of one story. No change. |

**References:**

- burn-stack ticket 15: its **Agent Brief** gives the trait, the order of the
  training step and the epoch loop.
- The module headers of `lm.rs` of burn-stack (after ticket 15), and of
  `examples/tiny-stories/contrast.rs` (the feed, the readouts, the ramp of λ).
- The tests to keep green: `examples/tiny-stories/inference/tests.rs` and
  `context/tests.rs`, which build a `Run` today, and `contrast/tests.rs`.
- The seam: "Example data and hand-set solutions" of `docs/agents/testing.md`. This
  ticket adds no test. The model-free tests of the loop are in burn-stack.
- The gate scripts in the ticket directory `tmp/t15/` of this box: `build.sh LABEL`,
  `run.sh LABEL` and `compare_runs.py`. Their headers give what each one does. The
  tiny configs are in `examples/{tiny-stories,hnet-stories}/tmp/t15/cfg/`.
- `GLOSSARY.md` of burn-stack: **Extra loss** and **Extra pass**.

**Burn autodiff rules** (`../burn-stack/docs/burn/autodiff-semantics.md`):

- §1 rule 7 and §11 trap 11: the contrast pass has a forward of its own. It does not
  read the caches of the window, so its backward reaches no consumed step. Keep it
  so.
- §1 rule 8 and §10 "Evaluation during training": the loop runs the validation and
  the samples on `net.valid()`. The `generate` of each example takes that network.

**Constraints:**

- Do not change a value, an expected value or a tolerance.
- The `Cargo.toml` version goes to 0.91.0 in the first commit that breaks the public
  API. The pin move to a new minor version of burn-stack is such a break. The commit
  message states the break.
- Use "The burn-stack pin" of the issue-tracker config for the `[patch]` and the
  `rev` values.
- Do not change burn-stack. If its loop needs a change, stop and report it.
- The prose check of `scripts/check.sh` compares the hard violations of each changed
  file with `origin/main`. Split each moved sentence that is over the cap.

**Acceptance criteria:**

- [ ] The gate passes for both examples. Run it at the last commit of this ticket,
      with no `[patch]`:

      ```bash
      tmp/t15/build.sh t26   # release build, some minutes: run it in the background
      tmp/t15/run.sh t26     # a few seconds for each example
      python3 tmp/t15/compare_runs.py examples/tiny-stories/tmp/t15/run-t25 examples/tiny-stories/tmp/t15/run-t26
      python3 tmp/t15/compare_runs.py examples/hnet-stories/tmp/t15/run-t25 examples/hnet-stories/tmp/t15/run-t26
      ```

      Each compare prints `GATE PASS` (exact match, no tolerance): equal
      `metrics.jsonl` lines without the clock fields, no differing byte of
      `model.bpk` outside the parameter ids, and equal samples, `contrast.jsonl`,
      `progress.json` and configs. Copy both outputs into a **Gate result** under
      `## Comments`. If a gate fails, find the first different line and the op that
      changed. Do not change the gate.
- [ ] The runs of the gate cover the moved code. In `run-t26`, tiny-stories prints 6
      `prof` lines in `stdout.log`, and its `contrast.jsonl` has 30 lines (one for
      each training step). hnet-stories prints 6 `prof` lines and 6 `chunks:` lines.
      These are the counts of the base runs.
- [ ] This command finds nothing:
      `rg -n -w 'Wrap|TRAIN_WINDOWS|detach_caches|valid_window|optimizer_update|train_window|max_vram_mib|vram_cleanup_every' examples/tiny-stories examples/hnet-stories --glob '!**/tmp/**'`
- [ ] This command finds nothing:
      `rg -n 'struct Run\b|\bRun::|: &?Run\b|\bRun \{|impl TrainStep|impl InferenceStep' examples/tiny-stories examples/hnet-stories --glob '!**/tmp/**'`
- [ ] The docs of both examples describe the code of this ticket:
      - The header of each `training.rs` names `LmExample` on `Settings` and the
        `train_epochs` of burn-stack. It names no `Wrap`.
      - The contrast is an extra pass. The header of `contrast.rs` and its module
        line in `main.rs` do not say "auxiliary loss". The burn-stack glossary
        avoids that word.
      - The ratio loss of the H-Net is its extra loss.
- [ ] Both `rev` values of burn-stack in `Cargo.toml` are the pushed commit of
      burn-stack ticket 15, and the `[patch]` is a comment.
- [ ] `Cargo.toml` has version 0.91.0.
- [ ] `cargo test --examples -j 1 -- --test-threads=1` passes. It lists the test of
      ticket 25 no more, and no other test is gone.
- [ ] `cargo test --lib -- --test-threads=1` passes, with the same counts as BASE.
- [ ] `./scripts/check.sh` passes.

BASE is the commit of ticket 25. It builds against the old pin.

**Benches:** no gate. The library does not change.

**Out of scope:**

- burn-stack, and the loop of the other examples (mnist, reset, tally).
- A change of the contrast, of the H-Net recipe or of a flag.
- A test of the loop. burn-stack ticket 15 has them.
- burn-deltanet.

## Comments

### Implementation notes

BASE is `1ad0fba5`. Its code is the code of ticket 25 (`7f32b34c`), because the commits
after it change only the tickets. The pin is burn-stack `3d1ab029`, the pushed commit
of burn-stack ticket 15 (version 0.47.0).

- `Feed::pass` runs the contrast pass of the current training step and keeps its
  readouts. `Feed::end_training_step` takes them. The `extra_pass` of tiny-stories is
  one call of `Feed::pass` through `contrast::FEED`.
- `forward_lm` stays a method of `Settings` in both examples. It takes the network
  as its first argument.
- In both examples, a binding or an argument of type `Settings` is `settings`, not
  `run`. The test helper `eager_run` of `inference/tests.rs` is `eager_settings`.
- The README of hnet-stories says that the ratio loss is an extra loss, and that
  `--chunk-log` counts the training windows, as its help says.

The work files are in `tmp/t26/`.

### Checks

`./scripts/check.sh` passes with exit 0 and no warnings. Its log is
`tmp/t26/check.log`.

- The lib tests give 324 passed and 3 ignored, as at BASE. The change does not touch
  `src/`, so the coverage step ran with no base: 99.0% of the lines of `src/`.
- `cargo test --examples -j 1 -- --test-threads=1` gives 14 passed and 1 ignored for
  tiny-stories (15 and 1 at BASE). The only test that is gone is
  `lm_positions_skip_the_axis_of_the_pair`. A compare of the test names of BASE with
  the tests of the run shows no other change.
- Both commands of the criteria with `rg` find nothing.
- A gate run on the working tree before the review, with the label `t26-wip`, gave
  GATE PASS for both examples. The counts of its runs are those of the base runs:
  - tiny-stories: 6 `prof` lines in `stdout.log`, and 30 lines in `contrast.jsonl`,
  - hnet-stories: 6 `prof` lines and 6 `chunks:` lines.

### Review

`/mattpocock-skills:code-review` ran on `git diff 1ad0fba5`, with one Standards agent,
then one Spec agent. Their reports are `tmp/t26/review-standards.md` and
`tmp/t26/review-spec.md`. They found no hard violation, no missing requirement and no
wrong implementation. The Spec agent compared the order of the ops of a training step,
old against new, and found the same order.

Fixed:

- The header of the tiny-stories `training.rs` links the module `lm` for the section
  on runs, not "that module".
- The contrast is "the extra pass of a training step" in the header of `contrast.rs`
  and in its module line of `main.rs`, as in the glossary.
- The doc of the hnet-stories `forward_window` says that the forward of a training
  window prints the chunk ratios.

Kept:

- `Settings` reaches the global `contrast::FEED` in `extra_pass` and in
  `end_training_step` (possible Message Chains). The old `Wrap` did the same, and the
  ticket keeps the global.
- `Feed::runs` and `Feed::weight` stay public. Only `Feed` calls them now. A change of
  their visibility is not a part of this ticket.
- The two `train()` functions share their setup (possible Duplicated Code). The ticket
  keeps the setup in each example.
- `forward_window` of tiny-stories calls `forward_lm` (possible Middle Man). The
  ticket lets `forward_lm` stay as a method of `Settings`.
- The Spec agent listed these parts outside **Files** or **Key interfaces**. Each one
  serves a requirement of the ticket:
  - the README of hnet-stories,
  - the new public `Feed::pass`,
  - "shared with `hnet-stories`" in the header of the tiny-stories `training.rs`,
  - the wrapped signatures of `hnet-stories/inference.rs`.

### Gate result

The binaries of `t26` are from commit `a1b4f039`, the last code commit of this ticket,
with a clean tree and no `[patch]`. The pin is burn-stack `3d1ab029`. The log is
`tmp/t26/gate-t26.log`.

`tmp/t15/build.sh t26`:

```text
    Finished `release` profile [optimized] target(s) in 55.37s
BUILD DONE: t26 = v0.91.0-a1b4f039
```

`tmp/t15/run.sh t26`:

```text
tiny-stories/run-t26: exit 0, 4 s
hnet-stories/run-t26: exit 0, 3 s
RUNS DONE: t26
```

`python3 tmp/t15/compare_runs.py examples/tiny-stories/tmp/t15/run-t25 examples/tiny-stories/tmp/t15/run-t26`:

```text
metrics.jsonl: 41 vs 41 lines, 41 equal without ['elapsed', 'unix_time']
  largest relative difference: 0.000e+00 (None)
model.bpk: 17924 bytes, 36 parameter ids, 287 differing bytes, 0 of them outside the ids
other files: 11 of 11 identical
GATE PASS: examples/tiny-stories/tmp/t15/run-t25 vs examples/tiny-stories/tmp/t15/run-t26
```

`python3 tmp/t15/compare_runs.py examples/hnet-stories/tmp/t15/run-t25 examples/hnet-stories/tmp/t15/run-t26`:

```text
metrics.jsonl: 41 vs 41 lines, 41 equal without ['elapsed', 'unix_time']
  largest relative difference: 0.000e+00 (None)
model.bpk: 37760 bytes, 52 parameter ids, 413 differing bytes, 0 of them outside the ids
other files: 9 of 9 identical
GATE PASS: examples/hnet-stories/tmp/t15/run-t25 vs examples/hnet-stories/tmp/t15/run-t26
```

The runs of `run-t26` have the counts of the base runs:

- tiny-stories: 6 `prof` lines in `stdout.log`, and 30 lines in `contrast.jsonl`,
- hnet-stories: 6 `prof` lines and 6 `chunks:` lines.
