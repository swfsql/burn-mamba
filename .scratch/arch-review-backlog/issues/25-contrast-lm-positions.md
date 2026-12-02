# 25: The LM term of the contrast divides by the positions of the window

Status: resolved

Blocked by: None

The triage of burn-stack ticket 15 (`../burn-stack/.scratch/arch-review-backlog/issues/15-lm-loop.md`)
found this bug. Ticket 26 of this repo moves the examples to the new LM loop of that
ticket, and it must not change a value. So this fix lands first, as a ticket of its
own, and the identical-output gate of ticket 26 compares against the commit of this
ticket.

**Files:** `examples/tiny-stories/training.rs` (the `train_window` of the `LmModel`
impl of `Wrap`), `examples/tiny-stories/contrast.rs` (`loss`),
`examples/tiny-stories/contrast/tests.rs`.

## Agent brief

**Category:** bug

**Summary:** With `--contrast-lm`, the LM term of the contrast has half its intended
weight. The count of the positions of the window includes the axis of the
(id, case flag) pair.

**Current behavior:**

- The contrast loss (`contrast::loss`) takes `lm_positions`. Under `--contrast-lm`, it
  adds the next-character loss of the own continuations, divided by `lm_positions`.
  The doc of `ContrastConfig::lm` gives the intent: "Each of their characters weighs
  about as much as one character of the packed batch." So `lm_positions` is the count
  of the positions of the window: `batch_size · seq_len`.
- The training step of tiny-stories computes it as
  `batch.inputs.dims().iter().product()`. The inputs of a `TinyStoriesBatch` are
  `[batch_size, seq_len, 2]`, so the product is `2 · batch_size · seq_len`.
- The history: the contrast came first (`4d900085`, 2026-10-02), when the inputs were
  `[batch_size, seq_len]` and the product was correct. The case channel of burn-stack
  (`0e0b22d`, 2026-10-08) added the axis of the pair. Its burn-mamba commit
  (`bbe45908`) did not change this line. The product compiles for a tensor of any
  rank, so no error showed it.
- The test of `contrast::loss` gives `lm_positions` as a number. No test checks the
  count of the training step.
- `--contrast-lm` is off by default. So only a run with `--contrast-lm` gets the
  wrong weight.

**Desired behavior:**

- `lm_positions` is `batch_size · seq_len`: the product of the first two axes of the
  inputs, without the axis of the pair. For a batch of packed rows, it is
  `rows · width`.
- One small function of the contrast module computes it from the inputs of the
  window. The training step calls it. A test fails on the old count.
- A run with `--contrast-lm` trains with the intended weight. Every other run gives
  the same values as before.

**Key interfaces:**

- A function of the contrast module, for example
  `pub fn lm_positions(inputs: &Tensor<3, Int>) -> usize`. Its doc says that it
  counts the positions of the window, without the axis of the (id, case flag) pair.
- The call of `contrast::loss` in the training step of tiny-stories.
- The header of `contrast/tests.rs` lists what its tests assert. Add the new test to
  that list.

**Acceptance criteria:**

- [ ] A test in `contrast/tests.rs` gives the function the inputs of a batch of
      shape `[2, 5, 2]` and expects `10`. Run it before the fix of the call (for
      example, with the old product in the new function). It must fail with `20`.
      Record the run under `## Comments`.
- [ ] `cargo test --examples -j 1 -- --test-threads=1` passes.
- [ ] `./scripts/check.sh` passes.
- [ ] The gate runs of ticket 15 give the effect of the fix. These scripts are in the
      ticket directory `tmp/t15/` of this box, with the tiny configs and the base
      runs (`run-a`, `run-b`, built at `10392af0`). After the commit, run:

      ```bash
      tmp/t15/build.sh t25   # release build, some minutes: run it in the background
      tmp/t15/run.sh t25     # a few seconds for each example
      python3 tmp/t15/compare_runs.py examples/hnet-stories/tmp/t15/run-a examples/hnet-stories/tmp/t15/run-t25
      python3 tmp/t15/compare_runs.py examples/tiny-stories/tmp/t15/run-a examples/tiny-stories/tmp/t15/run-t25
      ```

      - hnet-stories gives `GATE PASS`: the fix does not touch the H-Net.
      - tiny-stories gives `GATE FAIL`. The expected result: the lines of
        `metrics.jsonl` up to the `train` line of training step 1 are equal, and the
        first different line is the `train` line of training step 2. The weight of
        the LM term first changes a value in the first update. If the first
        different line is another one, stop and report it.

      Copy the four outputs under `## Comments`. The runs `run-t25` are the base of
      the gate of ticket 26, so do not delete or move them.
- [ ] The commit message states that a run with `--contrast-lm` trains with a
      different weight from this commit on.

**Out of scope:**

- The version. The examples are not the public API of the crate.
- A count of the scored positions only (without the padding). The intent is "one
  character of the packed batch", and the packed rows are nearly full.
- Any other change of the contrast or of the training step. Ticket 26 moves the
  training step to the loop of burn-stack.
- burn-stack.

## Comments

### Implementation notes

BASE is `9888ad91`. `contrast::lm_positions` destructures the shape as
`[batch_size, seq_len, _pair]`, so an input of another rank does not compile. The doc
of `loss` links the function. The logs of the runs are in `tmp/t25/`.

### Mutation result

The red run had the old product `inputs.dims().iter().product()` in `lm_positions`.
Then `lm_positions_skip_the_axis_of_the_pair` failed:

```text
test contrast::tests::lm_positions_skip_the_axis_of_the_pair ... FAILED
assertion `left == right` failed
  left: 20
 right: 10
```

The fix replaces the product with `batch_size * seq_len`, and the test passes.

### Checks

`./scripts/check.sh` passes with exit 0 and no warnings. Its run of
`cargo test --examples -j 1 -- --test-threads=1` gives 15 passed and 1 ignored for
tiny-stories, with the new test. The lib tests give 324 passed and 3 ignored. The
change does not touch `src/`, so the coverage step ran with no base: 99.0% of the
lines of `src/`. After the fixes of the review, the tests of tiny-stories and the
prose lint of the three changed files pass again.

### Review

`/code-review` ran on `git diff 9888ad91`, with one Standards agent and then one Spec
agent. They found no hard violation, no missing requirement and no scope creep. The
Spec agent found that a run without `--contrast-lm` cannot change: the count goes
only into the LM term, under `config.lm`.

Fixed:

- The binding `batch` is `batch_size`, as in the doc of `TinyStoriesBatch` and in
  this ticket.
- One count had three names. The doc of `loss` and the comment of the training step
  say "the positions of the window", as the doc of `lm_positions` does.
- The doc of the test said "not 20", the count of the bug. It says that the axis of
  the pair does not count.
- `config.lm` can also come from a stored contrast config. So the commit message names
  a contrast config with `lm` on, beside `--contrast-lm`.

Not fixed:

- `inputs` has no shape suffix. No letter of the Notation table names the axis of the
  pair, and the name is that of `TinyStoriesBatch::inputs`.
- The function reads only the shape of a `TinyStoriesBatch` window, so it can be a
  method of that type (possible Feature Envy). This ticket asks for a function of the
  contrast module, and burn-stack is out of scope.

### Gate result

The binaries of `t25` are from commit `7f32b34c`, with a clean tree and no `[patch]`.
The runs `run-t25` are the base of the gate of ticket 26.

`tmp/t15/build.sh t25`:

```text
    Finished `release` profile [optimized] target(s) in 20.87s
BUILD DONE: t25 = v0.90.0-7f32b34c
```

`tmp/t15/run.sh t25`:

```text
tiny-stories/run-t25: exit 0, 2 s
hnet-stories/run-t25: exit 0, 2 s
RUNS DONE: t25
```

`python3 tmp/t15/compare_runs.py examples/hnet-stories/tmp/t15/run-a examples/hnet-stories/tmp/t15/run-t25`:

```text
metrics.jsonl: 41 vs 41 lines, 41 equal without ['elapsed', 'unix_time']
  largest relative difference: 0.000e+00 (None)
model.bpk: 37760 bytes, 52 parameter ids, 416 differing bytes, 0 of them outside the ids
other files: 9 of 9 identical
GATE PASS: examples/hnet-stories/tmp/t15/run-a vs examples/hnet-stories/tmp/t15/run-t25
```

`python3 tmp/t15/compare_runs.py examples/tiny-stories/tmp/t15/run-a examples/tiny-stories/tmp/t15/run-t25`:

```text
metrics.jsonl: 41 vs 41 lines, 3 equal without ['elapsed', 'unix_time']
  largest relative difference: 1.000e+00 (line 10 train step 7 acc: 0 vs 0.7692307692307693)
  first different line: 4: {'event': 'train', 'training_step': 2, 'epoch': 1, 'batch': 1, 'lr': 0.006, 'loss': 10.085064888000488, 'acc': 0.78125, 'window': 1}
                     vs: {'event': 'train', 'training_step': 2, 'epoch': 1, 'batch': 1, 'lr': 0.006, 'loss': 10.085050582885742, 'acc': 0.78125, 'window': 1}
model.bpk: 17924 bytes, 36 parameter ids, 6095 differing bytes, 5807 of them outside the ids
  differs: contrast.jsonl
  differs: sample-epoch-1-batch-2.txt
  differs: sample-epoch-1-batch-4.txt
  differs: sample-epoch-2-batch-1.txt
  differs: sample-epoch-2-batch-3.txt
  differs: sample-epoch-3-batch-1.txt
  differs: sample-epoch-3-batch-2.txt
other files: 4 of 11 identical
GATE FAIL: examples/tiny-stories/tmp/t15/run-a vs examples/tiny-stories/tmp/t15/run-t25
```

The result is the expected one. hnet-stories gives `GATE PASS`. In tiny-stories, lines
1 to 3 of `metrics.jsonl` are equal: the start, the validation at training step 0
and the `train` line of training step 1. The first different line is line 4, the
`train` line of training step 2.
