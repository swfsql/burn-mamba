# 01: The depth bias of the β gate in `mnist-class`

Status: resolved

Priority: low

Blocked by: `../burn-stack/.scratch/mgr-init-bias-depth/issues/01-layer-count-of-depth-init-bias.md`

**What to build:** An A/B on the `mnist-class` example: the β gate starts at
`init_bias = 0.0`, or at the depth bias of `MultiGateResidualConfig::depth_init_bias`.
The example takes the depth bias only if the A/B shows no loss. The burn-stack pin
moves to the commits of the blocker. A wrong comment in the `tiny-stories` example
gets a fix.

## Comments

### Triage notes

**Decisions of the maintainer:**

- The blocker changes `depth_init_bias` to the `−1` form of the derivation of the
  source, with the signature `depth_init_bias(n_mixing_layers: usize) -> f64`. Its
  triage notes give the reasons.
- A pin move to burn-stack 0.50.0 is acceptable. It bumps the minor version of
  this crate.
- The A/B follows the protocol of the brief: 2 arms, 3 seeds, 2000 mini-batches for
  each run, after a timing run of 100 mini-batches.
- The adoption rule of the brief decides whether the example takes the depth bias.
- Scripts read the logs and aggregate the values that the A/B needs. The agent
  does not read a whole log. The scripts of `examples/hnet-stories/tmp/1m-a/` are a
  model.
- The comment of `tiny-stories` gets a fix. Its value stays `0.0`, because the
  parameters of that example are work in progress.

**Facts that the triage found:**

- `mnist-class` has one real layer applied as 4 virtual layers, `n_stream = 4`,
  `per_virtual_layer: false`, no `mlp` and `init_bias: 0.0`. So each gate starts at
  `σ(0) = 0.5`.
- In this stack, virtual passes 1 to 3 append streams. Only pass 4 lerps, so
  `L = 4 − (4 − 1) = 1`. Only pass 4 uses `b_beta`.
- `depth_init_bias(1)` is `−1.2812786143199872` in the `−1` form. The gate then
  starts at `β₀ = σ(−3)·√21 ≈ 0.217`. `L = 1` is 21 times shallower than the
  reference of the source, so this value is a long extrapolation of the `1/√L` law.
- The comment of `tiny-stories` says that the streams "need no carry bias", because
  the accumulation phase makes them distinct. That mixes two mechanisms. The
  accumulation phase breaks the symmetry of the streams. The carry bias keeps the
  sum of the increments of the layers `O(1)` at the start of training.

### Agent brief

**Category:** enhancement

**Summary:** An A/B of `init_bias` 0.0 against `depth_init_bias(1)` on
`mnist-class`. The example takes the depth bias only if the adoption rule holds. The
burn-stack pin moves to 0.50.0, and the comment of `tiny-stories` gets a fix.

**Context:** This ticket is the second of two. The burn-stack ticket
`../burn-stack/.scratch/mgr-init-bias-depth/issues/01-layer-count-of-depth-init-bias.md`
comes first. It delivers `MultiGateResidualConfig::depth_init_bias(n_mixing_layers:
usize) -> f64`, which returns `−ln( √(L/21)·(e³+1) − 1 )`, in burn-stack 0.50.0.

**Current behavior:**

- `Cargo.toml` pins burn-stack 0.49.0 (`8c07cc3`). The version of this crate is
  0.92.0.
- `mnist-class` starts each β gate at `init_bias: 0.0`. Its README says that the
  954-parameter model reaches ~90% validation accuracy after 4 epochs at batch 16.
- No example calls `depth_init_bias`.
- The `ResidualsConfig::MultiGate` comment of the `tiny-stories` model gives the
  wrong reason for `init_bias: 0.0` (see the triage notes).

**Desired behavior:**

1. **The pin.** Follow "The burn-stack pin" of `docs/agents/issue-tracker.md`. Both
   `rev` values point to a pushed burn-stack commit that holds the blocker. The
   version of this crate goes to 0.93.0 in the first commit that moves the pin.
2. **The workspace.** Put the scripts, the build info, the run directories and the
   aggregated table in `tmp/mgr-init-bias-depth/`. Its tag file
   `tmp/mgr-init-bias-depth.discard` says: discard when both tickets of
   `mgr-init-bias-depth` are resolved, because the commit message holds the results.
3. **The build.** Build `mnist-class` in release mode with
   `--features default,backend-cuda`. Each run directory holds the build info
   (`build.txt`): the commit, the burn-stack rev and the diff. `build.sh` and
   `stamp.sh` of `examples/hnet-stories/tmp/1m-a/` are a model.
4. **The timing run.** Run arm A at seed 1 with `--max-batches 100`. Ignore the
   first ~5 mini-batches, because CubeCL compiles its kernels then. From the time
   of each mini-batch, estimate the 6 runs of step 5 with their validations. If the
   estimate is more than about 1 hour, stop and ask the user.
5. **The A/B.** Run 2 arms × seeds 1, 2 and 3 × `--max-batches 2000`. Use the same
   seeds in both arms.
   - Arm A: the config as it is (`init_bias: 0.0`).
   - Arm B: `--model-config` with a copy of the model config that arm A saved in
     its artifacts directory. The copy sets `init_bias` to `-1.2812786143199872`.
     `diff` shows that the copy changes only `init_bias`.
   - Each run has a fresh artifacts directory (`-a`).
   - The last validation of each run reads the full test set (10 000 images).
     Check that `--valid-every` and `--valid-batches` give that.
   - Run one GPU job at a time, in the background. Wait with a `Monitor` or a
     waiter script, on `pgrep -x` or on a PID, never on `pgrep -f`. Do not wait in
     the foreground.
6. **The table.** A script reads the `metrics.jsonl` of each run and prints one
   table. For each run: the seed, the mini-batches, the time per mini-batch, and
   the loss and accuracy of the last validation. For each arm: the mean, the
   minimum and the maximum of the loss and of the accuracy. `summ.py` and `agg.py`
   of `examples/hnet-stories/tmp/1m-a/` are a model. They print bits per
   character, so change them for cross-entropy and accuracy.
7. **The adoption rule.** The example takes the depth bias when
   `mean_acc(B) ≥ mean_acc(A) − (max_acc(A) − min_acc(A))`.
   - **It holds:** `model.rs` sets `init_bias` from
     `MultiGateResidualConfig::depth_init_bias(L)`. `L` comes from the constants of
     the stack (`N_VIRTUAL_LAYERS` and the stream count), and a comment says that
     `L` counts the joins that lerp. Then do one 4-epoch run with the default
     training config, if step 4 estimates it at less than 1 hour. If not, ask the
     user. If that run does not reach the "~90%" of the README, stop and report to
     the user before the commit.
   - **It does not hold:** the example keeps `0.0`. Its comment names
     `depth_init_bias` as the function that gives the carry bias of the source,
     and says that `L = 1` for this stack.
8. **The `tiny-stories` comment.** The new comment says that `0.0` starts each gate
   at `σ(0) = 0.5`, and that the accumulation phase makes the streams distinct. It
   also says that a carry bias is a separate choice, and that `depth_init_bias`
   gives the one of the source. The value stays `0.0`.
9. **The results.** The commit message and `## Comments` of this ticket hold:
   - the table of step 6,
   - the result of the rule of step 7,
   - the 4-epoch result, if step 7 ran it.

   The README and the code comments hold no measured value, except the "~90%" that
   is there now.

**Constraints:**

- Read a log or a `metrics.jsonl` only through a script, `tail -n` or `rg`. Never
  print a whole log. Rules 3 to 5 of `examples/hnet-stories/tmp/1m-a/ORIENTATION.md`
  give the reasons.
- The A/B changes no code. Arm B takes its value through `--model-config`.
- The A/B is a training run, not a test. `docs/agents/testing.md` of burn-stack
  ("Outside the seams") puts a claim about training quality on a run of an example.

**Acceptance criteria:**

- [ ] `Cargo.toml`: both burn-stack `rev` values point to a pushed commit of
      burn-stack 0.50.x that holds the blocker. The `[patch]` is a comment. The
      version of this crate is 0.93.0 from the first commit that moves the pin.
- [ ] `tmp/mgr-init-bias-depth/` holds the scripts, the build info of each run
      and the table. Its tag file exists.
- [ ] The table has 6 runs: 2000 mini-batches each, each with a last validation
      on the full test set.
- [ ] The example follows the rule of step 7. `## Comments` gives the table, the
      result of the rule, and the 4-epoch result or the answer of the user.
- [ ] `rg -n 'need no carry bias' examples` finds nothing.
- [ ] `cargo check`, `cargo test --examples -j 1 -- --test-threads=1` and
      `cargo doc --all --no-deps` give no warning and no failure.
- [ ] `./scripts/check.sh` passes.
- [ ] The comments of both models and the README of `mnist-class` describe the
      code as it is.

**Benches:** none. No tensor op changes.

**Out of scope:**

- The value of `init_bias` in `tiny-stories`, and each other example.
- `depth_init_bias` itself: the blocker changes it.
- A CLI flag for `init_bias`.
- The softmax form of the β gate.
- An A/B longer than 2000 mini-batches for each run.

**References:**

- `examples/mnist-class/model.rs` (the stack and its comments) and its README.
- `AppArgs` of burn-stack (`src/examples/cli.rs`): `--max-batches`, `--seed`,
  `--model-config`, `--artifacts-path`, `--valid-every`, `--valid-batches`.
- `Budget` of burn-stack (`src/examples/training.rs`): after the last mini-batch of
  its budget, the run does one more validation.
- `metrics.jsonl`: each training step and each validation appends one JSON line to
  it, in the artifacts directory.
- `examples/hnet-stories/tmp/1m-a/`: `summ.py`, `agg.py`, `build.sh`, `stamp.sh`,
  and rules 3 to 5 of `ORIENTATION.md`.
- "The burn-stack pin" of `docs/agents/issue-tracker.md`.
- The module header of `multi_gate` in burn-stack, after the blocker: the
  derivation of the depth bias and the count of `L`.

### Implementation notes

- **The pin:** commit `895fcdd5` moves both `rev` values to burn-stack `24c66f8`
  (0.50.0), and the version of this crate to 0.93.0.
- **The workspace:** `tmp/mgr-init-bias-depth/` holds the scripts, the build info,
  the run directories (`runs/<name>/`) and the table. The paths below are relative
  to the repo.
- **The build:** `tmp/mgr-init-bias-depth/build.sh` builds `mnist-class` in release
  mode with `--features default,backend-cuda`. That build also holds flex, so
  `tmp/mgr-init-bias-depth/run.sh` sets `BURN_DEVICE=cuda`. The timing run and the
  A/B used the build `v0.93.0-895fcdd5`. The 4-epoch run used
  `v0.93.0-895fcdd5-dirty-2d019b73`: commit `895fcdd5` plus the uncommitted diff of
  this ticket. The `build.txt` of each run directory holds its build info.
- **The timing run** (`t100-a-s1`): 180 ms for each mini-batch, 12 s for the full
  validation, 63 s of wall time. At 100 mini-batches, the model did not learn yet
  (11.35%, loss 2.3039). Step 100 is inside the LR warm-up of 187 steps. A check run
  of 400 mini-batches (`t400-a-s1`) gave 44.33%. Its time gave the estimate: 401 s
  for each run of 2000 mini-batches, about 40 min for the 6 runs.
- **The device of the timing run:** `run.sh` did not set `BURN_DEVICE` yet for
  `t100-a-s1`, so its `args.txt` does not show it. Its time for each mini-batch
  (180 ms) is the same as that of `t400-a-s1` (179.5 ms), which ran with
  `BURN_DEVICE=cuda`.
- **Arm B:** `tmp/mgr-init-bias-depth/cfg/b-model_config.json` is a copy of the
  `model_config.json` of `t100-a-s1`. `tmp/mgr-init-bias-depth/cfg/b-model_config.diff`
  shows one changed line, `init_bias`.
- **The last validation:** after the last mini-batch of the budget,
  `mnist-class` runs `epoch_valid` with no batch cap. So the default
  `--valid-every` (100) and `--valid-batches` (10) give a last validation of the
  full test set. Each run shows `n = 625`.

### A/B result

`tmp/mgr-init-bias-depth/table.py` reads the `metrics.jsonl` of each run
(`tmp/mgr-init-bias-depth/table.txt`). Each run has 2000 mini-batches. The loss is the cross-entropy, and
the accuracy is in %. Both come from the last validation, on the 10 000 test images.

| run    | init_bias             | seed | ms per mini-batch | loss   | acc   |
| ------ | --------------------- | ---- | ----------------- | ------ | ----- |
| `a-s1` | `0.0`                 | 1    | 172.1             | 0.5632 | 78.53 |
| `a-s2` | `0.0`                 | 2    | 165.3             | 1.0328 | 63.39 |
| `a-s3` | `0.0`                 | 3    | 172.6             | 0.5230 | 81.36 |
| `b-s1` | `-1.2812786143199872` | 1    | 167.3             | 0.6389 | 78.57 |
| `b-s2` | `-1.2812786143199872` | 2    | 170.3             | 0.6538 | 77.48 |
| `b-s3` | `-1.2812786143199872` | 3    | 165.2             | 1.4462 | 47.91 |

| arm | loss mean | loss min | loss max | acc mean | acc min | acc max |
| --- | --------- | -------- | -------- | -------- | ------- | ------- |
| A   | 0.7063    | 0.5230   | 1.0328   | 74.43    | 63.39   | 81.36   |
| B   | 0.9130    | 0.6389   | 1.4462   | 67.99    | 47.91   | 78.57   |

**The rule holds:** `mean_acc(B) = 67.99 ≥ 74.43 − (81.36 − 63.39) = 56.46`. So
`model.rs` takes `MultiGateResidualConfig::depth_init_bias(L)`, with
`L = N_VIRTUAL_LAYERS − (N_STREAM − 1) = 1`.

The two runs of one seed share the init (except the bias) and the order of the
data. The differences B − A of the accuracy are +0.04 (seed 1), +14.09 (seed 2)
and −33.45 (seed 3). Three seeds do not separate the arms. The rule holds because
the spread of arm A is 17.97 points.

The low run of arm B is a divergence, not a slow start. The training loss of
`b-s3` (the mean of each 250 mini-batches) falls to 1.17 at mini-batch 1000. Then
it rises to 2.13 at mini-batch 1750, and it is 1.72 at the end. The LR is near its
peak there.

No run of arm A has such a rise. The low run of arm A (`a-s2`) is slow, but its
loss falls in each window. Three seeds cannot show whether the depth bias causes
the divergence.

### 4-epoch result

`e4-default`: the default training config (seed 0, 4 epochs, batch 16, 15 000
mini-batches), with the depth bias of `model.rs`. The A/B gave its estimate:
15 000 mini-batches at about 170 ms, plus the validations, about 45 min. That is
less than 1 hour, so the run needed no question. Its wall time was 2669 s. Its
full validations:

| after epoch | loss   | acc   |
| ----------- | ------ | ----- |
| 1           | 0.5957 | 79.37 |
| 2           | 0.4207 | 86.29 |
| 3           | 0.3351 | 88.72 |
| 4           | 0.3206 | 89.17 |

The training loss (the mean of each 1500 mini-batches) falls in each window, from
1.35 to 0.33. This ticket has no 4-epoch run at `init_bias: 0.0` to compare.

89.17% is 0.83 points under 90. Commit `a6aa1da3` set the "~90%" of the README
from a line of 90% at the end of epoch 4 (90.66%). That commit counts 89.77% as
under the line. So the stop rule of step 7 applied, and the agent asked the
maintainer before the commit. **The maintainer accepts 89.17% as the "~90%"**, so
the README keeps that value.

### Review

Two review agents read `git diff b581f646`, one after the other.

- **Standards:** one hard finding: some paths of this ticket were relative to
  `tmp/mgr-init-bias-depth/`, not to the repo. Five judgement calls on the words of
  the comments:
  - the subject of "lerps one join less",
  - "do not mix" against "do not lerp",
  - "the source" for the Multi-Gate Residuals paper,
  - the plural of "β gates",
  - the casing of "Multi-Gate Residuals".

  The fixes cover all six.
- **Spec:** the stop rule of step 7 (see the 4-epoch result). Three small gaps: the
  4-epoch estimate, the source of the A/B estimate (the 400 run), and the device of
  `t100-a-s1`. The implementation notes and the 4-epoch result record them. The
  agent also names the edit of `CLAUDE.md` (`fbee3a53`) as work outside this
  ticket. `check.sh` needed it.

### Test results

- `./scripts/check.sh` passes (`tmp/mgr-init-bias-depth/check.log`). Its first run
  failed at the prose step: a paragraph of this ticket and the **Commits** bullet of
  `CLAUDE.md` were over the cap of 6 sentences. Commit `fbee3a53` splits that bullet.
- `cargo test --lib -- --test-threads=1`: 330 passed, 0 failed, 3 ignored.
- `cargo test --examples -j 1 -- --test-threads=1`: 56 passed, 0 failed, 2 ignored.
- `cargo check` (also each family alone), `cargo check --examples` and both
  `cargo doc` runs: no warnings.
- `rg -n 'need no carry bias' examples` finds nothing.
