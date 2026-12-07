# 01: The depth bias of the β gate in `mnist-class`

Status: ready-for-agent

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
