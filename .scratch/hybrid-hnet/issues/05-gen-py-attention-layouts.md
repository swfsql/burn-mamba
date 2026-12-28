# 05: `gen.py` writes hybrid H-Net configs

Repo: burn-mamba (the gitignored research tooling `examples/hnet-stories/tmp/1m-b/`)

Status: resolved

Blocked by: 04-hnet-stories-hybrid-model.md

Spec: `../spec.md`

**What to build:** `examples/hnet-stories/tmp/1m-b/gen.py` writes the
`model_config.json` format of ticket 04 (`MambaHybridHNetVocabNetConfig`). It
can also insert extra layers into any stack at any applied position: a causal
softmax attention layer (`att=`), or later an extra Mamba-3 layer for the
param control (`ctl=`). Two presets give the two layouts of the first
experiment. Then generate the configs of the first screens and count their
params on flex.

`tmp/` is gitignored, so `gen.py` and the configs are not committed. Only
this ticket file is.

### The output format

- [ ] Each Mamba block config becomes `{"Left": <the current block>}`. Each
  stage writes `{"encoder": [..], "decoder": [..]}` in `stage_blocks`, and the
  main stack writes `main_blocks: [..]`. A stack with no inserted layer writes
  a list of one config (the build applies it to every real layer).
- [ ] An attention block is `{"Right": <CausalSoftmaxAttentionConfig>}`. Every
  non-`Option` field must be in the JSON (`../burn-stack/docs/burn/config-semantics.md`
  §1 rule 3), and that includes `initializer` and the other fields with a
  `#[config(default)]`. Take the exact JSON form from a config that Rust
  writes (for example print `config_to_json` of a
  `CausalSoftmaxAttentionConfig` in a throwaway test or with the example), not
  from memory.
- [ ] With no `att=` and no `ctl=`, the output equals the current output of the
  same keys, apart from the format change. Check it: regenerate the champion
  from `cfg/s2-n32-a003-mlp-s1enc2-dec2/args.txt` as
  `cfg/s2-n32-a003-mlp-s1enc2-dec2-h`, and compare the two JSON files field by
  field (a throwaway script in `tmp/hybrid-hnet/`).

### The slots

- [ ] `att=<slot>,<slot>,...` inserts one attention layer for each slot. A slot
  is `<stack>@<pos>`:
  - `<stack>`: `e<s>` (the encoder of stage `s`), `d<s>` (its decoder), or `m`
    (the main stack),
  - `<pos>`: the index in the applied-layer sequence of that stack where the
    new layer goes. `0` is first, `end` is last, and `mid` is after
    `floor(n / 2)` of the `n` applied Mamba layers (the main stack of the
    champion: 6 applied, so `mid` = after 3).
- [ ] The presets:
  - `att=mirror`: `e0@end,d0@0,e1@end,d1@0,m@mid` (attention last in each
    encoder, first in each decoder),
  - `att=cartesia`: `e0@0,d0@end,e1@0,d1@end,m@mid` (the order of the 2-stage
    reference `["m4", ["T1m4", ["T26"], "m4T1"], "m4"]`: attention first in
    each encoder, last in each decoder).
  A preset names stages 0 and 1, so it needs `S=2`.
- [ ] The real layers and the schedule: the Mamba real layers of a stack keep
  their indices `0..k`, and each inserted layer gets the next real index (`k`,
  `k+1`, …). The schedule is the applied sequence of the Mamba layers (from its
  `Cyclic`, `Stretched` or custom schedule) with the new indices inserted at
  their positions, written as `[n_applied, {"Custom": [..]}]`. A sequence equal
  to `0..n_real` writes `n_virtual_layers: null`. Examples on the champion
  (`mirror`): encoder 0 `[0, 0, 1]`, decoder 0 `[2, 0, 1]`, encoder 1
  `[0, 1, 2]` (→ `null`), decoder 1 `[1, 0, 0]`, main `[0, 1, 0, 2, 1, 0, 1]`.
- [ ] The Multi-Gate init bias of a stack (`mgr_depth=1`) stays the value of its
  Mamba layers alone by default, so the champion layers start as in the
  champion (main: `-1.9415…`). A key `ainb=recompute` computes it from the new
  applied count. Write the rule in the usage text.
- [ ] The untie keys (`suntie`, `muntie`) keep their current meaning. `"Norm"`
  in a stack's `untied` covers each applied layer, the inserted ones too.

### The attention settings

- [ ] Keys, with these defaults:
  - `ah=4`: the heads. The head dim is `d / ah`.
  - `acap=4224`: both `default_attention_capacity` and `default_max_window`.
  - `arw=`: the rotary width. Empty gives the whole head dim.
  - `atheta=10000`: the base of the rotary frequencies.
  - `abias=1`: the biases of the 4 projections.
  - `asw=`: the sliding window. Empty gives none, the global attention of the
    first runs. The width of an attention block is the
  width of its stack.
- [ ] `acap` must cover the longest training sequence: the largest bucket plus
  `start`, rounded up to `cmult` (4160 + 4 → 4192 for the champion recipe).
  `gen.py` exits with a message when `acap` is smaller. The example checks it
  again at start (ticket 04).

### The Mamba control (`ctl=`)

- [ ] `ctl=<slots or a preset>` inserts an extra Mamba-3 real layer at each slot,
  with the block of its stack and the overrides `ce=` (expand), `cr=` (state
  rank) and `cp=` (head dim). It is for the param control that runs after the
  attention screens. Its goal is about the param count of one attention layer
  of the same width. A config can hold `att=` or `ctl=`, not both (exit with a
  message).

### Generate and count

- [ ] Generate, from the champion keys (`args.txt` above) plus:
  - `cfg/s2-n32-s1enc2-dec2-att-mirror` (`att=mirror`),
  - `cfg/s2-n32-s1enc2-dec2-att-cartesia` (`att=cartesia`),
  - `cfg/s2-n32-s1enc2-dec2-ctl-mirror` (`ctl=mirror`, with `ce`/`cr`/`cp`
    chosen so that its param count is within 2% of the `att-mirror` count).
  Each directory gets its `args.txt`, as the other configs have.
- [ ] Count the params of each of the 4 configs (with the champion `-h`) on
  `BURN_DEVICE=flex`, with the example binary of ticket 04 (`params.sh` calls
  `bin/hn-cuda`, which this host lacks: call the example as `params.sh` does,
  through `cargo run --release --example hnet-stories --`). A flex count is a
  CPU job, and the local GPU runs nothing. The champion `-h` must give 984,479.
  Expect about 1.31M for the attention arms (one attention layer at `d = 128`
  is about 66k params). Give each count under **Comments**.
- [ ] Update the usage docstring of `gen.py` (the new keys, the slot syntax, the
  presets, the init-bias rule).

### Close

- [ ] Run `python3 -m py_compile gen.py`. There is no test suite for `tmp/`.
- [ ] Set `Status: resolved` and commit this file only.

## Context

The tickets of the spec (`../spec.md`): burn-stack 01 and burn-mamba 02 (the
hybrid H-Net), 03 (probe stories), 04 (`hnet-stories` on the hybrid H-Net),
this ticket.

The first experiment (spec, Problem Statement) compares the champion
`s2-n32-a003-mlp-s1enc2-dec2` (984,479 params) with two attention layouts at
~1.31M params. The `< 1M` param ceiling is relaxed for this A/B. The Mamba
control comes last, and only if the attention arms win.

The runs happen on Colab (`tmp/1m-b/colab/`), not on the local GPU. This
ticket does not start any run.

## References

- `examples/hnet-stories/tmp/1m-b/gen.py` (`stack`, `schedule`, `block`,
  `model`, `DEFAULTS`), `params.sh`, `cfg/s2-n32-a003-mlp-s1enc2-dec2/`.
- `examples/hnet-stories/README.md` (the hybrid section of ticket 04).
- `src/softmax_attention/settings.rs`, `src/softmax_attention/causal.rs` (the
  fields of `CausalSoftmaxAttentionConfig`).
- `examples/hnet-stories/tmp/1m-b/ORIENTATION.md` §4 (the workspace scripts).

## Comments

### Commits

- `2edb2bd6a` "1m-b: gen.py writes hybrid H-Net configs".
- `d1ec88f10` "1m-b: apply the code-review fixes of the gen.py hybrid configs".

### Test result

`tmp/` has no test suite, so two throwaway seams check `gen.py`. Their files
are in `tmp/hybrid-hnet/t05/`.

- **The output of `gen.py`.** `check_gen.py` runs `gen.py` and checks its JSON:
  52 checks, 0 failed. It checks these things:
  - the champion with no `att=`, with the expected JSON written by hand,
  - the 5 schedules of the ticket for `mirror`, and the 5 schedules of
    `cartesia`,
  - the block lists, `null` for encoder 1, and the init bias with both
    `ainb` values,
  - each attention key, the attention fields against the JSON that Rust
    writes, `Stretched` and two slots in one stack,
  - `ctl=` and the rotation of each kind,
  - the 8 exits: `acap=4191` exits and `acap=4192` passes, `att=` with
    `ctl=`, a preset with `S=1`, a bad stage, a bad `<pos>`, `ah=3` and a
    rotation that is not whole blocks.
- **The load in Rust.** A throwaway test in `examples/hnet-stories/tests.rs`
  (removed after its runs, not committed) loads each config dir as `main.rs`
  does: `HNetStoriesConfig::load` and `TinyStoriesConfig::load`. Then it
  builds the network on `test_device()` (flex), runs
  `check_training_capacity`, prints `num_params()` and writes
  `config_to_json`. The 4 configs pass the capacity check (`c` = `L` = 4224 ≥
  4192):

  | Config | Params |
  |---|---|
  | `s2-n32-a003-mlp-s1enc2-dec2-h` | 984,479 |
  | `s2-n32-s1enc2-dec2-att-mirror` | 1,316,659 |
  | `s2-n32-s1enc2-dec2-att-cartesia` | 1,316,659 |
  | `s2-n32-s1enc2-dec2-ctl-mirror` (`ce=1 cr=48`) | 1,317,571 (+0.07%) |

  The other `ctl` candidates were `ce=2`: 1,620,867, `ce=1`: 1,351,875,
  `ce=1 cr=32`: 1,296,003, `ce=1 cr=40`: 1,306,787, `ce=1 cr=44`: 1,312,179
  and `ce=1 cr=64 cp=16`: 1,353,539.
- `compare.py`: the champion and `-h` have 0 differences, field by field,
  apart from the format change (the `Left` blocks, the lists and the
  rotation format below). The training configs are equal. Each of the 10
  attention blocks equals the block that Rust writes after the load.
- `-h` against the default of the example (`model_config` with no flags,
  after the load): these are the only differences.
  - `rotation_init_scale` is 1.0, and the example default is 0.1 (see
    **Decisions**).
  - The MGR init bias of the main stack is 1 ulp off (serde).
  - `untied: ["Norm"]` is on decoder 0 and encoder 1, as `suntie=1` writes
    it. It adds no parameters.
  - `ratio_weight` is 0.03, and the default is 0.3. `ratio_weights` is set,
    so the run does not read it.
- `python3 -m py_compile gen.py`: passes.
- `./scripts/check.sh` at `2edb2bd6a`: exit 0.
  - `cargo test --lib -- --test-threads=1`: 410 passed, 0 failed, 3 ignored.
  - `cargo test --examples -j 1 -- --test-threads=1`: 79 passed, 0 failed, 2
    ignored.
  - `d1ec88f10` changes only `gen.py`, and `check.sh` does not read `tmp/`.
    Its 4 configs are byte-equal to the committed configs.
- No training run, smoke or screen ran on this host.

### Mutation result

Each break went into a copy of `gen.py` in `tmp/hybrid-hnet/t05/mut/`, and
`check_gen.py` ran against it. Each break fails at least one check.

- **M1.** `mid` is after `(n - 1) / 2`: the 2 main schedules fail.
- **M2.** The first inserted index is `k + 1`: 14 checks fail.
- **M3.** The init bias counts each virtual layer: "init bias stays the
  Mamba value" fails.
- **M4.** The sequence `0..n_real` writes `Custom`: "mirror e1 writes null"
  fails.
- **M5.** No `initializer`: the key check against Rust fails.
- **M6.** The `acap` check ignores `start`: the `acap=4191` exit fails.
- **M7.** `att=` with `ctl=` passes: the exit check fails.
- **M8.** The rotation of a `ctl` layer reads `cr`: `gen.py` exits on the
  `ctl` check.
- **M9.** `rotation_range` is `rr` for the quaternion kinds: the champion
  comparison and the `Rotor4D` check fail.
- **M10.** `Stretched` maps as `Cyclic`: the `Stretched` check fails.

### Decisions

- **The rotation format.** The champion JSON (`"rotation": "Quaternion4D"`,
  `rotation_fraction`) does not load at HEAD. `c5f4acf93` replaced it with
  `RotationConfig`, and `rotation_sharing` and `rotation_init_scale` are
  non-`Option` fields. So `gen.py` writes the current fields, with the
  meaning of the champion runs:
  - `rotation`: `{"Blocks": [..]}`. The count of rotated dims is the old
    `rotation_dim` rule: `floor(r · f)`, rounded down to even, in whole blocks.
    The champion gets `[0, 1, 0, -1]` in each block, as `model.rs` has.
  - `rotation_range`: `rr / 2` for `Quaternion4D` and `Rotor4D`. `75fd30538`
    bounds a quaternion micro-step by `2·ϱ·π·Δ`, so 1.0 keeps the old bound of
    `rr = 2.0`. Complex2D keeps `rr`.
  - `rotation_sharing`: the Rust default. It is the sharing before
    `5f411b9f4` (PerHead for the quaternion kinds, Shared for Complex2D).
  - `rotation_init_scale`: a new key `rinit`, default 1.0. This is the init of
    the champion runs, because they trained before `46b57b5ad`. The example
    default is 0.1. For arms that start as the Rust default, give
    `rinit=0.1`.
- **`<pos>` counts Mamba virtual layers.** It ignores the other inserted
  layers of the stack. The presets have one slot in each stack, so the two
  readings agree there. The docstring gives an example with two slots.
- **The Standard residuals** (one virtual layer) count each virtual layer,
  the inserted ones too. With `ainb=mamba`, only the init bias counts the
  Mamba layers alone.
- **The `ctl` rotation** keeps the block counts of its stack: the fraction
  applies to the state rank of the stack, not to `cr`. With `cr=48` in stage
  0 (`r = 96`), `0.042 · 48` gives 0 dims.
- **The `acap` check** also covers `seq · runlen` with no buckets, and the
  400 characters of a training sample, as the start check of the example
  does.
- `ce=`, `cr=` or `cp=` with no `ctl=` exits.
- **The commit.** `gen.py` and some configs (the champion among them) were
  force-added before this ticket, so git tracks them. The ticket said that
  only this file is committed. The two commits hold `gen.py` and the 4 new
  config dirs (with `git add -f`, as the champion config was added).
- **The count path.** The counts come from a test, not from
  `cargo run --release --example hnet-stories -- --training -b 1`. The test
  calls the same loads and `num_params()`, and it starts no training.
- "slot" stays the word of the ticket and of the key syntax.
  `../burn-stack/GLOSSARY.md` gives **Slot** another meaning (one entry of a
  fixed-size buffer). The word is only in `gen.py`.

### Review result

`/mattpocock-skills:code-review` of `2edb2bd6a` (base `c29fbcb9d`). The two
agents ran one after the other.

Standards, fixed in `d1ec88f10`:

- Changelog prose in the docstring ("of the current binary", "keep their
  meaning").
- Avoided terms: "attention" alone becomes "softmax attention", "schedule"
  alone becomes "layer schedule", and "applied layer" becomes "virtual layer".
- The variable `kind` (a third meaning) becomes `inserted`. `sl`, `over`, `at`
  and `st` get clear names.
- `opt_int` reads the empty-or-int keys (`arw`, `asw`, `ce`, `cr`, `cp`).
- `QUATERNION_KINDS` replaces the test `BLOCK_DIMS[rot] == 4`.
- `stack` looks up its own slots, as `blocks` does.
- The rotation paragraph moves out of the key list.

Standards, not changed:

- "slot" (see **Decisions**).
- `block` keeps its 13 positional parameters. They were there before, and
  the champion configs stay byte-equal.
- `rinit` stays: the field must be in the JSON, and the two init values are
  a research choice.
- `stack` keeps two branches for `n_virtual_layers`. The branch for no
  inserted layer keeps the old output.

Spec, fixed:

- The docstring gives the `<pos>` rule for two slots in one stack.
  `check_gen.py` checks it.
- The Comments of this file.

Spec, not changed:

- The count path, the commit of `gen.py` and the configs, the wider `acap`
  check, the `ce`/`cr`/`cp` exit and the `rinit` key (see **Decisions**).
