# 05: `gen.py` writes hybrid H-Net configs

Repo: burn-mamba (the gitignored research tooling `examples/hnet-stories/tmp/1m-b/`)

Status: ready-for-agent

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
