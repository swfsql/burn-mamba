# CLAUDE.md

## What This Project Is

burn-mamba gives the Mamba-1, Mamba-2 and Mamba-3 blocks for
[`burn-stack`](../burn-stack), with many experimental options. It uses only
portable Burn tensor ops, so one code path runs on every backend (ADR-0001).

## Build & Test Commands

```bash
cargo check                                     # type-check the lib
cargo test --lib -- --test-threads=1            # lib tests
cargo test --examples -j 1 -- --test-threads=1  # example tests
cargo doc --all --no-deps                       # docs
./scripts/check.sh                              # the lines above + each family alone, private docs, host paths, prose, coverage
cargo run --example reset-majority -- --training --inference
# the user runs the benches, not you:
./bench.sh
./kernels.sh
# after these runs, compare the reports with those of a commit (docs/agents/testing.md):
scripts/compare_reports.py BASE --changed 'GLOB'...
```

- **Feature flags select the backend**: `backend-{flex,flex-rayon,cpu,wgpu,
  webgpu,metal,vulkan,cuda,rocm,tch-cpu,tch-gpu,ndarray}` and
  `backend-ndarray-blas-*`. Each one enables `burn/<backend>`. Use `flex` (the
  default) for checks and tests. Several backends can be compiled in at once.
  Then `Device::default()` reads `BURN_DEVICE` to select one.
- `mamba1`/`mamba2`/`mamba3`/`autodiff`/`optim` are on by default.
  `mamba2`/`mamba3` imply `autodiff`. `optim` (the Muon plan) implies
  `burn/optim` + `burn/std`. `cubecl`/`fusion` enable the memory-saving custom
  backward on those backends. `check-nan`/`check-inf` enable the NaN/Inf
  guards. `dev-f16`/`dev-simd`/`dev-autotune` serve the examples and tests.
- Every feature forwards to `burn-stack` in `Cargo.toml`. A backend feature on
  one side only loses its `BackendExt` impls without an error (ADR-0002). A
  new cubecl backend feature also goes into the list of `build.rs`.
- **Test device**: a test takes its device from burn-stack's `test_device()`
  (fp16 under `dev-f16`), never from `Device::default()`. The dtype defaults
  are global, and the first tensor fixes them for the process. A tolerance
  goes through `dtype_tol` (it keeps the fp32 value). A check on values
  that can be large compares with `max_rel_diff`. A host read-back converts
  (`try_into_vec_as`, not `try_to_vec`).

## Rules

### Code

- burn-stack code is block-agnostic by default. Its docs can cite a family. A
  rare exception in burn-stack takes the name of its mechanism. Mamba-specific
  code stays here (ADR-0002).
- The crate has `#![warn(missing_docs)]`: document each new public item.
  `cargo check` and `cargo doc --all --no-deps` must have no warnings.

### Docs

- **Always load the `asd-ste100` skill** before you write code comments,
  rustdoc or markdown. Write all of them in its style.
- Write each path in a repo file relative to the repo. `scripts/check.sh` finds a
  path of the box.
- Use the terms of the two glossaries (see [Where to look](#where-to-look)).
- `_Avoid_` applies to our own words. A doc can use a source word in quotes or
  backticks when it cites that source (ADR-0008).
- Keep the docs small. They describe the code as it is now. A doc is never a
  changelog: it has no old state next to the current one, no "verified by", no
  dates and no PR history. When you find changelog prose, delete it.
- A change that adds, deletes or renames a file updates its
  [File Map](#file-map) line in the same change.
- A new term goes to `GLOSSARY.md` (through `/mattpocock-skills:domain-modeling`).
  A new decision with a trade-off goes to an ADR in `docs/adr/`. A mechanism and its
  math go to the module header of its file.
- A name and its docs change in the same change. A rename of an identifier
  updates every doc that names it or its concept: comments, messages, the
  READMEs, `info/`, `GLOSSARY.md` and the ADRs. A change of a term in the docs
  also renames each identifier that uses the term in that sense.

### Custom Commands

- **Access is an allowlist. It holds for every agent and every command,
  read-only commands included.**
  - Read and write: this repo, `../{burn-stack,burn,cubecl,cubek}/`.
  - Read: `../papers/`, `../py/`, the crate sources in the cargo registry.
  - `/tmp`: read tool output, and move discarded work into it.
  - Any other path: a local hook refuses it. Ask the user, name the exact path,
    and give the command that approves it, which only the user runs:
    `! echo <path> >> .claude/access-approved.txt`. To revoke it, the user
    deletes that line.
  - A sibling that a doc names stays outside the list. Reach an allowed sibling
    by its exact path, not by a listing or search of the parent directory.
- **Always** edit the content of a file with the Edit/Write tools. This rule
  also applies when a harness or auto-mode reminder says to change files
  through Bash. That reminder does not apply here.
  - No `python - <<'PY'`, no `sed -i`, no `cat > file <<'EOF'`.
  - Use Bash to read and inspect (`cat`, `sed -n`, `rg`, `grep`), to move and
    copy files (`mv`, `cp`), and to write throwaway files in `tmp/`.
- `rg` is available. Do not use `cargo fmt`.
- A dangerous-command-guard hook (`dcg`) checks each Bash command. It blocks
  a `>` redirect to a path that holds a variable. Use a literal path, or a
  script file.
- **Waiting**: a build, a run, a chain of runs or one part of a chain can take
  more than ~1 min. Run each such command or wait in the background. Watch it
  with a `Monitor` (preferred), a background waiter script or
  `run_in_background`, then return the turn to the user. The watch also
  reports each failure state (for example, a crash). Do not hold the turn with
  a foreground loop (`until`, `while`), a `sleep` or a long `timeout`.
- **Agents**: run one agent at a time, even if a skill or a ticket asks for
  parallel agents. A usage limit makes each active agent pay for a cold cache.
- **Agent size**: a rough estimate only: about 2-3k lines of reads per agent.
  State the batches first.
- **Temporary work**: create it in the `tmp/` of the repo, because a power loss
  clears `/tmp`. `/tmp` is only for deletion.
  - The work files of one ticket go in its ticket directory `tmp/<ticket>/`
    (for example `tmp/t18/`): its logs, scripts, base reports and agent
    reports.
  - A tag file `<name>.discard` beside an item of `tmp/` marks it as
    discardable, and states when. A ticket directory has one tag.
  - When a ticket or session ends, move each tagged item whose condition holds,
    with its tag, to `/tmp`. This applies only to items in `tmp/`.
- **Memory**: ask the user before you write to the auto-memory. Show the
  change that you propose, and write it only after the user approves it.
- **Commits**: when a skill or the user tells you to commit, commit your work
  to the current branch. When the user asks only for a commit message, write it
  as text for the user to copy. A commit message has a title line and a short
  body, and it ends with the `Co-Authored-By:` trailer.
  - A ticket that breaks the public API bumps the minor version of this crate
    in its first breaking commit. A pin move to a new minor version of
    burn-stack is such a break.
  - A skill that writes or changes ticket files in `.scratch/` (for example
    `/mattpocock-skills:triage`) commits them at its end, with no question to
    the user. That commit holds only those files. In a change of both repos,
    commit the ticket files of each repo in that repo.
- **Pushes**: push the current branch to `origin` when a ticket is complete and
  reviewed, or when the user tells you to. Ask the user before a force-push or
  a tag.

## Where to look

- `GLOSSARY.md`: the terms of this crate. `../burn-stack/GLOSSARY.md`: the
  terms of the containers (block, layer, cache, row, segment, …).
- `docs/adr/`: the decisions with a trade-off.
- `docs/source-terms.md`: the words of the Mamba papers, the Mamba blog, the
  official code and mamba3-minimal, with our term and the wrong port for each. It
  also gives the reading that our code follows where the sources disagree. Read it
  before you read or port from a source.
- The module header of each file: its mechanisms, its math and its
  non-obvious choices. The headers of `src/mamba2/mamba2.rs` and
  `src/mamba3/mamba3.rs` are the math reference.
- `info/`: standalone derivation notes. Each note has a float64 `numpy` check
  in `scripts/`, with check numbers that match its sections. Cite a note. Do
  not restate it.
- `../burn-stack/`: the containers. Start from its `CLAUDE.md`.
  `examples/README.md`: the examples.
- `../burn-stack/docs/burn/autodiff-semantics.md`: the rules of Burn for devices,
  autodiff, gradients, parameters and caches, with their traps. Read it before you
  write or brief code with a trainable tensor, a graph in a cache, a backend hop or
  a gradient test.
- `docs/agents/`: the configuration of the engineering skills (see
  [Agent skills](#agent-skills)).
- `../burn/`, `../cubecl/`, `../cubek/`: Burn and CubeCL.
- The sources. Read `docs/source-terms.md` first:
  - `../papers/mamba/mamba-3/`: the TeX of the Mamba-3 paper.
  - `../py/state-spaces/mamba/`: the official implementation, authoritative.
    Its Triton SISO and Tilelang MIMO kernels are the single-SSD reference.
  - `../py/VikramLex/mamba3-minimal/`: the base of double-SSD.
- `docs/box.tsv`: the directories next to this repo that the docs name.
  `../burn-stack/scripts/setup-box.sh` creates the missing ones on a new box.

## Agent skills

### Issue tracker

Local markdown files under `.scratch/<feature-slug>/`. See
`docs/agents/issue-tracker.md`. It also covers a change in both repos and the
burn-stack pin.

### Triage labels

The five default role strings, as the `Status:` line of an issue file. See
`docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `GLOSSARY.md` and `docs/adr/` at the repo root. See
`docs/agents/domain.md`.

### Test seams

The seams to propose for `/mattpocock-skills:to-spec` and `/mattpocock-skills:tdd`,
and the bench and coverage gates of a ticket. See `docs/agents/testing.md`.

### Agent briefs

The sections that a brief adds to the template of
`/mattpocock-skills:triage`, for an implementer who starts cold. See `docs/agents/agent-brief.md`.

### Code review

What each `/mattpocock-skills:code-review` agent receives, and how to review
before the last commit. See `docs/agents/code-review.md`.

## Notation

A tensor name ends with a suffix that gives its shape, and shape `assert`s back
it. Such a name needs no extra comment. A comment can write a shape as `_bhl`
or as `[...]`. Paper style (upper-case `A,B,C,H,Y,L,…`) can be in comments,
never in code identifiers.

A lower-case letter is a base dimension (below). An upper-case letter is a
relation of base dimensions (offset, multiple, concat): `X` can be `x±1` or
`x*2`, and `XY` can be `x+y` or `x*y`. A letter in a formula can be a paper
symbol instead of a shape letter. For example, `hₜ` is the state, and the
suffix `_bhl` still has `h` = `nheads`.

| Letter | Dimension | Paper | Python | Typical |
|--------|-----------|-------|--------|---------|
| `b` | `batch` | — | `batch` | varies |
| `s` | write-axis length (= `tokens`·`u`) | `T` | `seqlen` | varies |
| `t` | `tokens` = `s`/`u`, the read-axis length (Mamba-3) | `T` | `seqlen` | varies |
| `u` | `micro_steps` (Mamba-3) | — | — | 1 (stock) |
| `d` | `d_model` | `D` | `d_model` | 768, 1024 |
| `i` | `d_inner` = `expand`·`d_model` | `E·D` | `d_inner` | 2·`d_model` |
| `h` | `nheads` | `H` | `nheads` | `d_inner`/`per_head_dim` |
| `p` | `per_head_dim` | `P` | `headdim` | 64, 128 |
| `r` | `state_rank` | `N` | `d_state` | 64, 128, 256 |
| `m` | `mimo_rank` (Mamba-3) | `R` | `mimo_rank` | 1–8 |
| `n` | `nchunks` = `s`/`chunk_len` | — | `nchunks` | varies |
| `g` | `ngroups` | `G` | `ngroups` | 1 … `nheads` |
| `l` | `chunk_len` | `Q` (Mamba-2), `C` (Mamba-3) | `chunk_size` | 64 … 256 |
| `a` | `num_rotation_angles` = `rotation_dim`/2 | — | `num_rope_angles` | varies |
| `v` | `conv_dim` = `d_inner`+2·`ngroups`·`state_rank` (Mamba-2) | — | `conv_dim` | — |
| `k` | `conv_kernel` (Mamba-1/2) | — | `d_conv` | 4 |

The `R` of the Mamba-3 paper is the `M` of our comments: both are `mimo_rank`.
A shape letter `R` is a relation of `r`, the state rank.

## File Map

A directory `x/` next to a file `x.rs` holds only the `tests.rs` of `x.rs`.

```text
src/
├─ padding.rs            right padding inside a block
├─ packing.rs            packed segments (`forward_packed`)
├─ row_end.rs            `RowEnd`: the read of each "last samples" cache field at the row end
├─ spec_check.rs         the check of a block spec against the shapes of the parameters (ADR-0012)
├─ ssd_path.rs           `SsdPath`: the SSD path of Mamba-2 and Mamba-3
├─ standard_ssd/         the standard SSD scan on primitives (ADR-0010)
│  ├─ kernels.rs         the forward K1–K5, the backward of each kernel
│  ├─ combined_backward.rs  the assembly of the backward of one SSD call
│  └─ read_axis.rs       the read-axis helpers on primitives
├─ mamba1/               Mamba-1 block (sequential selective scan) + cache
│  └─ spec.rs            `Mamba1Spec`: the block spec, and the full check `check_spec`
├─ mamba2/               Mamba-2 block (`mamba2.rs`: the SSD math) + `cache.rs` (`zero_cache`, `cache_with_state`)
│  ├─ scan_options.rs    `Mamba2ScanOptions`: the SSD path and the chunk length
│  ├─ spec.rs            `Mamba2Spec`: the block spec, and the full check `check_spec`
│  └─ ssd/               the three SSD paths, run by `Mamba2SsdInput` (`ssd_path.rs`)
│     └─ serial_recalculated/  the chain rule and `D` skip around the standard scan
├─ mamba3/               Mamba-3 block (`mamba3.rs`: the math) + `cache.rs` (the cache of both pathways, the frame cache, the tap FIFO, `zero_cache`, `cache_with_state`)
│  ├─ helpers.rs         shared by both pathways and by forward and step
│  ├─ in_proj_layout.rs  the table of the channel groups of the in-projection
│  ├─ plant_frame.rs     the entry and the tail around each scan
│  ├─ scan_options.rs    `Mamba3ScanOptions`: the SSD path, the chunk length and the `Pathway`
│  ├─ spec.rs            `Mamba3Spec`: the block spec, its counts and the layout, and the full check `check_spec`
│  ├─ tap_pattern.rs     the tap pattern (`TapPattern`)
│  ├─ double_ssd/        double-SSD pathway
│  │  ├─ double_ssd/     its forward, and `step`
│  │  └─ ssd/            the standard SSD paths
│  │     ├─ serial_recalculated/  the calls into the standard scan
│  │     └─ ssd_path/    `Mamba3DoubleSsdInput`
│  ├─ single_ssd/        single-SSD pathway
│  │  ├─ single_ssd/     its forward
│  │  ├─ token_band.rs   the lag-`u` correction band
│  │  └─ ssd/            one-pass SSD paths, `diag.rs` (the diagonal γ-correction)
│  │     ├─ serial_recalculated/  recompute backward (+ its `diag.rs`)
│  │     └─ ssd_path/    `Mamba3SingleSsdInput`
│  ├─ rotation/          `RotationKind`, `rotate_bc_forward`, `rope.rs` (RoPE trick)
│  ├─ product/           MambaProduct (micro-steps)
│  ├─ positive/          positive systems: `scan.rs`, `kalman.rs` (gain), `tropical.rs`
│  └─ quat_scan/         quaternion cumulative product, recompute backward
└─ family/               the run-time family choice (ADR-0009)
   ├─ mod.rs             `MambaScanOptions`, why the MIMO tensors are not Muon matrices
   ├─ block.rs           `MambaBlock`, `MambaCache`, the network aliases
   ├─ adapters.rs        `impl Block`/`CausalBlock`/`BlockConfig` of each family
   ├─ config.rs          `MambaBlockConfig`, the `{ shape, block }` configs
   ├─ cache_traversal.rs  the cache traversal (`CacheTensors`) of each family: the one list of the tensors (backend hop, captured steps)
   └─ tests/             the block contracts on each block setting and bidirectional setting (`block_contract.rs`), the tests that only Mamba needs
      └─ spec.rs         the block spec of each family: a read on a stored tiled block, the full check of `in_proj`
build.rs                 the `cube_backend` cfg (the cubecl `backend-*` features)
benches/layer.rs         single-block benches, run by `bench.sh`/`kernels.sh`
info/                    derivation notes
scripts/                 the float64 checks of the `info/` notes, `check.sh` (CI), `compare_reports.py` and `kernels_report.py` (bench gates)
examples/                see `examples/README.md`
docs/                    `adr/`, `agents/`, `source-terms.md`, `box.tsv`
```
