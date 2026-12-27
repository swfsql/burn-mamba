# AGENTS.md

burn-mamba provides Mamba-1, Mamba-2 and Mamba-3 blocks and the softmax
attention blocks (ADR-0013) for [`burn-stack`](../burn-stack) using portable
Burn tensor ops (ADR-0001). A layer stack can mix the Mamba families and
softmax attention (ADR-0016).

## Build and test

```bash
cargo check                                     # type-check the lib
cargo test --lib -- --test-threads=1            # lib tests
cargo test --examples -j 1 -- --test-threads=1  # example tests
cargo doc --all --no-deps                       # docs
./scripts/check.sh                              # all checks + per-family builds + host paths + prose
cargo run --example reset-majority -- --training --inference
# the user runs the benches, not you:
./bench.sh
./kernels.sh
# compare bench reports against BASE (docs/agents/testing.md):
scripts/compare_reports.py BASE --changed 'GLOB'...
```

Feature flags (`Cargo.toml` holds the full list):

- `backend-*` enables `burn/<backend>` (`backend-flex` is default, and
  `BURN_DEVICE` selects when several backends compile in).
- `mamba1`/`mamba2`/`mamba3`/`softmax-attention`/`autodiff`/`optim` are
  default. `softmax-attention` needs no `autodiff`. `cubecl`/`fusion`
  enable the memory-saving custom backward. `check-nan`/`check-inf` enable
  NaN/Inf guards. `dev-f16`/`dev-simd`/`dev-autotune` serve tests and examples.
- Each feature that `burn-stack` also has forwards to it (ADR-0002). Every new
  cubecl backend feature also goes into `build.rs`.

## Where to look

- `CODING_STANDARDS.md`: code, test-device, doc and prose standards (read before
  writing or reviewing code).
- `GLOSSARY.md` and `../burn-stack/GLOSSARY.md`: domain terms. `docs/adr/`:
  architectural decisions.
- `docs/source-terms.md`: Mamba paper, blog and reference-code terms mapped to
  ours. Read it before porting from `../papers/mamba/mamba-3/`,
  `../py/state-spaces/mamba/` or `../py/VikramLex/mamba3-minimal/`.
- `docs/notation.md`: tensor shape-suffix table. `docs/file-map.md`: directory
  and module map. `src/mamba2/mamba2.rs` and `src/mamba3/mamba3.rs` headers:
  math reference.
- `info/`: standalone derivation notes with float64 `numpy` checks in
  `scripts/`. Cite a note rather than restating it.
- `../burn-stack/AGENTS.md`: containers. `examples/README.md`: examples.
- `../burn-stack/docs/burn/autodiff-semantics.md`: Burn autodiff, parameter,
  cache and gradient rules and traps.
- `../burn-stack/docs/burn/config-semantics.md`: Burn `#[derive(Config)]`
  defaults, JSON serialization rules and traps.
- `docs/agents/`: skill wiring: `issue-tracker.md` (`.scratch/<feature>/` and
  two-repo pin rules), `triage-labels.md`, `domain.md`, `testing.md` (seams,
  coverage and bench gates), `agent-brief.md` and `code-review.md`.
- `../burn/`, `../cubecl/`, `../cubek/`: Burn and CubeCL sources.
  `docs/box.tsv`: sibling directories (`../burn-stack/scripts/setup-box.sh`
  creates missing ones).

## Workspace rules

- **Access allowlist** (applies to every agent and command):
  - Read and write: this repo, `../{burn-stack,burn,cubecl,cubek}/`.
  - Read: `../papers/`, `../py/`, the cargo registry.
  - `/tmp`: read tool output, and move discarded work into it.
  - Reach allowed siblings by exact path, not by listing the parent directory.
    Ask the user before touching any other path.
- **File edits:** always use Edit/Write tools (no `sed -i`, heredoc writes or
  Python writes). Use the shell to read, inspect (`rg`, `cat`), move or copy
  whole files (`mv`, `cp`), and write throwaway scripts in `tmp/`. Never run
  `cargo fmt`.
- **Dangerous-command guard (`dcg`):** blocks `git add -A` and `>` redirects
  with variable paths. Use explicit paths or a script file.
- **Background work:** run commands longer than ~1 min in the background and
  return the turn rather than polling with foreground loops or `sleep`.
- **Agents:** on Claude, run one agent at a time to avoid cold prompt caches.
  Keep each agent batch around 2–3k lines of reads and state the batches first.
- **Temporary work:** store in `tmp/<ticket>/` (with a sibling `<name>.discard`
  tag), because a restart clears `/tmp`. Move expired tagged items to `/tmp`
  when a ticket or session ends.
- **Memory:** ask the user before writing to auto-memory.
- **Commits and pushes:** commit to the current branch when asked, with a title,
  short body and `Co-Authored-By:` trailer. Bump the minor version on the first
  breaking API commit (including a burn-stack minor pin move). A skill that
  changes `.scratch/` ticket files commits only those files in each repo
  automatically. Push when a ticket finishes review or the user asks. Ask before
  force-pushes or tags.
