# 01: Adopt burn-stack 0.51.0, kept_bs and hnet-stories routing controls

Status: ready-for-agent

Blocked by: `../burn-stack/.scratch/hnet-causal-router/issues/01-paired-routing-mode-and-kept-bs.md`, `../burn-stack/.scratch/hnet-causal-router/issues/02-per-stage-router-kind.md`, `../burn-stack/.scratch/hnet-causal-router/issues/03-relax-hnet-forward-to-block.md`, `../burn-stack/.scratch/hnet-causal-router/issues/04-optional-decoder-and-forward-main.md`

Spec: `../spec.md`

**What to build:** `burn-mamba` builds and passes tests against the pushed
`burn-stack` 0.51.0 commit. Every consumer call site uses `kept_bs` instead of
`chunk_boundary_bs`. `MambaHNetVocabNet` tests cover `End` mode with both
`Cosine` and `Predictor` routers on a real Mamba family. `hnet-stories` exposes
CLI and config options for routing mode and router kind while keeping existing
defaults unchanged.

- [ ] Push the completed `burn-stack` 0.51.0 commits, update both `burn-stack`
  `rev` pins in `burn-mamba` (leaving `[patch]` commented out), and update the
  lockfile.
- [ ] Update `hnet-stories` and any other `burn-mamba` references from
  `chunk_boundary_bs` to `kept_bs`.
- [ ] Expose routing mode (`Start` default, `End`) and router kind (`Cosine`
  default, `Predictor`) in `hnet-stories` config and CLI flags without breaking
  default runs.
- [ ] Add family tests checking `MambaHNetVocabNet` config round-trip and
  forward-versus-step parity in `End` mode with `Cosine` and `Predictor`
  routers.
- [ ] Run `./scripts/check.sh` (including `cargo test --lib` and
  `cargo test --examples`) with zero warnings.
