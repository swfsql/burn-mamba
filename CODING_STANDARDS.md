# Coding standards

Review standards for `burn-mamba`. Mechanical checks (warnings, doc links, host
paths, banned test patterns and STE-100 lint) run in `scripts/check.sh`.

## Code

- Keep `burn-stack` block-agnostic by default and keep Mamba-specific code in
  `burn-mamba` (ADR-0002).
- `#![warn(missing_docs)]` is on. Document every new public item. Keep
  `cargo check` and `cargo doc --all --no-deps` free of warnings.
- In `Cargo.toml`, if `burn-stack` also has a feature, forward that feature to
  it (ADR-0002). Add every new cubecl backend feature to `build.rs` as well.
- Do not run `cargo fmt`. Edit files with Edit and Write tools only.

## Test devices and assertions

- Take every test device from burn-stack's `test_device()` (fp16 under
  `dev-f16`), never from `Device::default()`. Dtype defaults are global, and the
  first tensor sets them for the process.
- Pass every float tolerance through `dtype_tol` (the fp32 value stays exact).
- Compare values that can grow large with `max_rel_diff`.
- Read tensors back to the host with `try_into_vec_as`, not `try_to_vec`.

## Docs and prose

- Load the `asd-ste100` skill before writing code comments, rustdoc or Markdown
  docs, and write in its style.
- Write every local path in a repo file relative to the repo.
- Use the terms of `GLOSSARY.md` and `../burn-stack/GLOSSARY.md`. `_Avoid_`
  applies to our own words. A doc can use a source word in quotes or backticks
  when it cites that source (ADR-0008).
- Describe the code as it works now. Delete changelog prose where you find it:
  old states beside the current state, "verified by", dates and PR history.
- Update `docs/file-map.md` in any change that adds, deletes or renames a listed
  file or directory.
- Keep names and docs in sync in the same change. A rename of an identifier
  updates comments, messages, READMEs, `info/`, `GLOSSARY.md` and ADRs. A term
  change renames every matching identifier.
- Add new domain terms to `GLOSSARY.md` through
  `/mattpocock-skills:domain-modeling`. Record architectural trade-offs in
  `docs/adr/`, and put mechanisms and math in file module headers.
