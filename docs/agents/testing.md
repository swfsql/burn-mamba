# Test seams

`/mattpocock-skills:to-spec` and `/mattpocock-skills:tdd` agree the test seams of a change with the user. Propose seams from this table first. Propose a new seam only when no row fits the change.

| Seam | Tests | Catches | Misses |
|---|---|---|---|
| Form agreement (ADR-0007) | `ssd_path/tests.rs` of each SSD directory, `src/mamba3/single_ssd/single_ssd/tests.rs` | A fast form that differs from its simple form in outputs, final caches or gradients | A bug that all forms share |
| Forward/step parity | The `tests.rs` of `src/mamba1/mamba1/`, `src/mamba2/mamba2/`, `src/mamba3/double_ssd/double_ssd/`, `src/mamba3/single_ssd/single_ssd/` and `src/mamba3/product/`, and `src/family/tests/hybrid.rs` (a whole hybrid network and a whole hybrid H-Net) | A forward and a step that disagree, and an error in the cache | A bug that both calls share |
| Mechanism against its direct form | `src/mamba3/rotation/tests.rs`, `src/mamba3/single_ssd/token_band/tests.rs`, `src/mamba3/quat_scan/tests.rs`, `src/mamba3/helpers/tests.rs`, `src/mamba3/plant_frame/tests.rs`, `src/row_end/tests.rs`, `src/softmax_attention/tests.rs`, `src/padding/tests.rs` (the direct form of a padded batch is each row alone) | A factored or fast mechanism that differs from its direct computation | A wrong definition |
| Block contracts | `src/family/tests/block_contract.rs`: each block contract of burn-stack on each block setting, and each contract on `Block` on each bidirectional setting. `src/family/tests/optim.rs` tests the Muon specs that only the Mamba math sets. The other files of `src/family/tests/` test what only Mamba needs. Examples are the family enum, the configs, the reset alignment and the cache write-back of Mamba-3. | A block setting that breaks a contract, with a failure that names the contract and the setting. A change of the count of the Muon specs of a family. An enum that changes the outputs of its block, and a family mismatch that does not panic. | A container need that no contract states (the coverage report shows it), and a math error that the contracts do not show |
| Example data and hand-set solutions | `tests.rs` of each example, run with `cargo test --examples` | An error in the data of an example, or a hand-set solution that fails | Whether training finds a solution |

## Expected values

An expected value comes from a source outside the code under test:

- A closed form or a definition. Examples: the half-angle closed form in `src/mamba3/rotation/tests.rs`, and `prefix_sum_matches_the_definition` in `src/mamba3/helpers/tests.rs`.
- The float64 `numpy` check of an `info/` note, in `scripts/`. The test cites the note, as `src/mamba3/scan_options/tests.rs` does.

## A test that cannot fail first

A test fails first, before the change that it checks. A change of a signature can need the new code before the test compiles, so the test passes at its first run. Then break the new code once for each such test, and run the test. It must fail. Undo each break. The **Mutation result** under `## Comments` of the ticket gives each break and each test that it failed.

## Outside the seams

- A claim about training quality (for example, "this option learns faster") has no test seam. A run of an example answers it.
- The tests run on `flex`. A failure that only another backend shows needs a run on that backend.

## Coverage gate

Run coverage only when the user asks for it. The step is slow and takes much disk space.

`scripts/check.sh --coverage` runs `../burn-stack/scripts/coverage.py` on this crate. `scripts/check.sh` skips it by default. `--coverage-base` also turns it on. The script gives the line, branch and condition coverage of `src/` by the lib tests. A box without that script, `cargo-llvm-cov` or the nightly toolchain skips it with a note. When nightly has no `llvm-tools-preview`, the run installs it.

The "Coverage gate" section of `../burn-stack/docs/agents/testing.md` gives the rules of a coverage gate. From the root of this repo, save the report of a commit base with `python3 ../burn-stack/scripts/coverage.py . --revision BASE --save tmp/<ticket>/coverage-base.json`. A commit has no `[patch]`, so a commit base builds against its pin. After the change, run `./scripts/check.sh --coverage-base tmp/<ticket>/coverage-base.json`.

## Bench gates

A ticket can gate on the reports of `./bench.sh` and `./kernels.sh`. Only the user runs them.

A ticket with a bench gate states two values:

- `BASE`: the commit that holds the reports before the change.
- The changed cells: the cells that the change reaches, as globs of `section/case`. An example is `'train/mamba[23]*'`. Quote each glob, because the shell can expand it.

After the user runs the benches, run `scripts/compare_reports.py BASE --changed 'GLOB'...`. Copy its numbers into the **Bench result** of the ticket. Do not write another comparison script. When a ticket needs a comparison that the script does not give, change the script.

- A launch gate reads the `cuda` column of `kernels.md`. A count of that column is exact and repeatable.
- The `cuda + fusion + autotune` column can change between runs, because the tuner selects by time. `kernels.sh` runs it three times, and a cell `a–b` gives the lowest and the highest count. Two ranges that overlap show no change.
- A time gate compares the changed cells with the other cells. The change does not touch the other cells, so their change shows the noise of the run.
- To find the kernels that caused a change of a launch count, run `scripts/kernels_report.py diff`. It compares the last two runs of `./kernels.sh`, per kernel.
