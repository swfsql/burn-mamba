# Code review

The additions of this repo to `/mattpocock-skills:code-review`.

## What each agent receives

- **Standards agent:** `CODING_STANDARDS.md` plus the **Constraints** and **Names** sections of the ticket, when the ticket has them. A constraint of the ticket wins over a general rule of `CODING_STANDARDS.md` or `AGENTS.md`. For example, a ticket that keeps an identifier stops the rename rule for that identifier.
- **Both agents:** the results of the checks that already ran. `scripts/check.sh` covers the warnings, the doc links, the host paths and the rules of `ste-lint.py` (for example semicolons, sentence length and changelog phrasing). Its prose step reads each changed `.rs` and `.md` file outside `tmp/` and `downloads/`, with relaxed word limits under `.scratch/`. In a `.rs` file, it also reads the strings of the message calls, for example `panic!` and `expect`. A file fails when it has more hard findings than at the merge base with `origin/main`. Each agent uses these results as they are, and it reports what the checks cannot see.

## Review before the last commit

A ticket with a fixed list of commits holds the fixes of the review in its last commit. The diff of `/mattpocock-skills:code-review` ends at `HEAD`, so it does not show uncommitted work. Before the review:

1. Run `git add -N <path>` for each new file.
2. Give each agent the command `git diff <base>`, in place of `git diff <base>...HEAD`.

The review can start when `git diff <base> --stat` lists each changed file.
