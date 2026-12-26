#!/usr/bin/env bash
# The check of this repo. CI runs it and skips the three steps that read this box:
# the host paths, the prose and the coverage.
#
# The coverage step is slow and takes much disk space, so it runs only on request.
# `--coverage`: run the coverage step. It gives the coverage alone.
# `--coverage-base BASE`: run the coverage step, and compare the working tree
# with BASE, a git revision or a report of `coverage.py --save`. A path is
# relative to the repo.
set -euo pipefail
cd "$(dirname "$0")/.."

coverage_base=""
run_coverage=0
while [ $# -gt 0 ]; do
    case "$1" in
        --coverage)
            run_coverage=1
            shift
            ;;
        --coverage-base)
            coverage_base="${2:?--coverage-base takes a git revision or a report}"
            run_coverage=1
            shift 2
            ;;
        *)
            echo "error: unknown argument \`$1\`." >&2
            exit 2
            ;;
    esac
done

# Run a cargo command. Fail when its output holds a warning.
no_warnings() {
    local output
    output="$("$@" 2>&1)" || {
        printf '%s\n' "$output" >&2
        return 1
    }
    printf '%s\n' "$output"
    if grep -q '^warning' <<<"$output"; then
        echo "error: \`$*\` gave the warnings above." >&2
        return 1
    fi
}

# Fail when a changed `.rs` or `.md` file has more hard STE violations than at
# the merge base with origin/main. A new file starts at zero. The linter is
# part of the `asd-ste100` skill.
#
# The step reads files under `.scratch/` with a relaxed 35-word cap and without
# `--enable history`. All other files use the strict 25-word cap and `--enable
# history`. It skips `tmp/` and `downloads/` directories, at any depth. In a
# `.rs` file, it reads the doc comments, the comments and the strings of the
# message calls. Examples of these calls are `panic!`, `expect`, `assert!` and
# `format!`.
check_prose() {
    local lint="${STE_LINT:-}"
    if [ -z "$lint" ]; then
        local candidate
        for candidate in \
            "$HOME/.gemini/config/skills/asd-ste100/scripts/ste-lint.py" \
            "$HOME/.claude/skills/asd-ste100/scripts/ste-lint.py"
        do
            if [ -f "$candidate" ]; then
                lint="$candidate"
                break
            fi
        done
    fi
    if [ -z "$lint" ] || [ ! -f "$lint" ]; then
        echo "note: this box has no ste-lint.py, so the prose check did not run." >&2
        return 0
    fi
    # Both sides of the compare and the report of a failure use the same options.
    hard_violations() {
        local target="$1"
        shift
        python3 "$lint" "$@" --summary --baseline 1000000 "$target" | awk 'NR == 2 { print $1 }'
    }
    local base old_dir file before after failed=0
    local -a lint_options
    base="$(git merge-base origin/main HEAD)"
    old_dir="$(mktemp -d)"
    while IFS= read -r file; do
        case "$file" in
            .scratch/*) lint_options=(--max-words 35 --parts docs,comments,messages) ;;
            *) lint_options=(--enable history --parts docs,comments,messages) ;;
        esac
        before=0
        if git cat-file -e "$base:$file" 2>/dev/null; then
            mkdir -p "$old_dir/$(dirname "$file")"
            git show "$base:$file" >"$old_dir/$file"
            before="$(hard_violations "$old_dir/$file" "${lint_options[@]}")"
        fi
        after="$(hard_violations "$file" "${lint_options[@]}")"
        if [ "$after" -gt "$before" ]; then
            echo "error: $file has $after hard STE violations. The merge base with origin/main has $before." >&2
            python3 "$lint" "${lint_options[@]}" "$file" >&2 || true
            failed=1
        fi
    done < <(
        {
            git diff --name-only --diff-filter=d "$base" -- '*.rs' '*.md'
            git ls-files --others --exclude-standard -- '*.rs' '*.md'
        } | grep -v -E '(^|/)(tmp|downloads)/' | sort -u
    )
    rm -rf "$old_dir"
    return "$failed"
}

# Report the coverage of `src/` by the lib tests, or compare it with
# `--coverage-base`, with the coverage script of burn-stack. It runs only with
# `--coverage` or `--coverage-base`. A box without that script or the coverage
# tools skips it.
check_coverage() {
    local script=../burn-stack/scripts/coverage.py
    if [ ! -f "$script" ]; then
        echo "note: this box has no $script, so the coverage did not run." >&2
        return 0
    fi
    if ! python3 "$script" --check-tools; then
        echo "note: this box has no coverage tools, so the coverage did not run." >&2
        return 0
    fi
    if [ -n "$coverage_base" ]; then
        python3 "$script" . --base "$coverage_base"
    else
        python3 "$script" .
    fi
}

if [ -z "${CI:-}" ]; then
    # This box gives the two roots, so this file names no path of a box.
    repo_root="/$(pwd | cut -d/ -f2)"
    home_root="/$(printf '%s' "$HOME" | cut -d/ -f2)"
    if git grep --untracked -n -I -E "(^|[^[:alnum:]_./-])($repo_root|$home_root)(/|\$)" -- . ':(exclude)tmp' ':(exclude)*/tmp' ':(exclude)*/downloads'; then
        echo "error: the lines above hold a host path. Write a path relative to the repo." >&2
        exit 1
    fi
    check_prose
fi

if git grep -n -E 'Device::default\(\)' -- src/; then
    echo "error: use burn-stack's test_device() instead of Device::default() in src/." >&2
    exit 1
fi
if git grep -n -E '\.try_to_vec\(' -- src/; then
    echo "error: use try_into_vec_as instead of try_to_vec in src/." >&2
    exit 1
fi

python3 scripts/compare_reports.py --selftest
python3 scripts/kernels_report.py --selftest

no_warnings cargo check
for family in mamba1 mamba2 mamba3 softmax-attention; do
    no_warnings cargo check --no-default-features --features "$family,backend-flex"
    # The dev-dependencies change the features of a test build.
    no_warnings cargo check --tests --no-default-features --features "$family,backend-flex"
done
cargo test --lib -- --test-threads=1
if [ "$run_coverage" -eq 1 ]; then
    check_coverage
fi
cargo test --examples -j 1 -- --test-threads=1
# The deployed docs hold the private items. The public docs run last, so
# `target/doc` keeps them.
no_warnings cargo doc --all --no-deps --document-private-items
no_warnings cargo doc --all --no-deps
