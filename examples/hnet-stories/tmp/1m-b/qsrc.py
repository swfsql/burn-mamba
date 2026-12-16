#!/usr/bin/env python3
"""The jobs, the source runs and the corpus caches of a queue file
(kaggle/kqueue.txt style).

usage: qsrc.py <queue-file>          — prints the source runs, one per line.
       qsrc.py --caches <queue-file> — prints the corpus text caches that the
                                       probe steps read, one per line.

A queue file has one job per line. Lines that start with `#` and blank lines
do not count. A job is one or more steps, joined with `&&`, `||`, `;`, `|`
or `&`. A step is one command. Shell redirects (`>`, `>>`, `2>&1`, …) and
their targets are not arguments. The run of a step is its first positional
argument, after the options of the script (getopts strings in OPTIONS):
- `./screen.sh <run> …` makes runs/<run> and runs/<run>-d.
- `./extend.sh` / `./branch.sh <src> <new> …` read runs/<src> and make
  runs/<new> and runs/<new>-d.
- `./infer.sh <run> …`, `./cprobe.sh <run> …`, `./long.sh [-g] [-t] [-b N]
  [-r root] <run>` and `./ctx.sh [-g] [-n N] [-b N] [-r root] <run>` read
  runs/<run>.

The source runs are the runs that a step reads and that no step of the queue
makes. A host that runs the queue needs a copy of each one (kaggle/kpush.sh,
colab/qpush.py, lqueue.sh). A run argument with a `/` is a directory (for
example snap/<run>/<step>), not a run name, so it is not a source run.
"""
import re
import shlex
import sys

# The getopts option string of each script whose run is its first positional
# argument (`x:` takes a value).
OPTIONS = {
    "./screen.sh": "", "./extend.sh": "", "./branch.sh": "", "./infer.sh": "",
    "./cprobe.sh": "", "./long.sh": "gtb:r:", "./ctx.sh": "gn:b:r:",
}
MAKERS_1 = ("./screen.sh",)
MAKERS_2 = ("./extend.sh", "./branch.sh")
READERS_1 = ("./extend.sh", "./branch.sh", "./infer.sh", "./cprobe.sh", "./long.sh", "./ctx.sh")
SEPARATORS = {"&&", "||", ";", "|", "&"}
REDIRECTS = {">", ">>", "<", "<<", ">&", "&>", ">|", "<&"}
# A file descriptor number: digits at the start of a word that touch `<`/`>`.
FD_NUMBER = re.compile(r"(?:(?<=\s)|^)\d+(?=[<>])")
# The validation stories of the whole split (`Split::Valid.capacity()` in
# burn-stack): `--chunk-probe` (validation probe) and `--long-stories` read
# its text cache.
VALID_SPLIT = 10_000
# The validation stories of the training configs (`vstories` of gen.py): the
# default of `ctx.sh -n`.
VALID_STORIES = 256


def jobs(path):
    """The job lines of the queue file at `path`."""
    lines = open(path).read().splitlines()
    return [line for line in lines if line.strip() and not line.startswith("#")]


def steps(line):
    """The steps of one job line: the words of each command, without the
    redirects and their targets."""
    # A file descriptor number touches its operator (`2>&1`, `0>>f`). In
    # `--x 0 >> f` the `0` is an argument. shlex drops the spaces, so the
    # numbers go first.
    line = FD_NUMBER.sub("", line)
    lex = shlex.shlex(line, posix=True, punctuation_chars=True)
    lex.whitespace_split = True
    out, words = [], []
    for token in lex:
        if token in SEPARATORS:
            out.append(words)
            words = []
        else:
            words.append(token)
    out.append(words)
    return [strip_redirects(w) for w in out if w]


def strip_redirects(words):
    """`words` without each redirect operator and its target."""
    out, skip = [], False
    for w in words:
        if skip:
            skip = False
        elif w in REDIRECTS:
            skip = True
        else:
            out.append(w)
    return out


def positionals(args, optstring):
    """The positional arguments of `args` after the options of `optstring`
    (getopts rules: grouped flags, `-bVALUE` or `-b VALUE`, `--` ends the
    options)."""
    valued = {c for c, n in zip(optstring, optstring[1:] + " ") if n == ":"}
    k = 0
    while k < len(args):
        a = args[k]
        if a == "--":
            k += 1
            break
        if not a.startswith("-") or a == "-":
            break
        for j, c in enumerate(a[1:], start=1):
            if c in valued:
                if j == len(a) - 1:
                    k += 1  # the value is the next word
                break
        k += 1
    return args[k:]


def option(args, optstring, flag):
    """The value of option `-flag` in `args` (`None` if not given)."""
    valued = {c for c, n in zip(optstring, optstring[1:] + " ") if n == ":"}
    value = None
    k = 0
    while k < len(args) and args[k].startswith("-") and args[k] not in ("-", "--"):
        a = args[k]
        for j, c in enumerate(a[1:], start=1):
            if c in valued:
                v = a[j + 1:] or (args[k + 1] if k + 1 < len(args) else "")
                if c == flag:
                    value = v
                if j == len(a) - 1:
                    k += 1
                break
        k += 1
    return value


def run_name(word):
    """`word` if it names a run (runs/<word>), else `None`."""
    return word if word and "/" not in word else None


def sources(lines):
    """The source runs of the job `lines`, sorted."""
    reads, makes = set(), set()
    for line in lines:
        for w in steps(line):
            if w[0] not in OPTIONS:
                continue
            pos = positionals(w[1:], OPTIONS[w[0]])
            if w[0] in MAKERS_1 and pos and run_name(pos[0]):
                makes |= {pos[0], pos[0] + "-d"}
            if w[0] in MAKERS_2 and len(pos) > 1 and run_name(pos[1]):
                makes |= {pos[1], pos[1] + "-d"}
            if w[0] in READERS_1 and pos and run_name(pos[0]):
                reads.add(pos[0])
    return sorted(reads - makes)


def caches(lines):
    """The corpus text caches (`valid-<n>-cased.txt`) that the probe steps of
    the job `lines` read, sorted. The training steps read the caches of their
    configs, which this does not list.
    - `./cprobe.sh` reads the whole validation split, unless it passes
      `--chunk-probe-valid 0`.
    - `./long.sh` reads the whole validation split.
    - `./ctx.sh -n N` reads the first N stories (default VALID_STORIES)."""
    out = set()
    for line in lines:
        for w in steps(line):
            if w[0] == "./cprobe.sh":
                flags = w[2:]
                off = any(
                    (a == "--chunk-probe-valid" and k + 1 < len(flags) and flags[k + 1] == "0")
                    or a == "--chunk-probe-valid=0"
                    for k, a in enumerate(flags)
                )
                if not off:
                    out.add(f"valid-{VALID_SPLIT}-cased.txt")
            elif w[0] == "./long.sh":
                out.add(f"valid-{VALID_SPLIT}-cased.txt")
            elif w[0] == "./ctx.sh":
                n = option(w[1:], OPTIONS["./ctx.sh"], "n") or VALID_STORIES
                out.add(f"valid-{n}-cased.txt")
    return sorted(out)


if __name__ == "__main__":
    if sys.argv[1] == "--caches":
        print("\n".join(caches(jobs(sys.argv[2]))))
    else:
        print("\n".join(sources(jobs(sys.argv[1]))))
