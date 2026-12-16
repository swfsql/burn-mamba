#!/usr/bin/env python3
"""The jobs and the source runs of a queue file (kaggle/kqueue.txt style).

usage: qsrc.py <queue-file>   — prints the source runs, one per line.

A queue file has one job per line. Lines that start with `#` and blank lines
do not count. A job is one or more steps, joined with `&&` or `;`:
- `./screen.sh <run> …` makes runs/<run> and runs/<run>-d.
- `./extend.sh` / `./branch.sh <src> <new> …` read runs/<src> and make
  runs/<new> and runs/<new>-d.
- `./infer.sh` / `./cprobe.sh` / `./long.sh` / `./ctx.sh <run> …` read
  runs/<run>.

The source runs are the runs that a step reads and that no step of the queue
makes. A host that runs the queue needs a copy of each one (kaggle/kpush.sh,
colab/qpush.py).
"""
import re
import shlex
import sys

MAKERS_1 = ("./screen.sh",)
MAKERS_2 = ("./extend.sh", "./branch.sh")
READERS_1 = ("./extend.sh", "./branch.sh", "./infer.sh", "./cprobe.sh", "./long.sh", "./ctx.sh")


def jobs(path):
    """The job lines of the queue file at `path`."""
    lines = open(path).read().splitlines()
    return [line for line in lines if line.strip() and not line.startswith("#")]


def sources(lines):
    """The source runs of the job `lines`, sorted."""
    reads, makes = set(), set()
    for line in lines:
        for step in re.split(r"&&|;", line):
            w = shlex.split(step)
            if not w:
                continue
            if w[0] in MAKERS_1 and len(w) > 1:
                makes |= {w[1], w[1] + "-d"}
            if w[0] in MAKERS_2 and len(w) > 2:
                makes |= {w[2], w[2] + "-d"}
            if w[0] in READERS_1 and len(w) > 1:
                reads.add(w[1])
    return sorted(reads - makes)


if __name__ == "__main__":
    print("\n".join(sources(jobs(sys.argv[1]))))
