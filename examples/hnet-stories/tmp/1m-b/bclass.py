"""Classify the Stage-0 boundaries of a cprobe.txt (the marked text line after
each `=== chunk-probe:` header). End mode: a mark follows the last kept char.

usage: bclass.py <cprobe.txt> [...]

Classes (by the chars before / after the cut):
- eager  `word␣│`: the cut follows a space.
- pre    `word│␣`: the cut precedes a space (the word end, space not kept).
- look   `␣w│ord`: the cut follows the first letter of a word (lookahead).
- mid    another cut inside a word.
- punct  a cut next to punctuation or a newline (not a space).
"""
import re
import sys

MARKS = "┆│"
# `--s1`: count only the Stage-1 cuts (`│`, a cut of both stages).
CUT = "│" if "--s1" in sys.argv else MARKS


def classify(text):
    chars, cuts = [], []
    for ch in text:
        if ch in MARKS:
            if chars and ch in CUT:
                cuts.append(len(chars))
        else:
            chars.append(ch)
    s = "".join(chars)
    out = {"eager": 0, "pre": 0, "look": 0, "mid": 0, "punct": 0}
    for i in cuts:
        a = s[i - 1] if i > 0 else ""
        b = s[i] if i < len(s) else ""
        if a == " ":
            out["eager"] += 1
        elif b == " ":
            out["pre"] += 1
        elif a.isalpha() and b.isalpha():
            first = i - 2 < 0 or not s[i - 2].isalpha()
            out["look" if first else "mid"] += 1
        else:
            out["punct"] += 1
    return out


for path in [a for a in sys.argv[1:] if a != "--s1"]:
    lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    total = {"eager": 0, "pre": 0, "look": 0, "mid": 0, "punct": 0}
    for k, line in enumerate(lines):
        if line.startswith("=== chunk-probe:") and k + 1 < len(lines):
            text = lines[k + 1].replace("⏎", "\n")
            for key, n in classify(text).items():
                total[key] += n
    n = sum(total.values()) or 1
    pct = "  ".join(f"{key} {100 * v / n:4.1f}%" for key, v in total.items())
    print(f"{path}: n={n}  {pct}")
