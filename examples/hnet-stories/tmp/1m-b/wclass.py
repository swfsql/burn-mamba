#!/usr/bin/env python3
"""Word-level view of chunk cuts: common words against new words, and the
cuts inside each new word over its mentions (the Fig-11 test).

usage: wclass.py <cprobe.txt>...      (chunk-probe logs of hnet-stories)
       wclass.py --cartesia <md>      (the `New words` block of Cartesia's
                                      data/chunks/in-context.md, calibration)

A cut mark (`│` stage 1, `┆` stage 0 only) follows the last character of a
chunk (End mode, the mark of Cartesia's H-Net). A cut is inside a word when
it follows a letter of the word that is not its last letter. A first-letter
cut (`b│orvexila`) is inside. A new word is a name of the probe (the
`name=` lines), or one of NEW_WORDS with --cartesia. The other words are
common words.

Prints, for each file:
- common words: the share with a stage-0 or stage-1 cut inside, and the
  mean cuts inside per word,
- new words: the cuts inside at each mention (stage 0 counts both marks,
  stage 1 counts `│`), summed over the new words of the file.

A Cartesia-like model keeps most common words whole, splits a new word at
its first mention, and has fewer cuts at later mentions.
"""
import re
import sys

S1, S0 = "│", "┆"
NEW_WORDS = {"borvexila", "mipralune", "velnorith"}
# The made-up words of `--chunk-probe` (the names of the validation stories
# and Lily are not new to the model, so they count as common words).
MADE_UP = {"borvexila", "mipralune", "velnorith", "krixel", "zorbly", "vantrell", "glimmerfen"}


def words(seg):
    """[(word, [cut after each char: '', S0 or S1])] for a segmented text."""
    chars, cuts = [], []
    for ch in seg:
        if ch in (S1, S0):
            if cuts:
                cuts[-1] = ch
        else:
            chars.append(ch)
            cuts.append("")
    out, cur = [], []
    for ch, cut in zip(chars, cuts):
        if ch.isalpha() or (ch == "'" and cur):
            cur.append((ch, cut))
        elif cur:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return [("".join(c for c, _ in w).lower(), [k for _, k in w]) for w in out]


def inside(cuts):
    s0 = sum(1 for k in cuts[:-1] if k)
    s1 = sum(1 for k in cuts[:-1] if k == S1)
    return s0, s1


def report(label, segs, new, units=()):
    common = [0, 0, 0, 0]  # words, words with a cut inside, s0 cuts, s1 cuts
    per = {}  # (story, new word) -> [(s0, s1) per mention]
    for story, seg in segs:
        for w, cuts in words(seg):
            s0, s1 = inside(cuts)
            if w in new:
                per.setdefault((story, w), []).append((s0, s1))
            else:
                common[0] += 1
                common[1] += s0 > 0
                common[2] += s0
                common[3] += s1
    n = max(1, common[0])
    print(f"## {label}")
    print(f"  common words: {common[0]}, {100 * common[1] / n:.1f}% with a cut inside, "
          f"cuts inside per word s0 {common[2] / n:.2f} s1 {common[3] / n:.2f}")
    for (story, w), m in sorted(per.items()):
        print(f"  {story[:24]:24s} {w:12s} s0 {[a for a, _ in m]}  s1 {[b for _, b in m]}")
    for line in units:
        print(f"  {line}")
    k = max((len(m) for m in per.values()), default=0)
    tot = [(sum(m[i][0] for m in per.values() if len(m) > i), sum(1 for m in per.values() if len(m) > i))
           for i in range(k)]
    means = [a / max(1, b) for a, b in tot[:6]]
    print("  new words, mean s0 cuts inside by mention (first 6): " + " ".join(f"{x:.2f}" for x in means))
    if means:
        print(f"  selectivity (new@1 / common s0): {means[0] / max(0.01, common[2] / n):.1f}x, "
              f"merge (mention 1 -> last of the 6): {means[0]:.2f} -> {means[-1]:.2f}")


def cprobe(path):
    segs, units, story = [], [], None
    for line in open(path):
        line = line.rstrip("\n")
        if line.startswith("=== chunk-probe:"):
            story = line[len("=== chunk-probe: "):].split(" (")[0]
            continue
        if story is not None and not segs or (segs and story != segs[-1][0] and story is not None):
            segs.append((story, line))
            continue
        if line.strip().startswith("per unit:") and story and story.startswith(("cartesia_order", "ts_blue_bird")):
            units.append(f"{story}: {line.strip()}")
    report(path, segs, MADE_UP, units)


def cartesia(path):
    text = open(path).read()
    block = text.split("## New words", 1)[1].split("New H-Net", 1)[1].split("```text", 1)[1].split("```", 1)[0]
    report(f"{path} (New words, Cartesia H-Net)",
           [(f"cartesia#{i}", s) for i, s in enumerate(block.splitlines())], NEW_WORDS)


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        sys.exit(__doc__)
    if args[0] == "--cartesia":
        cartesia(args[1])
    else:
        for p in args:
            cprobe(p)
