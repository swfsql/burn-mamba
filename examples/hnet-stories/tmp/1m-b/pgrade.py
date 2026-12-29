"""Mean Stage-0 boundary probability over the interior characters of each
mention (no first char, no last char), for each name of a cprobe.txt.

usage: python3 pgrade.py <cprobe.txt>...

A Cartesia-like router lowers these values (fewer cuts) over the mentions of
a repeated new name. A flat row means that the router ignores the repetition.
"""
import os
import re
import sys

for path in sys.argv[1:]:
    print("##", os.path.basename(os.path.dirname(path)) or path)
    name, rows = None, []
    for line in open(path):
        m = re.match(r"\s+name=(.*):$", line)
        if m:
            name, rows = m.group(1), []
            continue
        m = re.match(r"\s+occ#\d+ .*\[(.*)\]\s*$", line)
        if m and name:
            ps = [float(t.split(":")[-1].split("/")[0]) for t in m.group(1).split(" ") if ":" in t]
            rows.append(sum(ps[1:-1]) / max(1, len(ps) - 2))
        if line.strip().startswith("per occurrence") and name:
            print(f"  {name:30s} " + " ".join(f"{x:.3f}" for x in rows))
            name = None
