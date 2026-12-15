#!/usr/bin/env bash
# Long-stories and recall probes for the two finished 14400 leaves that have none yet.
set -uo pipefail
cd "$(dirname "$0")"
for r in s1-r128-q0625-mgr1-s1-14400-d s2-heavy-s0-v3-14400-d; do
  echo "=== long $r $(date -Is)"
  ./long.sh -g "$r" >> long.txt 2>&1
  echo "=== ctx $r $(date -Is)"
  ./ctx.sh -g -n 2048 "$r" >> ctx.txt 2>&1
done
echo "=== probes done $(date -Is)" >> probes_14400.log
