#!/usr/bin/env bash
# scr1: 3230-step (2630 + 600 decay leaf) screens for top 4 <1M H-Net candidates.
# Baselines at 3230: flat h16-V7u = 0.8602 (0.8644/0.8559), old LH-Net R-N125 = 0.8589 (0.8625/0.8552).
set -uo pipefail
cd "$(dirname "$0")"

ARMS=(
  scr1-s2-q4-n252
  scr1-s1-n125-end
  scr1-s2-q4-n22
  scr1-s1-q4-n15
)

for name in "${ARMS[@]}"; do
  if [ -e "runs/$name-d" ]; then
    echo "=== SKIP $name (exists) ==="
    continue
  fi
  echo "=== START SCREEN $name $(date -Is) ==="
  ./screen.sh "$name" "$name" 2630 600 \
    -- --ssd-path recalc --ssd-chunk-len 32 --profile 200 --chunk-log 10
  rc=$?
  echo "=== EXIT SCREEN $name rc=$rc $(date -Is) ==="
  if [ "$rc" -eq 0 ]; then
    python3 summ.py "$name-d"
    grep "^prof n=" "runs/$name/stdout.log" | tail -n 2
    ./cprobe.sh "$name-d" >> "runs/$name-d/cprobe.txt" 2>&1 || true
    head -n 35 "runs/$name-d/cprobe.txt"
  else
    tail -n 20 "runs/$name/stdout.log" || true
    tail -n 20 "runs/$name-d/stdout.log" 2>/dev/null || true
  fi
  echo "=== DONE SCREEN $name $(date -Is) ==="
done
