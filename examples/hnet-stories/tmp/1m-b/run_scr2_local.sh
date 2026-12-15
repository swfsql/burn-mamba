#!/usr/bin/env bash
# scr2 (local RTX 2060): 3230-step (2630 + 600 decay leaf) screens for 2 top candidates.
set -uo pipefail
cd "$(dirname "$0")"

ARMS=(
  scr2-s2-d128-q125-n15
  scr2-s1-d144-q125-V7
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
