#!/usr/bin/env bash
# usage: run_b1_screen.sh [cfg ...]   (default: the 3 batch-1 arms)
# Batch-1 3230-step screens on the local GPU: each arm runs the 2630-step
# trunk (runs/<cfg>) and the 600-step cosine decay leaf (runs/<cfg>-d), with
# `--chunk-log 10` on both, so the logs show the full Stage-1 collapse and
# recovery curve under the low `alphas=0.03/0.01`. Then summ.py and cprobe.sh
# run on each `-d` leaf (cprobe.txt in the leaf). A failed arm does not stop
# the next arm. Run run_b1_smoke.sh first (the VRAM gate).
# The arms (gen.py args = cfg/<cfg>/args.txt, all from cfg/s2-heavy-s0-v3):
# - s2-n42-a003 (996,683 params): v3 with `N=4/2 alphas=0.03/0.01`.
# - s2-n42-a003-beefmain (994,755): also `mV=15 mr=64 mp=32 mrf=0.0625`
#   (Main only, Stage 0 and Stage 1 = v3).
# - s2-n32-a003-beefmain (994,755): the same with `N=3/2`.
# Foreground script: launch it with nohup … & (see ORIENTATION.md).
set -uo pipefail
cd "$(dirname "$0")"
arms=(s2-n42-a003 s2-n42-a003-beefmain s2-n32-a003-beefmain)
[ $# -gt 0 ] && arms=("$@")

run_one() {
  local tag=$1
  shift
  echo "=== START $tag $(date -Is) ==="
  "$@"
  local rc=$?
  echo "=== DONE $tag rc=$rc $(date -Is) ==="
  return "$rc"
}

for cfg in "${arms[@]}"; do
  run_one "$cfg 3230" ./screen.sh "$cfg" "$cfg" 2630 600 \
    -- --ssd-path recalc --ssd-chunk-len 32 --profile 500 --chunk-log 10 || continue
  python3 summ.py "$cfg-d" || true
  ./cprobe.sh "$cfg-d" >> "runs/$cfg-d/cprobe.txt" 2>&1 || true
  grep -E '^=== |per occurrence|per unit' "runs/$cfg-d/cprobe.txt" || true
done
