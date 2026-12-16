#!/usr/bin/env bash
# usage: run_b1_smoke.sh [cfg ...]   (default: the 3 batch-1 arms)
# Batch-1 VRAM smoke on the local GPU: 150 steps of each arm, fresh, with
# `--profile 50 --chunk-log 10`. It measures the peak VRAM of the early
# low-alpha (`alphas=0.03/0.01`) collapse and overshoot before the 3230-step
# screens (run_b1_screen.sh). A failed arm (e.g. `VRAM LIMIT`) does not stop
# the next arm. Pass: max `peak` of the `prof` lines + ~140 MiB of CUDA context
# < 3600 MiB. If a beefmain arm peaks near `--max-vram 3750`, regenerate it
# with `mV=12`.
# The arms (gen.py args = cfg/<cfg>/args.txt, all from cfg/s2-heavy-s0-v3):
# - s2-n42-a003 (996,683 params): v3 with `N=4/2 alphas=0.03/0.01`.
# - s2-n42-a003-beefmain (994,755): also `mV=15 mr=64 mp=32 mrf=0.0625`
#   (Main only, Stage 0 and Stage 1 = v3).
# - s2-n32-a003-beefmain (994,755): the same with `N=3/2`.
# Foreground script: launch it with nohup … & (see ORIENTATION.md).
set -uo pipefail
cd "$(dirname "$0")"
source ./args.sh
arms=(s2-n42-a003 s2-n42-a003-beefmain s2-n32-a003-beefmain)
[ $# -gt 0 ] && arms=("$@")
split_args -- --ssd-path recalc --ssd-chunk-len 32 --profile 50 --chunk-log 10
for cfg in "${arms[@]}"; do
  dir=runs/$cfg-smoke
  [ -e "$dir" ] && { echo "exists: $dir (skipped)"; continue; }
  mkdir -p "$dir"
  stamp "$dir"
  echo "=== START smoke $cfg $(date -Is) [$(bin_tag)]"
  echo "== $(date -Is) run_b1_smoke.sh $cfg -b 150 ${ex[*]} [$(bin_tag)]" >> "$dir/stdout.log"
  bin/hn-cuda --training -a "$dir" -c "cfg/$cfg/training_config.json" -m "cfg/$cfg/model_config.json" \
    -b 150 --valid-every 0 --checkpoint-every 0 --valid-batches 1 "${app[@]}" -- "${ex[@]}" \
    >> "$dir/stdout.log" 2>&1
  rc=$?
  echo "=== DONE smoke $cfg rc=$rc $(date -Is)"
  peak=$(grep -o 'peak [0-9.]*' "$dir/stdout.log" | awk '$2 > m { m = $2 } END { print m + 0 }')
  echo "    max prof peak: $peak MB (+ ~140 MiB of CUDA context)"
  grep -m1 'VRAM LIMIT' "$dir/stdout.log" || true
  grep '^chunks@' "$dir/stdout.log" || true
done
