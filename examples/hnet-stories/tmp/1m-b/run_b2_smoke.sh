#!/usr/bin/env bash
# usage: run_b2_smoke.sh [cfg ...]   (default: the 4 batch-2 arms)
# Batch-2 VRAM smoke on the local GPU: 150 steps of each arm, fresh, with
# `--profile 50 --chunk-log 10`. A failed arm (e.g. `VRAM LIMIT`) does not stop
# the next arm. Pass: max `peak` of the `prof` lines + ~140 MiB of CUDA context
# < 3600 MiB.
# The arms (gen.py args = cfg/<cfg>/args.txt), all `s2-n42-a003` with
# `rkind=MlpPredictor` on both stages (N=4/2, alphas=0.03/0.01):
# - s2-n42-a003-mlp (980,299 params): that change only.
# - s2-n42-a003-mlp-asymdec (980,831): also `dec=2/1`, Main `mL=3 mV=5` to
#   `mL=2 mV=6`.
# - s2-n42-a003-mlp-s0enc2 (980,831): also `enc=2/1`, Main `mL=2 mV=6`.
# - s2-n42-a03to003-mlp (980,299): `alphas=0.3/0.01`, cosine anneal of α₀ to
#   0.03 over steps 300..1500 (150 smoke steps stay at α₀=0.3).
# Foreground script: launch it with nohup … & (see ORIENTATION.md).
set -uo pipefail
cd "$(dirname "$0")"
source ./args.sh
arms=(s2-n42-a003-mlp s2-n42-a003-mlp-asymdec s2-n42-a003-mlp-s0enc2 s2-n42-a03to003-mlp)
[ $# -gt 0 ] && arms=("$@")
split_args -- --ssd-path recalc --ssd-chunk-len 32 --profile 50 --chunk-log 10
for cfg in "${arms[@]}"; do
  dir=runs/$cfg-smoke
  [ -e "$dir" ] && { echo "exists: $dir (skipped)"; continue; }
  mkdir -p "$dir"
  stamp "$dir"
  echo "=== START smoke $cfg $(date -Is) [$(bin_tag)]"
  echo "== $(date -Is) run_b2_smoke.sh $cfg -b 150 ${ex[*]} [$(bin_tag)]" >> "$dir/stdout.log"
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
