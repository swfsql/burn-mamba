#!/usr/bin/env bash
# ab5: 600-step Cartesia 2-stage + wide 1-stage architecture/router/Q4D/CAB diagnostic.
set -uo pipefail
cd "$(dirname "$0")"

ARMS=(
  ab5-s2c-dmlp
  ab5-s2c-dmlp-c2d
  ab5-s2c-dmlp-cab
  ab5-s2c-scos
  ab5-s2c-n22
  ab5-s1-n2-wide
)

for name in "${ARMS[@]}"; do
  dir="runs/$name"
  if [ -e "$dir" ]; then
    echo "=== SKIP $name (exists) ==="
    continue
  fi
  echo "=== START $name $(date -Is) ==="
  mkdir -p "$dir"
  source ./args.sh
  stamp "$dir"
  bin/hn-cuda --training -a "$dir" \
    -c "cfg/$name/training_config.json" \
    -m "cfg/$name/model_config.json" \
    -b 600 --valid-every 0 --checkpoint-every 0 --valid-batches 1 \
    -- --ssd-path recalc --ssd-chunk-len 32 --grad-checkpointing \
    --max-vram 3750 --vram-cleanup-every 1 --profile 100 --chunk-log 10 \
    > "$dir/stdout.log" 2>&1
  rc=$?
  echo "=== EXIT $name rc=$rc $(date -Is) ==="
  if [ "$rc" -eq 0 ]; then
    python3 summ.py "$name"
    grep "^prof n=" "$dir/stdout.log" | tail -n 2
    ./cprobe.sh "$name" > "$dir/cprobe.txt" 2>&1 || true
  else
    tail -n 15 "$dir/stdout.log"
  fi
  echo "=== DONE $name $(date -Is) ==="
done
