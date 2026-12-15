#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ./args.sh
for cfg in ab4-r125-start ab4-r125-end ab4-s1-n3-end ab4-s2-d112-end; do
  dir=runs/$cfg
  [ -e "$dir" ] && { echo "skip existing $dir"; continue; }
  mkdir -p "$dir"
  stamp "$dir"
  echo "=== START $cfg $(date -Is) ==="
  bin/hn-cuda --training -a "$dir" -c "cfg/$cfg/training_config.json" \
    -m "cfg/$cfg/model_config.json" -b 600 --valid-every 0 --checkpoint-every 0 \
    --valid-batches 28 -- --ssd-path recalc --ssd-chunk-len 32 --chunk-log 10 \
    --profile 100 --grad-checkpointing --max-vram 3750 --vram-cleanup-every 1 \
    >> "$dir/stdout.log" 2>&1 || { echo "FAIL $cfg"; tail -n 10 "$dir/stdout.log"; continue; }
  python3 summ.py "$cfg"
  grep "^prof " "$dir/stdout.log" | tail -n 2
  ./cprobe.sh "$cfg" > "$dir/cprobe.txt" 2>&1 || true
  echo "=== DONE $cfg $(date -Is) ==="
done
