#!/usr/bin/env bash
# Resume of the local `s2-heavy-s0-v3` ladder after the cancelled session.
# Done before: 3230 leaf, the 4630 trunk (runs/s2-heavy-s0-v3-5630).
# The 5630 leaf (runs/s2-heavy-s0-v3-5630-d) was cancelled at step 5053 of 5630.
# Step 1: redo that leaf as runs/s2-heavy-s0-v3-5630-d2 (same decay config
#   cfg/dec-s2-heavy-s0-v3-5630, D=900, 1000 steps, as extend.sh phase 2).
# Step 2..: the rest of the ladder (9600, 14400) from the 4630 trunk.
set -uo pipefail
cd "$(dirname "$0")"
source ./args.sh

COMMON_EX=(--ssd-path recalc --ssd-chunk-len 32 --profile 500 --chunk-log 50)

run_one() {
  local tag=$1
  shift
  echo "=== START $tag $(date -Is) ==="
  "$@"
  local rc=$?
  echo "=== DONE $tag rc=$rc $(date -Is) ==="
  return "$rc"
}

leaf_5630() {
  local dir=runs/s2-heavy-s0-v3-5630-d2
  [ -e "$dir" ] && { echo "exists: $dir"; return 1; }
  cp -r runs/s2-heavy-s0-v3-5630 "$dir"
  stamp "$dir"
  split_args -- "${COMMON_EX[@]}"
  echo "== $(date -Is) resume leaf 5630 -> $dir D=900 N2=1000 [$(bin_tag)]" >> "$dir/stdout.log"
  bin/hn-cuda --training --resume -a "$dir" -c cfg/dec-s2-heavy-s0-v3-5630/training_config.json \
    -b 1000 --valid-every 0 --checkpoint-every 0 --valid-batches 1 \
    -- "${ex[@]}" >> "$dir/stdout.log" 2>&1
}

run_one "s2-heavy-s0-v3 5630 leaf" leaf_5630 || exit $?
python3 summ.py s2-heavy-s0-v3-5630-d2
./cprobe.sh s2-heavy-s0-v3-5630-d2 >> runs/s2-heavy-s0-v3-5630-d2/cprobe.txt 2>&1 || true

run_one "s2-heavy-s0-v3 9600" ./extend.sh s2-heavy-s0-v3-5630 s2-heavy-s0-v3-9600 3370 1600 \
  -- "${COMMON_EX[@]}" || exit $?
python3 summ.py s2-heavy-s0-v3-9600-d
./cprobe.sh s2-heavy-s0-v3-9600-d >> runs/s2-heavy-s0-v3-9600-d/cprobe.txt 2>&1 || true

run_one "s2-heavy-s0-v3 14400" ./extend.sh s2-heavy-s0-v3-9600 s2-heavy-s0-v3-14400 4000 2400 \
  -- "${COMMON_EX[@]}" || exit $?
python3 summ.py s2-heavy-s0-v3-14400-d
./cprobe.sh s2-heavy-s0-v3-14400-d >> runs/s2-heavy-s0-v3-14400-d/cprobe.txt 2>&1 || true
