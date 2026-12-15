#!/usr/bin/env bash
# Local RTX 2060 full 14,400-step ladder for `s2-heavy-s0-v3`
# (996,683 params, d=128/128/128, UNTIED InProjTail on Stage 0 & 1 for 2-layer
#  induction heads, all-Q4D across Stage 0/1/Main, r=96/64/48, N=2/2, DeltaMlp, gd=1).
set -uo pipefail
cd "$(dirname "$0")"

run_one() {
  local tag=$1
  shift
  echo "=== START $tag $(date -Is) ==="
  "$@"
  local rc=$?
  echo "=== DONE $tag rc=$rc $(date -Is) ==="
  return "$rc"
}

run_one "s2-heavy-s0-v3 3230" ./screen.sh s2-heavy-s0-v3 s2-heavy-s0-v3 2630 600 \
  -- --ssd-path recalc --ssd-chunk-len 32 --profile 500 --chunk-log 10 || exit $?
python3 summ.py s2-heavy-s0-v3-d
./cprobe.sh s2-heavy-s0-v3-d >> runs/s2-heavy-s0-v3-d/cprobe.txt 2>&1 || true
head -n 45 runs/s2-heavy-s0-v3-d/cprobe.txt

run_one "s2-heavy-s0-v3 5630" ./extend.sh s2-heavy-s0-v3 s2-heavy-s0-v3-5630 2000 1000 \
  -- --ssd-path recalc --ssd-chunk-len 32 --profile 500 --chunk-log 50 || exit $?
python3 summ.py s2-heavy-s0-v3-5630-d
./cprobe.sh s2-heavy-s0-v3-5630-d >> runs/s2-heavy-s0-v3-5630-d/cprobe.txt 2>&1 || true
head -n 45 runs/s2-heavy-s0-v3-5630-d/cprobe.txt

run_one "s2-heavy-s0-v3 9600" ./extend.sh s2-heavy-s0-v3-5630 s2-heavy-s0-v3-9600 3370 1600 \
  -- --ssd-path recalc --ssd-chunk-len 32 --profile 500 --chunk-log 50 || exit $?
python3 summ.py s2-heavy-s0-v3-9600-d
./cprobe.sh s2-heavy-s0-v3-9600-d >> runs/s2-heavy-s0-v3-9600-d/cprobe.txt 2>&1 || true
head -n 45 runs/s2-heavy-s0-v3-9600-d/cprobe.txt

run_one "s2-heavy-s0-v3 14400" ./extend.sh s2-heavy-s0-v3-9600 s2-heavy-s0-v3-14400 4000 2400 \
  -- --ssd-path recalc --ssd-chunk-len 32 --profile 500 --chunk-log 50 || exit $?
python3 summ.py s2-heavy-s0-v3-14400-d
./cprobe.sh s2-heavy-s0-v3-14400-d >> runs/s2-heavy-s0-v3-14400-d/cprobe.txt 2>&1 || true
head -n 45 runs/s2-heavy-s0-v3-14400-d/cprobe.txt
