#!/usr/bin/env bash
# Seed-1 full milestone ladder for 1-stage champion `scr2-s1-d128-q125`
# (998,536 params, d=128/128, mL=5 Q4D 0.125, gd=1, DeltaMlp, End, N=1.25).
# Produces matched decay leaves at 3230, 5630, 9600, and 14400 steps.
set -uo pipefail
cd "$(dirname "$0")"

echo "=== START s1-champ-s1 3230 $(date -Is) ==="
./screen.sh s1-champ-s1-3230 s1-champ-s1 2630 600 \
  -- --ssd-path recalc --ssd-chunk-len 32 --profile 500 --chunk-log 50
rc=$?
echo "=== DONE s1-champ-s1 3230 rc=$rc $(date -Is) ==="
[ "$rc" -eq 0 ] || exit "$rc"
python3 summ.py s1-champ-s1-3230-d

echo "=== START s1-champ-s1 5630 $(date -Is) ==="
./extend.sh s1-champ-s1-3230 s1-champ-s1-5630 2000 1000 \
  -- --ssd-path recalc --ssd-chunk-len 32 --profile 500 --chunk-log 50
rc=$?
echo "=== DONE s1-champ-s1 5630 rc=$rc $(date -Is) ==="
[ "$rc" -eq 0 ] || exit "$rc"
python3 summ.py s1-champ-s1-5630-d

echo "=== START s1-champ-s1 9600 $(date -Is) ==="
./extend.sh s1-champ-s1-5630 s1-champ-s1-9600 3370 1600 \
  -- --ssd-path recalc --ssd-chunk-len 32 --profile 500 --chunk-log 50
rc=$?
echo "=== DONE s1-champ-s1 9600 rc=$rc $(date -Is) ==="
[ "$rc" -eq 0 ] || exit "$rc"
python3 summ.py s1-champ-s1-9600-d

echo "=== START s1-champ-s1 14400 $(date -Is) ==="
./extend.sh s1-champ-s1-9600 s1-champ-s1-14400 4000 2400 \
  -- --ssd-path recalc --ssd-chunk-len 32 --profile 500 --chunk-log 50
rc=$?
echo "=== DONE s1-champ-s1 14400 rc=$rc $(date -Is) ==="
[ "$rc" -eq 0 ] || exit "$rc"
python3 summ.py s1-champ-s1-14400-d
