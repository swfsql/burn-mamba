#!/usr/bin/env bash
# Colab L4 runner:
# 1) 1-stage screens (3230 steps each, ~38-41 min): s1-d128-q125-s0q and s1-d128-n14-V7
# 2) 2-stage Cartesia pure-unary MlpPredictor ladder: s2-cartesia-mlp-v2 (0 -> 3230 -> 5630 -> 9600 -> 14400)
set -uo pipefail
cd /content/ws

run_screen() {
  local name=$1
  echo "=== START SCREEN $name $(date -Is) ==="
  ./screen.sh "$name" "$name" 2630 600 \
    -- --ssd-path recalc --ssd-chunk-len 32 --profile 500 --chunk-log 10
  local rc=$?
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
  return "$rc"
}

run_extend() {
  local src=$1 dst=$2 trunk=$3 dec=$4
  echo "=== START EXTEND $src -> $dst $(date -Is) ==="
  ./extend.sh "$src" "$dst" "$trunk" "$dec" \
    -- --ssd-path recalc --ssd-chunk-len 32 --profile 500 --chunk-log 50
  local rc=$?
  echo "=== EXIT EXTEND $dst rc=$rc $(date -Is) ==="
  if [ "$rc" -eq 0 ]; then
    python3 summ.py "$dst-d"
    grep "^prof n=" "runs/$dst/stdout.log" | tail -n 2
    ./cprobe.sh "$dst-d" >> "runs/$dst-d/cprobe.txt" 2>&1 || true
    head -n 35 "runs/$dst-d/cprobe.txt"
  else
    tail -n 20 "runs/$dst/stdout.log" || true
    tail -n 20 "runs/$dst-d/stdout.log" 2>/dev/null || true
  fi
  return "$rc"
}

# 1. Fast 1-stage challenger screens (~38 min each on L4)
run_screen s1-d128-q125-s0q || true
run_screen s1-d128-n14-V7 || true

# 2. Full 14,400-step Cartesia 2-stage MlpPredictor ladder
if run_screen s2-cartesia-mlp-v2; then
  if run_extend s2-cartesia-mlp-v2 s2-cartesia-mlp-v2-5630 2000 1000; then
    if run_extend s2-cartesia-mlp-v2-5630 s2-cartesia-mlp-v2-9600 3370 1600; then
      run_extend s2-cartesia-mlp-v2-9600 s2-cartesia-mlp-v2-14400 4000 2400 || true
    fi
  fi
fi

echo "=== ALL L4 JOBS DONE $(date -Is) ==="
