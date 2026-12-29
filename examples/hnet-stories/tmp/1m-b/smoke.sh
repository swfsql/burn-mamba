#!/usr/bin/env bash
# usage: smoke.sh <cfg> <steps> [-- <hn-cuda example args>]
# A fresh GPU smoke of cfg/<cfg> for <steps> optimizer steps into
# runs/<cfg>-smoke, with no validation and no checkpoint (the model and the
# optimizer save only at the end). The example args go through split_args
# (args.sh): it adds `--grad-checkpointing`, `--vram-cleanup-every 1` and
# `--max-vram 3750` unless the caller gave them. Give `--max-vram <MiB>` for
# a model above the 1M search (for example 13800 on a 15 GiB GPU).
# It prints the max `peak` of the `prof` lines (+ ~140 MiB of CUDA context =
# the process VRAM), the last `prof` line and the `chunks@` lines. A run
# directory that exists is not run again.
# SMOKE_MOVE_WEIGHTS=<dir>: after the run, move model.bpk and optim.bpk out
# of the run directory into <dir>/<cfg>-smoke/ (not deleted), so a remote
# output archive stays small (a ~15M model saves ~150 MB at the end).
# SMOKE_SUFFIX=<s>: the run directory is runs/<cfg>-<s> (default `smoke`),
# so two smokes of one cfg (for example a `--bucket-probe` VRAM smoke and a
# normal smoke) do not collide.
set -uo pipefail
cd "$(dirname "$0")"
source ./args.sh
cfg=$1 steps=$2; shift 2
split_args -- "${@:2}"
[ "${1-}" = "--" ] || [ $# -eq 0 ] || { echo "usage: smoke.sh <cfg> <steps> [-- <example args>]"; exit 2; }
name=$cfg-${SMOKE_SUFFIX:-smoke}
dir=runs/$name
[ -e "$dir" ] && { echo "exists: $dir (skipped)"; exit 1; }
mkdir -p "$dir"
stamp "$dir"
echo "=== START smoke $cfg $(date -Is) [$(bin_tag)]"
echo "== $(date -Is) smoke.sh $cfg -b $steps ${ex[*]} [$(bin_tag)]" >> "$dir/stdout.log"
bin/hn-cuda --training -a "$dir" -c "cfg/$cfg/training_config.json" -m "cfg/$cfg/model_config.json" \
  -b "$steps" --valid-every 0 --checkpoint-every 0 --valid-batches 1 "${app[@]}" -- "${ex[@]}" \
  >> "$dir/stdout.log" 2>&1
rc=$?
echo "=== DONE smoke $cfg rc=$rc $(date -Is)"
if [ -n "${SMOKE_MOVE_WEIGHTS-}" ]; then
  mkdir -p "$SMOKE_MOVE_WEIGHTS/$name"
  for f in model.bpk optim.bpk; do
    [ -e "$dir/$f" ] && mv "$dir/$f" "$SMOKE_MOVE_WEIGHTS/$name/"
  done
  echo "    weights moved to $SMOKE_MOVE_WEIGHTS/$name/"
fi
grep -m1 'Number of parameters' "$dir/stdout.log" || true
peak=$(grep -o 'peak [0-9.]*' "$dir/stdout.log" | awk '$2 > m { m = $2 } END { print m + 0 }')
echo "    max prof peak: $peak MB (+ ~140 MiB of CUDA context)"
grep 'prof n=' "$dir/stdout.log" | tail -1 || true
grep -m1 'VRAM LIMIT' "$dir/stdout.log" || true
grep '^chunks@' "$dir/stdout.log" || true
exit $rc
