#!/usr/bin/env bash
# usage: cprobe.sh <run> [chunk-probe flags]   — inspect chunking and
# repeated-name grouping on flex. The flags after <run> go to the example
# after `--chunk-probe`. Example: `--chunk-probe-valid 0` skips the validation
# stories (an offline host has no copy of the whole validation split).
set -euo pipefail
cd "$(dirname "$0")"
run=$1
shift
src=runs/$run
[ -d "$src" ] || src=$run
dir=cprobe/$(basename "$src")-$(date +%s)
mkdir -p "$dir"
cp "$src"/{model.bpk,model_config.json,training_config.json} "$dir/"
BURN_DEVICE=flex bin/hn-cuda -a "$dir" -- --chunk-probe "$@"
