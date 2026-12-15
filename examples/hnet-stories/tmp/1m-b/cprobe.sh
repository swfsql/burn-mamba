#!/usr/bin/env bash
# usage: cprobe.sh <run>   — inspect chunking and repeated-name grouping on flex.
set -euo pipefail
cd "$(dirname "$0")"
run=$1
src=runs/$run
[ -d "$src" ] || src=$run
dir=cprobe/$(basename "$src")-$(date +%s)
mkdir -p "$dir"
cp "$src"/{model.bpk,model_config.json,training_config.json} "$dir/"
BURN_DEVICE=flex bin/hn-cuda -a "$dir" -- --chunk-probe
