#!/usr/bin/env bash
# usage: kaggle/kpush.sh [budget-hours]   (default 10.5)
# Pushes kaggle/kqueue.txt to Kaggle private GPU kernel <owner>/hnet-1m-b-runner.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ws=$(dirname "$here")
owner=$(tr -d '\n' < "$here/owner.txt")
kernel=$owner/hnet-1m-b-runner
budget=$(python3 -c "print(round(${1:-10.5} * 3600))")
status=$("$here/kg.sh" kernels status "$kernel" 2>&1 || true)
case "$status" in
  *QUEUED*|*RUNNING*|*queued*|*running*) echo "busy: $status"; exit 1 ;;
esac
lines=$(grep -v '^#' "$here/kqueue.txt" | grep -v '^[[:space:]]*$' || true)
[ -n "$lines" ] || { echo "kqueue.txt has no lines"; exit 1; }
srcs=$(python3 -c '
import shlex, sys
reads, makes = set(), set()
for line in sys.stdin.read().splitlines():
    for step in line.split("&&"):
        w = shlex.split(step)
        if not w:
            continue
        if w[0] == "./screen.sh" and len(w) > 1:
            makes |= {w[1], w[1] + "-d"}
        if w[0] in ("./extend.sh", "./branch.sh") and len(w) > 2:
            makes |= {w[2], w[2] + "-d"}
        if w[0] in ("./extend.sh", "./branch.sh", "./infer.sh", "./cprobe.sh") and len(w) > 1:
            reads.add(w[1])
print("\n".join(sorted(reads - makes)))
' <<< "$lines")
ts=$(date +%Y%m%d-%H%M%S)
pay=/tmp/kaggle-push-$ts
mkdir -p "$pay/ws/bin" "$pay/ws/runs" "$pay/data" "$pay/kernel"
cp "$ws/bin/hn-cuda" "$ws/bin/hn-cuda.txt" "$pay/ws/bin/"
cp "$ws"/*.sh "$ws"/*.py "$pay/ws/"
cp -r "$ws/cfg" "$pay/ws/"
for s in $srcs; do
  [ -d "$ws/runs/$s" ] || { echo "missing source run: runs/$s"; exit 1; }
  cp -r "$ws/runs/$s" "$pay/ws/runs/"
done
printf '%s\n' "$lines" > "$pay/ws/kqueue.txt"
echo "$budget" > "$pay/ws/kaggle-budget.txt"
tar czf "$pay/data/payload.tgz.bin" -C "$pay/ws" .
echo "$ts" > "$pay/data/batch-$ts.txt"
payset=$owner/hnet-pay-$ts
cat > "$pay/data/dataset-metadata.json" <<EOF
{"title": "hnet-pay-$ts", "id": "$payset", "licenses": [{"name": "CC0-1.0"}]}
EOF
echo "payload: $(du -h "$pay/data/payload.tgz.bin" | cut -f1), sources: ${srcs:-none}"
"$here/kg.sh" datasets create -p "$pay/data"
live=
for _ in $(seq 120); do
  s=$("$here/kg.sh" datasets status "$payset" 2>&1 || true)
  if [ "$s" = ready ] && "$here/kg.sh" datasets files "$payset" 2>/dev/null | grep -q "batch-$ts.txt"; then
    live=1
    break
  fi
  sleep 5
done
[ -n "$live" ] || { echo "the payload of batch $ts is not live: $s"; exit 1; }
sed "s/^EXPECTED_BATCH = None$/EXPECTED_BATCH = \"$ts\"/" "$here/runner.py" > "$pay/kernel/runner.py"
grep -q "^EXPECTED_BATCH = \"$ts\"$" "$pay/kernel/runner.py" || { echo "runner.py has no EXPECTED_BATCH line"; exit 1; }
cat > "$pay/kernel/kernel-metadata.json" <<EOF
{"id": "$kernel", "title": "hnet-1m-b-runner", "code_file": "runner.py",
 "language": "python", "kernel_type": "script", "is_private": true,
 "enable_gpu": true, "enable_tpu": false, "enable_internet": false,
 "dataset_sources": ["$owner/hnet-corpus", "$payset"],
 "competition_sources": [], "kernel_sources": [], "model_sources": []}
EOF
out=$("$here/kg.sh" kernels push -p "$pay/kernel" -t 43200 2>&1 || true)
echo "$out"
grep -q "successfully pushed" <<< "$out" || { echo "kernel push refused: batch $ts not pushed"; exit 1; }
{ echo "== $ts $pay"; printf '%s\n' "$lines"; } >> "$here/kbatches.txt"
: > "$here/kqueue.txt"
echo "pushed batch $ts ($(wc -l <<< "$lines") lines)"
