#!/usr/bin/env bash
# usage: kaggle/kpull.sh
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ws=$(dirname "$here")
owner=$(tr -d '\n' < "$here/owner.txt")
kernel=$owner/hnet-1m-b-runner
status=$("$here/kg.sh" kernels status "$kernel" 2>&1 || true)
echo "$status"
case "$status" in
  *COMPLETE*|*ERROR*|*CANCEL*|*complete*|*error*|*cancel*) ;;
  *) exit 0 ;;
esac
ts=$(date +%Y%m%d-%H%M%S)
out=$here/out/$ts
mkdir -p "$out"
"$here/kg.sh" kernels output "$kernel" -p "$out" > /dev/null
klog=$out/hnet-1m-b-runner.log
key=$(cat "$out/kqueue.log" "$klog" 2>/dev/null | head -c 65536 | sha256sum | cut -c1-16)
if grep -qx "$key" "$here/pulled.txt" 2>/dev/null; then
  echo "already merged ($key); the fresh copy stays in $out"
  exit 0
fi
if [ ! -f "$out/kqueue.log" ]; then
  echo "no kqueue.log: the end of the kernel log ($klog)"
  tail -c 3000 "$klog" 2>/dev/null || true
  echo "$key" >> "$here/pulled.txt"
  exit 1
fi
merged=()
for d in "$out"/runs/*/; do
  [ -d "$d" ] || continue
  name=$(basename "$d")
  if [ -e "$ws/runs/$name" ]; then
    echo "exists: runs/$name (kept in $out/runs/$name)"
  else
    cp -r "$d" "$ws/runs/$name"
    merged+=("$name")
  fi
done
echo "$key" >> "$here/pulled.txt"
cat "$out/kqueue.log" 2>/dev/null || true
[ ${#merged[@]} -gt 0 ] && (cd "$ws" && python3 summ.py "${merged[@]}" | tail -40)
echo "merged ${#merged[@]} runs from $out"
