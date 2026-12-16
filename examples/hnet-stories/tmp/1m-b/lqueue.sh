#!/usr/bin/env bash
# usage: nohup ./lqueue.sh <queue-file> > /dev/null 2>&1 &
# Runs the jobs of <queue-file> on the GPU of this host, one at a time, in
# order. The queue format is that of qsrc.py, the same file that
# kaggle/kpush.sh (Kaggle T4 × 2) and colab/qpush.py (one Colab VM) take.
# - It appends the job lines to lqueue.txt, then takes each job from the top
#   of lqueue.txt. To drop or reorder the pending jobs, edit lqueue.txt.
#   <queue-file> stays as it is.
# - It logs `start` / `done` / `fail rc=N` lines into lqueue.log, and `empty`
#   when lqueue.txt has no more lines. lqueue.pid holds its pid.
# - It refuses to start if lqueue.pid names a live process, if an hn-cuda
#   process runs (one GPU job at a time on this host), or if a source run of
#   the queue is missing.
set -uo pipefail
cd "$(dirname "$0")"
queue=$1
if [ -f lqueue.pid ] && kill -0 "$(cat lqueue.pid)" 2> /dev/null; then
  echo "lqueue.sh runs already (pid $(cat lqueue.pid))"; exit 1
fi
pgrep -x hn-cuda > /dev/null && { echo "an hn-cuda process runs: one GPU job at a time"; exit 1; }
for s in $(python3 qsrc.py "$queue"); do
  [ -d "runs/$s" ] || { echo "missing source run: runs/$s"; exit 1; }
done
grep -v '^#' "$queue" | grep -v '^[[:space:]]*$' >> lqueue.txt
echo $$ > lqueue.pid
while :; do
  line=$(head -n1 lqueue.txt 2> /dev/null)
  [ -z "$line" ] && break
  tail -n +2 lqueue.txt > lqueue.txt.new && mv lqueue.txt.new lqueue.txt
  [[ $line == \#* ]] && continue
  echo "start $(date -Is) $line" >> lqueue.log
  bash -c "$line"
  rc=$?
  if [ "$rc" = 0 ]; then echo "done $(date -Is) $line" >> lqueue.log
  else echo "fail $(date -Is) rc=$rc $line" >> lqueue.log; fi
done
echo "empty $(date -Is)" >> lqueue.log
