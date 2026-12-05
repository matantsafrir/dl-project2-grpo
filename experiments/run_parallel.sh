#!/bin/bash
# Run several experiment scripts at the same time, round-robin over the visible GPUs
# (with one GPU they all share it). Each script logs to logs/par_<script name>.log; this
# prints a progress summary every minute and exits non-zero if any script failed.
#   bash experiments/run_parallel.sh experiments/a.sh experiments/b.sh
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
NGPU=$(nvidia-smi -L | wc -l)
SCRIPTS=("$@")
NAMES=(); PIDS=()
for i in "${!SCRIPTS[@]}"; do
  S=${SCRIPTS[$i]}; N=$(basename "$S" .sh); NAMES+=("$N")
  CUDA_VISIBLE_DEVICES=$((i % NGPU)) bash "$S" > "logs/par_$N.log" 2>&1 &
  PIDS+=($!)
  echo "started $N on GPU $((i % NGPU)) (log: logs/par_$N.log)"
  sleep 20   # stagger model loading
done
while true; do
  RUNNING=0
  for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null && RUNNING=$((RUNNING + 1)); done
  for N in "${NAMES[@]}"; do
    LAST=$(tr '\r' '\n' < "logs/par_$N.log" | grep -E '[0-9]+/[0-9]+ \[' | tail -1)
    VAL=$(grep -E '^all: ' "logs/par_$N.log" | tail -1)
    echo "  $N | ${LAST:0:70} | last validation ${VAL:-n/a}"
  done
  echo "--- $(date +%H:%M:%S): $RUNNING of ${#PIDS[@]} still going"
  [ "$RUNNING" -eq 0 ] && break
  sleep 60
done
FAILED=0
for i in "${!PIDS[@]}"; do
  if wait "${PIDS[$i]}"; then echo "${NAMES[$i]}: OK"; else echo "${NAMES[$i]}: FAILED (see logs/par_${NAMES[$i]}.log)"; FAILED=1; fi
done
exit $FAILED
