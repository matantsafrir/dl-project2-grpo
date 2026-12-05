#!/bin/bash
# Experiment 3, parallel version: same work as 03_prompts.sh, but the three GRPO runs
# (P1, P2, P3) run at the same time, spread round-robin over the visible GPUs
# (1 GPU: all three share it, which works because one run uses only a small part of it).
# Each run writes its own log: logs/exp03_<name>.log. This log prints a progress
# summary every minute.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs

bash experiments/03a_prompts_base.sh || exit 1

NGPU=$(nvidia-smi -L | wc -l)
echo "Phase B: 3 training runs in parallel on $NGPU GPU(s)"
RUNS=(03b_train_p1_steps 03c_train_p2_steps_example 03d_train_p3_steps_fewshot)
PIDS=()
for i in "${!RUNS[@]}"; do
  R=${RUNS[$i]}
  CUDA_VISIBLE_DEVICES=$((i % NGPU)) bash "experiments/$R.sh" > "logs/exp03_$R.log" 2>&1 &
  PIDS+=($!)
  echo "started $R on GPU $((i % NGPU)) (log: logs/exp03_$R.log)"
  sleep 20   # stagger model loading
done

while true; do
  RUNNING=0
  for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null && RUNNING=$((RUNNING + 1)); done
  for R in "${RUNS[@]}"; do
    LAST=$(tr '\r' '\n' < "logs/exp03_$R.log" | grep -E '[0-9]+/[0-9]+ \[' | tail -1)
    VAL=$(grep -E '^all: ' "logs/exp03_$R.log" | tail -1)
    echo "  $R | ${LAST:0:70} | last validation ${VAL:-n/a}"
  done
  echo "--- $(date +%H:%M:%S): $RUNNING of ${#RUNS[@]} runs still going"
  [ "$RUNNING" -eq 0 ] && break
  sleep 60
done

FAILED=0
for i in "${!RUNS[@]}"; do
  if wait "${PIDS[$i]}"; then echo "${RUNS[$i]}: OK"; else echo "${RUNS[$i]}: FAILED (see logs/exp03_${RUNS[$i]}.log)"; FAILED=1; fi
done
python scripts/compare_evals.py results/exp03_prompts results/exp02_baseline_vs_easy_wins/easy_wins.metrics.json
exit $FAILED
