#!/bin/bash
# Experiment 8: second round on hard questions only (vs. 7b) (configs/round_hardonly_qkvo_r7.yaml).
# Queue as a batch job: see the experiment 8 section of EXPERIMENTS.md.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/exp08_hard_round
mkdir -p "$OUT"
# references for question-by-question comparison: 7b (the G=4 medium+hard round) and its start, lora_qkvo_r7.
# Jobs start at the same time and copy the same files, so a copy may collide: never let that fail the job.
for f in trained_round_hard_qkvo_r7 val_history_round_hard_qkvo_r7 reference_lora_qkvo_r7 val_history_reference_lora_qkvo_r7; do
  for ext in .jsonl .metrics.json; do
    if [ -f "results/exp07_curriculum/$f$ext" ]; then cp "results/exp07_curriculum/$f$ext" "$OUT/$f$ext" 2>/dev/null || true; fi
  done
done
python scripts/train.py --config configs/round_hardonly_qkvo_r7.yaml
RUN=$(ls -td runs/round_hardonly_qkvo_r7-* | head -1)
echo "round_hardonly_qkvo_r7 run: $RUN"
cp "$RUN/eval/validation_final.metrics.json" "$OUT/trained_round_hardonly_qkvo_r7.metrics.json"
cp "$RUN/eval/validation_final.jsonl" "$OUT/trained_round_hardonly_qkvo_r7.jsonl"
cp "$RUN/val_history.jsonl" "$OUT/val_history_round_hardonly_qkvo_r7.jsonl"
cp "$RUN/stats.json" "$OUT/stats_round_hardonly_qkvo_r7.json"
