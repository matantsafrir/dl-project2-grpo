#!/bin/bash
# Experiment 10: third stage on medium + hard (control), from 7b (configs/round3_medhard_qkvo_r7.yaml). Queue with: bash slurm/submit_exp10.sh
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/exp10_third_round
mkdir -p "$OUT"
# references: 7b (the starting model) and qkvo_r7 (copies may collide with the parallel job: never fail on them)
for f in trained_round_hard_qkvo_r7 val_history_round_hard_qkvo_r7 reference_lora_qkvo_r7; do
  for ext in .jsonl .metrics.json; do
    if [ -f "results/exp07_curriculum/$f$ext" ]; then cp "results/exp07_curriculum/$f$ext" "$OUT/" 2>/dev/null || true; fi
  done
done
START=$(ls -td runs/round_hard_qkvo_r7-*/adapter 2>/dev/null | head -1 || true)
[ -n "$START" ] || { echo "!! no runs/round_hard_qkvo_r7-*/adapter (7b)"; exit 1; }
echo "starting from $START"
python scripts/train.py --config configs/round3_medhard_qkvo_r7.yaml --set "lora.init_adapter=$START"
RUN=$(ls -td runs/round3_medhard_qkvo_r7-* | head -1)
echo "round3_medhard_qkvo_r7 run: $RUN"
cp "$RUN/eval/validation_final.metrics.json" "$OUT/trained_round3_medhard_qkvo_r7.metrics.json"
cp "$RUN/eval/validation_final.jsonl" "$OUT/trained_round3_medhard_qkvo_r7.jsonl"
cp "$RUN/val_history.jsonl" "$OUT/val_history_round3_medhard_qkvo_r7.jsonl"
cp "$RUN/stats.json" "$OUT/stats_round3_medhard_qkvo_r7.json"
python scripts/step_errors.py "$OUT"/trained_*.jsonl --examples || true
