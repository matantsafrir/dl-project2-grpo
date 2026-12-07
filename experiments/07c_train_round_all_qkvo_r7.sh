#!/bin/bash
# Experiment 7: 600 more steps on all questions (control for 07b), starting from the trained qkvo_r7 adapter (configs/round_all_qkvo_r7.yaml).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/exp07_curriculum
mkdir -p "$OUT"
python scripts/train.py --config configs/round_all_qkvo_r7.yaml
RUN=$(ls -td runs/round_all_qkvo_r7-* | head -1)
echo "round_all_qkvo_r7 run: $RUN"
cp "$RUN/eval/validation_final.metrics.json" "$OUT/trained_round_all_qkvo_r7.metrics.json"
cp "$RUN/eval/validation_final.jsonl" "$OUT/trained_round_all_qkvo_r7.jsonl"
cp "$RUN/val_history.jsonl" "$OUT/val_history_round_all_qkvo_r7.jsonl"
cp "$RUN/stats.json" "$OUT/stats_round_all_qkvo_r7.json"
