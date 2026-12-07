#!/bin/bash
# Experiment 7: curriculum (easy -> medium -> hard), 900 steps from scratch (configs/cur_qkvo_r7.yaml).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/exp07_curriculum
mkdir -p "$OUT"
python scripts/train.py --config configs/cur_qkvo_r7.yaml
RUN=$(ls -td runs/cur_qkvo_r7-* | head -1)
echo "cur_qkvo_r7 run: $RUN"
cp "$RUN/eval/validation_final.metrics.json" "$OUT/trained_cur_qkvo_r7.metrics.json"
cp "$RUN/eval/validation_final.jsonl" "$OUT/trained_cur_qkvo_r7.jsonl"
cp "$RUN/val_history.jsonl" "$OUT/val_history_cur_qkvo_r7.jsonl"
cp "$RUN/stats.json" "$OUT/stats_cur_qkvo_r7.json"
