#!/bin/bash
# Experiment 6: GRPO, 900 steps, P2-train prompt, LoRA setup 'qv_r14' (configs/lora_qv_r14.yaml).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/exp06_lora
mkdir -p "$OUT"
python scripts/train.py --config configs/lora_qv_r14.yaml
RUN=$(ls -td runs/lora_qv_r14-* | head -1)
echo "lora_qv_r14 run: $RUN"
cp "$RUN/eval/validation_final.metrics.json" "$OUT/trained_lora_qv_r14.metrics.json"
cp "$RUN/eval/validation_final.jsonl" "$OUT/trained_lora_qv_r14.jsonl"
cp "$RUN/val_history.jsonl" "$OUT/val_history_lora_qv_r14.jsonl"
cp "$RUN/stats.json" "$OUT/stats_lora_qv_r14.json"
