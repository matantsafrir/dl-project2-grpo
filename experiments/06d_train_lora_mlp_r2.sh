#!/bin/bash
# Experiment 6: GRPO, 900 steps, P2-train prompt, LoRA setup 'mlp_r2' (configs/lora_mlp_r2.yaml).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/exp06_lora
mkdir -p "$OUT"
python scripts/train.py --config configs/lora_mlp_r2.yaml
RUN=$(ls -td runs/lora_mlp_r2-* | head -1)
echo "lora_mlp_r2 run: $RUN"
cp "$RUN/eval/validation_final.metrics.json" "$OUT/trained_lora_mlp_r2.metrics.json"
cp "$RUN/eval/validation_final.jsonl" "$OUT/trained_lora_mlp_r2.jsonl"
cp "$RUN/val_history.jsonl" "$OUT/val_history_lora_mlp_r2.jsonl"
cp "$RUN/stats.json" "$OUT/stats_lora_mlp_r2.json"
