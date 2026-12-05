#!/bin/bash
# Experiment 3, phase B: GRPO, 900 steps, with prompt 'steps_fewshot' (configs/p3_steps_fewshot.yaml).
# Control: easy_wins (same settings, starter prompt).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/exp03_prompts
mkdir -p "$OUT"
python scripts/train.py --config configs/p3_steps_fewshot.yaml
RUN=$(ls -td runs/p3_steps_fewshot-* | head -1)
echo "p3_steps_fewshot run: $RUN"
cp "$RUN/eval/validation_final.metrics.json" "$OUT/trained_steps_fewshot.metrics.json"
