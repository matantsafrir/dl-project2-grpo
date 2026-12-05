#!/bin/bash
# Experiment 3, phase B: GRPO, 900 steps, with prompt 'steps' (configs/p1_steps.yaml).
# Control: easy_wins (same settings, starter prompt).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/exp03_prompts
mkdir -p "$OUT"
python scripts/train.py --config configs/p1_steps.yaml
RUN=$(ls -td runs/p1_steps-* | head -1)
echo "p1_steps run: $RUN"
cp "$RUN/eval/validation_final.metrics.json" "$OUT/trained_steps.metrics.json"
