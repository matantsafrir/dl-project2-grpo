#!/bin/bash
# Experiment 3, phase B: GRPO, 900 steps, with prompt 'steps_example' (configs/p2_steps_example.yaml).
# Control: easy_wins (same settings, starter prompt).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/exp03_prompts
mkdir -p "$OUT"
python scripts/train.py --config configs/p2_steps_example.yaml
RUN=$(ls -td runs/p2_steps_example-* | head -1)
echo "p2_steps_example run: $RUN"
cp "$RUN/eval/validation_final.metrics.json" "$OUT/trained_steps_example.metrics.json"
