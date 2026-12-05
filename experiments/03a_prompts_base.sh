#!/bin/bash
# Experiment 3, phase A (no training, ~5 min): frozen base model with each prompt,
# full validation set, 128 tokens, greedy 1.0.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/exp03_prompts
for T in starter steps steps_example steps_fewshot; do
  python scripts/predict.py --base --prompt "$T" --data data/validation.csv --max-new-tokens 128 \
    --output "$OUT/base_$T" --wandb --wandb-group exp03_prompts
done
python scripts/compare_evals.py "$OUT"
