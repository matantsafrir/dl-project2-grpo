#!/bin/bash
# Experiment 4: GRPO, 900 steps, with prompt 'steps_fewshot_train' (configs/p3t_fewshot_train.yaml).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/exp04_prompt_train_examples
mkdir -p "$OUT"
python scripts/train.py --config configs/p3t_fewshot_train.yaml
RUN=$(ls -td runs/p3t_fewshot_train-* | head -1)
echo "p3t_fewshot_train run: $RUN"
cp "$RUN/eval/validation_final.metrics.json" "$OUT/trained_steps_fewshot_train.metrics.json"
