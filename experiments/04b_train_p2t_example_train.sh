#!/bin/bash
# Experiment 4: GRPO, 900 steps, with prompt 'steps_example_train' (configs/p2t_example_train.yaml).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/exp04_prompt_train_examples
mkdir -p "$OUT"
python scripts/train.py --config configs/p2t_example_train.yaml
RUN=$(ls -td runs/p2t_example_train-* | head -1)
echo "p2t_example_train run: $RUN"
cp "$RUN/eval/validation_final.metrics.json" "$OUT/trained_steps_example_train.metrics.json"
