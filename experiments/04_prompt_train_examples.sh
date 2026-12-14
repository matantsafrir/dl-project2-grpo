#!/bin/bash
# Experiment 4 (~50 min, 1 GPU): prompts P2 and P3, whose worked examples are training-set questions.
#   1) base model with both prompts (no training, minutes)
#   2) GRPO 900 steps for P2 and P3, in parallel
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=results/exp04_prompt_train_examples
mkdir -p "$OUT"
for T in steps_example_train steps_fewshot_train; do
  python scripts/predict.py --base --prompt "$T" --data data/validation.csv --max-new-tokens 128 \
    --output "$OUT/base_$T" --wandb --wandb-group exp04_prompt_train_examples || exit 1
done
bash experiments/run_parallel.sh experiments/04b_train_p2t_example_train.sh experiments/04c_train_p3t_fewshot_train.sh
