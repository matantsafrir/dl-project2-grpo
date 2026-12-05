#!/bin/bash
# Experiment 4 (~50 min, 1 GPU): made-up worked examples (P2, P3) vs. the same prompts with
# training-set examples (P2-train, P3-train). Question: is the difference only noise? If so,
# use the -train versions: they add nothing beyond the provided training data.
#   1) base model with all four prompts (no training, minutes)
#   2) GRPO 900 steps for P2-train and P3-train, in parallel
#   3) compare with the trained P2/P3 from experiment 3
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=results/exp04_prompt_train_examples
mkdir -p "$OUT"
for T in steps_example steps_example_train steps_fewshot steps_fewshot_train; do
  python scripts/predict.py --base --prompt "$T" --data data/validation.csv --max-new-tokens 128 \
    --output "$OUT/base_$T" --wandb --wandb-group exp04_prompt_train_examples || exit 1
done
bash experiments/run_parallel.sh experiments/04b_train_p2t_example_train.sh experiments/04c_train_p3t_fewshot_train.sh
STATUS=$?
python scripts/compare_evals.py "$OUT" results/exp03_prompts/trained_steps_example.metrics.json \
  results/exp03_prompts/trained_steps_fewshot.metrics.json
exit $STATUS
