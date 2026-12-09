#!/bin/bash
# Experiment 9, step 1 (no training, ~20 min, 1 GPU): the untrained model with the current prompt (P2-train) and the
# two split prompts (A, B), on all 1,800 training questions (new to an untrained model) and the 300 validation
# questions; 128 tokens, greedy. Then final accuracy and step-level error rates by kind (analysis only).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/exp09_prompts
mkdir -p "$OUT"
for T in steps_example_train steps_split_train steps_split_add_train; do
  for SPLIT in train validation; do
    python scripts/predict.py --base --prompt "$T" --data "data/$SPLIT.csv" --max-new-tokens 128 --output "$OUT/base_${T}_$SPLIT"
  done
done
python scripts/compare_evals.py "$OUT"
python scripts/step_errors.py "$OUT" --examples | tee "$OUT/step_errors_base.md"
