#!/bin/bash
# Experiment 1 (no training): frozen base model, starter prompt, full validation set.
# Grid: max_new_tokens {64, 128} x repetition_penalty {1.1 = starter/Qwen default, 1.0 = pure greedy}.
# Question: how much base-model error is truncation / decoding / format rather than arithmetic?
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/exp01_base_model
GROUP=exp01_base_model
for T in 64 128; do
  for RP in model 1.0; do
    TAG=$([ "$RP" = model ] && echo rp1.1 || echo rp1.0)
    python scripts/predict.py --base --prompt starter --data data/validation.csv \
      --max-new-tokens "$T" --repetition-penalty "$RP" \
      --output "$OUT/base_t${T}_${TAG}" --wandb --wandb-group "$GROUP"
  done
done
python scripts/compare_evals.py "$OUT"
