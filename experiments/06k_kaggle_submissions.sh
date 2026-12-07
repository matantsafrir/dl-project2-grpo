#!/bin/bash
# Experiment 6, Kaggle (~5-10 min, 1 GPU): submission files for the top 2 LoRA setups (qkvo_r7, qv_r14).
# For each model: find its latest run, predict the 600 test questions with the exact inference
# script and the adapter's saved settings (prompt, tokens, repetition penalty) -> submissions/<name>.csv
# (format-checked against data/sample_submission.csv), then re-check validation with the saved
# adapter and compare with the accuracy measured at the end of training.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/exp06_kaggle_submissions
mkdir -p "$OUT" submissions
for NAME in lora_qkvo_r7 lora_qv_r14; do
  RUN=$(ls -td runs/$NAME-* 2>/dev/null | head -1 || true)
  if [ -z "$RUN" ]; then echo "!! no run found for $NAME, skipping"; continue; fi
  echo "=== $NAME: $RUN"
  python scripts/predict.py --adapter "$RUN/adapter" --data data/test.csv \
    --output "submissions/$NAME" --wandb --wandb-group exp06_kaggle_submissions
  python scripts/predict.py --adapter "$RUN/adapter" --data data/validation.csv --output "$OUT/val_check_$NAME"
  python - "$RUN" "$OUT/val_check_$NAME.metrics.json" <<'PY'
import json, sys
trained = json.load(open(f'{sys.argv[1]}/eval/validation_final.metrics.json'))['accuracy']
now = json.load(open(sys.argv[2]))['accuracy']
print(f'validation check: end of training {trained:.2%} | saved adapter now {now:.2%} | '
      + ('OK' if abs(trained - now) < 0.005 else 'MISMATCH, do not submit before checking'))
PY
done
echo; echo "Submission files:"; ls -la submissions/lora_*.csv
