#!/bin/bash
# Experiment 5 (~10-15 min, 1 GPU): Kaggle submission files for our main models.
# For each model: find its latest run, predict the 600 test questions with the exact inference
# script and the adapter's saved settings (prompt, tokens, repetition penalty) -> submissions/<name>.csv
# (format-checked against data/sample_submission.csv), then re-check validation with the saved
# adapter and compare with the accuracy measured at the end of training.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/exp05_kaggle_submissions
mkdir -p "$OUT" submissions
for NAME in baseline_900 easy_wins p2t_example_train p3t_fewshot_train; do
  RUN=$(ls -td runs/$NAME-* 2>/dev/null | head -1 || true)
  if [ -z "$RUN" ]; then echo "!! no run found for $NAME, skipping"; continue; fi
  echo "=== $NAME: $RUN"
  python scripts/predict.py --adapter "$RUN/adapter" --data data/test.csv \
    --output "submissions/$NAME" --wandb --wandb-group exp05_kaggle_submissions
  python scripts/predict.py --adapter "$RUN/adapter" --data data/validation.csv --output "$OUT/val_check_$NAME"
  python - "$RUN" "$OUT/val_check_$NAME.metrics.json" <<'PY'
import json, sys
trained = json.load(open(f'{sys.argv[1]}/eval/validation_final.metrics.json'))['accuracy']
now = json.load(open(sys.argv[2]))['accuracy']
print(f'validation check: end of training {trained:.2%} | saved adapter now {now:.2%} | '
      + ('OK' if abs(trained - now) < 0.005 else 'MISMATCH, do not submit before checking'))
PY
done
echo; echo "Submission files:"; ls -la submissions/*.csv
