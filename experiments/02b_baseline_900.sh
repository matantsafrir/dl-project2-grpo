#!/bin/bash
# Experiment 2, fair-comparison arm: supplied baseline recipe trained for 900 steps
# (same length as easy_wins). Compare against easy_wins in results/exp02_baseline_vs_easy_wins.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/exp02_baseline_vs_easy_wins
mkdir -p "$OUT"
python scripts/train.py --config configs/baseline_900.yaml
RUN=$(ls -td runs/baseline_900-* | head -1)
echo "baseline_900 run: $RUN"
cp "$RUN/eval/validation_final.metrics.json" "$OUT/baseline_900.metrics.json"
python scripts/compare_evals.py "$OUT"
