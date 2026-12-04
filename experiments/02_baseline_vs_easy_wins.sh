#!/bin/bash
# Experiment 2: supplied GRPO baseline (150 steps) vs. easy wins (900 steps = one full pass,
# 128 completion tokens, greedy 1.0), same seed. Two extra evaluations of the baseline adapter
# isolate the decoding-only part of the gain:
#   baseline adapter @ 1.1/64 (as supplied)  -> @ 1.0/64 (decoding)  -> @ 1.0/128 (eval length)
#   -> easy_wins (trained 6x longer, with 128 tokens)
set -euo pipefail
cd "$(dirname "$0")/.."
GROUP=exp02_baseline_vs_easy_wins
OUT=results/$GROUP
mkdir -p "$OUT"

python scripts/train.py --config configs/baseline.yaml --set wandb.group=$GROUP
BASE=$(ls -td runs/baseline-* | head -1)
python scripts/train.py --config configs/easy_wins.yaml
EASY=$(ls -td runs/easy_wins-* | head -1)
echo "baseline run: $BASE"; echo "easy_wins run: $EASY"

for v in "1.0 64" "1.0 128"; do
  set -- $v
  python scripts/predict.py --adapter "$BASE/adapter" --data data/validation.csv \
    --repetition-penalty "$1" --max-new-tokens "$2" \
    --output "$OUT/baseline_adapter_rp${1}_t${2}" --wandb --wandb-group "$GROUP"
done
cp "$BASE/eval/validation_final.metrics.json" "$OUT/baseline_as_supplied.metrics.json"
cp "$EASY/eval/validation_final.metrics.json" "$OUT/easy_wins.metrics.json"
python scripts/compare_evals.py "$OUT"
