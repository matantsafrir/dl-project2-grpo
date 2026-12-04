#!/bin/bash
# Pipeline check (a few minutes): base-model inference on 16 rows + a 5-step GRPO run.
# Run after any change to model/evaluate/train code, before real experiments.
set -euo pipefail
cd "$(dirname "$0")/.."
python tests/run_tests.py
python scripts/predict.py --base --data data/validation.csv --limit 16 --output results/smoke/base16
python scripts/train.py --config configs/smoke.yaml
echo "SMOKE OK"
