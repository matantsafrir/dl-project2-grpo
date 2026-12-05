#!/bin/bash
# Experiment 3 (all of it, one GPU, roughly 2-2.5 hours): prompt test.
#   phase A: frozen base model with prompts P0-P3 (no training)
#   phase B: GRPO 900 steps with P1, P2, P3; control = easy_wins (starter prompt, same settings)
set -euo pipefail
cd "$(dirname "$0")/.."
bash experiments/03a_prompts_base.sh
bash experiments/03b_train_p1_steps.sh
bash experiments/03c_train_p2_steps_example.sh
bash experiments/03d_train_p3_steps_fewshot.sh
python scripts/compare_evals.py results/exp03_prompts results/exp02_baseline_vs_easy_wins/easy_wins.metrics.json
