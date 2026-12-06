#!/bin/bash
# Experiment 6, second half only (~1 h on a 2-GPU session): mlp_r2 + all_r1 in parallel,
# then the comparison table over all of results/exp06_lora/.
# Used because the first full run of 06_lora.sh lost this pair when the Jupyter session hit its
# time limit (pair 1, qv_r14 + qkvo_r7, had already finished and is kept).
set -uo pipefail
cd "$(dirname "$0")/.."
bash experiments/run_parallel.sh experiments/06d_train_lora_mlp_r2.sh experiments/06e_train_lora_all_r1.sh
STATUS=$?
python scripts/compare_evals.py results/exp06_lora
exit $STATUS
