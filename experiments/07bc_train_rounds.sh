#!/bin/bash
# Experiment 7b then 7c, one after the other on the same GPU (~70 min), so that this GPU stays busy about as
# long as 7a's (see 07_curriculum.sh: sessions with an idle GPU get cancelled).
set -euo pipefail
cd "$(dirname "$0")/.."
bash experiments/07b_train_round_hard_qkvo_r7.sh
bash experiments/07c_train_round_all_qkvo_r7.sh
