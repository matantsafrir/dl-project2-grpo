#!/bin/bash
# Queue experiment 8 as four batch jobs (run from a terminal in the repo, CPU session is enough):
#   bash slurm/submit_exp08.sh
# 8a, 8b and 8r start whenever GPUs are free; 8c waits for 8r to finish successfully (it starts from 8r's adapter).
# Time limits: group size 8 doubles the work per step, so 8b and 8r get more time than the 2 h default.
set -euo pipefail
cd "$(dirname "$0")/.."
A=$(sbatch --parsable --job-name=e8a slurm/burst.sbatch experiments/08a_train_round_hardonly_qkvo_r7.sh)
B=$(sbatch --parsable --job-name=e8b --time=03:00:00 slurm/burst.sbatch experiments/08b_train_round_hard_g8_qkvo_r7.sh)
R=$(sbatch --parsable --job-name=e8r --time=04:00:00 slurm/burst.sbatch experiments/08r_train_qkvo_r11_top16_g8.sh)
C=$(sbatch --parsable --job-name=e8c --dependency=afterok:$R slurm/burst.sbatch experiments/08c_train_round_hard_qkvo_r11_top16_g8.sh)
echo "8a hard only        job $A   log logs/burst-$A.out"
echo "8b G=8 round        job $B   log logs/burst-$B.out"
echo "8r rebuild Jonathan job $R   log logs/burst-$R.out"
echo "8c merge (after 8r) job $C   log logs/burst-$C.out"
echo "$A $B $R $C" > logs/exp08_jobs.txt
squeue -u "$USER" -o "%.8i %.6j %.10T %.10M %.20R"
