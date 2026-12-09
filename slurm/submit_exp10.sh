#!/bin/bash
# Queue experiment 10 (two batch jobs, ~25 min each, in parallel). Run from a terminal in the repo:
#   bash slurm/submit_exp10.sh
set -euo pipefail
cd "$(dirname "$0")/.."
A=$(sbatch --parsable --job-name=e10a slurm/burst.sbatch experiments/10a_train_round3_hard_qkvo_r7.sh)
sleep 30   # stagger the start (both copy the same reference files)
B=$(sbatch --parsable --job-name=e10b slurm/burst.sbatch experiments/10b_train_round3_medhard_qkvo_r7.sh)
echo "10a hard only       job $A   log logs/burst-$A.out"
echo "10b medium + hard   job $B   log logs/burst-$B.out"
echo "$A $B" > logs/exp10_jobs.txt
squeue -u "$USER" -o "%.8i %.6j %.10T %.10M %.20R"
