#!/bin/bash
# Queue experiment 9 as batch jobs (run from a terminal in the repo, CPU session is enough):
#   bash slurm/submit_exp09.sh base     step 1: untrained model, 3 prompts, step-error analysis (~20 min)
#   bash slurm/submit_exp09.sh A        step 2 with prompt A: 900-step training, then the 7b round (chained)
#   bash slurm/submit_exp09.sh B        same with prompt B
set -euo pipefail
cd "$(dirname "$0")/.."
IDS=""
for p in "$@"; do
  case $p in
    base) J=$(sbatch --parsable --job-name=e9base slurm/burst.sbatch experiments/09a_prompts_base.sh)
          echo "9 base     job $J   log logs/burst-$J.out"; IDS="$IDS $J" ;;
    A|B)  if [ "$p" = A ]; then T=09b_train_split_qkvo_r7; R=09c_train_round_hard_split_qkvo_r7
          else T=09d_train_split_add_qkvo_r7; R=09e_train_round_hard_split_add_qkvo_r7; fi
          J=$(sbatch --parsable --job-name=e9${p}t slurm/burst.sbatch experiments/$T.sh)
          K=$(sbatch --parsable --job-name=e9${p}r --dependency=afterok:$J slurm/burst.sbatch experiments/$R.sh)
          echo "9 $p train  job $J   log logs/burst-$J.out"; echo "9 $p round  job $K   log logs/burst-$K.out (after $J)"
          IDS="$IDS $J $K" ;;
    *) echo "unknown part $p (use base, A or B)"; exit 1 ;;
  esac
done
[ -n "$IDS" ] || { echo "nothing to submit: bash slurm/submit_exp09.sh base|A|B"; exit 1; }
echo $IDS > logs/exp09_jobs.txt
squeue -u "$USER" -o "%.8i %.6j %.10T %.10M %.20R"
