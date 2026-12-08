#!/bin/bash
# Queue experiment 8 as batch jobs (run from a terminal in the repo, CPU session is enough):
#   bash slurm/submit_exp08.sh          all four: a b r c
#   bash slurm/submit_exp08.sh r c      only some (e.g. to resubmit after a failure)
# a, b and r start whenever GPUs are free; c waits for r to finish successfully (it starts from r's adapter),
# or for an earlier successful r if r is not part of this submission.
# Time limits: group size 8 doubles the work per step, so b and r get more time than the 2 h default.
set -euo pipefail
cd "$(dirname "$0")/.."
PARTS=${*:-a b r c}
R=""; IDS=""
for p in $PARTS; do
  case $p in
    a) J=$(sbatch --parsable --job-name=e8a slurm/burst.sbatch experiments/08a_train_round_hardonly_qkvo_r7.sh) ;;
    b) J=$(sbatch --parsable --job-name=e8b --time=03:00:00 slurm/burst.sbatch experiments/08b_train_round_hard_g8_qkvo_r7.sh) ;;
    r) J=$(sbatch --parsable --job-name=e8r --time=04:00:00 slurm/burst.sbatch experiments/08r_train_qkvo_r11_top16_g8.sh); R=$J ;;
    c) J=$(sbatch --parsable --job-name=e8c ${R:+--dependency=afterok:$R} slurm/burst.sbatch experiments/08c_train_round_hard_qkvo_r11_top16_g8.sh) ;;
    *) echo "unknown part $p (use a b r c)"; exit 1 ;;
  esac
  echo "8$p  job $J   log logs/burst-$J.out"; IDS="$IDS $J"
done
echo $IDS > logs/exp08_jobs.txt
squeue -u "$USER" -o "%.8i %.6j %.10T %.10M %.20R"
