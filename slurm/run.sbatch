#!/bin/bash
# Generic GPU job: runs any command from the repo root with the environment from slurm/env.sh.
# Usage:  sbatch slurm/run.sbatch bash experiments/01_base_model.sh
#SBATCH --job-name=dlp2
#SBATCH --account=REPLACE_ME          # e.g. the course account (cloud bursting: cs_gy_6923-2026fa)
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source slurm/env.sh
nvidia-smi
"$@"
