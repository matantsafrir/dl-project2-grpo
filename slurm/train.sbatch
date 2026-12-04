#!/bin/bash
# Usage:  sbatch slurm/train.sbatch configs/baseline.yaml [KEY=VALUE ...]
#   e.g.  sbatch slurm/train.sbatch configs/default.yaml run.name=beta0 grpo.beta=0.0
# Fill in --account (and --partition if your cluster requires it) before first use.
#SBATCH --job-name=dlp2-train
#SBATCH --account=REPLACE_ME          # e.g. the course account (cloud bursting: cs_gy_6923-2026fa)
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source slurm/env.sh
nvidia-smi
CONFIG="$1"; shift
if [ "$#" -gt 0 ]; then
  python scripts/train.py --config "$CONFIG" --set "$@"
else
  python scripts/train.py --config "$CONFIG"
fi
