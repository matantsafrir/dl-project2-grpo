#!/bin/bash
# Usage:  sbatch slurm/predict.sbatch <output_prefix> <predict.py args...>
#   e.g.  sbatch slurm/predict.sbatch preds/base_val --base --prompt starter --data data/validation.csv
#         sbatch slurm/predict.sbatch submissions/final --adapter runs/<run>/adapter --data data/test.csv
#SBATCH --job-name=dlp2-predict
#SBATCH --account=REPLACE_ME          # e.g. the course account (cloud bursting: cs_gy_6923-2026fa)
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source slurm/env.sh
OUT="$1"; shift
python scripts/predict.py --output "$OUT" "$@"
