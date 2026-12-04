#!/bin/bash
# One-time setup, run INSIDE your already-activated Python environment (conda env, venv,
# or the overlay's conda in an OOD terminal), on a node with internet:
#   bash slurm/setup_env.sh
set -euo pipefail
cd "$(dirname "$0")/.."
python -c "import torch" 2>/dev/null && echo "torch already installed: $(python -c 'import torch; print(torch.__version__)')" || \
  python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126   # CUDA 12.6 build
python -m pip install -r requirements.txt
export HF_HOME="${HF_HOME:-/scratch/$USER/hf_cache}"
python scripts/download_model.py
python tests/run_tests.py
echo "Done. Next: wandb login (once), then a smoke run."
