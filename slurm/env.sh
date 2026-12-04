# Sourced by every SLURM job (and usable in an interactive shell: `source slurm/env.sh`).
# EDIT ONCE for your setup. Activate the Python environment that has requirements.txt installed:
#   conda (e.g. Torch cluster):   source ~/.bashrc && conda activate /scratch/$USER/envs/dlp2
#   venv:                         source /scratch/$USER/envs/dlp2/bin/activate
# Singularity + overlay users: put the python call inside `singularity exec` in the sbatch files instead.
if [ -n "${ENV_ACTIVATE:-}" ]; then
  # shellcheck disable=SC1090
  eval "$ENV_ACTIVATE"
fi

export HF_HOME="${HF_HOME:-/scratch/$USER/hf_cache}"   # keep the HF cache off the small home quota
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
# W&B: run `wandb login` once (stores the key in ~/.netrc). WANDB_MODE=offline or disabled to opt out.
