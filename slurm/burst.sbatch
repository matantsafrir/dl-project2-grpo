#!/bin/bash
# NYU HPC cloud bursting: run ONE experiment script as a queued batch GPU job, inside the same Singularity
# container + conda overlay as the OOD Jupyter kernel. HPC's advice: use a CPU-only Jupyter session as a
# "login node" and submit GPU work in batch mode (interactive GPU sessions with an idle GPU get shut down).
#
# Submit from a terminal in the repo (any session, CPU-only is enough):
#   cd /scratch/$USER/dl-project2-grpo
#   sbatch slurm/burst.sbatch experiments/07c_train_round_all_qkvo_r7.sh
# Then:  squeue -u $USER              (PD = waiting for a GPU, R = running)
#        tail -f logs/burst-<jobid>.out   (Ctrl-C stops watching, not the job)
#        scancel <jobid>              (cancel)
# One GPU per job, so no GPU ever sits idle. The job keeps running if your Jupyter session ends.
#SBATCH --job-name=dlp2
#SBATCH --account=cs_gy_6923-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=logs/burst-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"

# Same container, overlay and activation as the `my_env` Jupyter kernel
# (~/.local/share/jupyter/kernels/my_env/python). Override with e.g. `OVL=... sbatch slurm/burst.sbatch ...`.
export IMG=${IMG:-/share/apps/images/cuda11.8.86-cudnn8.7-devel-ubuntu22.04.2.sif}
export OVL=${OVL:-/scratch/$USER/overlay-15GB-500K.ext3}
export HF_HOME=${HF_HOME:-/scratch/$USER/hf_cache} TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1

echo "job ${SLURM_JOB_ID} on $(hostname) | $(date) | running: $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
rc=0
singularity exec --nv --overlay "$OVL:ro" "$IMG" bash -c '
  source /ext3/env.sh
  python -c "import sys, torch, trl; print(sys.executable, \"| torch\", torch.__version__, \"| trl\", trl.__version__, \"| cuda\", torch.cuda.is_available())"
  bash "$@"' _ "$@" || rc=$?
echo; echo "JOB EXIT CODE: $rc"
exit $rc
