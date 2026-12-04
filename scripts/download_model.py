"""Pre-download the base model into the Hugging Face cache (run once on a login node,
in case compute nodes have no internet). Set HF_HOME first (slurm/env.sh does this)."""
from huggingface_hub import snapshot_download

if __name__ == '__main__':
    path = snapshot_download('Qwen/Qwen2.5-0.5B-Instruct')
    print(f'Cached at {path}')
