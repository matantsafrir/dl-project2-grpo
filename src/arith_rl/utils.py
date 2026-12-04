"""Run directories, environment capture and the inference metadata saved with adapters."""
import json
import os
import platform
import subprocess
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
INFERENCE_CONFIG = 'inference_config.json'


def make_run_dir(cfg):
    stamp = time.strftime('%Y%m%d-%H%M%S')
    job = os.environ.get('SLURM_JOB_ID')
    name = f'{cfg.run.name}-{stamp}' + (f'-j{job}' if job else '')
    d = REPO_ROOT / cfg.run.output_root / name
    d.mkdir(parents=True, exist_ok=False)
    return d


def git_commit():
    try:
        sha = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO_ROOT, stderr=subprocess.DEVNULL).decode().strip()
        dirty = subprocess.call(['git', 'diff', '--quiet'], cwd=REPO_ROOT, stderr=subprocess.DEVNULL) != 0
        return sha + ('-dirty' if dirty else '')
    except Exception:
        return None


def environment():
    env = {'python': platform.python_version(), 'host': platform.node(), 'git_commit': git_commit(),
           'slurm_job_id': os.environ.get('SLURM_JOB_ID')}
    try:
        import peft, torch, transformers, trl
        env.update(torch=torch.__version__, transformers=transformers.__version__, trl=trl.__version__,
                   peft=peft.__version__, cuda=torch.version.cuda,
                   gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None)
    except ImportError:
        pass
    return env


def inference_meta(cfg, template):
    """Everything predict.py needs to reproduce inference exactly for an adapter."""
    return {'base_model': cfg.model.name, 'dtype': cfg.model.dtype,
            'attn_implementation': cfg.model.attn_implementation,
            'prompt_template_name': cfg.prompt.template, 'prompt_template': template.to_dict(),
            'max_new_tokens': cfg.eval.max_new_tokens, 'repetition_penalty': cfg.eval.repetition_penalty,
            'batch_size': cfg.eval.batch_size}


def save_adapter(model, tok, path, meta):
    path = Path(path)
    model.save_pretrained(str(path))
    tok.save_pretrained(str(path))
    (path / INFERENCE_CONFIG).write_text(json.dumps(meta, indent=2))


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2))
