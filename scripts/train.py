"""Train a LoRA adapter with GRPO.

    python scripts/train.py --config configs/baseline.yaml
    python scripts/train.py --config configs/default.yaml --set run.name=beta0 grpo.beta=0.0
"""
import argparse

import _bootstrap  # noqa: F401
from arith_rl.config import load_config
from arith_rl.train import train

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', required=True, help='experiment YAML (fields override the defaults in config.py)')
    p.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='e.g. lora.r=4 grpo.beta=0.0')
    a = p.parse_args()
    train(load_config(a.config, a.set))
