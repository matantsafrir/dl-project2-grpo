"""Aggregate all runs into results/summary.csv and print a markdown table.

    python scripts/collect_results.py [--runs runs] [--out results/summary.csv]
"""
import argparse
import csv
import json
from pathlib import Path

import _bootstrap  # noqa: F401
from arith_rl.utils import REPO_ROOT


def load(p):
    return json.loads(p.read_text()) if p.exists() else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=Path, default=REPO_ROOT / 'runs')
    ap.add_argument('--out', type=Path, default=REPO_ROOT / 'results' / 'summary.csv')
    a = ap.parse_args()
    import yaml
    rows = []
    for d in sorted(p for p in a.runs.iterdir() if (p / 'config.yaml').exists()):
        cfg = yaml.safe_load((d / 'config.yaml').read_text())
        stats, best = load(d / 'stats.json'), load(d / 'best.json')
        final = load(d / 'eval' / 'validation_final.metrics.json')
        bd = final.get('by_difficulty', {})
        rows.append({
            'run': d.name, 'status': 'done' if stats else 'incomplete',
            'val_acc': final.get('accuracy'), 'easy': bd.get('easy', {}).get('acc'),
            'medium': bd.get('medium', {}).get('acc'), 'hard': bd.get('hard', {}).get('acc'),
            'invalid': final.get('invalid_rate'), 'truncated': final.get('truncated_rate'),
            'best_step': best.get('step'), 'best_val_acc': best.get('accuracy'),
            'params': stats.get('trainable_parameters'), 'steps': cfg['grpo']['steps'],
            'lora': f"r{cfg['lora']['r']} a{cfg['lora']['alpha']} {'+'.join(cfg['lora']['target_modules'])}",
            'prompt': cfg['prompt']['template'], 'reward': '+'.join(cfg['reward']['funcs']),
            'G': cfg['grpo']['num_generations'], 'beta': cfg['grpo']['beta'], 'lr': cfg['grpo']['learning_rate'],
            'temp': cfg['grpo']['temperature'], 'max_compl': cfg['grpo']['max_completion_length'],
            'eval_tokens': cfg['eval']['max_new_tokens'], 'rep_pen': cfg['eval']['repetition_penalty'],
            'train_min': round(stats['train_seconds'] / 60, 1) if stats else None,
            'gpu': stats.get('gpu'), 'seed': cfg['run']['seed'],
        })
    if not rows:
        print('no runs found'); return
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    fmt = lambda v: f'{v:.1%}' if isinstance(v, float) and v <= 1 and v >= 0 else ('' if v is None else str(v))
    cols = ['run', 'val_acc', 'easy', 'medium', 'hard', 'invalid', 'best_step', 'best_val_acc', 'params', 'lora', 'reward', 'train_min']
    print('| ' + ' | '.join(cols) + ' |\n|' + '---|' * len(cols))
    for r in rows:
        print('| ' + ' | '.join(fmt(r[c]) if c not in ('params', 'train_min') else str(r[c] or '') for c in cols) + ' |')
    print(f'\nWrote {a.out}')


if __name__ == '__main__':
    main()
