"""Step-level error table for evaluation traces (ANALYSIS ONLY; see src/arith_rl/steps.py).

    python scripts/step_errors.py results/exp09_prompts/*.jsonl [--examples]

For each .jsonl (records with 'completion', from predict.py or training evals): final accuracy (if labelled),
number of checked steps, and per step kind: wrong / total (error rate).
"""
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
from arith_rl.steps import KINDS, summarize


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    show = '--examples' in sys.argv
    files = [f for a in args for f in (sorted(Path(a).glob('*.jsonl')) if Path(a).is_dir() else [Path(a)])]
    print('| file | n | acc | steps | wrong | ' + ' | '.join(KINDS) + ' |\n|' + '---|' * (5 + len(KINDS)))
    for f in files:
        recs = [json.loads(l) for l in f.open()]
        if not recs or 'completion' not in recs[0]:
            continue
        s = summarize(recs)
        lab = [r for r in recs if 'correct' in r]
        acc = f"{100 * sum(r['correct'] for r in lab) / len(lab):.2f}%" if lab else ''
        cell = lambda k: (f"{s['by_kind'][k]['wrong']}/{s['by_kind'][k]['n']} ({100 * s['by_kind'][k]['rate']:.2f}%)"
                          if s['by_kind'][k]['n'] else '')
        print(f"| {f.stem} | {len(recs)} | {acc} | {s['steps']} | {s['wrong']} | " + ' | '.join(cell(k) for k in KINDS) + ' |')
        if show:
            for k, ex in s['examples'].items():
                print(f'    {k}: ' + '; '.join(ex))


if __name__ == '__main__':
    main()
