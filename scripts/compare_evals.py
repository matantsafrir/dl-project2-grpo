"""Markdown table comparing evaluation metrics files (*.metrics.json).

    python scripts/compare_evals.py results/exp01_base_model [more dirs or files ...]
"""
import json
import sys
from pathlib import Path


def rows(paths):
    for p in map(Path, paths):
        if not p.exists():
            print(f'(skipping missing {p})')
            continue
        for f in sorted(p.glob('*.metrics.json')) if p.is_dir() else [p]:
            yield f.name.replace('.metrics.json', ''), json.loads(f.read_text())


def main():
    cols = ['eval', 'all', 'easy', 'medium', 'hard', 'invalid', 'truncated', 'tokens', 'max_new', 'rep_pen', 'notes']
    print('| ' + ' | '.join(cols) + ' |\n|' + '---|' * len(cols))
    for name, s in rows(sys.argv[1:] or ['results']):
        inf = s.get('inference', {})
        bd = s.get('by_difficulty', {})
        pct = lambda v: f'{v:.1%}' if v is not None else ''
        rp = inf.get('repetition_penalty', 'n/a')
        cells = [name, pct(s.get('accuracy')), *(pct(bd.get(d, {}).get('acc')) for d in ('easy', 'medium', 'hard')),
                 pct(s['invalid_rate']), pct(s['truncated_rate']), f"{s['mean_tokens']:.0f}",
                 str(inf.get('max_new_tokens', '')), '1.1 (model)' if rp is None else str(rp),
                 'decoding overridden' if inf.get('decoding_overridden') else '']
        print('| ' + ' | '.join(cells) + ' |')


if __name__ == '__main__':
    main()
