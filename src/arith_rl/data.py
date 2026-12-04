"""CSV loading, template tagging, filtering and ordering (no ML dependencies).

The dataset has exactly six expression templates (two per difficulty):
    easy:   'N + N', 'N - N'
    medium: 'N * N', 'N + N * N'
    hard:   '(N - N) * N', 'N * N - N'
`template_of` maps an expression to its template string; it is used only for
analysis and data selection during training, never inside the prompt.
"""
import csv
import random
import re
from pathlib import Path

DIFFICULTIES = ('easy', 'medium', 'hard')


def load_rows(path):
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r['template'] = template_of(r['expression'])
        if 'answer' in r and r['answer'] != '':
            r['answer'] = int(r['answer'])
    return rows


def template_of(expression):
    return re.sub(r'\d+', 'N', expression.strip())


def select(rows, difficulties=None, templates=None):
    """Keep rows whose difficulty / template is in the given lists (None = keep all)."""
    if difficulties:
        bad = set(difficulties) - set(DIFFICULTIES)
        assert not bad, f'unknown difficulties {bad}'
        rows = [r for r in rows if r['difficulty'] in difficulties]
    if templates:
        rows = [r for r in rows if r['template'] in templates]
    assert rows, 'data selection left no rows'
    return rows


def order(rows, mode, seed):
    """Return rows in training order.

    random:        shuffled (TRL also reshuffles each epoch unless shuffle is off)
    by_difficulty: easy -> medium -> hard, shuffled within each difficulty.
                   Requires the trainer's shuffle_dataset=False (train.py handles this).
    """
    rng = random.Random(seed)
    rows = list(rows)
    if mode == 'random':
        rng.shuffle(rows)
        return rows
    if mode == 'by_difficulty':
        out = []
        for d in DIFFICULTIES:
            group = [r for r in rows if r['difficulty'] == d]
            rng.shuffle(group)
            out.extend(group)
        return out
    raise ValueError(f'unknown order mode {mode!r}')


def resolve(path, root):
    p = Path(path)
    return p if p.is_absolute() else Path(root) / p
