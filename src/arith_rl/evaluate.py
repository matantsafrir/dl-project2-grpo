"""Deterministic greedy inference + metrics (shared by predict.py and the training callback).

Competition inference rules enforced here: one greedy completion per question,
at most 128 new tokens, fixed prompt template, fixed parser, and the prompt never
sees the row id or difficulty.

Decoding note: Qwen2.5-0.5B-Instruct's generation_config.json sets
repetition_penalty=1.1, which greedy `generate` applies unless overridden. The
starter's predict inherits it, while TRL's training sampler uses 1.0.
We use 1.0 (pure greedy, matches training). `repetition_penalty=None` keeps the
model default 1.1, used only to reproduce the starter baseline faithfully.
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from .config import MAX_NEW_TOKENS_CAP
from .parsing import INVALID, OK, diagnose, parse_answer


def _eos_ids(model, tok):
    ids = model.generation_config.eos_token_id
    ids = list(ids) if isinstance(ids, (list, tuple)) else [ids]
    return set(i for i in ids + [tok.eos_token_id, tok.pad_token_id] if i is not None)


def generate(model, tok, template, expressions, max_new_tokens, batch_size, repetition_penalty=None):
    """Greedy completions for a list of expressions. Returns dicts with text and length info."""
    import torch
    assert max_new_tokens <= MAX_NEW_TOKENS_CAP, 'competition allows at most 128 new tokens'
    eos = _eos_ids(model, tok)
    extra = {} if repetition_penalty is None else {'repetition_penalty': repetition_penalty}
    was_training = model.training
    model.eval()
    out = []
    try:
        for i in range(0, len(expressions), batch_size):
            batch = expressions[i:i + batch_size]
            prompts = [tok.apply_chat_template(template.messages(e), tokenize=False, add_generation_prompt=True)
                       for e in batch]
            inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors='pt').to(model.device)
            with torch.inference_mode():
                ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                     pad_token_id=tok.pad_token_id, use_cache=True, **extra)
            gen = ids[:, inputs['input_ids'].shape[1]:]
            texts = tok.batch_decode(gen, skip_special_tokens=True)
            for row, text in zip(gen.tolist(), texts):
                end = next((j + 1 for j, t in enumerate(row) if t in eos), None)
                out.append({'completion': text,
                            'num_tokens': end if end is not None else len(row),
                            'truncated': end is None})
    finally:
        if was_training:
            model.train()
    return out


def score(rows, generations):
    """Attach prediction, correctness and failure category to each row."""
    records = []
    for r, g in zip(rows, generations):
        pred = parse_answer(g['completion'])
        rec = {'id': r['id'], 'expression': r['expression'], 'difficulty': r.get('difficulty'),
               'template': r.get('template'), 'prediction': pred, 'format': diagnose(g['completion']),
               **g}
        if 'answer' in r and r['answer'] != '':
            rec['answer'] = int(r['answer'])
            rec['correct'] = pred == rec['answer']
        records.append(rec)
    return records


def summarize(records):
    """Accuracy overall / by difficulty / by template, plus format and length diagnostics."""
    def acc(rs):
        return {'acc': sum(r['correct'] for r in rs) / len(rs), 'n': len(rs)}

    s = {'n': len(records),
         'invalid_rate': sum(r['prediction'] == INVALID for r in records) / len(records),
         'truncated_rate': sum(r['truncated'] for r in records) / len(records),
         'mean_tokens': sum(r['num_tokens'] for r in records) / len(records),
         'format_counts': dict(Counter(r['format'] for r in records))}
    if records and 'correct' in records[0]:
        s['accuracy'] = acc(records)['acc']
        for key in ('difficulty', 'template'):
            groups = defaultdict(list)
            for r in records:
                groups[r[key]].append(r)
            s[f'by_{key}'] = {k: acc(v) for k, v in sorted(groups.items())}
        wrong_valid = [r for r in records if not r['correct'] and r['format'] == OK]
        s['wrong_but_valid_rate'] = len(wrong_valid) / len(records)
    return s


def format_summary(s, title=''):
    lines = [f'== {title} ==' if title else '==']
    if 'accuracy' in s:
        lines.append(f"all: {s['accuracy']:.2%} (n={s['n']})")
        for d in ('easy', 'medium', 'hard'):
            if d in s['by_difficulty']:
                v = s['by_difficulty'][d]
                lines.append(f"{d}: {v['acc']:.2%} (n={v['n']})")
        lines.append('by template: ' + ', '.join(f"'{k}' {v['acc']:.1%}" for k, v in s['by_template'].items()))
        lines.append(f"wrong-but-valid: {s['wrong_but_valid_rate']:.1%}")
    lines.append(f"invalid: {s['invalid_rate']:.1%}  truncated: {s['truncated_rate']:.1%}  "
                 f"mean tokens: {s['mean_tokens']:.1f}  formats: {s['format_counts']}")
    return '\n'.join(lines)


def flat_metrics(s, prefix):
    """Flatten a summary into scalars for W&B: <prefix>/accuracy, <prefix>/easy, <prefix>/tpl/N * N - N, ..."""
    out = {f'{prefix}/invalid_rate': s['invalid_rate'], f'{prefix}/truncated_rate': s['truncated_rate'],
           f'{prefix}/mean_tokens': s['mean_tokens']}
    if 'accuracy' in s:
        out[f'{prefix}/accuracy'] = s['accuracy']
        out.update({f'{prefix}/{k}': v['acc'] for k, v in s['by_difficulty'].items()})
        out.update({f'{prefix}/tpl/{k}': v['acc'] for k, v in s['by_template'].items()})
    return out


RECORD_COLUMNS = ['id', 'expression', 'difficulty', 'template', 'answer', 'prediction', 'correct', 'format',
                  'num_tokens', 'truncated', 'completion']


def wandb_table(records):
    import wandb
    cols = [c for c in RECORD_COLUMNS if c in records[0]]
    return wandb.Table(columns=cols, data=[[r[c] for c in cols] for r in records])


def output_path(prefix, ext):
    """<prefix><ext>. Not Path.with_suffix, which would eat dots in names like 'adapter_rp1.0_t64'."""
    return Path(f'{prefix}{ext}')


def write_outputs(records, summary, out_prefix):
    """Writes <prefix>.csv (id,answer: Kaggle format), <prefix>.jsonl (traces), <prefix>.metrics.json."""
    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path(out_prefix, '.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['id', 'answer'])
        w.writeheader()
        w.writerows({'id': r['id'], 'answer': r['prediction']} for r in records)
    with open(output_path(out_prefix, '.jsonl'), 'w') as f:
        for r in records:
            f.write(json.dumps(r) + '\n')
    with open(output_path(out_prefix, '.metrics.json'), 'w') as f:
        json.dump(summary, f, indent=2)


def evaluate(model, tok, template, rows, max_new_tokens, batch_size, repetition_penalty=None):
    gens = generate(model, tok, template, [r['expression'] for r in rows], max_new_tokens, batch_size,
                    repetition_penalty)
    records = score(rows, gens)
    return records, summarize(records)
