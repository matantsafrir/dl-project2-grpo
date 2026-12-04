"""Exact inference script: greedy predictions for validation (with metrics) or test (Kaggle CSV).

With an adapter, the prompt template and decoding settings are read from the
adapter's inference_config.json (saved at training time), so inference always
uses the training prompt:

    python scripts/predict.py --adapter runs/<run>/adapter --data data/validation.csv --output preds/val
    python scripts/predict.py --adapter runs/<run>/adapter --data data/test.csv --output submissions/final

Frozen base model (no adapter), choosing the prompt and decoding explicitly:

    python scripts/predict.py --base --prompt starter --data data/validation.csv --output preds/base_val
    python scripts/predict.py --base --repetition-penalty model ...   # starter decoding (Qwen default 1.1)

Outputs: <output>.csv (id,answer), <output>.jsonl (full traces), <output>.metrics.json.
For test data the CSV is checked against data/sample_submission.csv.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import _bootstrap  # noqa: F401
from arith_rl.config import MAX_NEW_TOKENS_CAP, ModelCfg
from arith_rl.data import load_rows
from arith_rl.evaluate import evaluate, format_summary, write_outputs
from arith_rl.model import load_for_inference
from arith_rl.prompts import PromptTemplate, get_template, validate_template
from arith_rl.utils import INFERENCE_CONFIG, REPO_ROOT, environment


def check_submission(csv_path, sample_path):
    with open(sample_path, newline='') as f:
        sample_ids = [r['id'] for r in csv.DictReader(f)]
    with open(csv_path, newline='') as f:
        rows = list(csv.DictReader(f))
    assert [r['id'] for r in rows] == sample_ids, 'submission ids/order differ from sample_submission.csv'
    assert all(r['answer'].lstrip('-').isdigit() for r in rows), 'every answer must be an integer'
    print(f'Submission OK: {len(rows)} rows match {sample_path.name}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument('--adapter', type=Path, help='adapter directory containing inference_config.json')
    src.add_argument('--base', action='store_true', help='frozen base model, no adapter')
    p.add_argument('--data', type=Path, default=REPO_ROOT / 'data' / 'validation.csv')
    p.add_argument('--output', type=Path, required=True, help='output prefix (no extension)')
    p.add_argument('--prompt', help='prompt template name (base model only)')
    p.add_argument('--max-new-tokens', type=int, help='override (base model only)')
    p.add_argument('--repetition-penalty',
                   help="1.0 = pure greedy (base default); 'model' = Qwen default 1.1 (starter behaviour). "
                        "With --adapter this overrides the saved setting (analysis only, flagged in the output).")
    p.add_argument('--batch-size', type=int)
    p.add_argument('--limit', type=int, default=0, help='first N rows only (debugging)')
    a = p.parse_args()

    if a.adapter:
        if a.prompt or a.max_new_tokens:
            p.error('with --adapter, the prompt and max_new_tokens come from inference_config.json')
        meta = json.loads((a.adapter / INFERENCE_CONFIG).read_text())
        template = PromptTemplate(**meta['prompt_template'])
        model_cfg = ModelCfg(name=meta['base_model'], dtype=meta['dtype'],
                             attn_implementation=meta['attn_implementation'])
        max_new, rep, bs = meta['max_new_tokens'], meta['repetition_penalty'], meta['batch_size']
        name = meta['prompt_template_name']
    else:
        name = a.prompt or 'starter'
        template = get_template(name)
        model_cfg = ModelCfg()
        max_new = a.max_new_tokens or 64
        bs = 32
        rep = 1.0
    overridden = False
    if a.repetition_penalty is not None:
        new = None if a.repetition_penalty == 'model' else float(a.repetition_penalty)
        overridden = bool(a.adapter) and new != rep
        rep = new
        if overridden:
            print('WARNING: repetition penalty differs from the adapter\'s inference_config.json (analysis only, '
                  'not the submission setting)')
    bs = a.batch_size or bs
    validate_template(template)
    assert max_new <= MAX_NEW_TOKENS_CAP

    rows = load_rows(a.data)
    if a.limit:
        rows = rows[:a.limit]
    model, tok = load_for_inference(model_cfg, a.adapter)
    n_lora = sum(p.numel() for n_, p in model.named_parameters() if 'lora_' in n_)
    print(f'Adapter: {a.adapter or "none (base model)"} | LoRA parameters: {n_lora:,} | prompt: {name!r} | '
          f'max_new_tokens={max_new} repetition_penalty={rep if rep is not None else "model default"} batch={bs}')

    t0 = time.monotonic()
    records, s = evaluate(model, tok, template, rows, max_new, bs, rep)
    s['inference'] = {'adapter': str(a.adapter) if a.adapter else None, 'prompt_template_name': name,
                      'prompt_template': template.to_dict(), 'max_new_tokens': max_new,
                      'repetition_penalty': rep, 'decoding_overridden': overridden, 'batch_size': bs, 'data': str(a.data),
                      'seconds': time.monotonic() - t0, 'lora_parameters': n_lora, **environment()}
    write_outputs(records, s, a.output)
    print(format_summary(s, a.data.name))
    print(f'Saved {len(records)} predictions to {a.output.with_suffix(".csv")}')
    if 'answer' not in rows[0] and not a.limit:
        check_submission(a.output.with_suffix('.csv'), REPO_ROOT / 'data' / 'sample_submission.csv')


if __name__ == '__main__':
    main()
