"""Exact inference script: greedy predictions for validation (with metrics) or test (Kaggle CSV).

With an adapter, the prompt template and decoding settings are read from the
adapter's inference_config.json (saved at training time), so inference always
uses the training prompt:

    python scripts/predict.py --adapter runs/<run>/adapter --data data/validation.csv --output preds/val
    python scripts/predict.py --adapter runs/<run>/adapter --data data/test.csv --output submissions/final

Frozen base model (no adapter), choosing the prompt and decoding explicitly:

    python scripts/predict.py --base --prompt starter --data data/validation.csv --output preds/base_val
    python scripts/predict.py --base --repetition-penalty model ...   # starter decoding (Qwen default 1.1)

Analysis only: with an adapter, --max-new-tokens / --repetition-penalty override the saved
settings; this is printed as a warning and recorded as decoding_overridden in the metrics.
Add --wandb to log metrics + a table of completions to the team W&B project (job_type=eval).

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
from arith_rl.evaluate import evaluate, flat_metrics, format_summary, output_path, wandb_table, write_outputs
from arith_rl.model import load_for_inference
from arith_rl.prompts import from_dict as template_from_dict, get_template, validate_template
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
    p.add_argument('--max-new-tokens', type=int,
                   help='base default 64. With --adapter this overrides the saved setting (analysis only, flagged).')
    p.add_argument('--repetition-penalty',
                   help="1.0 = pure greedy (base default); 'model' = Qwen default 1.1 (starter behaviour). "
                        "With --adapter this overrides the saved setting (analysis only, flagged in the output).")
    p.add_argument('--batch-size', type=int)
    p.add_argument('--limit', type=int, default=0, help='first N rows only (debugging)')
    p.add_argument('--wandb', action='store_true', help='log metrics and completions to W&B')
    p.add_argument('--wandb-group', help='W&B group, e.g. exp01_base_model')
    a = p.parse_args()

    if a.adapter:
        if a.prompt:
            p.error('with --adapter, the prompt comes from inference_config.json')
        meta = json.loads((a.adapter / INFERENCE_CONFIG).read_text())
        template = template_from_dict(meta['prompt_template'])
        model_cfg = ModelCfg(name=meta['base_model'], dtype=meta['dtype'],
                             attn_implementation=meta['attn_implementation'])
        max_new, rep, bs = meta['max_new_tokens'], meta['repetition_penalty'], meta['batch_size']
        name = meta['prompt_template_name']
    else:
        name = a.prompt or 'starter'
        template = get_template(name)
        model_cfg = ModelCfg()
        max_new, bs, rep = 64, 32, 1.0
    overridden = []
    if a.repetition_penalty is not None:
        new = None if a.repetition_penalty == 'model' else float(a.repetition_penalty)
        if a.adapter and new != rep:
            overridden.append(f'repetition_penalty {rep} -> {new}')
        rep = new
    if a.max_new_tokens is not None:
        if a.adapter and a.max_new_tokens != max_new:
            overridden.append(f'max_new_tokens {max_new} -> {a.max_new_tokens}')
        max_new = a.max_new_tokens
    if overridden:
        print(f'WARNING: decoding differs from the adapter\'s inference_config.json ({"; ".join(overridden)}). '
              'Analysis only, not the submission setting.')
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
    print(f'Saved {len(records)} predictions to {output_path(a.output, ".csv")}')
    if 'answer' not in rows[0] and not a.limit:
        check_submission(output_path(a.output, '.csv'), REPO_ROOT / 'data' / 'sample_submission.csv')
    if a.wandb:
        log_wandb(a, s, records)


def log_wandb(a, s, records):
    import wandb
    from arith_rl.config import WandbCfg
    w = WandbCfg()
    prefix = a.data.stem  # 'validation' or 'test'
    # e.g. 'test_pred_p2t_example_train': distinct from the training run 'p2t_example_train-<time>-j<job>'
    name = f"{'test' if prefix == 'test' else 'val'}_pred_{a.output.name}"
    run = wandb.init(project=w.project, entity=w.entity, job_type='eval', group=a.wandb_group,
                     name=name, config={k: v for k, v in s['inference'].items() if k != 'seconds'})
    run.summary.update(flat_metrics(s, prefix))
    run.log({f'{prefix}/predictions': wandb_table(records)})
    run.finish()


if __name__ == '__main__':
    main()
