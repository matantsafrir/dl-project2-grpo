"""LoRA + GRPO training (trl==0.18.1, single GPU).

Produces a run directory:
    runs/<name>-<timestamp>[-j<slurm id>]/
        config.yaml          resolved config (defaults + YAML + --set overrides)
        env.json             library versions, GPU, git commit, SLURM job id
        history.json         TRL log history (reward, reward_std, frac_reward_zero_std, kl, lengths, ...)
        val_history.jsonl    greedy validation metrics during training (if eval.every_steps > 0)
        checkpoints/step_N/  adapter at each in-training evaluation (if eval.save_checkpoints)
        best.json            best in-training validation step
        adapter/             final adapter + inference_config.json
        eval/validation_final.{csv,jsonl,metrics.json}
        stats.json           trainable params, wall time, peak GPU memory, GPU name, W&B URL
        wandb/               local W&B files (if wandb.enabled)

W&B: we start the run ourselves (full resolved config + parameter count), then TRL's
built-in WandbCallback reuses it and logs every trainer metric against
`train/global_step`. Validation metrics are logged on the same axis under `val/`.
"""
import json
import os
import time

from .config import save_config
from .data import load_rows, order, resolve, select
from .evaluate import evaluate, format_summary, write_outputs
from .model import apply_lora, load_base
from .prompts import get_template, validate_template
from .rewards import get_rewards
from .utils import REPO_ROOT, environment, inference_meta, make_run_dir, save_adapter, write_json


def _wandb_metrics(s, prefix):
    """Flatten a metrics summary into W&B scalars: <prefix>/accuracy, <prefix>/easy, <prefix>/tpl/N * N - N, ..."""
    out = {f'{prefix}/accuracy': s['accuracy'], f'{prefix}/invalid_rate': s['invalid_rate'],
           f'{prefix}/truncated_rate': s['truncated_rate'], f'{prefix}/mean_tokens': s['mean_tokens']}
    out.update({f'{prefix}/{k}': v['acc'] for k, v in s['by_difficulty'].items()})
    out.update({f'{prefix}/tpl/{k}': v['acc'] for k, v in s['by_template'].items()})
    return out


def _init_wandb(cfg, run_dir, n_params, extra):
    import wandb
    w = cfg.wandb
    run = wandb.init(project=w.project, entity=w.entity, name=run_dir.name, group=w.group, tags=w.tags,
                     dir=str(run_dir), config={**cfg.to_dict(), 'trainable_parameters': n_params, **extra})
    print(f"W&B run: {getattr(run, 'url', None) or 'offline (upload later with: wandb sync <run_dir>/wandb/offline-run-*)'}")
    return run


def _validation_callback(cfg, tok, template, val_rows, run_dir, meta, wandb_run):
    from transformers import TrainerCallback

    class ValidationCallback(TrainerCallback):
        """Greedy validation accuracy every `eval.every_steps` optimizer steps (model selection only)."""

        def __init__(self):
            self.best = None

        def _run(self, model, step):
            t0 = time.monotonic()
            _, s = evaluate(model, tok, template, val_rows, cfg.eval.max_new_tokens, cfg.eval.batch_size,
                            cfg.eval.repetition_penalty)
            print(format_summary(s, f'validation @ step {step} ({time.monotonic() - t0:.0f}s)'), flush=True)
            entry = {'step': step, 'accuracy': s['accuracy'],
                     'by_difficulty': {k: v['acc'] for k, v in s['by_difficulty'].items()},
                     'by_template': {k: v['acc'] for k, v in s['by_template'].items()},
                     'invalid_rate': s['invalid_rate'], 'truncated_rate': s['truncated_rate'],
                     'mean_tokens': s['mean_tokens'], 'n': s['n']}
            with open(run_dir / 'val_history.jsonl', 'a') as f:
                f.write(json.dumps(entry) + '\n')
            if wandb_run is not None:
                wandb_run.log({**_wandb_metrics(s, 'val'), 'train/global_step': step})
            if cfg.eval.save_checkpoints and step > 0:
                save_adapter(model, tok, run_dir / 'checkpoints' / f'step_{step:05d}', meta)
            if step > 0 and (self.best is None or s['accuracy'] > self.best['accuracy']):
                self.best = entry
                write_json(run_dir / 'best.json', entry)

        def on_train_begin(self, args, state, control, model=None, **kw):
            self._run(model, 0)  # LoRA B is zero-initialised, so step 0 == base model (unless init_adapter)

        def on_step_end(self, args, state, control, model=None, **kw):
            if state.global_step % cfg.eval.every_steps == 0:
                self._run(model, state.global_step)

    return ValidationCallback()


def train(cfg):
    import torch
    from datasets import Dataset
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer

    run_dir = make_run_dir(cfg)
    save_config(cfg, run_dir / 'config.yaml')
    write_json(run_dir / 'env.json', environment())
    print(f'Run directory: {run_dir}')
    set_seed(cfg.run.seed)

    template = get_template(cfg.prompt.template)
    validate_template(template)
    model, tok, dtype = load_base(cfg.model)
    model, n_params = apply_lora(model, cfg.lora)

    rows = load_rows(resolve(cfg.data.train_path, REPO_ROOT))
    rows = order(select(rows, cfg.data.difficulties, cfg.data.templates), cfg.data.order, cfg.run.seed)
    ds = Dataset.from_list([{'prompt': template.messages(r['expression']), 'answer': r['answer'],
                             'difficulty': r['difficulty'], 'template': r['template']} for r in rows])

    # Fail loudly instead of letting TRL silently left-truncate long prompts.
    longest = max(len(tok.apply_chat_template(p, tokenize=True, add_generation_prompt=True)) for p in ds['prompt'])
    assert longest <= cfg.grpo.max_prompt_length, \
        f'longest prompt is {longest} tokens > grpo.max_prompt_length={cfg.grpo.max_prompt_length}'

    g = cfg.grpo
    prompts_per_step = g.per_device_train_batch_size * g.gradient_accumulation_steps // g.num_generations
    seen = g.steps * prompts_per_step
    print(f'{len(rows)} training prompts; {prompts_per_step} prompts x {g.num_generations} completions per step; '
          f'{g.steps} steps -> {seen} prompts ({seen / len(rows):.2f} passes); longest prompt {longest} tokens')

    wandb_run = _init_wandb(cfg, run_dir, n_params, {'prompts_seen': seen, 'n_train_rows': len(rows),
                                                     'longest_prompt_tokens': longest}) \
        if cfg.wandb.enabled and os.environ.get('WANDB_MODE') != 'disabled' else None

    bf16 = dtype == torch.bfloat16
    targs = GRPOConfig(
        output_dir=str(run_dir / 'trainer'), max_steps=g.steps, seed=cfg.run.seed,
        per_device_train_batch_size=g.per_device_train_batch_size,
        gradient_accumulation_steps=g.gradient_accumulation_steps, num_generations=g.num_generations,
        max_prompt_length=g.max_prompt_length, max_completion_length=g.max_completion_length,
        learning_rate=g.learning_rate, lr_scheduler_type=g.lr_scheduler_type, warmup_ratio=g.warmup_ratio,
        max_grad_norm=g.max_grad_norm, temperature=g.temperature, top_p=g.top_p, top_k=g.top_k,
        beta=g.beta, loss_type=g.loss_type, num_iterations=g.num_iterations, epsilon=g.epsilon,
        scale_rewards=g.scale_rewards, mask_truncated_completions=g.mask_truncated_completions,
        reward_weights=cfg.reward.weights, shuffle_dataset=(cfg.data.order == 'random'),
        fp16=not bf16, bf16=bf16, gradient_checkpointing=g.gradient_checkpointing,
        gradient_checkpointing_kwargs={'use_reentrant': False}, use_vllm=False,
        logging_steps=g.logging_steps, save_strategy='no', log_completions=g.log_completions,
        report_to='wandb' if wandb_run is not None else 'none', run_name=run_dir.name,
        remove_unused_columns=False, **g.extra)

    meta = inference_meta(cfg, template)
    callbacks = []
    if cfg.eval.every_steps > 0:
        val_rows = load_rows(resolve(cfg.data.val_path, REPO_ROOT))
        if cfg.eval.limit:
            val_rows = val_rows[:cfg.eval.limit]
        callbacks.append(_validation_callback(cfg, tok, template, val_rows, run_dir, meta, wandb_run))

    trainer = GRPOTrainer(model=model, args=targs, processing_class=tok,
                          reward_funcs=get_rewards(cfg.reward.funcs), train_dataset=ds, callbacks=callbacks)
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    train_seconds = time.monotonic() - start
    peak_train = torch.cuda.max_memory_allocated() / 2**30

    write_json(run_dir / 'history.json', trainer.state.log_history)
    save_adapter(trainer.model, tok, run_dir / 'adapter', meta)

    # Final greedy evaluation on the full validation set with the final adapter.
    val_rows = load_rows(resolve(cfg.data.val_path, REPO_ROOT))
    records, s = evaluate(trainer.model, tok, template, val_rows, cfg.eval.max_new_tokens, cfg.eval.batch_size,
                          cfg.eval.repetition_penalty)
    write_outputs(records, s, run_dir / 'eval' / 'validation_final')
    print(format_summary(s, 'validation (final adapter)'))

    stats = {'trainable_parameters': n_params, 'train_seconds': train_seconds,
             'peak_allocated_gib_train': peak_train, 'gpu': torch.cuda.get_device_name(),
             'steps': g.steps, 'prompts_seen': seen, 'seed': cfg.run.seed,
             'final_val_accuracy': s['accuracy'],
             'wandb_url': wandb_run.url if wandb_run is not None else None}
    write_json(run_dir / 'stats.json', stats)
    print(json.dumps(stats, indent=2))

    if wandb_run is not None:
        import wandb
        wandb_run.summary.update({**_wandb_metrics(s, 'final_val'), **{k: v for k, v in stats.items() if k != 'wandb_url'}})
        best = json.loads((run_dir / 'best.json').read_text()) if (run_dir / 'best.json').exists() else None
        if best:
            wandb_run.summary.update({'best_val/accuracy': best['accuracy'], 'best_val/step': best['step']})
        cols = ['id', 'expression', 'difficulty', 'template', 'answer', 'prediction', 'correct', 'format',
                'num_tokens', 'truncated', 'completion']
        wandb_run.log({'final_val/predictions': wandb.Table(columns=cols, data=[[r[c] for c in cols] for r in records]),
                       'train/global_step': g.steps})
        wandb_run.finish()
    return run_dir
