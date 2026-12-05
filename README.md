# Deep Learning Project 2 (Fall 2026): LoRA + GRPO for Arithmetic Reasoning

We adapt the frozen **Qwen2.5-0.5B-Instruct** with a **LoRA adapter (≤ 1M trainable parameters)** trained by
**GRPO** (reinforcement learning with verifiable rewards) to solve integer arithmetic questions. Predictions
come from a single greedy completion (≤ 128 new tokens) ending in `FINAL: <integer>`.

> Team: _TBD_ · Kaggle team: _TBD_ · Report: _TBD_

## Repository layout

```
src/arith_rl/        the package
  parsing.py         fixed answer parser (verbatim from the starter kit) + failure diagnostics
  prompts.py         named, fixed prompt templates
  rewards.py         GRPO reward functions (registry)
  data.py            CSV loading, template tagging, filtering, curriculum ordering
  config.py          experiment config (defaults = starter baseline), YAML + CLI overrides
  model.py           base model / LoRA construction, parameter cap check, LoRA budget math
  evaluate.py        greedy generation, accuracy by difficulty/template, format diagnostics
  train.py           GRPO training loop (TRL), in-training validation, run artifacts
scripts/
  train.py           train an adapter from a config
  predict.py         EXACT INFERENCE SCRIPT (validation metrics or Kaggle submission)
  lora_budget.py     parameter counts for LoRA configurations
  collect_results.py aggregate all runs into results/summary.csv
  compare_evals.py   table of evaluation metrics files (*.metrics.json)
  download_model.py  pre-cache the base model (HPC login node)
configs/             one YAML per experiment (see configs/README.md)
slurm/               NYU HPC environment setup and job scripts
experiments/         one bash script per experiment (see EXPERIMENTS.md)
notebooks/           submit_job.ipynb: OOD job launcher (edit settings, Run All) · analysis.ipynb: curves,
                     accuracies, examples · run_on_hpc.ipynb: older launcher (superseded)
tests/               CPU-only tests (python tests/run_tests.py)
data/                train / validation / test CSVs (from the course)
project2_starterkit/ original starter kit, kept unmodified for reference and as the test oracle
EXPERIMENTS.md       log of every run
```

## Setup (NYU HPC)

```bash
git clone <repo-url> && cd <repo>          # on /scratch
# activate your Python environment (conda env / venv / overlay conda), then once:
bash slurm/setup_env.sh                    # torch cu126 (if missing) + pinned deps + model download + tests
wandb login                                # once; key is stored in ~/.netrc
# for sbatch: set ENV_ACTIVATE in slurm/env.sh and --account in slurm/*.sbatch
```

Pinned versions (from the starter kit): transformers 4.52.4, trl 0.18.1, peft 0.15.2, accelerate 1.7.0,
datasets 3.6.0; PyTorch 2.7.1 (cu126).

**Weights & Biases.** Training logs to the team project (`wandb.entity: the_distillers`, `wandb.project:
dl-project2-grpo`): every TRL metric (reward, reward std, zero-std fraction, KL, completion lengths), the greedy
validation accuracy during training (`val/accuracy`, `val/easy|medium|hard`, `val/tpl/<template>`), a final
summary, and a table of all final validation completions. Set `WANDB_MODE=offline` (sync later) or
`WANDB_MODE=disabled` to opt out, or `--set wandb.enabled=false`. Use `wandb.group` / `wandb.tags` to group ablations.

## Usage

```bash
mkdir -p logs
# pipeline check after any code change (5 steps, minutes)
sbatch slurm/train.sbatch configs/smoke.yaml

# frozen base model on validation
sbatch slurm/predict.sbatch preds/base_val --base --prompt starter --data data/validation.csv

# starter-kit GRPO baseline
sbatch slurm/train.sbatch configs/baseline.yaml

# an experiment = a config file and/or command-line overrides
sbatch slurm/train.sbatch configs/default.yaml run.name=beta0 grpo.beta=0.0

# Kaggle submission from a trained adapter (prompt + decoding read from the adapter)
sbatch slurm/predict.sbatch submissions/<name> --adapter runs/<run>/adapter --data data/test.csv

# summary table of all runs
python scripts/collect_results.py
```

**Experiments** are bash scripts in `experiments/` (documented in `EXPERIMENTS.md`):
`00_smoke.sh` (pipeline check), `01_base_model.sh`, `02_baseline_vs_easy_wins.sh`. Run them with
`sbatch slurm/run.sbatch bash experiments/<script>.sh`, directly in a GPU shell, or from OOD Jupyter
with `notebooks/submit_job.ipynb`: list the script(s) in its settings cell and **Run All**. It pulls the code,
checks packages/GPU/W&B, starts the job detached from the kernel (survives kernel restarts, no duplicate
launches), shows live progress and prints the result table.
`python scripts/compare_evals.py results/<exp>` prints a comparison table.

Inside an interactive GPU session (OOD Jupyter terminal, or a notebook cell with `!`), the same commands run
directly: `python scripts/train.py --config ...`, `python scripts/predict.py ...`.

### What a training run writes (`runs/<name>-<timestamp>[-j<jobid>]/`)

| file | contents |
|---|---|
| `config.yaml` | fully resolved config |
| `env.json` | library versions, GPU, git commit, SLURM job id |
| `history.json` | TRL logs: reward, reward_std, frac_reward_zero_std, completion lengths, clipped ratio, KL |
| `val_history.jsonl` | greedy validation accuracy (overall / difficulty / template) during training |
| `checkpoints/step_N/` | adapter at each in-training validation |
| `best.json` | best in-training validation step |
| `adapter/` | final adapter + `inference_config.json` (prompt text, decoding settings) |
| `eval/validation_final.*` | final validation predictions, traces, metrics |
| `stats.json` | trainable parameters, training time, peak GPU memory, GPU |

## Competition rules we enforce in code

- Trainable parameters are counted and asserted ≤ 1,000,000 before training (`model.apply_lora`).
- Inference is one greedy completion, `max_new_tokens ≤ 128` (asserted), a fixed prompt template, and the
  unmodified starter parser. The prompt never contains the row ID or difficulty (`prompts.validate_template`).
- The prompt and decoding settings used at inference are read from the adapter's `inference_config.json`,
  so the submission always uses the same prompt as training.
- Training uses `data/train.csv` only. Validation is used only for evaluation and model selection.
  No external data, generated problems, or answer computation at inference.

## Notes

- **Repetition penalty.** Qwen2.5-0.5B-Instruct's `generation_config.json` sets `repetition_penalty=1.1`,
  which greedy `generate` applies (the starter inherits it), while TRL samples during training with 1.0.
  The penalty discourages repeating digits already seen in the prompt or working, which hurts arithmetic.
  **We decode with 1.0** (pure greedy, matching training). `configs/baseline.yaml` pins the starter value
  (`null` = model default) so the supplied baseline is reported faithfully.

## Citations

- Qwen2.5 (Qwen Team, 2024); LoRA (Hu et al., 2021); GRPO / DeepSeekMath (Shao et al., 2024).
- Hugging Face TRL, PEFT, Transformers.
- Course starter kit (`project2_starterkit/`): baseline training/inference script, reward and parser.
- Parts of this codebase were written with the assistance of Claude Code (Anthropic).
