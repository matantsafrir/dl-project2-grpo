# CLAUDE.md: DL Project 2 (LoRA + GRPO arithmetic)

Full task: `project2.pdf`. Kaggle closes **2026-12-13 23:59 ET**; report (≤ 8 pages) due **2026-12-15 23:59 ET**.

## Hard rules (violating any of these disqualifies the submission)
- Base model `Qwen/Qwen2.5-0.5B-Instruct`, frozen. LoRA trainable params **≤ 1,000,000**. No other model/adapter.
- Train only on `data/train.csv`. Validation = eval/selection only. No external data, **no generated labeled problems**.
- Inference: **one greedy completion**, **≤ 128 new tokens**, fixed prompt template, fixed parser. No calculators,
  Python arithmetic, solvers, reranking, ensembling. The prompt must not use row ID or difficulty.
- `parsing.parse_answer` must stay byte-identical in behaviour to `project2_starterkit/reward.py` (tested).
- Optional SFT warm start: training Q/A only. GRPO must still run, and SFT-only results are reported separately.
  Building reasoning traces with Python is a rules risk. Prefer self-generated (rejection-sampled) traces.
- Deliverables: public GitHub repo (code, configs, seeds, adapter, submission CSV, exact inference script =
  `scripts/predict.py`), notebooks that print validation accuracy (overall + by difficulty) and trainable params.

## Data facts
- 1800 / 300 / 600 rows, equal easy/medium/hard. Exactly 6 templates:
  easy `N + N`, `N - N` · medium `N * N` (2-digit × 1-digit), `N + N * N` (1-digit factors) ·
  hard `(N - N) * N` (1-digit multiplier), `N * N - N` (**2-digit × 2-digit**, answers up to 9644: the bottleneck).
- All answers ≥ 0 (subtractions are constructed non-negative). No duplicates or overlap across splits.

## Environment
- Local Mac (M4, no CUDA) is for editing only. **No local ML env, by user choice.** Everything runs on **NYU HPC**.
  Matan: OOD Jupyter on cloud bursting (Project 1 used account `cs_gy_6923-2026fa`, partition `g2-standard-12` = L4,
  Singularity overlay conda; plain scripts launched from the notebook). Jonathan: Torch cluster (L40S) from his IDE, sbatch.
- W&B team entity `the_distillers`, project `dl-project2-grpo` (config `wandb:` section). Locally, only `python3 tests/run_tests.py` (stdlib) and `scripts/lora_budget.py` run.
- Pinned: transformers 4.52.4, trl 0.18.1, peft 0.15.2. API facts verified from the trl 0.18.1 source:
  reward funcs get dataset columns as kwargs; `shuffle_dataset=False` keeps dataset order (curriculum);
  logs include `frac_reward_zero_std`, `completions/clipped_ratio`, `rewards/<fn>/mean`;
  TRL's generation config uses repetition_penalty=1.0, while the model default (greedy eval) is **1.1**.

## Conventions
- Config defaults in `src/arith_rl/config.py` = exact starter baseline, EXCEPT `eval.repetition_penalty=1.0`
  (decided: pure greedy for all our runs; starter's 1.1 only in `configs/baseline.yaml`, for a faithful baseline). One YAML per experiment in `configs/`.
- New prompt → `prompts.TEMPLATES`; new reward → `rewards.py` with a unique `__name__`, added to `REWARDS`.
- Each experiment = a script in `experiments/` writing to `results/<exp>/` + W&B group `<exp>`; documented in
  `EXPERIMENTS.md` (question, setup, results table). Matan launches via `notebooks/submit_job.ipynb` (OOD: edit EXPERIMENTS in the settings cell, Run All).
  Before `git pull` on HPC, local notebook edits may need `git stash` if that notebook changed upstream.
- Run `python3 tests/run_tests.py` after touching parsing/prompts/rewards/data/config. Run the smoke config
  on HPC after touching train/evaluate/model.
- Team project. Keep code readable (TAs must reproduce). Commit only when asked.
