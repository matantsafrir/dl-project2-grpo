# Experiment log

One row per run. `python scripts/collect_results.py` regenerates the numeric table (`results/summary.csv`);
this file records **why** each run was done and what we learned.

| # | date | run dir | what changed (vs.) | val all | easy | med | hard | invalid | notes |
|---|---|---|---|---|---|---|---|---|---|
| 0 | | | frozen base model, starter prompt | | | | | | |
| 1 | | | starter GRPO baseline (`configs/baseline.yaml`) | | | | | | |

## Experiment 1: frozen base model, decoding/length grid (no training)
`experiments/01_base_model.sh` → `results/exp01_base_model/`, W&B group `exp01_base_model`.
Starter prompt, full validation set, max_new_tokens {64, 128} × repetition_penalty {1.1 (starter), 1.0}.
**Question:** how much of the base model's error is truncation, decoding or format rather than arithmetic?
**Expectation:** 128 tokens cuts `truncated`/`no_final` failures on hard questions; 1.0 helps digit copying.

| eval | all | easy | med | hard | invalid | truncated |
|---|---|---|---|---|---|---|
| t64, 1.1 (= starter) | | | | | | |
| t64, 1.0 | | | | | | |
| t128, 1.1 | | | | | | |
| t128, 1.0 | | | | | | |

## Experiment 2: supplied GRPO baseline vs. easy wins
`experiments/02_baseline_vs_easy_wins.sh` → `results/exp02_baseline_vs_easy_wins/`, W&B group of the same name.
Seed 42, LoRA q,v r8, starter prompt and reward for both. Easy wins = one full pass (900 steps vs. 150) +
128 completion tokens in training and eval + greedy 1.0. Re-evaluating the baseline adapter isolates the
decoding-only part; the last step bundles longer training with training at 128 tokens (not separated).

| eval | what it isolates | all | easy | med | hard | invalid |
|---|---|---|---|---|---|---|
| baseline as supplied (1.1, 64) | the course baseline | | | | | |
| baseline adapter @ 1.0, 64 | + decoding fix | | | | | |
| baseline adapter @ 1.0, 128 | + longer eval budget | | | | | |
| easy_wins (900 steps, 128, 1.0) | + full pass, trained at 128 tokens | | | | | |

Caveat: one seed, 300 validation questions → a difference under roughly ±5 points may be noise.

## Planned / ideas
- [ ] Prompt design: plain-English arithmetic rules (order of operations, one step per line, 2-digit × 2-digit
      decomposition, "nothing after FINAL") vs. the starter prompt, on the base model first, then GRPO.
- [ ] Training completion length 64 → 128 (truncation before `FINAL:` on hard questions).
- [ ] Zero-variance groups: group size, temperature, curriculum / difficulty filtering, partial-credit rewards.
- [ ] LoRA placement and rank under the 1M cap (`python scripts/lora_budget.py`).
- [ ] Longer training (baseline sees only 300 of 1,800 prompts).
- [ ] Optional SFT warm start on self-generated correct traces (report SFT-only separately).
