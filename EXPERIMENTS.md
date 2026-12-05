# Experiment log

One row per run. `python scripts/collect_results.py` regenerates the numeric table (`results/summary.csv`);
this file records **why** each run was done and what we learned.

| # | date | run dir | what changed (vs.) | val all | easy | med | hard | invalid | notes |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 12-05 | (eval only) | frozen base model, starter prompt, greedy 1.0 | 46.0 | 96 | 40 | 2 | 3.7 | ~7-token answers, no working |
| 1 | 12-05 | baseline-20261205-090251-j58231 | starter GRPO baseline as supplied | 46.7 | 97 | 41 | 2 | 0.0 | |
| 2 | 12-05 | easy_wins-20261205-090814-j58231 | 900 steps, 128 tokens, greedy 1.0 | 49.0 | 98 | 46 | 3 | 0.3 | +2.3 (noise range); N*N 78→90 |

## Experiment 1: frozen base model, decoding/length grid (no training)
`experiments/01_base_model.sh` → `results/exp01_base_model/`, W&B group `exp01_base_model`.
Starter prompt, full validation set, max_new_tokens {64, 128} × repetition_penalty {1.1 (starter), 1.0}.
**Question:** how much of the base model's error is truncation, decoding or format rather than arithmetic?
**Expectation:** 128 tokens cuts `truncated`/`no_final` failures on hard questions; 1.0 helps digit copying.

| eval | all | easy | med | hard | invalid | truncated |
|---|---|---|---|---|---|---|
| t64, 1.1 (= starter) | see W&B | | | | | |
| t64, 1.0 | 46.0 | 96 | 40 | 2 | 3.7 | 0.0 |
| t128, 1.1 | see W&B | | | | | |
| t128, 1.0 | 46.0 | 96 | 40 | 2 | 3.7 | 0.0 |

(1.1 result files were overwritten by a file-naming bug, since fixed; the 1.1 numbers are in W&B.)

**Result:** 64 vs. 128 tokens are *identical*: the base model answers in ~7 tokens (`FINAL: <guess>`), so
nothing is ever truncated. Per template: N+N 96%, N-N 96%, N*N 78%, (N-N)*N 4%, N+N*N 2%, N*N-N 0%.
Its 11 invalid answers include 6 correct calculations written on the FINAL line
(`FINAL: 86 + 5 * 7 = 86 + 35 = 121`), which the parser rejects.

## Experiment 2: supplied GRPO baseline vs. easy wins
`experiments/02_baseline_vs_easy_wins.sh` → `results/exp02_baseline_vs_easy_wins/`, W&B group of the same name.
Seed 42, LoRA q,v r8, starter prompt and reward for both. Easy wins = one full pass (900 steps vs. 150) +
128 completion tokens in training and eval + greedy 1.0. Re-evaluating the baseline adapter isolates the
decoding-only part; the last step bundles longer training with training at 128 tokens (not separated).

| eval | what it isolates | all | easy | med | hard | invalid |
|---|---|---|---|---|---|---|
| baseline as supplied (1.1, 64) | the course baseline | 46.7 | 97 | 41 | 2 | 0.0 |
| baseline adapter @ 1.0, 64 | + decoding fix | see W&B (file overwritten) | | | | |
| baseline adapter @ 1.0, 128 | + longer eval budget | 46.3 | 96 | 40 | 3 | 2.0 |
| easy_wins (900 steps, 128, 1.0) | + full pass, trained at 128 tokens | 49.0 | 98 | 46 | 3 | 0.3 |
| baseline_900 (900 steps, 64, 1.1) | fair arm: same length as easy_wins, starter settings | | | | | |

**Result:** decoding and token budget change nothing (answers are ~7 tokens). Longer training: +2.3 overall,
within noise; the only clear gain is N*N (78→90%). Hard stays at 2-3%.

**Diagnosis:** the starter prompt (ending "For example: FINAL: 42") makes the model skip working and guess.
The reward reinforces it: a bare guess earns 0.1 for valid format, while working written on the FINAL line
earns 0. On hard questions every guess is wrong → zero-variance groups → no GRPO signal toward reasoning.
**Next:** prompt that elicits step-by-step working before a separate FINAL line (test on base model first).

Caveat: one seed, 300 validation questions → a difference under roughly ±5 points may be noise.

## Planned / ideas
- [ ] Prompt design: plain-English arithmetic rules (order of operations, one step per line, 2-digit × 2-digit
      decomposition, "nothing after FINAL") vs. the starter prompt, on the base model first, then GRPO.
- [ ] Training completion length 64 → 128 (truncation before `FINAL:` on hard questions).
- [ ] Zero-variance groups: group size, temperature, curriculum / difficulty filtering, partial-credit rewards.
- [ ] LoRA placement and rank under the 1M cap (`python scripts/lora_budget.py`).
- [ ] Longer training (baseline sees only 300 of 1,800 prompts).
- [ ] Optional SFT warm start on self-generated correct traces (report SFT-only separately).
