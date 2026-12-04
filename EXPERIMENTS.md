# Experiment log

One row per run. `python scripts/collect_results.py` regenerates the numeric table (`results/summary.csv`);
this file records **why** each run was done and what we learned.

| # | date | run dir | what changed (vs.) | val all | easy | med | hard | invalid | notes |
|---|---|---|---|---|---|---|---|---|---|
| 0 | | | frozen base model, starter prompt | | | | | | |
| 1 | | | starter GRPO baseline (`configs/baseline.yaml`) | | | | | | |

## Planned / ideas
- [ ] Base model: starter prompt, 64 vs. 128 tokens, repetition penalty 1.1 (starter) vs. 1.0 (our default).
- [ ] Baseline adapter evaluated at 1.1 (as supplied) and 1.0, to isolate the decoding effect in the report.
- [ ] Prompt design: plain-English arithmetic rules (order of operations, one step per line, 2-digit × 2-digit
      decomposition, "nothing after FINAL") vs. the starter prompt, on the base model first, then GRPO.
- [ ] Training completion length 64 → 128 (truncation before `FINAL:` on hard questions).
- [ ] Zero-variance groups: group size, temperature, curriculum / difficulty filtering, partial-credit rewards.
- [ ] LoRA placement and rank under the 1M cap (`python scripts/lora_budget.py`).
- [ ] Longer training (baseline sees only 300 of 1,800 prompts).
- [ ] Optional SFT warm start on self-generated correct traces (report SFT-only separately).
