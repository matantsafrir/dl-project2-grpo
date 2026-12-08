# Experiment log

One row per run. `python scripts/collect_results.py` regenerates the numeric table (`results/summary.csv`);
this file records **why** each run was done and what we learned.

| # | date | run dir | what changed (vs.) | val all | easy | med | hard | invalid | notes |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 12-05 | (eval only) | frozen base model, starter prompt, greedy 1.0 | 46.0 | 96 | 40 | 2 | 3.7 | ~7-token answers, no working |
| 1 | 12-05 | baseline-20261205-090251-j58231 | starter GRPO baseline as supplied | 46.7 | 97 | 41 | 2 | 0.0 | |
| 2 | 12-05 | easy_wins-20261205-090814-j58231 | 900 steps, 128 tokens, greedy 1.0 | 49.0 | 98 | 46 | 3 | 0.3 | +2.3 (noise range); N*N 78→90 |
| 3 | 12-05 | baseline_900 | starter recipe, 900 steps | 50.0 | 98 | 48 | 4 | 0.0 | new reference |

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
| baseline_900 (900 steps, 64, 1.1) | fair arm: same length as easy_wins, starter settings | 50.0 | 98 | 48 | 4 | 0.0 |

**Fair comparison (both 900 steps):** baseline_900 50.0% vs. easy_wins 49.0%: 128 tokens + greedy 1.0 make no
difference (answers are ~7 tokens). The whole gain over the supplied baseline (46.7%) comes from training
length (150 → 900 steps, +3.3 points; borderline given noise). **New reference: baseline_900.**

**Result:** decoding and token budget change nothing (answers are ~7 tokens). Longer training: +2.3 overall,
within noise; the only clear gain is N*N (78→90%). Hard stays at 2-3%.

**Diagnosis:** the starter prompt (ending "For example: FINAL: 42") makes the model skip working and guess.
The reward reinforces it: a bare guess earns 0.1 for valid format, while working written on the FINAL line
earns 0. On hard questions every guess is wrong → zero-variance groups → no GRPO signal toward reasoning.
**Next:** prompt that elicits step-by-step working before a separate FINAL line (test on base model first).

Caveat: one seed, 300 validation questions → a difference under roughly ±5 points may be noise.

## Experiment 3: prompt test
`experiments/03_prompts.sh` (all) = `03a_prompts_base.sh` (phase A) + `03b/03c/03d_train_*.sh` (phase B)
→ `results/exp03_prompts/`, W&B group `exp03_prompts`. `03_prompts_parallel.sh` does the same with the three
training runs in parallel (round-robin over the session's GPUs; per-run logs in `logs/exp03_*.log`).
Prompts in `src/arith_rl/prompts.py`:

| prompt | idea |
|---|---|
| P0 `starter` | control (ends with "For example: FINAL: 42", which the model copies) |
| P1 `steps` | steps first, one operation per line, strict "FINAL alone on the last line"; no example |
| P2 `steps_example` | rules (incl. split 2-digit multiplications into tens and ones) + one worked example in the prompt |
| P3 `steps_fewshot` | same rules as system message + two worked examples as earlier chat turns |

Examples use made-up expressions not in any split (tested). Everything else = easy_wins (900 steps, 128 tokens,
greedy 1.0), so **control = easy_wins** (49.0%). TA check pending: fixed worked examples in the prompt.

| eval | all | easy | med | hard | invalid | truncated | mean tokens |
|---|---|---|---|---|---|---|---|
| base, P0 starter | 46.0 | 96 | 40 | 2 | 3.7 | 0.0 | 7 |
| base, P1 steps | 45.7 | 93 | 42 | 2 | 15.3 | 0.0 | 9 |
| base, P2 steps_example | 29.3 | 0 | 2 | 86 | 48.3 | 1.0 | 33 |
| base, P3 steps_fewshot | 90.0 | 90 | 100 | 80 | 3.0 | 0.0 | 24 |
| trained, P0 = easy_wins (control) | 49.0 | 98 | 46 | 3 | 0.3 | 0.0 | 7 |
| trained, P1 | 49.7 | 97 | 48 | 4 | 0.3 | 0.0 | 7 |
| trained, P2 | **98.3** | 100 | 99 | 96 | 0.0 | 0.0 | 29 |
| trained, P3 | 94.3 | 100 | 100 | 83 | 0.0 | 0.0 | 24 |

**Result:** the prompt is the bottleneck. Trained P2 reaches 98.3% (+49 over the control; hard 3% → 96%).
Untrained ranking differs (P3 90% > P0 46% > P2 29%), so untrained accuracy does not predict trained accuracy.
P1 (instructions only) barely changes behaviour. P2 > P3 after training, mainly on hard questions (96 vs. 83).

**Why (from the answers):**
- P2 makes the model use the tens/ones split on 2-digit × 2-digit products (untrained: 40/50 `N * N - N`
  answers; P3: 1/50). P3's model multiplies in one step (often wrong) and sometimes subtracts backwards
  (`38 - 976 = -938`). After training, `N * N - N`: P2 92%, P3 68%.
- Untrained P2 over-copies its example (turns `69 - 41` into `69 * 41 = ...`): easy 0%. GRPO fixes it by step 200.
- P1 stays a ~7-token guesser; instructions alone don't change behaviour.
- Curves: P2 reaches 96% by step 200 and plateaus at ~98% from step 400-600; P3 plateaus at ~94-95%.
  900 steps are more than enough for P2.
- **Decision: P2 (`steps_example`) is the new reference (98.3%).** Pending exp04: switch to P2-train if equal.

Also watch `frac_reward_zero_std` in W&B: lower = more questions give GRPO a learning signal.

## Experiment 4: worked examples from the training set (P2-train, P3-train)
`experiments/04_prompt_train_examples.sh` → `results/exp04_prompt_train_examples/`, W&B group of the same name.
P2/P3's worked examples are made up (`47 * 26 - 58`, `38 + 6 * 7`). The -train versions use training questions
of the same shapes instead (train_0181 `36 * 53 - 69`; P3-train also train_0014 `13 + 7 * 8`), so the prompt adds
nothing beyond the provided training data. Both -train runs train in parallel (`experiments/run_parallel.sh`).
**Question:** is the made-up vs. training-example difference only noise? If so, use the -train version.

| eval | all | easy | med | hard | invalid | truncated |
|---|---|---|---|---|---|---|
| base, P2 | 29.3 | 0 | 2 | 86 | 48.3 | 1.0 |
| base, P2-train | 30.3 | 0 | 3 | 88 | 46.0 | 0.7 |
| base, P3 | 90.0 | 90 | 100 | 80 | 3.0 | 0.0 |
| base, P3-train | 91.0 | 92 | 100 | 81 | 2.7 | 0.0 |
| trained, P2 (from exp03) | 98.3 | 100 | 99 | 96 | 0.0 | 0.0 |
| trained, P2-train | **98.3** | 100 | 100 | 95 | 0.0 | 0.0 |
| trained, P3 (from exp03) | 94.3 | 100 | 100 | 83 | 0.0 | 0.0 |
| trained, P3-train | 95.3 | 100 | 100 | 86 | 0.0 | 0.0 |

**Result:** the source of the worked example makes no difference (P2 = P2-train = 98.3%; P3 vs. P3-train
within 1 point; untrained P2-train also uses the tens/ones split in 40/50 `N * N - N`). Curves nearly identical.
Re-running the untrained P2/P3 reproduced exp03 exactly (evaluation is deterministic).
**Decision: P2-train (`steps_example_train`, run `p2t_example_train`) is the new reference: 98.3%.**

## Experiment 5: first Kaggle submissions
`experiments/05_kaggle_submissions.sh` → `submissions/<model>.csv` (+ `.jsonl` traces), validation re-check in
`results/exp05_kaggle_submissions/`. Each model uses its adapter's saved inference settings.

| model | validation (training end) | validation re-check | Kaggle public |
|---|---|---|---|
| baseline_900 | 50.0 | | |
| easy_wins | 49.0 | | |
| p2t_example_train (reference) | 98.3 | | |
| p3t_fewshot_train | 95.3 | | |

## Experiment 6: LoRA setups under the 1M cap
`experiments/06_lora.sh` → `results/exp06_lora/` (metrics, all validation answers, validation histories, stats,
plus the reference's answers), W&B group `exp06_lora`. All runs: P2-train prompt, 900 steps, 128 tokens,
alpha = 2 x rank; only the LoRA setup changes. Runs as two parallel pairs (a first attempt with all four at
once on one GPU was killed after ~1 minute, most likely out of memory). Pair 2 was lost twice to the Jupyter
session ending (2 h time limit; then "CANCELLED by 0", i.e. by the system), so `06_lora_part2.sh` reran
mlp_r2 and all_r1 was finally run alone (`06e`). All four finished 900 steps (A100, 51-79 min each).
Context: all 5 remaining P2-train errors are `a * b - c` carrying mistakes (off by 100/1000 in `57 * 70`-type
products or 4-digit additions) plus one dropped `- c` when the second factor ends in 0.

| run | modules | rank | params | all | easy | med | hard | `a*b-c` | vs reference (fixed / broke) |
|---|---|---|---|---|---|---|---|---|---|
| reference P2-train | q,v | 8 | 540,672 | 98.3 | 100 | 100 | 95 | 45/50 | |
| lora_qv_r14 | q,v | 14 | 946,176 | 98.7 | 100 | 100 | 96 | 46/50 | 2 / 1 |
| **lora_qkvo_r7** | q,k,v,o | 7 | 946,176 | **99.0** | 100 | 100 | 97 | 47/50 | 2 / 0 |
| lora_mlp_r2 | gate,up,down | 2 | 829,440 | 98.0 | 100 | 99 | 95 | 45/50 | 1 / 2 |
| lora_all_r1 | all 7 | 1 | 549,888 | 97.3 | 100 | 99 | 93 | 43/50 | 2 / 5 |

- Differences are 1-5 questions out of 300, so within noise individually. But the pattern is consistent: the two
  attention-only setups with more parameters sit at or above the reference at every check from step 200 on,
  while setups that touch the MLP are lower and slower early (step 100: 95/95/94 vs 90/87).
- qkvo_r7 is the only setup that strictly dominates the reference (fixes 2, breaks none).
- Three questions are wrong in **every** run (`63*73-16`, `57*79-22`, `48*64-67`): carry errors inside the
  tens/ones split (`4410+189=4609`, `2880+192=2072`, `57*70=4090`). LoRA setup does not fix these.
- Units-digit-0 (`59*80-82`, `47*70-90`): qkvo_r7 and qv_r14 get both; mlp_r2 / all_r1 still drop the `- c` step
  on one of them. all_r1 also has one repetition loop (`79 * 9 = 79 * 9 = ...`, truncated).

Recommendation (pending team decision): **qkvo_r7 as the new reference** (99.0%, 946,176 params).
Kaggle public (`experiments/06k_kaggle_submissions.sh`, both saved-adapter validation checks OK): lora_qkvo_r7
**0.98888** and lora_qv_r14 **0.98888** (178/180), vs. P2-train 0.97777 (176/180). The two differ on 9 of the 600
test answers (12 vs. P2-train), mostly `a*b-c`. Test answers were not checked by us (selection = validation only).
Next: units-digit-0 rule is not needed on validation for qkvo_r7 (but test has 11 such questions); the remaining
errors are carries in the split, so next is the curriculum + hard-focused round (vs. an equal-length control).

## Experiment 7: curriculum and a hard-focused second round
`experiments/07_curriculum.sh` → `results/exp07_curriculum/`, W&B group `exp07_curriculum`. All on the reference
lora_qkvo_r7 (P2-train prompt, q,k,v,o rank 7, 900 steps shuffled: 99.0% validation, Kaggle public 0.98888).
Question: the remaining errors are carries in `a*b-c`. Does ordering the questions easy → hard, or spending extra
training on medium + hard questions, fix them?

| run | start | data | steps | question |
|---|---|---|---|---|
| reference lora_qkvo_r7 | scratch | all, shuffled | 900 | |
| 7a cur_qkvo_r7 | scratch | all, easy → medium → hard | 900 | curriculum vs. reference |
| 7b round_hard_qkvo_r7 | reference adapter | medium + hard, shuffled | +600 | focus on hard (vs. 7c) |
| 7c round_all_qkvo_r7 | reference adapter | all, shuffled | +600 | equal-length control; more training vs. reference |

The second round restarts the learning-rate schedule (peak 2e-5, linear decay); 7b and 7c are identical except
for the data. Each run is at most 900 steps to fit the 2 h Jupyter session limit (7b/7c reuse the reference
adapter instead of one 1,500-step run). Step-0 validation of 7b/7c should equal the reference (99.0%).

Runs: first attempt (3 runs on 2 GPUs) was cancelled by the system 5 min in; second attempt finished 7a and 7b, but
the session was cancelled ~4 min after 7a left its GPU idle, losing 7c at step ~490. 7c was rerun as a batch job
(`sbatch slurm/burst.sbatch experiments/07c_train_round_all_qkvo_r7.sh`, 40 min on an A100). All A100.

| run | all | easy | med | hard | `a*b-c` | vs reference (fixed / broke) |
|---|---|---|---|---|---|---|
| reference lora_qkvo_r7 | 99.0 | 100 | 100 | 97 | 47/50 | |
| 7a cur_qkvo_r7 | 97.3 | 100 | 98 | 94 | 44/50 | 0 / 5 |
| **7b round_hard_qkvo_r7** | **99.3** | 100 | 100 | 98 | 48/50 | 1 / 0 |
| 7c round_all_qkvo_r7 | 98.7 | 100 | 99 | 97 | 47/50 | 0 / 1 |

- **Curriculum hurts.** Hard accuracy is stuck at ~88% through the easy and medium phases and only rises in the last
  third, when the linearly decaying learning rate is already small; it also broke 5 questions (incl. `26 * 4`).
- **The hard-focused round helps a little; extra training alone does not.** 7b fixes `63*73-16` and breaks nothing.
  7b is at or above 7c at every check (mean over steps 100-600: 99.1 vs 98.4). 7c loops on `79 * 9 = 79 * 9 = ...`
  (truncated), a failure also seen in all_r1 and 7a. Still only 2 questions apart, so modest evidence.
- Still wrong everywhere: `57*79-22` (`57 * 70 = 4090`) and `48*64-67` (`2880 + 192 = 2072`).

Recommendation (pending team decision): 7b round_hard_qkvo_r7 as the new reference (99.33%). Kaggle file via
`sbatch slurm/burst.sbatch experiments/07k_kaggle_submission.sh`. Rejected: curriculum order.
Kaggle public: round_hard_qkvo_r7 **0.99444** (179/180; saved-adapter validation check OK), vs. 0.98888 for lora_qkvo_r7.

## Experiment 8: improving the hard round, and merging with Jonathan's g8 model
Queued as batch jobs with `bash slurm/submit_exp08.sh` (or e.g. `... r c` for some) → `results/exp08_hard_round/`, W&B group `exp08_hard_round`.
Reference: 7b round_hard_qkvo_r7 (qkvo_r7 + 600 steps on medium + hard, G=4): 99.33% validation, Kaggle 0.99444.
Jonathan's runs (W&B, 12-07, Torch L40S, our code at 50fc6c7, all P2-train / 900 steps / 2 prompts per step):
layer placement at 946,176 params: all 24 layers r7 99.0 (ours), even12 r14 98.3, top12 r14 98.0, bot12 r14 98.0;
qkvo_r11_top16 (991,232) 99.0; qv_r24_top12 98.7; all_r5_top8 96.7. Group size on qkvo_r11_top16 (batch 2/4/6 so
2 prompts per step): G=4 99.0 (Kaggle 0.97777), G=8 99.0 (Kaggle **0.99444**), G=12 99.0. So no validation
evidence for his architecture; weak (Kaggle-only) evidence for G=8.

| run | starts from | training | question |
|---|---|---|---|
| 8a round_hardonly_qkvo_r7 | lora_qkvo_r7 adapter | +600 steps, **hard only** (600, each twice), G=4 | hard only vs. medium + hard (vs. 7b) |
| 8b round_hard_g8_qkvo_r7 | lora_qkvo_r7 adapter | +600 steps, medium + hard, **G=8** (batch 4) | G=8 in the round (vs. 7b) |
| 8r qkvo_r11_top16_g8 | scratch | Jonathan's recipe from his W&B config: r11/alpha 22, layers 8-23, G=8, 900 steps | rebuild (his run: 99.0%) |
| 8c round_hard_qkvo_r11_top16_g8 | 8r's adapter | +600 steps, medium + hard, G=4 (the 7b recipe) | the merge (vs. 8r and 7b) |

First submission: 8a and 8b finished; 8r failed at start (three jobs copied the same reference files at the same
second and `cp` collided; copies are now allowed to fail) and was resubmitted with 8c (one attempt was held by the
system with "user env retrieval failed"; cancelled and resubmitted). All A100, 43-46 min each.

| run | all | easy | med | hard | `a*b-c` | wrong (of 300) | mean val, steps 100-600 |
|---|---|---|---|---|---|---|---|
| lora_qkvo_r7 (start) | 99.0 | 100 | 100 | 97 | 47/50 | 3 | |
| **7b** medium + hard, G=4 | **99.33** | 100 | 100 | 98 | 48/50 | 2 | **99.11** |
| 8a hard only, G=4 | 99.0 | 100 | 99 | 98 | 48/50 | 3 | 98.78 |
| 8b medium + hard, G=8 | 99.33 | 100 | 100 | 98 | 48/50 | 2 (same two as 7b) | 98.83 |

- **Hard only: no gain on hard, and medium drifts.** 8a fixes the same `63*73-16` as 7b but loops on `79 * 9 = 79 * 9 ...`
  (medium 100 → 99 from step 300 on): the forgetting we expected without medium questions. Rejected.
- **G=8 in the round: no gain.** 8b ends with exactly 7b's two errors and is lower early (98.0/98.3 at steps 100/200).
  Not slower on an A100 (43 min vs. 45). No support on validation for G=8 here.
- `57*79-22` and `48*64-67` remain wrong in every run (now also `2072 - 67 = 2005`).
| 8r qkvo_r11_top16_g8 (rebuild) | 98.0 | 100 | 100 | 94 | 44/50 | 6 | (Jonathan's run of the same recipe: 99.0) |
| 8c merge (8r + 7b round) | 98.33 | 100 | 100 | 95 | 45/50 | 5 | 98.0 (steps 100-600) |

- **Run-to-run noise is ~1%.** The rebuild used exactly Jonathan's config and code and got 98.0% vs. his 99.0%:
  3 questions apart from training randomness alone (and L40S vs. A100). Single-run differences of 1-3 questions are noise.
- **The merge does not beat 7b.** The 7b round lifts the rebuilt model by one question (98.0 → 98.33) but it stays
  below 7b (99.33); step errors 6/643 vs. 3/638.
Decision: **7b stays the reference.** Rejected: hard-only round (8a), G=8 round (8b), merge (8c).

## Experiment 9: finer steps in the worked example (prompts A and B), judged by step-level error rates
Question: the remaining errors are slips in x-tens products (`57 * 70 = 4090`) and 4-digit additions
(`2880 + 192 = 2072`). Does writing those steps more finely in the prompt's worked example reduce such slips **in
general**? To avoid tuning to the 2 known validation questions, prompts are judged by step-level error rates over
hundreds of questions (`scripts/step_errors.py`, `src/arith_rl/steps.py`: every `=` in a completion is checked and
classified as mul_digit / mul_pow10 / mul_tens / mul_2x2 / add / sub / multi / rewrite; analysis only, never used in
training or inference). Same training question `36 * 53 - 69` as P2-train; only its steps differ:

| prompt | worked example steps |
|---|---|
| P2-train `steps_example_train` | `36 * 53 = 36 * 50 + 36 * 3 = 1800 + 108 = 1908` |
| A `steps_split_train` | `36 * 53 = 36 * 50 + 36 * 3` / `36 * 50 = 36 * 5 * 10 = 180 * 10 = 1800` / `36 * 3 = 108` / `1800 + 108 = 1908` |
| B `steps_split_add_train` | A, with `1800 + 108 = 1800 + 100 + 8 = 1900 + 8 = 1908` |

Step-error baseline (validation, existing models): 7b 3 wrong of 638 checked steps (mul_tens 1/49, add 1/145,
sub 1/150; mul_digit 0/195); P2-train q,v r8: mul_tens 2/49, add 2/145.

Plan (`bash slurm/submit_exp09.sh base`, then `A` and/or `B`):
1. **base** (`09a`): untrained model x 3 prompts on train (1,800) + validation; accuracy and step-error rates.
   Decision rule (set in advance): a prompt goes to step 2 only if its mul_tens and/or add error rate is clearly
   lower than P2-train's and it is not worse in format (invalid rate) or final accuracy.
2. **A / B** (`09b`+`09c` / `09d`+`09e`, chained): qkvo_r7 900 steps then the 7b round with that prompt; compared
   with 7b on validation accuracy and step-error rates.
3. Kaggle only if step 2 is at least as good as 7b on validation.

Step 1 results (untrained model; `results/exp09_prompts/step_errors_base.md`):

| prompt | train acc | val acc | invalid | `a*b-c` (train) | `a*b` product right in `a*b-c` (train) | mul_tens err | mul_digit err |
|---|---|---|---|---|---|---|---|
| P2-train | 27.1 | 30.3 | 46% | 63.7 | 78.3% | 12.2% (64/524) | 0.8% |
| A split | 20.2 | 21.3 | 53% | 15.3 | 6.3% | (replaced) 0/22 | 2.3% |
| B split+add | 18.3 | 17.3 | 60% | 5.3 | 7.7% | 0/31 | 2.0% |

The split itself works (x10 steps 0 errors, x-tens products disappear), but the untrained model mis-copies the
longer example: it reuses the tens digit for the ones product (`66 * 78 = 66 * 70 + 66 * 8`, then `66 * 7 = 462`)
and drops the final `- c`, so `a*b-c` collapses (63.7 → 15.3 / 5.3) and invalid answers rise.
**Decision (by the rule set in advance): neither prompt goes to training.** Caveat: an untrained model is only a
filter; P2 itself was weak untrained (29%) and training fixed it, so this does not prove the idea wrong.

## Experiment 10: a third stage on hard questions (all → medium + hard → hard)
`bash slurm/submit_exp10.sh` → `results/exp10_third_round/`, W&B group `exp10_third_round`. Both runs start from 7b
(qkvo_r7 900 steps on all, then 600 on medium + hard: 99.33%, Kaggle 0.99444) and train 300 more steps (learning
rate restarted), validation every 50 steps:

| run | stage 3 data | question |
|---|---|---|
| 10a round3_hard_qkvo_r7 | hard only (600, each once) | does narrowing further to hard help? |
| 10b round3_medhard_qkvo_r7 | medium + hard (600 of 1,200) | equal-length control: is it the focus or just more training? |

Short (one pass over hard) to limit the medium drift seen in 8a. Expected effect is at the noise level (runs of the
same recipe differ by up to ~3 questions), so judged with step errors and the training curve as well.

## Planned / ideas
- [ ] Prompt design: plain-English arithmetic rules (order of operations, one step per line, 2-digit × 2-digit
      decomposition, "nothing after FINAL") vs. the starter prompt, on the base model first, then GRPO.
- [ ] Training completion length 64 → 128 (truncation before `FINAL:` on hard questions).
- [ ] Zero-variance groups: group size, temperature, curriculum / difficulty filtering, partial-credit rewards.
- [ ] LoRA placement and rank under the 1M cap (`python scripts/lora_budget.py`).
- [ ] Longer training (baseline sees only 300 of 1,800 prompts).
- [ ] Optional SFT warm start on self-generated correct traces (report SFT-only separately).
