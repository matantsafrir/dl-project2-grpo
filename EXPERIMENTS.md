# Experiment log

Every run in the report, with the script and config that produced it and its validation results.
Each experiment script runs on one GPU from the repo root (`bash experiments/<script>.sh`, or as a batch job:
`sbatch slurm/burst.sbatch experiments/<script>.sh`). Training runs write to `runs/<run name>-<time>/`
(adapter, validation answers, validation history); experiment scripts also copy their metrics to `results/<exp>/`.
All runs use seed 42, validation every 100 steps, and one greedy completion of at most 128 tokens at evaluation
unless stated otherwise. Validation has 300 questions, so a 1-point difference is 3 questions; runs of the same
recipe differ by up to ~1 point from training randomness alone.

Prompts (`src/arith_rl/prompts.py`): P0 `starter`; P1 `steps` (instructions only, no example);
P2 `steps_example_train` (instructions + one worked training question, `36 * 53 - 69`);
P3 `steps_fewshot_train` (instructions as a system message + two worked training questions as earlier chat turns).

## Experiment 1: frozen base model (no training)
`experiments/01_base_model.sh` → `results/exp01_base_model/`. Starter prompt; 64 vs. 128 tokens, repetition penalty 1.1 vs. 1.0.

| eval | all | easy | med | hard | invalid |
|---|---|---|---|---|---|
| 64 or 128 tokens, 1.0 | 46.0 | 96 | 40 | 2 | 3.7 |

64 and 128 tokens give identical results: the base model answers in ~7 tokens (`FINAL: <guess>`).

## Experiment 2: supplied GRPO baseline vs. three simple changes (Table 1)
`experiments/02_baseline_vs_easy_wins.sh` (baseline, easy_wins), `experiments/02b_baseline_900.sh` (baseline_900)
→ `results/exp02_baseline_vs_easy_wins/`. Starter prompt and LoRA (q,v, rank 8) for all three.

| run | config | change | all | easy | med | hard | invalid |
|---|---|---|---|---|---|---|---|
| baseline | `baseline.yaml` | starter kit as supplied (150 steps, 64 tokens, penalty 1.1) | 46.7 | 97 | 41 | 2 | 0.0 |
| baseline_900 | `baseline_900.yaml` | 900 steps | 50.0 | 98 | 48 | 4 | 0.0 |
| easy_wins | `easy_wins.yaml` | 900 steps, 128 tokens, no repetition penalty | 49.0 | 98 | 46 | 3 | 0.3 |

The difference is within noise. The model still guesses in ~7 tokens, so hard questions give GRPO no signal.

## Experiments 3-4: prompts (Table 2)
`experiments/03a_prompts_base.sh` (base model, P0/P1), `03b_train_p1_steps.sh` → `results/exp03_prompts/`;
`experiments/04_prompt_train_examples.sh` (base model P2/P3, then trains both via `04b`/`04c`)
→ `results/exp04_prompt_train_examples/`. Settings otherwise as easy_wins (900 steps, 128 tokens).

| prompt | config | before GRPO (all / easy / med / hard) | after GRPO (all / easy / med / hard) |
|---|---|---|---|
| P0 (= easy_wins) | `easy_wins.yaml` | 46.0 / 96 / 40 / 2 | 49.0 / 98 / 46 / 3 |
| P1 | `p1_steps.yaml` | 45.7 / 93 / 42 / 2 | 49.7 / 97 / 48 / 4 |
| **P2** | `p2t_example_train.yaml` | 30.3 / 0 / 3 / 88 | **98.3** / 100 / 100 / 95 |
| P3 | `p3t_fewshot_train.yaml` | 91.0 / 92 / 100 / 81 | 95.3 / 100 / 100 / 86 |

P2 makes the model split 2-digit × 2-digit products into tens and ones; P3's model multiplies them in one step.
Accuracy before training does not predict accuracy after it. Kaggle files: `experiments/05_kaggle_submissions.sh`
(p2t_example_train: 0.978 public).

**Finer steps** (Jonathan): P2 with the worked example's multiplication and addition split further
(prompt `steps_example_split_train`), trained with the qkvo_r11_top16_g8 setup (see Experiment 8):
`configs/qkvo_r11_top16_g8_split.yaml`, 98.0% (best 98.3% at step 600), against 99.0% with P2.
Intermediate steps were checked with `scripts/step_errors.py` (`src/arith_rl/steps.py`; analysis only).

## Experiment 6: LoRA budget (Table 3)
`experiments/06_lora.sh` (runs `06b`-`06e` in pairs) → `results/exp06_lora/`. All with P2, 900 steps,
alpha = 2 × rank, all 24 layers. Parameter counts: `python scripts/lora_budget.py`.
Kaggle files: `experiments/06k_kaggle_submissions.sh`.

| run | config | modules | rank | params | all | easy | med | hard | Kaggle public |
|---|---|---|---|---|---|---|---|---|---|
| p2t_example_train | `p2t_example_train.yaml` | q,v | 8 | 540,672 | 98.3 | 100 | 100 | 95 | 0.978 |
| lora_qv_r14 | `lora_qv_r14.yaml` | q,v | 14 | 946,176 | 98.7 | 100 | 100 | 96 | 0.989 |
| **lora_qkvo_r7** | `lora_qkvo_r7.yaml` | q,k,v,o | 7 | 946,176 | **99.0** | 100 | 100 | 97 | 0.989 |
| lora_mlp_r2 | `lora_mlp_r2.yaml` | gate,up,down | 2 | 829,440 | 98.0 | 100 | 99 | 95 | |
| lora_all_r1 | `lora_all_r1.yaml` | all seven | 1 | 549,888 | 97.3 | 100 | 99 | 93 | |

Layer placement (Jonathan, Torch L40S; `python scripts/train.py --config configs/<run>.yaml`, config = run name)
→ `results/exp_lora_layers_sweep/`:

| run | modules | layers | rank | params | all | easy | med | hard | Kaggle public |
|---|---|---|---|---|---|---|---|---|---|
| all_r5_top8 | all seven | 16-23 | 5 | 916,480 | 96.7 | 100 | 97 | 93 | |
| qkvo_r14_bot12 | q,k,v,o | 0-11 | 14 | 946,176 | 98.0 | 100 | 100 | 94 | |
| qkvo_r14_top12 | q,k,v,o | 12-23 | 14 | 946,176 | 98.0 | 100 | 100 | 94 | |
| qkvo_r14_even12 | q,k,v,o | even | 14 | 946,176 | 98.3 | 100 | 100 | 95 | |
| qv_r24_top12 | q,v | 12-23 | 24 | 811,008 | 98.7 | 100 | 100 | 96 | |
| qkvo_r11_top16 | q,k,v,o | 8-23 | 11 | 991,232 | 99.0 | 100 | 100 | 97 | 0.978 |

## Experiments 7, 8a, 10: training schedule (Table 4)
All start from lora_qkvo_r7 (99.0%). A second or third round restarts the learning-rate schedule.

| run | config | script | training | all | med | hard | Kaggle public |
|---|---|---|---|---|---|---|---|
| lora_qkvo_r7 (start) | `lora_qkvo_r7.yaml` | `06c` | 900 steps, shuffled | 99.0 | 100 | 97 | 0.989 |
| cur_qkvo_r7 | `cur_qkvo_r7.yaml` | `07a` | 900 steps, easy → medium → hard | 97.3 | 98 | 94 | |
| round_all_qkvo_r7 | `round_all_qkvo_r7.yaml` | `07c` | start + 600 on all | 98.7 | 99 | 97 | |
| round_hardonly_qkvo_r7 | `round_hardonly_qkvo_r7.yaml` | `08a` | start + 600 on hard | 99.0 | 99 | 98 | |
| **round_hard_qkvo_r7** | `round_hard_qkvo_r7.yaml` | `07b` | start + 600 on medium + hard | **99.33** | 100 | 98 | 0.994 |
| round3_hard_qkvo_r7 | `round3_hard_qkvo_r7.yaml` | `10a` | above + 300 on hard | 99.0 | 100 | 97 | |
| round3_medhard_qkvo_r7 | `round3_medhard_qkvo_r7.yaml` | `10b` | above + 300 on medium + hard | 98.3 | 99 | 96 | |

Scripts are in `experiments/` (`07_curriculum.sh` runs 7a-7c; `slurm/submit_exp08.sh`, `slurm/submit_exp10.sh` queue
8 and 10 as batch jobs). Kaggle file for round_hard_qkvo_r7: `experiments/07k_kaggle_submission.sh`.

## Experiment 8: group size (Table 5) and the final model
Group size G on qkvo_r11_top16 (Jonathan; batch size 2 × G/4, so each step still has 2 questions):

| run | config | G | all | easy | med | hard | Kaggle public |
|---|---|---|---|---|---|---|---|
| qkvo_r11_top16 | `qkvo_r11_top16.yaml` | 4 | 99.0 | 100 | 100 | 97 | 0.978 |
| **qkvo_r11_top16_g8** | `qkvo_r11_top16_g8.yaml` | 8 | 99.0 | 100 | 100 | 97 | 0.994 |
| qkvo_r11_top16_g12 | `qkvo_r11_top16_g12.yaml` | 12 | 99.0 | 100 | 100 | 97 | |

The second round with G = 8 (`experiments/08b_train_round_hard_g8_qkvo_r7.sh`, from lora_qkvo_r7's adapter):

| run | config | G | all | easy | med | hard | Kaggle public |
|---|---|---|---|---|---|---|---|
| round_hard_qkvo_r7 | `round_hard_qkvo_r7.yaml` | 4 | 99.33 | 100 | 100 | 98 | 0.994 |
| **round_hard_g8_qkvo_r7** (final) | `round_hard_g8_qkvo_r7.yaml` | 8 | **99.33** | 100 | 100 | 98 | 0.994 |

Both rounds get the same two validation questions wrong. Kaggle file for the final model:
`experiments/08k_kaggle_submission.sh` → `submissions/round_hard_g8_qkvo_r7.csv`.

Adding our second round to qkvo_r11_top16_g8 (`experiments/08r_train_qkvo_r11_top16_g8.sh`, our rerun of that
recipe, then `08c_train_round_hard_qkvo_r11_top16_g8.sh`, config `round_hard_qkvo_r11_top16_g8.yaml`) did not help:
98.3%. Our rerun reached 98.0% vs. 99.0% in Jonathan's run of the same config, a measure of run-to-run noise.

**Kaggle submissions:** round_hard_g8_qkvo_r7 (final) and qkvo_r11_top16_g8 (runner-up).
