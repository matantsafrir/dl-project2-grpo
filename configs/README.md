# Configs

Each YAML only lists what differs from the defaults in `src/arith_rl/config.py`
(the defaults reproduce the starter-kit baseline). Any field can be overridden on
the command line: `--set grpo.beta=0.0 lora.r=4 run.name=beta0_r4`.

| config | purpose |
|---|---|
| `smoke.yaml` | 5-step pipeline check; run after any infrastructure change |
| `default.yaml` | all defaults (starter training + greedy 1.0); base for `--set` experiments |
| `easy_wins.yaml` | exp02: baseline + one full pass (900 steps) + 128 completion tokens + greedy 1.0 |
| `baseline_900.yaml` | exp02 fair arm: exact starter recipe (incl. 1.1) but 900 steps |
| `p1_steps.yaml`, `p2_steps_example.yaml`, `p3_steps_fewshot.yaml` | exp03: easy_wins settings with prompts P1/P2/P3 |
| `p2t_example_train.yaml`, `p3t_fewshot_train.yaml` | exp04: P2/P3 with training-set examples (P2-train, P3-train) |
| `lora_qv_r14.yaml`, `lora_qkvo_r7.yaml`, `lora_mlp_r2.yaml`, `lora_all_r1.yaml` | exp06: P2-train with other LoRA setups |
| `cur_qkvo_r7.yaml` | exp07a: qkvo_r7 with curriculum order (easy -> medium -> hard) |
| `round_hard_qkvo_r7.yaml`, `round_all_qkvo_r7.yaml` | exp07b/c: trained qkvo_r7 adapter + 600 steps on medium+hard / on all (control) |
| `round_hardonly_qkvo_r7.yaml`, `round_hard_g8_qkvo_r7.yaml` | exp08a/b: the 7b round with hard questions only / with group size 8 |
| `qkvo_r11_top16_g8.yaml` | exp08r: rebuild of Jonathan's best (q,k,v,o r11 on layers 8-23, group size 8) |
| `round_hard_qkvo_r11_top16_g8.yaml` | exp08c: the 7b round on the 8r model (start adapter set by the experiment script) |
| `split_qkvo_r7.yaml`, `round_hard_split_qkvo_r7.yaml` | exp09 prompt A (x-tens as x-digit then x10): qkvo_r7 900 steps, then the 7b round |
| `split_add_qkvo_r7.yaml`, `round_hard_split_add_qkvo_r7.yaml` | exp09 prompt B (A + split addition): same two stages |
| `round3_hard_qkvo_r7.yaml`, `round3_medhard_qkvo_r7.yaml` | exp10: a third stage of 300 steps on 7b, hard only / medium + hard (control) |
| `baseline.yaml` | exact starter-kit GRPO baseline incl. its 1.1 decoding (report comparison only) |

Decoding: every config uses `eval.repetition_penalty: 1.0` (pure greedy) unless it says otherwise.
Only `baseline.yaml` pins the starter's 1.1, so **don't copy `baseline.yaml`** as a template.

Naming: one file per experiment, `run.name` = file stem. Record every run in `EXPERIMENTS.md`.
