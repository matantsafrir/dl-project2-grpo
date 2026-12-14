# Deep Learning Project 2 (Fall 2026): Arithmetic Reasoning with LoRA and GRPO

We train a LoRA adapter (946,176 trainable parameters, under the 1M cap) on the frozen
**Qwen2.5-0.5B-Instruct** with **GRPO** to solve integer arithmetic questions. At inference the model writes one
greedy completion (at most 128 new tokens): intermediate steps, then `FINAL: <integer>`.

**Team:** Matan Tsafrir (mt6037), Jonathan David (yd3245) · **Kaggle team:** The Distillers 2

| final model `round_hard_g8_qkvo_r7` | |
|---|---|
| Validation accuracy | 99.33% (easy 100%, medium 100%, hard 98%) |
| Kaggle | public 0.99444 · private 0.98095 |
| LoRA | q,k,v,o projections, rank 7, alpha 14, all 24 layers: 946,176 parameters |

## Deliverables

| | |
|---|---|
| Final LoRA adapter | `adapters/round_hard_g8_qkvo_r7/` |
| Final submission CSV | `submissions/round_hard_g8_qkvo_r7.csv` |
| Exact inference script | `scripts/predict.py` |
| Notebook (trainable params, validation accuracy overall and by difficulty, submission check, training curve) | `notebooks/final_model.ipynb` |
| Report source | `report/main.tex` |
| Every run in the report: config, script, results | `EXPERIMENTS.md` |

## Setup

A CUDA GPU is required. Inside your Python environment (Python 3.11):

```bash
bash slurm/setup_env.sh    # PyTorch 2.7.1 + requirements.txt (transformers 4.52.4, trl 0.18.1, peft 0.15.2),
                           # downloads the base model, runs the CPU tests
wandb login                # optional; or disable logging with: export WANDB_MODE=disabled
```

## Reproduce the final model

Two training rounds (seed 42; about 2 h in total on one A100):

```bash
# Round 1: 900 steps on all training questions (lora_qkvo_r7)
python scripts/train.py --config configs/lora_qkvo_r7.yaml

# Round 2: 600 more steps on medium + hard questions, group size 8, starting from round 1's adapter
python scripts/train.py --config configs/round_hard_g8_qkvo_r7.yaml \
  --set lora.init_adapter=$(ls -td runs/lora_qkvo_r7-* | head -1)/adapter
```

Each run writes `runs/<name>-<timestamp>/`: the adapter (`adapter/`, with the prompt and decoding settings in
`inference_config.json`), validation answers and metrics (`eval/`), and validation accuracy every 100 steps
(`val_history.jsonl`).

## Predict

```bash
# validation accuracy (overall, by difficulty, by template)
python scripts/predict.py --adapter adapters/round_hard_g8_qkvo_r7 --data data/validation.csv --output preds/validation

# Kaggle submission
python scripts/predict.py --adapter adapters/round_hard_g8_qkvo_r7 --data data/test.csv --output submissions/round_hard_g8_qkvo_r7
```

The prompt and decoding settings come from the adapter, so inference always uses the training prompt.

## Repository

```
src/arith_rl/        code: prompts, rewards, data, config, model (LoRA), training (TRL GRPO), evaluation
  parsing.py         answer parser, identical in behaviour to the starter kit's (tested)
scripts/             train.py, predict.py, lora_budget.py (LoRA parameter counts),
                     step_errors.py (checks every intermediate step of saved answers), result tables
configs/             one YAML per run (see configs/README.md)
experiments/         one bash script per experiment, as listed in EXPERIMENTS.md
results/             saved metrics and validation answers of the runs in the report
slurm/               NYU HPC job scripts
notebooks/           final_model.ipynb (above) · submit_job.ipynb (our HPC launcher)
tests/               CPU tests: python tests/run_tests.py
data/                train / validation / test CSVs from the course
project2_starterkit/ the course starter kit, unmodified
```

## Rules enforced in code

- Trainable parameters are counted and checked to be at most 1,000,000 before training.
- Training uses `data/train.csv` only; validation is used only for evaluation and model selection.
- Inference: one greedy completion, at most 128 new tokens, a fixed prompt that never contains the row ID or
  difficulty, and the starter kit's parser. No calculators or tools.

## Citations

- Qwen2.5 (Qwen Team, 2024); LoRA (Hu et al., 2021); GRPO (Shao et al., 2024).
- Hugging Face Transformers, TRL and PEFT.
- The course starter kit (`project2_starterkit/`): baseline recipe, reward and parser.
- **Use of AI tools:** we used Claude Code (Anthropic) to help write and debug our code, analyze run logs and
  edit the report. We reviewed all code and checked every reported number against our run logs.
