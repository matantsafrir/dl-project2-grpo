#!/bin/bash
# Experiment 6 (~1.5 h, 1 GPU): LoRA setups under the 1M cap, all with the P2-train prompt.
# Runs as two parallel pairs (qv_r14 + qkvo_r7, then mlp_r2 + all_r1).
# Reference: P2-train = q,v rank 8 (540,672 params), 98.3% validation.
# Setups: qv_r14 (946,176), qkvo_r7 (946,176), mlp_r2 (829,440), all_r1 (549,888).
# Results (metrics, all validation answers, validation history, stats) in results/exp06_lora/.
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=results/exp06_lora
mkdir -p "$OUT"
# reference answers, for question-by-question comparison
REF=$(ls -td runs/p2t_example_train-* 2>/dev/null | head -1 || true)
if [ -n "$REF" ]; then
  cp "$REF/eval/validation_final.metrics.json" "$OUT/reference_p2t_example_train.metrics.json"
  cp "$REF/eval/validation_final.jsonl" "$OUT/reference_p2t_example_train.jsonl"
fi
# Two pairs, one after the other: four runs at once ran out of resources on a 1-GPU session
# (all killed after ~1 min, ~8-10 s/step); three at once worked in experiment 3.
bash experiments/run_parallel.sh experiments/06b_train_lora_qv_r14.sh experiments/06c_train_lora_qkvo_r7.sh
S1=$?
bash experiments/run_parallel.sh experiments/06d_train_lora_mlp_r2.sh experiments/06e_train_lora_all_r1.sh
S2=$?
STATUS=$(( S1 || S2 ))
python scripts/compare_evals.py "$OUT"
exit $STATUS
