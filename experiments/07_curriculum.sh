#!/bin/bash
# Experiment 7 (~1-1.5 h on a 2-GPU session): curriculum and a hard-focused second round, all built on the
# reference lora_qkvo_r7 (900 steps, shuffled, 99.0% validation, Kaggle public 0.98888).
#   7a cur_qkvo_r7         900 steps from scratch, questions ordered easy -> medium -> hard   (vs. the reference)
#   7b round_hard_qkvo_r7  reference adapter + 600 steps on medium + hard only
#   7c round_all_qkvo_r7   reference adapter + 600 steps on all questions                  (control for 7b)
# All three run at once: 7a alone on GPU 1 (longest), 7b and 7c share GPU 0. Each run is <= 900 steps so
# it fits the 2 h session limit. Results (metrics, all validation answers, histories, stats, plus the
# reference's) in results/exp07_curriculum/.
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=results/exp07_curriculum
mkdir -p "$OUT"
REF=runs/lora_qkvo_r7-20261206-111216-j60057
[ -d "$REF/adapter" ] || { echo "!! reference run $REF not found (7b/7c start from its adapter)"; exit 1; }
cp "$REF/eval/validation_final.metrics.json" "$OUT/reference_lora_qkvo_r7.metrics.json"
cp "$REF/eval/validation_final.jsonl" "$OUT/reference_lora_qkvo_r7.jsonl"
cp "$REF/val_history.jsonl" "$OUT/val_history_reference_lora_qkvo_r7.jsonl"
# run_parallel.sh assigns GPUs round-robin: 1st -> GPU 0, 2nd -> GPU 1, 3rd -> GPU 0.
bash experiments/run_parallel.sh experiments/07b_train_round_hard_qkvo_r7.sh \
  experiments/07a_train_cur_qkvo_r7.sh experiments/07c_train_round_all_qkvo_r7.sh
STATUS=$?
python scripts/compare_evals.py "$OUT"
exit $STATUS
