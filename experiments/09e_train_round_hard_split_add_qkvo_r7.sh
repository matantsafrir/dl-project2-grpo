#!/bin/bash
# Experiment 9: prompt split_add, the 7b second round on 09d's model (configs/round_hard_split_add_qkvo_r7.yaml). Queue with slurm/submit_exp09.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/exp09_prompts
mkdir -p "$OUT"
# references: 7b (best so far) and lora_qkvo_r7 (copies may collide with a parallel job: never fail on them)
for f in trained_round_hard_qkvo_r7 reference_lora_qkvo_r7; do
  if [ -f "results/exp07_curriculum/$f.jsonl" ]; then cp "results/exp07_curriculum/$f.jsonl" "$OUT/" 2>/dev/null || true; fi
done
START=$(ls -td runs/split_add_qkvo_r7-*/adapter 2>/dev/null | head -1 || true)
[ -n "$START" ] || { echo "!! no runs/split_add_qkvo_r7-*/adapter: run 09d first"; exit 1; }
echo "starting from $START"
python scripts/train.py --config configs/round_hard_split_add_qkvo_r7.yaml --set "lora.init_adapter=$START"
RUN=$(ls -td runs/round_hard_split_add_qkvo_r7-* | head -1)
echo "round_hard_split_add_qkvo_r7 run: $RUN"
cp "$RUN/eval/validation_final.metrics.json" "$OUT/trained_round_hard_split_add_qkvo_r7.metrics.json"
cp "$RUN/eval/validation_final.jsonl" "$OUT/trained_round_hard_split_add_qkvo_r7.jsonl"
cp "$RUN/val_history.jsonl" "$OUT/val_history_round_hard_split_add_qkvo_r7.jsonl"
cp "$RUN/stats.json" "$OUT/stats_round_hard_split_add_qkvo_r7.json"
python scripts/step_errors.py "$OUT"/trained_*.jsonl "$OUT"/reference_lora_qkvo_r7.jsonl --examples || true
