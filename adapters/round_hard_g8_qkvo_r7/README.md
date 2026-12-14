---
base_model: Qwen/Qwen2.5-0.5B-Instruct
library_name: peft
---

# round_hard_g8_qkvo_r7: our final LoRA adapter

LoRA adapter for the frozen Qwen2.5-0.5B-Instruct, trained with GRPO to solve integer arithmetic.
LoRA on the q,k,v,o projections of all 24 layers, rank 7, alpha 14: 946,176 trainable parameters.

Validation accuracy: 99.33% (easy 100%, medium 100%, hard 98%). Kaggle: public 0.99444, private 0.98095.

Use it with the exact inference script, which reads the prompt and decoding settings from `inference_config.json`:

    python scripts/predict.py --adapter adapters/round_hard_g8_qkvo_r7 --data data/test.csv --output submissions/round_hard_g8_qkvo_r7

Training: see "Reproduce the final model" in the repository README.
