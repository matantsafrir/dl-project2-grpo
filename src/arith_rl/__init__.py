"""LoRA + GRPO for arithmetic reasoning with Qwen2.5-0.5B-Instruct (DL Project 2, Fall 2026).

Modules without ML dependencies (safe to import anywhere):
    parsing, prompts, rewards, data, config
Modules that need torch / transformers / trl / peft (GPU):
    model, evaluate.generate, train
"""
