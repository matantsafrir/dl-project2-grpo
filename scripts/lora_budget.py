"""Print LoRA trainable-parameter counts for Qwen2.5-0.5B (no GPU needed).

    python scripts/lora_budget.py                      # standard table
    python scripts/lora_budget.py --modules q_proj v_proj o_proj --layers 12
"""
import argparse

import _bootstrap  # noqa: F401
from arith_rl.config import CAP
from arith_rl.model import QWEN_05B_LAYERS, QWEN_05B_SHAPES, lora_param_count

PRESETS = {
    'q,v': ['q_proj', 'v_proj'],
    'q,k,v,o': ['q_proj', 'k_proj', 'v_proj', 'o_proj'],
    'mlp': ['gate_proj', 'up_proj', 'down_proj'],
    'all': list(QWEN_05B_SHAPES),
}

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--modules', nargs='*', help='custom module list')
    p.add_argument('--layers', type=int, default=QWEN_05B_LAYERS, help='number of adapted layers')
    a = p.parse_args()
    presets = {'custom': a.modules} if a.modules else PRESETS
    print(f'{"modules":10s} {"per rank":>10s} {"max r":>6s}   counts for r = 1, 2, 4, 8, 16')
    for name, mods in presets.items():
        per = lora_param_count(1, mods, a.layers)
        counts = '  '.join(f'{lora_param_count(r, mods, a.layers):>9,}{"*" if lora_param_count(r, mods, a.layers) > CAP else " "}'
                           for r in (1, 2, 4, 8, 16))
        print(f'{name:10s} {per:>10,} {CAP // per:>6d}   {counts}')
    print(f'(* exceeds the {CAP:,} cap; layers adapted = {a.layers})')
