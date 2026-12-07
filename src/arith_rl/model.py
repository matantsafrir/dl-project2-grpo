"""Base-model loading, LoRA construction and parameter accounting."""
from .config import CAP

# Qwen2.5-0.5B-Instruct shapes (d_in, d_out) per transformer layer; 24 layers.
# hidden=896, intermediate=4864, 14 query heads, 2 KV heads, head_dim=64 (GQA -> k/v out = 128).
QWEN_05B_LAYERS = 24
QWEN_05B_SHAPES = {
    'q_proj': (896, 896), 'k_proj': (896, 128), 'v_proj': (896, 128), 'o_proj': (896, 896),
    'gate_proj': (896, 4864), 'up_proj': (896, 4864), 'down_proj': (4864, 896),
}


def lora_param_count(r, target_modules, n_layers=None, shapes=QWEN_05B_SHAPES):
    """Analytic LoRA size: sum over adapted matrices of r * (d_in + d_out).

    Plain LoRA only (no DoRA/bias). The authoritative check is the real count of
    trainable tensors in `apply_lora`, which asserts the cap.
    """
    n_layers = QWEN_05B_LAYERS if n_layers is None else n_layers
    return n_layers * sum(r * sum(shapes[m]) for m in target_modules)


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def pick_dtype(name):
    import torch
    if name == 'bf16':
        return torch.bfloat16
    if name == 'fp16':
        return torch.float16
    assert name == 'auto', f'unknown dtype {name!r}'
    # V100/T4 (compute capability < 8) do not support native BF16.
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


def load_base(model_cfg):
    """Frozen base model + left-padding tokenizer on CUDA (mirrors the starter kit)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA GPU is required (run on NYU HPC).')
    dtype = pick_dtype(model_cfg.dtype)
    tok = AutoTokenizer.from_pretrained(model_cfg.name, padding_side='left')
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_cfg.name, torch_dtype=dtype, attn_implementation=model_cfg.attn_implementation).to('cuda')
    return model, tok, dtype


def apply_lora(model, lora_cfg):
    """Wrap the base model with a trainable LoRA adapter and enforce the parameter cap."""
    from peft import LoraConfig, PeftModel, get_peft_model
    if lora_cfg.init_adapter:
        # Continue training an existing adapter. Its own LoRA settings are used, so the config must
        # describe the same adapter (keeps config.yaml, W&B and the report truthful).
        model = PeftModel.from_pretrained(model, lora_cfg.init_adapter, is_trainable=True)
        pc = model.peft_config['default']
        assert (pc.r, pc.lora_alpha, set(pc.target_modules)) == \
            (lora_cfg.r, lora_cfg.alpha, set(lora_cfg.target_modules)), \
            f'init_adapter is r={pc.r}, alpha={pc.lora_alpha}, {sorted(pc.target_modules)}: set lora.* to match'
    else:
        model = get_peft_model(model, LoraConfig(
            task_type='CAUSAL_LM', r=lora_cfg.r, lora_alpha=lora_cfg.alpha,
            target_modules=list(lora_cfg.target_modules), lora_dropout=lora_cfg.dropout, bias='none',
            layers_to_transform=lora_cfg.layers, use_rslora=lora_cfg.use_rslora, use_dora=lora_cfg.use_dora))
    # FP32 trainable adapters are important for FP16 gradient scaling (starter kit).
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    n = count_trainable(model)
    print(f'Trainable parameters: {n:,} (cap {CAP:,})')
    assert 0 < n <= CAP, f'{n:,} trainable parameters exceeds the {CAP:,} cap'
    return model, n


def load_for_inference(model_cfg, adapter_path=None):
    from peft import PeftModel
    model, tok, dtype = load_base(model_cfg)
    if adapter_path:
        model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()
    model.config.use_cache = True
    return model, tok
