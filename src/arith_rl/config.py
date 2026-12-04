"""Experiment configuration.

The dataclass defaults reproduce the starter-kit baseline (baseline.py, trl==0.18.1),
with one deliberate exception: eval.repetition_penalty defaults to 1.0 (pure greedy),
whereas the starter inherits Qwen's 1.1. configs/baseline.yaml pins the starter value.

An experiment YAML only lists what it changes, e.g.

    run: {name: qv_r14}
    lora: {r: 14, alpha: 28}

and any field can be overridden on the command line:  --set grpo.beta=0.0 lora.r=4
"""
import dataclasses
from dataclasses import dataclass, field
from typing import Any, Optional

CAP = 1_000_000          # trainable-parameter cap (competition rule)
MAX_NEW_TOKENS_CAP = 128  # inference limit (competition rule)


@dataclass
class RunCfg:
    name: str = 'unnamed'
    seed: int = 42
    output_root: str = 'runs'


@dataclass
class WandbCfg:
    enabled: bool = True
    project: str = 'dl-project2-grpo'
    entity: Optional[str] = 'the_distillers'   # team W&B entity (as in Project 1)
    group: Optional[str] = None                # e.g. 'prompt_ablation' to group related runs
    tags: list = field(default_factory=list)
    # Disable without editing configs: WANDB_MODE=disabled (or offline, then `wandb sync`).


@dataclass
class ModelCfg:
    name: str = 'Qwen/Qwen2.5-0.5B-Instruct'
    dtype: str = 'auto'               # auto (bf16 if supported, else fp16) | bf16 | fp16
    attn_implementation: str = 'sdpa'


@dataclass
class LoraCfg:
    r: int = 8
    alpha: float = 16                  # starter uses alpha = 2 * r
    target_modules: list = field(default_factory=lambda: ['q_proj', 'v_proj'])
    dropout: float = 0.0
    layers: Optional[list] = None      # layer indices to adapt (None = all 24)
    use_rslora: bool = False
    use_dora: bool = False             # DoRA adds magnitude vectors (counted toward the cap)
    init_adapter: Optional[str] = None # start from an existing adapter (e.g. an SFT warm start)


@dataclass
class PromptCfg:
    template: str = 'starter'          # key in prompts.TEMPLATES


@dataclass
class RewardCfg:
    funcs: list = field(default_factory=lambda: ['starter'])  # keys in rewards.REWARDS
    weights: Optional[list] = None     # one per func; None = all 1.0


@dataclass
class DataCfg:
    train_path: str = 'data/train.csv'
    val_path: str = 'data/validation.csv'
    difficulties: Optional[list] = None  # e.g. ['medium', 'hard']; None = all
    templates: Optional[list] = None     # e.g. ['N * N - N']; None = all
    order: str = 'random'                # random | by_difficulty (curriculum)


@dataclass
class GRPOCfg:
    steps: int = 150
    learning_rate: float = 2e-5
    per_device_train_batch_size: int = 2   # completions per micro-batch
    gradient_accumulation_steps: int = 4
    num_generations: int = 4               # group size G
    max_prompt_length: int = 128
    max_completion_length: int = 64
    temperature: float = 0.9
    top_p: float = 1.0
    top_k: Optional[int] = None
    beta: float = 0.02                     # KL coefficient (0 = no reference model)
    loss_type: str = 'grpo'                # grpo | bnpo | dr_grpo
    num_iterations: int = 1                # updates per generation batch (mu)
    epsilon: float = 0.2                   # clip range
    scale_rewards: bool = True             # divide advantages by group std
    mask_truncated_completions: bool = False
    lr_scheduler_type: str = 'linear'
    warmup_ratio: float = 0.0
    max_grad_norm: float = 1.0
    gradient_checkpointing: bool = True
    logging_steps: int = 5
    log_completions: bool = False          # TRL logs a table of sampled completions to W&B each logging step
    extra: dict = field(default_factory=dict)  # passed through verbatim to trl.GRPOConfig


@dataclass
class EvalCfg:
    max_new_tokens: int = 64       # starter uses 64; competition allows up to 128
    repetition_penalty: Optional[float] = 1.0  # 1.0 = pure greedy (matches TRL training sampling);
                                               # None = Qwen's generation_config default 1.1 (starter behaviour)
    batch_size: int = 32
    every_steps: int = 0           # greedy validation during training every N steps (0 = off)
    limit: int = 0                 # rows of validation used during training (0 = all 300)
    save_checkpoints: bool = True  # save the adapter at each in-training evaluation


@dataclass
class Config:
    run: RunCfg = field(default_factory=RunCfg)
    wandb: WandbCfg = field(default_factory=WandbCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    lora: LoraCfg = field(default_factory=LoraCfg)
    prompt: PromptCfg = field(default_factory=PromptCfg)
    reward: RewardCfg = field(default_factory=RewardCfg)
    data: DataCfg = field(default_factory=DataCfg)
    grpo: GRPOCfg = field(default_factory=GRPOCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)

    def to_dict(self):
        return dataclasses.asdict(self)

    def validate(self):
        assert self.eval.max_new_tokens <= MAX_NEW_TOKENS_CAP, 'competition allows at most 128 new tokens'
        assert self.grpo.num_generations >= 2, 'GRPO needs >= 2 generations per prompt'
        gen_batch = self.grpo.per_device_train_batch_size * self.grpo.gradient_accumulation_steps
        assert gen_batch % self.grpo.num_generations == 0, \
            f'per_device_train_batch_size * gradient_accumulation_steps ({gen_batch}) must be divisible by num_generations'
        if self.reward.weights is not None:
            assert len(self.reward.weights) == len(self.reward.funcs), 'one weight per reward function'
        assert self.data.order in ('random', 'by_difficulty')
        return self


def _merge(dc, updates, path=''):
    """Recursively apply a dict of updates onto a dataclass instance, rejecting unknown keys."""
    names = {f.name for f in dataclasses.fields(dc)}
    for k, v in (updates or {}).items():
        if k not in names:
            raise KeyError(f'Unknown config key {path + k!r}. Valid: {sorted(names)}')
        cur = getattr(dc, k)
        if dataclasses.is_dataclass(cur):
            if not isinstance(v, dict):
                raise TypeError(f'{path + k} must be a mapping')
            _merge(cur, v, path + k + '.')
        else:
            setattr(dc, k, v)
    return dc


def _parse_override(s):
    import yaml
    if '=' not in s:
        raise ValueError(f'override {s!r} must look like section.key=value')
    key, val = s.split('=', 1)
    out = cur = {}
    parts = key.strip().split('.')
    for p in parts[:-1]:
        cur[p] = {}
        cur = cur[p]
    cur[parts[-1]] = yaml.safe_load(val)
    return out


def load_config(path=None, overrides=()):
    import yaml
    cfg = Config()
    if path:
        with open(path) as f:
            _merge(cfg, yaml.safe_load(f) or {})
    for o in overrides:
        _merge(cfg, _parse_override(o))
    return cfg.validate()


def save_config(cfg, path):
    import yaml
    with open(path, 'w') as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)


def config_from_dict(d):
    return _merge(Config(), d).validate()
