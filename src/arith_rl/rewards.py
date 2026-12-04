"""Reward functions for TRL's GRPOTrainer (trl==0.18.1).

TRL calls each reward function as
    f(prompts=..., completions=..., completion_ids=..., **dataset_columns)
so every function accepts `completions`, the `answer` column, and **kwargs.
For conversational datasets a completion is [{'role': 'assistant', 'content': text}].

TRL logs each function separately as `rewards/<function __name__>/mean`, so give
every function a unique, descriptive name. Several functions can be combined in
a config (`reward.funcs` + `reward.weights`); TRL sums them with the weights.

Rewards may compare against the provided *training* labels (that is RLVR).
They must never be used at inference time.
"""
from .parsing import INVALID, parse_answer


def _texts(completions):
    return [c[0]['content'] if isinstance(c, list) else c for c in completions]


def starter(completions, answer, **kwargs):
    """Starter-kit reward: 1.0 correct, 0.1 valid format but wrong, 0.0 invalid."""
    out = []
    for t, a in zip(_texts(completions), answer):
        p = parse_answer(t)
        out.append(1.0 if p == int(a) else 0.1 if p != INVALID else 0.0)
    return out


def correct(completions, answer, **kwargs):
    """Binary correctness: 1.0 if the parsed answer equals the label, else 0.0."""
    return [1.0 if parse_answer(t) == int(a) else 0.0 for t, a in zip(_texts(completions), answer)]


def valid_format(completions, **kwargs):
    """1.0 if the fixed parser can extract an integer, else 0.0 (label-free)."""
    return [1.0 if parse_answer(t) != INVALID else 0.0 for t in _texts(completions)]


REWARDS = {f.__name__: f for f in (starter, correct, valid_format)}


def get_rewards(names):
    missing = [n for n in names if n not in REWARDS]
    if missing:
        raise KeyError(f'Unknown reward(s) {missing}. Available: {sorted(REWARDS)}')
    return [REWARDS[n] for n in names]
