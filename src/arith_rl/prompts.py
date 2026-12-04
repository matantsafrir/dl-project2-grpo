"""Named, fixed prompt templates.

Competition rules for prompts:
  * one fixed template for every question (only `{expression}` varies);
  * never condition on the row id or the difficulty label.

To add a template, add an entry to TEMPLATES. Training and inference both look the
template up by name, and every saved adapter records the name *and* full text in
its inference_config.json, so the submission always uses the training prompt.

`system=None` means "no system message", in which case Qwen's chat template inserts
its default system prompt ("You are Qwen, created by Alibaba Cloud. ...").
"""
from dataclasses import dataclass, asdict
from typing import Optional


@dataclass(frozen=True)
class PromptTemplate:
    user: str                      # must contain exactly one '{expression}'
    system: Optional[str] = None

    def messages(self, expression):
        msgs = []
        if self.system is not None:
            msgs.append({'role': 'system', 'content': self.system})
        msgs.append({'role': 'user', 'content': self.user.format(expression=expression)})
        return msgs

    def to_dict(self):
        return asdict(self)


TEMPLATES = {
    # Verbatim starter-kit prompt (reward.py: messages()).
    'starter': PromptTemplate(
        user='Calculate {expression}. Use standard order of operations. Show brief working if helpful. '
             'End with a separate line FINAL: followed by the integer answer. For example: FINAL: 42',
    ),
}


def get_template(name):
    if name not in TEMPLATES:
        raise KeyError(f'Unknown prompt template {name!r}. Available: {sorted(TEMPLATES)}')
    return TEMPLATES[name]


def validate_template(t):
    assert t.user.count('{expression}') == 1, 'template must contain exactly one {expression}'
    for banned in ('{id}', '{difficulty}'):
        assert banned not in t.user and (t.system is None or banned not in t.system), \
            f'template may not use {banned} (competition rule)'
