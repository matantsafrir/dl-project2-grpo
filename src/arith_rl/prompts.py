"""Named, fixed prompt templates.

Competition rules for prompts:
  * one fixed template for every question (only `{expression}` varies);
  * never condition on the row id or the difficulty label.

To add a template, add an entry to TEMPLATES. Training and inference both look the
template up by name, and every saved adapter records the name *and* full text in
its inference_config.json, so the submission always uses the training prompt.

`system=None` means "no system message", in which case Qwen's chat template inserts
its default system prompt ("You are Qwen, created by Alibaba Cloud. ...").

`examples` are fixed few-shot (question, answer) chat turns placed before the real
question. They are identical for every question and never come from validation/test.
P2/P3 use made-up expressions (in no split); P2-train/P3-train use *training* questions,
so the prompt adds no problems beyond the provided training data. The tests check
every step of every example and, for training questions, that the answer matches the label.
"""
from dataclasses import dataclass, asdict
from typing import Optional


@dataclass(frozen=True)
class PromptTemplate:
    user: str                      # must contain exactly one '{expression}'
    system: Optional[str] = None
    examples: tuple = ()           # ((user_text, assistant_text), ...) fixed few-shot turns

    def messages(self, expression):
        msgs = []
        if self.system is not None:
            msgs.append({'role': 'system', 'content': self.system})
        for q, a in self.examples:
            msgs.append({'role': 'user', 'content': q})
            msgs.append({'role': 'assistant', 'content': a})
        msgs.append({'role': 'user', 'content': self.user.format(expression=expression)})
        return msgs

    def to_dict(self):
        return asdict(self)


# Shared building blocks for the step-by-step prompts (experiment 3).
RULES = ('Solve arithmetic step by step, one operation per line, following the order of operations '
         '(parentheses first, then multiplication, then addition and subtraction). To multiply two '
         '2-digit numbers, split the second number into tens and ones. End with the final answer alone '
         'on the last line as FINAL: <integer>, and write nothing after it.')
EXAMPLE_HARD = ('47 * 26 - 58',
                '47 * 26 = 47 * 20 + 47 * 6 = 940 + 282 = 1222\n1222 - 58 = 1164\nFINAL: 1164')
EXAMPLE_ORDER = ('38 + 6 * 7', '6 * 7 = 42\n38 + 42 = 80\nFINAL: 80')
# Same shapes, taken from train.csv (train_0181, train_0014).
EXAMPLE_HARD_TRAIN = ('36 * 53 - 69',
                      '36 * 53 = 36 * 50 + 36 * 3 = 1800 + 108 = 1908\n1908 - 69 = 1839\nFINAL: 1839')
EXAMPLE_ORDER_TRAIN = ('13 + 7 * 8', '7 * 8 = 56\n13 + 56 = 69\nFINAL: 69')
# Experiment 9: the same training question with finer steps. The remaining errors are slips in x-tens
# products (57 * 70 = 4090) and 4-digit additions (2880 + 192 = 2072), so A writes x-tens as x-digit then x10,
# and B also splits the addition into hundreds and the rest.
EXAMPLE_HARD_TRAIN_SPLIT = ('36 * 53 - 69',
                            '36 * 53 = 36 * 50 + 36 * 3\n36 * 50 = 36 * 5 * 10 = 180 * 10 = 1800\n36 * 3 = 108\n'
                            '1800 + 108 = 1908\n1908 - 69 = 1839\nFINAL: 1839')
EXAMPLE_HARD_TRAIN_SPLIT_ADD = ('36 * 53 - 69',
                                '36 * 53 = 36 * 50 + 36 * 3\n36 * 50 = 36 * 5 * 10 = 180 * 10 = 1800\n36 * 3 = 108\n'
                                '1800 + 108 = 1800 + 100 + 8 = 1900 + 8 = 1908\n1908 - 69 = 1839\nFINAL: 1839')


def _rules_with_example(example):
    q, a = example
    return RULES + '\n\nExample: ' + q + '\n' + a + '\n\nNow calculate {expression}.'


RULES_SPLIT = (
    'Solve arithmetic step by step, one operation per line, following the order of operations '
    '(parentheses first, then multiplication, then addition and subtraction). To add or subtract '
    'a 2-digit number, split it into tens and ones. To multiply two 2-digit numbers, split both '
    'into tens and ones. End with the final answer alone on the last line as FINAL: <integer>, '
    'and write nothing after it.'
)
EXAMPLE_HARD_SPLIT_TRAIN = (
    '36 * 53 - 69',
    '36 * 53 = 36 * 50 + 36 * 3\n'
    '36 * 50 = 30 * 50 + 6 * 50 = 1500 + 300 = 1800\n'
    '36 * 3 = 30 * 3 + 6 * 3 = 90 + 18 = 108\n'
    '1800 + 108 = 1908\n'
    '1908 - 69 = 1908 - 60 - 9 = 1848 - 9 = 1839\n'
    'FINAL: 1839',
)


# Worked examples written inside the user text (not as chat turns), checked by the tests.
EMBEDDED_EXAMPLES = {
    'steps_example': EXAMPLE_HARD, 'steps_example_train': EXAMPLE_HARD_TRAIN,
    'steps_split_train': EXAMPLE_HARD_TRAIN_SPLIT, 'steps_split_add_train': EXAMPLE_HARD_TRAIN_SPLIT_ADD,
    'steps_example_split_train': EXAMPLE_HARD_SPLIT_TRAIN,
}
TEMPLATES = {
    # P0. Verbatim starter-kit prompt (reward.py: messages()).
    'starter': PromptTemplate(
        user='Calculate {expression}. Use standard order of operations. Show brief working if helpful. '
             'End with a separate line FINAL: followed by the integer answer. For example: FINAL: 42',
    ),
    # P1. Steps first, strict format, no example to copy.
    'steps': PromptTemplate(
        user='Calculate {expression}.\n'
             'Work step by step: write one operation per line, following the order of operations '
             '(parentheses first, then multiplication, then addition and subtraction).\n'
             'After the working, write the final answer alone on the last line, in the form FINAL: <integer>\n'
             'Do not write anything after the FINAL line.',
    ),
    # P2. Rules + one worked example inside the user message.
    'steps_example': PromptTemplate(
        user=RULES + '\n\nExample: ' + EXAMPLE_HARD[0] + '\n' + EXAMPLE_HARD[1] + '\n\nNow calculate {expression}.',
    ),
    # P2-train. Identical to P2, but the worked example is a training question.
    'steps_example_train': PromptTemplate(user=_rules_with_example(EXAMPLE_HARD_TRAIN)),
    # P2-train-A / P2-train-B (experiment 9): identical to P2-train except the worked example's steps.
    'steps_split_train': PromptTemplate(user=_rules_with_example(EXAMPLE_HARD_TRAIN_SPLIT)),
    'steps_split_add_train': PromptTemplate(user=_rules_with_example(EXAMPLE_HARD_TRAIN_SPLIT_ADD)),
    # P2-split-train. Finer tens/ones split across lines for 2-digit products, additions, and subtractions.
    'steps_example_split_train': PromptTemplate(
        user=RULES_SPLIT + '\n\nExample: ' + EXAMPLE_HARD_SPLIT_TRAIN[0] + '\n' + EXAMPLE_HARD_SPLIT_TRAIN[1]
             + '\n\nNow calculate {expression}.',
    ),
    # P3. Rules as the system message, two worked examples as earlier chat turns.
    'steps_fewshot': PromptTemplate(
        system=RULES,
        examples=(EXAMPLE_HARD, EXAMPLE_ORDER),
        user='{expression}',
    ),
    # P3-train. Identical to P3, but both example questions come from the training set.
    'steps_fewshot_train': PromptTemplate(
        system=RULES,
        examples=(EXAMPLE_HARD_TRAIN, EXAMPLE_ORDER_TRAIN),
        user='{expression}',
    ),
}


def get_template(name):
    if name not in TEMPLATES:
        raise KeyError(f'Unknown prompt template {name!r}. Available: {sorted(TEMPLATES)}')
    return TEMPLATES[name]


def from_dict(d):
    """Rebuild a template saved in inference_config.json (JSON turns tuples into lists)."""
    return PromptTemplate(user=d['user'], system=d.get('system'),
                          examples=tuple(tuple(e) for e in d.get('examples', ())))


def validate_template(t):
    assert t.user.count('{expression}') == 1, 'template must contain exactly one {expression}'
    texts = [t.user, t.system or ''] + [s for e in t.examples for s in e]
    for banned in ('{id}', '{difficulty}'):
        assert all(banned not in s for s in texts), f'template may not use {banned} (competition rule)'
    assert all('{expression}' not in s for e in t.examples for s in e), 'examples must be fixed text'
