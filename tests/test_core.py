"""Tests for parsing, rewards, prompts, data, config and LoRA accounting (no GPU)."""
from run_tests import ROOT, Skip, load_starter_reward

from arith_rl import data, parsing, prompts, rewards
from arith_rl.model import lora_param_count

# Completions covering valid answers and every failure mode we expect from a chat model.
CORPUS = [
    'Working: 5 + 2 = 7\nFINAL: 7', 'FINAL: -12', 'FINAL: +5', '43 - 17 = 26\n26 * 6 = 156\nFINAL: 156',
    'final: 9', '  FINAL:   12  ', 'FINAL: 123456', 'FINAL: 1234567', '7', '', '\n\n',
    'FINAL: 7\nFINAL: 8', 'FINAL: 7.0', 'FINAL: 7\nextra', 'FINAL: 156.', 'FINAL: 1,567',
    '**FINAL: 156**', 'FINAL: **156**', 'The answer is 156.\nFINAL: 156\n\n', 'FINAL:156',
    'FINAL : 156', 'Answer: FINAL: 156', 'FINAL: $156$', '\\boxed{156}', 'FINAL: 156 ',
    'Step 1\nFINAL: 15\nSo FINAL: 15', 'FINAL: \\boxed{285}',
]


def test_parser_matches_starter_exactly():
    ref = load_starter_reward()
    for t in CORPUS:
        assert parsing.parse_answer(t) == ref.parse_answer(t), t
    assert parsing.INVALID == ref.INVALID


def test_parser_starter_cases():
    assert parsing.parse_answer('Working: 5 + 2 = 7\nFINAL: 7') == 7
    assert parsing.parse_answer('FINAL: -12') == -12
    for t in ('7', 'FINAL: 7\nFINAL: 8', 'FINAL: 7.0', 'FINAL: 7\nextra', ''):
        assert parsing.parse_answer(t) == parsing.INVALID


def test_diagnose_categories():
    d = parsing.diagnose
    assert d('x\nFINAL: 7') == parsing.OK
    assert d('the answer is 7') == parsing.NO_FINAL
    assert d('') == parsing.NO_FINAL
    assert d('FINAL: 7\nFINAL: 8') == parsing.MULTI_FINAL
    assert d('FINAL: 7\nHope this helps!') == parsing.NOT_LAST
    assert d('FINAL: 156.') == parsing.BAD_VALUE
    assert d('FINAL: 1,567') == parsing.BAD_VALUE
    for t in CORPUS:  # diagnose agrees with the parser on validity
        assert (d(t) == parsing.OK) == (parsing.parse_answer(t) != parsing.INVALID), t


def test_starter_reward_matches_original():
    ref = load_starter_reward()
    answers = [7] * len(CORPUS)
    assert rewards.starter(CORPUS, answers) == ref.arithmetic_reward(CORPUS, answers)
    conv = [[{'role': 'assistant', 'content': t}] for t in CORPUS]  # TRL conversational format
    assert rewards.starter(conv, answers) == ref.arithmetic_reward(conv, answers)
    assert rewards.starter(['FINAL: 7', 'FINAL: 8', '7'], [7, 7, 7]) == [1.0, 0.1, 0.0]


def test_other_rewards():
    assert rewards.correct(['FINAL: 7', 'FINAL: 8', '7'], [7, 7, 7]) == [1.0, 0.0, 0.0]
    assert rewards.valid_format(['FINAL: 7', 'FINAL: 8', '7']) == [1.0, 1.0, 0.0]
    assert len(rewards.REWARDS) == len({f.__name__ for f in rewards.REWARDS.values()})  # unique TRL log names


def test_starter_prompt_matches_original():
    ref = load_starter_reward()
    t = prompts.get_template('starter')
    for e in ('47 + 38', '(43 - 17) * 6', '23 * 14 - 37'):
        assert t.messages(e) == ref.messages(e)


def test_all_templates_valid():
    for name, t in prompts.TEMPLATES.items():
        prompts.validate_template(t)
        assert '{' not in t.messages('1 + 1')[-1]['content'], name


def test_data_splits_and_templates():
    sizes = {'train': 1800, 'validation': 300, 'test': 600}
    expected = {'easy': {'N + N', 'N - N'}, 'medium': {'N * N', 'N + N * N'},
                'hard': {'(N - N) * N', 'N * N - N'}}
    for split, n in sizes.items():
        rows = data.load_rows(ROOT / 'data' / f'{split}.csv')
        assert len(rows) == n
        for d in data.DIFFICULTIES:
            group = [r for r in rows if r['difficulty'] == d]
            assert len(group) == n // 3
            assert {r['template'] for r in group} == expected[d]


def test_labels_are_correct():
    # Test-only sanity check of the provided labels (never used for inference).
    for split in ('train', 'validation'):
        for r in data.load_rows(ROOT / 'data' / f'{split}.csv'):
            assert eval(r['expression'], {'__builtins__': {}}) == r['answer'], r


def test_select_and_order():
    rows = data.load_rows(ROOT / 'data' / 'train.csv')
    hard = data.select(rows, difficulties=['hard'])
    assert len(hard) == 600 and all(r['difficulty'] == 'hard' for r in hard)
    assert len(data.select(rows, templates=['N * N - N'])) == 300
    cur = data.order(rows, 'by_difficulty', seed=0)
    diffs = [r['difficulty'] for r in cur]
    assert diffs == sorted(diffs, key=data.DIFFICULTIES.index)
    assert data.order(rows, 'random', 1) == data.order(rows, 'random', 1)  # seeded
    assert sorted(r['id'] for r in data.order(rows, 'random', 1)) == sorted(r['id'] for r in rows)


def test_lora_param_count_matches_pdf():
    assert lora_param_count(8, ['q_proj', 'v_proj']) == 540_672  # stated in the project PDF


def test_config_defaults_match_starter():
    try:
        from arith_rl.config import Config, load_config
    except ImportError as e:
        raise Skip(e)
    c = Config()
    assert (c.lora.r, c.lora.alpha, c.lora.target_modules) == (8, 16, ['q_proj', 'v_proj'])
    g = c.grpo
    assert (g.steps, g.learning_rate, g.num_generations, g.per_device_train_batch_size,
            g.gradient_accumulation_steps, g.max_prompt_length, g.max_completion_length,
            g.temperature, g.beta, g.loss_type, g.num_iterations) == (150, 2e-5, 4, 2, 4, 128, 64, 0.9, 0.02, 'grpo', 1)
    assert c.eval.max_new_tokens == 64 and c.run.seed == 42 and c.prompt.template == 'starter'


def test_config_yaml_and_overrides():
    try:
        import yaml  # noqa: F401
    except ImportError:
        raise Skip('pyyaml not installed')
    from arith_rl.config import load_config
    c = load_config(ROOT / 'configs' / 'baseline.yaml', ['grpo.beta=0.0', 'lora.target_modules=[q_proj,k_proj]'])
    assert c.run.name == 'baseline' and c.grpo.beta == 0.0 and c.lora.target_modules == ['q_proj', 'k_proj']
    for bad in (['grpo.nope=1'], ['eval.max_new_tokens=200'], ['grpo.num_generations=3']):
        try:
            load_config(ROOT / 'configs' / 'baseline.yaml', bad)
        except (KeyError, AssertionError):
            continue
        raise AssertionError(f'{bad} should be rejected')
    for p in (ROOT / 'configs').glob('*.yaml'):
        load_config(p)  # every shipped config must load


def test_output_path_keeps_dots():
    from arith_rl.evaluate import output_path
    assert str(output_path('results/x/baseline_adapter_rp1.0_t64', '.csv')).endswith('baseline_adapter_rp1.0_t64.csv')
    assert str(output_path('results/x/base_t64_rp1.1', '.metrics.json')).endswith('base_t64_rp1.1.metrics.json')


def test_template_examples_are_correct_and_unseen():
    from arith_rl.prompts import from_dict
    heldout = {r['expression'] for split in ('validation', 'test')
               for r in data.load_rows(ROOT / 'data' / f'{split}.csv')}
    train = {r['expression']: r['answer'] for r in data.load_rows(ROOT / 'data' / 'train.csv')}
    for name, t in prompts.TEMPLATES.items():
        examples = list(t.examples)
        if name in prompts.EMBEDDED_EXAMPLES:  # the worked example lives inside the user text
            q, a = prompts.EMBEDDED_EXAMPLES[name]
            assert f'Example: {q}\n{a}\n' in t.user, name
            examples.append((q, a))
        for q, a in examples:
            assert q not in heldout, f'{name}: example {q!r} is a validation/test question'
            assert parsing.parse_answer(a) == eval(q, {'__builtins__': {}}), f'{name}: wrong example {q!r}'
            if name.endswith('_train'):
                assert train.get(q) == parsing.parse_answer(a), f'{name}: {q!r} must be a training question with that label'
            else:
                assert q not in train, f'{name}: made-up example {q!r} unexpectedly occurs in train'
            for line in a.splitlines()[:-1]:  # every intermediate equality must hold
                parts = [eval(x, {'__builtins__': {}}) for x in line.split('=')]
                assert len(set(parts)) == 1, f'{name}: wrong step {line!r}'
        assert from_dict(t.to_dict()) == t  # survives the inference_config.json round trip


def test_fewshot_message_structure():
    msgs = prompts.get_template('steps_fewshot').messages('12 + 3 * 4')
    assert [m['role'] for m in msgs] == ['system', 'user', 'assistant', 'user', 'assistant', 'user']
    assert msgs[-1]['content'] == '12 + 3 * 4'


def test_split_prompts_differ_only_in_the_example():
    base = prompts.get_template('steps_example_train').user
    for name in ('steps_split_train', 'steps_split_add_train'):
        u = prompts.get_template(name).user
        assert u.split('Example:')[0] == base.split('Example:')[0], name           # same rules text
        assert u.split('Now calculate')[1] == base.split('Now calculate')[1], name  # same question line


def test_step_checker():
    from arith_rl import steps
    got = steps.check('57 * 79 = 57 * 70 + 57 * 9 = 4090 + 513 = 4603\n4603 - 22 = 4581\nFINAL: 4581')
    assert [(s['left'], s['right'], s['kind'], s['ok']) for s in got] == [
        ('57 * 79', '57 * 70 + 57 * 9', 'rewrite', True), ('57 * 70', '4090', 'mul_tens', False),
        ('57 * 9', '513', 'mul_digit', True), ('4090 + 513', '4603', 'add', True), ('4603 - 22', '4581', 'sub', True)]
    got = steps.check('36 * 50 = 36 * 5 * 10 = 180 * 10 = 1800\n(43 - 17) * 6 = 26 * 6 = 156')
    assert [(s['left'], s['kind']) for s in got] == [('36 * 50', 'rewrite'), ('36 * 5', 'mul_digit'),
        ('180 * 10', 'mul_pow10'), ('(43 - 17) * 6', 'rewrite'), ('26 * 6', 'mul_digit')]
    assert all(s['ok'] for s in got)
    assert steps.check('79 * 9 = 79 * 9 = 79', truncated=True) == []  # cut-off line ignored
    for name in steps_prompts():  # every worked example in our prompts is step-correct
        assert all(s['ok'] for s in steps.check(name)), name


def steps_prompts():
    return [a for _, a in prompts.EMBEDDED_EXAMPLES.values()]
