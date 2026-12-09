"""Step-level error analysis of completions (ANALYSIS ONLY: never used for training or inference).

A completion is a few lines of equality chains, e.g.
    57 * 79 = 57 * 70 + 57 * 9 = 4090 + 513 = 4603
Each '=' is one step: the two sides must have the same value. We check every step whose two sides are
plain arithmetic and classify it, so "2 wrong questions" becomes an error rate per kind of step, measured
over hundreds of questions (experiment 9: does a prompt reduce x-tens and addition slips in general?).

Step kinds (a step "L = R" where R is a single integer, i.e. a computation):
    mul_digit   a * b, one factor a single digit          (17 * 9 = 153)
    mul_pow10   a * 10 or a * 100 (appending zeros)       (180 * 10 = 1800)
    mul_tens    a * b, one factor a multiple of 10 >= 20  (57 * 70 = 3990)
    mul_2x2     a * b, both 2+ digits, neither round      (57 * 79 = 4503)
    add         a + b                                     (2880 + 192 = 3072)
    sub         a - b                                     (4503 - 22 = 4481)
    multi       several operations at once                (36 * 5 * 10 = 1800)
    rewrite     R is still an expression                  (57 * 79 = 57 * 70 + 57 * 9)
"""
import re
from collections import Counter

_ARITH = re.compile(r'^[\d\s+\-*()]+$')
_BINARY = re.compile(r'^\s*(\d+)\s*([+\-*])\s*(\d+)\s*$')
KINDS = ('mul_digit', 'mul_pow10', 'mul_tens', 'mul_2x2', 'add', 'sub', 'multi', 'rewrite')


def value(expr):
    """Integer value of a plain arithmetic expression, or None if it is not one."""
    expr = expr.strip()
    if not expr or not _ARITH.match(expr) or '**' in expr:
        return None
    try:
        v = eval(expr, {'__builtins__': {}}, {})  # digits, + - * ( ) only (checked above)
    except Exception:
        return None
    return v if isinstance(v, int) else None


def _terms(expr):
    """Split at top-level + and - (outside parentheses): (['57 * 70', '57 * 9'], ['+'])."""
    terms, ops, depth, cur = [], [], 0, ''
    for i, ch in enumerate(expr):
        depth += ch == '('
        depth -= ch == ')'
        if depth == 0 and ch in '+-' and cur.strip():
            terms.append(cur.strip()); ops.append(ch); cur = ''
        else:
            cur += ch
    terms.append(cur.strip())
    return terms, ops


def _factors(term):
    if '(' in term or len(_terms(term)[0]) > 1:
        return [term]
    return [f.strip() for f in term.split('*')]


def _is_int(x):
    return re.fullmatch(r'-?\d+', x.strip()) is not None


def kind(left, right):
    """Kind of a single computation 'left = right' (see module docstring)."""
    if not _is_int(right):
        return 'rewrite'
    m = _BINARY.match(left)
    if not m:
        return 'multi'
    a, op, b = m.group(1), m.group(2), m.group(3)
    if op == '+':
        return 'add'
    if op == '-':
        return 'sub'
    if len(a) == 1 or len(b) == 1:
        return 'mul_digit'
    if a in ('10', '100') or b in ('10', '100'):
        return 'mul_pow10'
    if int(a) % 10 == 0 or int(b) % 10 == 0:
        return 'mul_tens'
    return 'mul_2x2'


def _substeps(left, right):
    """Break one step into the computations it performs, as (left, right) pairs.

    '57 * 70 + 57 * 9 = 4090 + 513' -> [('57 * 70', '4090'), ('57 * 9', '513')]  (term by term)
    '36 * 5 * 10 = 180 * 10'        -> [('36 * 5', '180')]                        (common factor dropped)
    Anything else is one step (a rewrite if the right side is still an expression).
    """
    lt, lo = _terms(left)
    rt, ro = _terms(right)
    if len(lt) > 1 and lo == ro and len(lt) == len(rt):
        out = []
        for a, b in zip(lt, rt):
            if a != b:
                out.extend(_substeps(a, b))
        return out
    lf, rf = _factors(left), _factors(right)
    while len(lf) > 1 and len(rf) > 1 and lf[-1] == rf[-1]:
        lf, rf = lf[:-1], rf[:-1]
    return [(' * '.join(lf), ' * '.join(rf))]


def check(completion, truncated=False):
    """List of checked steps: dicts with left, right, kind, ok. Lines without '=' (e.g. FINAL) are skipped;
    for a truncated completion the last (cut-off) line is skipped."""
    lines = completion.splitlines()
    if truncated and lines:
        lines = lines[:-1]
    steps = []
    for line in lines:
        if '=' not in line or line.strip().startswith('FINAL'):
            continue
        parts = line.split('=')
        for left, right in zip(parts, parts[1:]):
            if value(left) is None or value(right) is None:
                continue  # not plain arithmetic (words, units, ...): not counted
            for l, r in _substeps(left.strip(), right.strip()):
                lv, rv = value(l), value(r)
                if lv is None or rv is None:
                    continue
                steps.append({'left': l, 'right': r, 'kind': kind(l, r), 'ok': lv == rv})
    return steps


def summarize(records):
    """Per-kind step counts and error rates over evaluation records (dicts with 'completion')."""
    n, bad = Counter(), Counter()
    examples = {}
    for r in records:
        for s in check(r['completion'], r.get('truncated', False)):
            n[s['kind']] += 1
            if not s['ok']:
                bad[s['kind']] += 1
                examples.setdefault(s['kind'], []).append(f"{s['left']} = {s['right']}")
    total = sum(n.values())
    return {'steps': total, 'wrong': sum(bad.values()),
            'by_kind': {k: {'n': n[k], 'wrong': bad[k], 'rate': bad[k] / n[k] if n[k] else None} for k in KINDS},
            'examples': {k: v[:5] for k, v in examples.items()}}
