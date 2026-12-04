"""Answer parser (verbatim from the starter kit) plus failure diagnostics.

`parse_answer` is the *fixed* parser used for grading and must not be changed.
`diagnose` is only an analysis helper: it explains *why* a completion failed,
it never changes what counts as correct.
"""
import re

INVALID = -999999

# --- Fixed parser: identical behaviour to project2_starterkit/reward.py -------------
def parse_answer(text):
    # Require exactly one explicit final marker, on the final nonempty line.
    if len(re.findall(r'(?im)^\s*FINAL\s*:', text)) != 1:
        return INVALID
    match = re.fullmatch(r'FINAL:\s*([+-]?[0-9]{1,6})', text.strip().splitlines()[-1].strip(), re.I)
    if not match:
        return INVALID
    return int(match.group(1))
# ------------------------------------------------------------------------------------

# Failure categories reported by `diagnose`.
OK = 'ok'                      # parser returned an integer
NO_FINAL = 'no_final'          # no line starting with FINAL:
MULTI_FINAL = 'multi_final'    # more than one FINAL: line
NOT_LAST = 'final_not_last'    # FINAL: line exists but is not the last nonempty line
BAD_VALUE = 'bad_value'        # last line is FINAL: but value is not a plain integer (e.g. "156.", "1,567", "**156**")
CATEGORIES = (OK, NO_FINAL, MULTI_FINAL, NOT_LAST, BAD_VALUE)


def diagnose(text):
    """Classify a completion's format. Returns one of CATEGORIES."""
    if parse_answer(text) != INVALID:
        return OK
    n = len(re.findall(r'(?im)^\s*FINAL\s*:', text))
    if n == 0:
        return NO_FINAL
    if n > 1:
        return MULTI_FINAL
    lines = text.strip().splitlines()
    if not re.match(r'(?i)^\s*FINAL\s*:', lines[-1]):
        return NOT_LAST
    return BAD_VALUE
