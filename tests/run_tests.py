"""Dependency-free test runner (also pytest-compatible): python tests/run_tests.py

Covers everything that does not need a GPU: parser, rewards, prompts, data,
config, and LoRA parameter accounting. Tests needing pyyaml are skipped if it is missing.
"""
import importlib.util
import sys
sys.dont_write_bytecode = True  # keep project2_starterkit/ pristine
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))


class Skip(Exception):
    pass


def load_starter_reward():
    """The original starter-kit reward.py, used as the reference implementation."""
    path = ROOT / 'project2_starterkit' / 'reward.py'
    if not path.exists():
        raise Skip(f'{path} not found')
    spec = importlib.util.spec_from_file_location('starter_reward', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    passed = failed = skipped = 0
    for f in sorted(Path(__file__).parent.glob('test_*.py')):
        spec = importlib.util.spec_from_file_location(f.stem, f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for name in sorted(n for n in dir(mod) if n.startswith('test_')):
            try:
                getattr(mod, name)()
                passed += 1
            except Exception as e:
                if type(e).__name__ == 'Skip':  # tests import their own copy of this module
                    skipped += 1
                    print(f'SKIP {f.stem}.{name}: {e}')
                    continue
                failed += 1
                print(f'FAIL {f.stem}.{name}')
                traceback.print_exc()
    print(f'{passed} passed, {failed} failed, {skipped} skipped')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
