import os
import sys

import pytest

TESTS = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(TESTS)
if REV not in sys.path:
    sys.path.insert(0, REV)


@pytest.fixture(scope='session')
def v1():
    """Namespace holding the verbatim v1 core block (notebook cells 2-9) and E2 fft code."""
    ns = {'__name__': 'v1_core'}
    for fn in ('_v1_core_block.py', '_v1_e2_fft.py'):
        with open(os.path.join(TESTS, fn), encoding='utf-8') as f:
            exec(compile(f.read(), fn, 'exec'), ns)
    return ns
