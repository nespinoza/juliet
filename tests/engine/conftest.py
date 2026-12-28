"""Every test of the engine runs with its two versions: the one in C and the one in NumPy."""
import importlib
import json
import os

import pytest


def version_in_c():
    try:
        return importlib.import_module('juliet.engine._c')
    except ImportError:
        # The CI sets this variable, so that a version in C that doesn't compile is never mistaken for a success:
        if os.environ.get('JULIET_ENGINE_IN_C') == 'required':
            raise
        pytest.skip('the engine in C is not compiled: run "python setup.py build_ext --inplace"')


@pytest.fixture(params=['c', 'numpy'])
def engine(request):
    return version_in_c() if request.param == 'c' else importlib.import_module('juliet.engine._numpy')


@pytest.fixture
def c():
    return version_in_c()


@pytest.fixture(scope='session')
def saved_timing(request):
    """The list where test_timing.py puts its results, which are saved at the end. None without --save-timing."""
    file = request.config.getoption('--save-timing')
    if file is None:
        yield None
        return
    results = []
    yield results
    if results:
        from engine import timing
        file.write_text(json.dumps(timing.record(results), indent=1) + '\n')
