"""Every test of the engine runs with its two versions: the one in C and the one in NumPy."""
import importlib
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
