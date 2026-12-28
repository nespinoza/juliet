import importlib

import pytest

# The C version (step E2 of docs/dev/refactoring/orbit_engine.md) goes here, and takes all the same tests.
VERSIONS = ['juliet.engine._numpy']


@pytest.fixture(params=VERSIONS, ids=[name.rsplit('_', 1)[1] for name in VERSIONS])
def engine(request):
    return importlib.import_module(request.param)
