"""Finding the reference bundles (validation/references/<reference>/<run>/) from the tests that read them."""
import json
import os
from pathlib import Path

import pytest

from scientific.datasets import ROOT  # (also puts validation/ on sys.path)
import settings as reference_settings  # noqa: E402  validation/settings.py

REFERENCES = Path(os.environ.get('JULIET_REFERENCES', ROOT / 'validation' / 'references'))
RUN_IDS = reference_settings.RUN_IDS
dataset_of = reference_settings.dataset_of


def references():
    return sorted(path for path in REFERENCES.iterdir() if path.is_dir()) if REFERENCES.exists() else []


def cases(runs):
    """pytest parameters (reference folder, run) for every reference and run; (None, run) when there are none yet."""
    found = [pytest.param(reference, run, id='{}-{}'.format(reference.name, run))
             for reference in references() for run in runs]
    return found or [pytest.param(None, run, id=run) for run in runs]


def summary(reference, run):
    """The summary.json of a complete bundle, or a skip."""
    if reference is None:
        pytest.skip('No reference bundles in {} yet (validation/README.md says how to make them).'.format(REFERENCES))
    path = reference / run / 'summary.json'
    if not path.exists():
        pytest.skip('{} has no bundle for {}.'.format(reference.name, run))
    out = json.loads(path.read_text())
    if not out.get('complete'):
        pytest.skip('{} has no complete bundle for {}.'.format(reference.name, run))
    return out



def juliet_version(reference):
    """The juliet version a reference was made with, from its reference.json."""
    return json.loads((reference / 'reference.json').read_text())['juliet_version']


def changed_by_fix(reference, dataset):
    """Why the dataset's fits in this reference were made with a bug that juliet has fixed since, or None
    (validation/settings.py, CHANGED_BY_FIXES)."""
    if reference is None or not (reference / 'reference.json').exists():
        return None
    return reference_settings.changed_by_fix(dataset, juliet_version(reference))
