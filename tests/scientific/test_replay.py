"""
Posterior replay (section 5.3 of docs/dev/refactoring/fable_claude_refactoring.md): for every reference bundle, the
log-likelihood juliet gives the 200 stored posterior samples, and the model it evaluates at the stored median, must
equal what juliet gave when the reference was made.

This puts real data, real priors and realistic parameter values into the fast suite. No sampler runs. A dataset whose
bundle isn't there yet is skipped (see validation/README.md for how bundles are made). JULIET_REFERENCES points the
test at another folder of references, such as one made with run_reference.py --quick.
"""
import contextlib
import io
import json
import os
import warnings
from pathlib import Path

import numpy as np
import pytest

import juliet
from contract.helpers import write_results
from golden.tolerances import ARRAY_ABS_OF_LARGEST, ARRAY_REL, CATWOMAN_ARRAY_REL, CATWOMAN_LOGLIKE_REL, LOGLIKE_ABS, \
    LOGLIKE_REL
from scientific.bundles import changed_by_fix, juliet_version, reference_settings
from scientific.datasets import DATASETS, ROOT, arguments

REFERENCES = Path(os.environ.get('JULIET_REFERENCES', ROOT / 'validation' / 'references'))
CATWOMAN = ('S6',)
# Stored log-likelihoods that juliet got wrong when the reference was made, with the right value and why. The test
# checks these samples against the right value, and warns that the stored one differs.
# (reference, dataset): {sample: (right log-likelihood, why)}
EXPLAINED = {
    ('ref-2.2.10', 'S2'): {132: (7094.708644472422,
                                 'a repeated posterior sample of an eclipse fit: batman placed the eclipse from t0 instead of '
                                 't_secondary when the same t_secondary came twice in a row (fixed in 2.2.11, '
                                 'tests/unit/test_eclipse_repeated_sample.py)')},
}


def bundles():
    references = sorted(path for path in REFERENCES.iterdir() if path.is_dir()) if REFERENCES.exists() else []
    found = []
    for reference in references:
        for name in sorted(DATASETS):
            found.append(pytest.param(reference, name, id='{}-{}'.format(reference.name, name)))
    if not found:
        found = [pytest.param(None, name, id=name) for name in sorted(DATASETS)]
    return found


def quietly(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def stored(reference, name):
    if reference is None:
        pytest.skip('No reference bundles in {} yet (validation/README.md says how to make them).'.format(REFERENCES))
    folder = reference / name
    summary = folder / 'summary.json'
    if not (summary.exists() and json.loads(summary.read_text()).get('complete')):
        pytest.skip('{} has no bundle for {}.'.format(reference.name, name))
    if name in CATWOMAN:
        pytest.importorskip('catwoman')
    return np.load(folder / 'replay.npz')


def fit_from_samples(name, names, values, out_folder):
    """A juliet.fit object reading the stored samples as its results. No sampler runs."""
    load_kwargs, fit_kwargs = arguments(name)
    samples = {parameter: values[:, i] for i, parameter in enumerate(names)}
    write_results(out_folder, samples, 'dynesty', **{key: fit_kwargs[key] for key in ('pl', 'pu', 'ta')
                                                      if key in fit_kwargs})
    dataset = quietly(juliet.load, out_folder=out_folder, **load_kwargs)
    return quietly(dataset.fit, sampler='dynesty', **fit_kwargs)


def expect_the_fix_to_change(reference, name, computed, expected, rtol, atol, what='log-likelihoods'):
    """For a dataset fitted before a fix that changes its results (CHANGED_BY_FIXES in validation/settings.py): the fix must change what
    was stored, and the test warns instead of comparing. Returns whether that was the case."""
    why = changed_by_fix(reference, name)
    if why is None:
        return False
    assert not np.allclose(computed, expected, rtol=rtol, atol=atol), \
        '{} {}: expected the fix to change the stored {}, which it does not ({})'.format(reference.name, name, what, why)
    warnings.warn('{} {}: the stored {} differ from juliet\'s now, as expected: {}.'.format(
        reference.name, name, what, why))
    return True


@pytest.mark.parametrize('reference, name', bundles())
def test_loglike_of_the_stored_samples(reference, name, tmp_path):
    with stored(reference, name) as replay:
        names, values, expected = list(replay['names']), replay['values'], replay['loglike']
    results = fit_from_samples(name, names, values, str(tmp_path / 'fit') + '/')
    columns = [names.index(parameter) for parameter in results.paramnames]
    computed = np.array([results.loglike(values[i, columns]) for i in range(len(values))])
    rtol = CATWOMAN_LOGLIKE_REL if name in CATWOMAN else LOGLIKE_REL
    expected = np.array(expected, dtype=float)
    if expect_the_fix_to_change(reference, name, computed, expected, rtol, LOGLIKE_ABS):
        return
    for i, (right, why) in EXPLAINED.get((reference.name, name), {}).items():
        warnings.warn('{} {}: sample {} was stored with log-likelihood {:.6f}, which should be {:.6f}: {}.'.format(
            reference.name, name, i, expected[i], right, why))
        expected[i] = right
    np.testing.assert_allclose(computed, expected, rtol=rtol, atol=LOGLIKE_ABS)


def test_explained_samples_differ_from_what_was_stored():
    for (reference, name), samples in EXPLAINED.items():
        if not (REFERENCES / reference / name / 'replay.npz').exists():
            continue
        with np.load(REFERENCES / reference / name / 'replay.npz') as replay:
            for i, (right, _) in samples.items():
                assert abs(replay['loglike'][i] - right) > LOGLIKE_ABS, (reference, name, i)


# Before 2.2.11, evaluate() returned NaN where a celerite GP's prediction crossed a gap much longer than the GP's time
# scale (celerite's predict overflows there; tests/unit/test_gp_predict_gaps.py). Fits weren't affected, since the
# likelihood doesn't use predict, but stored models have NaN points (R8b's CORALIE14 and CORALIE07 in ref-2.2.10).
NAN_MODELS_FIXED_IN = (2, 2, 11)


def without_stored_nans(reference, name, key, computed, expected):
    """(computed, expected) at the points where the stored model is finite. Stored NaN points are accepted only from
    references made before the fix, and juliet's model must be finite there."""
    stored_nan = ~np.isfinite(expected)
    if not stored_nan.any():
        return computed, expected
    assert reference_settings.version_tuple(juliet_version(reference)) < NAN_MODELS_FIXED_IN, \
        '{} {} {}: the stored model has NaN points'.format(reference.name, name, key)
    assert np.all(np.isfinite(computed[stored_nan])), '{} {} {}: juliet\'s model has NaN points'.format(
        reference.name, name, key)
    warnings.warn('{} {} {}: {} stored NaN points, from celerite\'s prediction across long gaps before 2.2.11, are '
                  'finite now; the other points are compared.'.format(reference.name, name, key, int(stored_nan.sum())))
    return computed[~stored_nan], expected[~stored_nan]


@pytest.mark.parametrize('reference, name', bundles())
def test_model_at_the_stored_median(reference, name, tmp_path):
    with stored(reference, name) as replay:
        names, values = list(replay['names']), replay['values']
        median = {key: np.array([value]) for key, value in zip(replay['median_names'], replay['median_values'])}
        models = {key: replay[key] for key in replay.files if key.endswith('/median_model')}
    if not models:
        pytest.skip('The bundle has no model at the median: juliet could not evaluate this dataset.')
    results = fit_from_samples(name, names, values, str(tmp_path / 'fit') + '/')
    rtol = CATWOMAN_ARRAY_REL if name in CATWOMAN else ARRAY_REL
    for key, expected in models.items():
        kind, instrument, _ = key.split('/')
        computed = quietly(getattr(results, kind).evaluate, instrument, parameter_values=median, all_samples=True)
        computed, expected = without_stored_nans(reference, name, key, np.asarray(computed, dtype=float), expected)
        if expect_the_fix_to_change(reference, name, computed, expected, rtol,
                                    ARRAY_ABS_OF_LARGEST * np.nanmax(np.abs(expected)), key):
            continue
        np.testing.assert_allclose(computed, expected, rtol=rtol, atol=ARRAY_ABS_OF_LARGEST * np.nanmax(np.abs(expected)),
                                   err_msg=key)
