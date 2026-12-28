"""
The validation datasets (validation/data, loaded by datasets.py) are complete, unchanged, and usable offline.

Fast: no sampler runs. For the synthetic datasets this also checks that juliet's model at the true values equals the
generator's noise-free model, which validation/make_synthetic_data.py writes without calling juliet.
"""
import contextlib
import hashlib
import importlib.util
import io
import json
import sys

import numpy as np
import pytest

import juliet
from golden.tolerances import CATWOMAN_ARRAY_REL
from scientific.datasets import DATA, DATASETS, ROOT, SYNTHETIC, SYNTHETIC_FOLDERS, arguments, truth

sys.path.insert(0, str(ROOT / 'validation'))
import make_synthetic_data  # noqa: E402

# Copies in validation/data of files that the documentation links to, which stay where they are:
COPIES = {
    'k2-140/K2-140_lc.dat': 'tutorial1/data/K2-140_lc.dat',
    'k2-140/K2-140_rvs.dat': 'tutorial1/data/K2-140_rvs.dat',
    'k2-140/K2-140_photonly.dat': 'tutorial1/priors/K2-140_photonly.dat',
    'k2-140/K2-140_priors_circular_rvonly.dat': 'tutorial1/priors/K2-140_priors_circular_rvonly.dat',
    'k2-140/K2-140_priors_fullcircular.dat': 'tutorial1/priors/K2-140_priors_fullcircular.dat',
    'k2-32/K2-32_lc.dat': 'tutorial2/data/K2-32_lc.dat',
    'k2-32/K2-32_lceparams.dat': 'tutorial2/data/K2-32_lceparams.dat',
    'k2-32/K2-32_rvs.dat': 'tutorial2/data/K2-32_rvs.dat',
    'k2-32/K2-32_priors.dat': 'tutorial2/priors/K2-32_priors.dat',
    'toi-141/rvs_toi141.dat': 'docs/tutorials/rvs_toi141.dat',
    'toi-141/GP_regressors_rv.dat': 'docs/tutorials/GP_regressors_rv.dat',
    'toi-141/GP_regressors_rv_i-i.dat': 'docs/tutorials/GP_regressors_rv_i-i.dat',
    'hats-46/hats-46_data_LCOGT.txt': 'docs/tutorials/hats-46_data_LCOGT.txt',
    'hats-46/hats-46_data_SWOPE.txt': 'docs/tutorials/hats-46_data_SWOPE.txt',
    'chat-transit/lc_lm.dat': 'docs/tutorials/lc_lm.dat',
}

HAS_CATWOMAN = importlib.util.find_spec('catwoman') is not None


def quietly(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


@pytest.mark.parametrize('name', sorted(DATASETS))
def test_dataset_loads_offline(name, monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError('a validation dataset tried to download data')
    monkeypatch.setattr('urllib.request.urlopen', no_network)
    load_kwargs, _ = arguments(name)
    dataset = quietly(juliet.load, **load_kwargs)
    assert list(dataset.inames_lc or []) + list(dataset.inames_rv or [])


@pytest.mark.parametrize('copy', sorted(COPIES))
def test_copy_is_identical_to_the_documentation_file(copy):
    assert (DATA / copy).read_bytes() == (ROOT / COPIES[copy]).read_bytes()


def test_stored_light_curves_match_their_record():
    sources = json.loads((DATA / 'sources.json').read_text())
    assert sorted(sources) == sorted(make_tess_targets())
    for target, record in sources.items():
        assert hashlib.sha256((DATA / target).read_bytes()).hexdigest() == record['text_sha256'], target
        assert sum(1 for _ in open(DATA / target)) == record['points'], target


def make_tess_targets():
    spec = importlib.util.spec_from_file_location('make_tess_data', ROOT / 'validation' / 'make_tess_data.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return list(module.LIGHT_CURVES.values()) + [target for target, *_ in module.SAP_TRANSITS.values()]


def test_every_dataset_folder_has_a_readme():
    folders = [folder for folder in DATA.iterdir() if folder.is_dir()] + [SYNTHETIC]
    assert [folder.name for folder in folders if not (folder / 'README.md').exists()] == []


# ---------------------------------------------------------------- Synthetic datasets
NEEDS_CATWOMAN = pytest.mark.skipif(not HAS_CATWOMAN, reason='catwoman is not installed')
GENERATORS = [pytest.param(name, marks=NEEDS_CATWOMAN if 'catwoman' in name else ())
              for name in sorted(make_synthetic_data.DATASETS)]


@pytest.mark.parametrize('folder', GENERATORS)
def test_generator_reproduces_the_stored_files(folder):
    files, values, _ = make_synthetic_data.DATASETS[folder]()
    # Values are written to ten decimals. catwoman's transit differs between platforms by more than that last digit
    # (see CATWOMAN_ARRAY_REL in tests/golden/tolerances.py):
    atol = CATWOMAN_ARRAY_REL if 'catwoman' in folder else 2e-10
    assert json.loads((SYNTHETIC / folder / 'truth.json').read_text()) == pytest.approx(values, rel=1e-12)
    for filename, text in files.items():
        stored = (SYNTHETIC / folder / filename).read_text().split('\n')
        generated = text.split('\n')
        assert len(stored) == len(generated)
        for old, new in zip(stored, generated):
            old, new = old.split(), new.split()
            assert [value for value in old if not is_number(value)] == [value for value in new if not is_number(value)]
            np.testing.assert_allclose([float(v) for v in old if is_number(v)], [float(v) for v in new if is_number(v)],
                                       rtol=0., atol=atol)


def is_number(text):
    try:
        float(text)
    except ValueError:
        return False
    return True


# S1a and S1b agree from 2.2.11, which fixed issue #135 (every planet took the last planet's TTV shifts).
AGREEMENT = ['S1a', 'S1b', 'S2', 'S3', 'S4', 'S5',
             pytest.param('S6', marks=NEEDS_CATWOMAN), 'A1', 'S7']


def juliet_model_at_truth(name):
    load_kwargs, fit_kwargs = arguments(name)
    values = truth(SYNTHETIC_FOLDERS[name])
    if name == 'S4':
        # A global photometric GP can't be evaluated (see tests/contract), so compare the transit without it:
        load_kwargs = {key: value for key, value in load_kwargs.items() if key != 'GPlceparamfile'}
        load_kwargs['priors'] = {key: value for key, value in load_kwargs['priors'].items() if not key.startswith('GP_')}
    priors = load_kwargs['priors']
    samples = {key: np.full(3, value) for key, value in values.items()
               if key in priors and priors[key]['distribution'] != 'fixed'}
    # With the T parametrization, juliet.fit adds P and t0 to the posterior from the transit times:
    for key in ('P_p1', 't0_p1', 'P_p2', 't0_p2'):
        if key in values and key not in samples:
            samples[key] = np.full(3, values[key])
    dataset = quietly(juliet.load, **load_kwargs)
    out = []
    for kind in ('lc', 'rv'):
        if getattr(dataset, 't_' + kind) is None:
            continue
        model = quietly(juliet.model, dataset, modeltype=kind, **fit_kwargs)
        model.set_posterior_samples(samples)
        out += [quietly(model.evaluate, instrument, all_samples=True) for instrument in model.inames]
    if 'extra_loglikelihood' in load_kwargs:
        astrometry = load_kwargs['extra_loglikelihood']
        out += [astrometry.evaluate(instrument, parameter_values=values, all_samples=True) for instrument in astrometry.inames]
    return np.concatenate(out)


@pytest.mark.parametrize('name', AGREEMENT)
def test_juliet_gives_the_generator_model_at_the_true_values(name):
    expected = make_synthetic_data.DATASETS[SYNTHETIC_FOLDERS[name]]()[2]
    computed = juliet_model_at_truth(name)
    # catwoman approximates the transit to its own error tolerance, which juliet sets differently from its default:
    # In S7, 1e-7 is of the RVs, in m/s: a BJD in double precision is rounded by up to 5e-10 days, in which they change by 6e-8.
    atol = {'S6': 1e-6, 'S7': 1e-7}.get(name, 1e-9)
    assert np.max(np.abs(computed - expected)) < atol


@pytest.mark.parametrize('name', sorted(SYNTHETIC_FOLDERS))
def test_every_free_parameter_has_a_true_value(name):
    load_kwargs, _ = arguments(name)
    values = truth(SYNTHETIC_FOLDERS[name])
    free = [key for key, prior in load_kwargs['priors'].items() if prior['distribution'] != 'fixed']
    assert [key for key in free if key not in values] == []


def test_every_dataset_has_reference_settings():
    spec = importlib.util.spec_from_file_location('reference_settings', ROOT / 'validation' / 'settings.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert sorted(module.DATASET_IDS) == sorted(DATASETS)
    assert sorted(module.RUN_IDS) == sorted(module.SETTINGS)
    assert all(module.dataset_of(run) in DATASETS for run in module.RUN_IDS)
    assert all(row['sampler'] for row in module.SETTINGS.values())
    assert all(row['bundle'] in ('full', 'light') for row in module.SETTINGS.values())
    assert len({row['seed'] for row in module.SETTINGS.values()}) == len(module.SETTINGS)


def test_juliet_models_A1_as_the_exact_posterior_assumes():
    """juliet's RV model for A1 is the linear model that validation/analytic.py integrates, at any parameter values.
    (Its log-likelihood, constants included, is checked on the stored samples by test_replay.py.)"""
    import analytic
    load_kwargs, _ = arguments('A1')
    dataset = quietly(juliet.load, **load_kwargs)
    model = quietly(juliet.model, dataset, modeltype='rv')
    X, y, errors = analytic.design()
    rng = np.random.default_rng(0)
    for values in rng.normal(analytic.exact()['mean'], 1., size=(5, len(analytic.NAMES))):
        model.set_posterior_samples({name: np.full(1, value) for name, value in zip(analytic.NAMES, values)})
        computed = quietly(model.evaluate, 'A', all_samples=True)
        np.testing.assert_allclose(computed, X @ values, rtol=0., atol=1e-10)
