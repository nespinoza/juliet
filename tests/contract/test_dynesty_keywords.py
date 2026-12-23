"""
The keywords given to fit reach dynesty, and a seeded dynesty fit can be repeated exactly (issue #138, step 1.3 of
docs/dev/refactoring/fable_claude_refactoring.md).

Before 2.2.11, juliet read the keywords dynesty accepts from the sampler class's __init__. dynesty's NestedSampler has
none since dynesty 2 (it dispatches in __new__), so every keyword for it was dropped silently: bound, sample, walks,
rstate... The documented dynesty_* arguments of fit were applied only with the deprecated use_dynesty flag.

The fits here are tiny (a few dozen live points, a few hundred iterations): they test what juliet hands to dynesty, not
the posterior.
"""
import functools
import glob
import warnings

import numpy as np
import pytest

import dynesty
import dynesty.sampler
import dynesty.dynamicsampler
import juliet
from sampler.recovery import TRUTH, fit_priors, synthetic_transit

pytestmark = pytest.mark.contract

SHORT = {'dynesty': {'maxiter': 300}, 'dynamic_dynesty': {'maxiter': 300, 'maxiter_init': 200, 'maxbatch': 1}}


def fit(sampler, out_folder, **kwargs):
    t, y, yerr = synthetic_transit()
    dataset = juliet.load(priors=fit_priors(), t_lc=t, y_lc=y, yerr_lc=yerr, out_folder=out_folder)
    return dataset.fit(sampler=sampler, n_live_points=30, **dict(SHORT[sampler], **kwargs))


@pytest.fixture
def received(monkeypatch):
    """Records the keywords juliet gives dynesty's sampler classes and run_nested, which still run as usual."""
    seen = {}

    def recording(target, name):
        @functools.wraps(target)
        def wrapper(*args, **kwargs):
            seen.setdefault(name, {}).update(kwargs)
            return target(*args, **kwargs)
        return wrapper

    monkeypatch.setattr(dynesty, 'NestedSampler', recording(dynesty.NestedSampler, 'constructor'))
    monkeypatch.setattr(dynesty, 'DynamicNestedSampler', recording(dynesty.DynamicNestedSampler, 'constructor'))
    monkeypatch.setattr(dynesty.sampler.Sampler, 'run_nested', recording(dynesty.sampler.Sampler.run_nested, 'run'))
    monkeypatch.setattr(dynesty.dynamicsampler.DynamicSampler, 'run_nested',
                        recording(dynesty.dynamicsampler.DynamicSampler.run_nested, 'run'))
    return seen


@pytest.mark.parametrize('sampler', ['dynesty', 'dynamic_dynesty'])
def test_keywords_reach_the_sampler(sampler, received, out_folder):
    rstate = np.random.default_rng(1)
    fit(sampler, out_folder, bound='single', sample='unif', rstate=rstate)
    assert received['constructor']['bound'] == 'single'
    assert received['constructor']['sample'] == 'unif'
    assert received['constructor']['rstate'] is rstate
    assert received['run']['maxiter'] == 300


def test_documented_dynesty_arguments_work_with_the_sampler_string(received, out_folder):
    fit('dynesty', out_folder, dynesty_bound='single', dynesty_sample='unif')
    assert (received['constructor']['bound'], received['constructor']['sample']) == ('single', 'unif')


def test_a_keyword_no_dynesty_function_takes_is_warned_about(out_folder):
    with pytest.warns(UserWarning, match='not_a_dynesty_keyword'):
        fit('dynesty', out_folder, not_a_dynesty_keyword=1)


def test_keywords_dynesty_takes_are_not_warned_about(out_folder):
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='These keywords were given to fit')
        fit('dynesty', out_folder, bound='single', rstate=np.random.default_rng(2))


@pytest.mark.parametrize('sampler', ['dynesty', 'dynamic_dynesty'])
def test_the_same_seed_gives_the_same_samples(sampler, tmp_path):
    samples = []
    for repeat in range(2):
        results = fit(sampler, str(tmp_path / str(repeat)) + '/', rstate=np.random.default_rng(7))
        samples.append(np.column_stack([results.posteriors['posterior_samples'][name] for name in TRUTH]))
    np.testing.assert_array_equal(samples[0], samples[1])


class Interrupted(Exception):
    pass


@pytest.mark.parametrize('sampler', ['dynesty', 'dynamic_dynesty'])
def test_dynesty_resume_continues_an_interrupted_fit(sampler, monkeypatch, out_folder):
    """Until 2.2.10, dynamic_dynesty started again from the beginning unless resume=True was given too."""
    loglike, calls = juliet.fit.loglike, []

    def interrupted(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 400:
            raise Interrupted
        return loglike(self, *args, **kwargs)

    interrupted.__name__ = 'loglike'  # the name under which it is saved in the checkpoint
    with monkeypatch.context() as patch, pytest.raises(Interrupted):
        patch.setattr(juliet.fit, 'loglike', interrupted)
        fit(sampler, out_folder, dynesty_save_states=True, checkpoint_every=1e-6)
    checkpoint, = glob.glob(out_folder + '*_checkpoint.pkl')
    before = np.array(dynesty.utils.restore_sampler(checkpoint).saved_run['logl'])
    assert len(before) > 20

    results = fit(sampler, out_folder, dynesty_resume=True)
    after = results.posteriors['dynesty_output'].logl
    assert np.isin(before, after).all()
    assert len(after) > len(before)
