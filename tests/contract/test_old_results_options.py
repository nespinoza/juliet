"""Results of juliet < 2.2.11 (which have no fingerprint), read without giving pl, pu and ta again."""
import pickle

import numpy as np
import pytest

import juliet
from support.build import rv_parameters, transit_parameters
from support.datasets import lc_data, rv_data

pytestmark = pytest.mark.contract


def priors_of(params, **free):
    priors = {name: {'distribution': 'fixed', 'hyperparameters': value} for name, value in params.items()}
    priors.update({name: {'distribution': 'uniform', 'hyperparameters': limits} for name, limits in free.items()})
    return priors


def fit(priors, folder, start, load_kwargs=None, data=None, **kwargs):
    dataset = juliet.load(priors=priors, starting_point=start, out_folder=str(folder), **(load_kwargs or {}), **(data or lc_data()))
    return dataset.fit(**dict(dict(sampler='emcee', nwalkers=6, nsteps=10, nburnin=5), **kwargs))


def forget_the_fingerprint(folder):
    results_file = folder / 'emcee_posteriors.pkl'
    results = pickle.loads(results_file.read_bytes())
    del results['fingerprint']
    results_file.write_bytes(pickle.dumps(results))


def test_the_transit_model_has_the_limits_of_the_fit(tmp_path):
    params = {name: value for name, value in transit_parameters().items() if name not in ('b_p1', 'p_p1')}
    priors, start = priors_of(params, r1_p1=[0.4, 0.6], r2_p1=[0.4, 0.6]), {'r1_p1': 0.5, 'r2_p1': 0.5}
    first = fit(priors, tmp_path / 'fit', start, pl=0., pu=0.2)
    forget_the_fingerprint(tmp_path / 'fit')
    again = fit(priors, tmp_path / 'fit', start)
    np.testing.assert_array_equal(again.lc.evaluate('A', all_samples=True), first.lc.evaluate('A', all_samples=True))


def test_the_trend_has_the_time_of_the_fit(tmp_path):
    params = dict(rv_parameters(), rv_slope=0.1, rv_intercept=0.)
    priors, start = priors_of(params, K_p1=[0., 10.]), {'K_p1': 5.}
    first = fit(priors, tmp_path / 'fit', start, data=rv_data(), ta=2458400.)
    forget_the_fingerprint(tmp_path / 'fit')
    again = fit(priors, tmp_path / 'fit', start, data=rv_data())
    np.testing.assert_array_equal(again.rv.evaluate('A', all_samples=True), first.rv.evaluate('A', all_samples=True))
