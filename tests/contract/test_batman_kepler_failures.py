"""
batman stops with a RuntimeError for some orbits with eccentricities above 0.97 or so, because its solver of Kepler's
equation doesn't converge. Until 2.2.11 one of these samples ended the fit. From 2.3.0 it is rejected, like the ones with
eccentricities above ecclim, and fit warns with how many there were.
"""
import sys

import numpy as np
import pytest

import juliet
from contract.helpers import fit_without_sampling, free_vector
from sampler.recovery import fit_priors, synthetic_transit
from support.build import transit_parameters
from support.datasets import lc_data

pytestmark = pytest.mark.contract

ORBITS = 3000


@pytest.fixture
def results(out_folder):
    return fit_without_sampling(transit_parameters(), out_folder, **lc_data(('A',)))


def test_an_orbit_batman_cannot_compute_is_rejected(results):
    """With batman itself: this tries orbits until one fails. The samples after it aren't affected."""
    params = transit_parameters()
    expected = results.loglike(free_vector(results, params))
    assert expected > -1e100
    rng = np.random.default_rng(1)
    for _ in range(ORBITS):
        orbit = dict(params, ecc_p1=rng.uniform(0.99, 0.9999), omega_p1=rng.uniform(0., 360.))
        log_likelihood = results.loglike(free_vector(results, orbit))
        if results.lc.kepler_failures > 0:
            break
    else:
        pytest.skip('This version of batman computed all the orbits.')
    assert results.lc.kepler_failures == 1
    assert log_likelihood == -1e101
    assert results.loglike(free_vector(results, params)) == expected


def test_other_errors_are_raised(results, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError('a problem in a function of the user')

    monkeypatch.setattr(results.lc, 'generate', fail)
    with pytest.raises(RuntimeError, match='a function of the user'):
        results.loglike(free_vector(results, transit_parameters()))
    assert results.lc.kepler_failures == 0


def test_a_fit_ends_and_warns_with_the_number_of_failures(out_folder, monkeypatch):
    """Here batman fails for every eccentricity above 0.5, so that the test doesn't depend on its version."""
    module = sys.modules[juliet.model.__module__]
    original = module.batman_light_curve

    def sometimes_failing(m, params):
        if params.ecc > 0.5:
            raise RuntimeError('Eccentric anomaly computation reached the maximum number of interations')
        return original(m, params)

    monkeypatch.setattr(module, 'batman_light_curve', sometimes_failing)
    priors = {name: prior for name, prior in fit_priors().items() if name not in ('ecc_p1', 'omega_p1')}
    for name in ('secosomega_p1', 'sesinomega_p1'):
        priors[name] = {'distribution': 'uniform', 'hyperparameters': [-1., 1.]}
    t, y, yerr = synthetic_transit()
    dataset = juliet.load(priors=priors, t_lc=t, y_lc=y, yerr_lc=yerr, out_folder=out_folder)
    with pytest.warns(UserWarning, match=r'batman could not compute the orbit of \d+ of the parameter sets'):
        results = dataset.fit(sampler='dynesty', n_live_points=30, maxiter=200, rstate=np.random.default_rng(3))
    samples = results.posteriors['posterior_samples']
    assert np.max(samples['secosomega_p1'] ** 2 + samples['sesinomega_p1'] ** 2) <= 0.5
