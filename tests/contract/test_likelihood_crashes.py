"""
Likelihoods that crashed before 2.2.11 (step 1.4 of docs/dev/refactoring/fable_claude_refactoring.md).

- A global model without a GP: get_log_likelihood had no return on that path, so it gave None and fit.loglike raised
  TypeError. Any prior name with "_lc" or "_rv" after the parameter name makes a model global.
- extra_loglikelihood: fit.loglike called it without self., so any fit given one raised NameError. A parameter that no
  light-curve or RV model uses is still sampled and handed to it, which is how a likelihood juliet doesn't know (for
  example astrometry) can be added to a fit.
- The object fit() returns: fit() replaces self.posteriors with the results, and loglike read the current parameter
  values from it, so loglike raised KeyError for a fixed parameter. See test_review_findings.py.
"""
import numpy as np
import pytest

from contract.helpers import fit_without_sampling, free_vector
from support.build import build, make_priors, transit_parameters
from support.datasets import lc_data

pytestmark = pytest.mark.contract

INSTRUMENTS = ('A', 'B')


def loglike_of_model(params, data):
    _, model = build(params, 'lc', **data)
    model.generate(params)
    return model.global_model, model.get_log_likelihood(params)


def test_a_global_model_without_a_gp_has_the_per_instrument_likelihood():
    """Without a GP, the instruments are independent, so the global and per-instrument likelihoods are the same. The
    `theta0_lc` prior only makes the model global (see the plan, step 1.4: it is sampled and has no effect)."""
    data = lc_data(INSTRUMENTS)
    per_instrument, expected = loglike_of_model(transit_parameters(INSTRUMENTS), data)
    is_global, computed = loglike_of_model(dict(transit_parameters(INSTRUMENTS), theta0_lc=0.), data)
    assert (per_instrument, is_global) == (False, True)
    np.testing.assert_allclose(computed, expected, rtol=1e-12)


def test_the_fit_of_a_global_model_without_a_gp_has_a_likelihood(out_folder):
    params = dict(transit_parameters(INSTRUMENTS), theta0_lc=0.)
    results = fit_without_sampling(params, out_folder, fixed=('ecc_p1', 'omega_p1'), **lc_data(INSTRUMENTS))
    assert np.isfinite(results.loglike(free_vector(results, params)))


TRUE_X, SIGMA_X = 3., 0.1


def astrometry(values):
    """A stand-in for a likelihood juliet doesn't know, of a parameter no light-curve model uses."""
    return -0.5 * ((values['astro_x'] - TRUE_X) / SIGMA_X)**2


@pytest.mark.parametrize('sampler', ['dynesty', 'multinest', 'emcee'])
def test_extra_loglikelihood_reads_a_parameter_no_model_uses(sampler, out_folder):
    params = dict(transit_parameters(), astro_x=TRUE_X)
    priors = make_priors(params, fixed=('ecc_p1', 'omega_p1'))
    priors['astro_x'] = {'distribution': 'normal', 'hyperparameters': [0., 10.]}
    with_extra = fit_without_sampling(params, out_folder + 'extra/', priors=priors, sampler=sampler,
                                      extra_loglikelihood={'loglikelihood': astrometry}, **lc_data())
    without = fit_without_sampling(params, out_folder + 'without/', priors=priors, sampler=sampler, **lc_data())
    assert 'astro_x' in with_extra.paramnames
    for x in (TRUE_X, TRUE_X + 0.2, -1.):
        vector = free_vector(with_extra, dict(params, astro_x=x))
        np.testing.assert_allclose(with_extra.loglike(vector) - without.loglike(vector),
                                   astrometry({'astro_x': x}), rtol=1e-12, atol=1e-9)
