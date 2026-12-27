"""
The likelihood that users give as extra_loglikelihood, as the only data of a fit.

With other data, see test_likelihood_crashes.py. What a fit does with the results of others is in test_stale_results.py.
"""
import os

import numpy as np
import pytest

import juliet
from support.build import make_priors, transit_parameters
from support.datasets import lc_data

pytestmark = pytest.mark.contract


def gaussian(parameters):
    return -0.5 * (((parameters['x'] - 3.) / 0.1)**2 + ((parameters['y'] + 1.) / 0.2)**2)


@pytest.mark.parametrize('given', [gaussian, {'loglikelihood': gaussian}], ids=['function', 'dictionary'])
def test_a_fit_of_only_a_function(given, out_folder):
    """The whole path: a fit with dynesty, its files, and reading them again."""
    priors = juliet.utils.generate_priors(['x', 'y'], ['uniform', 'normal'], [[0., 10.], [0., 5.]])
    results = juliet.load(priors=priors, extra_loglikelihood=given, out_folder=out_folder).fit(
        sampler='dynesty', n_live_points=100, rstate=np.random.default_rng(1))
    samples = results.posteriors['posterior_samples']
    assert np.mean(samples['x']) == pytest.approx(3., abs=0.05) and np.std(samples['x']) == pytest.approx(0.1, rel=0.3)
    assert np.mean(samples['y']) == pytest.approx(-1., abs=0.1) and np.std(samples['y']) == pytest.approx(0.2, rel=0.3)
    assert sorted(os.listdir(out_folder)) == ['_dynesty_NS_posteriors.pkl', 'posteriors.dat', 'priors.dat']

    again = juliet.load(input_folder=out_folder, extra_loglikelihood=given).fit(sampler='dynesty', n_live_points=100)
    np.testing.assert_array_equal(again.posteriors['posterior_samples']['x'], samples['x'])
    # The likelihood is not in the folder:
    with pytest.raises(Exception, match='give it again: it is not saved there'):
        juliet.load(input_folder=out_folder)


def test_the_order_of_the_periods_is_checked_without_other_data():
    priors = {'P_p{}'.format(planet): {'distribution': 'normal', 'hyperparameters': [period, 1.]}
              for planet, period in ((1, 575.), (2, 300.))}
    with pytest.raises(Exception, match='periods in the priors are not ordered in chronological order'):
        juliet.load(priors=priors, extra_loglikelihood=gaussian)


@pytest.mark.parametrize('given', [3., {}, {'likelihood': gaussian}, {'loglikelihood': 3.}],
                         ids=['number', 'empty dictionary', 'another key', 'dictionary with a number'])
def test_an_extra_likelihood_that_is_not_a_function(given):
    with pytest.raises(ValueError, match='extra_loglikelihood has to be a function'):
        juliet.load(priors=make_priors(transit_parameters()), extra_loglikelihood=given, **lc_data())
