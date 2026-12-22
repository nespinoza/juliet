"""
Spellings of distribution names in a prior dictionary.

Prior files have always accepted any capitalisation (readpriors lowercases the name), and the docs write 'Normal',
'Uniform' and 'Fixed'. Before 2.2.11, dictionaries were kept as given and compared in different ways, so 'LogUniform',
'Jeffreys' and 'Fixed' failed. load now lowercases the names, in its own copy of the dictionary.
"""
import numpy as np
import pytest
from scipy import stats

import juliet
from contract.helpers import fit_without_sampling, free_vector
from support.build import transit_parameters
from support.datasets import lc_data

pytestmark = pytest.mark.contract

PARAMS = transit_parameters()
# name: (hyperparameters, scipy's version)
DISTRIBUTIONS = {
    'uniform': ([0., 1.], stats.uniform(0., 1.)),
    'normal': ([0.1, 0.01], stats.norm(0.1, 0.01)),
    'truncatednormal': ([0.1, 0.01, 0., 1.], stats.truncnorm(-10., 90., loc=0.1, scale=0.01)),
    'loguniform': ([0.01, 1.], stats.loguniform(0.01, 1.)),
    'jeffreys': ([0.01, 1.], stats.loguniform(0.01, 1.)),
    'beta': ([2., 3.], stats.beta(2., 3.)),
}
CAMEL = {'truncatednormal': 'TruncatedNormal', 'loguniform': 'LogUniform', 'modjeffreys': 'ModJeffreys'}

def spellings(name):
    return sorted({name, name.capitalize(), name.upper(), CAMEL.get(name, name)})


def cases():
    out = []
    for name in DISTRIBUTIONS:
        for spelling in spellings(name):
            out.append(pytest.param(name, spelling, id=spelling))
    return out


def fit_with(distribution, hyperparameters, out_folder, sampler):
    priors = {name: {'distribution': 'fixed', 'hyperparameters': value} for name, value in PARAMS.items()}
    priors['mflux_A'] = {'distribution': 'normal', 'hyperparameters': [0., 0.1]}
    priors['p_p1'] = {'distribution': distribution, 'hyperparameters': hyperparameters}
    return fit_without_sampling(PARAMS, out_folder, priors=priors, sampler=sampler, **lc_data())


@pytest.mark.parametrize('name,spelling', cases())
def test_nested_samplers_accept_the_spelling(name, spelling, out_folder):
    hyperparameters, distribution = DISTRIBUTIONS[name]
    results = fit_with(spelling, hyperparameters, out_folder, 'dynesty')
    assert results.paramnames == ['p_p1', 'mflux_A']
    assert results.prior_transform_r(np.array([0.3, 0.5]))[0] == pytest.approx(distribution.ppf(0.3), rel=1e-12)
    assert np.isfinite(results.loglike(free_vector(results, PARAMS)))


@pytest.mark.parametrize('name,spelling', cases())
def test_mcmc_samplers_accept_the_spelling(name, spelling, out_folder):
    hyperparameters, distribution = DISTRIBUTIONS[name]
    results = fit_with(spelling, hyperparameters, out_folder, 'emcee')
    expected = distribution.logpdf(PARAMS['p_p1']) + stats.norm(0., 0.1).logpdf(PARAMS['mflux_A'])
    assert results.logprior(free_vector(results, PARAMS)) == pytest.approx(expected, rel=1e-12)


def test_lowercase_fixed_is_left_out_of_the_fit(out_folder):
    results = fit_with('fixed', 0.1, out_folder, 'dynesty')
    assert results.paramnames == ['mflux_A']
    assert results.data.nparams == 1


@pytest.mark.parametrize('spelling', ['Fixed', 'FIXED'])
def test_capitalised_fixed_is_left_out_of_the_fit(spelling, out_folder):
    results = fit_with(spelling, 0.1, out_folder, 'dynesty')
    assert results.paramnames == ['mflux_A']


@pytest.mark.parametrize('spelling', ['fixed', 'Fixed', 'FIXED', 'Normal', 'LogUniform', 'JEFFREYS', 'TruncatedNormal'])
def test_prior_files_accept_any_spelling(spelling, tmp_path):
    values = {'fixed': '0.1', 'normal': '0.1,0.01', 'loguniform': '0.01,1.', 'jeffreys': '0.01,1.',
              'truncatednormal': '0.1,0.01,0.,1.'}
    path = tmp_path / 'priors.dat'
    path.write_text('p_p1 {} {}\n'.format(spelling, values[spelling.lower()]))
    priors = juliet.utils.readpriors(str(path))[0]
    assert priors['p_p1']['distribution'] == spelling.lower()


def test_the_dictionary_of_the_user_keeps_its_spelling(out_folder):
    priors = {name: {'distribution': 'Fixed', 'hyperparameters': value} for name, value in PARAMS.items()}
    dataset = juliet.load(priors=priors, out_folder=out_folder, **lc_data())
    assert {prior['distribution'] for prior in priors.values()} == {'Fixed'}
    assert {prior['distribution'] for prior in dataset.priors.values()} == {'fixed'}


@pytest.mark.parametrize('distribution,hyperparameters', [
    ('Fixed', lambda P: P), ('normal', lambda P: [P, 0.1]), ('TruncatedNormal', lambda P: [P, 0.1, 0.5, 10.])])
def test_periods_out_of_order_are_refused(distribution, hyperparameters):
    """(In juliet < 2.2.11, not with truncated normals: the check looked for 'truncated normal'.)"""
    def load(P1, P2):
        params = transit_parameters(planets=(1, 2))
        priors = {name: {'distribution': 'fixed', 'hyperparameters': value} for name, value in params.items()}
        for name, P in (('P_p1', P1), ('P_p2', P2)):
            priors[name] = {'distribution': distribution, 'hyperparameters': hyperparameters(P)}
        return juliet.load(priors=priors, **lc_data())
    load(1.7, 4.)
    with pytest.raises(Exception, match='chronological order'):
        load(4., 1.7)
