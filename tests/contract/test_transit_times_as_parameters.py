"""
Fits with the transit times of a planet as parameters (``T_pN_instrument_n``), which have no priors for its P and t0.

Everything else that needs the P and t0 of that planet (the radial-velocities, and the photometric instruments without
transit times of it) has to use the ones of the straight line through the transit times. Up to 2.2.11, these fits
raised a KeyError. The reference here is the same fit with that P and t0, and the TTVs as perturbations
(``dt_pN_instrument_n``), which is the same model with other parameters.
"""
import glob
import pickle

import juliet
import numpy as np
import pytest


from contract.helpers import fit_without_sampling, free_vector
from support.build import make_priors, rv_parameters, transit_parameters
from support.datasets import lc_data, rv_data

pytestmark = pytest.mark.contract

NUMBERS, SHIFTS = np.array([0, 1, 2]), np.array([0.002, -0.004, 0.003])


def parameters(planets=(1,), instruments=('A',), rvs=True):
    """The same fit twice: with the transit times of planet 1 in instrument A, and with perturbations."""
    common = transit_parameters(instruments, planets)
    if rvs:
        common.update({name: value for name, value in rv_parameters(('R',), planets).items() if name not in common})
    times = common['t0_p1'] + NUMBERS * common['P_p1'] + SHIFTS
    P, t0 = np.polyfit(NUMBERS, times - common['t0_p1'], 1)
    t0 += common['t0_p1']
    as_dts = dict(common, P_p1=P, t0_p1=t0, **{'dt_p1_A_%d' % n: T - (t0 + n * P) for n, T in zip(NUMBERS, times)})
    as_times = dict({name: value for name, value in common.items() if name not in ('P_p1', 't0_p1')},
                    **{'T_p1_A_%d' % n: T for n, T in zip(NUMBERS, times)})
    return as_times, as_dts


def data(instruments=('A',), rvs=True):
    return dict(lc_data(instruments), **(rv_data(('R',)) if rvs else {}))


CASES = {'radial-velocities': {}, 'another instrument': dict(instruments=('A', 'B'), rvs=False),
         'both': dict(instruments=('A', 'B')), 'two planets': dict(planets=(1, 2))}


@pytest.mark.parametrize('case', CASES)
def test_same_likelihood_as_with_perturbations(case, out_folder):
    kwargs = CASES[case]
    inputs = data(**{name: value for name, value in kwargs.items() if name != 'planets'})
    as_times, as_dts = parameters(**kwargs)
    with_times = fit_without_sampling(as_times, out_folder + 'times/', **inputs)
    with_dts = fit_without_sampling(as_dts, out_folder + 'dts/', **inputs)
    value = with_times.loglike(free_vector(with_times, as_times))
    assert value > -1e100
    np.testing.assert_allclose(value, with_dts.loglike(free_vector(with_dts, as_dts)), rtol=1e-7)


def test_the_radial_velocities_follow_the_transit_times(out_folder):
    """Moving all the transits moves the orbit of the star, so the likelihood of the radial-velocities changes too."""
    as_times, _ = parameters()
    results = fit_without_sampling(as_times, out_folder, **data())
    results.loglike(free_vector(results, as_times))
    before = np.copy(results.rv.model['Keplerian'])
    moved = {name: value + 0.4 if name.startswith('T_p1') else value for name, value in as_times.items()}
    results.loglike(free_vector(results, moved))
    assert np.max(np.abs(results.rv.model['Keplerian'] - before)) > 1.


def test_the_values_of_the_parameters_are_left_alone(out_folder):
    """current_values, which extra_loglikelihood also receives, has the parameters of the fit and nothing else."""
    as_times, _ = parameters()
    results = fit_without_sampling(as_times, out_folder, **data())
    results.loglike(free_vector(results, as_times))
    assert set(results.current_values) == set(as_times)


# The transit times of a fit, for each of the cases of the P and t0 in its posteriors. In all but the first one, juliet < 2.3.0
# left out some of the times:
TIMES = {'one instrument': (['A_0', 'A_1', 'A_2'], []), 'a transit in two instruments': (['A_0', 'A_1', 'A_2', 'B_2', 'B_3'], []),
         'a fixed time': (['A_0', 'A_1', 'A_2'], ['A_1']), 'all fixed': (['A_0', 'A_1', 'A_2'], ['A_0', 'A_1', 'A_2'])}


def ephemeris_inputs(case):
    names, fixed = TIMES[case]
    instruments = ('A', 'B') if 'B_2' in names else ('A',)
    common = transit_parameters(instruments, (1,))
    t0, P = common.pop('t0_p1'), common.pop('P_p1')
    shifts = np.array([0.002, -0.004, 0.003, -0.006, 0.005])
    times = {'T_p1_' + name: t0 + int(name[-1]) * P + shift for name, shift in zip(names, shifts)}
    return dict(common, **times), ['T_p1_' + name for name in fixed], list(times), instruments


def expected_ephemeris(params, names, samples):
    numbers = np.array([int(name[-1]) for name in names])
    times = np.array([samples[name] if name in samples else np.full(len(samples['unnamed']), params[name]) for name in names])
    start = times.min()
    P, t0 = np.polyfit(numbers, times - start, 1)
    return P, t0 + start


@pytest.mark.parametrize('case', TIMES)
def test_ephemeris_in_the_posteriors(case, out_folder):
    """The P and t0 of the posteriors are those of the line through all the transit times, as in the likelihood."""
    params, fixed, names, instruments = ephemeris_inputs(case)
    results = fit_without_sampling(params, out_folder, fixed=fixed, **data(instruments, rvs=False))
    samples = results.posteriors['posterior_samples']
    P, t0 = expected_ephemeris(params, names, samples)
    np.testing.assert_allclose(samples['P_p1'], P, rtol=0, atol=1e-7)
    np.testing.assert_allclose(samples['t0_p1'], t0, rtol=0, atol=1e-7)
    # And the likelihood gives the same to the models:
    vector = samples['unnamed'][3]
    results.loglike(vector)
    likelihood = results.lc._add_ephemerides(results.current_values)
    np.testing.assert_allclose([samples['P_p1'][3], samples['t0_p1'][3]], [likelihood['P_p1'], likelihood['t0_p1']], rtol=0, atol=1e-7)


@pytest.mark.parametrize('case', TIMES)
def test_evaluated_model_is_the_one_of_the_likelihood(case, out_folder):
    """An evaluated model uses the P and t0 of the posteriors. At the data, it is the model of the likelihood."""
    params, fixed, names, instruments = ephemeris_inputs(case)
    results = fit_without_sampling(params, out_folder, fixed=fixed, **data(instruments, rvs=False))
    samples = {name: value for name, value in results.posteriors['posterior_samples'].items() if name not in ('unnamed', 'loglike')}
    one = dict(params, **{name: value[3] for name, value in samples.items()})
    results.loglike(free_vector(results, one))
    for instrument in instruments:
        model = np.copy(results.lc.model[instrument]['deterministic'])
        np.testing.assert_allclose(results.lc.evaluate(instrument, parameter_values=one), model, rtol=0, atol=1e-9)


@pytest.mark.parametrize('case', TIMES)
def test_ephemeris_written_by_a_fit(case, out_folder):
    """The same in the files that a (very short) fit writes."""
    params, fixed, names, instruments = ephemeris_inputs(case)
    # (Only the times are free, with priors of 0.01 days, unless all of them are fixed.)
    priors = make_priors(params, [name for name in params if name not in names or name in fixed])
    for name in set(names) - set(fixed):
        priors[name] = {'distribution': 'normal', 'hyperparameters': [params[name], 0.01]}
    if len(fixed) == len(names):
        priors['sigma_w_A'] = {'distribution': 'loguniform', 'hyperparameters': [1., 1000.]}
    free = {name: params[name] for name in priors if priors[name]['distribution'] != 'fixed'}
    dataset = juliet.load(priors=priors, starting_point=free, out_folder=out_folder, **data(instruments, rvs=False))
    dataset.fit(sampler='dynesty', n_live_points=30, maxiter=100, rstate=np.random.default_rng(3))
    results_file, = glob.glob(out_folder + '*posteriors.pkl')
    with open(results_file, 'rb') as fin:
        samples = pickle.load(fin)['posterior_samples']
    P, t0 = expected_ephemeris(params, names, samples)
    np.testing.assert_allclose(samples['P_p1'], P, rtol=0, atol=1e-7)
    np.testing.assert_allclose(samples['t0_p1'], t0, rtol=0, atol=1e-7)
    with open(out_folder + 'posteriors.dat') as fin:
        medians = {line.split()[0]: float(line.split()[1]) for line in fin if not line.startswith('#')}
    np.testing.assert_allclose([medians['P_p1'], medians['t0_p1']], [np.median(P), np.median(t0)], rtol=0, atol=1e-7)


def test_results_of_earlier_versions_are_corrected(out_folder):
    """juliet < 2.3.0 saved the P and t0 without the fixed times. Reading those results gives the right ones."""
    params, fixed, names, _ = ephemeris_inputs('a fixed time')
    results = fit_without_sampling(params, out_folder, fixed=fixed, **data(rvs=False))
    right = {name: np.copy(results.posteriors['posterior_samples'][name]) for name in ('P_p1', 't0_p1')}
    results_file = out_folder + '_dynesty_NS_posteriors.pkl'
    with open(results_file, 'rb') as fin:
        saved = pickle.load(fin)
    saved['posterior_samples'].update({name: value + 0.01 for name, value in right.items()})
    with open(results_file, 'wb') as fout:
        pickle.dump(saved, fout)
    samples = results.data.fit(sampler='dynesty').posteriors['posterior_samples']
    for name in right:
        np.testing.assert_array_equal(samples[name], right[name])
