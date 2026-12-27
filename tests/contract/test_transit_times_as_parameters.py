"""
Fits with the transit times of a planet as parameters (``T_pN_instrument_n``), which have no priors for its P and t0.

Everything else that needs the P and t0 of that planet (the radial-velocities, and the photometric instruments without
transit times of it) has to use the ones of the straight line through the transit times. Up to 2.2.11, these fits
raised a KeyError. The reference here is the same fit with that P and t0, and the TTVs as perturbations
(``dt_pN_instrument_n``), which is the same model with other parameters.
"""
import numpy as np
import pytest

from contract.helpers import fit_without_sampling, free_vector
from support.build import rv_parameters, transit_parameters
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
