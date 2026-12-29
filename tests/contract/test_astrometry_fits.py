"""
juliet.load and juliet.fit with astrometry, alone and with transits and radial-velocities.

The model and its likelihood are in tests/unit/test_astrometry.py. What a fit does with the results of others and with several
processes is in test_stale_results.py and test_pickling.py, and fits with every sampler in tests/sampler.
"""
import os
import warnings

import numpy as np
import pytest

import juliet
from contract.helpers import fit_without_sampling, free_vector
from support.astrometry import PARAMETERS, simulate
from support.build import make_priors, rv_parameters, transit_parameters
from support.datasets import lc_data, rv_data
from support.kernels import _celerite_matern

pytestmark = pytest.mark.contract

# The planet of the astrometry as the second one, with its semi-amplitude and without alphastar:
OUTER = {name.replace('p1', 'p2'): value for name, value in PARAMETERS.items() if name != 'alphastar_p1'}
OUTER['K_p2'] = 300.
# The parameters of the star, and those that give an orbit on the sky to a planet with transits:
STAR = {name: PARAMETERS[name] for name in ('dra_Gaia', 'ddec_Gaia', 'pmra', 'pmdec', 'plx', 'sigma_w_Gaia')}
SAME = dict(STAR, Omega_p1=170.)
CASES = {
    'alone': (PARAMETERS, {}),
    'acceleration': (dict(PARAMETERS, accelra=0.1, acceldec=-0.2), {}),
    'GP': (dict(PARAMETERS, GP_sigma_Gaia=0.05, GP_rho_Gaia=30.), {}),
    'rv': (dict(rv_parameters(('R',)), **OUTER), rv_data(('R',))),
    # A GP for each dataset, with a parameter in common:
    'rv, GPs': (dict(rv_parameters(('R',)), GP_sigma_Gaia=0.05, GP_sigma_R=3., GP_rho_R_Gaia=30., **OUTER),
                dict(rv_data(('R',)), GP_regressors_rv=rv_data(('R',))['t_rv'])),
    'transits': (dict(transit_parameters(), **OUTER), lc_data()),
    'all': (dict(rv_parameters(('R',)), **dict(transit_parameters(), **OUTER)), dict(lc_data(), **rv_data(('R',)))),
    # The transits, the radial-velocities and the astrometry of the same planet:
    'same planet': (dict(transit_parameters(), alphastar_p1=0.26, **SAME), lc_data()),
    'same planet, all': (dict(rv_parameters(('R',)), **dict(transit_parameters(), **SAME)), dict(lc_data(), **rv_data(('R',)))),
    # With transit-timing variations (and with its transit times instead there is an error: see tests/unit/test_astrometry.py):
    'same planet, TTVs': (dict(transit_parameters(), alphastar_p1=0.26, dt_p1_A_0=0.002, dt_p1_A_1=-0.003, dt_p1_A_2=0.001, **SAME),
                          lc_data()),
}


@pytest.fixture
def likelihood():
    return juliet.astrometry_likelihood(**simulate())


@pytest.mark.parametrize('sampler', ['dynesty', 'multinest', 'emcee'])
@pytest.mark.parametrize('case', CASES)
def test_likelihood_of_the_fit(case, sampler, likelihood, out_folder):
    """It is the one of the other data plus the one of the astrometry."""
    params, data = CASES[case]
    results = fit_without_sampling(params, out_folder + 'with/', sampler=sampler, extra_loglikelihood=likelihood, **data)
    vector, expected = free_vector(results, params), likelihood(params)
    if data:
        without = fit_without_sampling(params, out_folder + 'without/', sampler=sampler, **data)
        assert without.astrometry is None
        expected += without.loglike(vector)
    assert results.loglike(vector) == pytest.approx(expected, rel=1e-12)


def test_results(likelihood, out_folder):
    fixed = ('ecc_p1', 'omega_p1', 'plx')
    results = fit_without_sampling(PARAMETERS, out_folder, fixed=fixed, extra_loglikelihood=likelihood)
    samples = results.posteriors['posterior_samples']
    # The model of the posterior samples, with the fixed parameters taken from the priors:
    values = dict(PARAMETERS, **{name: samples[name] for name in PARAMETERS if name not in fixed})
    np.testing.assert_array_equal(results.astrometry.evaluate('Gaia'), likelihood.evaluate('Gaia', values))
    t = np.linspace(2457000., 2459000., 100)
    np.testing.assert_array_equal(results.astrometry.orbit(t), likelihood.orbit(t, parameter_values=values))
    # Values can be given, also for the fixed parameters:
    values.update(plx=20., ecc_p1=0.1)
    np.testing.assert_array_equal(results.astrometry.evaluate('Gaia', values), likelihood.evaluate('Gaia', values))
    # It's a copy, so the object given to load can be used again:
    assert results.data.extra_loglikelihood['loglikelihood'].posteriors is None
    # The files:
    assert sorted(os.listdir(out_folder)) == ['_dynesty_NS_posteriors.pkl', 'posteriors.dat', 'priors.dat']
    with open(out_folder + 'posteriors.dat') as f:
        assert sorted(line.split()[0] for line in f.readlines()[1:]) == sorted(set(PARAMETERS) - set(fixed))


@pytest.mark.parametrize('pl,pu', [(0., 1.), (0.05, 0.5)])
def test_a_planet_with_transits_and_an_orbit_on_the_sky(pl, pu, likelihood, out_folder):
    """The inclination of the astrometry is the one of the transit model, also with r1 and r2 and with other limits for p."""
    params = dict(transit_parameters(), alphastar_p1=0.26, **SAME)
    params['a_p1'] = 1.5
    del params['b_p1'], params['p_p1']
    params.update(r1_p1=0.7, r2_p1=0.2)
    limits = dict(pl=pl, pu=pu)
    results = fit_without_sampling(params, out_folder + 'with/', extra_loglikelihood=likelihood, fit_kwargs=limits, **lc_data())
    without = fit_without_sampling(params, out_folder + 'without/', fit_kwargs=limits, **lc_data())
    b = juliet.orbits.bp_from_r1r2(0.7, 0.2, pl, pu)[0]
    sky = {name: value for name, value in params.items() if name not in ('r1_p1', 'r2_p1', 'a_p1')}
    expected = without.loglike(free_vector(without, params)) + likelihood(dict(sky, cosi_p1=b / 1.5))
    assert results.loglike(free_vector(results, params)) == pytest.approx(expected, rel=1e-12)
    # The orbit is far from edge-on, so the inclination matters:
    assert abs(likelihood(dict(sky, cosi_p1=b / 1.5)) - likelihood(dict(sky, cosi_p1=0.))) > 10.


def test_a_negative_impact_parameter_is_the_same_transit(likelihood, out_folder):
    """It is an inclination above 90 degrees: the same light curve, and another orbit on the sky."""
    params = dict(transit_parameters(), alphastar_p1=0.26, **SAME)
    params['a_p1'] = 1.5
    opposite = dict(params, b_p1=-params['b_p1'])
    without = fit_without_sampling(params, out_folder + 'without/', **lc_data())
    lightcurve = without.loglike(free_vector(without, params))
    assert without.loglike(free_vector(without, opposite)) == lightcurve
    results = fit_without_sampling(params, out_folder + 'with/', extra_loglikelihood=likelihood, **lc_data())
    for values in (params, opposite):
        assert results.loglike(free_vector(results, values)) == pytest.approx(lightcurve + likelihood(values), rel=1e-12)
    assert abs(likelihood(params) - likelihood(opposite)) > 1.


def test_ecclim(likelihood, out_folder):
    for ecclim, finite in ((0.36, True), (0.34, False)):  # the eccentricity is 0.35
        results = fit_without_sampling(PARAMETERS, out_folder, extra_loglikelihood=likelihood, fit_kwargs=dict(ecclim=ecclim))
        value = results.loglike(free_vector(results, PARAMETERS))
        assert value > -1000. if finite else value == -1e101


# ---------------------------------------------------------------------------------------------------- Errors from load

def with_changes(params, changes):
    params = dict(params, **changes)
    return {name: value for name, value in params.items() if value is not None}


@pytest.mark.parametrize('case,changes,message', [
    ('alone', dict(plx=None), r'INPUT ERROR: there are no priors \(or values\) for these parameters of the astrometry: plx.'),
    ('alone', dict(accelra=0.1), r'parameters of the astrometry: acceldec \(needed with accelra\).'),
    ('GP', dict(GP_rho_Gaia=None), 'the GP parameters of instrument Gaia'),
    ('all', dict(t0_p2=None), 'parameters of the astrometry: t0_p2.'),
    ('transits', dict(Omega_p1=0., cosi_p1=0., alphastar_p1=0.1), 'p1 has cosi_p1 and b_p1, and both define the inclination'),
    ('transits', dict(Omega_p1=0., a_p1=None), 'parameters of the astrometry: a_p1 or rho; alphastar_p1 or K_p1.'),
])
def test_errors_in_the_priors(case, changes, message, likelihood, out_folder):
    params, data = CASES[case]
    with pytest.raises(ValueError, match=message):
        juliet.load(priors=make_priors(with_changes(params, changes)), extra_loglikelihood=likelihood, out_folder=out_folder,
                    **data)
    assert not os.path.exists(out_folder)


def test_errors_in_the_data(likelihood):
    params, data = CASES['rv']
    data = {name: {'R': values['R'].copy()} for name, values in data.items()}

    def load(**changes):
        juliet.load(priors=make_priors(params), extra_loglikelihood=likelihood, **dict(data, **changes))

    with pytest.raises(ValueError, match='the times of the radial-velocities .* more than a century apart'):
        load(t_rv={'R': data['t_rv']['R'] - 2450000.})
    with pytest.warns(UserWarning, match='K_p2, which has to be in m/s, .* are they in km/s?'):
        load(y_rv={'R': data['y_rv']['R'] / 1000.}, yerr_rv={'R': data['yerr_rv']['R'] / 1000.})
    with pytest.raises(ValueError, match='Gaia is the name of an instrument with radial-velocities and of one with astrometry'):
        juliet.load(priors=make_priors(dict(params, mu_Gaia=0.)), extra_loglikelihood=likelihood,
                    **{name: {'Gaia': values['R']} for name, values in data.items()})


@pytest.mark.parametrize('matern_eps', [0.01, 0.1])
def test_matern_eps(matern_eps, out_folder):
    """The option of load for celerite's Matern kernel is also the one of the astrometry."""
    params, data = CASES['GP'][0], simulate()
    results = fit_without_sampling(params, out_folder, extra_loglikelihood=juliet.astrometry_likelihood(**data), matern_eps=matern_eps)
    residuals = data['abscissa'] - juliet.astrometry_likelihood(**data).evaluate(parameter_values=PARAMETERS)
    C = _celerite_matern(np.abs(data['t'][:, None] - data['t'][None, :]), 0.05, 30., matern_eps)
    C += np.diag(data['err']**2 + PARAMETERS['sigma_w_Gaia']**2)
    expected = -0.5 * (np.linalg.slogdet(2. * np.pi * C)[1] + residuals @ np.linalg.solve(C, residuals))
    assert results.loglike(free_vector(results, params)) == pytest.approx(expected, abs=1e-6)


def test_regressors_without_a_gaussian_process_give_a_warning():
    data = simulate()
    with pytest.warns(UserWarning, match='There are GP_regressors for Gaia, but no parameters of a Gaussian process'):
        juliet.load(priors=make_priors(PARAMETERS),
                    extra_loglikelihood=juliet.astrometry_likelihood(**data, GP_regressors=data['scan_angle']))


def test_a_node_without_astrometry_gives_a_warning():
    """Omega_p1 and omega_p1 only differ in the case of a letter."""
    params, data = CASES['rv']
    params = {name: value for name, value in params.items() if name in rv_parameters(('R',))}
    with pytest.warns(UserWarning, match='Omega_p1 is in the priors, but there is no astrometry.* is omega_p1, in lowercase'):
        juliet.load(priors=make_priors(dict(params, Omega_p1=90.)), **data)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        juliet.load(priors=make_priors(params), **data)
        # A function of the user can have a parameter with that name:
        juliet.load(priors=make_priors(dict(params, Omega_p1=90.)), extra_loglikelihood=lambda parameters: 0., **data)


def test_a_planet_that_is_not_in_the_radial_velocities_gives_a_warning(likelihood):
    params, data = CASES['rv']
    with pytest.warns(UserWarning, match='there is no K_p2 in the priors, so the model of the radial-velocities does not have'):
        juliet.load(priors=make_priors(with_changes(params, dict(K_p2=None, alphastar_p2=0.2))), extra_loglikelihood=likelihood,
                    **data)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        juliet.load(priors=make_priors(params), extra_loglikelihood=likelihood, **data)
