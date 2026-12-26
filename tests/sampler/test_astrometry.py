"""
Fits of astrometry, alone and with radial-velocities. Needs --run-sampler.

The data are simulated by tests/support/astrometry.py, which doesn't use juliet's model. The dynesty fits are seeded.
"""
import numpy as np
import pytest
import radvel

import juliet
from sampler.recovery import MAX_SIGMA
from sampler.test_analytic import SEED, SETTINGS, analytic
from support.astrometry import J2017_5, PARAMETERS, simulate, time_of_periastron

pytestmark = pytest.mark.sampler

FIVE = ['dra_Gaia', 'ddec_Gaia', 'pmra', 'pmdec', 'plx']


def generate_priors(priors):
    """Priors from {name: (distribution, hyperparameters)}"""
    return juliet.utils.generate_priors(list(priors), [prior[0] for prior in priors.values()], [prior[1] for prior in priors.values()])


# ------------------------------------------------------------------------------ Without planets: the posterior is known

def exact_solution(data, width):
    """
    The posterior of the five parameters of a star without planets, for flat priors of this width. The model is linear, so it is
    a Gaussian. Returns its mean, its covariance matrix and the log-evidence.
    """
    years, angle = (data['t'] - J2017_5) / 365.25, np.radians(data['scan_angle'])
    design = np.array([np.sin(angle), np.cos(angle), years * np.sin(angle), years * np.cos(angle), data['parallax_factor']]) / data['err']
    covariance = np.linalg.inv(design @ design.T)
    mean = covariance @ design @ (data['abscissa'] / data['err'])
    residuals = data['abscissa'] / data['err'] - mean @ design
    best = -0.5 * np.sum(residuals**2 + np.log(2. * np.pi * data['err']**2))
    return mean, covariance, best + 0.5 * np.linalg.slogdet(2. * np.pi * covariance)[1] - len(mean) * np.log(width)


@pytest.mark.parametrize('sampler,module', [
    ('dynesty', 'dynesty'),
    ('dynamic_dynesty', 'dynesty'),
    ('ultranest', 'ultranest'),
    ('emcee', 'emcee'),
    pytest.param('multinest', 'pymultinest', marks=pytest.mark.requires_multinest),
])
def test_five_parameters(sampler, module, out_folder):
    """Every sampler finds the exact posterior and evidence, from the data of the astrometry only."""
    pytest.importorskip(module)
    truth = dict({name: PARAMETERS[name] for name in FIVE}, sigma_w_Gaia=0.)
    data = simulate(truth)
    mean, covariance, lnZ = exact_solution(data, 0.2)
    priors = {name: ('uniform', [truth[name] - 0.1, truth[name] + 0.1]) for name in FIVE}
    dataset = juliet.load(priors=generate_priors(dict(priors, sigma_w_Gaia=('fixed', 0.))), starting_point=truth,
                          # (A short path for MultiNest: see test_recovery.py.)
                          out_folder='fit/' if sampler == 'multinest' else out_folder,
                          extra_loglikelihood=juliet.astrometry_likelihood(**data))
    seed = {'rstate': np.random.default_rng(SEED)} if 'dynesty' in sampler else {}
    results = dataset.fit(sampler=sampler, **SETTINGS[sampler], **seed).posteriors

    samples = np.array([results['posterior_samples'][name] for name in FIVE])
    tolerances, sd = analytic.TOLERANCES, np.sqrt(np.diag(covariance))
    assert np.all(np.abs(samples.mean(axis=1) - mean) / sd < tolerances['mean_sigma'])
    assert np.all(np.abs(samples.std(axis=1) / sd - 1.) < tolerances['sd_ratio'][1] - 1.)
    assert np.all(np.abs(np.corrcoef(samples) - covariance / np.outer(sd, sd)) < tolerances['correlation'])
    if 'lnZ' in results:
        assert abs(results['lnZ'] - lnZ) < tolerances['lnZ_errors'] * results['lnZerr'] + tolerances['lnZ_floor']


# ------------------------------------------------------------------------------------------------------- With a planet

TRUTH = {name: value for name, value in PARAMETERS.items() if name != 'inc_p1'}
TRUTH['cosi_p1'] = np.cos(np.radians(PARAMETERS['inc_p1']))
PRIORS = {'dra_Gaia': ('uniform', [-1., 1.]), 'ddec_Gaia': ('uniform', [-1., 1.]), 'pmra': ('uniform', [-76., -75.]),
          'pmdec': ('uniform', [17., 19.]), 'plx': ('uniform', [13., 14.]), 'sigma_w_Gaia': ('loguniform', [0.001, 1.]),
          'P_p1': ('uniform', [500., 650.]), 't0_p1': ('uniform', [2457900., 2458300.]), 'ecc_p1': ('uniform', [0., 0.9]),
          'omega_p1': ('uniform', [0., 360.]), 'cosi_p1': ('uniform', [-1., 1.]), 'node_p1': ('uniform', [0., 180.]),
          'alphastar_p1': ('loguniform', [0.01, 1.])}


def assert_recovered(results, truth, names):
    samples = results.posteriors['posterior_samples']
    sigmas = {name: abs(np.median(samples[name]) - truth[name]) / np.std(samples[name]) for name in names}
    assert all(value < MAX_SIGMA for value in sigmas.values()), sigmas


def test_orbit_with_astrometry_alone(out_folder):
    data = simulate()
    dataset = juliet.load(priors=generate_priors(PRIORS), out_folder=out_folder, extra_loglikelihood=juliet.astrometry_likelihood(**data))
    results = dataset.fit(sampler='dynesty', n_live_points=100, rstate=np.random.default_rng(SEED))
    assert_recovered(results, TRUTH, PRIORS)
    # The size of the orbit is known to a few percent, and the model describes the data:
    samples = results.posteriors['posterior_samples']
    assert np.std(samples['alphastar_p1']) < 0.02
    residuals = data['abscissa'] - results.astrometry.evaluate('Gaia')
    assert np.std(residuals) < 1.2 * np.hypot(data['err'][0], TRUTH['sigma_w_Gaia'])


def test_orbit_with_radial_velocities(out_folder):
    """
    K_p1 gives the size of the orbit on the sky, and the radial-velocities tell the ascending node from the descending one, so
    node_p1 can be anywhere from 0 to 360 degrees.
    """
    truth = dict(TRUTH, mu_R=12., sigma_w_R=5.)
    P, ecc, omega = truth['P_p1'], truth['ecc_p1'], np.radians(truth['omega_p1'])
    # The semi-major axis of the star, from its size on the sky (1 AU at 1 / plx kpc is plx mas), and its velocity:
    a = truth.pop('alphastar_p1') / truth['plx'] * 149597870700.
    truth['K_p1'] = 2. * np.pi * a * np.sin(np.radians(PARAMETERS['inc_p1'])) / (P * 86400. * np.sqrt(1. - ecc**2))
    random = np.random.RandomState(3)
    t = np.sort(random.uniform(2458800., 2460300., 25))
    rv = truth['mu_R'] + radvel.kepler.rv_drive(t, [P, time_of_periastron(truth['t0_p1'], P, ecc, omega), ecc, omega, truth['K_p1']])
    rv += random.normal(0., np.hypot(8., truth['sigma_w_R']), len(t))

    priors = dict({name: prior for name, prior in PRIORS.items() if name != 'alphastar_p1'}, node_p1=('uniform', [0., 360.]),
                  K_p1=('uniform', [0., 1000.]), mu_R=('uniform', [-100., 100.]), sigma_w_R=('loguniform', [0.1, 100.]))
    dataset = juliet.load(priors=generate_priors(priors), out_folder=out_folder, t_rv={'R': t}, y_rv={'R': rv},
                          yerr_rv={'R': np.full(len(t), 8.)}, extra_loglikelihood=juliet.astrometry_likelihood(**simulate()))
    results = dataset.fit(sampler='dynesty', n_live_points=100, rstate=np.random.default_rng(SEED))
    assert_recovered(results, truth, priors)
    assert np.std(results.posteriors['posterior_samples']['node_p1']) < 5.
