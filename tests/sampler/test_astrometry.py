"""
Fits of astrometry, alone and with radial-velocities and transits. Needs --run-sampler.

The data are simulated by tests/support/astrometry.py, which doesn't use juliet's model. The dynesty fits are seeded.
"""
import batman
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

def exact_solution(data, width, noise=0.):
    """
    The posterior of the five parameters of a star without planets, for flat priors of this width. The model is linear, so it is
    a Gaussian. Returns its mean, its covariance matrix and the log-evidence. noise is the covariance matrix of the correlated noise.
    """
    years, angle = (data['t'] - J2017_5) / 365.25, np.radians(data['scan_angle'])
    C = np.diag(data['err']**2) + noise
    whiten = np.linalg.inv(np.linalg.cholesky(C))
    design = np.array([np.sin(angle), np.cos(angle), years * np.sin(angle), years * np.cos(angle), data['parallax_factor']]) @ whiten.T
    abscissa = whiten @ data['abscissa']
    covariance = np.linalg.inv(design @ design.T)
    mean = covariance @ design @ abscissa
    best = -0.5 * (np.sum((abscissa - mean @ design)**2) + np.linalg.slogdet(2. * np.pi * C)[1])
    return mean, covariance, best + 0.5 * np.linalg.slogdet(2. * np.pi * covariance)[1] - len(mean) * np.log(width)


@pytest.mark.parametrize('sampler,module,gp', [
    ('dynesty', 'dynesty', False),
    ('dynesty', 'dynesty', True),
    ('dynamic_dynesty', 'dynesty', False),
    ('ultranest', 'ultranest', False),
    ('emcee', 'emcee', False),
    pytest.param('multinest', 'pymultinest', False, marks=pytest.mark.requires_multinest),
])
def test_five_parameters(sampler, module, gp, out_folder):
    """Every sampler finds the exact posterior and evidence, from the data of the astrometry only. Also with correlated noise."""
    pytest.importorskip(module)
    truth = dict({name: PARAMETERS[name] for name in FIVE}, sigma_w_Gaia=0.)
    data, noise, fixed = simulate(truth), 0., {'sigma_w_Gaia': 0.}
    if gp:
        # (The Matern kernel, with a standard deviation of twice the errors and a length-scale of 30 days.)
        fixed.update(GP_sigma_Gaia=0.06, GP_malpha0_Gaia=1. / 30.**2)
        r = np.sqrt(3.) * np.abs(data['t'][:, None] - data['t'][None, :]) / 30.
        noise = 0.06**2 * (1. + r) * np.exp(-r)
        data['abscissa'] = data['abscissa'] + np.random.RandomState(5).multivariate_normal(np.zeros(len(r)), noise)
    mean, covariance, lnZ = exact_solution(data, 0.4, noise)
    priors = {name: ('uniform', [truth[name] - 0.2, truth[name] + 0.2]) for name in FIVE}
    priors.update({name: ('fixed', value) for name, value in fixed.items()})
    dataset = juliet.load(priors=generate_priors(priors), starting_point=truth,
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
# Omega_p1 and Omega_p1 + 180 degrees are the same orbit for the astrometry (with omega_p1 also turned), so its prior has 180 degrees.
# They are not from 0 to 180, because the node is at 170: the part of the posterior above 180 would be a second solution close to 0,
# which was the only one found by 3 of 20 seeds.
PRIORS = {'dra_Gaia': ('uniform', [-1., 1.]), 'ddec_Gaia': ('uniform', [-1., 1.]), 'pmra': ('uniform', [-76., -75.]),
          'pmdec': ('uniform', [17., 19.]), 'plx': ('uniform', [13., 14.]), 'sigma_w_Gaia': ('loguniform', [0.001, 1.]),
          'P_p1': ('uniform', [500., 650.]), 't0_p1': ('uniform', [2457900., 2458300.]), 'ecc_p1': ('uniform', [0., 0.9]),
          'omega_p1': ('uniform', [0., 360.]), 'cosi_p1': ('uniform', [-1., 1.]), 'Omega_p1': ('uniform', [80., 260.]),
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


def radial_velocities(q, mu, jitter):
    """25 velocities of the star with the orbit on the sky given by q, with errors of 8 m/s. Returns also their semi-amplitude."""
    P, ecc, omega = q['P_p1'], q['ecc_p1'], np.radians(q['omega_p1'])
    # The semi-major axis of the star, from its size on the sky (1 AU at 1 / plx kpc is plx mas), and its velocity:
    a = q['alphastar_p1'] / q['plx'] * 149597870700.
    K = 2. * np.pi * a * np.sin(np.radians(q['inc_p1'])) / (P * 86400. * np.sqrt(1. - ecc**2))
    random = np.random.RandomState(3)
    t = np.sort(random.uniform(2458800., 2460300., 25))
    rv = mu + radvel.kepler.rv_drive(t, [P, time_of_periastron(q['t0_p1'], P, ecc, omega), ecc, omega, K])
    return t, rv + random.normal(0., np.hypot(8., jitter), len(t)), K


def test_orbit_with_radial_velocities(out_folder):
    """
    K_p1 gives the size of the orbit on the sky, and the radial-velocities tell the ascending node from the descending one, so
    Omega_p1 can be anywhere from 0 to 360 degrees.
    """
    truth = dict(TRUTH, mu_R=12., sigma_w_R=5.)
    t, rv, truth['K_p1'] = radial_velocities(PARAMETERS, truth['mu_R'], truth['sigma_w_R'])
    del truth['alphastar_p1']

    priors = dict({name: prior for name, prior in PRIORS.items() if name != 'alphastar_p1'}, Omega_p1=('uniform', [0., 360.]),
                  K_p1=('uniform', [0., 1000.]), mu_R=('uniform', [-100., 100.]), sigma_w_R=('loguniform', [0.1, 100.]))
    dataset = juliet.load(priors=generate_priors(priors), out_folder=out_folder, t_rv={'R': t}, y_rv={'R': rv},
                          yerr_rv={'R': np.full(len(t), 8.)}, extra_loglikelihood=juliet.astrometry_likelihood(**simulate()))
    results = dataset.fit(sampler='dynesty', n_live_points=100, rstate=np.random.default_rng(SEED))
    assert_recovered(results, truth, priors)
    assert np.std(results.posteriors['posterior_samples']['Omega_p1']) < 5.


def test_transits_astrometry_and_radial_velocities_of_the_same_planet(out_folder):
    """The inclination of the orbit on the sky is that of the transits (from b_p1 and rho), so inc_p1 is not a parameter."""
    b, p, rho = 0.4, 0.1, 1400.
    q = dict(PARAMETERS, P_p1=300., ecc_p1=0.2, omega_p1=60.)
    P, ecc, omega = q['P_p1'], q['ecc_p1'], np.radians(q['omega_p1'])
    # Kepler's third law, and the definition of the impact parameter:
    a = (6.6743e-11 * rho * (P * 86400.)**2 / (3. * np.pi))**(1. / 3.)
    q['inc_p1'] = np.degrees(np.arccos(b / a * (1. + ecc * np.sin(omega)) / (1. - ecc**2)))
    t_rv, rv, K = radial_velocities(q, 12., 5.)

    # Three transits, with half a day of data around each:
    t_lc = np.concatenate([q['t0_p1'] + n * P + np.linspace(-0.4, 0.4, 100) for n in (2, 3, 4)])
    transit = batman.TransitParams()
    transit.t0, transit.per, transit.rp, transit.a, transit.inc = q['t0_p1'], P, p, a, q['inc_p1']
    transit.ecc, transit.w, transit.limb_dark, transit.u = ecc, q['omega_p1'], 'quadratic', [0.4, 0.2]
    flux = batman.TransitModel(transit, t_lc).light_curve(transit) + np.random.RandomState(4).normal(0., 5e-4, len(t_lc))

    truth = {name: q[name] for name in FIVE + ['sigma_w_Gaia', 'P_p1', 't0_p1', 'ecc_p1', 'omega_p1', 'Omega_p1']}
    truth.update(K_p1=K, b_p1=b, p_p1=p, rho=rho, mu_R=12., sigma_w_R=5.)
    priors = {name: PRIORS[name] for name in FIVE + ['sigma_w_Gaia', 'omega_p1']}
    priors.update({'P_p1': ('normal', [P, 0.01]), 't0_p1': ('normal', [q['t0_p1'], 0.05]), 'ecc_p1': ('uniform', [0., 0.9]),
                   'Omega_p1': ('uniform', [0., 360.]), 'K_p1': ('uniform', [0., 1000.]), 'b_p1': ('uniform', [0., 1.]),
                   'p_p1': ('uniform', [0., 0.3]), 'rho': ('normal', [1400., 100.]), 'mu_R': ('uniform', [-100., 100.]),
                   'sigma_w_R': ('loguniform', [0.1, 100.])})
    fixed = {'u1_TESS': 0.4, 'u2_TESS': 0.2, 'mdilution_TESS': 1., 'mflux_TESS': 0., 'sigma_w_TESS': 0.}
    dataset = juliet.load(priors=generate_priors(dict(priors, **{name: ('fixed', value) for name, value in fixed.items()})),
                          out_folder=out_folder, t_lc={'TESS': t_lc}, y_lc={'TESS': flux}, yerr_lc={'TESS': np.full(len(t_lc), 5e-4)},
                          t_rv={'R': t_rv}, y_rv={'R': rv}, yerr_rv={'R': np.full(len(t_rv), 8.)}, ld_laws='quadratic',
                          extra_loglikelihood=juliet.astrometry_likelihood(**simulate(q)))
    results = dataset.fit(sampler='dynesty', n_live_points=150, rstate=np.random.default_rng(SEED))
    assert_recovered(results, truth, priors)
    # The orbit is seen almost edge-on: it is a line on the sky, in the direction of the node.
    east, north = results.astrometry.orbit(np.linspace(q['t0_p1'], q['t0_p1'] + P, 200))
    across = east * np.cos(np.radians(q['Omega_p1'])) - north * np.sin(np.radians(q['Omega_p1']))
    along = north * np.cos(np.radians(q['Omega_p1'])) + east * np.sin(np.radians(q['Omega_p1']))
    assert np.std(across) < 0.2 * np.std(along)
