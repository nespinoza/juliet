"""
Generates the synthetic datasets of section 5.2 (and A1, the sampler check of validation/analytic.py) of docs/dev/refactoring/fable_claude_refactoring.md,
and the eccentric one of docs/dev/refactoring/orbit_engine.md.

    python validation/make_synthetic_data.py

Each dataset goes to validation/data/synthetic/<name>/: the data in juliet's text format and truth.json with the
values used. Noise comes from np.random.RandomState with a fixed seed, whose stream numpy guarantees never to change.

The noise-free models are written here from batman, closed forms and the formulas juliet uses,
without calling juliet, so that a later change in juliet's conventions shows up as a disagreement.
tests/scientific/test_datasets.py checks that juliet, today, gives the same noise-free model at the true values.
"""
import json
import sys
from pathlib import Path

import batman
import numpy as np

OUT = Path(__file__).parent / 'data' / 'synthetic'
SPEED_OF_LIGHT = 299792458.      # m/s
SOLAR_RADIUS = 6.957e8           # m, the IAU nominal value astropy uses
AU = 1.495978707e11              # m


# ---------------------------------------------------------------- Models
def batman_parameters(P, t0, a, b, p, q1, q2, fp=None, t_secondary=None, ecc=0., omega=90.):
    params = batman.TransitParams()
    params.per, params.t0, params.a, params.rp = P, t0, a, p
    # b is the distance to the center of the star at t0, in stellar radii:
    params.inc = np.degrees(np.arccos(b / a * (1. + ecc * np.sin(np.radians(omega))) / (1. - ecc**2)))
    params.ecc, params.w = ecc, omega
    sq1 = np.sqrt(q1)
    params.u, params.limb_dark = [2. * sq1 * q2, sq1 * (1. - 2. * q2)], 'quadratic'
    params.fp = 0. if fp is None else fp
    params.t_secondary = t0 + 0.5 * P if t_secondary is None else t_secondary
    return params


def transit(t, **planet):
    params = batman_parameters(**planet)
    return batman.TransitModel(params, t).light_curve(params)


def secondary(t, **planet):
    """batman's secondary eclipse: 1 + fp out of eclipse, 1 in eclipse."""
    params = batman_parameters(**planet)
    return batman.TransitModel(params, t, transittype='secondary').light_curve(params)


def light_travel_corrected(t, P, t0, a, b, stellar_radius):
    """Times at which the planet emitted the light seen at t (circular orbit), relative to the transit."""
    sin_i = np.sqrt(1. - (b / a)**2)
    along_sight = a * stellar_radius * SOLAR_RADIUS * sin_i
    delay = along_sight * (1. - np.cos(2. * np.pi * (t - t0) / P)) / SPEED_OF_LIGHT / 86400.
    return t - delay


def transit_eclipse_phase_curve(t, planet, phase_offset=None, stellar_radius=None):
    """
    Transit times [1 + phase curve x normalised eclipse], as juliet documents it. Without phase_offset the eclipse
    alone (its out-of-eclipse level fp removed). With stellar_radius the eclipse and phase curve see light-travel
    delayed times, and the eclipse falls where the delay puts it.
    """
    planet = dict(planet)
    t_eclipse = t
    if stellar_radius is not None:
        t_eclipse = light_travel_corrected(t, planet['P'], planet['t0'], planet['a'], planet['b'], stellar_radius)
        planet['t_secondary'] = planet['t0'] + 0.5 * planet['P']
    eclipse = secondary(t_eclipse, **planet)
    if phase_offset is None:
        return transit(t, **planet) * (eclipse - planet['fp'])
    phase = ((t_eclipse - planet['t0']) / planet['P']) % 1.
    sine = planet['fp'] * 0.5 * (np.sin(2. * np.pi * phase - 0.5 * np.pi + np.radians(phase_offset)) + 1.)
    return transit(t, **planet) * (1. + sine * (eclipse - 1.) / planet['fp'])


def keplerian_circular(t, P, t0, K):
    """Radial velocity of the star for a circular orbit with transit at t0 (omega = 90 deg)."""
    return -K * np.sin(2. * np.pi * (t - t0) / P)


def eccentric_anomaly(M, ecc):
    """Solves Kepler's equation, E - ecc sin(E) = M, by bisection: slow, but it can't fail to converge."""
    low, high = M - ecc, M + ecc
    for _ in range(80):
        middle = 0.5 * (low + high)
        late = middle - ecc * np.sin(middle) > M
        low, high = np.where(late, low, middle), np.where(late, middle, high)
    return 0.5 * (low + high)


def orbit_in_its_plane(t, P, t0, ecc, omega):
    """
    The star around the barycenter, in units of the semi-major axis of its orbit, with the x axis along the line of nodes (towards
    where the star moves away from us), and its velocity in units of K (positive when it moves away). omega is that of the star, in
    degrees, and at t0 the planet is between us and the star, whose true anomaly is then 90 - omega.
    """
    w = np.radians(omega)
    f0 = np.pi / 2. - w
    E0 = 2. * np.arctan2(np.sqrt(1. - ecc) * np.sin(f0 / 2.), np.sqrt(1. + ecc) * np.cos(f0 / 2.))
    M = 2. * np.pi * (t - t0) / P + E0 - ecc * np.sin(E0)
    E = eccentric_anomaly(M, ecc)
    x, y = np.cos(E) - ecc, np.sqrt(1. - ecc**2) * np.sin(E)
    f = np.arctan2(y, x)
    return (x * np.cos(w) - y * np.sin(w), x * np.sin(w) + y * np.cos(w)), np.cos(f + w) + ecc * np.cos(w)


def matern32_draw(t, sigma, rho, seed):
    tau = np.abs(t[:, None] - t[None, :])
    r = np.sqrt(3.) * tau / rho
    covariance = sigma**2 * (1. + r) * np.exp(-r)
    # A Cholesky factor, not RandomState.multivariate_normal, whose SVD differs between LAPACK builds:
    factor = np.linalg.cholesky(covariance + 1e-12 * sigma**2 * np.eye(len(t)))
    return factor @ np.random.RandomState(seed).normal(0., 1., len(t))


def white(seed, n, scale):
    return np.random.RandomState(seed).normal(0., 1., n) * scale


def photometric_noise(errors, sigma_w_ppm):
    return np.sqrt(errors**2 + (sigma_w_ppm * 1e-6)**2)


# ---------------------------------------------------------------- Datasets
TTV_TRUTH = {
    'p1': {'P': 3.1, 't0': 2458461.2, 'a': 9., 'b': 0.3, 'p': 0.08, 'dt': [0.004, -0.003, 0.006, -0.005, 0.002,
                                                                           -0.006, 0.005, -0.002, 0.003]},
    'p2': {'P': 7.4, 't0': 2458462.9, 'a': 16., 'b': 0.4, 'p': 0.06, 'dt': [-0.008, 0.007, -0.006, 0.009]},
}
TTV_INSTRUMENT = {'q1': 0.36, 'q2': 0.3, 'error': 4e-4, 'sigma_w': 150.}
TTV_SPAN = 28.     # days


def ttv_two_planets():
    """Two planets with per-transit shifts. Only data within 0.2 d of a transit are kept, as in many TESS analyses."""
    instrument = TTV_INSTRUMENT
    t_all = np.arange(2458460.5, 2458460.5 + TTV_SPAN, 10. / 1440.)
    near = np.zeros(len(t_all), dtype=bool)
    flux = np.ones(len(t_all))
    epochs = {}
    for name, planet in TTV_TRUTH.items():
        times = [planet['t0'] + n * planet['P'] + dt for n, dt in enumerate(planet['dt'])]
        assert times[-1] < t_all[-1] and planet['t0'] + len(planet['dt']) * planet['P'] > t_all[-1]
        epochs[name] = times
        for n, T in enumerate(times):
            window = np.abs(t_all - T) < 0.2
            near |= window
            # One transit at a time, centred on its own time:
            single = transit(t_all[window], P=planet['P'], t0=T, a=planet['a'], b=planet['b'], p=planet['p'],
                             q1=instrument['q1'], q2=instrument['q2'])
            flux[window] += single - 1.
    t = t_all[near]
    model = flux[near]
    errors = np.full(len(t), instrument['error'])
    y = model + white(101, len(t), photometric_noise(errors, instrument['sigma_w']))
    truth = {'q1_SIM': instrument['q1'], 'q2_SIM': instrument['q2'], 'sigma_w_SIM': instrument['sigma_w'],
             'mflux_SIM': 0., 'mdilution_SIM': 1.}
    for name, planet in TTV_TRUTH.items():
        i = name[1:]
        truth.update({'P_p' + i: planet['P'], 't0_p' + i: planet['t0'], 'a_p' + i: planet['a'],
                      'b_p' + i: planet['b'], 'p_p' + i: planet['p'], 'ecc_p' + i: 0., 'omega_p' + i: 90.})
        for n, (dt, T) in enumerate(zip(planet['dt'], epochs[name])):
            truth['dt_p{}_SIM_{}'.format(i, n)] = dt
            truth['T_p{}_SIM_{}'.format(i, n)] = T
    return {'lc.dat': table(t, y, errors, 'SIM')}, truth, model


ECLIPSE_PLANET = {'P': 1.3, 't0': 2458460.6, 'a': 4.2, 'b': 0.25, 'p': 0.11, 'q1': 0.4, 'q2': 0.3, 'fp': 6e-4}
ECLIPSE_INSTRUMENT = {'error': 2e-4, 'sigma_w': 80.}
PHASE_OFFSET = 15.
STELLAR_RADIUS = 1.4


def eclipse_dataset(seed, phase_offset=None, stellar_radius=None):
    planet = ECLIPSE_PLANET
    t = np.arange(2458460.2, 2458460.2 + 2.8, 4. / 1440.)
    model = transit_eclipse_phase_curve(t, planet, phase_offset=phase_offset, stellar_radius=stellar_radius)
    errors = np.full(len(t), ECLIPSE_INSTRUMENT['error'])
    y = model + white(seed, len(t), photometric_noise(errors, ECLIPSE_INSTRUMENT['sigma_w']))
    truth = {'P_p1': planet['P'], 't0_p1': planet['t0'], 'a_p1': planet['a'], 'b_p1': planet['b'],
             'p_p1': planet['p'], 'ecc_p1': 0., 'omega_p1': 90., 'fp_p1': planet['fp'],
             'q1_SIM': planet['q1'], 'q2_SIM': planet['q2'], 'sigma_w_SIM': ECLIPSE_INSTRUMENT['sigma_w'],
             'mflux_SIM': 0., 'mdilution_SIM': 1.}
    if stellar_radius is None:
        truth['t_secondary_p1'] = planet['t0'] + 0.5 * planet['P']
    if phase_offset is not None:
        truth['phaseoffset_p1'] = phase_offset
    return {'lc.dat': table(t, y, errors, 'SIM')}, truth, model


def eclipse_phase_curve():
    return eclipse_dataset(201, phase_offset=PHASE_OFFSET)


def eclipse_light_travel():
    files, truth, model = eclipse_dataset(202, stellar_radius=STELLAR_RADIUS)
    return files, dict(truth, stellar_radius_Rsun=STELLAR_RADIUS), model


GP_PLANET = {'P': 2.2, 't0': 2458461.0, 'a': 7.5, 'b': 0.2, 'p': 0.1}
GP_INSTRUMENTS = {'A': {'q1': 0.35, 'q2': 0.3, 'error': 5e-4, 'sigma_w': 100., 'start': 2458460.3},
                  'B': {'q1': 0.5, 'q2': 0.25, 'error': 8e-4, 'sigma_w': 200., 'start': 2458462.9}}
GP_HYPERPARAMETERS = {'sigma': 1.5e-3, 'rho': 0.4}


def global_gp_two_instruments():
    """Two instruments in different nights, sharing one Matern-3/2 GP (juliet's CeleriteMaternKernel, global)."""
    rows, regressors, model, times = [], [], [], []
    truth = {'P_p1': GP_PLANET['P'], 't0_p1': GP_PLANET['t0'], 'a_p1': GP_PLANET['a'], 'b_p1': GP_PLANET['b'],
             'p_p1': GP_PLANET['p'], 'ecc_p1': 0., 'omega_p1': 90.,
             'GP_sigma_lc': GP_HYPERPARAMETERS['sigma'], 'GP_rho_lc': GP_HYPERPARAMETERS['rho']}
    for name, instrument in GP_INSTRUMENTS.items():
        t = np.arange(instrument['start'], instrument['start'] + 1.6, 3. / 1440.)
        times.append(t)
        model.append(transit(t, q1=instrument['q1'], q2=instrument['q2'], **GP_PLANET))
        truth.update({'q1_' + name: instrument['q1'], 'q2_' + name: instrument['q2'],
                      'sigma_w_' + name: instrument['sigma_w'], 'mflux_' + name: 0., 'mdilution_' + name: 1.})
    t_all = np.concatenate(times)
    gp = matern32_draw(t_all, GP_HYPERPARAMETERS['sigma'], GP_HYPERPARAMETERS['rho'], seed=301)
    start = 0
    for (name, instrument), t, m in zip(GP_INSTRUMENTS.items(), times, model):
        errors = np.full(len(t), instrument['error'])
        y = m + gp[start:start + len(t)] + white(302 + start, len(t), photometric_noise(errors, instrument['sigma_w']))
        start += len(t)
        rows.append(table(t, y, errors, name))
        regressors.append(''.join('{:.10f} lc\n'.format(value) for value in t))
    return {'lc.dat': ''.join(rows), 'gp_regressors_lc.dat': ''.join(regressors)}, truth, np.concatenate(model)


RV_PLANET = {'P': 6.3, 't0': 2458461.7, 'K': 12.}
RV_TREND = {'rv_intercept': 3., 'rv_slope': 0.08, 'rv_quad': -0.002}
RV_TA = 2458460.
RV_INSTRUMENTS = {'A': {'mu': 0., 'error': 2., 'theta0': 4., 'n': 45, 'seed': 401},
                  'B': {'mu': -7., 'error': 3., 'theta0': -2.5, 'n': 30, 'seed': 402}}
RV_JITTER = 2.5


def rv_trend_linear_model():
    """
    Two spectrographs, one circular planet, a quadratic trend and one linear regressor each. Both have the same jitter,
    but as two parameters: juliet 2.2 can share a jitter between photometric instruments only (sigma_w_A_B), not RVs.
    """
    rows, model = [], []
    truth = {'P_p1': RV_PLANET['P'], 't0_p1': RV_PLANET['t0'], 'K_p1': RV_PLANET['K'], 'ecc_p1': 0., 'omega_p1': 90.,
             **RV_TREND}
    for name, instrument in RV_INSTRUMENTS.items():
        state = np.random.RandomState(instrument['seed'])
        t = np.sort(RV_TA + 1. + state.uniform(0., 80., instrument['n']))
        regressor = np.sin(2. * np.pi * (t - RV_TA) / 23.)  # an activity indicator, say
        m = (keplerian_circular(t, **RV_PLANET) + RV_TREND['rv_intercept'] + RV_TREND['rv_slope'] * (t - RV_TA)
             + RV_TREND['rv_quad'] * (t - RV_TA)**2 + instrument['mu'] + instrument['theta0'] * regressor)
        errors = np.full(len(t), instrument['error'])
        y = m + state.normal(0., 1., len(t)) * np.sqrt(errors**2 + RV_JITTER**2)
        rows.append(''.join('{:.10f} {:.10f} {:.10f} {} {:.10f}\n'.format(*row, name, x)
                            for row, x in zip(zip(t, y, errors), regressor)))
        model.append(m)
        truth.update({'mu_' + name: instrument['mu'], 'theta0_' + name: instrument['theta0'], 'sigma_w_' + name: RV_JITTER})
    return {'rvs.dat': ''.join(rows)}, truth, np.concatenate(model)


CATWOMAN_PLANET = {'P': 2.5, 't0': 2458460.9, 'a': 8., 'b': 0.3, 'p1': 0.09, 'p2': 0.11, 'phi': 30.}


def catwoman_transit(t, P, t0, a, b, p1, p2, phi, q1, q2):
    import catwoman
    params = catwoman.TransitParams()
    params.per, params.t0, params.a, params.rp, params.rp2, params.phi = P, t0, a, p1, p2, phi
    params.inc, params.ecc, params.w = np.degrees(np.arccos(b / a)), 0., 90.
    sq1 = np.sqrt(q1)
    params.u, params.limb_dark = [2. * sq1 * q2, sq1 * (1. - 2. * q2)], 'quadratic'
    return catwoman.TransitModel(params, t).light_curve(params)


def catwoman_asymmetric_transit():
    """A transit with different morning and evening limb radii. Needs catwoman to generate (not to read)."""
    t = np.arange(2458460.6, 2458461.2, 2. / 1440.)
    q1, q2, error, sigma_w = 0.4, 0.3, 1.5e-4, 50.
    model = catwoman_transit(t, q1=q1, q2=q2, **CATWOMAN_PLANET)
    errors = np.full(len(t), error)
    y = model + white(501, len(t), photometric_noise(errors, sigma_w))
    truth = {name + '_p1': value for name, value in CATWOMAN_PLANET.items()}
    truth.update({'ecc_p1': 0., 'omega_p1': 90., 'q1_SIM': q1, 'q2_SIM': q2, 'sigma_w_SIM': sigma_w,
                  'mflux_SIM': 0., 'mdilution_SIM': 1.})
    return {'lc.dat': table(t, y, errors, 'SIM')}, truth, model


# A planet of about 9 Jupiter masses that transits a star like the Sun at 33 pc:
ECCENTRIC_ORBIT = {'P': 60., 't0': 2458020.4, 'ecc': 0.4, 'omega': 130.}
ECCENTRIC_TRANSIT = {'a': 60., 'b': 0.35, 'p': 0.1, 'q1': 0.36, 'q2': 0.3}
ECCENTRIC_K, ECCENTRIC_NODE = 500., 75.     # m/s, and degrees
ECCENTRIC_STAR = {'plx': 30., 'pmra': 45., 'pmdec': -80., 'dra_Gaia': 0.4, 'ddec_Gaia': -0.6}     # mas, and mas/yr
GAIA_EPOCH, GAIA_YEAR = 2457936.875, 365.25     # J2017.5, that of Gaia DR4
ECCENTRIC_NOISE = {'sigma_w_SIM': 150., 'sigma_w_SPEC': 4., 'sigma_w_Gaia': 0.02}     # ppm, m/s, and mas


def eccentric_transit_rv_astrometry():
    """
    One planet with a moderate eccentricity, seen in transits, radial velocities and Gaia-like astrometry of the same orbit. K, the
    parallax and the inclination (from the impact parameter) set the size of the orbit on the sky.
    """
    orbit, star = ECCENTRIC_ORBIT, ECCENTRIC_STAR
    P, ecc, omega = orbit['P'], orbit['ecc'], orbit['omega']
    # Three transits, with the data within 0.6 d of each:
    t = np.concatenate([orbit['t0'] + n * P + np.arange(-0.6, 0.6, 10. / 1440.) for n in range(3)])
    flux = transit(t, **orbit, **ECCENTRIC_TRANSIT)
    errors = np.full(len(t), 4e-4)
    lc = table(t, flux + white(701, len(t), photometric_noise(errors, ECCENTRIC_NOISE['sigma_w_SIM'])), errors, 'SIM')

    t_rv = np.sort(2457900. + np.random.RandomState(702).uniform(0., 400., 45))
    velocity = 25. + ECCENTRIC_K * orbit_in_its_plane(t_rv, **orbit)[1]
    errors = np.full(len(t_rv), 3.)
    rvs = table(t_rv, velocity + white(703, len(t_rv), np.hypot(errors, ECCENTRIC_NOISE['sigma_w_SPEC'])), errors, 'SPEC')

    # Scans at random times and position angles, during five and a half years, and the ellipse of the parallax:
    state = np.random.RandomState(704)
    t_sky = np.sort(GAIA_EPOCH + GAIA_YEAR * state.uniform(-3., 2.5, 120))
    scan_angle = state.uniform(-180., 180., len(t_sky))
    sine, cosine = np.sin(np.radians(scan_angle)), np.cos(np.radians(scan_angle))
    years = (t_sky - GAIA_EPOCH) / GAIA_YEAR
    parallax_factor = np.cos(2. * np.pi * years) * sine + 0.6 * np.sin(2. * np.pi * years) * cosine
    # The semi-major axis of the star's orbit, from K, in m and then in mas:
    cos_i = ECCENTRIC_TRANSIT['b'] / ECCENTRIC_TRANSIT['a'] * (1. + ecc * np.sin(np.radians(omega))) / (1. - ecc**2)
    size = ECCENTRIC_K * P * 86400. * np.sqrt(1. - ecc**2) / (2. * np.pi * np.sqrt(1. - cos_i**2))
    size *= star['plx'] / AU
    (along_node, across), _ = orbit_in_its_plane(t_sky, **orbit)
    node = np.radians(ECCENTRIC_NODE)
    north = size * (along_node * np.cos(node) - across * cos_i * np.sin(node))
    east = size * (along_node * np.sin(node) + across * cos_i * np.cos(node))
    abscissa = ((star['dra_Gaia'] + star['pmra'] * years + east) * sine + (star['ddec_Gaia'] + star['pmdec'] * years + north) * cosine
                + star['plx'] * parallax_factor)
    errors = np.full(len(t_sky), 0.03)
    noise = white(705, len(t_sky), np.hypot(errors, ECCENTRIC_NOISE['sigma_w_Gaia']))
    sky = '# time (BJD) | abscissa (mas) | error (mas) | scan angle (deg) | parallax factor\n' + ''.join(
        '{:.10f} {:.10f} {:.10f} {:.10f} {:.10f}\n'.format(*row)
        for row in zip(t_sky, abscissa + noise, errors, scan_angle, parallax_factor))

    truth = {name + '_p1': orbit[name] for name in ('P', 't0')}
    truth.update({name + '_p1': ECCENTRIC_TRANSIT[name] for name in ('a', 'b', 'p')})
    truth.update({'secosomega_p1': float(np.sqrt(ecc) * np.cos(np.radians(omega))),
                  'sesinomega_p1': float(np.sqrt(ecc) * np.sin(np.radians(omega))), 'K_p1': ECCENTRIC_K, 'Omega_p1': ECCENTRIC_NODE,
                  'q1_SIM': ECCENTRIC_TRANSIT['q1'], 'q2_SIM': ECCENTRIC_TRANSIT['q2'], 'mdilution_SIM': 1., 'mflux_SIM': 0.,
                  'mu_SPEC': 25., **star, **ECCENTRIC_NOISE})
    return ({'lc.dat': lc, 'rvs.dat': rvs, 'astrometry.dat': sky}, truth, np.concatenate([flux, velocity, abscissa]))


ANALYTIC_TRUTH = {'mu_A': 2., 'theta0_A': 3., 'theta1_A': -1.5, 'theta2_A': 0.8}
ANALYTIC_ERROR = 1.     # m/s, the only noise: the fit has no jitter


def analytic_linear_gaussian():
    """
    Dataset A1 (validation/analytic.py): 40 RVs that are a linear function of three regressors, with Gaussian noise of
    known size. x1 is x0 plus a little noise, so their coefficients are strongly correlated in the posterior.
    """
    state = np.random.RandomState(601)
    n = 40
    t = np.sort(2458460. + state.uniform(0., 30., n))
    x0 = np.sin(2. * np.pi * (t - 2458460.) / 11.)
    x1 = x0 + 0.3 * state.normal(0., 1., n)
    x2 = (t - 2458475.) / 15.
    coefficients = [ANALYTIC_TRUTH[name] for name in ('mu_A', 'theta0_A', 'theta1_A', 'theta2_A')]
    model = np.column_stack([np.ones(n), x0, x1, x2]) @ coefficients
    errors = np.full(n, ANALYTIC_ERROR)
    y = model + state.normal(0., 1., n) * errors
    rows = ''.join('{:.10f} {:.10f} {:.10f} A {:.10f} {:.10f} {:.10f}\n'.format(*row)
                   for row in zip(t, y, errors, x0, x1, x2))
    return {'rvs.dat': rows}, dict(ANALYTIC_TRUTH), model


def table(t, y, errors, instrument):
    return ''.join('{:.10f} {:.10f} {:.10f} {}\n'.format(*row, instrument) for row in zip(t, y, errors))


DATASETS = {
    'ttv-two-planets': ttv_two_planets,
    'eclipse-phase-curve': eclipse_phase_curve,
    'eclipse-light-travel': eclipse_light_travel,
    'global-gp-two-instruments': global_gp_two_instruments,
    'rv-trend-linear-model': rv_trend_linear_model,
    'catwoman-asymmetric-transit': catwoman_asymmetric_transit,
    'analytic-linear-gaussian': analytic_linear_gaussian,
    'eccentric-transit-rv-astrometry': eccentric_transit_rv_astrometry,
}


def main(names):
    for name in names or DATASETS:
        try:
            files, truth, _ = DATASETS[name]()
        except ImportError as error:
            print('{}: skipped ({})'.format(name, error))
            continue
        folder = OUT / name
        folder.mkdir(parents=True, exist_ok=True)
        for filename, text in files.items():
            (folder / filename).write_text(text)
        (folder / 'truth.json').write_text(json.dumps(truth, indent=1, sort_keys=True) + '\n')
        print(name, ', '.join(files))


if __name__ == '__main__':
    main(sys.argv[1:])
