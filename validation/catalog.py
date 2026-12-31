"""
The validation datasets of section 5 of docs/dev/refactoring/fable_claude_refactoring.md, ready for juliet.

    from catalog import arguments          # with validation/ on sys.path; the tests use scientific.datasets
    load_kwargs, fit_kwargs = arguments('R4b')
    results = juliet.load(out_folder=..., **load_kwargs).fit(**fit_kwargs)

It lives here, not in tests/, because validation/run_reference.py uses it and must not import the tests.

Real datasets (R1 to R9) use the priors and calls of the paper and the documentation, as written there, except that
the transit is parametrized by p and b (uniform on [0, 1]) instead of r1 and r2: dynesty often missed the planet's mode
with r1 and r2 (step 0.5b of the plan), and that parametrization is no longer recommended. Synthetic ones
(S1 to S6) use broad priors around the true values stored in their truth.json. A1 checks the samplers: its posterior
is known exactly (validation/analytic.py). Nothing here uses the network: the TESS light curves the documentation
downloads are stored as text by validation/make_tess_data.py. R11a and R11b have astrometry, which needs juliet 2.3.0 or
later.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'validation' / 'data'
SYNTHETIC = DATA / 'synthetic'
TESS_JD = 2457000.


def priors_from(params, dists, hyperps):
    return {name: {'distribution': dist, 'hyperparameters': hyperp} for name, dist, hyperp in zip(params, dists, hyperps)}


def read_tess(name):
    """(times, fluxes, errors) exactly as juliet.get_TESS_data returns them from the MAST file."""
    import numpy as np
    columns = np.loadtxt(DATA / name, usecols=(0, 1, 2), dtype=str, unpack=True)
    return columns[0].astype(np.float64), columns[1].astype(np.float32), columns[2].astype(np.float32)


def tess(name, offset=0.):
    t, f, ferr = read_tess(name)
    return {'t_lc': {'TESS': t + offset}, 'y_lc': {'TESS': f}, 'yerr_lc': {'TESS': ferr}}


# ---------------------------------------------------------------- R1, R2: the paper (Espinoza et al. 2019)
# The *_pb.dat prior files are the paper's with r1_pN and r2_pN replaced by b_pN and p_pN, uniform on [0, 1].
# K2-32_priors_pb.dat also gives the GP priors in the units of juliet's code (see its README).
# The Kepler long-cadence exposure time. The paper says that K2 integrations were accounted for, without giving these
# two numbers, so this is an assumption:
K2_LONG_CADENCE = {'lc_instrument_supersamp': ['K2'], 'lc_n_supersamp': [20], 'lc_exptime_supersamp': [0.020434]}


def r1():
    folder = DATA / 'k2-140'
    return dict(priors=str(folder / 'K2-140_priors_fullcircular_pb.dat'), lcfilename=str(folder / 'K2-140_lc.dat'),
                rvfilename=str(folder / 'K2-140_rvs.dat'), ld_laws='K2-quadratic,LCOGT-linear', **K2_LONG_CADENCE)


def r2():
    folder = DATA / 'k2-32'
    return dict(priors=str(folder / 'K2-32_priors_pb.dat'), lcfilename=str(folder / 'K2-32_lc.dat'),
                rvfilename=str(folder / 'K2-32_rvs.dat'), GPlceparamfile=str(folder / 'K2-32_lceparams.dat'),
                **K2_LONG_CADENCE)


# ---------------------------------------------------------------- R3: docs/user/quicktest.rst
TRANSIT_PARAMS = ['P_p1', 't0_p1', 'p_p1', 'b_p1', 'q1_TESS', 'q2_TESS', 'ecc_p1', 'omega_p1', 'rho',
                  'mdilution_TESS', 'mflux_TESS', 'sigma_w_TESS']
TRANSIT_DISTS = ['normal', 'normal', 'uniform', 'uniform', 'uniform', 'uniform', 'fixed', 'fixed', 'loguniform',
                 'fixed', 'normal', 'loguniform']


def transit_hyperps(P, t0):
    return [[P, 0.1], [t0, 0.1], [0., 1], [0., 1.], [0., 1.], [0., 1.], 0.0, 90., [100., 10000.], 1.0, [0., 0.1],
            [0.1, 1000.]]


def r3():
    priors = priors_from(TRANSIT_PARAMS, TRANSIT_DISTS, transit_hyperps(1., 1325.55))
    return dict(priors=priors, **tess('toi-141/TOI-141_TESS_s01.dat'))


# ---------------------------------------------------------------- R4: docs/tutorials/rvfits.rst
RV_PARAMS = ['P_p1', 't0_p1', 'mu_CORALIE14', 'mu_CORALIE07', 'mu_HARPS', 'mu_FEROS', 'K_p1', 'ecc_p1', 'omega_p1',
             'sigma_w_CORALIE14', 'sigma_w_CORALIE07', 'sigma_w_HARPS', 'sigma_w_FEROS']
RV_DISTS = ['normal', 'normal', 'uniform', 'uniform', 'uniform', 'uniform', 'uniform', 'fixed', 'fixed',
            'loguniform', 'loguniform', 'loguniform', 'loguniform']
RV_HYPERPS = [[1.007917, 0.000073], [2458325.5386, 0.0011], [-100, 100], [-100, 100], [-100, 100], [-100, 100],
              [0., 100.], 0., 90., [1e-3, 100.], [1e-3, 100.], [1e-3, 100.], [1e-3, 100.]]
SECOND_PLANET = (['P_p2', 't0_p2', 'K_p2', 'ecc_p2', 'omega_p2'], ['uniform', 'uniform', 'uniform', 'fixed', 'fixed'],
                 [[1., 10.], [2458325., 2458330.], [0., 100.], 0., 90.])
THIRD_PLANET = (['P_p3', 't0_p3', 'K_p3', 'ecc_p3', 'omega_p3'], ['uniform', 'uniform', 'uniform', 'fixed', 'fixed'],
                [[1., 40.], [2458325., 2458355.], [0., 100.], 0., 90.])
LINEAR_TREND = (['rv_intercept', 'rv_slope'], ['uniform', 'uniform'], [[-100., 100.], [-100., 100.]])
TOI141_RVS = DATA / 'toi-141' / 'rvs_toi141.dat'


def rv_priors(*extra, base=(RV_PARAMS, RV_DISTS, RV_HYPERPS)):
    params, dists, hyperps = (list(part) for part in base)
    for more in extra:
        params, dists, hyperps = params + more[0], dists + more[1], hyperps + more[2]
    return priors_from(params, dists, hyperps)


def r4(planets=1, trend=False):
    extra = [SECOND_PLANET, THIRD_PLANET][:planets - 1] + ([LINEAR_TREND] if trend else [])
    return dict(priors=rv_priors(*extra), rvfilename=str(TOI141_RVS))


# ---------------------------------------------------------------- R5: docs/tutorials/jointfits.rst
JOINT_RV = (['mu_CORALIE14', 'mu_CORALIE07', 'mu_HARPS', 'mu_FEROS', 'K_p1', 'sigma_w_CORALIE14', 'sigma_w_CORALIE07',
             'sigma_w_HARPS', 'sigma_w_FEROS', 'P_p2', 't0_p2', 'K_p2', 'ecc_p2', 'omega_p2'],
            ['uniform', 'uniform', 'uniform', 'uniform', 'uniform', 'loguniform', 'loguniform', 'loguniform',
             'loguniform', 'uniform', 'uniform', 'uniform', 'fixed', 'fixed'],
            [[-100, 100], [-100, 100], [-100, 100], [-100, 100], [0., 100.], [1e-3, 100.], [1e-3, 100.],
             [1e-3, 100.], [1e-3, 100.], [1., 10.], [2458325., 2458330.], [0., 100.], 0., 90.])


def r5(cuts=False):
    """cuts leaves out the two stretches of the light curve that Espinoza et al. (2020, Section 2) remove, as the tutorial
    does from juliet 2.2.11 on, and has its prior on t0_p2."""
    priors = priors_from(TRANSIT_PARAMS, TRANSIT_DISTS, transit_hyperps(1., TESS_JD + 1325.55))
    priors.update(priors_from(*JOINT_RV))
    data = tess('toi-141/TOI-141_TESS_s01.dat', offset=TESS_JD)
    if cuts:
        # Same width as before, but with one transit time of each period alias inside, away from the edges:
        priors['t0_p2']['hyperparameters'] = [2458327., 2458332.]
        t = data['t_lc']['TESS'] - TESS_JD
        good = ((t < 1347.5) | (t > 1349.3)) & (t < 1352.)
        data = {key: {'TESS': values['TESS'][good]} for key, values in data.items()}
    return dict(priors=priors, rvfilename=str(TOI141_RVS), **data)


# ---------------------------------------------------------------- R6: docs/tutorials/transitfits.rst
# The stellar density of HATS-46 from Louden & Hartman (2021, MNRAS 501, 5393), Table 3: 1715 +/- 97 kg/m3, widened as
# the tutorial explains.
HATS_46_DENSITY = (['rho'], ['normal'], [[1715., 200.]])


def r6(ground=False, ld_laws=None, density_prior=False):
    """density_prior is the prior on rho that the tutorial has from juliet 2.2.11 on."""
    import numpy as np
    priors = priors_from(TRANSIT_PARAMS, TRANSIT_DISTS, transit_hyperps(4.7, 1358.4))
    if density_prior:
        priors.update(priors_from(*HATS_46_DENSITY))
    data = tess('hats-46/HATS-46_TESS_s02.dat')
    if ground:
        for instrument in ['LCOGT', 'SWOPE']:
            t2, f2, ferr2 = np.loadtxt(DATA / 'hats-46' / 'hats-46_data_{}.txt'.format(instrument), unpack=True,
                                       usecols=(0, 1, 2))
            data['t_lc'][instrument], data['y_lc'][instrument], data['yerr_lc'][instrument] = t2 - TESS_JD, f2, ferr2
            priors.update(priors_from([name + instrument for name in ['sigma_w_', 'mflux_', 'mdilution_', 'q1_', 'q2_']],
                                      ['loguniform', 'normal', 'fixed', 'uniform', 'uniform'],
                                      [[0.1, 1e5], [0.0, 0.1], 1.0, [0.0, 1.0], [0.0, 1.0]]))
    out = dict(priors=priors, **data)
    if ld_laws:
        out['ld_laws'] = ld_laws
    return out


# ---------------------------------------------------------------- R7, R8: docs/tutorials/gps.rst
def r7():
    """The transit fitted together with a Matern GP on time (the tutorial's last photometric fit)."""
    priors = priors_from(TRANSIT_PARAMS + ['GP_sigma_TESS', 'GP_rho_TESS'], TRANSIT_DISTS + ['loguniform'] * 2,
                         transit_hyperps(4.7, 1329.9) + [[1e-6, 1e6], [1e-3, 1e3]])
    data = tess('hats-46/HATS-46_TESS_s01.dat')
    return dict(priors=priors, GP_regressors_lc=data['t_lc'], **data)


GP_RV_GLOBAL = (['GP_sigma_rv', 'GP_rho_rv'], ['loguniform'] * 2, [[0.01, 100.], [0.01, 100.]])
GP_RV_PER_INSTRUMENT = (['GP_sigma_HARPS', 'GP_sigma_FEROS', 'GP_sigma_CORALIE14', 'GP_sigma_CORALIE07',
                         'GP_rho_HARPS_FEROS_CORALIE14_CORALIE07'], ['loguniform'] * 5, [[0.01, 100.]] * 5)


def r8(mode='global'):
    folder = DATA / 'toi-141'
    if mode == 'global':
        return dict(priors=rv_priors(GP_RV_GLOBAL, SECOND_PLANET), rvfilename=str(TOI141_RVS),
                    GPrveparamfile=str(folder / 'GP_regressors_rv.dat'))
    return dict(priors=rv_priors(GP_RV_PER_INSTRUMENT, SECOND_PLANET), rvfilename=str(TOI141_RVS),
                GPrveparamfile=str(folder / 'GP_regressors_rv_i-i.dat'))


# ---------------------------------------------------------------- R9: linearmodels.rst and ttvs.rst
def r9_linear_model():
    priors = priors_from(['P_p1', 't0_p1', 'p_p1', 'b_p1', 'q1_CHAT', 'q2_CHAT', 'ecc_p1', 'omega_p1', 'rho',
                          'mdilution_CHAT', 'mflux_CHAT', 'sigma_w_CHAT', 'theta0_CHAT'],
                         ['fixed', 'normal', 'uniform', 'uniform', 'uniform', 'uniform', 'fixed', 'fixed',
                          'loguniform', 'fixed', 'normal', 'loguniform', 'uniform'],
                         [3.1, [2458460, 0.1], [0., 1], [0., 1.], [0., 1.], [0., 1.], 0.0, 90., [100., 10000.], 1.0,
                          [0., 0.1], [0.1, 1000.], [-100, 100]])
    return dict(priors=priors, lcfilename=str(DATA / 'chat-transit' / 'lc_lm.dat'))


def r9_ttvs(parametrization='T'):
    """The TTV tutorial's two fits: transit times T (fit at line 71), and one shift dt (fit at line 208, with the
    priors it intends: its own block misses an import and n_live_points)."""
    if parametrization == 'T':
        params = ['p_p1', 'b_p1', 'q1_TESS', 'q2_TESS', 'ecc_p1', 'omega_p1', 'rho', 'mdilution_TESS',
                  'mflux_TESS', 'sigma_w_TESS', 'T_p1_TESS_0', 'T_p1_TESS_1', 'T_p1_TESS_3', 'T_p1_TESS_4']
        dists = ['uniform', 'uniform', 'uniform', 'uniform', 'fixed', 'fixed', 'loguniform', 'fixed', 'normal',
                 'loguniform', 'normal', 'normal', 'normal', 'normal']
        hyperps = [[0., 1], [0., 1.], [0., 1.], [0., 1.], 0.0, 90., [100., 10000.], 1.0, [0., 0.1], [0.1, 1000.],
                   [1358.4, 0.1], [1363.1, 0.1], [1372.5, 0.1], [1377.2, 0.1]]
    else:
        params = TRANSIT_PARAMS + ['dt_p1_TESS_3']
        dists = TRANSIT_DISTS + ['normal']
        hyperps = transit_hyperps(4.7, 1358.4) + [[0.0, 0.1]]
    return dict(priors=priors_from(params, dists, hyperps), **tess('hats-46/HATS-46_TESS_s02.dat'))


# ---------------------------------------------------------------- R11: docs/tutorials/astrometryfits.rst
# The data are read from the tutorial's folder, and not copied. The astrometry is of Gaia DR4 (Credit: ESA/Gaia/DPAC; license CC
# BY-NC 3.0 IGO, https://creativecommons.org/licenses/by-nc/3.0/igo/), and the RVs of Stefansson et al. (2025, arXiv:2410.05654).
TUTORIALS = ROOT / 'docs' / 'tutorials'
GAIA_4_ASTROMETRY = [('plx', 'uniform', [10., 20.]), ('pmra', 'uniform', [-85., -65.]), ('pmdec', 'uniform', [5., 30.]),
                     ('dra_Gaia', 'uniform', [-5., 5.]), ('ddec_Gaia', 'uniform', [-5., 5.]),
                     ('sigma_w_Gaia', 'loguniform', [1e-3, 1.])]
# The mass of the star, in solar masses, for the mass of the planet (Stefansson et al. 2025):
GAIA_4_STAR = (0.644, 0.02)


def r11(rvs=False):
    """The fits with one planet of the tutorial, with its priors: the astrometry alone, or with the RVs. Alone, it can't tell an
    orbit from the one with 180 degrees more in omega and Omega, so Omega has a range of 180 degrees."""
    import juliet
    import numpy as np
    gaia = juliet.astrometry_likelihood(*np.loadtxt(TUTORIALS / 'gaia4_astrometry.dat', unpack=True))
    rows = GAIA_4_ASTROMETRY + [
        ('P_p1', 'uniform', [540., 620.] if rvs else [400., 800.]), ('t0_p1', 'uniform', [2458150., 2458730.]),
        ('secosomega_p1', 'uniform', [-1., 1.]), ('sesinomega_p1', 'uniform', [-1., 1.]), ('cosi_p1', 'uniform', [-1., 1.]),
        ('Omega_p1', 'uniform', [0., 360.] if rvs else [90., 270.])]
    if not rvs:
        rows += [('alphastar_p1', 'loguniform', [0.01, 10.])]
        return dict(priors=priors_from(*zip(*rows)), extra_loglikelihood=gaia)
    rows += [('K_p1', 'uniform', [0., 1000.])]
    for name in ('HPF', 'NEID', 'FIES'):
        rows += [('mu_' + name, 'uniform', [-1000., 1000.]), ('sigma_w_' + name, 'loguniform', [0.1, 100.])]
    return dict(priors=priors_from(*zip(*rows)), rvfilename=str(TUTORIALS / 'gaia4_rvs.dat'), extra_loglikelihood=gaia)


def gaia_4_derived(samples):
    """
    The eccentricity, angles (degrees) and mass (Jupiter masses, 'mass_p1') of Gaia-4b for each posterior sample. As in the
    tutorial: the size of the star's orbit (au) comes from alphastar and the parallax or, with RVs, from K and the inclination. The
    planet is assumed to be dark. The error of the star's mass is included, always with the same random numbers.
    """
    import numpy as np
    P, cosi = np.asarray(samples['P_p1']), np.asarray(samples['cosi_p1'])
    cosine, sine = np.asarray(samples['secosomega_p1']), np.asarray(samples['sesinomega_p1'])
    ecc = cosine ** 2 + sine ** 2
    if 'alphastar_p1' in samples:
        a_star = np.asarray(samples['alphastar_p1']) / np.asarray(samples['plx'])
    else:
        meters = np.asarray(samples['K_p1']) * P * 86400. * np.sqrt(1. - ecc ** 2) / (2. * np.pi * np.sqrt(1. - cosi ** 2))
        a_star = meters / 1.495978707e11
    star, planet = np.random.default_rng(0).normal(*GAIA_4_STAR, size=len(P)), 0.
    for _ in range(20):
        planet = a_star * ((star + planet) / (P / 365.25)) ** (2. / 3.)
    return {'ecc_p1': ecc, 'omega_p1': np.degrees(np.arctan2(sine, cosine)) % 360., 'inc_p1': np.degrees(np.arccos(cosi)),
            'mass_p1': planet * 1047.57}


# ---------------------------------------------------------------- Synthetic datasets (section 5.2)
def truth(name):
    return json.loads((SYNTHETIC / name / 'truth.json').read_text())


def broad_priors(values, overrides=()):
    """Normal priors on ephemerides, uniform elsewhere, fixed eccentricities and dilutions."""
    overrides = dict(overrides)
    priors = {}
    for name, value in values.items():
        kind = name.split('_')[0]
        if name in overrides:
            priors[name] = overrides[name]
        elif kind in ('ecc', 'omega', 'mdilution') or name == 'stellar_radius_Rsun':
            if name != 'stellar_radius_Rsun':
                priors[name] = {'distribution': 'fixed', 'hyperparameters': value}
        elif kind in ('P', 't0', 'T', 't', 'dt'):
            priors[name] = {'distribution': 'normal', 'hyperparameters': [value, 0.02]}
        elif kind in ('q1', 'q2', 'b'):
            priors[name] = {'distribution': 'uniform', 'hyperparameters': [0., 1.]}
        elif kind in ('p', 'p1', 'p2'):
            priors[name] = {'distribution': 'uniform', 'hyperparameters': [0., 0.3]}
        elif kind == 'a':
            priors[name] = {'distribution': 'loguniform', 'hyperparameters': [1.5, 50.]}
        elif kind == 'sigma':
            priors[name] = {'distribution': 'loguniform', 'hyperparameters': [0.1, 1e4] if value > 10. else [0.01, 50.]}
        elif kind == 'mflux':
            priors[name] = {'distribution': 'normal', 'hyperparameters': [0., 0.01]}
        elif kind == 'fp':
            priors[name] = {'distribution': 'uniform', 'hyperparameters': [0., 2e-3]}
        elif kind in ('phaseoffset', 'phi'):
            priors[name] = {'distribution': 'uniform', 'hyperparameters': [-90., 90.]}
        elif kind == 'GP':
            priors[name] = {'distribution': 'loguniform', 'hyperparameters': [value / 100., value * 100.]}
        elif kind == 'K':
            priors[name] = {'distribution': 'uniform', 'hyperparameters': [0., 50.]}
        elif kind in ('mu', 'rv', 'theta0'):
            width = {'rv_slope': 1., 'rv_quad': 0.1}.get(name, 50.)
            priors[name] = {'distribution': 'uniform', 'hyperparameters': [-width, width]}
        else:
            raise ValueError('No broad prior for ' + name)
    return priors


def synthetic_lc(name, drop=()):
    values = {key: value for key, value in truth(name).items() if not any(key.startswith(d) for d in drop)}
    return dict(priors=broad_priors(values), lcfilename=str(SYNTHETIC / name / 'lc.dat'))


def s_ttv(parametrization):
    """Two planets, both with transit-time variations, as dt (shifts from a linear ephemeris) or T (the times)."""
    drop = ('T_',) if parametrization == 'dt' else ('dt_', 'P_', 't0_')
    return synthetic_lc('ttv-two-planets', drop)


def s_global_gp():
    name = 'global-gp-two-instruments'
    return dict(synthetic_lc(name), GPlceparamfile=str(SYNTHETIC / name / 'gp_regressors_lc.dat'))


def s_rv():
    name = 'rv-trend-linear-model'
    return dict(priors=broad_priors(truth(name)), rvfilename=str(SYNTHETIC / name / 'rvs.dat'))


def s_light_travel():
    stellar_radius = truth('eclipse-light-travel')['stellar_radius_Rsun']
    return synthetic_lc('eclipse-light-travel'), {'light_travel_delay': True, 'stellar_radius': stellar_radius}


# ---------------------------------------------------------------- A1: the sampler check (validation/analytic.py)
def a1():
    import analytic
    # starting_point is used by emcee only (the nested samplers ignore it): the prior means.
    return dict(priors=analytic.priors(), rvfilename=str(analytic.FOLDER / 'rvs.dat'),
                starting_point={name: analytic.PRIOR_MEAN for name in analytic.NAMES})


# ---------------------------------------------------------------- The registry
# name: (what it is, function returning load arguments, or (load arguments, fit arguments))
DATASETS = {
    'R1': ('K2-140: K2 and LCOGT photometry, CORALIE, HARPS and FIES RVs (paper, Table 8)', r1),
    'R2': ('K2-32: K2 photometry with a GP, HIRES, HARPS and PFS RVs (paper, Table 10)', r2),
    'R3': ('TOI-141: TESS transit (quicktest.rst)', r3),
    'R4a': ('TOI-141: RVs, one planet (rvfits.rst)', lambda: r4(1)),
    'R4b': ('TOI-141: RVs, two planets (rvfits.rst)', lambda: r4(2)),
    'R4c': ('TOI-141: RVs, three planets (rvfits.rst)', lambda: r4(3)),
    'R4d': ('TOI-141: RVs, one planet and a linear trend (rvfits.rst)', lambda: r4(1, trend=True)),
    'R5': ('TOI-141: TESS and RVs, two planets (jointfits.rst)', r5),
    'R6a': ('HATS-46: TESS (transitfits.rst)', r6),
    'R6b': ('HATS-46: TESS, LCOGT and SWOPE (transitfits.rst)', lambda: r6(ground=True)),
    'R6c': ('HATS-46: TESS, LCOGT and SWOPE, per-instrument limb-darkening laws (transitfits.rst)',
            lambda: r6(ground=True, ld_laws='TESS-squareroot,LCOGT-logarithmic,SWOPE-logarithmic')),
    'R7': ('HATS-46: TESS transit with a Matern GP (gps.rst)', r7),
    'R8a': ('TOI-141: RVs with a global GP (gps.rst)', lambda: r8('global')),
    'R8b': ('TOI-141: RVs with per-instrument GPs sharing a time scale (gps.rst)', lambda: r8('instrument')),
    'R9a': ('CHAT light curve with a linear regressor (linearmodels.rst)', r9_linear_model),
    'R9b': ('HATS-46: TTVs as transit times (ttvs.rst)', lambda: r9_ttvs('T')),
    'R9c': ('HATS-46: TTVs as one shift from the ephemeris (ttvs.rst)', lambda: r9_ttvs('dt')),
    'S1a': ('Synthetic: two planets with TTVs, dt parametrization', lambda: s_ttv('dt')),
    'S1b': ('Synthetic: two planets with TTVs, T parametrization', lambda: s_ttv('T')),
    'S2': ('Synthetic: transit, eclipse and sinusoidal phase curve', lambda: synthetic_lc('eclipse-phase-curve')),
    'S3': ('Synthetic: transit and eclipse with light-travel delay', s_light_travel),
    'S4': ('Synthetic: one Matern GP over two instruments (global)', s_global_gp),
    'S5': ('Synthetic: RVs from two instruments with a quadratic trend and a linear regressor', s_rv),
    'S6': ('Synthetic: catwoman transit with different limb radii (needs catwoman to fit)',
           lambda: synthetic_lc('catwoman-asymmetric-transit')),
    'A1': ('Synthetic: a linear model with a Gaussian likelihood, whose posterior and evidence are known exactly '
           '(validation/analytic.py)', a1),
    # The tutorials of 2.2.11 (plan, step 1.7c). New rows, so that R5 and R6 stay comparable with ref-2.2.10:
    'R5b': ('TOI-141: as R5, without two noisier stretches of the TESS light curve (jointfits.rst)',
            lambda: r5(cuts=True)),
    'R6d': ('HATS-46: as R6a, with a prior on the stellar density (transitfits.rst)', lambda: r6(density_prior=True)),
    'R6e': ('HATS-46: as R6b, with a prior on the stellar density (transitfits.rst)',
            lambda: r6(ground=True, density_prior=True)),
    # The tutorial of 2.3.0 (issue #211):
    'R11a': ('Gaia-4: the astrometry of Gaia DR4 (astrometryfits.rst; needs juliet 2.3.0)', r11),
    'R11b': ('Gaia-4: the astrometry of Gaia DR4 and RVs (astrometryfits.rst; needs juliet 2.3.0)', lambda: r11(rvs=True)),
}
# Functions that calculate other quantities from the posterior samples, for the summary.json of the bundles:
DERIVED = {'R11a': gaia_4_derived, 'R11b': gaia_4_derived}
# Datasets whose posterior has two peaks that the samplers weigh differently from one fit to the next: TOI-141 c's
# period and its alias (4.760 and 4.785 d; Espinoza et al. 2020 find both). Each peak is compared on its own between
# fits, and how the samples split between them (and anywhere else) is reported, not tested.
# dataset: (parameter, {peak name: (low, high)}).
TOI_141_C_ALIAS = ('P_p2', {'P_p2 near 4.760': (4.740, 4.772), 'P_p2 near 4.785': (4.772, 4.800)})
MODES = {name: TOI_141_C_ALIAS for name in ('R4b', 'R4c', 'R5', 'R5b', 'R8a', 'R8b')}
# Parameters whose posterior a median and a width can't describe, so that comparing them between fits says nothing
# about juliet: they are left out of compare_references.py, with the reason, and reported as left out.
TOI_141_C_T0 = ('the prior on t0_p2 (2458325 to 2458330) is wider than the period (4.76 d), so the same orbit is '
                'found at t0 and at t0 - P, and fits split between the two')
NOT_COMPARED = {name: {'t0_p2': TOI_141_C_T0} for name in ('R4b', 'R4c', 'R5', 'R8a', 'R8b')}
for _name in ('P_p3', 't0_p3', 'K_p3'):
    NOT_COMPARED['R4c'][_name] = ('the third planet is not detected: its posterior spans the prior (P from 1 to '
                                  '40 d), and repeats find it anywhere from 6 to 31 d')
NOT_COMPARED['S6'] = {'phi_p1': 'the light curve fixes |phi| but not its sign: the posterior has two peaks, near '
                                '+40 and -40 degrees, weighed differently by each fit (the true value is 30)'}


# The synthetic folder each S dataset reads, for its truth.json:
SYNTHETIC_FOLDERS = {'S1a': 'ttv-two-planets', 'S1b': 'ttv-two-planets', 'S2': 'eclipse-phase-curve',
                     'S3': 'eclipse-light-travel', 'S4': 'global-gp-two-instruments',
                     'S5': 'rv-trend-linear-model', 'S6': 'catwoman-asymmetric-transit',
                     'A1': 'analytic-linear-gaussian'}


def arguments(name):
    """(juliet.load keyword arguments, fit keyword arguments) for a dataset. Add out_folder yourself."""
    out = DATASETS[name][1]()
    return out if isinstance(out, tuple) else (out, {})
