"""
Generates validation/data/gaia-4/reference_vectors.json: for the data of Gaia-4 and a set of parameter vectors, the models and
the log-likelihood that a code that isn't juliet gives.

    pip install kepmodel==1.0.9 kepderiv==1.0.10 spleaf==2.1.20
    python validation/make_gaia4_vectors.py

The code is kepmodel (J.-B. Delisle, https://gitlab.unige.ch/delisle/kepmodel, EUPL-1.2), which solves the orbits, turns the
semi-amplitude and the inclination into the size of the orbit, and calculates the likelihoods. It is called here with the
parameters as they are in juliet, so its conventions are compared too: the time of conjunction, omega (the one of the star), the
node (from north through east) and the sign of cos(i). It is needed only to run this script. Nothing here calls juliet.

tests/scientific/test_gaia4_vectors.py checks that juliet gives the same numbers. The vectors and the tolerances were written in
issue #211 before comparing.
"""
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
from kepmodel.astro import AstroModel
from kepmodel.rv import RvModel
from scipy.optimize import minimize_scalar
from spleaf import term

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'docs' / 'tutorials'
OUT = ROOT / 'validation' / 'data' / 'gaia-4' / 'reference_vectors.json'
EPOCH = 2457936.875     # J2017.5 (BJD), the reference epoch of Gaia DR4
YEAR = 365.25
LINEAR = ('dra_Gaia', 'ddec_Gaia', 'pmra', 'pmdec', 'plx')
INSTRUMENTS = ('HPF', 'NEID', 'FIES')

# The orbits of Yahalomi et al. (2026), arXiv:2611.41873. They don't give a transit time: it is the best one for each orbit.
# For the fit of the astrometry alone they give omega modulo 180 degrees (34.2). With this node, it is the one that follows:
ASTROMETRY = {'P_p1': 578.6, 'ecc_p1': 0.404, 'omega_p1': 214.2, 'cosi_p1': round(float(np.cos(np.radians(120.6))), 6),
              'Omega_p1': 174.5, 'alphastar_p1': 0.26}
JOINT = {'P_p1': 575.8, 'ecc_p1': 0.328, 'omega_p1': 197.8, 'cosi_p1': round(float(np.cos(np.radians(120.2))), 6),
         'Omega_p1': 172.5, 'K_p1': 326.}
# The priors of the joint fit of docs/tutorials/astrometryfits.rst, for the random vectors:
UNIFORM = {'plx': (10., 20.), 'pmra': (-85., -65.), 'pmdec': (5., 30.), 'dra_Gaia': (-5., 5.), 'ddec_Gaia': (-5., 5.),
           'P_p1': (540., 620.), 't0_p1': (2458150., 2458730.), 'secosomega_p1': (-1., 1.), 'sesinomega_p1': (-1., 1.),
           'cosi_p1': (-1., 1.), 'Omega_p1': (0., 360.), 'K_p1': (0., 1000.), 'mu_HPF': (-1000., 1000.),
           'mu_NEID': (-1000., 1000.), 'mu_FIES': (-1000., 1000.)}
LOGUNIFORM = {'sigma_w_Gaia': (1e-3, 1.), 'sigma_w_HPF': (0.1, 100.), 'sigma_w_NEID': (0.1, 100.), 'sigma_w_FIES': (0.1, 100.)}
N_RANDOM, SEED = 20, 211


def read_data():
    gaia = np.loadtxt(DATA / 'gaia4_astrometry.dat', unpack=True)
    lines = [line.split() for line in (DATA / 'gaia4_rvs.dat').read_text().splitlines() if line.strip() and line[0] != '#']
    rvs = {name: np.array([line[:3] for line in lines if line[3] == name], dtype=float).T for name in INSTRUMENTS}
    return gaia, rvs


def orbit(q, amplitude):
    """The arguments of kepmodel's add_keplerian."""
    if 'secosomega_p1' in q:
        shape = {'sqecosw': q['secosomega_p1'], 'sqesinw': q['sesinomega_p1']}
    else:
        shape = {'e': q['ecc_p1'], 'w': np.radians(q['omega_p1'])}
    values = dict(shape, P=q['P_p1'], Tc=q['t0_p1'] - EPOCH, cosi=q['cosi_p1'], bigw=np.radians(q['Omega_p1']), **amplitude)
    return list(values.values()), list(values)


def astrometry(q, gaia):
    """kepmodel's model of the Gaia data."""
    t, abscissa, err, angle, factor = gaia
    sin, cos, years = np.sin(np.radians(angle)), np.cos(np.radians(angle)), (t - EPOCH) / YEAR
    # With K the size of the orbit is in au, and kepmodel multiplies it by the parallax:
    in_au = 'alphastar_p1' not in q
    model = AstroModel(t - EPOCH, abscissa, cos, sin, angular_keplerian_param=not in_au, err=term.Error(err),
                       jit=term.Jitter(q['sigma_w_Gaia']))
    for name, column in zip(LINEAR, (sin, cos, years * sin, years * cos, factor)):
        model.add_lin(column, name.split('_')[0], value=q.get(name, 14.))
    if 'P_p1' in q:
        model.add_keplerian(*orbit(q, {'K': q['K_p1']} if in_au else {'as': q['alphastar_p1']}))
    return model


def velocities(q, rvs):
    """kepmodel's model of the radial velocities of each instrument."""
    models = {}
    for name, (t, rv, err) in rvs.items():
        order = np.argsort(t)
        t, rv, err = t[order], rv[order], err[order]
        model = models[name] = RvModel(t - EPOCH, rv, err=term.Error(err), jit=term.Jitter(q['sigma_w_' + name]))
        model.add_lin(np.ones(len(t)), 'mu', value=q.get('mu_' + name, 0.))
        model.add_keplerian(*orbit(q, {'K': q['K_p1']}))
    return models


def predict(model):
    return model.y - model.residuals()


def with_the_best_linear_parameters(q, gaia, rvs=None):
    """The same orbit, with the offsets, proper motion and parallax (and offsets of the velocities) that fit best, rounded."""
    q = dict(q)
    model = astrometry(q, gaia)
    names = ['lin.' + name.split('_')[0] for name in LINEAR]
    model.fit_param = names
    for _ in range(20):         # (With K, the size of the orbit depends on the parallax, so it isn't linear.)
        model.fit_lin()
    q.update({name: round(float(value), 4) for name, value in zip(LINEAR, model.get_param(names))})
    if rvs is not None:
        for name, model in velocities(q, rvs).items():
            model.fit_param = ['lin.mu']
            model.fit_lin()
            q['mu_' + name] = round(float(model.get_param(['lin.mu'])[0]), 2)
    return q


def log_likelihood(q, gaia, rvs=None):
    out = astrometry(q, gaia).loglike()
    if rvs is not None:
        out += sum(model.loglike() for model in velocities(q, rvs).values())
    return float(out)


def with_the_best_transit_time(q, gaia, rvs=None):
    def cost(t0):
        trial = dict(q, t0_p1=t0)
        return -log_likelihood(with_the_best_linear_parameters(trial, gaia, rvs), gaia, rvs)

    grid = np.linspace(2458150., 2458150. + q['P_p1'], 60)
    best = grid[np.argmin([cost(t0) for t0 in grid])]
    t0 = minimize_scalar(cost, bounds=(best - 10., best + 10.), method='bounded').x
    return with_the_best_linear_parameters(dict(q, t0_p1=round(float(t0), 2)), gaia, rvs)


def other_side(q):
    """The orbit that looks the same on the sky: the nodes exchanged, and the transit at the other conjunction."""
    e, w = q['ecc_p1'], np.radians(q['omega_p1'])

    def mean_anomaly(f):
        E = 2. * np.arctan(np.sqrt((1. - e) / (1. + e)) * np.tan(f / 2.))
        return E - e * np.sin(E)

    shift = (mean_anomaly(-np.pi / 2. - w) - mean_anomaly(np.pi / 2. - w)) / (2. * np.pi) % 1.
    return dict(q, t0_p1=float(q['t0_p1'] + shift * q['P_p1']), omega_p1=(q['omega_p1'] + 180.) % 360.,
                Omega_p1=(q['Omega_p1'] + 180.) % 360.)


def vectors(gaia, rvs):
    """{name: (parameters, are the radial velocities fitted too?)}"""
    jitter = {'sigma_w_Gaia': 0.019}
    rv_jitters = {'sigma_w_' + name: 10. for name in INSTRUMENTS}
    # A star without planets, with the jitter that this model needs (docs/tutorials/astrometryfits.rst):
    out = {'no planet': (with_the_best_linear_parameters({'sigma_w_Gaia': 0.122}, gaia), False)}
    solution = with_the_best_transit_time(dict(jitter, **ASTROMETRY), gaia)
    out['astrometry'] = solution, False
    out['astrometry, other side'] = other_side(solution), False
    joint = with_the_best_transit_time(dict(jitter, **rv_jitters, **JOINT), gaia, rvs)
    out['joint'] = joint, True
    out['joint, other side'] = other_side(joint), True
    out['joint, alphastar free'] = dict(joint, alphastar_p1=0.24), True
    for name, change in {'circular, counterclockwise': dict(ecc_p1=0., omega_p1=90., cosi_p1=0.5),
                         'e = 0.95, clockwise': dict(ecc_p1=0.95, cosi_p1=-0.5),
                         'e = 0.7, close to face-on': dict(ecc_p1=0.7, cosi_p1=0.95),
                         'edge-on': dict(cosi_p1=0.)}.items():
        out[name] = with_the_best_linear_parameters(dict(solution, **change), gaia), False
    random = np.random.RandomState(SEED)
    while sum(name.startswith('random') for name in out) < N_RANDOM:
        q = {name: float(random.uniform(*limits)) for name, limits in UNIFORM.items()}
        q.update({name: float(np.exp(random.uniform(*np.log(limits)))) for name, limits in LOGUNIFORM.items()})
        # juliet rejects unbound orbits:
        if q['secosomega_p1']**2 + q['sesinomega_p1']**2 < 1.:
            out['random {}'.format(sum(name.startswith('random') for name in out))] = q, True
    return out


def main():
    gaia, rvs = read_data()
    stored = {}
    for name, (q, joint) in vectors(gaia, rvs).items():
        stored[name] = {'parameters': q, 'astrometry': predict(astrometry(q, gaia)).tolist(),
                        'log_likelihood': log_likelihood(q, gaia, rvs if joint else None)}
        if joint:
            # In the order of time, as the models of kepmodel:
            stored[name]['velocities'] = {key: predict(model).tolist() for key, model in velocities(q, rvs).items()}
        print('{:<28} {:.6f}'.format(name, stored[name]['log_likelihood']))
    versions = {name: version(name) for name in ('kepmodel', 'kepderiv', 'spleaf', 'numpy', 'scipy')}
    OUT.write_text(json.dumps({'made_with': versions, 'vectors': stored}, indent=1) + '\n')


if __name__ == '__main__':
    main()
