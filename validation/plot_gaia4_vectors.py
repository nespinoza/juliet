"""
Plots juliet against kepmodel for the vectors of validation/data/gaia-4/reference_vectors.json, to check them by eye.

    pip install kepmodel==1.0.9 kepderiv==1.0.10 spleaf==2.1.20
    python validation/plot_gaia4_vectors.py [folder]

The plots go to validation/data/gaia-4 by default:

- vectors_differences.png: the largest difference of each vector, and the limits of tests/scientific/test_gaia4_vectors.py.
- vectors_orbits.png: the orbits of the star on the sky.
- vectors_data.png: the data of Gaia-4 with the published orbit, the residuals and the difference between the two codes.
- vectors_errors.png: the differences that a wrong convention makes, to see that the test would find it.

kepmodel is called with the functions of validation/make_gaia4_vectors.py, and juliet with its public functions.
"""
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests'), str(ROOT / 'validation')]
import juliet
import make_gaia4_vectors as other
from contract.helpers import fit_without_sampling, free_vector
from scientific.test_gaia4_vectors import LN_LIKELIHOOD, LN_LIKELIHOOD_REL, MODEL_MAS, MODEL_MS, VECTORS

BLUE, ORANGE, INK, MUTED = '#2a78d6', '#eb6834', '#222222', '#777777'
INSTRUMENTS = {'HPF': 'o', 'NEID': 's', 'FIES': '^'}
RVS = str(ROOT / 'docs' / 'tutorials' / 'gaia4_rvs.dat')
PLANET = [name for name in VECTORS if name != 'no planet']


def differences(gaia):
    """For each vector: the largest difference of the astrometry (mas) and of the velocities (m/s), and the one of ln L."""
    out = {}
    for name, expected in VECTORS.items():
        q = expected['parameters']
        astrometry = np.max(np.abs(gaia.evaluate('Gaia', q) - expected['astrometry']))
        rvs = {'rvfilename': RVS} if 'velocities' in expected else {}
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            results = fit_without_sampling(q, folder + '/', extra_loglikelihood=gaia, **rvs)
            lnL = abs(results.loglike(free_vector(results, q)) - expected['log_likelihood'])
        velocities = [np.max(np.abs(results.rv.evaluate(key, t=np.sort(results.data.times_rv[key]), parameter_values=q) - values))
                      for key, values in expected.get('velocities', {}).items()]
        out[name] = astrometry, max(velocities) if velocities else np.nan, lnL
    return out


def plot_differences(gaia, path):
    values = np.array(list(differences(gaia).values()))
    lnL_limits = [max(LN_LIKELIHOOD, LN_LIKELIHOOD_REL * abs(v['log_likelihood'])) for v in VECTORS.values()]
    panels = [('Astrometry (mas)', [MODEL_MAS] * len(VECTORS)), ('Radial velocity (m/s)', [MODEL_MS] * len(VECTORS)),
              ('ln L', lnL_limits)]
    y = np.arange(len(VECTORS))
    figure, axes = plt.subplots(1, 3, figsize=(12, 8), sharey=True, layout='constrained')
    for axis, (title, limits), column in zip(axes, panels, values.T):
        floor = 10.**np.floor(np.log10(np.min(column[column > 0.])) - 1.)
        zero = column == 0.
        axis.scatter(column[~zero], y[~zero], s=36, color=BLUE, zorder=3, label='largest difference')
        if zero.any():
            axis.scatter(np.full(zero.sum(), floor), y[zero], s=36, facecolor='white', edgecolor=BLUE, zorder=3, label='exactly zero')
        axis.scatter(limits, y, marker='|', s=90, color=ORANGE, linewidth=2., zorder=3, label='limit of the test')
        axis.set_xscale('log')
        axis.set_xlabel('|juliet - kepmodel|: ' + title)
    axes[0].set_yticks(y, list(VECTORS))
    axes[0].invert_yaxis()
    for i in y[np.isnan(values[:, 1])]:
        axes[1].text(0.5, i, 'no velocities', transform=axes[1].get_yaxis_transform(), ha='center', va='center', color=MUTED, fontsize=8)
    handles = {label: handle for axis in axes for handle, label in zip(*axis.get_legend_handles_labels())}
    figure.legend(handles.values(), handles, loc='outside upper center', ncols=3, frameon=False)
    figure.savefig(path, dpi=130)
    return dict(zip(VECTORS, values))


def sky(gaia, q, t):
    """The orbit of the star (east, north) with each code. kepmodel's comes from scans to the east and to the north."""
    alone = dict(q, dra_Gaia=0., ddec_Gaia=0., pmra=0., pmdec=0.)
    scan = np.zeros(len(t)), np.ones(len(t))
    kepmodel = [other.predict(other.astrometry(alone, (t, *scan, np.full(len(t), angle), scan[0]))) for angle in (90., 0.)]
    return np.array(gaia.orbit(t, parameter_values=q)), np.array(kepmodel)


def plot_orbits(gaia, path):
    names = [name for name in PLANET if not name.startswith('random')]
    figure, axes = plt.subplots(3, 3, figsize=(11, 11.5), layout='constrained')
    for axis, name in zip(axes.flat, names):
        q = VECTORS[name]['parameters']
        t = q['t0_p1'] + q['P_p1'] * np.linspace(0., 1., 4001)
        juliet_, kepmodel = sky(gaia, q, t)
        axis.plot(*juliet_, color=BLUE, alpha=0.45, linewidth=6., label='juliet')
        axis.plot(*kepmodel, color=INK, linestyle='--', linewidth=1.3, label='kepmodel')
        axis.scatter(*juliet_[:, 0], s=110, color=BLUE, zorder=3, label='juliet, at t0_p1')
        axis.scatter(*kepmodel[:, 0], s=25, marker='x', color='white', zorder=4)
        # The direction of the motion, a tenth of an orbit after t0_p1:
        axis.annotate('', juliet_[:, 420], juliet_[:, 400], arrowprops=dict(arrowstyle='-|>', color=ORANGE, mutation_scale=22))
        axis.plot(0., 0., '+', color=MUTED, markersize=10, label='barycenter')
        axis.set_title('{}\nlargest difference: {:.0e} mas'.format(name, np.max(np.abs(juliet_ - kepmodel))), fontsize=10)
        axis.set_aspect('equal', adjustable='datalim')
        axis.invert_xaxis()
        axis.set_xlabel('East (mas)')
        axis.set_ylabel('North (mas)')
    figure.legend(*axes.flat[0].get_legend_handles_labels(), loc='outside upper center', ncols=4, frameon=False)
    figure.savefig(path, dpi=110)


def plot_data(gaia, path):
    expected = VECTORS['joint']
    q = expected['parameters']
    data, rvs = other.read_data()
    t, abscissa, err, angle, factor = data
    # Without the position, the proper motion and the parallax, that are the same for both codes:
    star = other.predict(other.astrometry({name: value for name, value in q.items() if not name.endswith('_p1')}, data))
    figure, axes = plt.subplots(3, 2, figsize=(13, 9), sharex='col', layout='constrained', height_ratios=[3, 1.4, 1.4])
    model = gaia.evaluate('Gaia', q)
    left, right = axes.T
    years = 2000. + (t - 2451545.) / 365.25
    left[0].errorbar(years, abscissa - star, err, fmt='.', color=MUTED, label='Gaia')
    left[0].scatter(years, model - star, s=55, facecolor='none', edgecolor=BLUE, linewidth=1.5, zorder=3, label='juliet')
    left[0].scatter(years, np.array(expected['astrometry']) - star, s=22, marker='x', color=INK, zorder=4, label='kepmodel')
    left[0].set_ylabel('Orbit along the scan (mas)')
    left[1].errorbar(years, abscissa - model, np.hypot(err, q['sigma_w_Gaia']), fmt='.', color=MUTED)
    left[1].set_ylabel('Data - juliet\n(mas)')
    left[2].plot(years, (model - expected['astrometry']) * 1e12, '.', color=BLUE)
    left[2].set_ylabel('juliet - kepmodel\n(1e-12 mas)')
    left[2].set_xlabel('Year')

    with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
        results = fit_without_sampling(q, folder + '/', extra_loglikelihood=gaia, rvfilename=RVS)

        def velocity(name, times):
            return results.rv.evaluate(name, t=times, parameter_values=q)

        first, last = min(t.min() for t, _, _ in rvs.values()), max(t.max() for t, _, _ in rvs.values())
        times = np.linspace(first - 60., last + 60., 1500)
        smooth = velocity('HPF', times) - q['mu_HPF']
        model_other = other.predict(other.velocities(q, {'HPF': (times, 0. * times, 0. * times + 1.)})['HPF']) - q['mu_HPF']
        right[0].plot(times - 2460000., smooth, color=BLUE, alpha=0.45, linewidth=6., label='juliet')
        right[0].plot(times - 2460000., model_other, color=INK, linestyle='--', linewidth=1.3, label='kepmodel')
        for name, marker in INSTRUMENTS.items():
            order = np.argsort(rvs[name][0])
            t, rv, err = rvs[name][:, order]
            model, total = velocity(name, t), np.hypot(err, q['sigma_w_' + name])
            x = t - 2460000.
            right[0].errorbar(x, rv - q['mu_' + name], total, fmt=marker, color=INK, markerfacecolor='white', zorder=3, label=name)
            right[1].errorbar(x, rv - model, total, fmt=marker, color=INK, markerfacecolor='white')
            right[2].plot(x, (model - expected['velocities'][name]) * 1e9, marker, color=BLUE)
    right[0].set_ylabel('Radial velocity (m/s)')
    right[1].set_ylabel('Data - juliet\n(m/s)')
    right[2].set_ylabel('juliet - kepmodel\n(1e-9 m/s)')
    right[2].set_xlabel('BJD - 2460000')
    for axis in axes[1:].flat:
        axis.axhline(0., color=MUTED, linewidth=0.8, zorder=0)
    for axis in axes[0]:
        axis.legend(frameon=False, ncols=5, loc='lower center', bbox_to_anchor=(0.5, 1.))
    figure.savefig(path, dpi=120)


def with_error(q, error):
    """The parameters that make juliet calculate the orbit as if its code had that error. None if it doesn't affect this vector."""
    q = dict(q)
    if error == 'sign of cos(i)':
        q['cosi_p1'] *= -1.
    elif error == 'sign of the node':
        q['Omega_p1'] *= -1.
    elif error == 'omega of the planet':
        if 'omega_p1' in q:
            q['omega_p1'] += 180.
        else:
            q.update({name: -q[name] for name in ('secosomega_p1', 'sesinomega_p1')})
    elif error == 'K without the eccentricity':
        if 'alphastar_p1' in q:
            return None
        ecc = q['ecc_p1'] if 'ecc_p1' in q else q['secosomega_p1']**2 + q['sesinomega_p1']**2
        q['K_p1'] *= 1. / np.sqrt(1. - ecc**2)
    elif error == 'size of the orbit, 1 part in 1e6':
        q['alphastar_p1' if 'alphastar_p1' in q else 'K_p1'] *= 1. + 1e-6
    return q


def plot_errors(gaia, path):
    errors = ['juliet as it is', 'size of the orbit, 1 part in 1e6', 'K without the eccentricity', 'sign of cos(i)',
              'sign of the node', 'omega of the planet']
    figure, axis = plt.subplots(figsize=(10, 5), layout='constrained')
    counts = {}
    for i, error in enumerate(errors):
        size = []
        for name in PLANET:
            q = with_error(VECTORS[name]['parameters'], error)
            size.append(np.nan if q is None else np.max(np.abs(gaia.evaluate('Gaia', q) - VECTORS[name]['astrometry'])))
        size, jitter = np.array(size), np.linspace(-0.22, 0.22, len(size))
        found = size > MODEL_MAS
        counts[error] = int(found.sum())
        axis.scatter(size[found], (i + jitter)[found], s=30, color=ORANGE, label='outside the limit' if i == 1 else None)
        axis.scatter(size[~found], (i + jitter)[~found], s=30, facecolor='white', edgecolor=BLUE,
                     label='inside the limit' if i == 0 else None)
        if np.isnan(size).any():
            axis.text(1e-13, i, '{} vectors are not affected'.format(np.isnan(size).sum()), va='center', color=MUTED, fontsize=9)
    axis.axvline(MODEL_MAS, color=INK, linestyle='--', linewidth=1., label='limit of the test')
    axis.set_yticks(range(len(errors)), ['{}\n({} of {} vectors find it)'.format(error, counts[error], len(VECTORS)) if i else error
                                       for i, error in enumerate(errors)])
    axis.invert_yaxis()
    axis.set_xscale('log')
    axis.set_xlabel('Largest |juliet - kepmodel| of each vector: astrometry (mas)')
    figure.legend(loc='outside upper center', ncols=3, frameon=False)
    figure.savefig(path, dpi=130)
    return counts


def main(folder):
    data, _ = other.read_data()
    gaia = juliet.astrometry_likelihood(*data)
    largest = np.nanmax(list(plot_differences(gaia, folder / 'vectors_differences.png').values()), axis=0)
    print('Largest differences: {:.1e} mas, {:.1e} m/s, {:.1e} in ln L'.format(*largest))
    plot_orbits(gaia, folder / 'vectors_orbits.png')
    plot_data(gaia, folder / 'vectors_data.png')
    print('Vectors that find each error:', plot_errors(gaia, folder / 'vectors_errors.png'))


if __name__ == '__main__':
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else other.OUT.parent)
