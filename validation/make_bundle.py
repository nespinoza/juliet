"""
Turns a finished reference fit into its bundle (section 5.5 of docs/dev/refactoring/fable_claude_refactoring.md).

validation/run_reference.py calls this after each fit. It can also rebuild a bundle from the fit left in the scratch
directory, without refitting, for example after a crash while bundling or after a change to this script:

    python validation/make_bundle.py --reference ref-2.2.10 --dataset R3 --scratch /data/juliet-scratch

A bundle is validation/references/<reference>/<run>/, where a run is a dataset fitted one way (validation/settings.py):

    summary.json    medians and 68% intervals, lnZ, settings, seed, run time, versions, input checksums
                    and, for a dataset with two peaks (catalog.MODES), each peak's weight and its own medians and intervals;
                    for a dataset of catalog.DERIVED, other quantities (such as the mass of the planet), and its residuals
    posteriors.dat  the file juliet writes, unchanged
    priors.dat      the prior file juliet writes, unchanged
    samples.npz     up to 1000 equally weighted posterior samples: names, free, values (samples x names), loglike
    replay.npz      200 of those with their log-likelihoods, and evaluate() at the posterior median
    model.npz       per instrument, keys '<lc, rv or astrometry>/<instrument>/...': the median model, its 68% band
                    and its components at the data times (t), the residuals, and where juliet can evaluate one the model on a dense grid,
                    np.linspace(*grid/range). summary.json's model_errors says what juliet could not evaluate.
    plots/*.png     data, model and residuals per instrument; phase-folded data per planet (a transit zoomed in, in
                    hours from mid-transit); a corner plot

The runs with other samplers (R3@multinest and so on) have light bundles: summary.json, posteriors.dat, priors.dat and
samples.npz only.

Only juliet's public API as it exists in 2.2.10 is used, so that this runs unchanged on every later version. (The astrometry
needs 2.3.0.)
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import traceback
from importlib import metadata
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from catalog import DERIVED, MODES, arguments  # noqa: E402
from settings import RUN_IDS, dataset_of  # noqa: E402

REFERENCES = HERE / 'references'
# Size budget (decision D2), in bytes:
BUDGET_FIT = 1_000_000
BUDGET_REFERENCE = 15_000_000
BUDGET_ALL = 100_000_000

NSAMPLES = 1000
NREPLAY = 200
NGRID = 2000
THINNING_SEED = 0
DEPENDENCIES = ['numpy', 'scipy', 'batman-package', 'dynesty', 'emcee', 'ultranest', 'pymultinest', 'zeus-mcmc',
                'celerite', 'george', 'catwoman', 'astropy', 'matplotlib']
# The data of juliet.astrometry_likelihood:
ASTROMETRY = ('t', 'abscissa', 'err', 'scan_angle', 'parallax_factor')
# Parameters drawn in the corner plot, by the part of their name before the first underscore:
PHYSICAL = ('P', 't0', 'r1', 'r2', 'p', 'b', 'a', 'rho', 'K', 'ecc', 'omega', 'fp', 'T', 'dt', 'phaseoffset',
            'secosomega', 'sesinomega', 'cosi', 'Omega', 'alphastar')
MAX_CORNER = 8
# Above this many points, plots show the data binned to this many points, without error bars:
MAX_ERRORBARS = 500


# ---------------------------------------------------------------- Where things are
def scratch_folder(scratch, reference, name, repeat):
    return Path(scratch).resolve() / reference / name / 'run-{}'.format(repeat)


def bundle_folder(references, reference, name):
    return Path(references) / reference / name


def folder_size(folder):
    folder = Path(folder)
    return sum(path.stat().st_size for path in folder.rglob('*') if path.is_file()) if folder.exists() else 0


# ---------------------------------------------------------------- What was run, and with what
def sha256_of_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def input_checksums(load_kwargs):
    """sha256 of every input file, array and prior dictionary given to juliet.load."""
    out = {}
    for key, value in sorted(load_kwargs.items()):
        if isinstance(value, str) and os.path.isfile(value):
            out[key] = sha256_of_file(value)
        elif isinstance(value, dict) and key != 'priors':
            digest = hashlib.sha256()
            for instrument in sorted(value):
                array = np.ascontiguousarray(value[instrument])
                digest.update(instrument.encode() + str(array.dtype).encode() + array.tobytes())
            out[key] = digest.hexdigest()
        elif key == 'extra_loglikelihood':
            # (The astrometry. No dataset has another one.)
            digest = hashlib.sha256(repr(float(value.reference_epoch)).encode())
            for name in ASTROMETRY:
                for instrument in sorted(value.inames):
                    digest.update(instrument.encode() + getattr(value, name)[instrument].tobytes())
            out[key] = digest.hexdigest()
        elif key == 'priors' and isinstance(value, dict):
            out[key] = hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()
    return out


def juliet_commit():
    """The commit juliet was installed from, when that can be known; None for a release from PyPI."""
    import juliet
    try:
        text = metadata.distribution('juliet').read_text('direct_url.json')
        commit = json.loads(text).get('vcs_info', {}).get('commit_id') if text else None
        if commit:
            return commit
    except Exception:
        pass
    folder = Path(juliet.__file__).resolve().parent
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=folder, capture_output=True, text=True, check=True)
        dirty = subprocess.run(['git', 'status', '--porcelain', '--', '.'], cwd=folder, capture_output=True, text=True)
        return commit.stdout.strip() + ('-dirty' if dirty.stdout.strip() else '')
    except Exception:
        return None


def multinest_version():
    """The MultiNest library's version: pymultinest is only its Python interface. Known when it came from conda."""
    found = sorted(Path(sys.prefix, 'conda-meta').glob('multinest-*.json'))
    return json.loads(found[-1].read_text()).get('version') if found else None


def environment():
    import juliet
    versions = {}
    for name in DEPENDENCIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    versions['multinest'] = multinest_version()
    return {'juliet': {'version': juliet.__version__, 'commit': juliet_commit(), 'file': juliet.__file__},
            'dependencies': versions, 'python': platform.python_version(), 'platform': platform.platform()}


# ---------------------------------------------------------------- Reading a finished fit
@contextlib.contextmanager
def quiet():
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def load_fit(name, out_folder, run_settings):
    """The juliet.fit object of a finished fit, read from its out_folder. Doesn't sample."""
    import juliet
    out_folder = str(out_folder).rstrip('/') + '/'
    if not any(Path(out_folder).glob('*posteriors.pkl')):
        raise FileNotFoundError('No finished fit in ' + out_folder)
    load_kwargs, fit_kwargs = arguments(dataset_of(name))
    with quiet():
        dataset = juliet.load(out_folder=out_folder, **load_kwargs)
        return dataset.fit(sampler=run_settings['sampler'], n_live_points=run_settings['n_live_points'],
                           **run_settings.get('sampler_kwargs', {}), **fit_kwargs)


def posterior_names(posterior_samples):
    return [name for name in posterior_samples if name not in ('unnamed', 'loglike')]


def thinned_indices(n, size, seed=THINNING_SEED):
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=min(n, size), replace=False))


def take(posterior_samples, indices):
    """posterior_samples (juliet's dictionary) restricted to some samples."""
    return {name: np.asarray(values)[indices] for name, values in posterior_samples.items()}


def interval(values):
    low, median, high = np.percentile(values, [15.865525393145707, 50., 84.13447460685429])
    return {'median': float(median), 'upper': float(high - median), 'lower': float(median - low)}


# A peak with fewer samples than this gets its weight but no intervals:
MIN_MODE_SAMPLES = 20


def parameter_rows(samples, free, keep=slice(None)):
    return {name: dict(interval(np.asarray(samples[name], dtype=float)[keep]), free=name in free)
            for name in posterior_names(samples)}


def modes(samples, free, dataset):
    """{peak name: {'weight', 'nsamples', 'parameters'}} for a dataset of catalog.MODES, plus 'elsewhere' (weight and
    count only) for the samples in none of the peaks; None for the other datasets."""
    if dataset not in MODES or MODES[dataset][0] not in samples:
        return None
    parameter, peaks = MODES[dataset]
    values = np.asarray(samples[parameter], dtype=float)
    out, outside = {}, np.ones(len(values), dtype=bool)
    for name, (low, high) in peaks.items():
        keep = (values >= low) & (values < high)
        outside &= ~keep
        out[name] = {'weight': float(keep.mean()), 'nsamples': int(keep.sum()),
                     'parameters': parameter_rows(samples, free, keep) if keep.sum() >= MIN_MODE_SAMPLES else None}
    out['elsewhere'] = {'weight': float(outside.mean()), 'nsamples': int(outside.sum()), 'parameters': None}
    return out


def summarize(results, dataset=None):
    samples = results.posteriors['posterior_samples']
    free = set(results.paramnames)
    # An MCMC sampler has no evidence:
    lnZ, lnZerr = results.posteriors.get('lnZ'), results.posteriors.get('lnZerr')
    out = {'parameters': parameter_rows(samples, free), 'lnZ': None if lnZ is None else float(lnZ),
           'lnZerr': None if lnZerr is None else float(lnZerr), 'nposterior': int(len(samples['loglike']))}
    found = modes(samples, free, dataset)
    if found is not None:
        out['modes'] = found
    if dataset in DERIVED:
        out['derived'] = {name: interval(values) for name, values in DERIVED[dataset](samples).items()}
    return out


def residual_rows(results, arrays):
    """Per instrument: the number of points, chi^2 and the largest residual in units of its error, with the median jitter (in
    the units of the data) added to the errors."""
    samples, out = results.posteriors['posterior_samples'], {}
    for kind, instrument, _, data in models(results):
        key = '{}/{}'.format(kind, instrument)
        if key + '/residuals' in arrays and kind != 'lc':
            jitter = float(np.median(samples.get('sigma_w_' + instrument, 0.)))
            scaled = arrays[key + '/residuals'] / np.hypot(data['yerr'], jitter)
            out[key] = {'points': len(scaled), 'chi2': float(np.sum(scaled ** 2)), 'jitter': jitter,
                        'largest': float(np.max(np.abs(scaled)))}
    return out


# ---------------------------------------------------------------- Models
def models(results):
    """[(kind, instrument, juliet model object, data dictionary)] for every instrument of the fit."""
    out = []
    for kind in ('lc', 'rv'):
        if getattr(results.data, 't_' + kind) is None:
            continue
        model = getattr(results, kind)
        for instrument in getattr(results.data, 'inames_' + kind):
            out.append((kind, instrument, model, {
                't': np.asarray(getattr(results.data, 'times_' + kind)[instrument], dtype=float),
                'y': np.asarray(getattr(results.data, 'data_' + kind)[instrument], dtype=float),
                'yerr': np.asarray(getattr(results.data, 'errors_' + kind)[instrument], dtype=float)}))
    astrometry = getattr(results, 'astrometry', None)
    if astrometry is not None:
        for instrument in astrometry.inames:
            out.append(('astrometry', instrument, astrometry, {
                't': astrometry.t[instrument], 'y': astrometry.abscissa[instrument], 'yerr': astrometry.err[instrument]}))
    return out


def component_arrays(components, instrument):
    """juliet's components dictionary, flattened: global models give some components per instrument."""
    out = {}
    for name, value in (components or {}).items():
        if isinstance(value, dict):
            value = value.get(instrument)
        if value is not None and np.ndim(value) >= 1:
            out[name] = np.asarray(value, dtype=float)
    return out


def median_parameters(posterior_samples):
    return {name: np.array([np.median(np.asarray(posterior_samples[name], dtype=float))])
            for name in posterior_names(posterior_samples)}


def evaluate_at_median(model, instrument, median):
    with quiet():
        return np.asarray(model.evaluate(instrument, parameter_values=median, all_samples=True), dtype=float)


def rv_planet_components(model, instrument, median):
    """Each planet's RV signal at the median, as the model with only that planet minus the model with none."""
    amplitudes = [name for name in median if name.startswith('K_p')]
    without = dict(median, **{name: np.zeros(1) for name in amplitudes})
    try:
        baseline = evaluate_at_median(model, instrument, without)
        return {name[2:]: evaluate_at_median(model, instrument, dict(without, **{name: median[name]})) - baseline
                for name in amplitudes}
    except Exception:
        return {}


def grid_arguments(results, kind, instrument, model, t):
    """Keyword arguments to evaluate the model on a dense grid of times, or the reason it can't be."""
    if kind == 'astrometry':
        return None, 'the scan angles and the parallax factors are only known at the data times'
    has_lm = bool(getattr(model, 'lm_boolean', {}).get(instrument, False))
    if has_lm:
        return None, 'the model has a linear model, whose regressors are only known at the data times'
    if model.global_model:
        has_gp = model.dictionary['global_model'].get('GPDetrend', False)
    else:
        has_gp = model.dictionary[instrument].get('GPDetrend', False)
    if not has_gp:
        return {}, None
    if model.global_model:
        return None, 'a global GP is evaluated on all instruments at once'
    regressors = (getattr(results.data, 'GP_{}_arguments'.format(kind)) or {}).get(instrument)
    if regressors is not None and np.array_equal(np.ravel(regressors), t):
        return {'GPregressors': None}, None
    return None, 'the GP regressors are not the times'


def model_arrays(results, thinned):
    """(arrays for model.npz, arrays at the median for replay.npz, errors), using the thinned samples."""
    arrays, at_median, errors = {}, {}, {}
    median = median_parameters(thinned)
    for kind, instrument, model, data in models(results):
        key = '{}/{}/'.format(kind, instrument)
        try:
            at_median[key + 'median_model'] = evaluate_at_median(model, instrument, median)
        except Exception as error:
            errors[key + 'median_model'] = repr(error)
        try:
            with quiet():
                if kind == 'astrometry':
                    samples = {'parameter_values': thinned}
                else:
                    samples = {}
                    model.set_posterior_samples(thinned)
                try:
                    median_model, upper, lower, components = model.evaluate(instrument, all_samples=True,
                                                                            return_err=True, return_components=True,
                                                                            **samples)
                except Exception as error:
                    # juliet 2.2.10 can't return the components of RV models (tests/contract/test_evaluate_matrix.py):
                    errors[key + 'components'] = repr(error)
                    components = {}
                    median_model, upper, lower = model.evaluate(instrument, all_samples=True, return_err=True, **samples)
            arrays.update({key + 't': data['t'], key + 'median': median_model, key + 'upper': upper,
                           key + 'lower': lower, key + 'residuals': data['y'] - median_model})
            if not components and kind == 'rv':
                components = rv_planet_components(model, instrument, median)
            for name, value in component_arrays(components, instrument).items():
                if value.shape == data['t'].shape:
                    arrays[key + 'component/' + name] = value
        except Exception as error:
            errors[key + 'model'] = repr(error)
            continue
        grid_kwargs, reason = grid_arguments(results, kind, instrument, model, data['t'])
        if grid_kwargs is None:
            errors[key + 'grid'] = 'not evaluated: ' + reason
            continue
        grid = np.linspace(data['t'].min(), data['t'].max(), NGRID)
        if 'GPregressors' in grid_kwargs:
            grid_kwargs['GPregressors'] = grid
        try:
            with quiet():
                median_grid, upper_grid, lower_grid = model.evaluate(instrument, t=grid, all_samples=True,
                                                                     return_err=True, **grid_kwargs)
            # The grid is np.linspace(*range): its start, stop and number of points.
            arrays.update({key + 'grid/range': np.array([grid[0], grid[-1], NGRID]), key + 'grid/median': median_grid,
                           key + 'grid/upper': upper_grid, key + 'grid/lower': lower_grid})
        except Exception as error:
            errors[key + 'grid'] = repr(error)
    return arrays, at_median, errors


# ---------------------------------------------------------------- Plots (plain matplotlib until phase 8)
def planets(parameters):
    """{planet number: (P, t0)} from the posterior medians."""
    out = {}
    for name in parameters:
        if name.startswith('P_p') and 't0_' + name[2:] in parameters:
            out[name[2:]] = (parameters[name]['median'], parameters['t0_' + name[2:]]['median'])
    return out


def binned(x, y, nbins=MAX_ERRORBARS):
    """Means of y in nbins equal ranges of x when there are more points than that, else x and y."""
    if len(x) <= nbins:
        return x, y
    edges = np.linspace(np.min(x), np.max(x), nbins + 1)
    index = np.clip(np.digitize(x, edges) - 1, 0, nbins - 1)
    counts = np.bincount(index, minlength=nbins)
    keep = counts > 0
    return (np.bincount(index, x, nbins)[keep] / counts[keep], np.bincount(index, y, nbins)[keep] / counts[keep])


def draw_plots(folder, results, arrays, summary):
    """Per instrument: data, model and residuals against time. Per kind of data and planet: the phase-folded data of
    every instrument, with the other components removed, and residuals: a transit zoomed in hours (lc_phase_pN.png),
    with the whole phase too when the light curve has more than the transit (lc_phase_pN_full.png)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    phased = {}
    for kind, instrument, _, data in models(results):
        key = '{}/{}/'.format(kind, instrument)
        if key + 'median' not in arrays:
            continue
        figure, (top, bottom) = plt.subplots(2, 1, figsize=(8, 4.5), sharex=True, gridspec_kw={'height_ratios': [3, 1]})
        if len(data['t']) <= MAX_ERRORBARS:
            top.errorbar(data['t'], data['y'], data['yerr'], fmt='.', ms=3, color='0.6', elinewidth=0.5, zorder=1)
        else:
            top.plot(*binned(data['t'], data['y']), '.', ms=2, color='0.5', zorder=1)
        if key + 'grid/range' in arrays:
            start, stop, n = arrays[key + 'grid/range']
            top.plot(np.linspace(start, stop, int(n)), arrays[key + 'grid/median'], color='C0', lw=0.8, zorder=3)
        else:
            top.plot(data['t'], arrays[key + 'median'], '.', ms=1, color='C0', zorder=2)
        bottom.plot(*binned(data['t'], arrays[key + 'residuals']), '.', ms=2, color='0.4')
        bottom.axhline(0., color='C0', lw=0.8)
        top.set_title('{} {}: {}'.format(summary['dataset'], kind, instrument))
        bottom.set_xlabel('Time')
        figure.tight_layout()
        figure.savefig(folder / '{}_{}_time.png'.format(kind, instrument), dpi=100)
        plt.close(figure)
        for number in planets(summary['parameters']):
            component = arrays.get(key + 'component/' + number)
            # (Along the scans, the orbit on the sky is not a function of the phase only.)
            if component is not None and kind != 'astrometry':
                phased.setdefault((kind, number), []).append((instrument, data, data['y'] - arrays[key + 'median']
                                                              + component, component))
    ephemerides = planets(summary['parameters'])
    for (kind, number), rows in phased.items():
        period, t0 = ephemerides[number]
        window, outside = transit_window(rows, period, t0) if kind == 'lc' else (None, True)
        title = '{} {}: planet {}'.format(summary['dataset'], kind, number)
        if window:
            # The transit in hours from mid-transit, over three durations and unbinned: residuals of zero in transit
            # mean that the rest of the model (a GP, say) took the transit's place.
            phase_plot(plt, rows, period, t0, window, title, folder / '{}_phase_{}.png'.format(kind, number))
        if outside or not window:
            # The whole phase: RVs, and light curves with an eclipse or a phase curve.
            phase_plot(plt, rows, period, t0, None, title, folder / '{}_phase_{}{}.png'.format(
                kind, number, '_full' if window else ''))
    draw_corner(folder / 'corner.png', results, summary, plt)
    if getattr(results, 'astrometry', None) is not None:
        for number in ephemerides:
            if 'Omega_' + number in summary['parameters']:
                draw_orbit(folder / 'astrometry_orbit_{}.png'.format(number), results, arrays, summary, number, plt)


def draw_orbit(path, results, arrays, summary, number, plt):
    """The star's orbit on the sky due to one planet: 50 samples, the median, and the data. Each measurement is drawn where the
    star was at that time, plus its residual along the scan, which is the only direction in which Gaia measures."""
    astrometry, planet = results.astrometry, int(number[1:])
    period, t0 = planets(summary['parameters'])[number]
    times = np.linspace(t0, t0 + period, 300)
    figure, axis = plt.subplots(figsize=(6, 6))
    with quiet():
        orbits, _ = astrometry.orbit(times, planet=planet, nsamples=50, return_samples=True)
        axis.plot(*astrometry.orbit(times, planet=planet), color='k', lw=1.5, zorder=3)
    for orbit in orbits:
        axis.plot(orbit[0], orbit[1], color='0.6', lw=0.5, alpha=0.4, zorder=1)
    for index, instrument in enumerate(astrometry.inames):
        angle = np.radians(astrometry.scan_angle[instrument])
        with quiet():
            x, y = astrometry.orbit(astrometry.t[instrument], planet=planet)
        residuals = arrays['astrometry/{}/residuals'.format(instrument)]
        x, y = x + residuals * np.sin(angle), y + residuals * np.cos(angle)
        dx, dy = astrometry.err[instrument] * np.sin(angle), astrometry.err[instrument] * np.cos(angle)
        axis.plot([x - dx, x + dx], [y - dy, y + dy], color='C{}'.format(index), lw=0.8, alpha=0.6, zorder=2)
        axis.plot(x, y, '.', ms=4, color='C{}'.format(index), label=instrument, zorder=4)
    axis.plot(0., 0., '+', color='k', ms=10)
    axis.set_aspect('equal', adjustable='datalim')
    axis.invert_xaxis()
    axis.set_xlabel('Towards the east (mas)')
    axis.set_ylabel('Towards the north (mas)')
    axis.set_title('{}: orbit of the star, planet {}'.format(summary['dataset'], number))
    axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=100)
    plt.close(figure)


def transit_window(rows, period, t0):
    """(half-width in hours of the transit's phase plot, whether the component also varies away from the transit).
    The half-width is 1.5 times the transit's duration, read off the transit component; None when it has no dip."""
    longest, outside = 0., False
    for _, data, _, component in rows:
        depth = np.max(component) - np.min(component)
        if not depth > 0:
            continue
        hours = (((data['t'] - t0) / period + 0.5) % 1. - 0.5) * period * 24.
        near = np.abs(hours) < 0.25 * period * 24.
        inside = (component < np.max(component) - 0.01 * depth) & near
        if inside.any():
            longest = max(longest, 2. * np.max(np.abs(hours[inside])))
        far = ~near
        outside |= bool(far.any() and np.ptp(component[far]) > 0.01 * depth)
    return (1.5 * longest, outside) if longest > 0 else (None, True)


def phase_plot(plt, rows, period, t0, window, title, path):
    """Phase-folded data with the other components removed, the planet's component, and the residuals below."""
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(7, 5), sharex=True, gridspec_kw={'height_ratios': [3, 1]})
    for index, (instrument, data, detrended, component) in enumerate(rows):
        if window:
            x = (((data['t'] - t0) / period + 0.5) % 1. - 0.5) * period * 24.
            keep = np.abs(x) <= window
            x, detrended, component = x[keep], detrended[keep], component[keep]
        else:
            # From -0.25 to 0.75, so that an eclipse (at 0.5) is drawn in one piece:
            x = ((data['t'] - t0) / period + 0.25) % 1. - 0.25
        order = np.argsort(x)
        color = 'C{}'.format(index)
        draw = (lambda a, b: (a, b)) if window else binned
        top.plot(*draw(x, detrended), '.', ms=3, color=color, alpha=0.6, label=instrument)
        top.plot(x[order], component[order], color='k', lw=0.8)
        bottom.plot(*draw(x, detrended - component), '.', ms=2, color=color, alpha=0.6)
    bottom.axhline(0., color='k', lw=0.8)
    bottom.set_xlabel('Hours from mid-transit' if window else 'Phase')
    top.legend(fontsize=7, markerscale=3)
    top.set_title(title)
    figure.tight_layout()
    figure.savefig(path, dpi=100)
    plt.close(figure)


def draw_corner(path, results, summary, plt):
    samples = results.posteriors['posterior_samples']
    names = [name for name in results.paramnames if name.split('_')[0] in PHYSICAL][:MAX_CORNER]
    if not names:
        return
    n = len(names)
    figure, axes = plt.subplots(n, n, figsize=(1.1 * n + 1, 1.1 * n + 1), squeeze=False)
    for row in range(n):
        for column in range(n):
            axis = axes[row, column]
            axis.tick_params(labelsize=5)
            if column > row:
                axis.axis('off')
            elif column == row:
                axis.hist(samples[names[row]], bins=30, histtype='step', color='C0')
                axis.set_yticks([])
            else:
                axis.hist2d(samples[names[column]], samples[names[row]], bins=20, cmap='Greys')
            if row == n - 1:
                axis.set_xlabel(names[column], fontsize=6)
            if column == 0 and row > 0:
                axis.set_ylabel(names[row], fontsize=6)
    figure.suptitle(summary['dataset'])
    figure.tight_layout()
    figure.savefig(path, dpi=80)
    plt.close(figure)


# ---------------------------------------------------------------- Bundles
class BudgetExceeded(RuntimeError):
    pass


def read_run(out_folder):
    path = Path(out_folder) / 'run.json'
    if not path.exists():
        raise FileNotFoundError('{} has no run.json: it was not written by run_reference.py'.format(out_folder))
    return json.loads(path.read_text())


def repeat_summary(results, run):
    return dict(run, **summarize(results, run['dataset']))


def write_repeat(results, run, folder):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'repeat-{}.json'.format(run['repeat'])
    path.write_text(json.dumps(repeat_summary(results, run), indent=1, sort_keys=True))
    return path


def write_bundle(results, run, folder, references):
    """Writes the bundle of one fit into folder. summary.json is written last, so its presence marks a bundle."""
    folder.mkdir(parents=True, exist_ok=True)
    summary = dict(run, **summarize(results, run['dataset']))
    out_folder = Path(run['out_folder'])
    written = []
    for name in ('posteriors.dat', 'priors.dat'):
        if (out_folder / name).exists():
            shutil.copyfile(out_folder / name, folder / name)
            written.append(folder / name)

    posterior = results.posteriors['posterior_samples']
    names = posterior_names(posterior)
    free = set(results.paramnames)
    indices = thinned_indices(len(posterior['loglike']), NSAMPLES)
    thinned = take(posterior, indices)
    values = np.column_stack([np.asarray(thinned[name], dtype=np.float64) for name in names])
    np.savez_compressed(folder / 'samples.npz', names=np.array(names), free=np.array([n in free for n in names]),
                        values=values, loglike=np.asarray(thinned['loglike'], dtype=np.float64))
    written.append(folder / 'samples.npz')
    errors = {}
    if run['settings'].get('bundle', 'full') == 'full':
        errors = write_models(results, summary, folder, indices, thinned, values, names, free, written)
    return finish_bundle(summary, folder, references, written, errors)


def write_models(results, summary, folder, indices, thinned, values, names, free, written):
    """replay.npz, model.npz and the plots of a full bundle. Returns what juliet could not evaluate."""
    arrays, at_median, errors = model_arrays(results, thinned)
    if summary['dataset'] in DERIVED:
        summary['residuals'] = residual_rows(results, arrays)
    replay = thinned_indices(len(indices), NREPLAY, seed=THINNING_SEED + 1)
    median = median_parameters(thinned)
    np.savez_compressed(folder / 'replay.npz', names=np.array(names), free=np.array([n in free for n in names]),
                        values=values[replay], loglike=np.asarray(thinned['loglike'], dtype=np.float64)[replay],
                        median_names=np.array(list(median)), median_values=np.array([v[0] for v in median.values()]),
                        **at_median)
    written.append(folder / 'replay.npz')
    # Times and grid ranges in float64, models in float32:
    np.savez_compressed(folder / 'model.npz', **{key: np.asarray(value, dtype=np.float64 if key.endswith(('/t', '/range'))
                                                                 else np.float32) for key, value in arrays.items()})
    written.append(folder / 'model.npz')

    try:
        draw_plots(folder / 'plots', results, arrays, summary)
    except Exception:
        errors['plots'] = traceback.format_exc(limit=3)
    written.extend(sorted((folder / 'plots').glob('*.png')))
    return errors


def finish_bundle(summary, folder, references, written, errors):
    """Checks the budgets, then writes summary.json, which marks the bundle complete."""
    size = sum(path.stat().st_size for path in written)
    reference_size = folder_size(folder.parent)
    if size > BUDGET_FIT or reference_size > BUDGET_REFERENCE:
        for path in written:
            path.unlink()
        raise BudgetExceeded('{}: the bundle is {:.2f} MB (budget {:.0f} MB) and the reference {:.2f} MB (budget {:.0f} '
                             'MB). Nothing was kept.'.format(folder, size / 1e6, BUDGET_FIT / 1e6, reference_size / 1e6,
                                                             BUDGET_REFERENCE / 1e6))
    summary.update({'model_errors': errors, 'files': {str(path.relative_to(folder)): path.stat().st_size
                                                      for path in written},
                    'bundle_bytes': size, 'complete': True})
    (folder / 'summary.json').write_text(json.dumps(summary, indent=1, sort_keys=True))
    total = folder_size(references)
    print('{}: {:.2f} MB. All references in {}: {:.1f} MB of {:.0f} MB.'.format(
        folder, size / 1e6, references, total / 1e6, BUDGET_ALL / 1e6))
    return summary


def bundle_is_complete(folder):
    path = Path(folder) / 'summary.json'
    if not path.exists():
        return False
    try:
        return bool(json.loads(path.read_text()).get('complete'))
    except ValueError:
        return False


def make(name, reference, scratch, repeat=0, references=REFERENCES):
    """Rebuilds the bundle (repeat 0) or the repeat summary of a finished fit from its scratch folder."""
    out_folder = scratch_folder(scratch, reference, name, repeat)
    run = read_run(out_folder)
    results = load_fit(name, out_folder, run['settings'])
    folder = bundle_folder(references, reference, name)
    if repeat == 0:
        return write_bundle(results, run, folder, references)
    return write_repeat(results, run, folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--reference', required=True)
    parser.add_argument('--dataset', required=True, choices=RUN_IDS, metavar='RUN', help='Such as R5 or R3@multinest.')
    parser.add_argument('--scratch', required=True, help='The scratch directory given to run_reference.py.')
    parser.add_argument('--repeat', type=int, default=0, help='0 for the bundle, k for repeat-k.json.')
    parser.add_argument('--references-dir', default=str(REFERENCES))
    args = parser.parse_args()
    make(args.dataset, args.reference, args.scratch, args.repeat, Path(args.references_dir))


if __name__ == '__main__':
    main()
