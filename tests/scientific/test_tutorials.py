"""
The reference fits (validation/references, made by validation/run_reference.py) against the literature, in units of
the uncertainties: Espinoza et al. (2019) for K2-140 and K2-32, Espinoza et al. (2020) for TOI-141 and Brahm et al.
(2018) for HATS-46. The values and their sources are in targets.py.

No fitting: these read the bundles, and skip a dataset whose bundle isn't there yet. A disagreement here is a finding
to report (step 0.5c), not a threshold to tune.
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from scientific.datasets import MODES, ROOT, TESS_JD
from scientific.targets import (HATS_46, HATS_46_EPHEMERIS, TOI_141_EPHEMERIS, TOI_141_RV, TOI_141_TRANSIT,
                               paper_rows)

REFERENCES = Path(os.environ.get('JULIET_REFERENCES', ROOT / 'validation' / 'references'))
# A parameter can differ from a publication for reasons other than juliet: other data (TESS against the discovery
# data), other models (the TOI-141 paper has a GP on the RVs), newer samplers and the assumed supersampling. A shift
# beyond this should be looked at by a person:
MAX_SIGMA_FROM_LITERATURE = 2.
# A posterior with two peaks (validation/catalog.py MODES) is compared in the peak that holds the published value, when
# the fit put at least this many of its stored samples there:
MIN_PEAK_SAMPLES = 20
G = 6.67430e-11

# dataset: (parameter rows, transit ephemerides, offset added to the fitted t0 to make it BJD)
LITERATURE = {
    'R1': (paper_rows('k2-140'), {}, 0.),
    'R2': (paper_rows('k2-32'), {}, 0.),
    'R4b': (TOI_141_RV, {'p2': TOI_141_EPHEMERIS['p2']}, 0.),
    'R5': (dict(TOI_141_RV, **TOI_141_TRANSIT), TOI_141_EPHEMERIS, 0.),
    'R6a': (HATS_46, HATS_46_EPHEMERIS, TESS_JD),
    'R6b': (HATS_46, HATS_46_EPHEMERIS, TESS_JD),
    'R6c': (HATS_46, HATS_46_EPHEMERIS, TESS_JD),
    'R7': (HATS_46, HATS_46_EPHEMERIS, TESS_JD),
}


def bundles():
    references = sorted(path for path in REFERENCES.iterdir() if path.is_dir()) if REFERENCES.exists() else []
    found = [pytest.param(reference, name, id='{}-{}'.format(reference.name, name))
             for reference in references for name in sorted(LITERATURE)]
    return found or [pytest.param(None, name, id=name) for name in sorted(LITERATURE)]


def posterior(reference, name):
    """{parameter: samples} from a bundle, with a/R* added for each planet with rho and P, and p and b for a fit in r1 and
    r2 (references made before the fits moved to p and b)."""
    if reference is None:
        pytest.skip('No reference bundles in {} yet (validation/README.md says how to make them).'.format(REFERENCES))
    folder = reference / name
    summary = folder / 'summary.json'
    if not (summary.exists() and json.loads(summary.read_text()).get('complete')):
        pytest.skip('{} has no bundle for {}.'.format(reference.name, name))
    with np.load(folder / 'samples.npz') as stored:
        samples = {parameter: stored['values'][:, i] for i, parameter in enumerate(stored['names'])}
    for planet in ('p1', 'p2', 'p3'):
        if 'r1_' + planet in samples:
            import juliet
            samples['b_' + planet], samples['p_' + planet] = juliet.utils.reverse_bp(
                samples['r1_' + planet], samples['r2_' + planet], 0., 1.)
        if 'rho' in samples and 'P_' + planet in samples:
            seconds = samples['P_' + planet] * 86400.
            samples['aR_' + planet] = (samples['rho'] * G * seconds ** 2 / (3. * np.pi)) ** (1. / 3.)
    return in_published_peak(samples, name)


def in_published_peak(samples, name):
    """The samples in the peak that holds the published value, for a dataset of MODES; all of them otherwise."""
    if name not in MODES:
        return samples
    parameter, peaks = MODES[name]
    published = LITERATURE[name][0][parameter][0]
    peak, (low, high) = next((peak, bounds) for peak, bounds in peaks.items() if bounds[0] <= published < bounds[1])
    keep = (samples[parameter] >= low) & (samples[parameter] < high)
    if keep.sum() < MIN_PEAK_SAMPLES:
        pytest.skip('{}: {} of {} samples in the published peak ({}): too few to compare. How the samples split '
                    'between the peaks changes from fit to fit (step 0.5c).'.format(name, int(keep.sum()), len(keep), peak))
    return {key: values[keep] for key, values in samples.items()}


def interval(values):
    low, median, high = np.percentile(values, [15.865525393145707, 50., 84.13447460685429])
    return median, high - median, median - low


def sigmas_apart(a, a_up, a_down, b, b_up, b_down):
    return abs(a - b) / max(0.5 * (a_up + a_down), 0.5 * (b_up + b_down))


@pytest.mark.parametrize('reference, name', bundles())
def test_parameters_agree_with_the_literature(reference, name):
    samples = posterior(reference, name)
    rows, _, _ = LITERATURE[name]
    apart = {parameter: sigmas_apart(*interval(samples[parameter]), *row) for parameter, row in rows.items()
             if parameter in samples}
    assert sorted(set(rows) - set(samples)) == [], 'Literature parameters this fit does not have'
    assert {parameter: round(value, 2) for parameter, value in apart.items() if value > MAX_SIGMA_FROM_LITERATURE} == {}


@pytest.mark.parametrize('reference, name', [case for case in bundles() if LITERATURE[case.values[1]][1]])
def test_transit_times_agree_with_the_literature(reference, name):
    """The fitted t0 against the published ephemeris, propagated to the nearest epoch."""
    samples = posterior(reference, name)
    _, ephemerides, offset = LITERATURE[name]
    apart = {}
    for planet, (time, error, period, period_error) in ephemerides.items():
        t0, up, down = interval(samples['t0_' + planet] + offset)
        epochs = np.round((t0 - time) / period)
        predicted, predicted_error = time + epochs * period, np.hypot(error, epochs * period_error)
        apart[planet] = sigmas_apart(t0, up, down, predicted, predicted_error, predicted_error)
    assert {planet: round(value, 2) for planet, value in apart.items() if value > MAX_SIGMA_FROM_LITERATURE} == {}
