"""
The reference fits (validation/references, made by validation/run_reference.py) against the literature, in units of
the uncertainties: Espinoza et al. (2019) for K2-140 and K2-32, Espinoza et al. (2020) for TOI-141, Brahm et al.
(2018) for HATS-46 and Buelens et al. (2026) for HD 80606. The values and their sources are in targets.py.

No fitting: these read the bundles, and skip a dataset whose bundle isn't there yet. A disagreement here is a finding
to report (step 0.5c), not a threshold to tune. A disagreement that the rest of the literature explains is marked in
EXPLAINED: the test reports it instead of failing, and juliet's own value for it is followed from one reference to the
next by validation/compare_references.py.
"""
import json
import os
import warnings
from pathlib import Path

import numpy as np
import pytest

from scientific.datasets import MODES, ROOT, TESS_JD
from scientific.targets import (HATS_46, HATS_46_EPHEMERIS, HD_80606, HD_80606_EPHEMERIS, TOI_141_EPHEMERIS,
                               TOI_141_RV, TOI_141_TRANSIT, paper_rows)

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
    'R5b': (dict(TOI_141_RV, **TOI_141_TRANSIT), TOI_141_EPHEMERIS, 0.),
    'R6d': (HATS_46, HATS_46_EPHEMERIS, TESS_JD),
    'R6e': (HATS_46, HATS_46_EPHEMERIS, TESS_JD),
    'R10': (HD_80606, HD_80606_EPHEMERIS, 0.),
}

# Differences from the target that other publications explain (step 0.5c), with the reason. Each publication's value is
# compared with ours at the nearest epoch, in units of the two errors combined (NASA Exoplanet Archive, 2026-12-20).
EXPLAINED = {
    'R1': {
        't0_p1': 'The published t0 of K2-140 b falls in two groups 1.85 min apart: Giles et al. (2018) and Espinoza et '
                 'al. (2019) near BJD 2457588.2838; Livingston et al. (2018), Mayo et al. (2018) and Korth et al. '
                 '(2019) near 2457588.2851. The fit (2457588.28465 +/- 0.00026) is between them, 1.4 to 1.7 sigma from '
                 'the second group.',
    },
    'R2': {
        't0_p1': 'The fit agrees with Howard et al. (2025), Lillo-Box et al. (2020), Mayo et al. (2018) and Heller et '
                 'al. (2019) within 0.6 sigma, and with the other K2 analyses within 1.3 sigma; Espinoza et al. (2019) '
                 'is the furthest.',
        'p_p1': 'The fit (0.0563) agrees with Lillo-Box et al. (2020), Mayo et al. (2018), Sinukoff et al. (2016) and '
                'Crossfield et al. (2016) within 0.4 sigma; Espinoza et al. (2019) and Heller et al. (2019) are lower. '
                'The paper\'s GP was another model: its fit predates the 2019 change to CeleriteMaternExpKernel, and '
                'its prior file reads GP_sigma and GP_timescale in other units (validation/data/k2-32/README.md).',
        'p_p2': 'The fit (0.0332) agrees with Kruse et al. (2019), Lillo-Box et al. (2020), Mayo et al. (2018) and '
                'Crossfield et al. (2016) within 0.6 sigma; Espinoza et al. (2019) and Heller et al. (2019) are lower, '
                'as for p_p1.',
    },
    'R5': {
        'sigma_w_TESS': 'Espinoza et al. (2020, Section 2) remove BJD - 2457000 1347.5 to 1349.3 (increased pointing '
                        'jitter) and the data after 1352 (a drop in flux); the tutorial kept the whole sector until 2.2.11. Those '
                        'cuts lower the maximum-likelihood jitter of the light curve by 16 ppm (137 to 122), the '
                        'difference between the fit (127) and the paper (111). R5b has the cuts, as the tutorial does '
                        'from 2.2.11 on.',
    },
}
EXPLAINED['R5b'] = dict.fromkeys(
    ('rho', 'b_p1'),
    'b and rho trade off, and the TESS light curve does not tell them apart: samples with b below 0.3 and above 0.6 have '
    'the same median likelihood within 2 in lnL. The fit has a wide prior on rho (loguniform, 100 to 10000), and each run '
    'covers part of the range: the medians of the six runs of ref-2.2.11 and ref-2.2.11-samplers go from 0.25 to 0.62 in b '
    'and from 1340 to 2390 in rho, against 0.675 and 1127 in Espinoza et al. (2020). Not a difference between versions of '
    'juliet or dynesty, as both references have runs near the published values.')
HATS_46_A_R = ('Brahm et al. (2018), Louden & Hartman (2021), Patel & Espinoza (2022) and Ahrer et al. (2023) agree on '
               'a/R* (12.7 to 13.9). The fit has one TESS sector (R6c adds the LCOGT and SWOPE light curves of '
               'transitfits.rst) and no stellar density prior, so b and a/R* trade off: b is 0.35 +/- 0.2 against 0.60 '
               'to 0.69 published, and the posterior of a/R* has a long tail toward the published values, which fall '
               'in its outer 2 to 10 per cent. R7 (sector 1, with a GP) agrees with all four within 0.7 sigma. R6d and '
               'R6e have a density prior, as the tutorial does from 2.2.11 on.')
EXPLAINED.update({name: {'aR_p1': HATS_46_A_R} for name in ('R6a', 'R6b', 'R6c')})
EXPLAINED['R6d'] = {
    'p_p1': 'The fit has TESS sector 2 alone, which prefers a deeper transit than the other data. With the density prior, '
            'b is 0.66, as published, and p is 0.1155 +/- 0.0029; R6a, without that prior, has b near 0.3 and p = 0.111, '
            'and its samples with b above 0.6 have p = 0.116 too. With the ground-based light curves (R6e), p is 0.1105, '
            'within 0.7 sigma of Brahm et al. (2018). Ahrer et al. (2023) find 0.1125; Louden & Hartman (2021), Patel & '
            'Espinoza (2022) and Kokori et al. (2023), 0.1085 to 0.1093.',
}
EXPLAINED['R10'] = {
    'P_p1': 'Buelens et al. (2026) measure the period with transits 11 years apart (2009 to 2020), with an error of '
            '2 s. The fit has one transit, so its period comes from the RVs, with an error of 24 s. It agrees within 1 '
            'sigma with Pearson et al. (2022), 111.436765 +/- 0.000074, Rosenthal et al. (2021), 111.43639 +/- 0.00032, and Bonomo et al. '
            '(2017), 111.4367 +/- 0.0004. Maximizing the posterior with batman and radvel alone gives the same period.',
    'mu_SOPHIE': 'The fit leaves out the RVs near conjunction, because juliet does not model the Rossiter-McLaughlin effect. '
                 'They are 32 of the 48 of SOPHIE, and their mean is 7 m/s below that of the other 16. With the orbit of '
                 'Buelens et al. (2026), the offset is 3905.1 with the 48, as they publish, and 3909.6 with the 16; the '
                 'fit gives 3909.1.',
}


def bundles():
    references = sorted(path for path in REFERENCES.iterdir() if path.is_dir()) if REFERENCES.exists() else []
    found = [pytest.param(reference, name, id='{}-{}'.format(reference.name, name))
             for reference in references for name in sorted(LITERATURE)]
    return found or [pytest.param(None, name, id=name) for name in sorted(LITERATURE)]


def posterior(reference, name):
    """{parameter: samples} from a bundle, with a/R* added for each planet with rho and P, ecc and omega (0 to 360
    degrees) for a fit in secosomega and sesinomega, and p and b for a fit in r1 and r2 (references made before the fits
    moved to p and b)."""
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
        if 'secosomega_' + planet in samples:
            cosine, sine = samples['secosomega_' + planet], samples['sesinomega_' + planet]
            samples['ecc_' + planet] = cosine ** 2 + sine ** 2
            samples['omega_' + planet] = np.degrees(np.arctan2(sine, cosine)) % 360.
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
    explained = EXPLAINED.get(name, {})
    for parameter in sorted(explained):
        if apart[parameter] > MAX_SIGMA_FROM_LITERATURE:
            warnings.warn('{} {}: {:.2f} sigma from the target, explained: {}'.format(
                name, parameter, apart[parameter], explained[parameter]))
    assert {parameter: round(value, 2) for parameter, value in apart.items()
            if value > MAX_SIGMA_FROM_LITERATURE and parameter not in explained} == {}


def test_explained_differences_name_compared_parameters():
    for name, explained in EXPLAINED.items():
        assert sorted(set(explained) - set(LITERATURE[name][0])) == [], name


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
