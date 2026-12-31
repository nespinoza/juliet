"""
The reference fits of Gaia-4 (R11a, the astrometry of Gaia DR4 alone; R11b, with RVs) against the literature. No fitting: these
read the bundles, and skip when there are none yet.

The logic of the criteria, which are the ones the suite already had (test_tutorials.py), and were in issue #211 before the fits:

- Yahalomi et al. (2026) fit the same data with another code, so the noise in the data is common to both, and the medians should
  be much closer than the errors. The priors and the way the noise is treated can be different, though, and that can move them by
  a part of an error. MAX_SIGMA_FROM_LITERATURE (2, in units of the largest of the two errors) leaves room for that, and is far
  smaller than the difference with the wrong solutions we know of: the other periods found by some fits (515 and 733 days) are
  more than 15 errors away, and an orbit seen from the other side, 180 degrees in omega and in Omega, more than 19.
- Kanodia et al. (2026) have more RVs and another model, so a difference with them is a warning, and not a failure.
- Agreeing with these papers says nothing about errors in the data of Gaia, because the three use them.

The formula for the mass of the planet is checked by itself, with a system whose masses are given.
"""
import warnings

import numpy as np
import pytest

from scientific.bundles import cases, summary  # (also puts validation/ on sys.path)
from scientific.targets import GAIA_4, GAIA_4_OTHER_DATA
from scientific.test_tutorials import MAX_SIGMA_FROM_LITERATURE, interval, sigmas_apart
import catalog  # noqa: E402  validation/catalog.py

# The masses of the synthetic system are recovered to the precision of the constants in the formula (1047.57 Jupiter masses in a
# solar mass, 365.25 days in a year), which is a few parts in 10^4. The error of the mass from the fits is 4%.
MASS_REL = 1e-3


@pytest.mark.parametrize('reference, name', cases(sorted(GAIA_4)))
def test_parameters_agree_with_the_literature(reference, name):
    summary(reference, name)
    with np.load(reference / name / 'samples.npz') as stored:
        samples = {parameter: stored['values'][:, i] for i, parameter in enumerate(stored['names'])}
    samples.update(catalog.gaia_4_derived(samples))

    def apart(rows):
        return {parameter: round(sigmas_apart(*interval(samples[parameter]), *row), 2) for parameter, row in rows.items()}

    other = {parameter: value for parameter, value in apart(GAIA_4_OTHER_DATA).items() if value > MAX_SIGMA_FROM_LITERATURE}
    if other:
        warnings.warn('{}: sigmas from Kanodia et al. (2026), who have other data: {}'.format(name, other))
    assert {parameter: value for parameter, value in apart(GAIA_4[name]).items() if value > MAX_SIGMA_FROM_LITERATURE} == {}


@pytest.mark.parametrize('ecc, omega, inclination', [(0., 0., 90.), (0.33, 197.8, 120.2), (0.8, 300., 20.)])
def test_the_mass_of_the_planet_is_the_one_of_the_orbit(ecc, omega, inclination, monkeypatch):
    """From the masses and the period, the size of the star's orbit and K with Newton's laws and SI constants; and back."""
    G, sun, jupiter, au = 6.67430e-11, 1.98841e30, 1.89813e27, 1.495978707e11
    monkeypatch.setattr(catalog, 'GAIA_4_STAR', (0.644, 0.))
    star, planet, period, parallax = 0.644 * sun, 10.85 * jupiter, 575.8 * 86400., 13.5
    separation = (G * (star + planet) * (period / (2. * np.pi)) ** 2) ** (1. / 3.)
    a_star = separation * planet / (star + planet)
    K = 2. * np.pi * a_star * np.sin(np.radians(inclination)) / (period * np.sqrt(1. - ecc ** 2))
    samples = {'P_p1': [575.8], 'cosi_p1': [np.cos(np.radians(inclination))],
               'secosomega_p1': [np.sqrt(ecc) * np.cos(np.radians(omega))],
               'sesinomega_p1': [np.sqrt(ecc) * np.sin(np.radians(omega))]}

    for size in ({'alphastar_p1': [a_star / au * parallax], 'plx': [parallax]}, {'K_p1': [K]}):
        derived = catalog.gaia_4_derived(dict(samples, **size))
        assert derived['mass_p1'][0] == pytest.approx(10.85, rel=MASS_REL)
        assert derived['ecc_p1'][0] == pytest.approx(ecc, abs=1e-12)
        assert derived['omega_p1'][0] == pytest.approx(omega, abs=1e-9)
        assert derived['inc_p1'][0] == pytest.approx(inclination, abs=1e-9)
