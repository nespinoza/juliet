"""
Grazing asymmetric transits: they can be seen while b < 1 + (the larger of p1 and p2).

Up to 2.3.0, juliet compared b with the smaller of the two radii, so it rejected transits that can be seen. The light
curves are compared with a sum of the light of the star behind each half of the planet, which uses neither catwoman nor
juliet.
"""
import numpy as np
import pytest

from support.build import build

pytest.importorskip('catwoman')
pytestmark = pytest.mark.unit

A, PERIOD, U1, U2 = 8., 3., 0.3, 0.2
# Without the time of transit: catwoman's flux is wrong exactly there (KathrynJones1/catwoman, issue 20).
TIMES = np.array([-0.03, -0.01, 0.002, 0.01, 0.03])
TOLERANCE = 1e-5  # set before running the comparison; catwoman's own integration error is 1e-6


def evaluate(p1, p2, b, phi, rho=False):
    """Returns whether juliet accepts the orbit, and its light curve if so."""
    params = {'P_p1': PERIOD, 't0_p1': 0., 'b_p1': b, 'p1_p1': p1, 'p2_p1': p2, 'phi_p1': phi, 'ecc_p1': 0.,
              'omega_p1': 90., 'u1_A': U1, 'u2_A': U2, 'mdilution_A': 1., 'mflux_A': 0., 'sigma_w_A': 10.}
    if rho:
        gravity = 6.67430e-11
        params['rho'] = 3. * np.pi * A**3 / (gravity * (PERIOD * 86400.)**2)
    else:
        params['a_p1'] = A
    ones = np.ones(len(TIMES))
    _, model = build(params, 'lc', t_lc={'A': TIMES}, y_lc={'A': ones}, yerr_lc={'A': 1e-4 * ones}, ld_laws='quadratic')
    model.generate(params)
    return model.modelOK, model.model['A']['deterministic'].copy() if model.modelOK else None


def light_behind(p1, p2, b, phi, n=1500):
    """
    Relative flux, adding up the light of the star behind a planet with two halves, on a grid of n x n pixels.

    phi is measured from the direction of motion on the sky, which turns along the transit because the orbit is seen
    inclined: the velocity is proportional to (a cos(phase), b sin(phase)).
    """
    phase = 2. * np.pi * TIMES / PERIOD
    xs, ys = A * np.sin(phase), -b * np.cos(phase)
    edge = max(p1, p2)
    offsets = ((np.arange(n) + 0.5) / n * 2. - 1.) * edge
    dx, dy = np.meshgrid(offsets, offsets)
    angles = np.radians(phi) + np.arctan2(b * np.sin(phase), A * np.cos(phase))
    flux = []
    for x, y, angle in zip(xs, ys, angles):
        first_half = -dx * np.sin(angle) + dy * np.cos(angle) > 0.
        planet = np.hypot(dx, dy) < np.where(first_half, p1, p2)
        r2 = (x + dx)**2 + (y + dy)**2
        mu = np.sqrt(np.clip(1. - r2, 0., None))
        intensity = np.where(r2 < 1., 1. - U1 * (1. - mu) - U2 * (1. - mu)**2, 0.)
        blocked = intensity[planet].sum() * (2. * edge / n)**2
        flux.append(1. - blocked / (np.pi * (1. - U1 / 3. - U2 / 6.)))
    return np.array(flux)


@pytest.mark.parametrize('rho', [False, True], ids=['a', 'rho'])
@pytest.mark.parametrize('p1, p2', [(0.05, 0.2), (0.2, 0.05)])
@pytest.mark.parametrize('b', [1.06, 1.1, 1.15])
def test_transits_between_both_limits_are_accepted(b, p1, p2, rho):
    # These b are above 1 + 0.05 and below 1 + 0.2. With phi = 90 each half has a side of the planet's orbit.
    accepted, flux = evaluate(p1, p2, b, 90., rho)
    assert accepted
    expected = light_behind(p1, p2, b, 90.)
    assert 1. - expected.min() > 100e-6  # there is a transit to see
    np.testing.assert_allclose(flux, expected, rtol=0., atol=TOLERANCE)


def test_likelihood_sees_the_transit():
    """The log-likelihood is a number, not the one of a rejected sample."""
    params = {'P_p1': PERIOD, 't0_p1': 0., 'a_p1': A, 'b_p1': 1.1, 'p1_p1': 0.05, 'p2_p1': 0.2, 'phi_p1': 90.,
              'ecc_p1': 0., 'omega_p1': 90., 'u1_A': U1, 'u2_A': U2, 'mdilution_A': 1., 'mflux_A': 0., 'sigma_w_A': 0.}
    error = 1e-4 * np.ones(len(TIMES))
    data = light_behind(0.05, 0.2, 1.1, 90.)
    _, model = build(params, 'lc', t_lc={'A': TIMES}, y_lc={'A': data}, yerr_lc={'A': error}, ld_laws='quadratic')
    model.generate(params)
    assert model.modelOK
    expected = -0.5 * np.sum(np.log(2. * np.pi * error**2))
    np.testing.assert_allclose(model.get_log_likelihood(params), expected, rtol=0., atol=0.05)


@pytest.mark.parametrize('p1, p2', [(0.05, 0.2), (0.2, 0.05), (0.1, 0.1)])
def test_planets_off_the_star_are_still_rejected(p1, p2):
    assert not evaluate(p1, p2, 1.001 + max(p1, p2), 90.)[0]
