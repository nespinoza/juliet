"""
Planets on eccentric orbits can be eclipsed without transiting. juliet has to accept them if the instrument has an eclipse.

The light curves are compared with a calculation that uses neither juliet nor batman: Kepler's equation solved by bisection,
and the area of the planet's disk behind the star's.
"""
import numpy as np
import pytest
from scipy.optimize import brentq

from juliet import orbits
from support.build import build

pytestmark = pytest.mark.unit

P, A, P_RATIO, FP = 3., 8., 0.1, 1e-3
LIMB_DARKENING = {'q1_A': 0.3, 'q2_A': 0.3}
ASYMMETRIC = {'p1_p1': 0.08, 'p2_p1': 0.12, 'phi_p1': 40.}
KINDS = {'eclipse': {'p_p1': P_RATIO, 'fp_p1': FP},
         'transit_and_eclipse': dict(LIMB_DARKENING, p_p1=P_RATIO, fp_p1=FP),
         'asymmetric_and_eclipse': dict(LIMB_DARKENING, fp_p1=FP, **ASYMMETRIC)}
# e, omega and b, all without a transit. The impact parameters of the eclipses are 0.4, 0.8, 0.62 and 1.05 (a grazing one):
ORBITS = [(0.5, 270., 1.2), (0.2, 270., 1.2), (0.4, 230., 1.17), (0.1, 270., 1.05 * 1.1 / 0.9)]
RHO = 3. * np.pi * A**3 / (6.6743e-11 * (P * 86400.)**2)


def disk_radius(kind):
    """The planet in an eclipse is a full disk. The one of an asymmetric transit has the area of its two halves."""
    return np.sqrt((0.08**2 + 0.12**2) / 2.) if kind == 'asymmetric_and_eclipse' else P_RATIO


def mean_anomaly(f, e):
    E = 2. * np.arctan2(np.sqrt(1. - e) * np.sin(f / 2.), np.sqrt(1. + e) * np.cos(f / 2.))
    return E - e * np.sin(E)


def eclipse_time(e, omega):
    """Time from the transit (at 0) to the next eclipse."""
    w = np.radians(omega)
    return P * ((mean_anomaly(-np.pi / 2. - w, e) - mean_anomaly(np.pi / 2. - w, e)) / (2. * np.pi) % 1.)


def hidden_fraction(t, e, omega, b, radius):
    """Fraction of the planet's disk that is behind the star."""
    w = np.radians(omega)
    M = (mean_anomaly(np.pi / 2. - w, e) + 2. * np.pi * t / P) % (2. * np.pi)
    E = brentq(lambda x: x - e * np.sin(x) - M, 0., 2. * np.pi, xtol=1e-14)
    f = 2. * np.arctan2(np.sqrt(1. + e) * np.sin(E / 2.), np.sqrt(1. - e) * np.cos(E / 2.))
    cosi = b / (A * (1. - e**2) / (1. + e * np.sin(w)))
    r = A * (1. - e**2) / (1. + e * np.cos(f))
    if np.sin(w + f) > 0.:  # in front of the star
        return 0.
    z = r * np.hypot(np.cos(w + f), np.sin(w + f) * cosi)
    if z >= 1. + radius:
        return 0.
    if z <= 1. - radius:
        return 1.
    planet = np.arccos((z**2 + radius**2 - 1.) / (2. * z * radius))
    star = np.arccos((z**2 + 1. - radius**2) / (2. * z))
    area = radius**2 * (planet - np.sin(2. * planet) / 2.) + star - np.sin(2. * star) / 2.
    return area / (np.pi * radius**2)


def evaluate(kind, e, omega, b, times=None, light_travel=False, **orbit):
    """Returns whether juliet accepts the orbit, and its light curve if so."""
    if 'p1_p1' in KINDS.get(kind, {}):
        pytest.importorskip('catwoman')
    times = np.linspace(-0.2, 2.8, 301) if times is None else times
    parameters = dict({'P_p1': P, 't0_p1': 0., 'b_p1': b, 'ecc_p1': e, 'omega_p1': omega, 'mdilution_A': 1., 'mflux_A': 0.,
                       'sigma_w_A': 10.}, **(orbit or {'a_p1': A}))
    parameters.update(KINDS.get(kind, dict(LIMB_DARKENING, p_p1=P_RATIO)))
    if 'fp_p1' in parameters:
        parameters['t_secondary_p1'] = eclipse_time(e, omega)
    ones = np.ones(len(times))
    _, model = build(parameters, 'lc', t_lc={'A': times}, y_lc={'A': ones}, yerr_lc={'A': 1e-4 * ones}, ld_laws='quadratic')
    if light_travel:
        model.light_travel_delay, model.stellar_radius = True, 1.
    model.generate(parameters)
    return model.modelOK, model.model['A']['deterministic'].copy() if model.modelOK else None


@pytest.mark.parametrize('sign', [1, -1], ids=['positive', 'negative'])
@pytest.mark.parametrize('orbit', ORBITS)
@pytest.mark.parametrize('kind', KINDS)
def test_eclipses_without_a_transit(kind, orbit, sign):
    e, omega, b = orbit
    center = eclipse_time(e, omega)
    times = np.concatenate([np.linspace(-0.2, 0.2, 100), np.linspace(center - 0.2, center + 0.2, 100)])
    accepted, flux = evaluate(kind, e, omega, sign * b, times)
    assert accepted
    hidden = np.array([hidden_fraction(t, e, omega, b, disk_radius(kind)) for t in times])
    assert hidden.max() > 0.1 and not hidden[:100].any()
    # With an eclipse alone the model is 1 during the eclipse. With a transit, it is 1 out of both:
    expected = 1. + FP * (1. - hidden) if kind == 'eclipse' else 1. - FP * hidden
    np.testing.assert_allclose(flux, expected, rtol=0., atol=1e-7)


@pytest.mark.parametrize('sign', [1, -1], ids=['positive', 'negative'])
@pytest.mark.parametrize('kind', KINDS)
def test_the_limit_is_the_last_eclipse_that_can_be_seen(kind, sign):
    e, omega = 0.5, 270.
    limit = (1. + disk_radius(kind)) * (1. + e) / (1. - e)  # b of the transit, for a grazing eclipse
    assert evaluate(kind, e, omega, sign * (limit - 1e-3))[0]
    assert not evaluate(kind, e, omega, sign * (limit + 1e-3))[0]


@pytest.mark.parametrize('kind', KINDS)
def test_transits_without_an_eclipse_are_still_accepted(kind):
    """b is 0.9, and the impact parameter of the eclipse 2.7."""
    assert evaluate(kind, 0.5, 90., 0.9)[0]


@pytest.mark.parametrize('sign', [1, -1], ids=['positive', 'negative'])
def test_an_instrument_without_an_eclipse_needs_a_transit(sign):
    assert not evaluate('transit', 0.5, 270., sign * 1.2)[0]


@pytest.mark.parametrize('sign', [1, -1], ids=['positive', 'negative'])
def test_impossible_orbits_are_still_rejected(sign):
    """With a = 1.5, e = 0.5 and omega = 270, b = 2.4 is |cos(i)| = 1.07, although the eclipse would have an impact parameter of 0.8."""
    assert not evaluate('eclipse', 0.5, 270., sign * 2.4, a_p1=1.5)[0]


@pytest.mark.parametrize('orbit', [{'rho': RHO}, {'a_p1': A}], ids=['rho', 'a'])
@pytest.mark.parametrize('light_travel', [False, True])
def test_with_rho_and_with_light_travel_time(orbit, light_travel):
    accepted, flux = evaluate('eclipse', 0.5, 270., 1.2, light_travel=light_travel, **orbit)
    assert accepted
    assert np.ptp(flux) == pytest.approx(FP, rel=1e-6)


@pytest.mark.parametrize('e, omega', [(0., 90.), (0.5, 270.), (0.4, 230.), (0.3, 60.)])
def test_eclipse_impact_parameter(e, omega):
    """At conjunction, the separation is the distance to the star times cos(i)."""
    w, b = np.radians(omega), 0.3
    cosi = b * (1. + e * np.sin(w)) / (A * (1. - e**2))
    distance = A * (1. - e**2) / (1. + e * np.cos(-np.pi / 2. - w))
    assert orbits.eclipse_impact_parameter(b, e, w) == pytest.approx(distance * cosi, rel=1e-12)
