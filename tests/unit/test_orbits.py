"""
juliet/orbits.py against the formulas of the papers, batman and radvel; and whose argument of periastron omega is.
"""
import batman
import numpy as np
import pytest
import radvel
from scipy.optimize import brentq

from juliet import orbits
from tests.support.build import build

pytestmark = pytest.mark.unit

ORBITS = [(0., 90.), (0.4, 60.), (0.4, 200.), (0.7, -75.), (0.1, 180.)]  # eccentricity, omega in degrees


def espinoza_2018(r1, r2, pl, pu):
    """Eqs. in Sec. 2 of Espinoza (2018)."""
    Ar = (pu - pl) / (2. + pl + pu)
    if r1 > Ar:
        return (1. + pl) * (1. + (r1 - 1.) / (1. - Ar)), (1. - r2) * pl + r2 * pu
    return (1. + pl) + np.sqrt(r1 / Ar) * r2 * (pu - pl), pu + (pl - pu) * np.sqrt(r1 / Ar) * (1. - r2)


@pytest.mark.parametrize('pl,pu', [(0., 1.), (0.05, 0.2), (0.1, 0.1)])
def test_bp_from_r1r2(pl, pu):
    r1, r2 = np.random.RandomState(3).uniform(size=(2, 500))
    expected = np.array([espinoza_2018(x, y, pl, pu) for x, y in zip(r1, r2)]).T
    np.testing.assert_array_equal(orbits.bp_from_r1r2(r1, r2, pl, pu), expected)
    # One sample at a time:
    np.testing.assert_array_equal(np.array([orbits.bp_from_r1r2(x, y, pl, pu) for x, y in zip(r1, r2)]).T, expected)


def test_a_from_rho():
    # The Sun and the Earth: a year for 215 solar radii.
    rho = 1.98841e30 / (4. / 3. * np.pi * 6.957e8**3)
    assert orbits.a_from_rho(rho, 365.25636) == pytest.approx(1.495979e11 / 6.957e8, rel=1e-4)
    np.testing.assert_allclose(orbits.a_from_rho(rho, np.array([1., 8.])), orbits.a_from_rho(rho, 1.) * np.array([1., 4.]))


@pytest.mark.parametrize('ecc,omega', ORBITS)
def test_eccentricity_parametrizations(ecc, omega):
    omega = np.radians(omega)
    for function, amplitude in ((orbits.ecc_omega_from_ecosomega, ecc), (orbits.ecc_omega_from_secosomega, np.sqrt(ecc))):
        new_ecc, new_omega = function(amplitude * np.cos(omega), amplitude * np.sin(omega))
        assert new_ecc == pytest.approx(ecc, abs=1e-15)
        if ecc > 0.:
            assert np.exp(1j * new_omega) == pytest.approx(np.exp(1j * omega), abs=1e-14)


def batman_params(ecc, omega, inc=89.5):
    params = batman.TransitParams()
    params.t0, params.per, params.rp, params.a, params.inc, params.ecc, params.w = 3., 10., 0.1, 20., inc, ecc, omega
    params.u, params.limb_dark = [0.1, 0.3], 'quadratic'
    return params


@pytest.mark.parametrize('ecc,omega', ORBITS)
def test_cos_inclination(ecc, omega):
    """At the transit, batman's distance between the centers of the planet and the star is b."""
    inc = np.degrees(np.arccos(orbits.cos_inclination(20., 0.3, ecc, np.radians(omega))))
    params = batman_params(ecc, omega, inc)
    distance = batman._rsky._rsky(np.array([params.t0]), params.t0, params.per, params.a, np.radians(params.inc), params.ecc,
                                  np.radians(params.w), 1, 1)
    # (Not exactly: in an eccentric orbit, the smallest distance isn't exactly at the conjunction.)
    assert distance[0] == pytest.approx(0.3, rel=1e-6)


@pytest.mark.parametrize('ecc,omega', ORBITS)
def test_time_of_periastron(ecc, omega):
    params = batman_params(ecc, omega)
    tp = orbits.time_of_periastron(params.t0, params.per, ecc, np.radians(omega))
    assert abs(tp - params.t0) <= params.per / 2.
    assert orbits.time_of_transit(tp, params.per, ecc, np.radians(omega)) == pytest.approx(params.t0, abs=1e-12)
    # Both models agree on it:
    model = batman.TransitModel(params, np.linspace(2.9, 3.1, 10))
    assert tp == pytest.approx(model.get_t_periastron(params), abs=1e-12)
    assert tp == pytest.approx(radvel.orbit.timetrans_to_timeperi(params.t0, params.per, ecc, np.radians(omega)), abs=1e-12)


def orbit_of_the_star(t, tp, P, ecc, omega, inc, node):
    """
    Position of the star, in units of its semi-major axis, from the textbook rotations of its orbit. X points north, Y east and
    Z away from us; node is the position angle of the ascending node (where Z increases).
    """
    M = 2. * np.pi * (t - tp) / P
    E = np.array([brentq(lambda E: E - ecc * np.sin(E) - m, m - 1., m + 1., xtol=1e-14) for m in M])
    x, y = np.cos(E) - ecc, np.sqrt(1. - ecc**2) * np.sin(E)
    # Rotate by omega in the plane of the orbit, by the inclination around the line of nodes, and by the node in the sky:
    x, y = x * np.cos(omega) - y * np.sin(omega), x * np.sin(omega) + y * np.cos(omega)
    y, z = y * np.cos(inc), y * np.sin(inc)
    return x * np.cos(node) - y * np.sin(node), x * np.sin(node) + y * np.cos(node), z


@pytest.mark.parametrize('ecc,omega', ORBITS[1:])
def test_omega_is_the_one_of_the_star(ecc, omega):
    """
    The convention written in juliet/orbits.py: with omega_p1 as the argument of periastron of the star, measured from the node
    where it recedes, its orbit has juliet's radial-velocities, and the planet passes in front of it at juliet's transit.
    Models of the orbit in the sky (astrometry) depend on it.
    """
    P, t0, a, b = 10., 2458460., 20., 0.3
    t = np.linspace(t0 - P / 2., t0 + P / 2., 4001)
    inc = np.arccos(orbits.cos_inclination(a, b, ecc, np.radians(omega)))
    tp = orbits.time_of_periastron(t0, P, ecc, np.radians(omega))

    shared = dict(P_p1=P, t0_p1=t0, ecc_p1=ecc, omega_p1=omega)
    params = dict(shared, K_p1=1., mu_A=0., sigma_w_A=1.)
    _, model = build(params, 'rv', t_rv={'A': t}, y_rv={'A': np.zeros(len(t))}, yerr_rv={'A': np.ones(len(t))})
    model.generate(params)
    velocity = model.model['Keplerian']
    params = dict(shared, a_p1=a, b_p1=b, p_p1=0.1, q1_A=0.3, q2_A=0.3, mdilution_A=1., mflux_A=0., sigma_w_A=1.)
    _, model = build(params, 'lc', t_lc={'A': t}, y_lc={'A': np.ones(len(t))}, yerr_lc={'A': np.ones(len(t))})
    model.generate(params)
    in_transit = model.model['A']['M'] < 1.

    def compare(omega):
        """Largest difference of the velocities, and the times when the planet is in front of the star."""
        x, y, z = orbit_of_the_star(t, tp, P, ecc, omega, inc, node=0.7)
        K = 2. * np.pi * np.sin(inc) / (P * np.sqrt(1. - ecc**2))
        # The planet is opposite to the star, so it's in front when the star is behind the barycenter:
        in_front = (z > 0.) & (a * np.hypot(x, y) < 1.1)
        return np.abs(np.gradient(z, t, edge_order=2) / K - velocity).max(), in_front

    difference, in_front = compare(np.radians(omega))
    assert difference < 2e-3  # the error of the numerical derivative
    assert in_transit.sum() > 20
    assert np.sum(in_front != in_transit) <= 2  # the limbs

    # With the argument of periastron of the planet, neither would be true:
    difference, in_front = compare(np.radians(omega) + np.pi)
    assert difference > 1.
    assert not np.any(in_front & in_transit)
