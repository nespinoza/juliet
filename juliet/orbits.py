"""
The orbits of the planets: conversions from the parameters ``juliet`` fits to the ones of the models. They all take numbers or
numpy arrays (e.g., posterior samples), and are the same for the transits, the radial-velocities and the derived parameters.

**Units.** Periods and times are in days, ``rho`` is in kg/m^3 and ``a`` in stellar radii. All angles here are in **radians**.
``omega_p1``, in contrast, is in degrees.

**Whose argument of periastron is omega?** The one of the orbit of the **star** around the barycenter, measured from its ascending
node, i.e., the point where the star crosses the plane of the sky moving away from us. The one of the orbit of the planet,
measured from the same node, is ``omega + pi``. For both ``batman`` and ``radvel``, to which ``juliet`` passes the same
``omega``, with ``f`` the true anomaly:

- the radial-velocity of the star is ``K * (cos(f + omega) + ecc * cos(omega))``: its maximum is at ``f = -omega``, the node;
- the transit is at ``f = pi/2 - omega``.

Not all codes and papers use this convention (see `Householder & Weiss 2022 <https://arxiv.org/abs/2212.06966>`_). The tests
in ``tests/unit/test_orbits.py`` check that ``batman``, ``radvel`` and ``juliet`` do.
"""
import numpy as np

G = 6.67408e-11  # Gravitational constant, mks


def bp_from_r1r2(r1, r2, pl, pu):
    """
    Impact parameter and planet-to-star radius ratio, from the parametrization of Espinoza (2018).

    :param r1: (float or array)
    :param r2: (float or array)
        The parameters, between 0 and 1.

    :param pl: (float)
    :param pu: (float)
        Smallest and largest planet-to-star radius ratio allowed.

    :return: ``b, p``
    """
    Ar = (pu - pl) / (2. + pl + pu)
    if np.ndim(r1) == 0:
        # One sample, as in each evaluation of the likelihood (much faster than np.where):
        if r1 > Ar:
            return (1. + pl) * (1. + (r1 - 1.) / (1. - Ar)), (1. - r2) * pl + r2 * pu
        return (1. + pl) + np.sqrt(r1 / Ar) * r2 * (pu - pl), pu + (pl - pu) * np.sqrt(r1 / Ar) * (1. - r2)

    above = r1 > Ar
    with np.errstate(divide='ignore', invalid='ignore'):  # Ar is zero if pl = pu
        b = np.where(above, (1. + pl) * (1. + (r1 - 1.) / (1. - Ar)), (1. + pl) + np.sqrt(r1 / Ar) * r2 * (pu - pl))
        p = np.where(above, (1. - r2) * pl + r2 * pu, pu + (pl - pu) * np.sqrt(r1 / Ar) * (1. - r2))
    return b, p


def a_from_rho(rho, P):
    """Semi-major axis in stellar radii, from the stellar density (kg/m^3) and the period (days), with Kepler's third law."""
    return ((rho * G * ((P * 24. * 3600.)**2)) / (3. * np.pi))**(1. / 3.)


def ecc_omega_from_ecosomega(ecosomega, esinomega):
    """``ecc, omega`` (omega in radians) from ``ecc * cos(omega)`` and ``ecc * sin(omega)``."""
    return np.sqrt(ecosomega**2 + esinomega**2), np.arctan2(esinomega, ecosomega)


def ecc_omega_from_secosomega(secosomega, sesinomega):
    """``ecc, omega`` (omega in radians) from ``sqrt(ecc) * cos(omega)`` and ``sqrt(ecc) * sin(omega)``."""
    return secosomega**2 + sesinomega**2, np.arctan2(sesinomega, secosomega)


def cos_inclination(a, b, ecc, omega):
    """
    Cosine of the inclination of an orbit of impact parameter ``b`` and semi-major axis ``a`` (in stellar radii). It is larger
    than 1 if no inclination gives that impact parameter.
    """
    ecc_factor = (1. + ecc * np.sin(omega)) / (1. - ecc**2)
    return (b / a) * ecc_factor


def eclipse_impact_parameter(b, ecc, omega):
    """Impact parameter of the eclipse of an orbit whose transit has impact parameter ``b`` (both in stellar radii)."""
    return b * (1. + ecc * np.sin(omega)) / (1. - ecc * np.sin(omega))


def eccentric_anomaly(M, ecc):
    """
    Eccentric anomaly at the mean anomaly ``M``: the solution of Kepler's equation, ``M = E - ecc * sin(E)``. It is between -pi and
    pi. ``ecc`` has to be at least 0 and below 1.
    """
    M = np.remainder(M + np.pi, 2. * np.pi) - np.pi
    # Newton's method, for abs(M), as the solution of -M is -E. Between 0 and pi, E - ecc * sin(E) - M grows with E and is
    # convex. This starting point is never below the solution, so the steps go down to it, whatever ecc is:
    target = np.abs(M)
    E = np.minimum(target + ecc, np.pi)
    for _ in range(100):
        step = (E - ecc * np.sin(E) - target) / (1. - ecc * np.cos(E))
        E = E - step
        if np.max(np.abs(step)) < 1e-12:
            break
    return np.copysign(E, M)


def _transit_minus_periastron(P, ecc, omega):
    """Time from the periastron to the transit closest to it (negative if the transit is first)."""
    f = np.pi / 2. - omega
    E = 2. * np.arctan(np.sqrt((1. - ecc) / (1. + ecc)) * np.tan(f / 2.))
    return P * (E - ecc * np.sin(E)) / (2. * np.pi)


def time_of_periastron(t0, P, ecc, omega):
    """Time of the periastron passage closest to the transit at ``t0``."""
    return t0 - _transit_minus_periastron(P, ecc, omega)


def time_of_transit(tp, P, ecc, omega):
    """Time of the transit closest to the periastron passage at ``tp``."""
    return tp + _transit_minus_periastron(P, ecc, omega)
