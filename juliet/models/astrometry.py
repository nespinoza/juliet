"""
The motion of a star on the sky, as astrometry sees it: its position and proper motion, its parallax, and its orbits around the
barycenter of the system, one for each planet.

**Units.** Positions, parallaxes and the sizes of the orbits are in milliarcseconds (mas), and times and periods in days. All angles
here are in **radians**, as in ``juliet/orbits.py``. ``omega_p1``, ``Omega_p1`` and ``inc_p1``, in contrast, are in degrees.

**Directions.** Positions are offsets towards the east (in right ascension, times the cosine of the declination) and towards the
north (in declination). Angles on the sky go from north through east: along a scan of angle 0, the coordinate of the star grows
towards the north, and along one of angle pi/2, towards the east. The epoch astrometry of Gaia uses the same definitions.

**Orbits.** They are those of the star, so ``omega`` is the one of ``juliet/orbits.py``. ``node`` is the position angle of the
ascending node, the point where the star crosses the plane of the sky moving away from us. With an inclination below pi/2, the
star turns on the sky from north through east; above it, the other way.
"""
import numpy as np

from .. import orbits

AU = 149597870700.  # Astronomical unit, m
YEAR = 365.25  # Julian year, days


def thiele_innes(alphastar, cosi, omega, node):
    """
    The Thiele-Innes constants ``A, B, F, G`` of an orbit of semi-major axis ``alphastar``. With ``E`` the eccentric anomaly,
    ``X = cos(E) - ecc`` and ``Y = sqrt(1 - ecc**2) * sin(E)``, the star is at ``A * X + F * Y`` towards the north and at
    ``B * X + G * Y`` towards the east.
    """
    cosw, sinw, cosn, sinn = np.cos(omega), np.sin(omega), np.cos(node), np.sin(node)
    A = alphastar * (cosw * cosn - sinw * sinn * cosi)
    B = alphastar * (cosw * sinn + sinw * cosn * cosi)
    F = alphastar * (-sinw * cosn - cosw * sinn * cosi)
    G = alphastar * (-sinw * sinn + cosw * cosn * cosi)
    return A, B, F, G


def orbit(t, P, t0, ecc, omega, cosi, node, alphastar):
    """
    Position of the star with respect to the barycenter, at the times ``t``.

    :param t0: (float)
        Time of transit (of inferior conjunction, if the planet doesn't transit), as in the other models.

    :param cosi: (float)
        Cosine of the inclination, between -1 and 1.

    :param alphastar: (float)
        Semi-major axis of the orbit of the star, in mas (the astrometric signature of the planet).

    :return: ``east, north``, in mas
    """
    tp = orbits.time_of_periastron(t0, P, ecc, omega)
    E = orbits.eccentric_anomaly(2. * np.pi * (t - tp) / P, ecc)
    X, Y = np.cos(E) - ecc, np.sqrt(1. - ecc**2) * np.sin(E)
    A, B, F, G = thiele_innes(alphastar, cosi, omega, node)
    return B * X + G * Y, A * X + F * Y


def alphastar_from_K(K, P, ecc, cosi, plx):
    """
    Semi-major axis of the orbit of the star, in mas, from its radial-velocity semi-amplitude ``K`` (m/s) and its parallax
    ``plx`` (mas). Both describe the same orbit, so no mass is needed.
    """
    a = K * P * 86400. * np.sqrt(1. - ecc**2) / (2. * np.pi * np.sqrt(1. - cosi**2))
    return plx * a / AU


def along_scan(east, north, sin_scan, cos_scan):
    """Coordinate of a position along a scan, given the sine and the cosine of the angle of the scan."""
    return east * sin_scan + north * cos_scan
