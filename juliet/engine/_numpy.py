"""
The orbits, in NumPy. This is the reference version: the one to read.

Conventions, the same in every function:

- Times and periods are in days, and angles in radians. Distances are in stellar radii, and so is the semi-major axis a.
- omega is the argument of periastron of the orbit of the star, as in batman, radvel and juliet/orbits.py.
- t0 is the time of transit (inferior conjunction), where the true anomaly is pi/2 - omega. For the eclipses too.
- Positions are those of the planet with respect to the star: x and y on the sky, and z towards the observer. So z is
  positive in transit.
- t is a number or an array of any shape, and so is what comes back. A time that isn't finite gives NaN. A parameter that
  isn't finite, or that has no meaning (ecc outside [0, 1), P or a not positive, inc outside [0, pi]) raises a ValueError.
"""
import math

import numpy as np

TWO_PI = 2. * np.pi

# What separations gives where the planet doesn't cover the star nor is covered by it. The same number as in batman.
FAR = 100.

# Metres in a solar radius (IAU 2015, Resolution B3) and metres per day at the speed of light:
SOLAR_RADIUS = 6.957e8
LIGHT_METRES_PER_DAY = 299792458. * 86400.


def _finite(name, value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError('{} has to be a finite number, and it is {}.'.format(name, value))
    return value


def _positive(name, value):
    value = _finite(name, value)
    if value <= 0.:
        raise ValueError('{} has to be positive, and it is {}.'.format(name, value))
    return value


def _eccentricity(ecc):
    ecc = _finite('ecc', ecc)
    if not 0. <= ecc < 1.:
        raise ValueError('ecc has to be at least 0 and below 1, and it is {}.'.format(ecc))
    return ecc


def _inclination(inc):
    inc = _finite('inc', inc)
    if not 0. <= inc <= np.pi:
        raise ValueError('inc has to be between 0 and pi radians, and it is {}.'.format(inc))
    return inc


def _side_and_dmax(side, dmax):
    if side not in ('transit', 'eclipse'):
        raise ValueError("side has to be 'transit' or 'eclipse', and it is {!r}.".format(side))
    if not dmax > 0.:
        raise ValueError('dmax has to be positive, and it is {}.'.format(dmax))


def _cycles(x):
    """x without its whole cycles: between -0.5 and 0.5. Infinity gives NaN."""
    with np.errstate(invalid='ignore'):
        return x - np.rint(x)


def _solve(M, ecc):
    """sin(E) and cos(E) for mean anomalies M between -pi and pi, or a rounding error away from them."""
    if ecc == 0.:
        return np.sin(M), np.cos(M)
    # The starting point of Markley (1995), with his names. It is the root of a cubic equation, whose error is below 0.001
    # radians. By symmetry it is enough to solve for |M|:
    m = np.abs(M)
    alpha = (3. * np.pi + 1.6 * (np.pi - m) / (1. + ecc)) / (np.pi - 6. / np.pi)
    d = 3. * (1. - ecc) + alpha * ecc
    r = (3. * alpha * d * (d - 1. + ecc) + m * m) * m
    q = 2. * alpha * d * (1. - ecc) - m * m
    w = np.cbrt(r + np.sqrt(q * q * q + r * r))**2
    E = (2. * r * w / (w * w + w * q + q * q) + m) / d
    # One Householder step of third order. f is Kepler's equation, written so that it doesn't lose digits when ecc is
    # close to 1 and E to 0; f1, f2 and f3 are its derivatives:
    sinE, cosE = np.sin(E), np.cos(E)
    f = ecc * (E - sinE) + (1. - ecc) * E - m
    f1, f2, f3 = 1. - ecc * cosE, ecc * sinE, ecc * cosE
    E = E - f * (f1 * f1 - f * f2 / 2.) / (f1 * (f1 * f1 - f * f2) + f * f * f3 / 6.)
    return np.copysign(np.sin(E), M), np.cos(E)


def _transit_mean_anomaly(ecc, omega):
    """The mean anomaly at t0."""
    return _mean_anomaly(np.pi / 2. - omega, ecc)


def _mean_anomaly(f, ecc):
    """The mean anomaly at a true anomaly f, on its same orbit: if f grows by 2 pi, so does it."""
    E = np.arctan2(np.sqrt(1. - ecc * ecc) * np.sin(f), ecc + np.cos(f))
    return E - ecc * np.sin(E) + TWO_PI * np.rint((f - E) / TWO_PI)


def _anomalies(t, P, t0, ecc, omega):
    """sin(E) and cos(E) at the times t. The subtraction t - t0 goes first, because it has no rounding error."""
    cycles = _cycles((np.asarray(t, dtype=float) - t0) / P)
    return kepler(TWO_PI * cycles + _transit_mean_anomaly(ecc, omega), ecc)


def _towards(sinE, cosE, ecc, omega):
    """
    r cos(f + omega) and r sin(f + omega), in units of a. The first one is along the line of nodes. The second one is
    along the direction of the transit, in the plane of the orbit.
    """
    X, Y = cosE - ecc, np.sqrt(1. - ecc * ecc) * sinE
    cos_omega, sin_omega = np.cos(omega), np.sin(omega)
    return X * cos_omega - Y * sin_omega, X * sin_omega + Y * cos_omega


def _delay(z, ecc, omega, inc, a, stellar_radius):
    """The light-travel delay from the positions z, in days."""
    ecc = float(ecc)
    at_transit = a * (1. - ecc * ecc) / (1. + ecc * np.sin(omega)) * np.sin(inc)
    return (at_transit - z) * (stellar_radius * SOLAR_RADIUS / LIGHT_METRES_PER_DAY)


def kepler(M, ecc):
    """
    sin(E) and cos(E), where E is the eccentric anomaly that solves Kepler's equation, M = E - ecc sin(E).

    The starting point of Markley (1995, doi:10.1007/BF00691917) and one Householder step of third order. It has no
    iterations, so how long it takes doesn't depend on the eccentricity.

    :param M: (float or array) Mean anomaly, in radians.
    :param ecc: (float) Eccentricity.
    """
    ecc = _eccentricity(ecc)
    M = np.asarray(M, dtype=float)
    with np.errstate(invalid='ignore'):
        M = M - TWO_PI * np.rint(M / TWO_PI)
    sinE, cosE = _solve(M, ecc)
    return sinE[()], cosE[()]


def in_plane(t, P, t0, ecc, omega):
    """
    Position in the plane of the orbit, in units of the semi-major axis: X towards the periastron and Y 90 degrees ahead.
    They are the X and Y that multiply the Thiele-Innes constants.
    """
    P, t0, ecc, omega = _positive('P', P), _finite('t0', t0), _eccentricity(ecc), _finite('omega', omega)
    sinE, cosE = _anomalies(t, P, t0, ecc, omega)
    return cosE - ecc, np.sqrt(1. - ecc * ecc) * sinE


def positions(t, P, t0, ecc, omega, inc, a):
    """The position x, y, z of the planet with respect to the star, in stellar radii."""
    P, t0, ecc, omega = _positive('P', P), _finite('t0', t0), _eccentricity(ecc), _finite('omega', omega)
    inc, a = _inclination(inc), _positive('a', a)
    along_nodes, along_transit = _towards(*_anomalies(t, P, t0, ecc, omega), ecc, omega)
    return -a * along_nodes, -a * np.cos(inc) * along_transit, a * np.sin(inc) * along_transit


def direction_of_motion(t, P, t0, ecc, omega, inc):
    """
    The direction in which the planet moves on the sky with respect to the star: the angle from x towards y, in radians,
    between -pi and pi. It is close to 0 in a transit, and exactly 0 at the middle of the transit of a circular orbit.

    It is the direction of the velocity, which is proportional to sin(f + omega) + ecc sin(omega) along x, and to
    -cos(i) (cos(f + omega) + ecc cos(omega)) along y. The terms with ecc are there because the distance to the star changes.
    """
    P, t0, ecc, omega = _positive('P', P), _finite('t0', t0), _eccentricity(ecc), _finite('omega', omega)
    inc = _inclination(inc)
    sinE, cosE = _anomalies(t, P, t0, ecc, omega)
    along_nodes, along_transit = _towards(sinE, cosE, ecc, omega)
    r = 1. - ecc * cosE
    return np.arctan2(-np.cos(inc) * (along_nodes / r + ecc * np.cos(omega)), along_transit / r + ecc * np.sin(omega))


def separations(t, P, t0, ecc, omega, inc, a, side='transit', dmax=np.inf):
    """
    Separation on the sky between the centres of the planet and the star, in stellar radii.

    It is 100 when the planet is on the other side of its orbit (behind the star for a transit, in front of it for an
    eclipse), and at the times when the separation can't be below dmax. Kepler's equation isn't solved for these.

    :param side: (string) 'transit' or 'eclipse'. In both cases, t0 is the time of transit.
    :param dmax: (float) Only separations below this one matter: 1 + rp, plus any margin. By default, all of them do.
    """
    P, t0, ecc, omega = _positive('P', P), _finite('t0', t0), _eccentricity(ecc), _finite('omega', omega)
    inc, a = _inclination(inc), _positive('a', a)
    _side_and_dmax(side, dmax)

    t = np.asarray(t, dtype=float)
    cycles = _cycles((t.ravel() - t0) / P)
    M0 = _transit_mean_anomaly(ecc, omega)
    solve = slice(None)
    # |x| = r |sin(f - f_middle)| and r is at least a (1 - ecc). So the separation is below dmax only when
    # |sin(f - f_middle)| < dmax / (a (1 - ecc)), which is a range of mean anomalies:
    reach = dmax / (a * (1. - ecc))
    if reach < 1.:
        f_middle = (np.pi / 2. if side == 'transit' else -np.pi / 2.) - omega
        first = _mean_anomaly(f_middle - np.arcsin(reach), ecc)
        last = _mean_anomaly(f_middle + np.arcsin(reach), ecc)
        # Count the cycles from the middle of that range, so that it is never split in two:
        middle = (first + last) / 2.
        cycles = _cycles(cycles + (M0 - middle) / TWO_PI)
        M0 = middle
        # The margin is for the rounding errors. The comparison is written so that NaN is solved too, and gives NaN:
        half = (last - first) / 2. / TWO_PI * (1. + 1e-9) + 1e-12
        solve = np.flatnonzero(~(np.abs(cycles) >= half))

    along_nodes, along_transit = _towards(*kepler(TWO_PI * cycles[solve] + M0, ecc), ecc, omega)
    d = a * np.sqrt(along_nodes**2 + (along_transit * np.cos(inc))**2)
    d[along_transit <= 0. if side == 'transit' else along_transit >= 0.] = FAR
    out = np.full(t.size, FAR)
    out[solve] = d
    return out.reshape(t.shape)[()]


def phase_angle(t, P, t0, ecc, omega, inc, a):
    """
    What the phase curves need: the angle between the star and the observer seen from the planet, in radians, and the
    distance between the planet and the star, in stellar radii. The angle is 0 when the whole day side is seen (at the
    eclipse, if inc = pi/2) and pi when none of it is (at the transit).

    The light reflected by a Lambertian sphere of geometric albedo Ag, relative to that of the star, is
    Ag (rp / distance)^2 (sin(angle) + (pi - angle) cos(angle)) / pi.
    """
    x, y, z = positions(t, P, t0, ecc, omega, inc, a)
    # Not arccos(-z / distance), which loses half of the digits close to 0 and to pi:
    on_sky = np.hypot(x, y)
    return np.arctan2(on_sky, -z), np.hypot(on_sky, z)


def light_travel_delay(t, P, t0, ecc, omega, inc, a, stellar_radius):
    """
    How much later the light that leaves the planet at the times t arrives, compared with the light that leaves it at the
    transit, in days. It is 0 at t0, and close to 2 a sin(inc) stellar radii over the speed of light at the eclipse.

    What is observed at a time T left the planet at T - delay. juliet's correction takes the delay at T instead of at the
    time when the light left, and it is t = T - light_travel_delay(T, ...). Doing it twice,
    t = T - light_travel_delay(T - light_travel_delay(T, ...), ...), leaves about a millisecond or less for a star like the Sun.

    :param stellar_radius: (float) Radius of the star, in solar radii.
    """
    stellar_radius = _positive('stellar_radius', stellar_radius)
    _, _, z = positions(t, P, t0, ecc, omega, inc, a)
    return _delay(z, ecc, omega, inc, a, stellar_radius)


def radial_velocity(t, P, t0, ecc, omega, K):
    """Radial velocity of the star, K (cos(f + omega) + ecc cos(omega)), in the units of K."""
    P, t0, ecc, omega = _positive('P', P), _finite('t0', t0), _eccentricity(ecc), _finite('omega', omega)
    K = _finite('K', K)
    sinE, cosE = _anomalies(t, P, t0, ecc, omega)
    along_nodes, _ = _towards(sinE, cosE, ecc, omega)
    return K * (along_nodes / (1. - ecc * cosE) + ecc * np.cos(omega))


def time_to_eclipse(P, ecc, omega):
    """
    Time from the transit to the next eclipse (superior conjunction), in days, without the light-travel delay. It is P/2 if
    the orbit is circular. The time of transit from a time of eclipse is t0 = t_secondary - time_to_eclipse(P, ecc, omega).
    """
    P, ecc, omega = _positive('P', P), _eccentricity(ecc), _finite('omega', omega)
    f_transit = np.pi / 2. - omega
    return P * (_mean_anomaly(f_transit + np.pi, ecc) - _mean_anomaly(f_transit, ecc)) / TWO_PI
