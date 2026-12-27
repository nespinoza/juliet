"""
Simulated astrometry of a star with planets, written from the definitions and not with juliet's model, so that it can test it.
"""
import numpy as np
from scipy.optimize import brentq

J2017_5 = 2457936.875
# A star like Gaia-4, with a planet of 11 Jupiter masses (mas, mas per year, days, degrees, m/s):
PARAMETERS = {'dra_Gaia': 0.3, 'ddec_Gaia': -0.2, 'pmra': -75.5, 'pmdec': 18., 'plx': 13.6, 'sigma_w_Gaia': 0.02,
              'P_p1': 575., 't0_p1': 2458100., 'ecc_p1': 0.35, 'omega_p1': 200., 'alphastar_p1': 0.26, 'inc_p1': 120., 'Omega_p1': 170.}


def orbit_of_the_star(t, tp, P, ecc, omega, inc, node):
    """
    Position of the star, in units of its semi-major axis, from the textbook rotations of its orbit. X points north, Y east and
    Z away from us; node is the position angle of the ascending node (where Z increases). Angles in radians.
    """
    M = 2. * np.pi * (t - tp) / P
    E = np.array([brentq(lambda E: E - ecc * np.sin(E) - m, m - 1., m + 1., xtol=1e-14) for m in M])
    x, y = np.cos(E) - ecc, np.sqrt(1. - ecc**2) * np.sin(E)
    # Rotate by omega in the plane of the orbit, by the inclination around the line of nodes, and by the node in the sky:
    x, y = x * np.cos(omega) - y * np.sin(omega), x * np.sin(omega) + y * np.cos(omega)
    y, z = y * np.cos(inc), y * np.sin(inc)
    return x * np.cos(node) - y * np.sin(node), x * np.sin(node) + y * np.cos(node), z


def time_of_periastron(t0, P, ecc, omega):
    """The periastron before or after t0, when the planet is between us and the star (the star's true anomaly is pi/2 - omega)."""
    f = np.pi / 2. - omega
    # The mean anomaly, integrated from the periastron: the radius sweeps the same area in the same time.
    angles = np.linspace(0., f, 20001)
    r_squared = ((1. - ecc**2) / (1. + ecc * np.cos(angles)))**2
    area = np.sum(0.5 * (r_squared[1:] + r_squared[:-1]) * np.diff(angles))
    return t0 - P * area / (2. * np.pi * np.sqrt(1. - ecc**2))


def scans(n=90, seed=31):
    """Times, position angles of the scans (degrees) and parallax factors, more or less like those of Gaia in five years."""
    random = np.random.RandomState(seed)
    t = np.sort(random.uniform(-3. * 365.25, 2.5 * 365.25, n)) + J2017_5
    angle = random.uniform(-180., 180., n)
    # The parallax moves the star in an ellipse once a year:
    year = 2. * np.pi * (t - J2017_5) / 365.25
    east, north = np.cos(year), 0.6 * np.sin(year)
    return t, angle, east * np.sin(np.radians(angle)) + north * np.cos(np.radians(angle))


def simulate(parameters=PARAMETERS, instrument='Gaia', n=90, error=0.03, seed=31):
    """
    The arguments of juliet.astrometry_likelihood for a star with these parameters (one planet, or none if there is no alphastar_p1),
    with Gaussian noise.
    """
    q = parameters
    t, angle, parallax_factor = scans(n, seed)
    years = (t - J2017_5) / 365.25
    east = q['dra_' + instrument] + q['pmra'] * years
    north = q['ddec_' + instrument] + q['pmdec'] * years
    if 'alphastar_p1' in q:
        omega, inc, node = np.radians([q['omega_p1'], q['inc_p1'], q['Omega_p1']])
        tp = time_of_periastron(q['t0_p1'], q['P_p1'], q['ecc_p1'], omega)
        x, y, _ = orbit_of_the_star(t, tp, q['P_p1'], q['ecc_p1'], omega, inc, node)
        north, east = north + q['alphastar_p1'] * x, east + q['alphastar_p1'] * y
    abscissa = east * np.sin(np.radians(angle)) + north * np.cos(np.radians(angle)) + q['plx'] * parallax_factor
    noise = np.random.RandomState(seed + 1).normal(0., np.hypot(error, q['sigma_w_' + instrument]), n)
    return {'t': t, 'abscissa': abscissa + noise, 'err': np.full(n, error), 'scan_angle': angle, 'parallax_factor': parallax_factor}
