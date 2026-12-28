"""
Makes data/references.npz: orbits solved with 40 digits. The tests read that file, and don't run this script.

    pip install mpmath
    python tests/engine/make_references.py

It shares nothing with juliet/engine: Kepler's equation is solved with Newton's method from E = pi, which always converges.
For each time t it stores u = (r/a) cos(f + omega) and v = (r/a) sin(f + omega), rounded to double precision only at the end.
Everything else (separations, RVs, positions, phase angles) follows from u and v without losing digits: see references.py.
"""
import itertools
import sys
from pathlib import Path

import mpmath as mp
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import tolerances as grid  # noqa: E402

mp.mp.dps = 40
TINY = mp.mpf(10)**-34

# Times per orbit: half of the ones around a transit are in the first orbit and half in the last one.
AROUND_THE_ORBIT = [mp.pi * k / 10 for k in range(-10, 11)] + [s * mp.mpf(10)**-k for k in (1, 2, 3) for s in (-1, 1)]
ACROSS = np.linspace(-1.25, 1.25, 11)
RANDOM_ORBITS = 2000


def eccentric_anomaly(M, ecc):
    M = M - 2 * mp.pi * mp.nint(M / (2 * mp.pi))
    E = mp.pi if M >= 0 else -mp.pi
    for _ in range(300):
        step = (E - ecc * mp.sin(E) - M) / (1 - ecc * mp.cos(E))
        E -= step
        if abs(step) < TINY:
            return E
    raise RuntimeError('No convergence for M = {}, ecc = {}'.format(M, ecc))


class Orbit(object):
    """An orbit whose parameters are the given doubles, taken as exact."""

    def __init__(self, P, a, ecc, omega, t0):
        self.P, self.a, self.ecc, self.omega, self.t0 = [mp.mpf(float(x)) for x in (P, a, ecc, omega, t0)]
        self.b_over_a = mp.sqrt(1 - self.ecc**2)
        self.M_transit = self.mean_anomaly(mp.pi / 2 - self.omega)
        self.to_eclipse = self.P * (self.mean_anomaly(3 * mp.pi / 2 - self.omega) - self.M_transit) / (2 * mp.pi)

    def mean_anomaly(self, f):
        """Continuous in f."""
        E = mp.atan2(self.b_over_a * mp.sin(f), self.ecc + mp.cos(f))
        E += 2 * mp.pi * mp.nint((f - E) / (2 * mp.pi))
        return E - self.ecc * mp.sin(E)

    def time(self, M, epoch):
        """The time of the mean anomaly M in the orbit number `epoch`, rounded to a double."""
        return float(self.t0 + self.P * (epoch + (M - self.M_transit) / (2 * mp.pi)))

    def uv(self, t):
        M = 2 * mp.pi * (mp.mpf(t) - self.t0) / self.P + self.M_transit
        E = eccentric_anomaly(M, self.ecc)
        X, Y = mp.cos(E) - self.ecc, self.b_over_a * mp.sin(E)
        c, s = mp.cos(self.omega), mp.sin(self.omega)
        return float(X * c - Y * s), float(X * s + Y * c)

    def crossing_time(self, side):
        """How long the planet takes to move one stellar radius at the middle of the transit (side = 1) or eclipse (-1)."""
        return float(self.P * self.b_over_a / (2 * mp.pi * self.a * (1 + side * self.ecc * mp.sin(self.omega))))

    def times(self, around, across, last):
        """The times over the whole orbit, around the transits and around the eclipses."""
        epochs = np.round(np.linspace(0, last, len(around)))
        orbit = [self.time(M, int(k)) for M, k in zip(around, epochs)]
        sides = []
        for side, middle in ((1, self.t0), (-1, self.t0 + self.to_eclipse)):
            crossing = self.crossing_time(side)
            sides.append([float(middle + k * self.P + float(x) * crossing)
                          for k, x in zip([0] * (len(across) // 2) + [last] * (len(across) // 2), across)])
        return orbit, sides[0], sides[1]


def tabulate(orbits, times):
    """Array (orbit, time, [t, u, v])."""
    return np.array([[(t,) + orbit.uv(t) for t in ts] for orbit, ts in zip(orbits, times)])


def last_epoch(P):
    return max(1, round(grid.BASELINE / P))


def kepler_references():
    M = [s * m for m in [10.**-k for k in range(1, 13)] + list(np.linspace(0.05, np.pi, 40)) for s in (-1, 1)] + [0.]
    out = []
    for ecc in (0., 1e-6, 0.01, 0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999, 0.9999, 0.99999):
        for m in M:
            E = eccentric_anomaly(mp.mpf(float(m)), mp.mpf(ecc))
            out.append((float(m), ecc, float(mp.sin(E)), float(mp.cos(E))))
    return np.array(out)


def grid_references():
    parameters = [(P, a, ecc, np.radians(omega), grid.EPOCH) for ecc in grid.ECCENTRICITIES
                  for (P, a), omega in itertools.product(grid.PERIODS_AND_A, grid.OMEGAS_DEG if ecc else (90.,))]
    orbits = [Orbit(*p) for p in parameters]
    across = np.concatenate([ACROSS, ACROSS])
    times = [orbit.times(AROUND_THE_ORBIT, across, last_epoch(p[0])) for orbit, p in zip(orbits, parameters)]
    return parameters, orbits, times


def random_references():
    rng = np.random.default_rng(20261227)
    parameters, more = [], []
    while len(parameters) < RANDOM_ORBITS:
        P = 10**rng.uniform(-0.3, 3.6)
        a = 4.2 * P**(2. / 3.) * rng.uniform(0.6, 1.6)
        ecc = rng.uniform(0., 0.99)
        if a * (1. - ecc) < grid.SMALLEST_PERIASTRON:
            continue
        parameters.append((P, a, ecc, rng.uniform(0., 2. * np.pi), rng.uniform(2450000., 2461000.)))
        # Impact parameter, rp, cos(i) and node of the astrometry:
        more.append((rng.uniform(0., 1.05), rng.uniform(0.005, 0.25), rng.uniform(-1., 1.), rng.uniform(0., 2. * np.pi)))
    orbits = [Orbit(*p) for p in parameters]
    times = [orbit.times([mp.mpf(x) for x in rng.uniform(-np.pi, np.pi, 6)], rng.uniform(-1.25, 1.25, 4),
                         last_epoch(p[0])) for orbit, p in zip(orbits, parameters)]
    return parameters, more, orbits, times


def main():
    out = {'kepler': kepler_references()}
    parameters, orbits, times = grid_references()
    everything = {'grid': (parameters, orbits, times)}
    parameters, more, orbits, times = random_references()
    out['random_more'] = np.array(more)
    everything['random'] = (parameters, orbits, times)
    for name, (parameters, orbits, times) in everything.items():
        out[name + '_parameters'] = np.array(parameters)
        out[name + '_to_eclipse'] = np.array([float(orbit.to_eclipse) for orbit in orbits])
        for k, where in enumerate(('orbit', 'transit', 'eclipse')):
            out['{}_{}'.format(name, where)] = tabulate(orbits, [t[k] for t in times])
    (HERE / 'data').mkdir(exist_ok=True)
    np.savez_compressed(HERE / 'data' / 'references.npz', **out)
    print({name: value.shape for name, value in out.items()})


if __name__ == '__main__':
    main()
