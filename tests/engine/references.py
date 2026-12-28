"""
What the 40-digit orbits of data/references.npz give for each kind of data.

The file has u = (r/a) cos(f + omega) and v = (r/a) sin(f + omega) in double precision. The formulas here lose no digits
from there: their relative error is a few times 1e-16.
"""
from pathlib import Path

import numpy as np

from juliet.models.astrometry import thiele_innes

C = 299792458.
SOLAR_RADIUS = 6.957e8


class Orbit(object):
    """One orbit of the file: its parameters, and t, u and v for its times over the 'orbit', the 'transit' and the 'eclipse'."""

    def __init__(self, parameters, to_eclipse, orbit, transit, eclipse, more=None):
        self.P, self.a, self.ecc, self.omega, self.t0 = [float(x) for x in parameters]
        self.to_eclipse, self.more = float(to_eclipse), more
        # Contiguous, because catwoman and batman's _getf give wrong numbers, in silence, for the column of a table:
        self.tables = {name: np.ascontiguousarray(table.T)
                       for name, table in (('orbit', orbit), ('transit', transit), ('eclipse', eclipse))}
        self.shape = self.P, self.t0, self.ecc, self.omega

    def __repr__(self):
        return 'P={0.P:.6g} a={0.a:.6g} ecc={0.ecc:.6g} omega={0.omega:.6g} t0={0.t0!r}'.format(self)

    def times(self, where='orbit'):
        return self.tables[where][0]

    def everywhere(self):
        """t, u and v at all the times of the orbit."""
        return np.concatenate([self.tables[k] for k in ('orbit', 'transit', 'eclipse')], axis=1)

    def inclination(self, b, side):
        """The one that gives the impact parameter b at the middle of the transit or the eclipse."""
        sign = 1. if side == 'transit' else -1.
        return np.arccos(b / (self.a * (1. - self.ecc**2) / (1. + sign * self.ecc * np.sin(self.omega))))

    def separations(self, inc, where):
        """100 on the other side of the orbit."""
        _, u, v = self.tables[where]
        d = self.a * np.sqrt(u**2 + (v * np.cos(inc))**2)
        return np.where(v > 0. if where == 'transit' else v < 0., d, 100.)

    def radial_velocity(self, K):
        t, u, v = self.everywhere()
        return t, K * (u / np.hypot(u, v) + self.ecc * np.cos(self.omega))

    def on_sky(self, alphastar, cosi, node):
        """Position of the star with respect to the barycenter: t, east and north, in the units of alphastar."""
        t, u, v = self.everywhere()
        return (t, alphastar * (u * np.sin(node) + v * np.cos(node) * cosi),
                alphastar * (u * np.cos(node) - v * np.sin(node) * cosi))

    def positions(self, inc):
        t, u, v = self.everywhere()
        return t, -self.a * u, -self.a * v * np.cos(inc), self.a * v * np.sin(inc)

    def direction_of_motion(self, inc, where='transit'):
        """The angle from x towards y of the velocity on the sky."""
        t, u, v = self.tables[where]
        r = np.hypot(u, v)
        along_x, along_y = v / r + self.ecc * np.sin(self.omega), -np.cos(inc) * (u / r + self.ecc * np.cos(self.omega))
        return t, np.arctan2(along_y, along_x)

    def phase_angle(self, inc):
        t, u, v = self.everywhere()
        return t, np.arctan2(np.hypot(u, v * np.cos(inc)), -v * np.sin(inc))

    def lambertian(self, inc, rp, albedo=1.):
        t, u, v = self.everywhere()
        _, angle = self.phase_angle(inc)
        return t, albedo * (rp / self.a)**2 / (u**2 + v**2) * (np.sin(angle) + (np.pi - angle) * np.cos(angle)) / np.pi

    def light_travel(self, inc):
        """Seconds, for a star of one solar radius."""
        t, _, v = self.everywhere()
        at_transit = (1. - self.ecc**2) / (1. + self.ecc * np.sin(self.omega))
        return t, self.a * np.sin(inc) * (at_transit - v) * SOLAR_RADIUS / C


def load():
    with np.load(Path(__file__).parent / 'data' / 'references.npz') as f:
        data = {name: f[name] for name in f.files}
    out = {'kepler': data['kepler']}
    for name in ('grid', 'random'):
        n = len(data[name + '_parameters'])
        columns = [data['{}_{}'.format(name, k)] for k in ('parameters', 'to_eclipse', 'orbit', 'transit', 'eclipse')]
        more = data.get(name + '_more', [None] * n)
        out[name] = [Orbit(*row) for row in zip(*columns, more)]
    return out


REFERENCES = load()


def engine_on_sky(engine, orbit, t, alphastar, cosi, node):
    """The astrometry with the engine's X and Y: east and north."""
    X, Y = engine.in_plane(t, *orbit.shape)
    A, B, F, G = thiele_innes(alphastar, cosi, orbit.omega, node)
    return B * X + G * Y, A * X + F * Y


def engine_lambertian(engine, orbit, t, inc, rp, albedo=1.):
    angle, distance = engine.phase_angle(t, *orbit.shape, inc, orbit.a)
    return albedo * (rp / distance)**2 * (np.sin(angle) + (np.pi - angle) * np.cos(angle)) / np.pi
