"""
The orbits, with the calculations in C (_orbit.c). The functions are the ones of _numpy.py, where they are explained.

This file checks the parameters, as _numpy.py does, and prepares the arrays: _orbit.c takes contiguous arrays of doubles.
"""
import functools

import numpy as np

from . import _numpy, _orbit
from ._numpy import _eccentricity, _finite, _inclination, _positive, _side_and_dmax, time_to_eclipse  # noqa: F401


def _call(function, components, t, *parameters):
    """The components that a function of _orbit.c gives at the times t, each with the shape of t."""
    t = np.asarray(t, dtype=float)
    out = np.empty((components, t.size))
    function(t.ravel(), out, *parameters)
    if t.ndim == 1:
        return out
    return [component.reshape(t.shape)[()] for component in out]


def _shape(P, t0, ecc, omega):
    return _positive('P', P), _finite('t0', t0), _eccentricity(ecc), _finite('omega', omega)


def _same_documentation(function):
    return functools.wraps(getattr(_numpy, function.__name__), assigned=('__doc__',), updated=())(function)


@_same_documentation
def kepler(M, ecc):
    sinE, cosE = _call(_orbit.kepler, 2, M, _eccentricity(ecc))
    return sinE, cosE


@_same_documentation
def in_plane(t, P, t0, ecc, omega):
    X, Y = _call(_orbit.in_plane, 2, t, *_shape(P, t0, ecc, omega))
    return X, Y


@_same_documentation
def positions(t, P, t0, ecc, omega, inc, a):
    x, y, z = _call(_orbit.positions, 3, t, *_shape(P, t0, ecc, omega), _inclination(inc), _positive('a', a))
    return x, y, z


@_same_documentation
def direction_of_motion(t, P, t0, ecc, omega, inc):
    return _call(_orbit.direction_of_motion, 1, t, *_shape(P, t0, ecc, omega), _inclination(inc))[0]


@_same_documentation
def separations(t, P, t0, ecc, omega, inc, a, side='transit', dmax=np.inf):
    shape, inc, a = _shape(P, t0, ecc, omega), _inclination(inc), _positive('a', a)
    _side_and_dmax(side, dmax)
    return _call(_orbit.separations, 1, t, *shape, inc, a, side == 'eclipse', dmax)[0]


@_same_documentation
def phase_angle(t, P, t0, ecc, omega, inc, a):
    angle, distance = _call(_orbit.phase_angle, 2, t, *_shape(P, t0, ecc, omega), _inclination(inc), _positive('a', a))
    return angle, distance


@_same_documentation
def light_travel_delay(t, P, t0, ecc, omega, inc, a, stellar_radius):
    stellar_radius = _positive('stellar_radius', stellar_radius)
    _, _, z = positions(t, P, t0, ecc, omega, inc, a)
    return _numpy._delay(z, ecc, omega, inc, a, stellar_radius)


@_same_documentation
def radial_velocity(t, P, t0, ecc, omega, K):
    return _call(_orbit.radial_velocity, 1, t, *_shape(P, t0, ecc, omega), _finite('K', K))[0]
