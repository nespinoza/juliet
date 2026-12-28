"""
Gives batman and catwoman separations calculated elsewhere.

Their light_curve only calculates the orbit if its parameters differ from the ones it stored. So it is enough to store
those parameters together with the separations. This uses attributes of TransitModel, and none of its private functions.
"""
import ctypes

import batman
import numpy as np

ORBIT = ('t0', 'per', 'a', 'inc', 'ecc', 'w', 't_secondary')


def give(model, params, d):
    """Makes model.light_curve(params) use the separations d. For an eclipse, params.t0 must be its time of transit."""
    model.ds = np.ascontiguousarray(d, dtype=float)
    for name in ORBIT:
        setattr(model, name, getattr(params, name))


def give_catwoman(model, params, d, x, y, psi):
    """
    The same for catwoman, that also needs the position of the planet, and the direction psi of its motion on the sky.

    catwoman's own psi is exact only for a circular orbit: it leaves out the change of the distance to the star. See
    psi_of_catwoman.
    """
    # At the middle of the transit d is |y|. If rounding leaves it below, catwoman's flux is wrong by about 100 ppm:
    give(model, params, np.maximum(d, np.abs(y)))
    model.X, model.Y, model.psi = [np.ascontiguousarray(value) for value in (x, y, psi)]
    # light_curve adds these two only if it calculates the orbit or if phi changes:
    model.phi = params.phi * np.pi / 180.
    model.phi2 = model.phi + model.psi


def psi_of_catwoman(x, z, inc):
    """What catwoman 1.1.0 uses, -arctan(cos(i) cot(f + omega)). inc is in radians."""
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.arctan(np.cos(inc) * np.sin(inc) * x / z)


def batman_params(rp, u=(0.4, 0.3), limb_dark='quadratic', **orbit):
    params = batman.TransitParams()
    params.t0, params.per, params.a, params.inc, params.ecc, params.w = 0., 1., 10., 90., 0., 90.
    params.rp, params.u, params.limb_dark, params.fp, params.t_secondary = rp, list(u), limb_dark, 0.1 * rp**2, 0.5
    for name, value in orbit.items():
        setattr(params, name, value)
    return params


def batman_flux(d, rp, side='transit'):
    """batman's flux at the separations d. The eclipses have a depth of a tenth of rp^2."""
    params = batman_params(rp)
    # One time is enough to make the model: light_curve uses the separations, and not the times.
    model = batman.TransitModel(params, np.zeros(1), transittype='primary' if side == 'transit' else 'secondary')
    give(model, params, np.ravel(d))
    flux = model.light_curve(params).reshape(np.shape(d))
    # At a separation of exactly 1 - rp, batman prints "Convergence failure in ellpic_bulirsch" and gives the right flux.
    # Without this, C keeps the messages until Python ends, when pytest can't capture them any more:
    ctypes.CDLL(None).fflush(None)
    return flux
