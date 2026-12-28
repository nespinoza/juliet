"""
The orbits against the 40-digit references, in the units of each kind of data: over a grid, and for random orbits.

The largest error at any time of any orbit has to be below the limits of tolerances.py.
"""
import itertools

import numpy as np
import pytest

from engine import tolerances as tol
from engine.references import REFERENCES, engine_lambertian, engine_on_sky
from support.separations import batman_flux

pytestmark = pytest.mark.unit

SETS = {'ecc={:g}'.format(ecc): [o for o in REFERENCES['grid'] if o.ecc == ecc] for ecc in tol.ECCENTRICITIES}
SETS['random'] = REFERENCES['random']
over_orbits = pytest.mark.parametrize('name', SETS)
SIDES = ('transit', 'eclipse')


def with_a_star(orbits):
    """The orbits that stay well out of the star."""
    return [o for o in orbits if o.a * (1. - o.ecc) >= tol.SMALLEST_PERIASTRON]


def largest(errors):
    """The largest error and its orbit. errors: a list of (orbit, array)."""
    worst = max(errors, key=lambda e: np.max(np.abs(e[1])))
    assert all(np.all(np.isfinite(error)) for _, error in errors)
    return np.max(np.abs(worst[1])), worst[0]


def assert_below(limit, errors):
    error, orbit = largest(errors)
    assert error < limit, 'error of {:.2e} (limit {:.0e}) for {}'.format(error, limit, orbit)


def crossings(name, side):
    """(orbit, inclination, planet-to-star radius ratios) for every transit or eclipse of a set."""
    for orbit in with_a_star(SETS[name]):
        if orbit.more is None:
            for b in tol.IMPACT_PARAMETERS:
                yield orbit, orbit.inclination(b, side), tol.RADII
        else:
            yield orbit, orbit.inclination(orbit.more[0], side), orbit.more[1:2]


def test_the_references_are_the_grid():
    expected = {(P, a, ecc, np.radians(w)) for ecc in tol.ECCENTRICITIES
                for (P, a), w in itertools.product(tol.PERIODS_AND_A, tol.OMEGAS_DEG if ecc else (90.,))}
    assert len(expected) == 325 and len(REFERENCES['random']) == 2000
    assert {(o.P, o.a, o.ecc) for o in REFERENCES['grid']} == {e[:3] for e in expected}
    np.testing.assert_allclose(sorted(o.omega for o in REFERENCES['grid']), sorted(e[3] for e in expected), rtol=1e-15)
    assert {o.t0 for o in REFERENCES['grid']} == {tol.EPOCH}
    # Ten years of data, and transits that are seen from before the first contact to after the last one:
    for orbit in REFERENCES['grid']:
        assert np.ptp(orbit.times()) > 0.9 * tol.BASELINE
        assert orbit.a * abs(orbit.tables['transit'][1][0]) > 1. or orbit.a * (1. - orbit.ecc) < tol.SMALLEST_PERIASTRON


@pytest.mark.parametrize('side', SIDES)
@over_orbits
def test_transits_and_eclipses(engine, name, side):
    """In ppm. Both separations go through batman's flux, so that this is the error of the orbit alone."""
    cases = list(crossings(name, side))
    want = np.array([orbit.separations(inc, side) for orbit, inc, _ in cases])
    radii = np.array([rp for _, _, rp in cases])
    limit = tol.TRANSIT_PPM if side == 'transit' else tol.ECLIPSE_PPM
    for column in range(radii.shape[1]):
        # The times that can be skipped depend on the planet:
        got = np.array([engine.separations(orbit.times(side), *orbit.shape, inc, orbit.a, side, 1. + rp[column])
                        for orbit, inc, rp in cases])
        for rp in np.unique(radii[:, column]):
            k = radii[:, column] == rp
            error = 1e6 * (batman_flux(got[k], rp, side) - batman_flux(want[k], rp, side))
            assert_below(limit, list(zip([orbit for orbit, _, _ in np.array(cases, dtype=object)[k]], error)))
        # None of the times when the planet and the star overlap is skipped:
        overlap = want < 1. + radii[:, column][:, None]
        assert np.all(got[overlap] < tol.SMALLEST_PERIASTRON)
        assert name == 'random' or np.any(overlap)


@over_orbits
def test_radial_velocities(engine, name):
    """In m/s."""
    for K in tol.SEMI_AMPLITUDES:
        errors = []
        for orbit in SETS[name]:
            t, want = orbit.radial_velocity(K)
            errors.append((orbit, engine.radial_velocity(t, *orbit.shape, K) - want))
        assert_below(tol.rv_limit(K), errors)


@over_orbits
def test_astrometry(engine, name):
    """In mas: the distance on the sky between the two positions."""
    for alphastar in tol.ALPHASTARS:
        errors = []
        for orbit in SETS[name]:
            for cosi, node in tol.COSI_AND_NODES if orbit.more is None else [orbit.more[2:]]:
                t, east, north = orbit.on_sky(alphastar, cosi, node)
                got = engine_on_sky(engine, orbit, t, alphastar, cosi, node)
                errors.append((orbit, np.hypot(got[0] - east, got[1] - north)))
        assert_below(tol.ASTROMETRY_MAS, errors)


def inclinations(orbit):
    return np.radians(tol.INCLINATIONS_DEG) if orbit.more is None else [np.arccos(orbit.more[2])]


@over_orbits
def test_phase_curves(engine, name):
    """In ppm: a Lambertian sphere that reflects all the light, with the largest planet of the grid."""
    errors = []
    for orbit in with_a_star(SETS[name]):
        for inc in inclinations(orbit):
            t, want = orbit.lambertian(inc, max(tol.RADII))
            errors.append((orbit, 1e6 * (engine_lambertian(engine, orbit, t, inc, max(tol.RADII)) - want)))
    assert_below(tol.PHASE_CURVE_PPM, errors)


@over_orbits
def test_phase_angles(engine, name):
    """In radians. The light of a Lambertian sphere hides the errors close to the eclipse and the transit."""
    errors = []
    for orbit in with_a_star(SETS[name]):
        for inc in inclinations(orbit):
            t, want = orbit.phase_angle(inc)
            errors.append((orbit, engine.phase_angle(t, *orbit.shape, inc, orbit.a)[0] - want))
    assert_below(tol.PHASE_ANGLE_RADIANS, errors)


@pytest.mark.parametrize('side', SIDES)
@over_orbits
def test_directions_of_motion(engine, name, side):
    """In radians, in the transits and the eclipses. An error of 1e-9 changes the flux of catwoman by about 1e-6 ppm."""
    errors = []
    for orbit, inc, _ in crossings(name, side):
        t, want = orbit.direction_of_motion(inc, side)
        difference = engine.direction_of_motion(t, *orbit.shape, inc) - want
        errors.append((orbit, difference - 2. * np.pi * np.rint(difference / (2. * np.pi))))
    assert_below(tol.PHASE_ANGLE_RADIANS, errors)


@over_orbits
def test_light_travel(engine, name):
    """In seconds, for a star of one solar radius."""
    errors = []
    for orbit in with_a_star(SETS[name]):
        for inc in inclinations(orbit):
            t, want = orbit.light_travel(inc)
            errors.append((orbit, 86400. * engine.light_travel_delay(t, *orbit.shape, inc, orbit.a, 1.) - want))
    assert_below(tol.LIGHT_TRAVEL_SECONDS, errors)


@over_orbits
def test_time_of_the_eclipse(engine, name):
    """In seconds."""
    assert_below(tol.ECLIPSE_TIME_SECONDS,
                 [(o, 86400. * np.array([engine.time_to_eclipse(o.P, o.ecc, o.omega) - o.to_eclipse])) for o in SETS[name]])


@over_orbits
def test_positions(engine, name):
    """They have no limit of their own. They are what the light-travel delay and catwoman use, so they get its limit."""
    errors = []
    for orbit in with_a_star(SETS[name]):
        for inc in inclinations(orbit):
            t, x, y, z = orbit.positions(inc)
            got = engine.positions(t, *orbit.shape, inc, orbit.a)
            errors.append((orbit, 2.32 * np.max(np.abs(np.array(got) - [x, y, z]), axis=0)))
    assert_below(tol.LIGHT_TRAVEL_SECONDS, errors)
