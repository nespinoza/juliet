"""What the functions of the engine take and give: edge cases, shapes, errors, and how they relate to each other."""
import numpy as np
import pytest

import juliet.engine
from engine.references import REFERENCES
from support.separations import psi_of_catwoman

pytestmark = pytest.mark.unit

P, T0, ECC, OMEGA, INC, A = 3.2, 2460000.5, 0.3, 0.7, np.radians(88.), 8.
SHAPE = P, T0, ECC, OMEGA
TIMES = T0 + np.linspace(-1.1, 7.3, 2001)

CALLS = {
    'in_plane': SHAPE,
    'positions': SHAPE + (INC, A),
    'separations': SHAPE + (INC, A),
    'direction_of_motion': SHAPE + (INC,),
    'phase_angle': SHAPE + (INC, A),
    'light_travel_delay': SHAPE + (INC, A, 1.1),
    'radial_velocity': SHAPE + (50.,),
}
functions = pytest.mark.parametrize('name', CALLS)


def call(engine, name, t, *args):
    """What the function gives, always as an array (component, times)."""
    return np.array(getattr(engine, name)(t, *(args or CALLS[name])), ndmin=np.ndim(t) + 1)


def test_public_functions(engine):
    for name in juliet.engine.__all__:
        assert callable(getattr(juliet.engine, name)) and callable(getattr(engine, name))


@functions
def test_shapes(engine, name):
    want = call(engine, name, TIMES[:6])
    np.testing.assert_array_equal(call(engine, name, TIMES[:6].reshape(2, 3)), want.reshape(-1, 2, 3))
    np.testing.assert_array_equal(call(engine, name, list(TIMES[:6])), want)
    assert np.ndim(getattr(engine, name)(TIMES[0], *CALLS[name])) == (0 if len(want) == 1 else 1)
    assert call(engine, name, TIMES[0]).ravel().tolist() == want[:, 0].tolist()
    assert call(engine, name, TIMES[:0]).size == 0
    # Not contiguous in memory, and integers:
    np.testing.assert_array_equal(call(engine, name, TIMES[:12][::2]), call(engine, name, TIMES[:12][::2].copy()))
    np.testing.assert_array_equal(call(engine, name, np.array([2460001])), call(engine, name, np.array([2460001.])))


@functions
def test_arrays_of_any_kind(engine, name):
    """The arrays of FITS files are big-endian, and the columns of a table may be anywhere in memory."""
    want = call(engine, name, TIMES[:70])
    for dtype in ('>f8', np.longdouble):
        np.testing.assert_array_equal(call(engine, name, TIMES[:70].astype(dtype)), want)
    table = np.zeros(70, dtype=[('flag', 'i1'), ('time', '<f8')])
    table['time'] = TIMES[:70]
    np.testing.assert_array_equal(call(engine, name, table['time']), want)
    not_aligned = np.frombuffer(b'x' + TIMES[:70].tobytes(), offset=1)
    assert not not_aligned.flags.aligned and not not_aligned.flags.writeable
    np.testing.assert_array_equal(call(engine, name, not_aligned), want)
    np.testing.assert_array_equal(call(engine, name, np.asfortranarray(TIMES[:70].reshape(7, 10))), want.reshape(-1, 7, 10))


@pytest.mark.parametrize('number', [1, 31, 32, 33, 63, 64, 65, 200])
@functions
def test_any_number_of_times(engine, name, number):
    """The version in C takes the times 32 by 32."""
    want = call(engine, name, TIMES)
    np.testing.assert_array_equal(call(engine, name, TIMES[7:7 + number]), want[:, 7:7 + number])


@functions
def test_no_state_and_inputs_untouched(engine, name):
    t = TIMES.copy()
    first = call(engine, name, t)
    getattr(engine, name)(t + 0.3, *CALLS[name])
    np.testing.assert_array_equal(call(engine, name, t), first)
    np.testing.assert_array_equal(t, TIMES)
    # A time gives the same whatever other times are with it:
    np.testing.assert_array_equal(call(engine, name, t[500:503]), first[:, 500:503])


@pytest.mark.filterwarnings('error')
@functions
def test_times_that_are_not_finite(engine, name):
    t = np.array([np.nan, T0, np.inf, T0 + 1., -np.inf])
    for value in call(engine, name, t):
        np.testing.assert_array_equal(np.isnan(value), [True, False, True, False, True])


def test_times_that_are_not_finite_are_not_skipped(engine):
    d = engine.separations(np.array([np.nan, T0 + 1.]), *CALLS['separations'], dmax=1.1)
    assert np.isnan(d[0]) and d[1] == 100.


@functions
def test_impossible_parameters(engine, name):
    names = {'in_plane': 'P t0 ecc omega', 'radial_velocity': 'P t0 ecc omega K',
             'direction_of_motion': 'P t0 ecc omega inc'}.get(name, 'P t0 ecc omega inc a').split()
    if name == 'light_travel_delay':
        names.append('stellar_radius')
    impossible = {'P': [0., -1.], 'ecc': [-0.1, 1., 1.2], 'inc': [-0.1, 3.2], 'a': [0., -3.], 'stellar_radius': [0., -1.]}
    for k, parameter in enumerate(names):
        for value in impossible.get(parameter, []) + [np.nan, np.inf]:
            args = list(CALLS[name])
            args[k] = value
            with pytest.raises(ValueError, match='^{} has to be'.format(parameter)):
                getattr(engine, name)(TIMES, *args)


def test_impossible_options(engine):
    with pytest.raises(ValueError, match='side'):
        engine.separations(TIMES, *CALLS['separations'], side='primary')
    for dmax in (0., -1., np.nan):
        with pytest.raises(ValueError, match='dmax'):
            engine.separations(TIMES, *CALLS['separations'], dmax=dmax)
    for args in ((0., ECC, OMEGA), (P, 1., OMEGA), (P, ECC, np.nan)):
        with pytest.raises(ValueError):
            engine.time_to_eclipse(*args)


def test_eccentricities_just_below_one(engine):
    for ecc in (0.999999, np.nextafter(1., 0.)):
        for name, args in CALLS.items():
            args = args[:2] + (ecc,) + args[3:]
            assert np.all(np.isfinite(call(engine, name, TIMES, *args)))


@pytest.mark.parametrize('side', ['transit', 'eclipse'])
def test_skipping_times_changes_nothing_else(engine, side):
    """The separations below dmax are the ones without skipping, and the others are above dmax."""
    rng = np.random.default_rng(3)
    skipped = seen = 0
    for orbit in REFERENCES['random'][:500]:
        inc, dmax = orbit.inclination(orbit.more[0], side), 1. + orbit.more[1]
        middle = orbit.t0 + (0. if side == 'transit' else orbit.to_eclipse)
        t = np.concatenate([orbit.t0 + orbit.P * rng.uniform(-20., 20., 300),
                            middle + orbit.P * rng.integers(-20, 20, 300) + rng.normal(0., 0.02 * orbit.P, 300)])
        every, some = [engine.separations(t, *orbit.shape, inc, orbit.a, side, m) for m in (np.inf, dmax)]
        solved = some != 100.
        assert np.all(every[~solved] >= dmax)
        # The phases are counted from another place, so the last digits can differ:
        assert np.max(np.abs(some[solved] - every[solved]), initial=0.) < 1e-9
        skipped, seen = skipped + np.sum(~solved), seen + np.sum(every < dmax)
    assert skipped > 100000 and seen > 5000


def test_skipping_times_does_not_depend_on_the_other_times(engine):
    """All of them near the transit, none, or some in every place of the blocks of the version in C."""
    rng = np.random.default_rng(5)
    for fraction in (0., 0.02, 0.5, 0.97, 1.):
        for number in (1, 32, 45, 64, 500):
            near = rng.random(number) < fraction
            t = T0 + P * rng.integers(-50, 50, number) + np.where(near, rng.uniform(-0.05, 0.05, number), 1.)
            t[rng.random(number) < 0.05] = np.nan
            together = engine.separations(t, *CALLS['separations'], dmax=1.1)
            np.testing.assert_array_equal(together, [engine.separations(x, *CALLS['separations'], dmax=1.1) for x in t])
            np.testing.assert_array_equal(np.isnan(together), np.isnan(t))


@pytest.mark.parametrize('side', ['transit', 'eclipse'])
def test_the_edges_of_the_times_that_are_solved(engine, side):
    """In a circular orbit seen from its plane, the separation is dmax exactly at the edges: there is no room to spare."""
    dmax, middle = 1.1, T0 + (0. if side == 'transit' else P / 2.)
    for within, solved in ((1. - 1e-6, True), (1. + 1e-6, False)):
        edge = P / (2. * np.pi) * np.arcsin(dmax * within / A)
        d = engine.separations(np.array([middle - edge, middle + edge]), P, T0, 0., OMEGA, np.pi / 2., A, side, dmax)
        np.testing.assert_allclose(d, dmax * within if solved else 100., rtol=1e-8)


def test_separations_are_the_positions_on_the_sky(engine):
    x, y, z = engine.positions(TIMES, *CALLS['positions'])
    for side, there in (('transit', z > 0.), ('eclipse', z < 0.)):
        d = engine.separations(TIMES, *CALLS['separations'], side=side)
        np.testing.assert_allclose(d[there], np.hypot(x, y)[there], rtol=1e-14)
        assert np.all(d[~there] == 100.) and np.any(there) and np.any(~there)


def test_the_radial_velocity_is_the_motion_along_the_line_of_sight(engine):
    """The star moves opposite to the planet, and its velocity is positive when it moves away from us, against z."""
    h = 1e-4
    ahead, behind = [engine.positions(TIMES + s * h, *CALLS['positions'])[2] for s in (1., -1.)]
    K = 2. * np.pi * A * np.sin(INC) / (P * np.sqrt(1. - ECC**2))
    planet_away = -(ahead - behind) / (2. * h)
    np.testing.assert_allclose(engine.radial_velocity(TIMES, *SHAPE, K), -planet_away, atol=1e-5 * K)


@pytest.mark.parametrize('inc', np.radians([88., 60., 120.]))
def test_the_direction_of_motion_is_the_one_of_the_positions(engine, inc):
    h = 1e-4
    ahead, behind = [engine.positions(TIMES + s * h, *SHAPE, inc, A) for s in (1., -1.)]
    want = np.arctan2(ahead[1] - behind[1], ahead[0] - behind[0])
    difference = engine.direction_of_motion(TIMES, *SHAPE, inc) - want
    # Where the planet seems to turn around, the direction changes fast:
    difference -= 2. * np.pi * np.rint(difference / (2. * np.pi))
    assert np.max(np.abs(difference)) < 1e-4
    assert np.ptp(want) > 6.


def test_direction_of_motion_of_circular_orbits(engine):
    """There, and only there, it is what catwoman uses."""
    for ecc, same in ((0., True), (ECC, False)):
        x, _, z = engine.positions(TIMES, P, T0, ecc, OMEGA, INC, A)
        d = engine.separations(TIMES, P, T0, ecc, OMEGA, INC, A, dmax=1.1)
        difference = (engine.direction_of_motion(TIMES, P, T0, ecc, OMEGA, INC) - psi_of_catwoman(x, z, INC))[d < 1.1]
        assert len(difference) > 20
        assert (np.max(np.abs(difference)) < 1e-10) == same


def test_transit_and_eclipse(engine):
    """What happens at each of them, for an orbit seen from its plane."""
    eclipse = T0 + engine.time_to_eclipse(P, ECC, OMEGA)
    t = np.array([T0, eclipse])
    assert T0 < eclipse < T0 + P
    x, y, z = engine.positions(t, *SHAPE, np.pi / 2., A)
    np.testing.assert_allclose(x, 0., atol=1e-7)
    np.testing.assert_allclose(y, 0., atol=1e-14)
    assert z[0] > 0. > z[1]
    angle, distance = engine.phase_angle(t, *SHAPE, np.pi / 2., A)
    np.testing.assert_allclose(angle, [np.pi, 0.], atol=1e-7)
    np.testing.assert_allclose(distance, np.abs(z), rtol=1e-12)
    delay = 86400. * engine.light_travel_delay(t, *SHAPE, np.pi / 2., A, 1.)
    np.testing.assert_allclose(delay, [0., (z[0] - z[1]) * 6.957e8 / 299792458.], atol=1e-9)
    # About 16 stellar radii of 2.3 light seconds each:
    assert 30. < delay[1] < 45.


@pytest.mark.parametrize('ecc, omega', [(0., 0.3), (0., np.pi / 2.), (0.4, np.pi / 2.), (0.4, -np.pi / 2.)])
def test_eclipses_half_a_period_later(engine, ecc, omega):
    """In a circular orbit, and when the periastron is at the transit or at the eclipse."""
    assert engine.time_to_eclipse(P, ecc, omega) == pytest.approx(P / 2., rel=1e-14)


def test_solar_radius_is_the_one_of_astropy():
    """juliet's correction uses the one of astropy."""
    import astropy.constants as const
    from juliet.engine import _numpy
    assert _numpy.SOLAR_RADIUS == const.R_sun.value
    assert _numpy.LIGHT_METRES_PER_DAY == const.c.value * 86400.
