"""
The engine against the codes that juliet uses today, and how batman and catwoman receive its separations.

Our own references could share a wrong sign or a wrong angle with the engine. These codes were written by others.
"""
import batman
import batman.transitmodel
import numpy as np
import pytest
from radvel.kepler import rv_drive

from engine import tolerances as tol
from engine.references import REFERENCES, engine_lambertian, engine_on_sky
from engine.test_orbits import inclinations, with_a_star
from juliet import orbits, utils
from juliet.models import astrometry
from support.separations import ORBIT, batman_flux, batman_params, give, give_catwoman, psi_of_catwoman

pytestmark = pytest.mark.unit

ORBITS = [o for o in REFERENCES['grid'] + REFERENCES['random'][:500] if o.ecc <= tol.EXISTING_ECC]
SIDES = ('transit', 'eclipse')


def params_of(orbit, inc, rp=0.1, **more):
    return batman_params(rp, t0=orbit.t0, per=orbit.P, a=orbit.a, inc=np.degrees(inc), ecc=orbit.ecc,
                         w=np.degrees(orbit.omega), **more)


@pytest.mark.parametrize('side', SIDES)
def test_batman(engine, side):
    got, want = [], []
    for orbit in with_a_star(ORBITS):
        inc, t = orbit.inclination(0.5, side), orbit.times(side)
        params = params_of(orbit, inc, t_secondary=orbit.t0 + orbit.to_eclipse)
        model = batman.TransitModel(params, t, transittype='primary' if side == 'transit' else 'secondary')
        want.append(model.ds)
        got.append(engine.separations(t, *orbit.shape, inc, orbit.a, side))
    for rp in tol.RADII:
        difference = 1e6 * np.concatenate([batman_flux(g, rp, side) - batman_flux(w, rp, side) for g, w in zip(got, want)])
        assert np.max(np.abs(difference)) < tol.EXISTING_TRANSIT_PPM


def test_radvel(engine):
    K = 10000.
    for orbit in ORBITS:
        t = orbit.times()
        tp = orbits.time_of_periastron(orbit.t0, orbit.P, orbit.ecc, orbit.omega)
        want = rv_drive(t, np.array([orbit.P, tp, orbit.ecc, orbit.omega, K]))
        assert np.max(np.abs(engine.radial_velocity(t, *orbit.shape, K) - want)) < tol.EXISTING_RV_AT_10_KMS


def test_astrometry_of_juliet(engine):
    alphastar = max(tol.ALPHASTARS)
    for orbit in ORBITS:
        t = orbit.times()
        for cosi, node in tol.COSI_AND_NODES:
            want = astrometry.orbit(t, *orbit.shape, cosi, node, alphastar)
            got = engine_on_sky(engine, orbit, t, alphastar, cosi, node)
            assert np.max(np.hypot(got[0] - want[0], got[1] - want[1])) < tol.EXISTING_ASTROMETRY_MAS


def test_phase_curves_of_juliet(engine):
    for orbit in with_a_star(ORBITS):
        for inc in inclinations(orbit):
            want = utils.lambertian_phase_curve(orbit.times(), params_of(orbit, inc, 0.2), 0.7)
            got = engine_lambertian(engine, orbit, orbit.times(), inc, 0.2, 0.7)
            assert np.max(np.abs(got - want)) < 1e-6 * tol.EXISTING_PHASE_CURVE_PPM


def test_light_travel_of_juliet(engine):
    for orbit in with_a_star(ORBITS):
        for inc in inclinations(orbit):
            t = orbit.times()
            want = t - utils.correct_light_travel_time(t, params_of(orbit, inc, Rs=1.3))
            got = engine.light_travel_delay(t, *orbit.shape, inc, orbit.a, 1.3)
            assert np.max(np.abs(got - want)) * 86400. < tol.EXISTING_LIGHT_TRAVEL_SECONDS


def test_time_of_the_eclipse_of_batman(engine):
    """In both directions. batman can give the eclipse of another orbit."""
    model = batman.TransitModel(batman_params(0.1), np.zeros(1))
    for orbit in ORBITS:
        params = params_of(orbit, np.pi / 2., t_secondary=orbit.t0 + orbit.to_eclipse)
        wait = engine.time_to_eclipse(orbit.P, orbit.ecc, orbit.omega)
        for difference in (model.get_t_secondary(params) - (orbit.t0 + wait),
                           model.get_t_conjunction(params) - (params.t_secondary - wait)):
            assert abs(difference - orbit.P * np.rint(difference / orbit.P)) * 86400. < tol.EXISTING_LIGHT_TRAVEL_SECONDS


# ---------------------------------------------------------------- batman and catwoman with our separations
LAWS = {'linear': [0.4], 'quadratic': [0.3, 0.2], 'squareroot': [0.1, 0.3], 'logarithmic': [0.3, 0.2],
        'nonlinear': [0.5, 0.1, 0.1, -0.1]}
SAMPLES = 25
TIMES = np.linspace(-6., 6., 1501)


class Spy(object):
    """Counts how many times a package calculates its own orbit."""

    def __init__(self, module, monkeypatch):
        self.module, self.calls = module._rsky, 0
        monkeypatch.setattr(module, '_rsky', self)

    def __getattr__(self, name):
        return getattr(self.module, name)

    def _rsky(self, *args):
        self.calls += 1
        return self.module._rsky(*args)


def random_samples():
    rng = np.random.default_rng(11)
    for _ in range(SAMPLES):
        yield dict(t0=rng.uniform(-1., 1.), per=rng.uniform(3., 9.), a=rng.uniform(8., 30.), inc=rng.uniform(87., 90.),
                   ecc=rng.uniform(0., 0.6), w=rng.uniform(0., 360.), rp=rng.uniform(0.02, 0.2))


def orbit_of(params):
    return params.per, params.t0, params.ecc, np.radians(params.w), np.radians(params.inc), params.a


@pytest.mark.parametrize('supersampling', [1, 5])
@pytest.mark.parametrize('law', LAWS)
@pytest.mark.parametrize('side', SIDES)
def test_batman_uses_our_separations(engine, monkeypatch, side, law, supersampling):
    """If a new version of batman calculates its orbit anyway, juliet would become slower, or wrong, in silence."""
    params = batman_params(0.1, LAWS[law], law)
    kind = 'primary' if side == 'transit' else 'secondary'
    ours, theirs = [batman.TransitModel(params, TIMES, transittype=kind, supersample_factor=supersampling, exp_time=0.02)
                    for _ in range(2)]
    spy = Spy(batman.transitmodel, monkeypatch)
    deepest = 0.
    for sample in random_samples():
        for name, value in sample.items():
            setattr(params, name, value)
        wait = engine.time_to_eclipse(params.per, params.ecc, np.radians(params.w))
        params.t_secondary = params.t0 + wait
        d = engine.separations(ours.t_supersample, *orbit_of(params), side, 1. + params.rp)
        give(ours, params, d)
        before = spy.calls
        got = ours.light_curve(params)
        assert spy.calls == before, 'batman calculated its own orbit'
        want = theirs.light_curve(params)
        assert spy.calls == before + 1
        assert np.max(np.abs(got - want)) < 1e-6 * tol.EXISTING_TRANSIT_PPM
        deepest = max(deepest, np.ptp(got))
    assert deepest > (1e-2 if side == 'transit' else 5e-4)


@pytest.mark.requires_catwoman
@pytest.mark.parametrize('supersampling', [1, 5])
@pytest.mark.parametrize('law', ['quadratic', 'nonlinear'])
def test_catwoman_uses_our_separations(engine, monkeypatch, law, supersampling):
    """With its own angle psi, because these orbits are eccentric and its own light curves leave that out of psi."""
    import catwoman
    import catwoman.transitmodel
    params = catwoman.TransitParams()
    for name, value in vars(batman_params(0.1, LAWS[law], law)).items():
        setattr(params, name, value)
    params.rp2, params.phi = 0.12, 70.
    ours, theirs = [catwoman.TransitModel(params, TIMES, supersample_factor=supersampling, exp_time=0.02) for _ in range(2)]
    spy = Spy(catwoman.transitmodel, monkeypatch)
    for k, sample in enumerate(random_samples()):
        for name, value in sample.items():
            setattr(params, name, value)
        params.rp2 = params.rp * 1.1
        # Keep phi in some samples, because catwoman does something else if it changes:
        params.phi = 70. if k % 3 else 20. + k
        t = ours.t_supersample
        d = engine.separations(t, *orbit_of(params), 'transit', 1. + params.rp2)
        x, y, z = engine.positions(t, *orbit_of(params))
        give_catwoman(ours, params, d, x, y, psi_of_catwoman(x, z, np.radians(params.inc)))
        before = spy.calls
        got = ours.light_curve(params)
        assert spy.calls == before, 'catwoman calculated its own orbit'
        want = theirs.light_curve(params)
        assert spy.calls == before + 1
        assert np.max(np.abs(got - want)) < 1e-6 * tol.EXISTING_TRANSIT_PPM


@pytest.mark.requires_catwoman
def test_catwoman_with_our_orbits_and_with_the_references(engine):
    """
    The limit of the transits, with catwoman's integration and the same step for both orbits.

    catwoman's flux isn't smooth: in some places, moving the planet by 1e-13 stellar radii changes it by 0.005 ppm. No orbit
    can meet the limit there. So a time above the limit is accepted only if catwoman gives that same flux, within the limit,
    for the exact orbit moved by less than 1e-11 stellar radii.
    """
    import catwoman

    def flux(params, d, x, y, psi):
        model = catwoman.TransitModel(params, np.linspace(0., 1., len(d)), fac=0.5)
        give_catwoman(model, params, d, x, y, psi)
        return model.light_curve(params)

    rng = np.random.default_rng(7)
    shifts = 10.**rng.uniform(-15., -11., (2, 5000)) * rng.choice([-1., 1.], (2, 5000))
    times = not_smooth = 0
    for orbit in with_a_star(REFERENCES['grid'])[::4]:
        for b in (0.1, 0.9):
            inc, t = orbit.inclination(b, 'transit'), orbit.times('transit')
            params = catwoman.TransitParams()
            for name, value in vars(params_of(orbit, inc)).items():
                setattr(params, name, value)
            params.rp2, params.phi = 0.12, 70.
            _, u, v = orbit.tables['transit']
            x, y, psi = -orbit.a * u, -orbit.a * v * np.cos(inc), orbit.direction_of_motion(inc)[1]
            want = flux(params, orbit.separations(inc, 'transit'), x, y, psi)
            got = flux(params, engine.separations(t, *orbit.shape, inc, orbit.a, 'transit', 1.12),
                       *engine.positions(t, *orbit.shape, inc, orbit.a)[:2], engine.direction_of_motion(t, *orbit.shape, inc))
            assert np.min(want) < 0.995 and np.all(np.isfinite(got))
            times += len(t)
            for k in np.flatnonzero(1e6 * np.abs(got - want) >= tol.TRANSIT_PPM):
                not_smooth += 1
                near = x[k] + shifts[0], y[k] + shifts[1]
                near = flux(params, np.hypot(*near), *near, np.full(5000, psi[k]))
                assert 1e6 * np.min(np.abs(near - got[k])) < tol.TRANSIT_PPM, '{} b={} time {}'.format(orbit, b, k)
    assert not_smooth < 0.02 * times


def sum_over_the_planet(x, y, direction, params, n=1000):
    """
    The flux, adding up the light behind each half of the planet piece by piece. It shares nothing with catwoman. The half
    with radius rp starts at phi from the direction of motion, and the one with rp2 is opposite to it.
    """
    u1, u2 = params.u
    middle = (np.arange(n) + 0.5) / n
    hidden = 0.
    for radius, start in ((params.rp, 0.), (params.rp2, np.pi)):
        r, angle = radius * middle[:, None], direction + np.radians(params.phi) + start + np.pi * middle
        from_centre = (x + r * np.cos(angle))**2 + (y + r * np.sin(angle))**2
        mu = np.sqrt(np.clip(1. - from_centre, 0., None))
        light = np.where(from_centre < 1., 1. - u1 * (1. - mu) - u2 * (1. - mu)**2, 0.)
        hidden += np.sum(light * r) * (radius / n) * (np.pi / n)
    return 1. - hidden / (np.pi * (1. - u1 / 3. - u2 / 6.))


@pytest.mark.requires_catwoman
@pytest.mark.parametrize('omega_deg', [0., 130., 180.])
def test_catwoman_with_our_direction_of_motion(engine, omega_deg):
    """
    In an eccentric orbit, catwoman gives the right flux with our direction of motion, and not with its own. If this fails
    because its own is right too, catwoman was fixed: say so in docs/dev/refactoring/orbit_engine.md.
    """
    import catwoman
    ecc, omega, a, b = 0.6, np.radians(omega_deg), 12., 0.4
    inc = np.arccos(b / a * (1. + ecc * np.sin(omega)) / (1. - ecc**2))
    params = catwoman.TransitParams()
    for name, value in vars(batman_params(0.1, [0.3, 0.2], per=5., a=a, inc=np.degrees(inc), ecc=ecc, w=omega_deg)).items():
        setattr(params, name, value)
    params.rp2, params.phi = 0.11, 60.
    half = 0.9 * 5. * np.sqrt(1. - ecc**2) / (2. * np.pi * a * (1. + ecc * np.sin(omega)))
    t = np.linspace(-half, half, 16)
    orbit = orbit_of(params)
    x, y, _ = engine.positions(t, *orbit)
    # The direction for the sum comes from the positions:
    before, after = [engine.positions(t + h, *orbit) for h in (-1e-5, 1e-5)]
    direction = np.arctan2(after[1] - before[1], after[0] - before[0])
    want = np.array([sum_over_the_planet(*each, params) for each in zip(x, y, direction)])

    model = catwoman.TransitModel(params, t, fac=0.01)
    own = model.light_curve(params)
    give_catwoman(model, params, engine.separations(t, *orbit), x, y, engine.direction_of_motion(t, *orbit[:5]))
    ours = model.light_curve(params)
    assert 1e6 * np.max(np.abs(ours - want)) < 1.
    assert 1e6 * np.max(np.abs(own - want)) > 3.


def test_the_list_of_parameters_is_the_one_batman_compares():
    """batman calculates its orbit if any of these changes, and only then."""
    params = batman_params(0.1)
    for name in ORBIT:
        model = batman.TransitModel(params, TIMES)
        changed = batman_params(0.1, **{name: getattr(params, name) + 0.01})
        marked = np.full(len(TIMES), 100.)
        model.ds = marked
        model.light_curve(changed)
        assert model.ds is not marked, name
    model = batman.TransitModel(params, TIMES)
    model.ds = marked
    model.light_curve(batman_params(0.2, u=[0.1, 0.1]))
    assert model.ds is marked
