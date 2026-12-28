"""
How long the engine takes, against the codes that juliet uses today for the same calculation (section 5 of
docs/dev/refactoring/orbit_engine.md). test_timing.py runs it, and benchmarks/report.py makes tables of what it saves.

Each case has today's code and the engine's, both as functions of the times and of an Orbit. They give the same numbers,
which test_timing.py checks, so what is compared is the same work.
"""
import datetime
import gc
import subprocess
import time
from collections import namedtuple

import numpy as np
from batman import _rsky
from radvel.kepler import rv_drive

import juliet.engine
from benchmarks.likelihood import computer, git
from juliet import orbits, utils
from juliet.engine import _numpy
from juliet.models import astrometry
from support.separations import batman_params

TIMES = (30, 300, 3000, 30000)
ECCENTRICITIES = (0., 0.3, 0.9)
ROUNDS = 25                     # each code runs once per round
SECONDS = 1e-3                  # what a code takes in a round, at least: it repeats the call until then
RP, DMAX, K, ALBEDO, ALPHASTAR, NODE = 0.1, 1.1, 50., 0.5, 0.3, 0.7

VERSIONS = {'numpy': _numpy}
if juliet.engine.compiled:
    from juliet.engine import _c, _orbit
    VERSIONS['c'] = _c


class Orbit(object):
    """A planet in an orbit of 10 days that transits and has eclipses, for every eccentricity used here."""

    def __init__(self, ecc):
        self.P, self.t0, self.ecc, self.omega = self.shape = 10., 2460000.5, ecc, 1.
        self.inc, self.a = np.radians(89.), 20.
        self.all = self.shape + (self.inc, self.a)
        self.tp = orbits.time_of_periastron(self.t0, self.P, ecc, self.omega)
        self.batman = batman_params(RP, t0=self.t0, per=self.P, a=self.a, inc=89., ecc=ecc, w=np.degrees(self.omega), Rs=1.)

    def three_periods(self, n):
        return self.t0 + self.P * np.linspace(-0.3, 2.7, n)

    def inside_the_transit(self, n):
        speed = 2. * np.pi * self.a / self.P * (1. + self.ecc * np.sin(self.omega)) / np.sqrt(1. - self.ecc**2)
        return self.t0 + 0.8 / speed * np.linspace(-1., 1., n)


def of_batman(t, o, side):
    return _rsky._rsky(t, o.t0, o.P, o.a, o.inc, o.ecc, o.omega, side, 1)


def of_catwoman(t, o):
    """The separation, x, y and the direction of motion, one after the other."""
    from catwoman import _rsky
    return _rsky._rsky(t, o.t0, o.P, o.a, o.inc, o.ecc, o.omega, 1, 1)


def of_the_engine_for_catwoman(engine, t, o):
    x, y, _ = engine.positions(t, *o.all)
    return engine.separations(t, *o.all, 'transit', DMAX), x, y, engine.direction_of_motion(t, *o.shape, o.inc)


def phase_curve(engine, t, o):
    angle, distance = engine.phase_angle(t, *o.all)
    return ALBEDO * (RP / distance)**2 * (np.sin(angle) + (np.pi - angle) * np.cos(angle)) / np.pi


def on_sky(engine, t, o):
    X, Y = engine.in_plane(t, *o.shape)
    A, B, F, G = astrometry.thiele_innes(ALPHASTAR, 0.5, o.omega, NODE)
    return B * X + G * Y, A * X + F * Y


def kepler_of_juliet(t, o):
    E = orbits.eccentric_anomaly(2. * np.pi * (t - o.tp) / o.P, o.ecc)
    return np.sin(E), np.cos(E)


def closer_than_dmax(d):
    """Beyond it, codes give different numbers, which don't matter."""
    return np.minimum(d, DMAX)


def separations_for_catwoman(out):
    """Only these are compared, because catwoman leaves the eccentricity out of the direction of motion."""
    return closer_than_dmax(out[0] if isinstance(out, tuple) else out[:len(out) // 4])


# what: a few words for the table. today_is: the code that juliet uses today. today(t, orbit), and engine(version of the
# engine, t, orbit): what is timed. times: the function of Orbit with the times. compare: what of both has to be the same,
# within the limit. The separations of batman and catwoman have errors of up to 8e-6 stellar radii in these orbits.
OF_BATMAN = 1e-5
Case = namedtuple('Case', 'what today_is today engine times compare limit', defaults=(Orbit.three_periods, np.array, 1e-8))
CASES = {
    'transit': Case('Transit, over three periods', 'batman', lambda t, o: of_batman(t, o, 1),
                    lambda e, t, o: e.separations(t, *o.all, 'transit', DMAX), compare=closer_than_dmax, limit=OF_BATMAN),
    # No time can be skipped here, so it's the hardest one for the engine:
    'inside-transit': Case('Transit, only times inside of it', 'batman', lambda t, o: of_batman(t, o, 1),
                           lambda e, t, o: e.separations(t, *o.all, 'transit', DMAX), Orbit.inside_the_transit, limit=OF_BATMAN),
    'eclipse': Case('Eclipse, over three periods', 'batman', lambda t, o: of_batman(t, o, 2),
                    lambda e, t, o: e.separations(t, *o.all, 'eclipse', DMAX), compare=closer_than_dmax, limit=OF_BATMAN),
    'asymmetric-transit': Case('Asymmetric transit, over three periods', 'catwoman', of_catwoman,
                               of_the_engine_for_catwoman, compare=separations_for_catwoman, limit=OF_BATMAN),
    'phase-curve': Case('Phase curve', 'juliet, with batman',
                        lambda t, o: utils.lambertian_phase_curve(t, o.batman, ALBEDO), phase_curve),
    'light-travel': Case('Light-travel time', 'juliet', lambda t, o: t - utils.correct_light_travel_time(t, o.batman),
                         lambda e, t, o: e.light_travel_delay(t, *o.all, 1.)),
    'rv': Case('Radial velocities', 'radvel', lambda t, o: rv_drive(t, [o.P, o.tp, o.ecc, o.omega, K]),
               lambda e, t, o: e.radial_velocity(t, *o.shape, K), limit=1e-6),
    'astrometry': Case('Astrometry', 'juliet', lambda t, o: astrometry.orbit(t, *o.shape, 0.5, NODE, ALPHASTAR), on_sky),
    'kepler': Case("Kepler's equation", 'juliet', kepler_of_juliet,
                   lambda e, t, o: e.kepler(2. * np.pi * ((t - o.tp) / o.P), o.ecc)),
}


def codes(case, ecc, n):
    """The functions to time, without arguments: today's code, and each version of the engine."""
    case, o = CASES[case], Orbit(ecc)
    t = case.times(o, n)
    out = {'today': lambda: case.today(t, o)}
    for name, version in VERSIONS.items():
        out[name] = lambda version=version: case.engine(version, t, o)
    return out


def seconds_of(function, calls):
    start = time.perf_counter()
    for _ in range(calls):
        function()
    return (time.perf_counter() - start) / calls


def middle(values):
    """The median, and half of the range with the central 68% of the values."""
    low, median, high = np.percentile(values, [16., 50., 84.])
    return float('{:.4g}'.format(median)), float('{:.2g}'.format((high - low) / 2.))


def measure(functions, n, rounds=ROUNDS):
    """
    {code: its nanoseconds per time and its scatter; and, for the engine, how many times faster than today's code it is, and
    the scatter of that}. The codes run in turns, so that whatever else the computer is doing affects all of them, and each
    round gives one ratio.
    """
    calls = {name: max(1, int(np.ceil(SECONDS / seconds_of(function, 3)))) for name, function in functions.items()}
    seconds = {name: [] for name in functions}
    collecting = gc.isenabled()
    gc.disable()
    try:
        for i in range(rounds):
            for name in list(functions)[::1 if i % 2 == 0 else -1]:
                seconds[name].append(seconds_of(functions[name], calls[name]))
    finally:
        if collecting:
            gc.enable()
    out = {}
    for name in functions:
        ns, scatter = middle(1e9 * np.array(seconds[name]) / n)
        out[name] = {'ns_per_time': ns, 'scatter': scatter}
        if name != 'today':
            faster, scatter = middle(np.array(seconds['today']) / np.array(seconds[name]))
            out[name].update(times_faster=faster, times_faster_scatter=scatter)
    return out


def record(results):
    """What is saved. Nothing in it says whose computer it was."""
    try:
        commit = git('describe', '--tags', '--always', '--dirty', text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = 'unknown'
    compiled = {name: getattr(_orbit, name) for name in ('compiler', 'options', 'vectors')} if 'c' in VERSIONS else None
    return dict(kind='orbit engine: functions', commit=commit,
                date=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d'), **computer(), compiled=compiled,
                rounds=ROUNDS, results=results)
