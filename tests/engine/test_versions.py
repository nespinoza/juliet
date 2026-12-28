"""The version in C against the one in NumPy, and which of them juliet uses."""
import subprocess
import sys

import numpy as np
import pytest

import juliet.engine
from engine.references import REFERENCES
from juliet.engine import _numpy

pytestmark = pytest.mark.unit


def test_the_version_in_use(c):
    assert juliet.engine.compiled is True
    for name in juliet.engine.__all__:
        assert getattr(juliet.engine, name) is getattr(c, name)
        assert getattr(c, name).__doc__ == getattr(_numpy, name).__doc__


def test_without_the_version_in_c():
    """As if it hadn't been compiled."""
    code = '\n'.join(["import sys", "sys.modules['juliet.engine._orbit'] = None",
                      "import juliet.engine as engine", "from juliet.engine import _numpy",
                      "assert engine.compiled is False and engine.separations is _numpy.separations"])
    subprocess.run([sys.executable, '-W', 'ignore', '-c', 'import sys; sys.path[:0] = {!r}\n{}'.format(sys.path, code)],
                   check=True, stdout=subprocess.DEVNULL)


def test_kepler_at_random(c):
    """
    Everywhere, not only where there are 40-digit references. Close to the periastron, the rounding of M moves E by up to
    1 / (1 - ecc) times more, so what is compared is M.
    """
    rng = np.random.default_rng(1)
    M = np.concatenate([rng.uniform(-np.pi, np.pi, 20000), 10.**rng.uniform(-300., 0.4, 20000),
                        [0., 5e-324, np.pi, -np.pi, 7., -1e5, 1e17, 1e300]])
    for ecc in np.concatenate([rng.uniform(0., 1., 50), 1. - 10.**-np.arange(2., 16.)]):
        (s, c_), (want_s, want_c) = c.kepler(M, ecc), _numpy.kepler(M, ecc)
        assert np.max(np.hypot(s - want_s, c_ - want_c) * (1. - ecc * want_c)) < 1e-14


def test_random_orbits(c):
    for orbit in REFERENCES['random'][:300]:
        t = orbit.t0 + orbit.P * np.linspace(-1.7, 2.1, 101)
        inc = orbit.inclination(orbit.more[0], 'transit')
        # The rounding of the phase, magnified at the periastron:
        limit = 1e-13 / (1. - orbit.shape[2])**1.5
        for name, more in (('in_plane', ()), ('positions', (inc, orbit.a)), ('radial_velocity', (1.,))):
            got, want = [np.array(getattr(engine, name)(t, *orbit.shape, *more)) for engine in (c, _numpy)]
            scale = orbit.a if name == 'positions' else 1.
            assert np.max(np.abs(got - want)) < limit * scale


def test_arrays_of_other_sizes(c):
    """juliet never does this. But if it did, _orbit.c must not write outside of the arrays."""
    from juliet.engine import _orbit
    t, orbit = np.zeros(4), (3., 0., 0.1, 0.2, 1.5, 8.)
    for out in (np.zeros(3), np.zeros(5), np.zeros(0)):
        for function, args in ((_orbit.kepler, (0.1,)), (_orbit.in_plane, orbit[:4]), (_orbit.positions, orbit),
                               (_orbit.direction_of_motion, orbit[:5]), (_orbit.phase_angle, orbit),
                               (_orbit.radial_velocity, orbit[:4] + (1.,)), (_orbit.separations, orbit + (False, 1.1))):
            with pytest.raises(ValueError, match='sizes'):
                function(t, out, *args)
    with pytest.raises(ValueError, match='sizes'):
        _orbit.kepler(bytes(9), bytearray(18), 0.1)
