"""The solver of Kepler's equation against 40-digit solutions."""
import numpy as np
import pytest

from engine.references import REFERENCES
from engine.tolerances import kepler_limit

pytestmark = pytest.mark.unit

TABLE = REFERENCES['kepler']


@pytest.mark.parametrize('ecc', np.unique(TABLE[:, 1]))
def test_against_40_digits(engine, ecc):
    M, _, sinE, cosE = TABLE[TABLE[:, 1] == ecc].T
    got_sin, got_cos = engine.kepler(M, ecc)
    assert np.max(np.abs(got_sin - sinE)) < kepler_limit(ecc)
    assert np.max(np.abs(got_cos - cosE)) < kepler_limit(ecc)


@pytest.mark.parametrize('ecc', [0., 0.3, 0.9, 0.99999, np.nextafter(1., 0.)])
def test_solutions_satisfy_the_equation(engine, ecc):
    """The other way around: M is calculated from E, at a million values."""
    E = np.linspace(-np.pi, np.pi, 1000001)
    M = ecc * (E - np.sin(E)) + (1. - ecc) * E
    sinE, cosE = engine.kepler(M, ecc)
    assert np.all(np.abs(sinE**2 + cosE**2 - 1.) < 1e-15)
    if ecc <= 0.9:
        assert np.max(np.hypot(sinE - np.sin(E), cosE - np.cos(E))) < 2e-14
    else:
        # Close to the periastron, the rounding of M alone moves E by more than that. So compare M instead:
        error = np.arctan2(sinE * np.cos(E) - cosE * np.sin(E), cosE * np.cos(E) + sinE * np.sin(E))
        assert np.max(np.abs(error * (1. - ecc * np.cos(E)))) < 1e-14


@pytest.mark.parametrize('ecc', [0., 0.4, 0.95])
def test_symmetry_and_cycles(engine, ecc):
    M = np.linspace(0., np.pi, 1001)
    sinE, cosE = engine.kepler(M, ecc)
    minus_sin, minus_cos = engine.kepler(-M, ecc)
    np.testing.assert_array_equal(minus_sin, -sinE)
    np.testing.assert_array_equal(minus_cos, cosE)
    # Whole cycles only add the rounding of M, which the periastron of an eccentric orbit magnifies:
    for cycles in (-3, 1, 1000):
        other_sin, other_cos = engine.kepler(M + 2. * np.pi * cycles, ecc)
        assert np.max(np.hypot(other_sin - sinE, other_cos - cosE)) < 1e-15 * (1. + abs(cycles)) * 8. / (1. - ecc)


@pytest.mark.parametrize('ecc', [0., 0.5, 0.999999])
def test_periastron_and_apastron(engine, ecc):
    assert engine.kepler(0., ecc) == (0., 1.)
    sinE, cosE = engine.kepler(np.pi, ecc)
    assert abs(sinE) < 1e-15 and cosE == -1.


def test_not_finite(engine):
    for ecc in (0., 0.5):
        sinE, cosE = engine.kepler(np.array([np.nan, np.inf, -np.inf, 1.]), ecc)
        np.testing.assert_array_equal(np.isnan(sinE), [True, True, True, False])
        np.testing.assert_array_equal(np.isnan(cosE), [True, True, True, False])


@pytest.mark.parametrize('ecc', [-1e-9, 1., 1.5, np.nan, np.inf])
def test_impossible_eccentricities(engine, ecc):
    with pytest.raises(ValueError, match='ecc'):
        engine.kepler(1., ecc)
