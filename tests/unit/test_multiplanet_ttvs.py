"""
In a multi-planet transit fit with transit timing variations (TTVs), each planet's light curve uses its own transit
times.

juliet shifts the times near each transit of a planet by that transit's TTV, and computes the planet's light curve on
the shifted times. Up to 2.2.10, the shifted times were kept in a single array that every planet overwrote, so every
planet took the last planet's shifts (issue #135). These tests cover two and three planets, both TTV parametrizations
(``dt_pN_instrument_n``, a shift from t0 + n P, and ``T_pN_instrument_n``, the transit time itself, with t0 and P the
least-squares intercept and slope of the T's), and a system that mixes them with a planet without TTVs.
"""
import batman
import numpy as np
import pytest

from juliet.utils import reverse_ld_coeffs
from support.build import build

pytestmark = pytest.mark.unit

T0 = 2458460.5
PLANETS = {1: dict(P=1.3, a=5.5, p=0.10), 2: dict(P=2.1, a=7.5, p=0.08), 3: dict(P=3.4, a=10.5, p=0.06)}
B, Q1, Q2 = 0.2, 0.3, 0.35
TIMES = np.arange(T0 - 0.3, T0 + 7.5, 2. / 60. / 24.)
YERR = 1e-4


def t0_of(planet):
    return T0 + 0.13 * planet


def transit_numbers(planet):
    P = PLANETS[planet]['P']
    return [n for n in range(-1, 10) if TIMES[0] + 0.1 < t0_of(planet) + n * P < TIMES[-1] - 0.1]


def true_shifts(planet):
    """TTVs that leave the least-squares t0 and P of the transit times at the planet's t0 and P: a quadratic in n,
    orthogonal to 1 and to n, a few minutes in amplitude and different for each planet."""
    n = np.array(transit_numbers(planet), dtype=float)
    q = (n - n.mean())**2
    q -= q.mean()
    return dict(zip(transit_numbers(planet), (0.002 + 0.001 * planet) * q / np.max(np.abs(q))))


def parameters(parametrizations, shifts=None):
    """parametrizations maps a planet number to 'dt', 'T' or None (no TTVs). shifts overrides true_shifts."""
    shifts = shifts or {}
    values = {'q1_A': Q1, 'q2_A': Q2, 'mdilution_A': 1., 'mflux_A': 0., 'sigma_w_A': 10.}
    for planet, parametrization in parametrizations.items():
        P, t0 = PLANETS[planet]['P'], t0_of(planet)
        values.update({'a_p{}'.format(planet): PLANETS[planet]['a'], 'b_p{}'.format(planet): B,
                       'p_p{}'.format(planet): PLANETS[planet]['p'], 'ecc_p{}'.format(planet): 0.,
                       'omega_p{}'.format(planet): 90.})
        if parametrization != 'T':
            values.update({'P_p{}'.format(planet): P, 't0_p{}'.format(planet): t0})
        if parametrization is None:
            continue
        for n, dt in {**true_shifts(planet), **shifts.get(planet, {})}.items():
            if parametrization == 'dt':
                values['dt_p{}_A_{}'.format(planet, n)] = dt
            else:
                values['T_p{}_A_{}'.format(planet, n)] = t0 + n * P + dt
    return values


def make_model(values, y=None):
    data = {'t_lc': {'A': TIMES}, 'y_lc': {'A': np.ones(len(TIMES)) if y is None else y},
            'yerr_lc': {'A': np.full(len(TIMES), YERR)}}
    fixed = ('mdilution_A', 'mflux_A', 'ecc_p1', 'ecc_p2', 'ecc_p3', 'omega_p1', 'omega_p2', 'omega_p3')
    return build(values, 'lc', fixed=[name for name in fixed if name in values], **data)[1]


def planet_curves(model, values):
    model.generate(values)
    assert model.modelOK
    return {planet: np.copy(model.model['A']['p{}'.format(planet)]) for planet in model.numbering}


def loglike(model, values):
    model.generate(values)
    return model.get_log_likelihood(values)


def batman_curve(planet, shifts):
    """The planet's light curve straight from batman, with the times near each transit shifted by its TTV."""
    P, t0 = PLANETS[planet]['P'], t0_of(planet)
    shifted = np.copy(TIMES)
    for n, dt in shifts.items():
        near = np.abs(TIMES - (t0 + n * P + dt)) < P / 4.
        shifted[near] = TIMES[near] - dt
    params = batman.TransitParams()
    params.t0, params.per, params.rp, params.a = t0, P, PLANETS[planet]['p'], PLANETS[planet]['a']
    params.inc, params.ecc, params.w = np.degrees(np.arccos(B / PLANETS[planet]['a'])), 0., 90.
    params.u, params.limb_dark = list(reverse_ld_coeffs('quadratic', Q1, Q2)), 'quadratic'
    return batman.TransitModel(params, shifted).light_curve(params)


CASES = {
    'two_dt': {1: 'dt', 2: 'dt'},
    'two_T': {1: 'T', 2: 'T'},
    'three_dt': {1: 'dt', 2: 'dt', 3: 'dt'},
    'three_T': {1: 'T', 2: 'T', 3: 'T'},
    'mixed': {1: 'T', 2: 'dt', 3: None},
}


@pytest.mark.parametrize('case', CASES)
def test_each_planet_matches_batman_with_its_own_shifts(case):
    curves = planet_curves(make_model(parameters(CASES[case])), parameters(CASES[case]))
    for planet, parametrization in CASES[case].items():
        expected = batman_curve(planet, true_shifts(planet) if parametrization else {})
        np.testing.assert_allclose(curves[planet], expected, rtol=0., atol=1e-9, err_msg='planet {}'.format(planet))


@pytest.mark.parametrize('case', CASES)
def test_a_planets_ttv_moves_that_planet_only(case):
    parametrizations = CASES[case]
    model = make_model(parameters(parametrizations))
    before = planet_curves(model, parameters(parametrizations))
    for planet, parametrization in parametrizations.items():
        if parametrization is None:
            continue
        n = transit_numbers(planet)[1]
        moved = parameters(parametrizations, {planet: {n: true_shifts(planet)[n] + 0.01}})
        after = planet_curves(model, moved)
        for other in parametrizations:
            if other == planet:
                assert np.max(np.abs(after[other] - before[other])) > 1e-4, 'planet {} did not move'.format(planet)
            else:
                np.testing.assert_array_equal(after[other], before[other],
                                              err_msg='moving planet {} moved planet {}'.format(planet, other))


@pytest.mark.parametrize('case', ['three_dt', 'three_T', 'mixed'])
def test_the_likelihood_peaks_at_every_planets_injected_ttvs(case):
    """Noise-free data made with batman: on a grid of each TTV around its true value, with the others at theirs, the
    likelihood is highest at the true value."""
    parametrizations = CASES[case]
    y = 1. + sum(batman_curve(planet, true_shifts(planet) if parametrization else {}) - 1.
                 for planet, parametrization in parametrizations.items())
    model = make_model(parameters(parametrizations), y)
    grid = np.linspace(-0.006, 0.006, 25)
    for planet, parametrization in parametrizations.items():
        if parametrization is None:
            continue
        for n in transit_numbers(planet):
            truth = true_shifts(planet)[n]
            loglikes = [loglike(model, parameters(parametrizations, {planet: {n: truth + step}})) for step in grid]
            assert grid[int(np.argmax(loglikes))] == 0., 'planet {}, transit {}'.format(planet, n)
