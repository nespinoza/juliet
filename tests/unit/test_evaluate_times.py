"""
evaluate with t given as any kind of array of numbers.

batman and catwoman read the memory of the times as if it were always an array of contiguous 64-bit floats. In 2.2.11 and
before, evaluate gave them t as it came. So the model was wrong, without an error, with the times of a FITS file
(big-endian), with integers and, for catwoman, with a column of a table. With 32-bit floats, Python crashed.
"""
import numpy as np
import pytest

from support.build import build

pytestmark = pytest.mark.unit

KINDS = {'column': lambda t: np.column_stack([t, 0. * t, 0. * t])[:, 0],
         'reversed': lambda t: t[::-1].copy()[::-1],
         'big_endian': lambda t: t.astype('>f8'),
         'integers': lambda t: t.astype(int),
         'list': lambda t: list(t),
         'float32': lambda t: t.astype(np.float32)}
# (The times are whole numbers, so that every kind has the same ones.)
TIMES = np.arange(-300., 1700., 10.)
ORBIT = {'P_p1': 2000., 't0_p1': 0., 'ecc_p1': 0.1, 'omega_p1': 60.}
LIGHT_CURVE = dict(ORBIT, a_p1=8., b_p1=0.2, q1_A=0.3, q2_A=0.3, mdilution_A=1., mflux_A=0., sigma_w_A=10.)
ONE_RADIUS, TWO_RADII = {'p_p1': 0.1}, {'p1_p1': 0.12, 'p2_p1': 0.08, 'phi_p1': 40.}
ECLIPSE = {'fp_p1': 1e-3, 't_secondary_p1': 1000.}
LAMBERT = {'aglambert_p1': 0.5, 't_secondary_p1': 1000.}
MODELS = {'transit': dict(LIGHT_CURVE, **ONE_RADIUS),
          'eclipse': dict(LIGHT_CURVE, **ONE_RADIUS, **ECLIPSE),
          'lambert': dict(LIGHT_CURVE, **ONE_RADIUS, **LAMBERT),
          'light_travel': dict(LIGHT_CURVE, **ONE_RADIUS, fp_p1=1e-3),
          'asymmetric': dict(LIGHT_CURVE, **TWO_RADII),
          'asymmetric_eclipse': dict(LIGHT_CURVE, **TWO_RADII, **ECLIPSE),
          'asymmetric_lambert': dict(LIGHT_CURVE, **TWO_RADII, **LAMBERT),
          'rv': dict(ORBIT, K_p1=10., mu_A=0., sigma_w_A=1.)}


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('name', [pytest.param(name, marks=pytest.mark.requires_catwoman) if 'asymmetric' in name else name
                                  for name in MODELS])
def test_the_kind_of_array_does_not_change_the_model(name, kind):
    params, modeltype = MODELS[name], 'rv' if name == 'rv' else 'lc'
    ones = np.ones(len(TIMES))
    data = {'t_' + modeltype: {'A': TIMES}, 'y_' + modeltype: {'A': ones}, 'yerr_' + modeltype: {'A': 1e-4 * ones}}
    if modeltype == 'lc':
        data['ld_laws'] = 'quadratic'
    kwargs = {'light_travel_delay': True, 'stellar_radius': 1.} if name == 'light_travel' else None
    _, model = build(params, modeltype, model_kwargs=kwargs, **data)
    samples = {parameter: np.array([value]) for parameter, value in params.items()}
    expected = model.evaluate_model('A', parameter_values=samples, t=TIMES)
    assert np.ptp(expected) > 5e-3  # there is something to compare
    given = KINDS[kind](TIMES)
    np.testing.assert_array_equal(model.evaluate_model('A', parameter_values=samples, t=given), expected)
    np.testing.assert_array_equal(given, TIMES)  # and the user's times stay as they were
