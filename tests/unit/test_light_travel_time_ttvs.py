"""The light-travel delay of the eclipse of a planet with transit timing variations (it was left out up to 2.3.0)."""
import numpy as np
import pytest

from support.build import build, transit_parameters

pytestmark = pytest.mark.unit

R_SUN, C = 6.957e8, 299792458.
T0, P, A = 2458460.5, 3.4, 20.
TIMES = np.linspace(T0 - 0.3, T0 + P / 2. + 0.4, 6000)


def flux(extra, transit, log_like_calc, **load_kwargs):
    params = dict(transit_parameters(), mflux_A=0., mdilution_A=1., P_p1=P, a_p1=A, fp_p1=5e-3, **extra)
    if not transit:
        params = {name: value for name, value in params.items() if name not in ('q1_A', 'q2_A')}
    data = {'t_lc': {'A': TIMES}, 'y_lc': {'A': np.ones(len(TIMES))}, 'yerr_lc': {'A': np.full(len(TIMES), 1e-4)}}
    _, model = build(params, 'lc', model_kwargs=dict(light_travel_delay=True, stellar_radius=1.), **data, **load_kwargs)
    model.log_like_calc = log_like_calc
    model.generate(params)
    return model.model['A']['M'].copy()


@pytest.mark.parametrize('log_like_calc', [False, True])
@pytest.mark.parametrize('transit', [False, True], ids=['eclipse', 'transit_and_eclipse'])
@pytest.mark.parametrize('ttv', [{'dt_p1_A_0': 0.01}, {'dt_p1_A_0': 0.}], ids=['ttv', 'ttv_of_zero'])
@pytest.mark.parametrize('supersampled', [False, True])
def test_the_eclipse_of_a_planet_with_ttvs_is_delayed(ttv, transit, log_like_calc, supersampled):
    options = dict(lc_instrument_supersamp=['A'], lc_n_supersamp=[5], lc_exptime_supersamp=[0.001]) if supersampled else {}
    y = flux(ttv, transit, log_like_calc, **options)
    eclipse = np.abs(TIMES - T0 - P / 2.) < 0.3
    depth = np.max(y[eclipse]) - y[eclipse]
    center = np.sum(depth * TIMES[eclipse]) / np.sum(depth)
    # The eclipse is seen when light crosses the orbit, of diameter 2a (the inclination changes this by 0.01 seconds):
    assert (center - T0 - P / 2.) * 86400. == pytest.approx(2. * A * R_SUN / C, abs=0.5)
    # Out of the transit, the model is that without TTVs:
    np.testing.assert_allclose(y[eclipse], flux({}, transit, log_like_calc, **options)[eclipse], rtol=0., atol=1e-9)
