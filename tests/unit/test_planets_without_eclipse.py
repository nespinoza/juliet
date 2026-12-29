"""Two transiting planets, of which only one has an eclipse (up to 2.3.0, the other one had an eclipse of 100 ppm, or raised a KeyError)."""
import numpy as np
import pytest

from support.build import build, transit_parameters
from support.datasets import lc_data

pytestmark = pytest.mark.unit

DATA = lc_data(n=2000)
DELAY = dict(light_travel_delay=True, stellar_radius=1.)
ECLIPSE = {'fp': {'fp_p1': 5e-4}, 'fp_of_the_instrument': {'fp_p1_A': 5e-4}, 'sine': {'fp_p1': 5e-4, 'phaseoffset_p1': 20.},
           'lambert': {'aglambert_p1': 0.5}}


def planets(extra, planets=(1, 2), log_like_calc=False, transit=True, **model_kwargs):
    params = dict(transit_parameters(planets=planets), mflux_A=0., mdilution_A=1., **extra)
    if not transit:
        params = {name: value for name, value in params.items() if name not in ('q1_A', 'q2_A')}
    _, model = build(params, 'lc', model_kwargs=model_kwargs, **DATA)
    model.log_like_calc = log_like_calc
    model.generate(params)
    assert model.modelOK
    return model.model['A']


@pytest.mark.parametrize('options', [{}, DELAY], ids=['t_secondary', 'light_travel_delay'])
@pytest.mark.parametrize('ttvs', [{}, {'dt_p2_A_0': 0.02}], ids=['no_ttvs', 'ttvs'])
@pytest.mark.parametrize('eclipse', ECLIPSE)
def test_the_planet_without_an_eclipse_only_transits(eclipse, ttvs, options):
    extra = dict(ECLIPSE[eclipse], **({} if options else {'t_secondary_p1': 2458461.35}))
    both = planets(dict(extra, **ttvs), **options)
    only_transits = planets(ttvs)
    alone = planets(extra, planets=(1,), **options)
    np.testing.assert_array_equal(both['p2'], only_transits['p2'])
    np.testing.assert_array_equal(both['p1'], alone['p1'])
    np.testing.assert_allclose(both['M'], both['p1'] + both['p2'] - 1., rtol=1e-14)
    np.testing.assert_allclose(planets(dict(extra, **ttvs), log_like_calc=True, **options)['M'], both['M'], rtol=1e-14)


def test_first_planet_with_ttvs_and_no_eclipse_next_to_eclipsing_second_planet():
    """p1 is processed before p2, so params.Rs has not been set yet when p1 enters the TTV branch."""
    both = planets({'fp_p2': 5e-4, 'dt_p1_A_0': 0.02}, **DELAY)
    only_transits = planets({'dt_p1_A_0': 0.02})
    alone = planets({'fp_p2': 5e-4}, planets=(2,), **DELAY)
    np.testing.assert_array_equal(both['p1'], only_transits['p1'])
    np.testing.assert_array_equal(both['p2'], alone['p2'])
    np.testing.assert_allclose(both['M'], both['p1'] + both['p2'] - 1., rtol=1e-14)


@pytest.mark.parametrize('options', [{}, DELAY], ids=['t_secondary', 'light_travel_delay'])
def test_an_instrument_with_only_eclipses(options):
    extra = dict(ECLIPSE['fp'], **({} if options else {'t_secondary_p1': 2458461.35}))
    both = planets(extra, transit=False, **options)
    alone = planets(extra, planets=(1,), transit=False, **options)
    np.testing.assert_array_equal(both['p2'], 1.)
    np.testing.assert_array_equal(both['M'], alone['M'])
