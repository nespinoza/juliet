"""
Asymmetric transits (catwoman) with everything a symmetric transit can be combined with.

With two equal halves, catwoman's planet is batman's. So every model that works with p_p1 has to give the same light
curve with p1_p1 = p2_p1. Up to 2.2.10, eclipses, phase curves and the nonlinear limb-darkening law raised an error with
p1 and p2.
"""
import numpy as np
import pytest

from support.build import build

pytest.importorskip('catwoman')
pytestmark = pytest.mark.unit

TIMES = np.linspace(-0.3, 1.7, 2001)
ORBIT = {'P_p1': 2., 't0_p1': 0., 'a_p1': 8., 'b_p1': 0.2, 'ecc_p1': 0., 'omega_p1': 90.,
         'mdilution_A': 1., 'mflux_A': 0., 'sigma_w_A': 10.}
LAWS = {'quadratic': {'q1_A': 0.3, 'q2_A': 0.3},
        'nonlinear': {'c1_A': 0.5, 'c2_A': 0.1, 'c3_A': 0.1, 'c4_A': -0.1}}
ECLIPSE = {'fp_p1': 1e-3, 't_secondary_p1': 1.}
ADDED = {'nothing': {},
         'eclipse': ECLIPSE,
         'sine': dict(ECLIPSE, phaseoffset_p1=20.),
         'cowan_agol': dict(ECLIPSE, C1_p1=4e-4, D1_p1=1e-4, C2_p1=5e-5, D2_p1=2e-5),
         'lambert': {'t_secondary_p1': 1., 'aglambert_p1': 0.5}}


def light_curve(params, law='quadratic', model_kwargs=None, **load_kwargs):
    ones = np.ones(len(TIMES))
    _, model = build(params, 'lc', t_lc={'A': TIMES}, y_lc={'A': ones}, yerr_lc={'A': 1e-4 * ones}, ld_laws=law,
                     model_kwargs=model_kwargs, **load_kwargs)
    model.generate(params)
    assert model.modelOK
    return model.model['A']['deterministic'].copy()


def symmetric(p=0.1, **extra):
    return dict(ORBIT, p_p1=p, **extra)


def asymmetric(p1=0.1, p2=0.1, phi=30., **extra):
    return dict(ORBIT, p1_p1=p1, p2_p1=p2, phi_p1=phi, **extra)


@pytest.mark.parametrize('ttvs', [{}, {'dt_p1_A_0': 0.01}], ids=['no_ttvs', 'ttvs'])
@pytest.mark.parametrize('law', LAWS)
@pytest.mark.parametrize('added', ADDED)
def test_equal_halves_are_a_symmetric_planet(added, law, ttvs):
    extra = dict(ADDED[added], **LAWS[law], **ttvs)
    computed, expected = light_curve(asymmetric(**extra), law), light_curve(symmetric(**extra), law)
    # catwoman integrates numerically: the largest difference measured is 1.3e-6, in the transit.
    np.testing.assert_allclose(computed, expected, rtol=0., atol=3e-6)
    if added != 'nothing':
        eclipse_side = TIMES > 0.5
        np.testing.assert_allclose(computed[eclipse_side], expected[eclipse_side], rtol=0., atol=1e-12)
        assert np.ptp(computed[eclipse_side]) > 1e-5  # and there is something to compare


def test_with_light_travel_delay():
    kwargs = dict(model_kwargs={'light_travel_delay': True, 'stellar_radius': 1.})
    extra = dict(LAWS['quadratic'], fp_p1=1e-3)
    np.testing.assert_allclose(light_curve(asymmetric(**extra), **kwargs), light_curve(symmetric(**extra), **kwargs),
                               rtol=0., atol=3e-6)


def test_with_supersampling():
    kwargs = dict(lc_instrument_supersamp=['A'], lc_n_supersamp=[5], lc_exptime_supersamp=[0.02])
    extra = dict(LAWS['quadratic'], **ECLIPSE)
    np.testing.assert_allclose(light_curve(asymmetric(**extra), **kwargs), light_curve(symmetric(**extra), **kwargs),
                               rtol=0., atol=3e-6)


def test_different_halves():
    """The transit is the same with and without an eclipse, and the planet in eclipse is a disk with the same area."""
    halves, law = dict(p1=0.12, p2=0.08, phi=90.), LAWS['quadratic']
    computed = light_curve(asymmetric(**halves, **law, **ECLIPSE))
    disk = light_curve(symmetric(p=np.sqrt((0.12**2 + 0.08**2) / 2.), **law, **ECLIPSE))
    transit_side = TIMES < 0.5
    np.testing.assert_allclose(computed[~transit_side], disk[~transit_side], rtol=0., atol=1e-12)
    np.testing.assert_allclose(computed[transit_side], light_curve(asymmetric(**halves, **law))[transit_side],
                               rtol=0., atol=1e-12)
    assert np.max(np.abs(computed - disk)[transit_side]) > 1e-4  # the transit is not the one of the disk
