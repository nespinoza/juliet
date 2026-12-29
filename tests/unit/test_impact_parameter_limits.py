"""
The two signs of the impact parameter: orbits with b and -b are mirror images of each other, so they have the same light
curve, and juliet has to accept or reject both.

Up to 2.3.0, only b > 1 + p and cos(i) >= 1 were rejected, and not b < -(1 + p) nor cos(i) <= -1.
"""
import numpy as np
import pytest

from support.build import build

pytestmark = pytest.mark.unit

P_RATIO = 0.1
TIMES = np.linspace(-0.2, 1.7, 401)  # without the time of transit, where catwoman's flux is wrong (its issue 20)
LIMB_DARKENING = {'q1_A': 0.3, 'q2_A': 0.3}
ECLIPSE = {'p_p1': P_RATIO, 'fp_p1': 1e-3, 't_secondary_p1': 1.5}
KINDS = {'transit': dict(LIMB_DARKENING, p_p1=P_RATIO),
         'eclipse': ECLIPSE,
         'transit_and_eclipse': dict(LIMB_DARKENING, **ECLIPSE),
         # With phi = 90 the halves are the leading and trailing limbs, so the mirror image has the same light curve:
         'asymmetric': dict(LIMB_DARKENING, p1_p1=0.05, p2_p1=P_RATIO, phi_p1=90.)}
ORBITS = {'a': {'a_p1': 8., 'ecc_p1': 0.}, 'rho': {'rho': 1076., 'ecc_p1': 0.}, 'eccentric': {'a_p1': 8., 'ecc_p1': 0.3}}


def evaluate(b, kind='transit', **orbit):
    """Returns whether juliet accepts the orbit, and its light curve if so."""
    if kind == 'asymmetric':
        pytest.importorskip('catwoman')
    params = dict({'P_p1': 3., 't0_p1': 0., 'b_p1': b, 'omega_p1': 60., 'mdilution_A': 1., 'mflux_A': 0.,
                   'sigma_w_A': 10.}, **KINDS[kind], **orbit)
    ones = np.ones(len(TIMES))
    _, model = build(params, 'lc', t_lc={'A': TIMES}, y_lc={'A': ones}, yerr_lc={'A': 1e-4 * ones}, ld_laws='quadratic')
    model.generate(params)
    return model.modelOK, model.model['A']['deterministic'].copy() if model.modelOK else None


@pytest.mark.parametrize('sign', [1, -1], ids=['positive', 'negative'])
@pytest.mark.parametrize('orbit', ORBITS)
@pytest.mark.parametrize('kind', KINDS)
def test_orbits_without_a_transit_are_rejected(kind, orbit, sign):
    assert not evaluate(sign * (1. + P_RATIO + 1e-3), kind, **ORBITS[orbit])[0]
    assert not evaluate(sign * 9., kind, **ORBITS[orbit])[0]


@pytest.mark.parametrize('b', [1.05, -1.05])
def test_impossible_orbits_are_rejected(b):
    """|b| is below 1 + p here, but |cos(i)| = |b| / a is above 1."""
    assert not evaluate(b, a_p1=1.02, ecc_p1=0.)[0]


@pytest.mark.parametrize('orbit', ORBITS)
@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('b', [0.3, 0.95, 1. + P_RATIO - 1e-3])
def test_both_signs_have_the_same_light_curve(b, kind, orbit):
    (accepted, flux), (mirror_accepted, mirror_flux) = (evaluate(value, kind, **ORBITS[orbit]) for value in (b, -b))
    assert accepted and mirror_accepted
    # catwoman integrates in steps, and its flux jumps by up to 4e-9 when the inclination changes only by rounding. Its limit
    # is the accuracy that juliet asks it for, 1 ppm (max_err):
    np.testing.assert_allclose(mirror_flux, flux, rtol=0., atol=1e-6 if kind == 'asymmetric' else 1e-10)
