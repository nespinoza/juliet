"""mag_to_flux and convert_time."""
import numpy as np
import pytest
from astropy.time import Time

from juliet import utils

pytestmark = pytest.mark.unit


def test_mag_to_flux_uses_pogson_ratio():
    # Without errors every draw is the magnitude itself, so the flux is exactly 10**(-m / 2.5):
    m = np.array([0., 1., 2.5, 10.])
    fluxes, fluxes_err = utils.mag_to_flux(m, np.zeros(len(m)))
    np.testing.assert_allclose(fluxes, 10**(-m / 2.5), rtol=1e-12)
    np.testing.assert_allclose(fluxes_err, 0., atol=1e-15)


@pytest.mark.parametrize('conversion', ['utc->tdb', 'tdb->utc', 'utc->tt', 'tt->tdb', 'tdb->tcb'])
def test_convert_time_matches_astropy(conversion):
    t = np.array([2455000.5, 2459000.25, 2461000.75])
    input_t, output_t = conversion.split('->')
    expected = getattr(Time(t, format='jd', scale=input_t), output_t).jd
    np.testing.assert_allclose((utils.convert_time(conversion, t) - expected) * 86400., 0., atol=1e-6)


def test_convert_time_utc_to_tdb_offset():
    # TDB - UTC is 32.184 s + the leap seconds (37 s since 2017), give or take 1.7 ms:
    t = np.array([2460000.5])
    assert (utils.convert_time('utc->tdb', t) - t)[0] * 86400. == pytest.approx(69.184, abs=0.002)


def test_convert_time_same_scale_returns_input():
    t = np.array([2459000.5])
    assert utils.convert_time('tdb->tdb', t) is t
