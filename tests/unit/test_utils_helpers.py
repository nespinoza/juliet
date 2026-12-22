"""get_phases, get_quantiles and bin_data."""
import numpy as np
import pytest

from juliet import utils

pytestmark = pytest.mark.unit


def test_get_phases_array_range_and_values():
    t = np.array([0., 0.25, 0.5, 0.75, 1.25, 10.])
    phases = utils.get_phases(t, 1., 0.)
    np.testing.assert_allclose(phases, [0., 0.25, -0.5, -0.25, 0.25, 0.], atol=1e-14)


def test_get_phases_scalar_matches_array():
    t = np.array([0.8])
    assert utils.get_phases(0.8, 1., 0.) == pytest.approx(utils.get_phases(t, 1., 0.)[0])


def test_get_phases_uses_medians_of_samples():
    t = np.linspace(0., 3., 7)
    expected = utils.get_phases(t, 1.5, 0.2)
    np.testing.assert_allclose(utils.get_phases(t, np.array([1.4, 1.5, 1.6]), np.array([0.1, 0.2, 0.3])), expected)


def test_get_phases_phmin_moves_the_wrap():
    assert utils.get_phases(np.array([0.7]), 1., 0., phmin=0.8)[0] == pytest.approx(0.7)
    assert utils.get_phases(np.array([0.9]), 1., 0., phmin=0.8)[0] == pytest.approx(-0.1)


def test_get_quantiles_odd_count():
    dist = np.arange(1001.)
    np.random.RandomState(1).shuffle(dist)
    median, upper, lower = utils.get_quantiles(dist)
    assert median == 500.
    assert upper == 500. + int(1001 * 0.34 + 1)
    assert lower == 500. - int(1001 * 0.34 + 1)


# Fixed in 2.2.11: with an even count, the median and both bounds were one sample too high: (500.5, 842., 159.) below.
def test_get_quantiles_even_count():
    assert utils.get_quantiles(np.arange(1000.)) == (499.5, 841., 158.)


@pytest.mark.parametrize('n', [10, 11, 1000, 1001])
def test_get_quantiles_median_and_symmetry(n):
    dist = np.random.RandomState(n).normal(size=n)
    median, upper, lower = utils.get_quantiles(dist)
    assert median == pytest.approx(np.median(dist), rel=1e-14)
    # The same samples upside down give the same interval upside down:
    np.testing.assert_allclose(utils.get_quantiles(-dist), (-median, -lower, -upper), rtol=1e-14)


def test_get_quantiles_matches_percentiles_on_a_normal():
    dist = np.random.RandomState(2).normal(size=200001)
    median, upper, lower = utils.get_quantiles(dist)
    np.testing.assert_allclose([median, upper, lower], np.percentile(dist, [50., 84., 16.]), atol=2e-3)


# Fixed in 2.2.11: each bin left out its last point (the slices ended at n_bin - 1).
@pytest.mark.parametrize('method,function', [('median', np.median), ('mean', np.mean)])
@pytest.mark.parametrize('n', [12, 14, 13])
def test_bin_data_uses_every_point(method, function, n):
    # (With 14 and 13 points, the last bin has the 2 and 1 left.)
    x, y = np.arange(float(n)), np.arange(float(n))**2
    xb, yb, _ = utils.bin_data(x, y, 4, method=method)
    np.testing.assert_allclose(xb, [function(x[i:i + 4]) for i in range(0, n, 4)])
    np.testing.assert_allclose(yb, [function(y[i:i + 4]) for i in range(0, n, 4)])


def test_bin_data_with_one_point_per_bin_returns_the_data():
    # (NaNs before 2.2.11: every bin was empty.)
    x, y, yerr = np.arange(3.), np.array([3., 1., 2.]), np.array([0.1, 0.2, 0.3])
    for got, want in zip(utils.bin_data(x, y, 1, yerr=yerr), (x, y, yerr)):
        np.testing.assert_allclose(got, want)


def test_bin_data_errors():
    y = np.array([1., 2., 3., 4., 10., 20., 30., 40.])
    _, _, err = utils.bin_data(np.arange(8.), y, 4, method='mean')
    np.testing.assert_allclose(err, [np.std(y[:4]) / 2., np.std(y[4:]) / 2.])
    yerr = np.full(8, 0.3)
    _, _, err = utils.bin_data(np.arange(8.), y, 4, yerr=yerr, method='mean')
    np.testing.assert_allclose(err, 0.3 / 2.)


def test_bin_data_rejects_unknown_method():
    with pytest.raises(Exception, match='not recognized'):
        utils.bin_data(np.arange(4.), np.arange(4.), 2, method='mode')
