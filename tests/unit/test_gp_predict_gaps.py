"""
The GP prediction of a celerite kernel across gaps much longer than its correlation time (step 1.4, item 5).

celerite 0.4's predict overflows when consecutive data points are more than about 709 / c apart (c the decay rate of a
term), and returns inf or NaN from there on. In ref-2.2.10, the models of R8b's CORALIE14 and CORALIE07 (8 and 7 RVs
years apart, a Matern GP with rho = 0.23 d) had NaN points for that reason. juliet now splits the data at those gaps.
The prediction is compared with a dense GP computed with numpy, exact for a few dozen points.
"""
import numpy as np
import pytest

import juliet

celerite = pytest.importorskip('celerite')
from celerite import terms  # noqa: E402

pytestmark = pytest.mark.unit

RNG = np.random.default_rng(118)
# Three groups of RVs, each a few days long, separated by about 300 days, with rho = 0.23 d:
T = np.sort(np.concatenate([2455000. + RNG.uniform(0., 3., 9), 2455300. + RNG.uniform(0., 2., 7),
                            2455650. + RNG.uniform(0., 4., 8)]))
YERR = np.full(len(T), 1.5)
RESIDUALS = RNG.normal(0., 3., len(T))

KERNELS = {
    'matern': lambda: terms.Matern32Term(log_sigma=np.log(2.), log_rho=np.log(0.23), eps=0.01)
                      + terms.JitterTerm(log_sigma=np.log(1.)),
    'sho': lambda: terms.SHOTerm(log_S0=0., log_Q=np.log(3.), log_omega0=np.log(20.)),
    'real': lambda: terms.RealTerm(log_a=np.log(4.), log_c=np.log(5.)),
}


class Stub:
    """What gaussian_process.predict reads: whether the GP is celerite's, and the GP."""
    use_celerite = True
    order = None
    predict = juliet.gaussian_process.predict

    def __init__(self, kernel):
        self.GP = celerite.GP(kernel, mean=0.0)
        self.GP.compute(T, YERR)


def dense_prediction(kernel, X):
    """K(X, T) (K(T, T) + diag(yerr^2))^-1 r, with celerite's own kernel values, jitter included on the diagonal."""
    gp = celerite.GP(kernel, mean=0.0)
    gp.compute(T, YERR)
    covariance = gp.get_matrix()  # at the computed T, with yerr^2 and the jitter on its diagonal
    cross = gp.get_matrix(X, T)
    return cross @ np.linalg.solve(covariance, RESIDUALS)


# celerite and numpy agree to a few 1e-8 for these kernels (the Matern approximation with eps = 0.01 cancels large
# terms); a wrong block or a missed gap gives differences of order 1.
RTOL, ATOL = 1e-6, 1e-8


def grid():
    return np.linspace(T[0] - 1., T[-1] + 1., 3000)


@pytest.mark.parametrize('name', KERNELS)
def test_celerite_alone_breaks_across_these_gaps(name):
    """So that the next tests test something: celerite's own prediction isn't finite here."""
    predicted = Stub(KERNELS[name]()).GP.predict(RESIDUALS, grid(), return_cov=False)
    assert not np.all(np.isfinite(predicted))


@pytest.mark.parametrize('name', KERNELS)
def test_the_prediction_across_gaps_equals_the_dense_one(name):
    kernel = KERNELS[name]()
    stub = Stub(kernel)
    X = grid()
    predicted = juliet.gaussian_process.predict(stub, RESIDUALS, X)
    assert np.all(np.isfinite(predicted))
    np.testing.assert_allclose(predicted, dense_prediction(kernel, X), rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize('name', KERNELS)
def test_the_prediction_at_the_data_equals_the_dense_one(name):
    kernel = KERNELS[name]()
    predicted = juliet.gaussian_process.predict(Stub(kernel), RESIDUALS, T)
    assert np.all(np.isfinite(predicted))
    np.testing.assert_allclose(predicted, dense_prediction(kernel, T), rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize('name', KERNELS)
def test_the_prediction_across_gaps_in_any_order_equals_the_dense_one(name):
    kernel = KERNELS[name]()
    X = RNG.permutation(grid())
    predicted = Stub(kernel).predict(RESIDUALS, X)
    np.testing.assert_allclose(predicted, dense_prediction(kernel, X), rtol=RTOL, atol=ATOL)


def test_without_such_gaps_celerite_predicts_as_before():
    kernel = terms.Matern32Term(log_sigma=np.log(2.), log_rho=np.log(30.), eps=0.01)
    stub = Stub(kernel)
    X = grid()
    np.testing.assert_array_equal(juliet.gaussian_process.predict(stub, RESIDUALS, X),
                                  stub.GP.predict(RESIDUALS, X, return_cov=False))
