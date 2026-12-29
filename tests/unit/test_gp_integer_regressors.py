"""
GP regressors that are integers, like an image number.

celerite keeps the errors in an array of the type of its regressors, so with integers it dropped the decimals of the
errors: the ones of the photometry were zero, and 2.7 m/s was 2. juliet 2.2.11 and before gave it the regressors as they came.
"""
import numpy as np
import pytest

from support.build import build, instrument_parameters, rv_parameters
from support.datasets import lc_data, rv_data, stack
from support.kernels import KERNELS, gp_parameters

pytestmark = pytest.mark.unit

INSTRUMENTS = ('X', 'Y')


def loglikelihood(kernel, kind, mode, convert):
    if kind == 'lc':
        data, params = lc_data(INSTRUMENTS, n=50), instrument_parameters(INSTRUMENTS)
    else:
        data, params = rv_data(INSTRUMENTS), rv_parameters(INSTRUMENTS)
    first = 0
    regressors = {}
    for name in INSTRUMENTS:
        n = len(data['t_' + kind][name])
        regressors[name], first = np.arange(first, first + n), first + n
        params.update(gp_parameters(kernel, kind, kind if mode == 'global' else name))
        # (Errors with decimals, and most of the variance.)
        data['yerr_' + kind][name] = np.full(n, 3e-4 if kind == 'lc' else 2.7)
        params['sigma_w_' + name] = 1. if kind == 'lc' else 0.1
    if mode == 'global':
        regressors = {kind: stack(regressors, INSTRUMENTS)}
    data['GP_regressors_' + kind] = {name: convert(values) for name, values in regressors.items()}
    _, model = build(params, kind, **data)
    model.generate(params)
    return model.get_log_likelihood(params)


@pytest.mark.parametrize('mode', ['global', 'per_instrument'])
@pytest.mark.parametrize('kind', ['lc', 'rv'])
@pytest.mark.parametrize('kernel', KERNELS)
def test_integers_are_the_same_as_floats(kernel, kind, mode):
    expected = loglikelihood(kernel, kind, mode, lambda values: values.astype(float))
    assert np.isfinite(expected)
    assert loglikelihood(kernel, kind, mode, lambda values: values.astype(int)) == expected
