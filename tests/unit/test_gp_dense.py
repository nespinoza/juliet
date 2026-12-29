"""
Every kernel's log-likelihood and prediction against an independent dense-matrix calculation.

The covariance functions are in support/kernels.py and state what juliet does today, including where that differs from
the documentation (see tests/golden/CONVENTIONS.md). The means are analytic: no transit in photometry, and a circular
orbit in RVs, so that a bug in the model code can't hide a bug in the GP.
"""
import numpy as np
import pytest

import juliet
from support.build import build, constant_samples, instrument_parameters, rv_parameters
from support.datasets import lc_data, rv_data, stack
from support.kernels import GEORGE_DEFAULT_WHITE_NOISE, KERNELS, gp_parameters

pytestmark = pytest.mark.unit

INSTRUMENTS = ('X', 'Y')
MATERN_EPS = 0.01
GEORGE = ('SEKernel', 'M32Kernel', 'ExpSineSquaredSEKernel')
# Measured agreement is up to 6e-6 in photometric log-likelihoods, because of celerite's precision at variances of 1e-8.
TOLERANCE = {'lc': {'loglike': 1e-5, 'prediction': 1e-9}, 'rv': {'loglike': 1e-7, 'prediction': 1e-7}}


def setup(kernel, kind, mode, george_hodlr=False):
    if kind == 'lc':
        data, params = lc_data(INSTRUMENTS, n=50), instrument_parameters(INSTRUMENTS)
    else:
        data, params = rv_data(INSTRUMENTS), rv_parameters(INSTRUMENTS)
    times = data['t_' + kind]
    if mode == 'global':
        data['GP_regressors_' + kind] = {kind: stack(times, INSTRUMENTS)}
        params.update(gp_parameters(kernel, kind, kind))
    else:
        data['GP_regressors_' + kind] = {name: times[name] for name in INSTRUMENTS}
        for name in INSTRUMENTS:
            params.update(gp_parameters(kernel, kind, name))
    data['george_hodlr'] = george_hodlr
    return data, params


def mean_function(kind, name, t, params):
    if kind == 'lc':
        return np.full(len(t), 1. / (1. + params['mdilution_' + name] * params['mflux_' + name]))
    return -params['K_p1'] * np.sin(2. * np.pi * (t - params['t0_p1']) / params['P_p1']) + params['mu_' + name]


def covariance(kernel, kind, t1, t2):
    tau = np.abs(t1[:, None] - t2[None, :])
    return KERNELS[kernel]['closed_form'](tau, KERNELS[kernel][kind], kind, MATERN_EPS)


def gaussian_loglike(residuals, K, variances):
    C = K + np.diag(variances)
    return -0.5 * (len(residuals) * np.log(2. * np.pi) + np.linalg.slogdet(C)[1] + residuals @ np.linalg.solve(C, residuals))


def arrays(kind, data, params, names, kernel=None):
    t = np.concatenate([data['t_' + kind][name] for name in names])
    y = np.concatenate([data['y_' + kind][name] - mean_function(kind, name, data['t_' + kind][name], params)
                        for name in names])
    scale = 1e-6 if kind == 'lc' else 1.
    variances = np.concatenate([data['yerr_' + kind][name]**2 + (params['sigma_w_' + name] * scale)**2 for name in names])
    if kernel in GEORGE and len(names) > 1:
        variances = variances + GEORGE_DEFAULT_WHITE_NOISE
    return t, y, variances


CASES = [(kernel, kind, mode) for kernel in KERNELS for kind in ('lc', 'rv') for mode in ('instrument', 'global')]


@pytest.mark.parametrize('kernel,kind,mode', CASES, ids=['-'.join(case) for case in CASES])
def test_log_likelihood(kernel, kind, mode):
    data, params = setup(kernel, kind, mode)
    _, model = build(params, kind, **data)
    model.generate(params)
    if mode == 'global':
        t, r, variances = arrays(kind, data, params, INSTRUMENTS, kernel)
        expected = gaussian_loglike(r, covariance(kernel, kind, t, t), variances)
    else:
        expected = 0.
        for name in INSTRUMENTS:
            t, r, variances = arrays(kind, data, params, (name,))
            expected += gaussian_loglike(r, covariance(kernel, kind, t, t), variances)
    assert model.get_log_likelihood(params) == pytest.approx(expected, abs=TOLERANCE[kind]['loglike'])


# Global photometric GPs can't be evaluated today: see tests/contract/test_evaluate_matrix.py.
PREDICTION_CASES = [case for case in CASES if not (case[1] == 'lc' and case[2] == 'global')]


@pytest.mark.parametrize('kernel,kind,mode', PREDICTION_CASES, ids=['-'.join(case) for case in PREDICTION_CASES])
def test_prediction(kernel, kind, mode):
    data, params = setup(kernel, kind, mode)
    _, model = build(params, kind, **data)
    model.set_posterior_samples(constant_samples(params))
    target = data['t_' + kind]['X']
    t_new = np.linspace(target[0], target[-1], 33)
    computed = model.evaluate('X', t=t_new, GPregressors=t_new, all_samples=True)

    t, r, variances = arrays(kind, data, params, INSTRUMENTS if mode == 'global' else ('X',), kernel)
    C = covariance(kernel, kind, t, t) + np.diag(variances)
    expected = mean_function(kind, 'X', t_new, params) + covariance(kernel, kind, t_new, t) @ np.linalg.solve(C, r)
    np.testing.assert_allclose(computed, expected, rtol=0., atol=TOLERANCE[kind]['prediction'])


@pytest.mark.parametrize('kernel,kind,mode', PREDICTION_CASES, ids=['-'.join(case) for case in PREDICTION_CASES])
def test_prediction_with_regressors_in_any_order(kernel, kind, mode):
    """The regressors at the new times don't have to be in ascending order (as when they aren't the times)."""
    data, params = setup(kernel, kind, mode)
    _, model = build(params, kind, **data)
    model.set_posterior_samples(constant_samples(params))
    target = data['t_' + kind]['X']
    t_new = np.random.default_rng(7).permutation(np.linspace(target[0], target[-1], 33))
    computed = model.evaluate('X', t=t_new, GPregressors=t_new, all_samples=True)

    t, r, variances = arrays(kind, data, params, INSTRUMENTS if mode == 'global' else ('X',), kernel)
    C = covariance(kernel, kind, t, t) + np.diag(variances)
    expected = mean_function(kind, 'X', t_new, params) + covariance(kernel, kind, t_new, t) @ np.linalg.solve(C, r)
    np.testing.assert_allclose(computed, expected, rtol=0., atol=TOLERANCE[kind]['prediction'])


def airmass(t, data):
    """A regressor like the airmass: with the times in ascending order, it goes down and then up."""
    times = data['t_rv']['X']
    return 1. + 30. * ((t - np.mean(times)) / np.ptp(times))**2


@pytest.mark.parametrize('kernel', [name for name in KERNELS if name not in GEORGE])
def test_prediction_with_a_regressor_that_is_not_the_time(kernel):
    """Each value of the model is at its own time, and the arrays given to evaluate stay as they were."""
    data, params = rv_data(('X',)), {**rv_parameters(('X',)), **gp_parameters(kernel, 'rv', 'X')}
    x = airmass(data['t_rv']['X'], data)
    _, model = build(params, 'rv', GP_regressors_rv={'X': x}, **data)
    model.set_posterior_samples(constant_samples(params))

    t_new = np.linspace(np.min(data['t_rv']['X']), np.max(data['t_rv']['X']), 41)
    x_new = airmass(t_new, data)
    assert np.any(np.diff(x_new) < 0.) and np.any(np.diff(x_new) > 0.)
    t_given, x_given = t_new.copy(), x_new.copy()
    computed = model.evaluate('X', t=t_given, GPregressors=x_given, all_samples=True)

    _, r, variances = arrays('rv', data, params, ('X',))
    C = covariance(kernel, 'rv', x, x) + np.diag(variances)
    expected = mean_function('rv', 'X', t_new, params) + covariance(kernel, 'rv', x_new, x) @ np.linalg.solve(C, r)
    np.testing.assert_allclose(computed, expected, rtol=0., atol=TOLERANCE['rv']['prediction'])
    np.testing.assert_array_equal(t_given, t_new)
    np.testing.assert_array_equal(x_given, x_new)


@pytest.mark.parametrize('kernel,kind', [(kernel, kind) for kernel in KERNELS for kind in ('lc', 'rv')])
def test_data_with_regressors_in_any_order(kernel, kind):
    """The likelihood doesn't depend on the order of the data, and the model comes back in the order of the data given."""
    data, params = setup(kernel, kind, 'instrument')
    orders = {name: np.random.RandomState(5).permutation(len(data['t_' + kind][name])) for name in INSTRUMENTS}
    shuffled = {key: {name: values[name][orders[name]] for name in INSTRUMENTS} if isinstance(values, dict) else values
                for key, values in data.items()}
    given = {key: {name: values[name].copy() for name in INSTRUMENTS} for key, values in shuffled.items()
             if isinstance(values, dict)}
    _, model = build(params, kind, **data)
    dataset, model_shuffled = build(params, kind, **shuffled)
    for each in (model, model_shuffled):
        each.generate(params)
    expected = 0.
    for name in INSTRUMENTS:
        t, r, variances = arrays(kind, shuffled, params, (name,))
        expected += gaussian_loglike(r, covariance(kernel, kind, t, t), variances)
    assert model_shuffled.get_log_likelihood(params) == pytest.approx(expected, abs=TOLERANCE[kind]['loglike'])

    for each in (model, model_shuffled):
        each.set_posterior_samples(constant_samples(params))
    for name in INSTRUMENTS:
        atol = TOLERANCE[kind]['prediction']
        # At the times of the data, and at others (twice, as evaluate changes the regressors of the GP on the way):
        for _ in range(2):
            np.testing.assert_allclose(model_shuffled.evaluate(name, all_samples=True),
                                       model.evaluate(name, all_samples=True)[orders[name]], rtol=0., atol=atol)
            t_new = np.linspace(np.min(data['t_' + kind][name]), np.max(data['t_' + kind][name]), 33)
            np.testing.assert_allclose(model_shuffled.evaluate(name, t=t_new, GPregressors=t_new, all_samples=True),
                                       model.evaluate(name, t=t_new, GPregressors=t_new, all_samples=True), rtol=0., atol=atol)
    # The data stay in the order given:
    for quantity, stored in (('t_', 'times_'), ('y_', 'data_'), ('yerr_', 'errors_')):
        for name in INSTRUMENTS:
            np.testing.assert_array_equal(getattr(dataset, stored + kind)[name], given[quantity + kind][name])
    model_shuffled.generate(params)
    assert model_shuffled.get_log_likelihood(params) == pytest.approx(expected, abs=TOLERANCE[kind]['loglike'])


def test_files_keep_the_order_of_the_data(out_folder):
    """Data with an airmass as regressor, saved by load and read back from the files."""
    data, params = rv_data(('X',)), {**rv_parameters(('X',)), **gp_parameters('CeleriteMaternKernel', 'rv', 'X')}
    dataset, model = build(params, 'rv', GP_regressors_rv={'X': airmass(data['t_rv']['X'], data)}, out_folder=out_folder, **data)
    read = juliet.load(input_folder=out_folder)
    np.testing.assert_allclose(read.times_rv['X'], data['t_rv']['X'], rtol=0., atol=1e-9)
    model_read = juliet.model(read, modeltype='rv')
    for each in (model, model_read):
        each.generate(params)
    assert model_read.get_log_likelihood(params) == pytest.approx(model.get_log_likelihood(params), abs=1e-5)


@pytest.mark.parametrize('kind', ['lc', 'rv'])
def test_a_global_gp_returns_the_model_in_the_order_of_the_dataset(kind):
    """load orders the data of a global GP, so its model goes with dataset.t_lc or t_rv (as the GP tutorial says)."""
    data, params = setup('CeleriteMaternKernel', kind, 'global')
    _, model = build(params, kind, **data)
    backwards = {key: {name: values[name][::-1] for name in values} if isinstance(values, dict) else values
                 for key, values in data.items()}
    backwards['GP_regressors_' + kind] = {kind: stack(backwards['t_' + kind], INSTRUMENTS)}
    dataset, model_backwards = build(params, kind, **backwards)
    for each in (model, model_backwards):
        each.set_posterior_samples(constant_samples(params))
    t = getattr(dataset, 't_' + kind)
    assert np.all(np.diff(t) >= 0.)
    computed = model_backwards.evaluate('X', all_samples=True)
    where = getattr(dataset, 'instrument_indexes_' + kind)['X']
    np.testing.assert_array_equal(t[where], backwards['t_' + kind]['X'])
    reference = model.evaluate('X', t=t, GPregressors=t, all_samples=True)
    np.testing.assert_allclose(computed[where], reference[where], rtol=0., atol=TOLERANCE[kind]['prediction'])


@pytest.mark.parametrize('regressors', ['two', 'nan'])
def test_regressors_celerite_cannot_use(regressors):
    data, params = setup('CeleriteMaternKernel', 'rv', 'instrument')
    x = data['GP_regressors_rv']['X']
    data['GP_regressors_rv']['X'] = np.column_stack([x, x[::-1]]) if regressors == 'two' else np.where(x == x[3], np.nan, x)
    with pytest.raises(Exception, match='needs a single regressor, with a finite value for each data point'):
        build(params, 'rv', **data)


@pytest.mark.parametrize('kernel', GEORGE)
@pytest.mark.parametrize('kind', ['lc', 'rv'])
def test_hodlr_solver_matches_exact_solver(kernel, kind):
    likelihoods = []
    for george_hodlr in (True, False):
        data, params = setup(kernel, kind, 'global', george_hodlr)
        _, model = build(params, kind, **data)
        model.generate(params)
        likelihoods.append(model.get_log_likelihood(params))
    assert likelihoods[0] == pytest.approx(likelihoods[1], abs=1e-5)


def test_every_kernel_in_juliet_is_covered():
    data, params = setup('CeleriteMaternKernel', 'rv', 'instrument')
    dataset, _ = build(params, 'rv', **data)
    assert set(dataset.rv_options['X']['noise_model'].all_kernel_variables) == set(KERNELS)


# The george kernels with two external parameters. Until 2.2.10, their variance was twice GP_sigma**2.
TWO_REGRESSORS = {'SEKernel': ('alpha', lambda s: np.exp(-0.5 * s)),
                  'M32Kernel': ('malpha', lambda s: (1. + np.sqrt(3. * s)) * np.exp(-np.sqrt(3. * s)))}


@pytest.mark.parametrize('mode', ['instrument', 'global'])
@pytest.mark.parametrize('kind', ['lc', 'rv'])
@pytest.mark.parametrize('kernel', TWO_REGRESSORS)
def test_two_external_parameters(kernel, kind, mode):
    """GP_sigma is the standard deviation of the GP, whatever the number of external parameters."""
    data, params = setup(kernel, kind, mode)
    alpha, shape = TWO_REGRESSORS[kernel]
    suffixes = (kind,) if mode == 'global' else INSTRUMENTS
    X = {name: np.column_stack([x, np.sin(x)]) for name, x in data['GP_regressors_' + kind].items()}
    data['GP_regressors_' + kind] = X
    for suffix in suffixes:
        params['GP_{}1_{}'.format(alpha, suffix)] = 0.7
    _, model = build(params, kind, **data)
    model.generate(params)

    expected = 0.
    for suffix in suffixes:
        names = INSTRUMENTS if mode == 'global' else (suffix,)
        _, r, variances = arrays(kind, data, params, names, kernel)
        alphas = [params['GP_{}{}_{}'.format(alpha, i, suffix)] for i in range(2)]
        s = sum(a * (x[:, None] - x[None, :])**2 for a, x in zip(alphas, X[suffix].T))
        sigma = params['GP_sigma_' + suffix] * (1e-6 if kind == 'lc' else 1.)
        expected += gaussian_loglike(r, sigma**2 * shape(s), variances)
    assert model.get_log_likelihood(params) == pytest.approx(expected, abs=TOLERANCE[kind]['loglike'])
