"""
Verified defects outside the evaluation matrix, each stated as the correct behaviour and marked as a strict xfail.

To fix one: fix it, watch its test turn into a failure (XPASS), and remove the marker. See tests/README.md.
Sections refer to claude_refactoring.md.
"""
import functools

import numpy as np
import pytest

import dynesty

from golden.configs import additive_nonlinear
from support.build import build, instrument_parameters, rv_parameters, transit_parameters
from support.datasets import lc_data, lc_times, rv_data, stack
from support.kernels import KERNELS, gp_parameters

pytestmark = pytest.mark.contract


def xfail(exception, reason):
    return pytest.mark.xfail(strict=True, raises=exception, reason=reason)


# ---------------------------------------------------------------- Silently wrong results (section 2.3)
def ttv_model(**dts):
    params = transit_parameters(planets=(1, 2))
    params.update(dts)
    _, model = build(params, 'lc', **lc_data())
    model.generate(params)
    return model


def test_ttv_shift_of_a_planet_moves_that_planet():
    # Fixed in 2.2.11 (#135): every planet used the last planet's shifted times. See tests/unit/test_multiplanet_ttvs.py.
    base = {'dt_p1_A_0': 0., 'dt_p1_A_1': 0., 'dt_p2_A_0': 0.}
    moved = ttv_model(**dict(base, dt_p1_A_0=0.02)).model['A']['p1']
    assert np.max(np.abs(moved - ttv_model(**base).model['A']['p1'])) > 1e-4


def test_ttv_shift_of_a_planet_leaves_other_planets_alone():
    # Fixed in 2.2.11 (#135).
    base = {'dt_p1_A_0': 0., 'dt_p1_A_1': 0., 'dt_p2_A_0': 0.}
    moved = ttv_model(**dict(base, dt_p2_A_0=0.02)).model['A']['p1']
    np.testing.assert_array_equal(moved, ttv_model(**base).model['A']['p1'])


@pytest.mark.parametrize('name,message', [('A', 'photometry only'), ('typo', 'no photometric instrument')])
def test_ignored_non_linear_functions_give_a_warning(name, message):
    # Since 2.2.11. RVs don't support them, and a wrong name had no effect either.
    data = rv_data()
    function = {'function': lambda X, p: 1000. * np.ones(len(X)), 'regressor': data['t_rv']['A']}
    with pytest.warns(UserWarning, match=message):
        build(rv_parameters(), 'rv', non_linear_functions={name: function}, **data)


PHASE_CURVES = {'sine': dict(phaseoffset_p1=60.),
                'cowan_agol': dict(C1_p1=2e-4, D1_p1=5e-5, C2_p1=3e-5, D2_p1=1e-5),
                'lambert': dict(aglambert_p1=0.3),
                'lambert_and_sine': dict(aglambert_p1=0.3, phaseoffset_p1=60.)}
# The flux is then exactly 1 out of transit and eclipse:
NORMALIZED = dict(transit_parameters(), mflux_A=0., mdilution_A=1., t_secondary_p1=2458460.5 + 0.85)


# Fixed in 2.2.11: phase curves only acted together with a transit. For an eclipse-only model they were ignored.
@pytest.mark.parametrize('log_like_calc', [False, True])
@pytest.mark.parametrize('extra', [{}, {'dt_p1_A_0': 0.}], ids=['no_ttvs', 'ttvs'])
@pytest.mark.parametrize('name', PHASE_CURVES)
def test_phase_curve_of_an_eclipse_only_model(name, extra, log_like_calc):
    """Out of transit, a model with a transit and one without it have the same eclipse and phase curve."""
    params = dict(NORMALIZED, **PHASE_CURVES[name], **extra)
    if name != 'lambert':
        params['fp_p1'] = 5e-4

    def flux(parameters):
        _, model = build(parameters, 'lc', **lc_data())
        model.log_like_calc = log_like_calc
        model.generate(parameters)
        assert model.modelOK
        return model.model['A']['M']

    eclipse_only = {k: v for k, v in params.items() if k not in ('q1_A', 'q2_A')}
    transit_only = {k: v for k, v in params.items() if k not in PHASE_CURVES[name] and k not in ('fp_p1', 't_secondary_p1')}
    out_of_transit = flux(transit_only) == 1.
    computed, with_transit = flux(eclipse_only), flux(params)
    assert 10 < out_of_transit.sum() < len(computed)
    np.testing.assert_allclose(computed[out_of_transit], with_transit[out_of_transit], rtol=1e-14)
    assert np.ptp(computed) > 1e-6  # and there is something to compare


# Fixed in 2.2.11: with TTVs, the Lambertian phase curve used an orbit and a radius that were never updated.
@pytest.mark.parametrize('log_like_calc', [False, True])
@pytest.mark.parametrize('orbit', [{}, {'ecc_p1': 0.3, 'omega_p1': 70.}], ids=['circular', 'eccentric'])
@pytest.mark.parametrize('name', PHASE_CURVES)
def test_ttvs_of_zero_leave_the_phase_curve_alone(name, orbit, log_like_calc):
    params = dict(NORMALIZED, **PHASE_CURVES[name])
    params.update(orbit)
    if name != 'lambert':
        params['fp_p1'] = 5e-4
    fluxes = []
    for extra in ({}, {'dt_p1_A_0': 0.}):
        _, model = build(dict(params, **extra), 'lc', **lc_data())
        model.log_like_calc = log_like_calc
        model.generate(dict(params, **extra))
        fluxes.append(model.model['A']['M'].copy())
    np.testing.assert_allclose(fluxes[0], fluxes[1], rtol=1e-12)


@pytest.mark.parametrize('supersampled', [False, True])  # it raised an error until 2.2.10
@pytest.mark.parametrize('ttvs', [{}, {'dt_p1_A_0': 0.01}], ids=['no_ttvs', 'ttvs'])
def test_lambertian_phase_curve_against_its_equation(ttvs, supersampled):
    """Equations of Section 4.4.3 of Deline et al. (2022), for a circular orbit."""
    params, data = dict(NORMALIZED, aglambert_p1=0.3, **ttvs), lc_data()
    if supersampled:
        data.update(lc_instrument_supersamp=['A'], lc_n_supersamp=[5], lc_exptime_supersamp=[0.001])
    _, model = build(params, 'lc', **data)
    model.generate(params)
    phase = (data['t_lc']['A'] - params['t0_p1']) / params['P_p1']
    z = np.arccos(-np.cos(2. * np.pi * phase) * np.sqrt(1. - (params['b_p1'] / params['a_p1'])**2))
    expected = 1. + 0.3 * (params['p_p1'] / params['a_p1'])**2 * (np.sin(z) + (np.pi - z) * np.cos(z)) / np.pi
    from_event = np.abs((phase + 0.25) % 0.5 - 0.25) * params['P_p1']
    outside = from_event > 0.15
    assert outside.sum() > 10
    np.testing.assert_allclose(model.model['A']['M'][outside], expected[outside], rtol=0., atol=1e-12)


# Fixed in 2.2.11: these coefficients had to be given for the same instruments as fp (KeyError otherwise).
@pytest.mark.parametrize('fp,coefficients', [('fp_p1_{}', '{}_p1'), ('fp_p1', '{}_p1_{}'), ('fp_p1_A_B', '{}_p1')])
def test_cowan_agol_coefficients_can_be_given_for_other_instruments_than_fp(fp, coefficients):
    names, curve = ('A', 'B'), PHASE_CURVES['cowan_agol']
    base = dict(transit_parameters(names), t_secondary_p1=2458460.5 + 0.85)

    def fluxes(extra):
        params = dict(base, **extra)
        _, model = build(params, 'lc', **lc_data(names))
        model.generate(params)
        return [model.model[name]['M'].copy() for name in names]

    mixed = {fp.format(name): 5e-4 for name in names}
    mixed.update({coefficients.format(key[:2], name): value for key, value in curve.items() for name in names})
    np.testing.assert_array_equal(fluxes(mixed), fluxes(dict(curve, fp_p1=5e-4)))


def test_phase_offset_of_an_eclipse_only_model_against_its_equation():
    """Out of eclipse, the sine model is 1 + fp (1 + sin(2 pi phase - pi/2 + offset)) / 2."""
    params = {k: v for k, v in NORMALIZED.items() if k not in ('q1_A', 'q2_A')}
    params.update(fp_p1=5e-4, phaseoffset_p1=60.)
    data = lc_data()
    _, model = build(params, 'lc', **data)
    model.generate(params)
    phase = (data['t_lc']['A'] - params['t0_p1']) / params['P_p1']
    expected = 1. + 5e-4 * 0.5 * (1. + np.sin(2. * np.pi * phase - np.pi / 2. + np.radians(60.)))
    _, plain = build({k: v for k, v in params.items() if k != 'phaseoffset_p1'}, 'lc', **data)
    plain.generate(params)
    out_of_eclipse = plain.model['A']['M'] == plain.model['A']['M'].max()
    assert out_of_eclipse.sum() > 10
    np.testing.assert_allclose(model.model['A']['M'][out_of_eclipse], expected[out_of_eclipse], rtol=1e-12)


def test_double_sho_matches_celerite2_rotation_term():
    # Fixed in 2.2.11: omega2 was computed from Q1, and it should be Q2.
    p = KERNELS['CeleriteDoubleSHOKernel']['rv']
    params = rv_parameters()
    for name, value in p.items():
        params['GP_{}_A'.format(name)] = value
    data = rv_data()
    data['GP_regressors_rv'] = {'A': data['t_rv']['A']}
    dataset, model = build(params, 'rv', **data)
    model.generate(params)
    noise = dataset.rv_options['A']['noise_model']
    noise.set_parameter_vector(params)
    Q2 = 0.5 + p['Q0']
    expected_omega2 = 8. * np.pi * Q2 / (p['period'] * np.sqrt(4. * Q2**2 - 1.))
    assert noise.parameter_vector[5] == pytest.approx(np.log(expected_omega2))


@pytest.mark.parametrize('gamma', [0.5, 2.])
def test_exp_sine_squared_gamma_is_the_documented_coefficient(gamma):
    # Fixed in 2.2.11: from 2.2.6 to 2.2.10 the coefficient was ln(Gamma), as george's gamma isn't a logarithm.
    params = rv_parameters()
    for name, value in KERNELS['ExpSineSquaredSEKernel']['rv'].items():
        params['GP_{}_A'.format(name)] = value
    params['GP_Gamma_A'] = gamma
    data = rv_data()
    data['GP_regressors_rv'] = {'A': data['t_rv']['A']}
    dataset, model = build(params, 'rv', **data)
    noise = dataset.rv_options['A']['noise_model']
    noise.set_parameter_vector(params)
    names = noise.GP.get_parameter_names()
    assert noise.GP.get_parameter_vector()[names.index('kernel:k2:gamma')] == pytest.approx(params['GP_Gamma_A'])


# ---------------------------------------------------------------- Crashes in documented features (section 2.3)
def test_rv_linear_model_at_data_times_works():
    # Issue #128 was fixed for this case only. The next test is the part that's left.
    params = dict(rv_parameters(), theta0_A=1.)
    data = rv_data()
    data['linear_regressors_rv'] = {'A': np.ones((len(data['t_rv']['A']), 1))}
    _, model = build(params, 'rv', posterior=True, **data)
    assert model.evaluate('A', all_samples=True).shape == data['t_rv']['A'].shape


# Fixed in 2.2.11 (the rest of #128): the RV t= path didn't set the number of points to that of the input times.
def test_rv_linear_model_at_new_times():
    params = dict(rv_parameters(), theta0_A=1.)
    data = rv_data()
    data['linear_regressors_rv'] = {'A': np.ones((len(data['t_rv']['A']), 1))}
    _, model = build(params, 'rv', posterior=True, **data)
    t = np.linspace(data['t_rv']['A'][0], data['t_rv']['A'][-1], 37)
    assert model.evaluate('A', t=t, LMregressors=np.ones((37, 1)), all_samples=True).shape == t.shape
    # At the data times, with the data's regressors, the same as the plain call:
    np.testing.assert_allclose(model.evaluate('A', t=data['t_rv']['A'], LMregressors=data['linear_regressors_rv']['A'],
                                              all_samples=True),
                               model.evaluate('A', all_samples=True), rtol=1e-12)


# Fixed in 2.2.11: components['lm'] of RVs was the linear model at every posterior sample.
@pytest.mark.parametrize('extra', [{}, {'theta0_rv': 0.}], ids=['instrument', 'global'])
def test_rv_linear_model_component_is_a_median(extra):
    params = dict(rv_parameters(), theta0_A=0.7, **extra)
    data = rv_data()
    regressor = np.linspace(-1., 1., len(data['t_rv']['A']))
    data['linear_regressors_rv'] = {'A': regressor[:, None]}
    _, model = build(params, 'rv', posterior=True, **data)
    assert model.global_model == bool(extra)
    _, components = model.evaluate('A', all_samples=True, return_components=True)
    lm = components['lm']['A'] if extra else components['lm']
    assert lm.shape == regressor.shape
    np.testing.assert_allclose(lm, np.median(model.posteriors['theta0_A']) * regressor, rtol=1e-12)


LTT = {'light_travel_delay': True, 'stellar_radius': 1.2}


# Fixed in 2.2.11 (#132, PR #137): with t=, the light-travel correction and the TTV shifts started from the data times.
def test_light_travel_delay_at_new_times():
    params = {k: v for k, v in transit_parameters().items()}
    params['fp_p1'] = 5e-4
    data = lc_data()
    _, model = build(params, 'lc', posterior=True, model_kwargs=LTT, **data)
    t = np.linspace(data['t_lc']['A'][0], data['t_lc']['A'][-1], 37)
    assert model.evaluate('A', t=t, all_samples=True).shape == t.shape
    np.testing.assert_allclose(model.evaluate('A', t=data['t_lc']['A'], all_samples=True),
                               model.evaluate('A', all_samples=True), rtol=1e-12)


def test_ttvs_at_new_times():
    params = dict(transit_parameters(), dt_p1_A_0=0.002)
    data = lc_data()
    _, model = build(params, 'lc', posterior=True, **data)
    t = np.linspace(data['t_lc']['A'][0], data['t_lc']['A'][-1], 37)
    assert model.evaluate('A', t=t, all_samples=True).shape == t.shape
    np.testing.assert_allclose(model.evaluate('A', t=data['t_lc']['A'], all_samples=True),
                               model.evaluate('A', all_samples=True), rtol=1e-12)


def non_linear_model(regressor):
    params = dict(transit_parameters(), nl_amp_A=2e-3, nl_tau_A=0.5)
    data = dict(lc_data(), non_linear_functions={'A': {'function': additive_nonlinear, 'regressor': regressor}})
    return params, data, build(params, 'lc', posterior=True, **data)[1]


# Fixed in 2.2.11: evaluate(t=...) kept the non-linear function's regressor of the fit, so it failed (ValueError).
def test_non_linear_function_at_new_times():
    params, data, model = non_linear_model(lc_times(0))
    times = data['t_lc']['A']
    # At the times of the data, new times change nothing:
    expected = model.evaluate('A', all_samples=True)
    np.testing.assert_allclose(model.evaluate('A', t=times.copy(), all_samples=True), expected, rtol=1e-12)
    # At a subset of them (with the first one, which the function reads), the model is that of the subset:
    np.testing.assert_allclose(model.evaluate('A', t=times[::7], all_samples=True), expected[::7], rtol=1e-12)
    # And the model is left as it was:
    np.testing.assert_array_equal(model.evaluate('A', all_samples=True), expected)


def test_non_linear_function_with_its_own_regressor_at_new_times():
    regressor = lc_times(0) - 2458000.
    params, data, model = non_linear_model(regressor)
    times = data['t_lc']['A']
    expected = model.evaluate('A', all_samples=True)
    with pytest.raises(ValueError, match='non_linear_regressors'):
        model.evaluate('A', t=times[::7], all_samples=True)
    np.testing.assert_allclose(model.evaluate('A', t=times[::7], non_linear_regressors=regressor[::7], all_samples=True),
                               expected[::7], rtol=1e-12)


# Fixed in 2.2.11: return_components read the planets' models of every instrument, and raised KeyError without them.
@pytest.mark.parametrize('extra', [{}, {'theta0_lc': 0.}], ids=['instrument', 'global'])
def test_components_for_an_instrument_without_a_transit(extra):
    params = {k: v for k, v in transit_parameters(('A', 'B')).items() if k not in ('q1_B', 'q2_B')}
    data = lc_data(('A', 'B'))
    _, model = build(dict(params, **extra), 'lc', posterior=True, **data)
    assert model.global_model == bool(extra)
    median, components = model.evaluate('B', all_samples=True, return_components=True)
    # (A global model's evaluate returns every instrument.)
    assert len(median) == (len(np.concatenate(list(data['t_lc'].values()))) if extra else len(data['t_lc']['B']))
    for name in ('p1', 'transit'):
        component = components[name]['B'] if extra else components[name]
        np.testing.assert_array_equal(component, np.ones(len(data['t_lc']['B'])))


# Fixed in 2.2.11: get_log_likelihood returned None for a global model without a GP.
def test_global_model_without_gp_has_a_likelihood():
    params = dict(transit_parameters(('A', 'B')), theta0_lc=0.)
    _, model = build(params, 'lc', **lc_data(('A', 'B')))
    assert model.global_model
    model.generate(params)
    assert np.isfinite(model.get_log_likelihood(params))


# Fixed in 2.2.11: the regressors of a global linear model were silently ignored, while theta0_lc was sampled.
@pytest.mark.parametrize('kind', ['lc', 'rv'])
def test_global_linear_regressors_raise(kind):
    names = ('A', 'B')
    params, data = ((transit_parameters(names), lc_data(names)) if kind == 'lc' else
                    (rv_parameters(names), rv_data(names)))
    data['linear_regressors_' + kind] = {kind: np.ones((sum(len(t) for t in data['t_' + kind].values()), 1))}
    with pytest.raises(ValueError, match='linear models are defined for each instrument'):
        build(dict(params, **{'theta0_' + kind: 0.}), kind, **data)


@pytest.mark.parametrize('kind', ['lc'])
def test_shared_jitter_without_gp_works(kind):
    params = {k: v for k, v in transit_parameters(('A', 'B')).items() if k not in ('sigma_w_A', 'sigma_w_B')}
    params['sigma_w_A_B'] = 60.
    _, model = build(params, 'lc', **lc_data(('A', 'B')))
    model.generate(params)
    assert np.isfinite(model.get_log_likelihood(params))


def shared_jitter_gp(mode):
    params = {k: v for k, v in instrument_parameters(('X', 'Y')).items() if k not in ('sigma_w_X', 'sigma_w_Y')}
    params['sigma_w_X_Y'] = 60.
    data = lc_data(('X', 'Y'), n=40)
    if mode == 'global':
        data['GP_regressors_lc'] = {'lc': stack(data['t_lc'], ('X', 'Y'))}
        params.update(gp_parameters('CeleriteMaternKernel', 'lc', 'lc'))
    else:
        data['GP_regressors_lc'] = {name: data['t_lc'][name] for name in ('X', 'Y')}
        params.update(gp_parameters('CeleriteMaternKernel', 'lc', 'X_Y'))
    return params, data


@pytest.mark.parametrize('mode', ['instrument', 'global'])
def test_shared_jitter_with_gp(mode):
    # Fixed in 2.2.11: a shared sigma_w_X_Y raised a KeyError once a GP was involved. It is the same model as one
    # jitter per instrument with the same value.
    params, data = shared_jitter_gp(mode)
    _, model = build(params, 'lc', **data)
    model.generate(params)
    separate = {k: v for k, v in params.items() if k != 'sigma_w_X_Y'}
    separate.update(sigma_w_X=60., sigma_w_Y=60.)
    _, expected = build(separate, 'lc', **shared_jitter_gp(mode)[1])
    expected.generate(separate)
    assert model.get_log_likelihood(params) == expected.get_log_likelihood(separate)


@pytest.mark.parametrize('remove,add', [(('mu_A', 'mu_B'), {'mu_A_B': 2.}),
                                        (('sigma_w_A', 'sigma_w_B'), {'sigma_w_A_B': 1.})],
                         ids=['mu', 'sigma_w'])
def test_rv_shared_instrument_parameters_give_a_clear_error(remove, add):
    # RVs don't support them, unlike photometry. Before 2.2.11, the error was "KeyError: mu_A" when fitting.
    params = {k: v for k, v in rv_parameters(('A', 'B')).items() if k not in remove}
    params.update(add)
    with pytest.raises(ValueError, match='only photometry supports'):
        build(params, 'rv', **rv_data(('A', 'B')))


def global_gp_likelihood(regressor, data):
    names = tuple(data['t_rv'])
    params = rv_parameters(names)
    params.update(gp_parameters('CeleriteMaternKernel', 'rv', 'rv'))
    _, model = build(params, 'rv', GP_regressors_rv={'rv': regressor}, **data)
    model.generate(params)
    return model.get_log_likelihood(params)


def test_one_dimensional_unsorted_global_regressor():
    # Fixed in 2.2.11: sort_GP needed two dimensions, although one is accepted when the regressor is already sorted.
    data = rv_data(('X', 'Y'))
    regressor = stack(data['t_rv'], ('X', 'Y'))
    assert np.any(np.diff(regressor[:, 0]) < 0)
    assert global_gp_likelihood(regressor[:, 0], data) == global_gp_likelihood(regressor, data)


def test_descending_global_regressor():
    # Fixed in 2.2.11: a regressor in descending order was taken as sorted, but celerite only accepts ascending ones.
    data = rv_data(('X',))
    backwards = {key: {'X': values['X'][::-1]} for key, values in data.items()}
    np.testing.assert_allclose(global_gp_likelihood(backwards['t_rv']['X'], backwards),
                               global_gp_likelihood(data['t_rv']['X'], data), rtol=1e-12)


def unknown_gp_input():
    params = dict(rv_parameters(), GP_nonsense_A=1.)
    data = rv_data()
    data['GP_regressors_rv'] = {'A': data['t_rv']['A']}
    return params, data


# Fixed in 2.2.11: the error was "KeyError: None".
def test_unknown_gp_parameter_has_a_useful_message():
    params, data = unknown_gp_input()
    with pytest.raises(Exception, match='nonsense'):
        build(params, 'rv', **data)


def qp_likelihood(names):
    params = rv_parameters(names)
    for name in names:
        params.update(gp_parameters('CeleriteQPKernel', 'rv', name))
    data = rv_data(names)
    data['GP_regressors_rv'] = {name: data['t_rv'][name] for name in names}
    _, model = build(params, 'rv', **data)
    model.generate(params)
    return model.get_log_likelihood(params)


def test_instrument_named_like_a_gp_parameter():
    # Fixed in 2.2.11: an instrument named B, C, L, Q... was mistaken for the GP parameter and raised a KeyError. The
    # name of an instrument doesn't matter to its likelihood.
    assert qp_likelihood(('A', 'B')) == qp_likelihood(('A', 'Z'))


# Fixed in 2.2.11: it imported mpl_toolkits.axes_grid, which matplotlib has removed.
def test_plots_module_imports():
    import juliet.plots  # noqa: F401


# ---------------------------------------------------------------- Options that never reach dynesty (issue #138)
class StopBeforeSampling(Exception):
    pass


@pytest.fixture
def dynesty_call(monkeypatch):
    """Stops juliet.fit at the moment it creates the sampler, and records what the sampler was given."""
    seen = {}

    # With the original's signature, which juliet reads to know what the sampler accepts:
    @functools.wraps(dynesty.NestedSampler.__new__)
    def record(cls, loglikelihood, prior_transform, ndim, **kwargs):
        seen.update(kwargs, loglikelihood=loglikelihood)
        raise StopBeforeSampling

    monkeypatch.setattr(dynesty.NestedSampler, '__new__', record)
    return seen


def small_fit(**load_kwargs):
    params = transit_parameters()
    return build(params, 'lc', **dict(lc_data(), **load_kwargs))[0]


@pytest.mark.parametrize('name,value', [('bound', 'single'), ('sample', 'unif'), ('walks', 7)])
def test_dynesty_keywords_reach_the_sampler(dynesty_call, name, value):
    # Fixed in 2.2.11 (#138): the keywords were read from NestedSampler's __init__, which it doesn't have.
    with pytest.raises(StopBeforeSampling):
        small_fit().fit(sampler='dynesty', **{name: value})
    assert dynesty_call.get(name) == value


def test_dynesty_rstate_reaches_the_sampler(dynesty_call):
    # Fixed in 2.2.11 (#138).
    rstate = np.random.default_rng(1)
    with pytest.raises(StopBeforeSampling):
        small_fit().fit(sampler='dynesty', rstate=rstate)
    assert dynesty_call.get('rstate') is rstate


def test_dynesty_default_options(dynesty_call):
    with pytest.raises(StopBeforeSampling):
        small_fit().fit(sampler='dynesty', n_live_points=123)
    assert (dynesty_call['bound'], dynesty_call['sample'], dynesty_call['nlive']) == ('multi', 'rwalk', 123)


# Fixed in 2.2.11: loglike called extra_loglikelihood without self.
def test_extra_loglikelihood(dynesty_call):
    extra = {'loglikelihood': lambda parameters: -1.5}
    with pytest.raises(StopBeforeSampling):
        small_fit(extra_loglikelihood=extra).fit(sampler='dynesty')
    loglike = dynesty_call['loglikelihood']
    values = transit_parameters()
    assert np.isfinite(loglike([values[name] for name in loglike.__self__.model_parameters]))
