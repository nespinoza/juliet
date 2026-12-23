"""
The checks added in 2.2.11 (step 1.7): inputs that juliet accepts but misreads or ignores give a warning, never an error,
and a valid input gives none.
"""
import types
import warnings

import numpy as np
import pytest

from support.build import build, make_priors, rv_parameters, transit_parameters
from support.datasets import lc_data, rv_data

import juliet

pytestmark = pytest.mark.contract

INPUTS = {'lc': (transit_parameters, lc_data), 'rv': (rv_parameters, rv_data)}


def messages(function):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        function()
    return [str(w.message) for w in caught if w.category is UserWarning]


@pytest.mark.parametrize('kind', INPUTS)
def test_valid_inputs_give_no_warning(kind):
    params, data = INPUTS[kind][0](), INPUTS[kind][1]()
    data['linear_regressors_' + kind] = {'A': np.ones((len(data['t_' + kind]['A']), 1))}
    assert messages(lambda: juliet.load(priors=make_priors(dict(params, theta0_A=1.)), **data)) == []


@pytest.mark.parametrize('bad', [np.nan, np.inf])
@pytest.mark.parametrize('name', ['t', 'y', 'yerr', 'linear_regressors'])
@pytest.mark.parametrize('kind', INPUTS)
def test_values_that_are_not_finite_give_a_warning(kind, name, bad):
    """Issue #41."""
    params, data = INPUTS[kind][0](), INPUTS[kind][1]()
    data['linear_regressors_' + kind] = {'A': np.ones((len(data['t_' + kind]['A']), 1))}
    data[name + '_' + kind]['A'][3] = bad
    found = messages(lambda: juliet.load(priors=make_priors(dict(params, theta0_A=1.)), **data))
    assert len(found) == 1
    assert found[0].startswith('1 of the values of')
    assert ('for A' if name == 'linear_regressors' else 'for instrument A') in found[0]


def test_nan_in_a_data_file_gives_a_warning(tmp_path):
    data = lc_data()
    data['y_lc']['A'][3] = np.nan
    path = tmp_path / 'data' / 'lc.dat'
    path.parent.mkdir()
    path.write_text(''.join('{!r} {!r} {!r} A\n'.format(float(t), float(y), float(yerr)) for t, y, yerr in
                            zip(data['t_lc']['A'], data['y_lc']['A'], data['yerr_lc']['A'])))
    with pytest.warns(UserWarning, match='1 of the values of y_lc for instrument A'):
        juliet.load(priors=make_priors(transit_parameters()), lcfilename=str(path))


def test_rv_instrument_name_with_an_underscore_works():
    """mu_ and sigma_w_ are looked for by their full name in RVs, so the name is only a problem with GPs and linear models."""
    data = {key: {'LCO_i': values['A']} for key, values in rv_data().items()}
    renamed = {name.replace('_A', '_LCO_i'): value for name, value in rv_parameters().items()}
    likelihoods = []
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        for params, inputs in [(renamed, data), (rv_parameters(), rv_data())]:
            _, model = build(params, 'rv', **inputs)
            model.generate(params)
            likelihoods.append(model.get_log_likelihood(params))
    assert likelihoods[0] == likelihoods[1]


class Stop(Exception):
    pass


@pytest.mark.parametrize('light_travel', [True, False])
def test_t_secondary_with_light_travel_delay_gives_a_warning(tmp_path, monkeypatch, light_travel):
    """Issue #119."""
    monkeypatch.setattr(juliet.fit, 'set_prior_transform', lambda self: (_ for _ in ()).throw(Stop))
    params = dict(transit_parameters(), fp_p1=1e-3, t_secondary_p1=2458460.5 + 0.85)
    dataset = juliet.load(priors=make_priors(params), out_folder=str(tmp_path / 'out'), **lc_data())

    def fit():
        with pytest.raises(Stop):
            dataset.fit(sampler='dynesty', light_travel_delay=light_travel, stellar_radius=1.)
    found = [message for message in messages(fit) if 't_secondary_p1' in message]
    assert len(found) == (1 if light_travel else 0)


def test_files_are_copied_to_a_folder_with_spaces(tmp_path):
    """They were copied with cp in a shell, which failed for these paths without an error."""
    source = tmp_path / 'my data'
    source.mkdir()
    data = rv_data()
    text = ''.join('{!r} {!r} {!r} A\n'.format(*map(float, row)) for row in
                   zip(data['t_rv']['A'], data['y_rv']['A'], data['yerr_rv']['A']))
    (source / 'rvs.dat').write_text(text)
    out = tmp_path / 'my fit'
    juliet.load(priors=make_priors(rv_parameters()), rvfilename=str(source / 'rvs.dat'), out_folder=str(out))
    assert (out / 'rvs.dat').read_text() == text


def multinest_fit(tmp_path, monkeypatch, length, writes):
    """Start a fit whose out_folder has the given length, with a stand-in for pymultinest that may write no results."""
    def run(LogLikelihood, Prior, n_dims, n_live_points=1, max_modes=1, outputfiles_basename='', resume=False, verbose=False):
        if writes:
            open(outputfiles_basename + 'post_equal_weights.dat', 'w').close()

    class Analyzer:
        def __init__(self, n_params, outputfiles_basename=''):
            raise Stop
    module = juliet.fit.__init__.__globals__
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(module, 'pymultinest', types.SimpleNamespace(run=run, Analyzer=Analyzer))
    monkeypatch.setitem(module, 'force_dynesty', False)
    dataset = juliet.load(priors=make_priors(rv_parameters()), out_folder='a' * length, **rv_data())
    dataset.fit(sampler='multinest')


def test_multinest_accepts_paths_of_the_longest_length(tmp_path, monkeypatch):
    def fit():
        with pytest.raises(Stop):
            multinest_fit(tmp_path, monkeypatch, 69, writes=True)
    assert not [message for message in messages(fit) if 'MultiNest output files' in message]


def test_multinest_warns_about_a_long_path_but_still_runs(tmp_path, monkeypatch):
    # Later versions of MultiNest accept it.
    with pytest.warns(UserWarning, match='MultiNest output files'), pytest.raises(Stop):
        multinest_fit(tmp_path, monkeypatch, 70, writes=True)


def test_multinest_without_results_for_a_long_path_gives_a_clear_error(tmp_path, monkeypatch):
    with pytest.warns(UserWarning, match='MultiNest output files'), pytest.raises(RuntimeError, match='shorter out_folder'):
        multinest_fit(tmp_path, monkeypatch, 70, writes=False)


@pytest.mark.parametrize('law,use', [('exponential', 'u1 and u2'), ('power2', 'u1 and u2'), ('nonlinear', 'c1, c2, c3 and c4')])
def test_q1_and_q2_with_a_law_that_has_none(law, use):
    # It was an UnboundLocalError when fitting.
    with pytest.raises(ValueError, match='instrument A.*' + use):
        juliet.load(priors=make_priors(transit_parameters()), ld_laws=law, **lc_data())


def prior_file(tmp_path, params, starts=None):
    lines = [' '.join([name, 'uniform', '0.,1e10'] + ([repr(starts[name])] if starts else [])) for name in params]
    path = tmp_path / 'priors_in.dat'
    path.write_text('\n'.join(lines) + '\n')
    return str(path)


def test_starting_point_with_a_prior_file(tmp_path):
    """It was ignored without a warning. It now has precedence over the fourth column of the file."""
    params, data = transit_parameters(), lc_data()
    without = juliet.load(priors=prior_file(tmp_path, params), starting_point=params, **data)
    assert without.starting_point == params
    path = prior_file(tmp_path, params, starts=params)
    assert juliet.load(priors=path, **data).starting_point == params
    given = {'p_p1': 0.123}
    assert juliet.load(priors=path, starting_point=given, **data).starting_point == dict(params, **given)
    assert given == {'p_p1': 0.123}


def test_starting_point_for_some_parameters_is_written_to_the_output_folder(tmp_path):
    params = transit_parameters()
    out = str(tmp_path / 'out') + '/'
    juliet.load(priors=prior_file(tmp_path, params), starting_point={'p_p1': 0.123}, out_folder=out, **lc_data())
    lines = {line.split()[0]: line.split() for line in open(out + 'priors.dat') if line.strip()}
    assert len(lines['p_p1']) == 4 and float(lines['p_p1'][3]) == 0.123
    assert len(lines['P_p1']) == 3
