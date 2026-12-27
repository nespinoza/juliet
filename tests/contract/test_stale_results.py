"""
fit reads the results it finds only if they were made with the same data, priors and options (step 1.7b, decision D11).

The results file has a fingerprint of what they were made with. With an out_folder, results of another fit are an error;
without one, the results in the working directory are ignored. Files of juliet < 2.2.11 have no fingerprint: they are read.
"""
import copy
import os
import pickle
import warnings
from pathlib import Path

import numpy as np
import pytest

import juliet
from contract.helpers import write_results
from contract.test_file_round_trip import DATA_ARGUMENTS, ROUND_TRIP
from support.astrometry import J2017_5, PARAMETERS, simulate
from support.build import make_priors, make_samples, transit_parameters
from support.datasets import lc_data

pytestmark = pytest.mark.contract

PICKLE = '_dynesty_NS_posteriors.pkl'


class SamplerRan(Exception):
    pass


@pytest.fixture
def real_sampler():
    """For tests that run dynesty."""


@pytest.fixture(autouse=True)
def no_sampler(monkeypatch, request):
    if 'real_sampler' in request.fixturenames:
        return
    import dynesty

    def stop(*args, **kwargs):
        raise SamplerRan()

    monkeypatch.setattr(dynesty.NestedSampler, '__new__', stop)


def finished_fit(folder, priors, load_kwargs, fit_kwargs=None, legacy=False):
    """Leave in the folder what a fit does, without running it."""
    free = [name for name in priors if priors[name]['distribution'].lower() != 'fixed']
    write_results(folder, make_samples({name: 0.5 for name in free}, nsamples=20))
    if legacy:
        return
    dataset = juliet.load(priors=copy.deepcopy(priors), **copy.deepcopy(load_kwargs))
    # The fingerprint of the fit, from an object that stops before reading or writing. It has no out_folder, as in the tests
    # marked writes_to_cwd, because load would write its files there:
    fit = juliet.fit.__new__(juliet.fit)
    recorded = {}

    def stop(self, results_file):
        recorded.update(self.fingerprint())
        raise SamplerRan()

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(juliet.fit, 'compare_with_results', stop)
        here = os.getcwd()
        os.chdir(folder)
        try:
            with pytest.raises(SamplerRan):
                fit.__init__(dataset, sampler='dynesty', **(fit_kwargs or {}))
        finally:
            os.chdir(here)
    with open(folder + PICKLE, 'rb') as f:
        out = pickle.load(f)
    out['fingerprint'] = recorded
    with open(folder + PICKLE, 'wb') as f:
        pickle.dump(out, f)


def load_and_fit(priors, fit_kwargs=None, **load_kwargs):
    # (Without an out_folder only in the tests marked writes_to_cwd.)
    return juliet.load(priors=copy.deepcopy(priors), **copy.deepcopy(load_kwargs)).fit(sampler='dynesty', **(fit_kwargs or {}))


# ---------------------------------------------------------------- The same fit
@pytest.mark.parametrize('config', ROUND_TRIP)
def test_fingerprint_is_the_same_after_reading_the_folder(config, out_folder, monkeypatch):
    """For every kind of data and model: reloading from the folder is not mistaken for another fit."""
    arguments = config.data()
    priors = make_priors(config.params, config.fixed)
    finished_fit(out_folder, priors, arguments, config.model_kwargs)
    seen = []
    # (Reading these made-up samples back is not the point, so stop after comparing.)
    compare = juliet.fit.compare_with_results

    def compare_and_stop(self, results_file):
        seen.append(compare(self, results_file))
        raise SamplerRan()

    monkeypatch.setattr(juliet.fit, 'compare_with_results', compare_and_stop)
    options = {name: value for name, value in arguments.items() if name not in DATA_ARGUMENTS}
    for load_kwargs in (dict(arguments, priors=priors), dict(options, input_folder=out_folder)):
        dataset = juliet.load(out_folder=out_folder, **copy.deepcopy(load_kwargs))
        assert dataset.folder_differences == {}
        with pytest.raises(SamplerRan):
            dataset.fit(sampler='dynesty', **config.model_kwargs)
    assert seen == [[], []]


def test_matching_results_are_read(out_folder, recwarn):
    priors = make_priors(transit_parameters())
    finished_fit(out_folder, priors, lc_data())
    results = load_and_fit(priors, out_folder=out_folder, **lc_data())
    assert len(results.posteriors['posterior_samples']['p_p1']) == 20
    assert not [w for w in recwarn if w.category is UserWarning]


@pytest.mark.writes_to_cwd
def test_matching_results_are_read_from_the_working_directory(tmp_path, capsys):
    priors = make_priors(transit_parameters())
    finished_fit(str(tmp_path) + '/', priors, lc_data())
    load_and_fit(priors, **lc_data())
    assert 'Ignoring' not in capsys.readouterr().out


def test_sampler_options_and_starting_point_are_not_compared(out_folder):
    params = transit_parameters()
    priors = make_priors(params)
    finished_fit(out_folder, priors, lc_data())
    load_and_fit(priors, dict(n_live_points=77), out_folder=out_folder, starting_point=params, **lc_data())


# ---------------------------------------------------------------- Another fit, with an out_folder
def changed_prior(priors, data):
    priors['p_p1'] = {'distribution': 'uniform', 'hyperparameters': [0., 0.9]}


def fixed_prior(priors, data):
    priors['P_p1'] = {'distribution': 'fixed', 'hyperparameters': 3.}


def changed_flux(priors, data):
    data['y_lc']['A'][3] += 1e-6


def changed_error(priors, data):
    data['yerr_lc']['A'][3] *= 1.5


def fewer_points(priors, data):
    for name in ('t_lc', 'y_lc', 'yerr_lc'):
        data[name]['A'] = data[name]['A'][:-1]


FILES = [(changed_prior, 'priors.dat, prior on p_p1: was '), (fixed_prior, 'priors.dat, prior on P_p1: was '),
         (changed_flux, 'lc.dat, photometry of A'), (changed_error, 'lc.dat, photometry of A'),
         (fewer_points, 'lc.dat, photometry of A')]


@pytest.mark.parametrize('results', ['fingerprint', 'legacy', 'none'])
@pytest.mark.parametrize('change,message', FILES)
def test_other_inputs_in_the_folder_are_an_error(change, message, results, out_folder):
    """Also if the results are of juliet < 2.2.11, or if the fit never finished: the files have the inputs."""
    priors, data = make_priors(transit_parameters()), lc_data()
    juliet.load(priors=priors, out_folder=out_folder, **data)
    if results != 'none':
        finished_fit(out_folder, priors, data, legacy=results == 'legacy')
    before = {path.name: path.read_bytes() for path in Path(out_folder).iterdir()}
    change(priors, data)
    with pytest.raises(ValueError) as error:
        load_and_fit(priors, out_folder=out_folder, **data)
    assert out_folder in str(error.value) and message in str(error.value)
    assert {path.name: path.read_bytes() for path in Path(out_folder).iterdir()} == before


@pytest.mark.parametrize('config', ROUND_TRIP)
def test_every_file_in_the_folder_is_compared(config, out_folder):
    """For every kind of data: change each array given to load, and the file that holds it is named."""
    arguments, priors = config.data(), make_priors(config.params, config.fixed)
    juliet.load(priors=priors, out_folder=out_folder, **copy.deepcopy(arguments))
    for name in sorted(DATA_ARGUMENTS & set(arguments)):
        changed = copy.deepcopy(arguments)
        instrument = list(changed[name])[-1]
        changed[name][instrument] = np.array(changed[name][instrument], dtype=float) + 1e-3
        kind = name.split('_')[-1]
        expected = 'GP_{}_regressors.dat'.format(kind) if name.startswith('GP') else {'lc': 'lc.dat', 'rv': 'rvs.dat'}[kind]
        assert list(juliet.load(priors=priors, out_folder=out_folder, **changed).folder_differences) == [expected], name


def other_function(x, p):
    return 2. * x


@pytest.mark.parametrize('load_kwargs,fit_kwargs,message', [
    ({'ld_laws': 'logarithmic'}, {}, 'limb-darkening law of A: was quadratic, now logarithmic'),
    ({'lc_instrument_supersamp': ['A'], 'lc_n_supersamp': [5], 'lc_exptime_supersamp': [0.02]}, {},
     'supersampling of A: only in this fit'),
    ({}, {'ecclim': 0.5}, 'ecclim: was 1.0, now 0.5'),
    ({}, {'light_travel_delay': True, 'stellar_radius': 1.}, 'light_travel_delay: was False, now True'),
    ({'non_linear_functions': {'A': {'function': other_function, 'regressor': np.arange(3.)}}}, {},
     'non-linear function of A: only in this fit'),
    ({'extra_loglikelihood': {'loglikelihood': lambda p: 0.}}, {}, 'extra_loglikelihood: only in this fit'),
])
def test_other_options_are_an_error(load_kwargs, fit_kwargs, message, out_folder):
    priors = make_priors(transit_parameters())
    finished_fit(out_folder, priors, lc_data())
    with pytest.raises(ValueError, match=message.replace('.', r'\.')):
        load_and_fit(priors, fit_kwargs, out_folder=out_folder, **lc_data(), **load_kwargs)


@pytest.mark.parametrize('given', [lambda function: function, lambda function: {'loglikelihood': function}],
                         ids=['function', 'dictionary'])
def test_only_a_warning_if_the_code_of_a_function_changed(given, out_folder):
    """
    Code can change without changing the function's values (a comment, for example), so this isn't an error. (In juliet 2.2.11,
    there was no warning if the function was given in a dictionary, the only form that its likelihood accepted.)
    """
    priors = make_priors(transit_parameters())
    finished_fit(out_folder, priors, dict(lc_data(), extra_loglikelihood=given(lambda p: 0.)))
    with pytest.warns(UserWarning, match='another version of the extra_loglikelihood'):
        load_and_fit(priors, out_folder=out_folder, **lc_data(), extra_loglikelihood=given(lambda p: 0. * 2))


def test_results_of_2_2_11_do_not_have_the_code_of_the_likelihood(out_folder, recwarn):
    """(If it was given in a dictionary.) They are read, without a warning."""
    priors, likelihood = make_priors(transit_parameters()), {'loglikelihood': lambda p: 0.}
    finished_fit(out_folder, priors, dict(lc_data(), extra_loglikelihood=likelihood))
    with open(out_folder + PICKLE, 'rb') as f:
        out = pickle.load(f)
    out['fingerprint']['functions']['extra_loglikelihood'] = None
    with open(out_folder + PICKLE, 'wb') as f:
        pickle.dump(out, f)
    load_and_fit(priors, out_folder=out_folder, extra_loglikelihood=likelihood, **lc_data())
    assert not [w for w in recwarn if w.category is UserWarning]


@pytest.mark.parametrize('name', ['t', 'abscissa', 'err', 'scan_angle', 'parallax_factor', 'reference_epoch'])
def test_other_astrometry_is_an_error(name, out_folder):
    priors, data = make_priors(PARAMETERS), dict(simulate(), reference_epoch=J2017_5)
    finished_fit(out_folder, priors, {'extra_loglikelihood': juliet.astrometry_likelihood(**data)})
    load_and_fit(priors, out_folder=out_folder, extra_loglikelihood=juliet.astrometry_likelihood(**data))
    message = 'astrometry of Gaia: not the same values'
    if name == 'reference_epoch':
        message = 'reference epoch of the astrometry: was 2457936.875, now 2457936.876'
        data[name] += 1e-3
    else:
        data[name][3] += 1e-3
    with pytest.raises(ValueError, match=message.replace('.', r'\.')):
        load_and_fit(priors, out_folder=out_folder, extra_loglikelihood=juliet.astrometry_likelihood(**data))


def test_other_regressors_of_the_astrometry_are_an_error(out_folder):
    priors, data = make_priors(dict(PARAMETERS, GP_sigma_Gaia=0.05, GP_rho_Gaia=30.)), simulate()
    finished_fit(out_folder, priors, {'extra_loglikelihood': juliet.astrometry_likelihood(**data)})
    load_and_fit(priors, out_folder=out_folder, extra_loglikelihood=juliet.astrometry_likelihood(**data))
    with pytest.raises(ValueError, match='GP regressors of the astrometry of Gaia: not the same values'):
        load_and_fit(priors, out_folder=out_folder,
                     extra_loglikelihood=juliet.astrometry_likelihood(**data, GP_regressors=data['scan_angle']))


def test_a_joint_fit_read_without_its_astrometry_is_an_error(out_folder):
    outer = {name.replace('p1', 'p2'): value for name, value in PARAMETERS.items()}
    priors = make_priors(dict(transit_parameters(), **outer))
    finished_fit(out_folder, priors, dict(lc_data(), extra_loglikelihood=juliet.astrometry_likelihood(**simulate())))
    with pytest.raises(ValueError, match='astrometry of Gaia: not in this fit'):
        load_and_fit(priors, out_folder=out_folder, **lc_data())


# ---------------------------------------------------------------- Another fit, without an out_folder
@pytest.mark.writes_to_cwd
def test_results_of_another_fit_in_the_working_directory_are_ignored_and_kept(tmp_path, capsys, real_sampler):
    params = transit_parameters()
    fixed = tuple(name for name in params if name != 'p_p1')
    priors, folder = make_priors(params, fixed), str(tmp_path) + '/'
    options = dict(n_live_points=20, maxiter=30)

    first = load_and_fit(priors, options, **lc_data(seed=11))
    table = Path('posteriors.dat').read_text()
    assert 'Ignoring' not in capsys.readouterr().out
    # The same fit is read, not run again:
    again = load_and_fit(priors, options, **lc_data(seed=11))
    np.testing.assert_array_equal(again.posteriors['posterior_samples']['p_p1'], first.posteriors['posterior_samples']['p_p1'])

    second = load_and_fit(priors, options, **lc_data(seed=12))
    assert capsys.readouterr().out.count('Ignoring ') == 1
    for name, results in ((PICKLE, second), (PICKLE + '.old', first)):
        with open(folder + name, 'rb') as f:
            np.testing.assert_array_equal(pickle.load(f)['posterior_samples']['p_p1'],
                                          results.posteriors['posterior_samples']['p_p1'])
    assert Path('posteriors.dat').read_text() != table


# ---------------------------------------------------------------- Results of juliet < 2.2.11
def test_legacy_results_are_read_without_a_warning(out_folder):
    priors = make_priors(transit_parameters())
    finished_fit(out_folder, priors, lc_data(), legacy=True)
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='.*[Rr]esults')
        load_and_fit(priors, out_folder=out_folder, **lc_data())


@pytest.mark.writes_to_cwd
def test_legacy_results_in_the_working_directory_give_a_warning(tmp_path):
    priors = make_priors(transit_parameters())
    finished_fit(str(tmp_path) + '/', priors, lc_data(), legacy=True)
    with pytest.warns(UserWarning, match='Reading the results found in the working directory'):
        load_and_fit(priors, **lc_data(seed=12))


def test_legacy_results_with_other_parameters_give_a_warning(out_folder):
    params = transit_parameters()
    finished_fit(out_folder, make_priors(params), lc_data(), legacy=True)
    with pytest.warns(UserWarning, match='Fixed in the priors: P_p1'):
        load_and_fit(make_priors(params, fixed=('P_p1',)), out_folder=out_folder, **lc_data())


def test_results_of_a_later_fingerprint_version_are_read(out_folder):
    priors = make_priors(transit_parameters())
    finished_fit(out_folder, priors, lc_data())
    with open(out_folder + PICKLE, 'rb') as f:
        out = pickle.load(f)
    out['fingerprint'] = {'version': 99}
    with open(out_folder + PICKLE, 'wb') as f:
        pickle.dump(out, f)
    load_and_fit(priors, out_folder=out_folder, **lc_data())


def test_load_leaves_no_temporary_files(out_folder):
    juliet.load(priors=make_priors(transit_parameters()), out_folder=out_folder, **lc_data())
    assert sorted(os.listdir(out_folder)) == ['lc.dat', 'priors.dat']
