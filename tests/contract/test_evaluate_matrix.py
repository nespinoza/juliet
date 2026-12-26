"""
The evaluation matrix of section 2.2 in claude_refactoring.md: each way of calling evaluate, on each kind of GP model.

Every test states the correct behaviour. Where juliet doesn't do that today the test is a strict xfail, so that fixing
the bug makes the suite fail until the xfail is removed: nothing gets fixed or broken without being noticed.

For a global GP, evaluate(instrument) returns only that instrument's points, and evaluate() with no instrument returns
the full model at all timestamps. This was decided by the maintainer: see section 6 of the report.
"""
import numpy as np
import pytest

from contract.helpers import NSAMPLES, gp_model, new_times

pytestmark = pytest.mark.contract

MODES = [('rv', 'instrument'), ('rv', 'global'), ('lc', 'instrument'), ('lc', 'global')]
ID = {mode: '{}-{}'.format(*mode) for mode in MODES}


def n_points(data, kind, name='X'):
    return len(data['t_' + kind][name])


def n_total(data, kind):
    return sum(len(t) for t in data['t_' + kind].values())


def plain(model, params, data, kind):
    assert model.evaluate('X', all_samples=True).shape == (n_points(data, kind),)


def no_instrument(model, params, data, kind):
    assert model.evaluate(all_samples=True).shape == (n_total(data, kind),)


def at_times(model, params, data, kind):
    t = new_times(data, kind)
    assert model.evaluate('X', t=t, GPregressors=t, all_samples=True).shape == t.shape


def at_times_no_instrument(model, params, data, kind):
    t = new_times(data, kind)
    assert model.evaluate(t=t, GPregressors=t, all_samples=True).shape == t.shape


def at_times_regressor_dictionary(model, params, data, kind):
    # As the docstring of evaluate_model describes GPregressors for global models:
    t = new_times(data, kind)
    assert model.evaluate('X', t=t, GPregressors={kind: t}, all_samples=True).shape == t.shape


def scalars(model, params, data, kind):
    assert model.evaluate('X', parameter_values=params).shape == (n_points(data, kind),)


def scalars_at_times(model, params, data, kind):
    t = new_times(data, kind)
    assert model.evaluate('X', parameter_values=params, t=t, GPregressors=t).shape == t.shape


def plain_after_times(model, params, data, kind):
    t = new_times(data, kind)
    model.evaluate('X', t=t, GPregressors=t, all_samples=True)
    assert model.evaluate('X', all_samples=True).shape == (n_points(data, kind),)


def other_instrument_after_times(model, params, data, kind):
    t = new_times(data, kind)
    model.evaluate('X', t=t, GPregressors=t, all_samples=True)
    assert model.evaluate('Y', all_samples=True).shape == (n_points(data, kind, 'Y'),)


def return_err(model, params, data, kind):
    median, upper, lower = model.evaluate('X', all_samples=True, return_err=True)
    assert np.all(upper >= median) and np.all(lower <= median)


def return_samples(model, params, data, kind):
    samples, median = model.evaluate('X', all_samples=True, return_samples=True)
    assert samples.shape == (NSAMPLES, n_points(data, kind))


def return_components(model, params, data, kind):
    median, components = model.evaluate('X', all_samples=True, return_components=True)
    assert median.shape == (n_points(data, kind),)
    assert components


def at_times_return_components(model, params, data, kind):
    t = new_times(data, kind)
    median, components = model.evaluate('X', t=t, GPregressors=t, all_samples=True, return_components=True)
    assert median.shape == t.shape
    assert components


def repeated_calls_agree(model, params, data, kind):
    first = model.evaluate('X', all_samples=True)
    model.evaluate('Y', all_samples=True)
    np.testing.assert_array_equal(model.evaluate('X', all_samples=True), first)


def at_times_is_repeatable(model, params, data, kind):
    t = new_times(data, kind)
    first = model.evaluate('X', t=t, GPregressors=t, all_samples=True)
    np.testing.assert_array_equal(model.evaluate('X', t=t, GPregressors=t, all_samples=True), first)


def at_data_times_matches_plain(model, params, data, kind):
    t = data['t_' + kind]['X']
    at_data = model.evaluate('X', t=t, GPregressors=t, all_samples=True)
    fresh = gp_model(kind, 'instrument' if not model.global_model else 'global')[0]
    np.testing.assert_allclose(at_data, fresh.evaluate('X', all_samples=True), rtol=1e-8)


# The calls that make no sense for a per-instrument model:
GLOBAL_ONLY = {no_instrument, at_times_no_instrument, at_times_regressor_dictionary}

# Left for 3.0 (the scope of phase 1 in docs/dev/refactoring/fable_claude_refactoring.md): a global model's
# evaluate(instrument) returns the model of every instrument, stacked, where section 6 of the report decided it should
# return that instrument's points. It works as designed in 2.2.x.
STACKED = 'Returns the stack of all instruments, not this one (section 6 of the report; left for 3.0)'
# evaluate(t=...) without an instrument raises a clear ValueError since 2.2.11 (each instrument has its own deterministic
# model, so the model at new times is defined for one of them). What it should return is left for 3.0.
NO_INSTRUMENT_AT_TIMES = 'evaluate(t=...) needs an instrument: a clear ValueError since 2.2.11; left for 3.0'
# Fixed in 2.2.11 (step 1.5): original_GPregressors set only by t= calls; noise_model.X not restored after a t= call;
# the t= path of global photometric GPs; evaluate() with no instrument (dictionary[None]); a GPregressors dictionary;
# single parameter values ignoring t; RV components sized for one instrument; global photometric components.

KNOWN = {
    (plain, ('rv', 'global')): (AssertionError, STACKED),
    (plain, ('lc', 'global')): (AssertionError, STACKED),
    (at_times_no_instrument, ('rv', 'global')): (ValueError, NO_INSTRUMENT_AT_TIMES),
    (at_times_no_instrument, ('lc', 'global')): (ValueError, NO_INSTRUMENT_AT_TIMES),
    (scalars, ('rv', 'global')): (AssertionError, STACKED),
    (scalars, ('lc', 'global')): (AssertionError, STACKED),
    (plain_after_times, ('rv', 'global')): (AssertionError, STACKED),
    (plain_after_times, ('lc', 'global')): (AssertionError, STACKED),
    (other_instrument_after_times, ('rv', 'global')): (AssertionError, STACKED),
    (other_instrument_after_times, ('lc', 'global')): (AssertionError, STACKED),
    (return_samples, ('rv', 'global')): (AssertionError, STACKED),
    (return_samples, ('lc', 'global')): (AssertionError, STACKED),
    (return_components, ('rv', 'global')): (AssertionError, STACKED),
    (return_components, ('lc', 'global')): (AssertionError, STACKED),
    (at_data_times_matches_plain, ('rv', 'global')): (AssertionError, STACKED),
    (at_data_times_matches_plain, ('lc', 'global')): (AssertionError, STACKED),
}

CALLS = [plain, no_instrument, at_times, at_times_no_instrument, at_times_regressor_dictionary, scalars, scalars_at_times,
         plain_after_times, other_instrument_after_times, return_err, return_samples, return_components,
         at_times_return_components, repeated_calls_agree, at_times_is_repeatable, at_data_times_matches_plain]


def cases():
    out = []
    for call in CALLS:
        for mode in MODES:
            if call in GLOBAL_ONLY and mode[1] != 'global':
                continue
            marks = []
            if (call, mode) in KNOWN:
                exception, reason = KNOWN[(call, mode)]
                marks = [pytest.mark.xfail(strict=True, raises=exception, reason=reason)]
            out.append(pytest.param(call, mode, id='{}-{}'.format(call.__name__, ID[mode]), marks=marks))
    return out


@pytest.mark.parametrize('call,mode', cases())
def test_evaluate(call, mode):
    kind, gp_mode = mode
    model, params, data = gp_model(kind, gp_mode)
    call(model, params, data, kind)


# ---------------------------------------------------------------- Values, not only shapes (step 1.5)
@pytest.mark.parametrize('kind', ['rv', 'lc'])
def test_a_global_model_at_an_instruments_data_times_equals_its_rows_of_the_plain_evaluation(kind):
    """The t= path (the instrument's model at the input times, the GP conditioned on every instrument's residuals) and
    the plain path (every instrument, stacked) agree where they overlap. Before 2.2.11, the plain path crashed and the
    photometric t= path raised KeyError."""
    model, params, data = gp_model(kind, 'global')
    t = data['t_' + kind]['X']
    at_times = model.evaluate('X', t=t, GPregressors=t, all_samples=True)
    stacked = model.evaluate('X', all_samples=True)
    np.testing.assert_allclose(at_times, stacked[model.instrument_indexes['X']], rtol=1e-10)


@pytest.mark.parametrize('with_times', [False, True])
def test_rv_components_are_the_instruments_and_add_up(with_times):
    model, params, data = gp_model('rv', 'instrument')
    kwargs = {}
    if with_times:
        t = new_times(data, 'rv')
        kwargs = dict(t=t, GPregressors=t)
    n = len(kwargs['t']) if with_times else n_points(data, 'rv')
    median, components = model.evaluate('X', all_samples=True, return_components=True, **kwargs)
    planets = [components[key] for key in components if key.startswith('p') and key[1:].isdigit()]
    assert all(planet.shape == (n,) for planet in planets)
    np.testing.assert_allclose(sum(planets), components['keplerian'], rtol=1e-10, atol=1e-10)
