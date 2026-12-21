"""
An eclipse model is the same whatever juliet evaluated before it.

batman finds the time of conjunction of an eclipse model from t_secondary only when t_secondary differs from its
previous call. juliet 2.2.10 and earlier set t0 before every call, so when the same t_secondary came twice in a row the
eclipse was placed from t0 and t_secondary was ignored. That happens to every repeated sample of an equal-weight
posterior, whose copies sit next to each other, so their stored log-likelihoods were wrong (S2 of the ref-2.2.10
reference, step 0.5c of docs/dev/refactoring/fable_claude_refactoring.md).
"""
import numpy as np
import pytest

from support.build import build, transit_parameters

pytestmark = pytest.mark.unit

T0, P = 2458460.5, 1.7
# t_secondary away from t0 + P/2, so that an eclipse placed from t0 would be visibly elsewhere:
T_SECONDARY = T0 + P / 2. + 0.02
TIMES = np.concatenate([T0 + np.linspace(-0.1, 0.1, 120), T_SECONDARY + np.linspace(-0.1, 0.1, 120)])


def parameters(with_transit):
    values = dict(transit_parameters(), fp_p1=0.01, t_secondary_p1=T_SECONDARY)
    if not with_transit:
        del values['q1_A'], values['q2_A']
    return values


def generate(model, values):
    model.generate(values)
    assert model.modelOK
    return np.copy(model.model['A']['deterministic'])


@pytest.mark.parametrize('with_transit', [False, True], ids=['eclipse', 'transit_and_eclipse'])
def test_the_same_sample_twice_gives_the_same_model(with_transit):
    values = parameters(with_transit)
    data = {'t_lc': {'A': TIMES}, 'y_lc': {'A': np.ones(len(TIMES))}, 'yerr_lc': {'A': np.full(len(TIMES), 1e-4)}}
    _, model = build(values, 'lc', **data)
    first = generate(model, values)
    np.testing.assert_array_equal(generate(model, values), first)
    # After another sample with the same t_secondary:
    generate(model, dict(values, t0_p1=T0 + 0.01))
    np.testing.assert_array_equal(generate(model, values), first)
    # And the eclipse is centred on t_secondary:
    times, eclipse = TIMES[len(TIMES) // 2:], first[len(TIMES) // 2:]
    in_eclipse = eclipse < eclipse.max() - 0.005
    assert abs(np.mean(times[in_eclipse]) - T_SECONDARY) < 0.002
