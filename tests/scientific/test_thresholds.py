"""
The comparison thresholds (validation/measure_thresholds.py, step 0.5c) and the rules compare_references.py compares
by. No fitting.
"""
import json

from scientific.bundles import references  # (puts validation/ on sys.path)
import compare_references  # noqa: E402  validation/compare_references.py
import measure_thresholds  # noqa: E402  validation/measure_thresholds.py
import settings  # noqa: E402  validation/settings.py
from catalog import NOT_COMPARED  # noqa: E402


def row(median, width=1.):
    return {'median': median, 'lower': width, 'upper': width, 'free': True}


def test_limits_widen_the_measured_scatter_and_keep_the_floor():
    measured = {'shift_sigma': 1., 'width_ratio_low': 0.8, 'width_ratio_high': 1.25, 'lnZ_sigma': 4.}
    limits = measure_thresholds.limits_from(measured)
    assert limits['shift_sigma'] == measure_thresholds.MARGIN * 1.
    assert limits['width_ratio_low'] == 0.8 ** measure_thresholds.MARGIN
    assert limits['width_ratio_high'] == 1.25 ** measure_thresholds.MARGIN
    tiny = measure_thresholds.limits_from({'shift_sigma': 0., 'width_ratio_low': 1., 'width_ratio_high': 1.,
                                           'lnZ_sigma': 0.})
    assert tiny == measure_thresholds.FLOOR


def test_two_runs_get_the_loosest_of_their_limits():
    a = {'shift_sigma': 1., 'width_ratio_low': 0.9, 'width_ratio_high': 1.5, 'lnZ_sigma': 2.}
    b = {'shift_sigma': 0.5, 'width_ratio_low': 0.7, 'width_ratio_high': 1.2, 'lnZ_sigma': 3.}
    assert measure_thresholds.loosest(a, b) == {'shift_sigma': 1., 'width_ratio_low': 0.7, 'width_ratio_high': 1.5,
                                                'lnZ_sigma': 3.}


def test_a_peak_is_compared_only_when_both_fits_weigh_it():
    def fit(weight):
        return {'dataset': 'R4b', 'parameters': {},
                'modes': {'big': {'weight': 1. - weight, 'parameters': {'K_p1': row(5.)}},
                          'small': {'weight': weight, 'parameters': {'K_p1': row(5.)}}}}
    names = [name for name, _, _ in compare_references.parameter_pairs(fit(0.5), fit(0.003))]
    assert names == ['K_p1 [big]']
    names = [name for name, _, _ in compare_references.parameter_pairs(fit(0.5), fit(0.3))]
    assert names == ['K_p1 [big]', 'K_p1 [small]']


def test_parameters_not_compared_are_left_out():
    assert 't0_p2' in NOT_COMPARED['R4b']
    fit = {'dataset': 'R4b', 'parameters': {'t0_p2': row(1.), 'K_p2': row(2.)}}
    assert [name for name, _, _ in compare_references.parameter_pairs(fit, fit)] == ['K_p2']


def test_every_run_with_repeats_has_thresholds():
    thresholds = compare_references.load_thresholds()
    if thresholds is None:
        return
    for reference in references():
        if reference.name != thresholds['reference']:
            continue
        measured = measure_thresholds.measure(reference)
        assert sorted(set(measured) - set(thresholds)) == []
        for run in measured:
            assert set(thresholds[run]) == set(measure_thresholds.FLOOR), run
    assert set(thresholds['default']) == set(measure_thresholds.FLOOR)
    json.dumps(thresholds)


def test_a_sampler_upgrade_alone_is_told_apart(tmp_path):
    def reference(name, dynesty, numpy='2.2.6'):
        folder = tmp_path / name
        folder.mkdir()
        environment = {'juliet': {'version': '2.2.11', 'commit': 'abc'}, 'python': '3.12',
                       'dependencies': {'dynesty': dynesty, 'numpy': numpy}}
        (folder / 'reference.json').write_text(json.dumps({'environment': environment}))
        return folder
    pinned, upgraded = reference('pinned', '2.1.5'), reference('upgraded', '3.2.0')
    assert compare_references.only_samplers_differ(pinned, upgraded)
    assert not compare_references.only_samplers_differ(pinned, reference('same', '2.1.5'))
    assert not compare_references.only_samplers_differ(pinned, reference('numpy', '3.2.0', numpy='2.3.0'))


def test_a_fix_that_changes_results_is_expected_only_across_it():
    why = settings.changed_by_fix('S1a', '2.2.10', '2.2.11')
    assert why and '#135' in why
    assert settings.changed_by_fix('S1a', '2.2.10') == why
    assert settings.changed_by_fix('S1a', '2.2.11', '2.2.12') is None
    assert settings.changed_by_fix('S1a', '2.2.10', '2.2.10') is None
    assert settings.changed_by_fix('S2', '2.2.10', '2.2.11') is None
    assert settings.changed_by_fix('S1b', '2.2.11.dev0') is None


def test_runs_added_from_other_references():
    """Datasets newer than the reference have the limits of their own repeats, and they don't change `default`."""
    thresholds = compare_references.load_thresholds()
    folders = {reference.name: reference for reference in references()}
    assert {'R10', 'S7'} <= set(thresholds['added']['ref-eccentric'])
    for reference, runs in thresholds['added'].items():
        measured = measure_thresholds.measure(folders[reference])
        for run in runs:
            assert run not in measure_thresholds.measure(folders[thresholds['reference']])
            limits = measure_thresholds.limits_from(measured[run])
            assert thresholds[run] == {key: round(value, 3) for key, value in limits.items()}, run
    added = sum(thresholds['added'].values(), [])
    others = [limits for run, limits in thresholds.items() if run not in added + ['reference', 'added', 'default']]
    assert thresholds['default'] == measure_thresholds.loosest(*others)
