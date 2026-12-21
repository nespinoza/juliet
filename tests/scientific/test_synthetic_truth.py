"""
The reference fits of the synthetic datasets (S1 to S6, A1) against the values they were made with (truth.json).

Every free parameter with a true value must be within MAX_SIGMA_FROM_TRUTH of the posterior median, in units of the
68% interval on the side of the truth. Each dataset is one noise realization, so a parameter is typically up to about
one sigma off and, among the 20 or so parameters of a dataset, sometimes two; three leaves room for that and catches a
model that is biased. Runs with other samplers (S2@multinest...) are checked the same way.

No fitting: these read the bundles, and skip a run whose bundle isn't there yet. A failure here is a finding to report
(step 0.5c), not a threshold to tune. A difference that the data themselves explain is marked in EXPLAINED: the test
reports it instead of failing.
"""
import warnings

import pytest

from scientific.bundles import RUN_IDS, cases, dataset_of, summary
from scientific.datasets import SYNTHETIC_FOLDERS, truth

MAX_SIGMA_FROM_TRUTH = 3.
# dataset: {parameter: reason}, for differences from the truth that come from the noise drawn, not from juliet (0.5c).
EXPLAINED = {
    'S4': {'q1_A': "Instrument A's white noise (seed 302) favours other limb darkening: projected on the response of "
                   "A's light curve to q1 and q2, it alone gives a delta chi2 of 23.9 (a chance of 6.5e-6). With it "
                   "and any GP draw, fitting q1_A and q2_A alone gains 11 to 13 in lnL over the truth, against at most "
                   "2.5 for 25 other seeds. juliet's posterior is right for these data."},
}

TTV_BUG = pytest.mark.xfail(strict=False, reason="Issue #135: with TTVs, juliet's model for every planet uses the last "
                                                "planet's shifted times, so the fit can be biased.")


def parametrized():
    out = []
    for case in cases([run for run in RUN_IDS if dataset_of(run) in SYNTHETIC_FOLDERS]):
        run = case.values[1]
        out.append(pytest.param(*case.values, id=case.id, marks=TTV_BUG if dataset_of(run) in ('S1a', 'S1b') else ()))
    return out


def sigmas_from_truth(row, value):
    width = row['upper'] if value > row['median'] else row['lower']
    return abs(value - row['median']) / width if width > 0 else float('inf')


@pytest.mark.parametrize('reference, run', parametrized())
def test_posterior_contains_the_true_values(reference, run):
    fitted = summary(reference, run)['parameters']
    values = truth(SYNTHETIC_FOLDERS[dataset_of(run)])
    free = {name: row for name, row in fitted.items() if row.get('free')}
    checked = {name: sigmas_from_truth(free[name], value) for name, value in values.items() if name in free}
    assert checked, 'No free parameter of this fit has a true value'
    explained = EXPLAINED.get(dataset_of(run), {})
    for name in sorted(explained):
        if checked.get(name, 0.) > MAX_SIGMA_FROM_TRUTH:
            warnings.warn('{} {}: {:.2f} sigma from the truth, explained: {}'.format(run, name, checked[name],
                                                                                    explained[name]))
    assert {name: round(value, 2) for name, value in checked.items()
            if value > MAX_SIGMA_FROM_TRUTH and name not in explained} == {}


def test_explained_differences_name_true_values():
    for dataset, explained in EXPLAINED.items():
        assert sorted(set(explained) - set(truth(SYNTHETIC_FOLDERS[dataset]))) == [], dataset
