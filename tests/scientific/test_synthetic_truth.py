"""
The reference fits of the synthetic datasets (S1 to S6, A1) against the values they were made with (truth.json).

Every free parameter with a true value must be within MAX_SIGMA_FROM_TRUTH of the posterior median, in units of the
68% interval on the side of the truth. Each dataset is one noise realization, so a parameter is typically up to about
one sigma off and, among the 20 or so parameters of a dataset, sometimes two; three leaves room for that and catches a
model that is biased. Runs with other samplers (S2@ultranest...) are checked the same way.

No fitting: these read the bundles, and skip a run whose bundle isn't there yet. A failure here is a finding to report
(step 0.5c), not a threshold to tune.
"""
import pytest

from scientific.bundles import RUN_IDS, cases, dataset_of, summary
from scientific.datasets import SYNTHETIC_FOLDERS, truth

MAX_SIGMA_FROM_TRUTH = 3.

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
    assert {name: round(value, 2) for name, value in checked.items() if value > MAX_SIGMA_FROM_TRUTH} == {}
