"""
The reference fits with each sampler (validation/settings.py): what a sampler does, apart from juliet's models.

- A1 has a posterior and evidence known exactly (validation/analytic.py). Every sampler's fit of it must match them.
- R3, R4b, R5 and S2 are also fitted with dynamic dynesty, and R3 and S2 with MultiNest (SAMPLER_DATASETS in
  validation/settings.py; UltraNest fits only A1, because it takes days on the others). Each of those posteriors must agree with the main (static dynesty) fit
  of the same dataset in the same reference.

When a later reference moves away from an earlier one, these say whether a sampler moved: compare_references.py lists
the package versions that changed. No fitting: these read the bundles, and skip a run whose bundle isn't there (a
reference made without pymultinest has no MultiNest runs). A failure here is a finding to report (step 0.5c).
"""
import numpy as np
import pytest

from scientific.bundles import RUN_IDS, cases, dataset_of, summary  # (puts validation/ on sys.path)
import analytic  # noqa: E402  validation/analytic.py
import compare_references  # noqa: E402  validation/compare_references.py
import measure_thresholds  # noqa: E402  validation/measure_thresholds.py

# When there is no validation/THRESHOLDS.json (step 0.5c measures it from the scatter between repeat runs):
PROVISIONAL = {'shift_sigma': 0.5, 'width_ratio_low': 0.8, 'width_ratio_high': 1.25, 'lnZ_sigma': 5.}


def limits(run):
    """A sampler's fit agrees with the main one when they differ by no more than the repeats of either one do."""
    thresholds = compare_references.load_thresholds()
    if thresholds is None:
        return PROVISIONAL
    return measure_thresholds.loosest(compare_references.thresholds_for(thresholds, dataset_of(run)),
                                      compare_references.thresholds_for(thresholds, run))


@pytest.mark.parametrize('reference, run', cases([run for run in RUN_IDS if dataset_of(run) == 'A1']))
def test_A1_matches_the_exact_posterior(reference, run):
    fit = summary(reference, run)
    with np.load(reference / run / 'samples.npz') as stored:
        samples = {name: stored['values'][:, i] for i, name in enumerate(stored['names'])}
    assert analytic.discrepancies(samples, fit['lnZ'], fit['lnZerr']) == {}


@pytest.mark.parametrize('reference, run', cases([run for run in RUN_IDS if '@' in run and dataset_of(run) != 'A1']))
def test_sampler_agrees_with_the_main_fit(reference, run):
    other = summary(reference, run)
    main = summary(reference, dataset_of(run))
    rows, lnz, passed = compare_references.compare(main, other, limits(run))
    outside = {name: (round(shift, 2), round(ratio, 2)) for name, _, _, shift, ratio, verdict in rows if verdict == 'OUT'}
    assert outside == {}, 'Parameters outside the limits: (shift in sigma, width ratio)'
    assert lnz is None or lnz[2] != 'OUT', 'lnZ differs by {:.2f} ({:.1f} times the larger error)'.format(*lnz[:2])
    assert passed
