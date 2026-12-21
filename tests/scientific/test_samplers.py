"""
The reference fits with each sampler (validation/settings.py): what a sampler does, apart from juliet's models.

- A1 has a posterior and evidence known exactly (validation/analytic.py). Every sampler's fit of it must match them,
  and a miss fails, always: this is a golden check of juliet. Which of two samplers is right on real data is not
  juliet's to decide, but a sampler that misses a known answer most likely got something wrong from juliet (its prior
  transform, its likelihood, or the way juliet reads its results), so it is investigated, not recorded (decided by the
  maintainer, step 0.5c).
- R3, R4b, R5 and S2 are also fitted with dynamic dynesty, and R3 and S2 with MultiNest (SAMPLER_DATASETS in
  validation/settings.py; UltraNest fits only A1, because it takes days on the others). Each of those fits is compared
  with the main (static dynesty) fit of the same dataset in the same reference, and a difference is a warning, with the
  samplers' versions, not a failure.

Why a warning: juliet hands every sampler the same likelihood, fit.loglike (dynesty, dynamic dynesty, MultiNest and
UltraNest directly; emcee and zeus through logprob = logprior + loglike), and the nested samplers the same prior
transform. tests/contract/test_fit_likelihood.py checks this (test_every_sampler_gets_the_same_likelihood,
test_prior_transform_maps_the_unit_cube_through_each_prior). So two samplers that disagree on the same data and priors
disagree because of how they sample, which is for the samplers to explain, not juliet: juliet is not a tester of
samplers. The difference is recorded in the reference, and compare_references.py warns when a later reference moves
away from it (decided by the maintainer, step 0.5c). Known so far, in ref-2.2.10 (dynesty 2.1.5, pymultinest 2.12):
dynamic dynesty puts R5's CORALIE14 jitter, an upper limit, higher than static dynesty does; MultiNest's lnZ of S2 is
2.2 above static dynesty's.

No fitting: these read the bundles, and skip a run whose bundle isn't there (a reference made without pymultinest has
no MultiNest runs).
"""
import warnings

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


SAMPLER_PACKAGES = ('dynesty', 'pymultinest', 'multinest', 'ultranest', 'emcee', 'zeus-mcmc')


def sampler_versions(fit):
    dependencies = fit.get('dependencies', {})
    return ', '.join('{} {}'.format(name, dependencies[name]) for name in SAMPLER_PACKAGES if dependencies.get(name))


def differences(main, other, limits):
    """What differs between two fits of a dataset by more than the limits, in words (empty if nothing does)."""
    rows, lnz, _ = compare_references.compare(main, other, limits)
    out = ['{} shifted {:.2f} sigma, width ratio {:.2f}'.format(name, shift, ratio)
           for name, _, _, shift, ratio, verdict in rows if verdict == 'OUT']
    if lnz is not None and lnz[2] == 'OUT':
        out.append('lnZ differs by {:.2f} ({:.1f} times the larger error)'.format(*lnz[:2]))
    return out


@pytest.mark.parametrize('reference, run', cases([run for run in RUN_IDS if '@' in run and dataset_of(run) != 'A1']))
def test_sampler_differences_are_reported(reference, run):
    other = summary(reference, run)
    main = summary(reference, dataset_of(run))
    found = differences(main, other, limits(run))
    if found:
        warnings.warn('{} {} against the main fit ({}): {}. A sampler difference, recorded, not a failure.'.format(
            reference.name, run, sampler_versions(other), '; '.join(found)))
