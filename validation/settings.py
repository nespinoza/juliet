"""
The sampler settings of every reference fit (step 0.5 of docs/dev/refactoring/fable_claude_refactoring.md).

One table, so that every reference (ref-2.2.10, ref-2.2.11, the 3.0 pre-releases) runs each dataset the same way.
Changing a row after a reference has been stored makes the later references incomparable with it: add a row instead.

A run is a dataset fitted one way. Its ID is the dataset's (R1, ..., A1) for the main fit, with dynesty, and
<dataset>@<sampler> for the same dataset with another sampler. The sampler runs separate what a sampler does from what
juliet's model does: if a posterior moves between two references, the runs of the same dataset with the other samplers
say whether it moved with every sampler (juliet) or with one (that sampler, or how juliet drives it). A1, whose
posterior is known exactly (validation/analytic.py), is fitted with every sampler.

- sampler: always given, because juliet's default depends on whether pymultinest is installed.
- n_live_points: 1000 for the paper's systems, which have the most parameters; juliet's default (500) for the
  documentation's fits, which use it; 500 for the synthetic datasets; 2000 for the datasets whose posterior has
  several modes (MULTIMODAL) and for Gaia-4 (R11a, R11b). A sampler run takes the live points of its dataset.
- sampler_kwargs: other keywords for juliet.fit (emcee's walkers and steps).
- nthreads: passed to juliet.fit. None runs one process per fit; run_reference.py --jobs runs fits side by side.
- seed: seeds numpy, dynesty's generator where juliet forwards it, and MultiNest (run_reference.py records which).
  Repeat k of a fit uses seed + 1000 * k.
- bundle: 'full', or 'light' (summary, samples and juliet's posteriors.dat and priors.dat; no models or plots) for the
  sampler runs, which are compared by their posteriors only and would otherwise not fit in a reference's budget.
"""
import re


DATASET_IDS = ['R1', 'R2', 'R3', 'R4a', 'R4b', 'R4c', 'R4d', 'R5', 'R6a', 'R6b', 'R6c', 'R7', 'R8a', 'R8b', 'R9a', 'R9b',
               'R9c', 'S1a', 'S1b', 'S2', 'S3', 'S4', 'S5', 'S6', 'A1', 'R5b', 'R6d', 'R6e', 'R11a', 'R11b']

# The main fits use dynesty's static sampler, juliet's default when pymultinest isn't installed:
MAIN_SAMPLER = 'dynesty'
# The other samplers, and the datasets each one fits. Dynamic dynesty fits a transit, RVs with two planets, both
# together, and a phase curve with an eclipse, so that every kind of likelihood is sampled. MultiNest leaves out R4b
# and R5: on R5 its importance sampling (on by default in juliet) wrote 2 GB at 50 live points. UltraNest fits A1 only,
# whose exact posterior checks how juliet drives it in seconds: in ref-2.2.10 it took 14 to 17 hours on S2 and about
# 45 on R3 per repeat. emcee fits A1 only, because the others have too many parameters for a short MCMC run to be
# comparable. A1 is fitted with every sampler.
SAMPLER_DATASETS = {
    'dynamic_dynesty': ['R3', 'R4b', 'R5', 'S2', 'A1'],
    'ultranest': ['A1'],
    'multinest': ['R3', 'S2', 'A1'],
    'emcee': ['A1'],
}
EMCEE = {'nwalkers': 32, 'nsteps': 3000, 'nburnin': 2000}

SAMPLER_RUN_IDS = ['{}@{}'.format(name, sampler) for sampler, names in SAMPLER_DATASETS.items() for name in names]
RUN_IDS = DATASET_IDS + SAMPLER_RUN_IDS

SETTINGS = {name: {'sampler': MAIN_SAMPLER, 'n_live_points': 500, 'sampler_kwargs': {}, 'nthreads': None,
                   'seed': 100 + index, 'bundle': 'full'}
            for index, name in enumerate(DATASET_IDS)}
for name in ('R1', 'R2'):
    SETTINGS[name]['n_live_points'] = 1000
# With 500 or 1000 live points, these landed in different posterior modes from one repeat to the next in ref-2.2.10
# (by 4 to 2500 sigma; on R3, R5 and R6b a grazing solution instead of the planet). Set before ref-2.2.10 was merged:
MULTIMODAL = ['R2', 'R3', 'R4b', 'R4c', 'R5', 'R6b', 'R8a', 'R8b', 'S6', 'R5b', 'R6e']
for name in MULTIMODAL:
    SETTINGS[name]['n_live_points'] = 2000
# R11a and R11b are of Gaia-4. With 500 live points, some fits of the tutorial with RVs and a prior on P from 400 to 800 days
# landed in another period (it uses a narrower one for that reason), so these have 2000 from the beginning. Their seeds are given
# because dev-orbits has two datasets more (R10 and S7, with 128 and 129):
for name, seed in (('R11a', 130), ('R11b', 131)):
    SETTINGS[name].update(n_live_points=2000, seed=seed)
# Fixed per run, as ref-2.2.10 used them, so that a run keeps its seed when others are added or dropped (205 and 206
# were R3@ultranest and S2@ultranest). A new run takes the next free number.
SAMPLER_SEEDS = {'R3@dynamic_dynesty': 200, 'R4b@dynamic_dynesty': 201, 'R5@dynamic_dynesty': 202,
                 'S2@dynamic_dynesty': 203, 'A1@dynamic_dynesty': 204, 'A1@ultranest': 207, 'R3@multinest': 208,
                 'S2@multinest': 209, 'A1@multinest': 210, 'A1@emcee': 211}
for run in SAMPLER_RUN_IDS:
    dataset, sampler = run.split('@')
    SETTINGS[run] = dict(SETTINGS[dataset], sampler=sampler, seed=SAMPLER_SEEDS[run], bundle='light',
                         sampler_kwargs=dict(EMCEE) if sampler == 'emcee' else {})

# --quick: to test the harness itself, not to produce a reference.
QUICK = {'n_live_points': 50}
QUICK_EMCEE = {'nwalkers': 16, 'nsteps': 300, 'nburnin': 200}

REPEAT_SEED_STEP = 1000


def dataset_of(run):
    """The dataset a run fits: R3 for R3@multinest."""
    return run.split('@')[0]


def settings(run, quick=False, repeat=0):
    """The settings of one run of a dataset."""
    out = dict(SETTINGS[run], sampler_kwargs=dict(SETTINGS[run]['sampler_kwargs']))
    if quick:
        out.update(QUICK)
        if out['sampler'] == 'emcee':
            out['sampler_kwargs'].update(QUICK_EMCEE)
    out['seed'] += REPEAT_SEED_STEP * repeat
    return out


# Fixes that change the results of a dataset's fits: dataset: (juliet version of the fix, why). A reference made with an
# earlier juliet was fitted with the bug, so its fits of the dataset are expected to change: the replay and synthetic
# tests expect it (tests/scientific/bundles.py), and compare_references.py reports such runs apart, not as failures.
TTV_FIX = "issue #135: with TTVs, juliet's model for every planet used the last planet's shifted times " \
          "(tests/unit/test_multiplanet_ttvs.py)"
CHANGED_BY_FIXES = {'S1a': ('2.2.11', TTV_FIX), 'S1b': ('2.2.11', TTV_FIX)}


def version_tuple(text):
    """'2.2.11', '2.2.11.dev0' or '2.2.11+abc' as (2, 2, 11)."""
    return tuple(int(part) for part in re.match(r'(\d+)\.(\d+)\.(\d+)', str(text)).groups())


def changed_by_fix(dataset, version_a, version_b=None):
    """Why a fit of the dataset made with juliet version_a (a str) is expected to differ from one made with version_b
    (default: any version with every fix), or None."""
    if dataset not in CHANGED_BY_FIXES:
        return None
    fixed_in, why = CHANGED_BY_FIXES[dataset]
    if version_tuple(version_a) < version_tuple(fixed_in) and (version_b is None or
                                                               version_tuple(version_b) >= version_tuple(fixed_in)):
        return 'fitted with juliet {} before a fix of {}: {}'.format(version_a, fixed_in, why)
    return None

