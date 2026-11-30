"""
The sampler settings of every reference fit (step 0.5 of docs/dev/refactoring/fable_claude_refactoring.md).

One table, so that every reference (ref-2.2.10, ref-2.2.11, the 3.0 pre-releases) runs each dataset the same way.
Changing a row after a reference has been stored makes the later references incomparable with it: add a row instead.

- sampler: always given, because juliet's default depends on whether pymultinest is installed.
- n_live_points: 1000 for the paper's systems, which have the most parameters; juliet's default (500) for the
  documentation's fits, which use it; 500 for the synthetic datasets.
- nthreads: passed to juliet.fit. None runs one process per fit; run_reference.py --jobs runs fits side by side.
- seed: seeds numpy, and dynesty's generator where juliet forwards it (run_reference.py records whether it did).
  Repeat k of a fit uses seed + 1000 * k.
"""

DATASET_IDS = ['R1', 'R2', 'R3', 'R4a', 'R4b', 'R4c', 'R4d', 'R5', 'R6a', 'R6b', 'R6c', 'R7', 'R8a', 'R8b', 'R9a', 'R9b',
               'R9c', 'S1a', 'S1b', 'S2', 'S3', 'S4', 'S5', 'S6']

SETTINGS = {name: {'sampler': 'dynesty', 'n_live_points': 500, 'nthreads': None, 'seed': 100 + index}
            for index, name in enumerate(DATASET_IDS)}
for name in ('R1', 'R2'):
    SETTINGS[name]['n_live_points'] = 1000

# --quick: to test the harness itself, not to produce a reference.
QUICK = {'n_live_points': 50}

REPEAT_SEED_STEP = 1000


def settings(name, quick=False, repeat=0):
    """The settings of one run of a dataset."""
    out = dict(SETTINGS[name])
    if quick:
        out.update(QUICK)
    out['seed'] += REPEAT_SEED_STEP * repeat
    return out
