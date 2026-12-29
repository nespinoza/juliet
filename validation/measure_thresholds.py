"""
The comparison thresholds from the scatter between repeat runs (step 0.5c of
docs/dev/refactoring/fable_claude_refactoring.md).

    python validation/measure_thresholds.py --reference ref-2.2.10 --add ref-eccentric

Every run of the reference is fitted three times with the same settings (its bundle and repeat-1.json, repeat-2.json).
dynesty on juliet 2.2.10 can't be seeded, so the three differ by the sampler's own noise. For each run, every repeat
is compared with the other two, both ways, as compare_references.py compares two references: the shift of each
median in units of the first fit's 68% half-width, the ratio of the widths, and the difference in lnZ in units of the
larger lnZ error. The largest of each, over parameters and pairs, is the run's measured scatter. Its limits are that
scatter times MARGIN, and never tighter than FLOOR: three repeats give only a rough idea of how large the scatter can
get.

Writes validation/THRESHOLDS.json, which compare_references.py and tests/scientific/test_samplers.py read, and
validation/THRESHOLDS.md, the measurements behind it. Nothing here is set to make a comparison pass: rerun this on a
new reference with repeats, and commit both files, when the thresholds should change.

Datasets that came after the reference get their limits from the repeats of another one, given with --add. It only
adds runs that the reference doesn't have: the limits of the others, and `default`, stay as they are.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import compare_references  # noqa: E402
import make_bundle  # noqa: E402

REPEATS = ('summary.json', 'repeat-1.json', 'repeat-2.json')
# The limits are the measured scatter times this, and at least as wide as FLOOR:
MARGIN = 1.5
FLOOR = {'shift_sigma': 0.1, 'width_ratio_low': 0.9, 'width_ratio_high': 1.1, 'lnZ_sigma': 2.}


def scatter(fits):
    """{'shift_sigma', 'width_ratio_low', 'width_ratio_high', 'lnZ_sigma', 'rows'}: the largest differences between the
    fits (summary dictionaries) of one run, over every ordered pair and parameter."""
    shifts, ratios, lnzs, rows = [0.], [1.], [0.], 0
    for a, b in itertools.permutations(fits, 2):
        compared, lnz, _ = compare_references.compare(a, b)
        rows = max(rows, len(compared))
        shifts += [row[3] for row in compared if np.isfinite(row[3])]
        ratios += [row[4] for row in compared if np.isfinite(row[4])]
        if lnz is not None:
            lnzs.append(abs(lnz[1]))
    return {'shift_sigma': max(shifts), 'width_ratio_low': min(ratios), 'width_ratio_high': max(ratios),
            'lnZ_sigma': max(lnzs), 'rows': rows}


def limits_from(measured):
    """The measured scatter widened by MARGIN (for the width ratios, MARGIN times its logarithm), at least FLOOR."""
    return {'shift_sigma': max(FLOOR['shift_sigma'], MARGIN * measured['shift_sigma']),
            'width_ratio_low': min(FLOOR['width_ratio_low'], measured['width_ratio_low'] ** MARGIN),
            'width_ratio_high': max(FLOOR['width_ratio_high'], measured['width_ratio_high'] ** MARGIN),
            'lnZ_sigma': max(FLOOR['lnZ_sigma'], MARGIN * measured['lnZ_sigma'])}


def loosest(*limits):
    """The widest of several limits: two runs agree when they differ by no more than either one's repeats do."""
    return {'shift_sigma': max(entry['shift_sigma'] for entry in limits),
            'width_ratio_low': min(entry['width_ratio_low'] for entry in limits),
            'width_ratio_high': max(entry['width_ratio_high'] for entry in limits),
            'lnZ_sigma': max(entry['lnZ_sigma'] for entry in limits)}


def measure(folder):
    """{run: measured scatter} for every run of a reference folder with all three repeats."""
    out = {}
    for run_folder in sorted(path for path in Path(folder).iterdir() if path.is_dir()):
        paths = [run_folder / name for name in REPEATS]
        if not (make_bundle.bundle_is_complete(run_folder) and all(path.exists() for path in paths)):
            continue
        out[run_folder.name] = scatter([json.loads(path.read_text()) for path in paths])
    return out


def markdown(reference, measured, thresholds, added=None):
    lines = ['# Comparison thresholds', '',
             'Measured on `{}` by `validation/measure_thresholds.py`: for each run, the largest difference between '
             'its three repeats (same settings, unseeded dynesty), over every parameter and both directions of each '
             'pair. The limit is that times {} (for the width ratios, their logarithm times it), and never tighter than {}. '
             'Within a posterior with two peaks, a peak is compared only when both fits give it at least {:.0%} of '
             'the weight.'.format(reference, MARGIN, ', '.join('{} {}'.format(k, v) for k, v in FLOOR.items()),
                                  compare_references.MIN_PEAK_WEIGHT), '',
             '| Run | Rows | Shift (σ) | Width ratio | lnZ (σ of its error) | Limit: shift | Limit: width | Limit: lnZ |',
             '|---|---|---|---|---|---|---|---|']
    for run, m in measured.items():
        limit = thresholds[run]
        lines.append('| {} | {} | {:.2f} | {:.2f}–{:.2f} | {:.1f} | {:.2f} | {:.2f}–{:.2f} | {:.1f} |'.format(
            run, m['rows'], m['shift_sigma'], m['width_ratio_low'], m['width_ratio_high'], m['lnZ_sigma'],
            limit['shift_sigma'], limit['width_ratio_low'], limit['width_ratio_high'], limit['lnZ_sigma']))
    for other, runs in (added or {}).items():
        lines += ['', '{}: measured in the same way on `{}`, because `{}` doesn\'t have {}. The repeats of `{}` have '
                  'different seeds.'.format(', '.join(runs), other, reference, 'it' if len(runs) == 1 else 'them', other)]
    lines += ['', 'A run with no limits of its own (no repeats) gets `default`, the loosest of the ones of `{}`.'.format(reference), '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--reference', required=True)
    parser.add_argument('--add', nargs='*', default=[], metavar='REFERENCE',
                        help='references with repeats of runs that --reference does not have')
    parser.add_argument('--references-dir', default=str(make_bundle.REFERENCES))
    parser.add_argument('--out', default=str(HERE))
    args = parser.parse_args()
    measured = measure(Path(args.references_dir) / args.reference)
    if not measured:
        sys.exit('No run of {} has its three repeats.'.format(args.reference))
    thresholds = {run: {key: round(value, 3) for key, value in limits_from(m).items()} for run, m in measured.items()}
    thresholds['default'] = loosest(*thresholds.values())
    added = {}
    for other in args.add:
        new = {run: m for run, m in measure(Path(args.references_dir) / other).items() if run not in measured}
        if not new:
            sys.exit('{} has no run with its three repeats that the others don\'t have.'.format(other))
        added[other] = list(new)
        measured.update(new)
        thresholds.update({run: {key: round(value, 3) for key, value in limits_from(m).items()} for run, m in new.items()})
    out = Path(args.out)
    (out / 'THRESHOLDS.json').write_text(json.dumps({'reference': args.reference, 'added': added, **thresholds},
                                                    indent=1, sort_keys=True) + '\n')
    (out / 'THRESHOLDS.md').write_text(markdown(args.reference, measured, thresholds, added))
    print((out / 'THRESHOLDS.md').read_text())


if __name__ == '__main__':
    main()
