"""
Compares two references dataset by dataset (section 5.3 of docs/dev/refactoring/fable_claude_refactoring.md).

    python validation/compare_references.py ref-2.2.10 ref-2.2.11

For every run bundled in both (a dataset fitted one way: R3, R3@multinest...), and every free parameter: the shift of
the median in units of A's 68% half-width, the ratio of the widths (B over A), and the difference in lnZ in units of
the larger lnZ error. Each is checked against validation/THRESHOLDS.json when that file exists (step 0.5c sets the
thresholds from the scatter between repeat runs; until then the table has no verdicts). Writes
validation/reports/A_vs_B/README.md, a table per run, and per run an overlay of the two posteriors and, for a full
bundle, of the two median models.

For a dataset whose posterior has two peaks (catalog.MODES: TOI-141 c's period and its alias), the parameters are
compared within each peak that both fits give at least MIN_PEAK_WEIGHT of their samples, as '<parameter> [<peak>]'.
How the samples split between the peaks changes from fit to fit, so the weights are reported and not judged. (The
samples are drawn with the weights, so a peak with a fraction of a per cent of the weight repeats a few points many
times, and its widths say nothing.)

The report starts with the packages whose versions differ between A and B, and the samplers' versions in each. A
dataset that moved with every sampler points at juliet or a modelling package; one that moved with one sampler only
points at that sampler. So a run with another sampler (R3@multinest) that moved is reported as a warning, and only the
main fits fail the comparison: every sampler gets the same likelihood from juliet (tests/scientific/test_samplers.py
says why), so how they sample is the samplers' to explain. When the only packages that differ between A and B are
samplers (the same juliet, refitted with upgraded samplers: ref-2.2.11 against ref-2.2.11-samplers), every run that
moved is a warning.

A run of a dataset whose results a fix changed on purpose (settings.CHANGED_BY_FIXES), when A predates the fix and B
has it, is expected to move: it is listed apart, with the fix, and is not a failure.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import make_bundle  # noqa: E402
import settings  # noqa: E402
from catalog import NOT_COMPARED  # noqa: E402

THRESHOLDS = HERE / 'THRESHOLDS.json'
SAMPLERS = ('dynesty', 'pymultinest', 'multinest', 'ultranest', 'emcee', 'zeus-mcmc')
MIN_PEAK_WEIGHT = 0.1


def load_thresholds(path=THRESHOLDS):
    """{'default': {...}, '<dataset>': {...}} with shift_sigma, width_ratio_low, width_ratio_high and lnZ_sigma."""
    return json.loads(Path(path).read_text()) if Path(path).exists() else None


def thresholds_for(thresholds, dataset):
    if thresholds is None:
        return None
    return dict(thresholds.get('default', {}), **thresholds.get(dataset, {}))


def half_width(row):
    return 0.5 * (row['upper'] + row['lower'])


def parameter_pairs(a, b):
    """[(row name, row of A, row of B)]: per peak when both summaries have the same peaks (each peak both give at least
    MIN_PEAK_WEIGHT), else the whole posterior. The parameters of catalog.NOT_COMPARED are left out."""
    skip = NOT_COMPARED.get(a.get('dataset'), {})
    if a.get('modes') and b.get('modes') and set(a['modes']) == set(b['modes']):
        pairs = []
        for mode in sorted(a['modes']):
            mode_a, mode_b = a['modes'][mode], b['modes'][mode]
            rows_a, rows_b = mode_a['parameters'], mode_b['parameters']
            if rows_a and rows_b and min(mode_a['weight'], mode_b['weight']) >= MIN_PEAK_WEIGHT:
                pairs += [('{} [{}]'.format(name, mode), row, rows_b.get(name)) for name, row in sorted(rows_a.items())
                          if name not in skip]
        return pairs
    return [(name, row, b['parameters'].get(name)) for name, row in sorted(a['parameters'].items()) if name not in skip]


def mode_weights(a, b):
    """[(peak, weight in A, weight in B)] when both summaries have peaks."""
    if not (a.get('modes') and b.get('modes')):
        return []
    return [(mode, a['modes'][mode]['weight'], b['modes'].get(mode, {}).get('weight')) for mode in sorted(a['modes'])]


def compare(a, b, limits=None):
    """Rows comparing two summary.json dictionaries, and whether every row is within the limits."""
    rows, passed = [], True
    for name, row_a, row_b in parameter_pairs(a, b):
        if row_b is None or not row_a.get('free', True):
            continue
        width = half_width(row_a)
        shift = abs(row_b['median'] - row_a['median']) / width if width > 0 else float('inf')
        ratio = half_width(row_b) / width if width > 0 else float('inf')
        verdict = ''
        if limits:
            ok = shift <= limits['shift_sigma'] and limits['width_ratio_low'] <= ratio <= limits['width_ratio_high']
            verdict = 'ok' if ok else 'OUT'
            passed &= ok
        rows.append((name, row_a['median'], row_b['median'], shift, ratio, verdict))
    if a.get('lnZ') is None or b.get('lnZ') is None:
        # An MCMC sampler has no evidence:
        return rows, None, passed
    lnz_error = max(a['lnZerr'], b['lnZerr'], 1e-12)
    lnz = (b['lnZ'] - a['lnZ']) / lnz_error
    lnz_verdict = ''
    if limits:
        lnz_ok = abs(lnz) <= limits['lnZ_sigma']
        lnz_verdict = 'ok' if lnz_ok else 'OUT'
        passed &= lnz_ok
    return rows, (b['lnZ'] - a['lnZ'], lnz, lnz_verdict), passed


def markdown(dataset, description, rows, lnz, limits, weights=()):
    lines = ['## {}: {}'.format(dataset, description), '']
    if limits is None:
        lines += ['No thresholds yet (validation/THRESHOLDS.json, step 0.5c).', '']
    for name, reason in sorted(NOT_COMPARED.get(dataset.split('@')[0], {}).items()):
        lines += ['`{}` is not compared: {}.'.format(name, reason), '']
    if weights:
        lines += ['Samples in each peak (reported, not judged): ' + '; '.join(
            '{} {:.0%} in A, {} in B'.format(mode, weight_a, 'none' if weight_b is None else '{:.0%}'.format(weight_b))
            for mode, weight_a, weight_b in weights), '']
    lines += ['| Parameter | Median A | Median B | Shift (σ of A) | Width B/A | |', '|---|---|---|---|---|---|']
    for name, median_a, median_b, shift, ratio, verdict in rows:
        lines.append('| `{}` | {:.10g} | {:.10g} | {:.2f} | {:.2f} | {} |'.format(name, median_a, median_b, shift, ratio,
                                                                           verdict))
    if lnz is None:
        lines += ['', 'No evidence: an MCMC sampler.', '']
    else:
        lines += ['', 'ΔlnZ (B − A) = {:.2f}, {:.2f} times the larger lnZ error. {}'.format(*lnz), '']
    return lines


def versions(reference_folder):
    """{package: version} of the environment a reference was made in, from its reference.json."""
    path = Path(reference_folder) / 'reference.json'
    if not path.exists():
        return {}
    environment = json.loads(path.read_text()).get('environment', {})
    out = dict(environment.get('dependencies', {}))
    out['juliet'] = '{} ({})'.format(environment.get('juliet', {}).get('version'),
                                     environment.get('juliet', {}).get('commit'))
    out['python'] = environment.get('python')
    return out


def juliet_version(reference_folder):
    """The juliet version a reference was made with (its reference.json), or None."""
    path = Path(reference_folder) / 'reference.json'
    return json.loads(path.read_text()).get('juliet_version') if path.exists() else None


def only_samplers_differ(folder_a, folder_b):
    """True when A and B were made with the same juliet and packages, apart from the samplers."""
    a, b = versions(folder_a), versions(folder_b)
    changed = {name for name in set(a) | set(b) if a.get(name) != b.get(name)}
    return bool(changed) and changed <= set(SAMPLERS)


def version_lines(folder_a, folder_b):
    a, b = versions(folder_a), versions(folder_b)
    changed = [(name, a.get(name), b.get(name)) for name in sorted(set(a) | set(b)) if a.get(name) != b.get(name)]
    lines = ['Samplers: ' + '; '.join('{} {} in A, {} in B'.format(name, a.get(name), b.get(name)) for name in SAMPLERS
                                      if a.get(name) or b.get(name)), '']
    if not changed:
        return lines + ['Same package versions in both.', '']
    lines += ['| Package | A | B |', '|---|---|---|']
    lines += ['| {} | {} | {} |'.format(*row) for row in changed]
    return lines + ['']


def overlay_plots(folder, dataset, bundle_a, bundle_b, label_a, label_b):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with np.load(bundle_a / 'samples.npz') as a, np.load(bundle_b / 'samples.npz') as b:
        names_b = list(b['names'])
        names = [name for name, free in zip(a['names'], a['free']) if free and name in names_b]
        if names:
            columns = min(4, len(names))
            rows = int(np.ceil(len(names) / columns))
            figure, axes = plt.subplots(rows, columns, figsize=(3 * columns, 2.2 * rows), squeeze=False)
            for axis, name in zip(axes.flat, names):
                values_a = a['values'][:, list(a['names']).index(name)]
                values_b = b['values'][:, names_b.index(name)]
                bins = np.histogram_bin_edges(np.concatenate([values_a, values_b]), bins=30)
                axis.hist(values_a, bins=bins, histtype='step', density=True, label=label_a)
                axis.hist(values_b, bins=bins, histtype='step', density=True, label=label_b)
                axis.set_title(name, fontsize=8)
                axis.set_yticks([])
                axis.tick_params(labelsize=6)
            for axis in list(axes.flat)[len(names):]:
                axis.axis('off')
            axes.flat[0].legend(fontsize=6)
            figure.tight_layout()
            figure.savefig(folder / '{}_posteriors.png'.format(dataset), dpi=100)
            plt.close(figure)
    if not ((bundle_a / 'model.npz').exists() and (bundle_b / 'model.npz').exists()):
        return
    with np.load(bundle_a / 'model.npz') as a, np.load(bundle_b / 'model.npz') as b:
        keys = [key[:-len('median')] for key in a.files if key.endswith('/median') and '/grid/' not in key
                and key in b.files]
        if keys:
            figure, axes = plt.subplots(len(keys), 1, figsize=(9, 2.5 * len(keys)), squeeze=False)
            for axis, key in zip(axes[:, 0], keys):
                order = np.argsort(a[key + 't'])
                axis.plot(a[key + 't'][order], (b[key + 'median'] - a[key + 'median'])[order], lw=0.6)
                axis.set_ylabel('B − A', fontsize=7)
                axis.set_title(key.rstrip('/'), fontsize=8)
            figure.tight_layout()
            figure.savefig(folder / '{}_models.png'.format(dataset), dpi=100)
            plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('a', help='The reference compared against, for example ref-2.2.10.')
    parser.add_argument('b')
    parser.add_argument('--references-dir', default=str(make_bundle.REFERENCES))
    parser.add_argument('--out', default=str(HERE / 'reports'))
    parser.add_argument('--thresholds', default=str(THRESHOLDS))
    parser.add_argument('--no-plots', action='store_true')
    args = parser.parse_args()

    references = Path(args.references_dir)
    folder = Path(args.out) / '{}_vs_{}'.format(args.a, args.b)
    folder.mkdir(parents=True, exist_ok=True)
    thresholds = load_thresholds(args.thresholds)
    lines = ['# {} (A) against {} (B)'.format(args.a, args.b), '']
    lines += version_lines(references / args.a, references / args.b)
    failed, moved, fixed, missing = [], [], [], []
    samplers_only = only_samplers_differ(references / args.a, references / args.b)
    version_a, version_b = juliet_version(references / args.a), juliet_version(references / args.b)
    if samplers_only:
        lines += ['Only the samplers differ: every run that moved is reported as a warning.', '']
    for dataset_folder in sorted((references / args.a).iterdir()):
        dataset = dataset_folder.name
        bundle_b = references / args.b / dataset
        if not dataset_folder.is_dir():
            continue
        if not (make_bundle.bundle_is_complete(dataset_folder) and make_bundle.bundle_is_complete(bundle_b)):
            missing.append(dataset)
            continue
        a = json.loads((dataset_folder / 'summary.json').read_text())
        b = json.loads((bundle_b / 'summary.json').read_text())
        limits = thresholds_for(thresholds, dataset)
        rows, lnz, passed = compare(a, b, limits)
        description = a.get('description', '')
        if a.get('settings', {}).get('sampler'):
            description += ' [{}]'.format(a['settings']['sampler'])
        lines += markdown(dataset, description, rows, lnz, limits, mode_weights(a, b))
        why = (settings.changed_by_fix(settings.dataset_of(dataset), version_a, version_b)
               if version_a and version_b else None)
        if why:
            lines += ['Expected to change: ' + why, '']
        if not passed:
            if why:
                fixed.append(dataset)
            else:
                (moved if samplers_only or '@' in dataset else failed).append(dataset)
        if not args.no_plots:
            overlay_plots(folder, dataset, dataset_folder, bundle_b, args.a, args.b)
    if missing:
        lines += ['Not in both references: ' + ', '.join(missing), '']
    if thresholds is not None:
        lines += ['Outside the thresholds: ' + (', '.join(failed) if failed else 'none'), '']
        lines += ['Runs that moved with the samplers (warnings, not failures): ' +
                  (', '.join(moved) if moved else 'none'), '']
        lines += ['Runs that moved because of a fix that changes their results (expected): ' +
                  (', '.join(fixed) if fixed else 'none'), '']
    (folder / 'README.md').write_text('\n'.join(lines))
    print('\n'.join(lines))
    print('Written to', folder)
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
