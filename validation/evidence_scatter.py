"""
How well the samplers measure lnZ: the error each fit gives (lnZerr) against the scatter between its three repeats, which
differ only in the seed.

    python validation/evidence_scatter.py

Writes validation/EVIDENCES.md, with every fit, and docs/developers/evidence_scatter.png, the figure of
docs/developers/validation.rst. The numbers quoted on that page come from here: update them with the references.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REFERENCES = ('ref-2.2.11', 'ref-2.2.11-samplers')
REPORT = HERE / 'EVIDENCES.md'
FIGURE = HERE.parent / 'docs' / 'developers' / 'evidence_scatter.png'
LABELS = {('R5b', 1): (8, -4), ('R4c', 0): (8, -4)}  # (run, index of the reference): offset of its label, in points


def repeats(reference, run):
    folder = HERE / 'references' / reference / run
    return [json.loads((folder / (name + '.json')).read_text()) for name in ('summary', 'repeat-1', 'repeat-2')]


def measure(reference):
    """{run: {'sampler', 'version', 'lnZ' (one per repeat), 'error' (mean lnZerr), 'scatter'}}, for the runs with lnZ."""
    found = {}
    for folder in sorted((HERE / 'references' / reference).iterdir()):
        if not folder.is_dir():
            continue
        fits = repeats(reference, folder.name)
        if fits[0]['lnZ'] is None:
            continue
        lnZ = np.array([fit['lnZ'] for fit in fits])
        sampler = fits[0]['settings']['sampler']
        package = {'dynamic_dynesty': 'dynesty'}.get(sampler, sampler)
        found[folder.name] = {'sampler': sampler, 'version': fits[0]['dependencies'][package], 'lnZ': lnZ,
                              'error': np.mean([fit['lnZerr'] for fit in fits]), 'scatter': lnZ.std(ddof=1)}
    return found


def report(measured):
    lines = ['# Scatter of lnZ between repeats', '',
             'Written by `validation/evidence_scatter.py`. Each fit was done three times, with different seeds. "Error" is '
             'the mean `lnZerr` of the three, and "scatter" their standard deviation (from three values, so it is itself '
             'uncertain by about 50%).', '',
             '| Fit | Reference | Sampler | lnZ of the repeats | Error | Scatter | Scatter / error |',
             '|---|---|---|---|---|---|---|']
    for run in measured[REFERENCES[0]]:
        for reference in REFERENCES:
            row = measured[reference][run]
            lines.append('| {} | {} | {} {} | {} | {:.2f} | {:.2f} | {:.1f} |'.format(
                run, reference, row['sampler'], row['version'], ', '.join('{:.2f}'.format(z) for z in row['lnZ']),
                row['error'], row['scatter'], row['scatter'] / row['error']))
    return '\n'.join(lines) + '\n'


def figure(measured):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ink, muted = '#0b0b0b', '#52514e'
    fig, ax = plt.subplots(figsize=(7, 5.4), facecolor='white')
    limits = (0.005, 12.)
    ax.plot(limits, limits, color=muted, lw=1.5, zorder=1)
    ax.annotate('scatter = error', (0.0125, 0.0125), rotation=45, rotation_mode='anchor', xytext=(-2, 5),
                textcoords='offset points', color=muted, fontsize=9, transform_rotates_text=True)
    groups = [('dynesty', 0, '#2a78d6', 'o'), ('dynesty', 1, '#eb6834', 's'), ('other', 0, '#1baf7a', '^')]
    for package, index, color, marker in groups:
        rows = {run: row for run, row in measured[REFERENCES[index]].items()
                if ('dynesty' in row['sampler']) == (package == 'dynesty')}
        label = ('dynesty ' + next(iter(rows.values()))['version'] if package == 'dynesty' else 'MultiNest and ultranest')
        ax.scatter([row['error'] for row in rows.values()], [row['scatter'] for row in rows.values()], s=58, color=color,
                   marker=marker, edgecolor='white', linewidth=1.2, label=label, zorder=3)
        for run, row in rows.items():
            if (run, index) in LABELS:
                ax.annotate(run, (row['error'], row['scatter']), xytext=LABELS[run, index], textcoords='offset points',
                            color=ink, fontsize=9)
    ax.set(xscale='log', yscale='log', xlim=limits, ylim=limits, aspect='equal')
    ax.set_xlabel('Error given by the sampler (lnZerr)', color=ink)
    ax.set_ylabel('Scatter of lnZ between three repeats', color=ink)
    ticks = [0.01, 0.1, 1., 10.]
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
        axis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%g'))
    ax.grid(color='#e6e5e0', lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#b5b4ac')
    ax.tick_params(colors=muted, which='both')
    ax.legend(frameon=False, loc='lower right', fontsize=9, labelcolor=ink)
    fig.savefig(FIGURE, dpi=160, bbox_inches='tight')


def main():
    measured = {reference: measure(reference) for reference in REFERENCES}
    REPORT.write_text(report(measured))
    figure(measured)
    for reference, rows in measured.items():
        for kind, keep in (('static dynesty', lambda row: row['sampler'] == 'dynesty'),
                           ('dynamic dynesty', lambda row: row['sampler'] == 'dynamic_dynesty'),
                           ('others', lambda row: 'dynesty' not in row['sampler'])):
            chosen = [row for row in rows.values() if keep(row)]
            ratio = np.array([row['scatter'] / row['error'] for row in chosen])
            print('{} {}: {} fits, median error {:.2f}, median scatter {:.2f}, ratio {:.1f} (largest {:.1f}), {} above 2'.format(
                reference, kind, len(chosen), np.median([row['error'] for row in chosen]),
                np.median([row['scatter'] for row in chosen]), np.median(ratio), ratio.max(), (ratio > 2).sum()))


if __name__ == '__main__':
    main()
