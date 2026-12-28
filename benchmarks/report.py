"""
Tables, in Markdown, of how much faster the orbit engine is than the codes that juliet uses today. It reads the records that
"pytest tests/engine --save-timing FILE" saves. See benchmarks/README.md.

    python benchmarks/report.py benchmarks/results/engine/*.json
    python benchmarks/report.py --all FILE                  # also the nanoseconds of every code, with their scatter
    python benchmarks/report.py --version numpy FILE        # for computers where the C version couldn't be compiled
"""
import argparse
import json

NAMES = {'c': 'engine (C)', 'numpy': 'engine (NumPy)'}


def number(value):
    """Two digits, or all of them above 100."""
    return '{:.0f}'.format(value) if value >= 9.95 else '{:.1f}'.format(value) if value >= 0.995 else '{:.2f}'.format(value)


def heading(record):
    compiled = record['compiled']
    lines = ['## {}, {}'.format(record['cpu'], record['system']), '',
             'juliet {} on {}. Python {}, {}.'.format(record['commit'], record['date'], record['python'], ', '.join(
                 '{} {}'.format(*item) for item in record['packages'].items()))]
    if compiled:
        lines.append('The C version was compiled with {}, options `{}` and vector instructions {}.'.format(
            compiled['compiler'], compiled['options'], compiled['vectors']))
    return '\n'.join(lines)


def table(record, version):
    """How many times faster than today's code a version of the engine is. What is slower goes in bold."""
    results = [r for r in record['results'] if r['code'] == version]
    if not results:
        raise SystemExit('This record, from {}, has no times of the {}.'.format(record['cpu'], NAMES[version]))
    times = sorted({r['times'] for r in results})
    rows = {}
    for r in results:
        rows.setdefault((r['what'], r['today_is'], r['ecc']), {})[r['times']] = r['times_faster']
    lines = ["How many times faster than today's code the {} is, for each number of times:".format(NAMES[version]), '',
             "| What | Today's code | Eccentricity | {} |".format(' | '.join(str(n) for n in times)),
             '|---|---|---|' + '---|' * len(times)]
    for (what, today, ecc), faster in rows.items():
        cells = [('**{}**' if faster[n] < 1. else '{}').format(number(faster[n])) if n in faster else '' for n in times]
        lines.append('| {} | {} | {:g} | {} |'.format(what, today, ecc, ' | '.join(cells)))
    slower = sum(r['times_faster'] < 1. for r in results)
    lines += ['', '{} of these {} are slower than today\'s code{}.'.format(
        slower or 'None', len(results), ' (in bold)' if slower else '')]
    return '\n'.join(lines)


def everything(record):
    lines = ['| What | Eccentricity | Times | Code | ns per time | Times faster |', '|---|---|---|---|---|---|']
    for r in record['results']:
        faster = '{} ± {}'.format(number(r['times_faster']), number(r['times_faster_scatter'])) if 'times_faster' in r else ''
        lines.append('| {} | {:g} | {} | {} | {} ± {} | {} |'.format(
            r['what'], r['ecc'], r['times'], NAMES.get(r['code'], r['today_is']), number(r['ns_per_time']),
            number(r['scatter']), faster))
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('files', metavar='FILE', nargs='+')
    parser.add_argument('--version', choices=list(NAMES), default='c', help='the version of the engine (default: c)')
    parser.add_argument('--all', action='store_true', help='add a table with the times of every code')
    options = parser.parse_args()
    for file in options.files:
        with open(file) as f:
            record = json.load(f)
        print('\n\n'.join([heading(record), table(record, options.version)] + ([everything(record)] if options.all else [])))
        print()


if __name__ == '__main__':
    main()
