"""
Why a stored posterior sample gets another log-likelihood now than when the reference was made (step 0.5c: one of
S2's 200 replay samples is 0.66 higher now, on every platform).

    python validation/diagnose_replay.py --reference ref-2.2.10 --dataset S2 --scratch ~/juliet-scratch

Needs the fit's scratch folder (its posteriors.pkl). No sampler runs. After the sampler, juliet computes the stored
log-likelihood of every posterior sample in one loop, in order (fit.py, right after sampling), so the evaluation
before each one was its neighbour in the full posterior, which the bundle doesn't keep. This script:

1. Recomputes every posterior sample's log-likelihood in a fresh fit object, in the stored order, and lists the ones
   that differ from what juliet stored.
2. For each, recomputes it alone (after a central sample), and right after its stored predecessor, to see whether the
   value depends on what was evaluated before.
3. Checks that the sample's row in juliet's array of samples ('unnamed', which the loop evaluated) equals its named
   parameters (which the bundle stores).

Prints a report to paste back, and writes it to <scratch>/<reference>/<dataset>/diagnose_replay.json.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'tests'))

import make_bundle  # noqa: E402
from scientific import test_replay  # noqa: E402

TOLERANCE = 1e-6


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--reference', required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--scratch', required=True)
    parser.add_argument('--repeat', type=int, default=0)
    parser.add_argument('--references-dir', default=str(make_bundle.REFERENCES))
    args = parser.parse_args()

    folder = make_bundle.scratch_folder(args.scratch, args.reference, args.dataset, args.repeat)
    found = sorted(folder.glob('*posteriors.pkl'))
    if not found:
        sys.exit('No posteriors.pkl in {}'.format(folder))
    with open(found[0], 'rb') as f:
        posterior = pickle.load(f)['posterior_samples']
    unnamed, stored = np.asarray(posterior['unnamed'], dtype=float), np.asarray(posterior['loglike'], dtype=float)
    names = [name for name in posterior if name not in ('unnamed', 'loglike')]
    named = np.column_stack([np.asarray(posterior[name], dtype=float) for name in names])
    print('{}: {} posterior samples, {} parameters'.format(found[0], len(stored), unnamed.shape[1]), flush=True)

    out_folder = str(folder.parent / 'diagnose_replay_fit') + '/'
    results = test_replay.fit_from_samples(args.dataset, names, named, out_folder)
    columns = [names.index(name) for name in results.paramnames]
    same_rows = bool(np.array_equal(unnamed, named[:, columns]))
    print("juliet's array of samples equals the named parameters, row by row:", same_rows, flush=True)

    now = np.empty(len(stored))
    for i in range(len(stored)):
        now[i] = results.loglike(unnamed[i])
    differ = np.flatnonzero(np.abs(now - stored) > TOLERANCE * np.maximum(1., np.abs(stored)))
    print('Recomputed in the stored order: {} of {} differ from the stored values'.format(len(differ), len(stored)))

    central = unnamed[int(np.argmax(stored))]
    report = {'file': str(found[0]), 'nsamples': len(stored), 'same_rows': same_rows, 'differ': []}
    for i in differ[:50]:
        results.loglike(central)
        alone = results.loglike(unnamed[i])
        after_predecessor = None
        if i > 0:
            results.loglike(unnamed[i - 1])
            after_predecessor = results.loglike(unnamed[i])
        entry = {'index': int(i), 'stored': float(stored[i]), 'in_order': float(now[i]), 'alone': float(alone),
                 'after_predecessor': None if after_predecessor is None else float(after_predecessor),
                 'parameters': {name: float(value) for name, value in zip(results.paramnames, unnamed[i])},
                 'predecessor': None if i == 0 else {name: float(value) for name, value in
                                                     zip(results.paramnames, unnamed[i - 1])},
                 'duplicates': int(np.sum(np.all(unnamed == unnamed[i], axis=1))),
                 'stored_of_duplicates': sorted({float(value) for value in stored[np.all(unnamed == unnamed[i],
                                                                                         axis=1)]})}
        report['differ'].append(entry)
        print('  sample {}: stored {:.6f}, now in order {:.6f}, alone {:.6f}, after its predecessor {}; {} copies '
              'in the posterior, stored values of the copies {}'.format(
                  i, stored[i], now[i], alone, 'n/a' if after_predecessor is None else '{:.6f}'.format(
                      after_predecessor), entry['duplicates'], entry['stored_of_duplicates']))
    path = folder.parent / 'diagnose_replay.json'
    path.write_text(json.dumps(report, indent=1))
    print('Written to', path)


if __name__ == '__main__':
    main()
