"""
How long juliet's log-likelihood takes, and whether a change made it slower (step 0.6 of
docs/dev/refactoring/fable_claude_refactoring.md). See benchmarks/README.md.

    python benchmarks/likelihood.py                         # time this checkout
    python benchmarks/likelihood.py --against v.2.2.11      # compare it with a tag, branch or commit

It times fit.loglike, the function samplers call, at the 200 posterior samples stored for each dataset in
validation/references/ref-2.2.11, so that the data and the parameters are those of real fits. No sampler runs.

With --against, both versions run on this computer in turns, a few seconds apart, so that whatever else the computer is
doing affects both. They are started again several times, because the time of the same code changes by a few per cent
from one process to another.
"""
import argparse
import contextlib
import gc
import io
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / 'validation' / 'references' / 'ref-2.2.11'
SUPERSAMPLING = {'lc_instrument_supersamp': ['TESS'], 'lc_n_supersamp': [5], 'lc_exptime_supersamp': [0.0201389]}

# name: (what it is, dataset in validation/catalog.py, arguments of juliet.load to add)
CONFIGURATIONS = {
    'transit-small': ('Transit and a linear regressor, 300 points', 'R9a', {}),
    'transit': ('Transit, 18122 points', 'R3', {}),
    'supersampling': ('The same transit, supersampled 5 times', 'R3', SUPERSAMPLING),
    'phase-curve': ('Transit, eclipse and phase curve, 1008 points', 'S2', {}),
    'three-instruments': ('Transit with three instruments, 18435 points', 'R6b', {}),
    'rv-gp': ('RVs of two planets with a celerite GP, 238 points', 'R8a', {}),
    'joint': ('K2-32: three planets, photometry with a GP, and RVs, 3744 points', 'R2', {}),
    'ttvs': ('TTVs of two planets, 720 points', 'S1a', {}),
    'light-travel': ('Transit and eclipse with light_travel_delay, 1008 points', 'S3', {}),
}
PACKAGES = ('numpy', 'scipy', 'batman-package', 'catwoman', 'radvel', 'celerite', 'george', 'astropy')
# One thread, so that the CPU time measured is the time a call takes:
THREADS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')
# Two versions give the same log-likelihood within this (as tests/golden/tolerances.py):
SAME_ABS, SAME_REL = 1e-8, 1e-10


# ---------------------------------------------------------------- The worker: one process with one version of juliet
def prepare(name, folder):
    """(function to time, vectors to give it) for a configuration."""
    import pickle

    import numpy as np

    import juliet
    from catalog import arguments

    _, dataset, more = CONFIGURATIONS[name]
    load_kwargs, fit_kwargs = arguments(dataset)
    with np.load(SAMPLES / dataset / 'replay.npz') as stored:
        names, values = list(stored['names']), stored['values']
    # fit reads this file as its results, instead of sampling:
    posterior = dict(zip(names, values.T), unnamed=values, loglike=np.zeros(len(values)))
    os.makedirs(folder)
    with open(folder + '_dynesty_NS_posteriors.pkl', 'wb') as f:
        pickle.dump({'posterior_samples': posterior, 'lnZ': 0., 'lnZerr': 0., 'pl': 0., 'pu': 1., 'ta': 2458460.}, f)
    data = juliet.load(out_folder=folder, **load_kwargs, **more)
    fit = data.fit(sampler='dynesty', **fit_kwargs)
    if not hasattr(fit, 'current_values'):
        # juliet < 2.2.11 reads the fixed parameters from posteriors, which fit has just replaced:
        fit.posteriors = {key: prior['hyperparameters'] for key, prior in data.priors.items()
                          if prior['distribution'] == 'fixed'}
    return fit.loglike, values[:, [names.index(key) for key in fit.paramnames]]


def worker(source, names):
    """Reads the name of a configuration from stdin, and writes the time of a call and the log-likelihoods, until
    stdin closes."""
    sys.path[:0] = [source, str(ROOT / 'validation')]
    answers = sys.stdout
    warnings.simplefilter('ignore')
    with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
        import juliet
        assert Path(juliet.__file__).resolve().parents[1] == Path(source).resolve(), juliet.__file__
        prepared = {name: prepare(name, os.path.join(folder, name) + '/') for name in names}
        for function, vectors in prepared.values():  # what is only done once
            function(vectors[0])
        print(json.dumps(juliet.__version__), file=answers, flush=True)
        for line in sys.stdin:
            function, vectors = prepared[line.strip()]
            gc.collect()
            gc.disable()
            start = time.process_time()
            loglikes = [function(vector) for vector in vectors]
            seconds = time.process_time() - start
            gc.enable()
            print(json.dumps([seconds / len(vectors), [float(value) for value in loglikes]]), file=answers, flush=True)


class Worker:
    def __init__(self, source, names):
        environment = dict(os.environ, MPLBACKEND='Agg', **{name: '1' for name in THREADS})
        self.process = subprocess.Popen([sys.executable, __file__, '--worker', str(source), '--only', ','.join(names)],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=environment)
        self.version = self.answer()

    def answer(self):
        line = self.process.stdout.readline()
        if not line:
            raise SystemExit('A worker stopped: see its error above.')
        return json.loads(line)

    def time(self, name):
        print(name, file=self.process.stdin, flush=True)
        return self.answer()

    def close(self):
        self.process.stdin.close()
        self.process.wait()


# ---------------------------------------------------------------- The measurement
def measure(sources, names, processes, rounds):
    """{name: [times of a call for each source]}, with one time per round; {name: how many log-likelihoods differ between
    the sources}; and the versions of juliet."""
    times = {name: [[] for _ in sources] for name in names}
    different = {name: 0 for name in names}
    for _ in range(processes):
        workers = [Worker(source, names) for source in sources]
        for i in range(rounds):
            for name in names:
                order = range(len(workers)) if i % 2 == 0 else reversed(range(len(workers)))
                loglikes = {}
                for j in order:
                    seconds, loglikes[j] = workers[j].time(name)
                    times[name][j].append(seconds)
                pairs = zip(loglikes[0], loglikes[len(sources) - 1])
                different[name] = max(different[name], sum(
                    not (a == b or abs(a - b) <= SAME_ABS + SAME_REL * abs(b)) for a, b in pairs))
        versions = [w.version for w in workers]
        for w in workers:
            w.close()
    return times, different, versions


def change(new, old, processes):
    """(change in per cent, its error): the median ratio of the rounds of each process, averaged over the processes."""
    n = len(new) // processes
    ratios = [statistics.median(a / b for a, b in zip(new[i:i + n], old[i:i + n])) for i in range(0, len(new), n)]
    error = statistics.stdev(ratios) / len(ratios)**0.5 if len(ratios) > 1 else float('nan')
    return 100. * (statistics.mean(ratios) - 1.), 100. * error


def computer():
    from importlib.metadata import PackageNotFoundError, version
    packages = {}
    for name in PACKAGES:
        with contextlib.suppress(PackageNotFoundError):
            packages[name] = version(name)
    cpu = platform.processor() or platform.machine()
    with contextlib.suppress(OSError, subprocess.CalledProcessError):
        if sys.platform == 'darwin':
            cpu = subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string'], text=True).strip()
        else:
            # Linux doesn't give the name on ARM.
            with open('/proc/cpuinfo') as f:
                cpu = next((line.split(':')[1].strip() for line in f if line.startswith('model name')), cpu)
    return {'cpu': cpu, 'system': platform.platform(), 'python': platform.python_version(), 'packages': packages}


def git(*arguments, **kwargs):
    return subprocess.check_output(('git', '-C', str(ROOT)) + arguments, **kwargs)


def checkout(revision, folder):
    """juliet/ as it was in a revision, in a folder."""
    archive = os.path.join(folder, 'juliet.tar')
    git('archive', '-o', archive, revision, 'juliet')
    subprocess.check_call(['tar', '-xf', archive, '-C', folder])
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--against', metavar='REVISION', help='compare with this tag, branch or commit')
    parser.add_argument('--only', help='comma-separated configurations: ' + ', '.join(CONFIGURATIONS))
    parser.add_argument('--processes', type=int, default=5, help='times each version is started (default: 5)')
    parser.add_argument('--rounds', type=int, default=4, help='rounds of 200 calls in each process (default: 4)')
    parser.add_argument('--limit', type=float, default=5., help='the slowdown that is too much, in per cent (default: 5)')
    parser.add_argument('--save', metavar='FILE', help='save the results in a JSON file')
    parser.add_argument('--worker', help=argparse.SUPPRESS)
    options = parser.parse_args()
    names = options.only.split(',') if options.only else list(CONFIGURATIONS)
    for name in names:
        if name not in CONFIGURATIONS:
            parser.error('{} is not a configuration ({})'.format(name, ', '.join(CONFIGURATIONS)))
    if options.worker:
        return worker(options.worker, names)

    with tempfile.TemporaryDirectory() as folder:
        sources = [ROOT] + ([checkout(options.against, folder)] if options.against else [])
        times, different, versions = measure(sources, names, options.processes, options.rounds)

    info = computer()
    print('{}, Python {}, {}'.format(info['cpu'], info['python'],
                                     ', '.join('{} {}'.format(*item) for item in info['packages'].items())))
    print('juliet {} (this checkout){}; {} calls each\n'.format(
        versions[0], ' against {} ({})'.format(options.against, versions[1]) if options.against else '',
        200 * options.processes * options.rounds))
    header = '| Configuration | What | ms per call |'
    print(header + (' {} | Change (%) | |'.format(options.against) if options.against else ''))
    print('|---|---|---|' + ('---|---|---|' if options.against else ''))
    slower, results = [], {}
    for name in names:
        milliseconds = [1000. * statistics.median(t) for t in times[name]]
        results[name] = milliseconds
        row = '| {} | {} | {:.3f} |'.format(name, CONFIGURATIONS[name][0], milliseconds[0])
        if options.against:
            value, error = change(*times[name], options.processes)
            notes = []
            if value > options.limit:
                slower.append(name)
                notes.append('**slower**')
            if different[name]:
                notes.append('{} of 200 log-likelihoods differ'.format(different[name]))
            row += ' {:.3f} | {:+.1f} ± {:.1f} | {} |'.format(milliseconds[1], value, error, ', '.join(notes))
        print(row)
    if options.save:
        commit = git('describe', '--tags', '--always', '--dirty', text=True).strip()
        revisions = [commit] + ([options.against] if options.against else [])
        saved = {revision: {name: round(results[name][i], 4) for name in names} for i, revision in enumerate(revisions)}
        Path(options.save).write_text(json.dumps(dict(ms_per_call=saved, **info), indent=1) + '\n')
    if slower:
        print('\nMore than {:g}% slower: {}.'.format(options.limit, ', '.join(slower)))
        return 1


if __name__ == '__main__':
    sys.exit(main())
