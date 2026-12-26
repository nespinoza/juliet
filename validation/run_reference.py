"""
Runs the reference fits of the scientific validation and writes their bundles (step 0.5 of
docs/dev/refactoring/fable_claude_refactoring.md). See validation/README.md for the server commands.

    python validation/run_reference.py --reference ref-2.2.10 --all --repeats 3 --jobs 8 --scratch /data/juliet-scratch

- Each run of validation/settings.py fits a dataset of validation/catalog.py: R3 with dynesty, R3@multinest with
  MultiNest, and so on.
- Repeat 0 of a run writes its bundle, validation/references/<reference>/<run>/ (see make_bundle.py).
  Repeats 1 to repeats - 1 only write <run>/repeat-<k>.json, for the run-to-run scatter.
- juliet writes its own output to <scratch>/<reference>/<run>/run-<k>/, which stays out of the repository.
- Ctrl+C stops the fits that are running and starts no more. (Ctrl+Z only suspends them.)
- Resumable: a run whose bundle or repeat summary is complete is skipped. A failed run writes failure-<k>.json in
  the bundle folder, and is tried again next time.
- A stored run whose settings differ from validation/settings.py, or whose inputs differ from validation/catalog.py
  (because a row or a prior was changed), stops the script, which lists it. --rerun-changed deletes its bundle or repeat summary and its scratch folder, and fits it again.
- Each fit runs in a process of its own, inside its scratch folder: a sampler that crashes the process (MultiNest's
  Fortran stops it on an error) fails that run only, and MultiNest's file names stay under its 100-character limit.
- A reference belongs to one juliet version: the script refuses to add to a reference made with another one.
- --quick fits with 50 live points, to test this harness. Its bundles go to <scratch>/quick-references/ unless
  --references-dir says otherwise: they are not references.

Only juliet's public API as it exists in 2.2.10 is used, and nothing from tests/.
"""
import argparse
import contextlib
import datetime
import json
import multiprocessing
import os
import shutil
import signal
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# UltraNest plots its results: with a display (such as X forwarding through ssh), matplotlib can wait for it forever.
# Set before anything imports matplotlib; the processes of the fits inherit it.
os.environ['MPLBACKEND'] = 'Agg'

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import make_bundle  # noqa: E402
from catalog import DATASETS, arguments  # noqa: E402
from settings import DATASET_IDS, RUN_IDS, dataset_of, settings  # noqa: E402


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def dynesty_forwards_rstate(sampler):
    """Whether juliet passes an rstate keyword on to dynesty's sampler.

    From 2.2.11 (issue #138), juliet reads the keywords dynesty accepts with inspect (juliet.fit._accepted_keywords),
    and forwards rstate to both samplers and to the equal-weight resampling. juliet 2.2.10 forwards a keyword when it
    is an argument of the sampler class's own __init__. dynesty.NestedSampler has no __init__ of its own (it
    dispatches in __new__), so a static dynesty run isn't seeded through rstate.
    """
    if 'dynesty' not in sampler:
        return False
    import importlib
    if hasattr(importlib.import_module('juliet.fit'), '_accepted_keywords'):
        return True
    import dynesty
    cls = dynesty.DynamicNestedSampler if sampler == 'dynamic_dynesty' else dynesty.NestedSampler
    try:
        return 'rstate' in vars(cls)['__init__'].__code__.co_varnames
    except (KeyError, AttributeError):
        return False


def seeding(run_settings):
    """(whether the run is seeded, keywords for juliet.fit that seed it), on top of numpy's global seed.

    UltraNest and emcee draw from numpy's global generator, so numpy's seed is theirs. MultiNest takes a seed of its
    own, which juliet forwards to pymultinest.run. dynesty only takes one when juliet forwards rstate.
    """
    sampler, seed = run_settings['sampler'], run_settings['seed']
    if sampler == 'multinest':
        return True, {'seed': seed}
    if sampler in ('ultranest', 'emcee'):
        return True, {}
    if dynesty_forwards_rstate(sampler):
        return True, {'rstate': np.random.default_rng(seed)}
    return False, {}


class Progress:
    """dynesty's progress as one line every `every` seconds in log.txt, in place of its \\r line per iteration."""

    def __init__(self, every=300.):
        self.every, self.last = every, None

    def __call__(self, results, niter, ncall, dlogz=None, stop_val=None, nbatch=None, add_live_it=None, **kwargs):
        if self.last is not None and time.time() - self.last < self.every:
            return
        self.last = time.time()
        logz, logzvar = getattr(results, 'logz', np.nan), getattr(results, 'logzvar', np.nan)
        remaining = getattr(results, 'delta_logz', np.nan)
        target = 'dlogz {:.4g} > {:g}'.format(remaining, dlogz) if dlogz is not None else \
            'stop {:.3f}'.format(stop_val) if stop_val is not None else 'dlogz {:.4g}'.format(remaining)
        print('{} iter {} ({}calls {}, eff {:.2f}%) logl {:.2f} logz {:.2f} +/- {:.2f} {}'.format(
            now(), niter, 'batch {}, '.format(nbatch) if nbatch is not None else '', ncall,
            getattr(results, 'eff', np.nan), getattr(results, 'loglstar', np.nan), logz,
            np.sqrt(logzvar) if logzvar is not None and logzvar >= 0 else np.nan, target), flush=True)


def check_reference(folder, env):
    """Creates reference.json, or refuses a reference made with another juliet."""
    path = Path(folder) / 'reference.json'
    mine = {'juliet_version': env['juliet']['version'], 'juliet_commit': env['juliet']['commit']}
    if path.exists():
        recorded = json.loads(path.read_text())
        theirs = {key: recorded.get(key) for key in mine}
        if theirs != mine:
            raise SystemExit('{} was made with juliet {} (commit {}), but this is juliet {} (commit {}). Use another '
                             '--reference name.'.format(folder, theirs['juliet_version'], theirs['juliet_commit'],
                                                        mine['juliet_version'], mine['juliet_commit']))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(mine, created=now(), environment=env), indent=1, sort_keys=True))


def is_done(references, reference, name, repeat):
    folder = make_bundle.bundle_folder(references, reference, name)
    if repeat == 0:
        return make_bundle.bundle_is_complete(folder)
    return (folder / 'repeat-{}.json'.format(repeat)).exists()


def stored_file(references, reference, name, repeat):
    folder = make_bundle.bundle_folder(references, reference, name)
    return folder / ('summary.json' if repeat == 0 else 'repeat-{}.json'.format(repeat))


def changed(references, reference, name, repeat, quick):
    """True when a stored run was fitted with other settings than validation/settings.py gives now, or with other
    inputs (data files, arrays or priors) than validation/catalog.py gives now."""
    path = stored_file(references, reference, name, repeat)
    if not path.exists():
        return False
    stored = json.loads(path.read_text())
    return (stored.get('settings') != settings(name, quick=quick, repeat=repeat)
            or stored.get('inputs') != make_bundle.input_checksums(arguments(dataset_of(name))[0]))


def forget(references, reference, name, repeat, scratch):
    """Deletes what a run left: its bundle (repeat 0) or repeat summary, its failure record and its scratch folder."""
    folder = make_bundle.bundle_folder(references, reference, name)
    if repeat == 0:
        for path in folder.iterdir():
            if path.name.startswith('repeat-') or (path.name.startswith('failure-') and path.name != 'failure-0.json'):
                continue
            shutil.rmtree(path) if path.is_dir() else path.unlink()
    else:
        for path in (stored_file(references, reference, name, repeat), failure_path(references, reference, name, repeat)):
            if path.exists():
                path.unlink()
    out_folder = make_bundle.scratch_folder(scratch, reference, name, repeat)
    if out_folder.exists():
        shutil.rmtree(out_folder)


@contextlib.contextmanager
def working_directory(folder):
    previous = os.getcwd()
    os.chdir(folder)
    try:
        yield
    finally:
        os.chdir(previous)


def fit(name, reference, repeat, scratch, references, quick):
    """One run: the fit, then its bundle or repeat summary. Runs in a process of its own (see run_in_process)."""
    import juliet
    out_folder = make_bundle.scratch_folder(scratch, reference, name, repeat)
    if any(out_folder.glob('*posteriors.pkl')):
        raise RuntimeError('{} already holds a fit. Rebuild its bundle with\n    python validation/make_bundle.py '
                            '--reference {} --dataset {} --scratch {} --repeat {}{}\nor delete that folder to fit '
                            'again.'.format(out_folder, reference, name, scratch, repeat,
                                            '' if Path(references) == make_bundle.REFERENCES else
                                            ' --references-dir ' + str(references)))
    out_folder.mkdir(parents=True, exist_ok=True)
    run_settings = settings(name, quick=quick, repeat=repeat)
    dataset_name = dataset_of(name)
    load_kwargs, fit_kwargs = arguments(dataset_name)
    seeded, extra = seeding(run_settings)
    run = {'run': name, 'dataset': dataset_name, 'description': DATASETS[dataset_name][0], 'reference': reference,
           'repeat': repeat, 'quick': quick, 'settings': run_settings,
           'fit_kwargs': {k: v for k, v in fit_kwargs.items()}, 'seeded': seeded,
           'seeded_note': 'numpy is always seeded; MultiNest through its seed; dynesty only when juliet forwards rstate',
           'inputs': make_bundle.input_checksums(load_kwargs), 'out_folder': str(out_folder), 'started': now()}
    run.update(make_bundle.environment())

    np.random.seed(run_settings['seed'])
    if 'dynesty' in run_settings['sampler']:
        # (juliet hands leftover keywords to emcee's run_mcmc, which doesn't take these)
        extra.update(print_progress=True, print_func=Progress())
    # juliet is given the scratch folder as ./ (the datasets' paths are absolute): MultiNest cuts its file names at
    # 100 characters, and a long scratch path made two of its files the same one.
    with open(out_folder / 'log.txt', 'w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log), \
            working_directory(out_folder):
        start = time.time()
        dataset = juliet.load(out_folder='./', **load_kwargs)
        results = dataset.fit(sampler=run_settings['sampler'], n_live_points=run_settings['n_live_points'],
                              nthreads=run_settings['nthreads'], **run_settings['sampler_kwargs'], **extra,
                              **fit_kwargs)
        run['runtime_seconds'] = round(time.time() - start, 1)
    run['finished'] = now()
    (out_folder / 'run.json').write_text(json.dumps(run, indent=1, sort_keys=True))

    folder = make_bundle.bundle_folder(references, reference, name)
    with contextlib.redirect_stdout(open(out_folder / 'log.txt', 'a')):
        if repeat == 0:
            make_bundle.write_bundle(results, run, folder, references)
        else:
            make_bundle.write_repeat(results, run, folder)
    failure = folder / 'failure-{}.json'.format(repeat)
    if failure.exists():
        failure.unlink()
    return run['runtime_seconds']


def failure_path(references, reference, name, repeat):
    return make_bundle.bundle_folder(references, reference, name) / 'failure-{}.json'.format(repeat)


def child(name, reference, repeat, scratch, references, quick):
    """The body of a run's process: exits 0 after a fit and its bundle, 1 after recording why not."""
    # Ctrl+C reaches every process of the terminal. The parent handles it, and stops this one (Processes.stop):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        fit(name, reference, repeat, scratch, references, quick)
    except Exception as error:
        record_failure(references, reference, name, repeat,
                       ''.join(traceback.format_exception(type(error), error, error.__traceback__)))
        sys.exit(1)


class Stopped(Exception):
    """The run was stopped with Ctrl+C, so it neither finished nor failed."""


class Processes:
    """The processes of the fits that are running, so that Ctrl+C can stop them all."""

    def __init__(self):
        self.lock = threading.Lock()
        self.running = set()
        self.stopped = False

    def start(self, process):
        with self.lock:
            if self.stopped:
                raise Stopped()
            process.start()
            self.running.add(process)

    def finished(self, process):
        with self.lock:
            self.running.discard(process)
            if self.stopped:
                raise Stopped()

    def stop(self):
        with self.lock:
            self.stopped = True
            for process in self.running:
                process.terminate()


PROCESSES = Processes()


def run_in_process(name, reference, repeat, scratch, references, quick):
    """Runs one fit in a new process. Returns its run time; raises RuntimeError with the reason when it fails."""
    failure = failure_path(references, reference, name, repeat)
    if failure.exists():
        failure.unlink()
    process = multiprocessing.get_context('spawn').Process(
        target=child, args=(name, reference, repeat, scratch, references, quick))
    PROCESSES.start(process)
    process.join()
    if process.exitcode == 0:
        out_folder = make_bundle.scratch_folder(scratch, reference, name, repeat)
        return json.loads((out_folder / 'run.json').read_text())['runtime_seconds']
    PROCESSES.finished(process)
    if not failure.exists():
        # The process died without raising (a crash in compiled code): record the end of its log.
        log = make_bundle.scratch_folder(scratch, reference, name, repeat) / 'log.txt'
        tail = log.read_text(errors='replace').splitlines()[-30:] if log.exists() else []
        record_failure(references, reference, name, repeat, 'The process of the fit died with exit code {}. The end of '
                       'its log.txt:\n{}'.format(process.exitcode, '\n'.join(tail)))
    error = json.loads(failure.read_text())['error'].strip().splitlines()
    raise RuntimeError(error[-1] if error else 'failed')


def record_failure(references, reference, name, repeat, error_text):
    folder = make_bundle.bundle_folder(references, reference, name)
    folder.mkdir(parents=True, exist_ok=True)
    failure_path(references, reference, name, repeat).write_text(json.dumps(
        {'dataset': name, 'repeat': repeat, 'when': now(), 'error': error_text}, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--reference', required=True, help='For example ref-2.2.10.')
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument('--dataset', action='append', choices=RUN_IDS, metavar='RUN',
                       help='A run of validation/settings.py, such as R5 or R3@multinest. May be repeated.')
    which.add_argument('--all', action='store_true', help='Every run: the main fits and the sampler runs.')
    which.add_argument('--main', action='store_true', help='The main fit of every dataset, without the sampler runs.')
    parser.add_argument('--repeats', type=int, default=1, help='Runs per dataset, including the one bundled.')
    parser.add_argument('--jobs', type=int, default=1, help='Fits run side by side.')
    parser.add_argument('--scratch', default=os.path.expanduser('~/juliet-scratch'),
                        help="juliet's own output (posteriors.pkl and so on). Default: ~/juliet-scratch.")
    parser.add_argument('--quick', action='store_true', help='50 live points, to test the harness.')
    parser.add_argument('--references-dir', default=None)
    parser.add_argument('--rerun-changed', action='store_true',
                        help='Delete and fit again the stored runs whose settings or inputs changed.')
    args = parser.parse_args()

    scratch = str(Path(args.scratch).expanduser().resolve())
    references = Path(args.references_dir).resolve() if args.references_dir else (
        Path(scratch) / 'quick-references' if args.quick else make_bundle.REFERENCES)
    env = make_bundle.environment()
    check_reference(references / args.reference, env)
    names = RUN_IDS if args.all else DATASET_IDS if args.main else args.dataset
    runs = [(name, repeat) for name in names for repeat in range(args.repeats)]
    outdated = [run for run in runs if changed(references, args.reference, *run, args.quick)]
    if outdated and not args.rerun_changed:
        sys.exit('These runs were fitted with other settings or inputs than settings.py and catalog.py give now:\n    {}\nPass '
                 '--rerun-changed to delete their bundles and scratch folders and fit them again.'.format(
                     ', '.join('{} run {}'.format(*run) for run in outdated)))
    for name, repeat in outdated:
        forget(references, args.reference, name, repeat, scratch)
        print('{} run {}: settings or inputs changed; bundle and scratch folder deleted.'.format(name, repeat))
    todo = [run for run in runs if not is_done(references, args.reference, *run)]
    print('juliet {} ({}), reference {} in {}: {} runs, {} already done.'.format(
        env['juliet']['version'], env['juliet']['commit'], args.reference, references, len(runs), len(runs) - len(todo)))

    failures = []
    # Threads that each wait for one fit's process:
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(run_in_process, name, args.reference, repeat, scratch, references, args.quick):
                   (name, repeat) for name, repeat in todo}
        try:
            for future in as_completed(futures):
                name, repeat = futures[future]
                try:
                    seconds = future.result()
                    print('{} run {}: done in {:.0f} s'.format(name, repeat, seconds), flush=True)
                except Exception as error:
                    failures.append((name, repeat, error))
                    print('{} run {}: FAILED: {}'.format(name, repeat, error), flush=True)
        except KeyboardInterrupt:
            print('Stopping the fits. The same command starts them again; finished runs are kept.', flush=True)
            PROCESSES.stop()
            pool.shutdown(wait=True, cancel_futures=True)
            sys.exit(130)
    print('All references in {}: {:.1f} MB of {:.0f} MB.'.format(
        references, make_bundle.folder_size(references) / 1e6, make_bundle.BUDGET_ALL / 1e6))
    if failures:
        print('{} runs failed; each has a failure-<run>.json in its bundle folder.'.format(len(failures)))
        sys.exit(1)


if __name__ == '__main__':
    main()
