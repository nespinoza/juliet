"""
Runs the reference fits of the scientific validation and writes their bundles (step 0.5 of
docs/dev/refactoring/fable_claude_refactoring.md). See validation/README.md for the server commands.

    python validation/run_reference.py --reference ref-2.2.10 --all --repeats 3 --jobs 8 --scratch /data/juliet-scratch

- Each dataset (validation/catalog.py) is fitted with the settings of validation/settings.py.
- Run 0 of a dataset writes its bundle, validation/references/<reference>/<dataset>/ (see make_bundle.py).
  Runs 1 to repeats - 1 only write <dataset>/repeat-<k>.json, for the run-to-run scatter.
- juliet writes its own output to <scratch>/<reference>/<dataset>/run-<k>/, which stays out of the repository.
- Resumable: a run whose bundle or repeat summary is complete is skipped. A failed run writes failure-<k>.json in
  the bundle folder, and is tried again next time.
- A reference belongs to one juliet version: the script refuses to add to a reference made with another one.
- --quick fits with 50 live points, to test this harness. Its bundles go to <scratch>/quick-references/ unless
  --references-dir says otherwise: they are not references.

Only juliet's public API as it exists in 2.2.10 is used, and nothing from tests/.
"""
import argparse
import contextlib
import datetime
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import make_bundle  # noqa: E402
from catalog import DATASETS, arguments  # noqa: E402
from settings import DATASET_IDS, settings  # noqa: E402


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def dynesty_forwards_rstate(sampler):
    """Whether juliet passes an rstate keyword on to dynesty's sampler.

    juliet 2.2.10 forwards a keyword when it is an argument of the sampler class's own __init__. dynesty.NestedSampler
    has no __init__ of its own (it dispatches in __new__), so a static dynesty run isn't seeded through rstate.
    """
    if 'dynesty' not in sampler:
        return False
    import dynesty
    cls = dynesty.DynamicNestedSampler if sampler == 'dynamic_dynesty' else dynesty.NestedSampler
    try:
        return 'rstate' in vars(cls)['__init__'].__code__.co_varnames
    except (KeyError, AttributeError):
        return False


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


def fit(name, reference, repeat, scratch, references, quick):
    """One run: the fit, then its bundle or repeat summary. Runs in a worker process."""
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
    load_kwargs, fit_kwargs = arguments(name)
    seeded = dynesty_forwards_rstate(run_settings['sampler'])
    run = {'dataset': name, 'description': DATASETS[name][0], 'reference': reference, 'repeat': repeat,
           'quick': quick, 'settings': run_settings, 'fit_kwargs': {k: v for k, v in fit_kwargs.items()},
           'seeded': seeded, 'seeded_note': 'numpy is always seeded; dynesty only when juliet forwards rstate',
           'inputs': make_bundle.input_checksums(load_kwargs), 'out_folder': str(out_folder), 'started': now()}
    run.update(make_bundle.environment())

    np.random.seed(run_settings['seed'])
    extra = {'rstate': np.random.default_rng(run_settings['seed'])} if seeded else {}
    with open(out_folder / 'log.txt', 'w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        start = time.time()
        dataset = juliet.load(out_folder=str(out_folder) + '/', **load_kwargs)
        results = dataset.fit(sampler=run_settings['sampler'], n_live_points=run_settings['n_live_points'],
                              nthreads=run_settings['nthreads'], print_progress=False, **extra, **fit_kwargs)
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


def record_failure(references, reference, name, repeat, error_text):
    folder = make_bundle.bundle_folder(references, reference, name)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'failure-{}.json'.format(repeat)).write_text(json.dumps(
        {'dataset': name, 'repeat': repeat, 'when': now(), 'error': error_text}, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--reference', required=True, help='For example ref-2.2.10.')
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument('--dataset', action='append', choices=DATASET_IDS, help='May be repeated.')
    which.add_argument('--all', action='store_true')
    parser.add_argument('--repeats', type=int, default=1, help='Runs per dataset, including the one bundled.')
    parser.add_argument('--jobs', type=int, default=1, help='Fits run side by side.')
    parser.add_argument('--scratch', default=os.path.expanduser('~/juliet-scratch'),
                        help="juliet's own output (posteriors.pkl and so on). Default: ~/juliet-scratch.")
    parser.add_argument('--quick', action='store_true', help='50 live points, to test the harness.')
    parser.add_argument('--references-dir', default=None)
    args = parser.parse_args()

    scratch = str(Path(args.scratch).expanduser().resolve())
    references = Path(args.references_dir).resolve() if args.references_dir else (
        Path(scratch) / 'quick-references' if args.quick else make_bundle.REFERENCES)
    env = make_bundle.environment()
    check_reference(references / args.reference, env)
    names = DATASET_IDS if args.all else args.dataset
    runs = [(name, repeat) for name in names for repeat in range(args.repeats)]
    todo = [run for run in runs if not is_done(references, args.reference, *run)]
    print('juliet {} ({}), reference {} in {}: {} runs, {} already done.'.format(
        env['juliet']['version'], env['juliet']['commit'], args.reference, references, len(runs), len(runs) - len(todo)))

    failures = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(fit, name, args.reference, repeat, scratch, references, args.quick): (name, repeat)
                   for name, repeat in todo}
        for future in as_completed(futures):
            name, repeat = futures[future]
            try:
                seconds = future.result()
                print('{} run {}: done in {:.0f} s'.format(name, repeat, seconds), flush=True)
            except Exception as error:
                text = ''.join(traceback.format_exception(type(error), error, error.__traceback__))
                record_failure(references, args.reference, name, repeat, text)
                failures.append((name, repeat, error))
                print('{} run {}: FAILED: {}'.format(name, repeat, str(error).splitlines()[0] if str(error) else
                                                     type(error).__name__), flush=True)
    print('All references in {}: {:.1f} MB of {:.0f} MB.'.format(
        references, make_bundle.folder_size(references) / 1e6, make_bundle.BUDGET_ALL / 1e6))
    if failures:
        print('{} runs failed; each has a failure-<run>.json in its bundle folder.'.format(len(failures)))
        sys.exit(1)


if __name__ == '__main__':
    main()
