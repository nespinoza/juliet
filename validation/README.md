# Scientific validation

The datasets and reference fits of the scientific validation (section 5 and step 0.5 of
`docs/dev/refactoring/fable_claude_refactoring.md`).

| Path | What it is |
|---|---|
| `data/<system>/` | Real data, each folder with a README giving the source and the reference paper. Files that the documentation links to (`tutorial1/`, `tutorial2/`, `docs/tutorials/`) are copied unchanged and stay where they are. |
| `data/sources.json` | URL, retrieval date and checksums of the TESS light curves. |
| `data/synthetic/` | Datasets with known truth. |
| `catalog.py` | The `juliet.load` and fit arguments of every dataset, by ID (R1 to R9c, S1a to S6). |
| `settings.py` | The sampler settings of every reference fit. |
| `run_reference.py` | Runs the reference fits and writes their bundles. |
| `make_bundle.py` | Turns a finished fit into its bundle; called by `run_reference.py`, or alone to rebuild one. |
| `compare_references.py` | Compares two references, dataset by dataset. |
| `references/<reference>/<dataset>/` | The bundles, committed. |
| `make_tess_data.py`, `make_synthetic_data.py` | Remake the stored data. |

    import sys; sys.path.insert(0, 'validation')
    from catalog import DATASETS, arguments
    load_kwargs, fit_kwargs = arguments('R5')

## Running the reference fits on a server

The fits take hours, so they run on a server and come back as small bundles (about 0.5 MB per fit) that are
committed. Everything below is run from the root of a checkout of the branch that holds this harness (`dev-2.2.11`).

**1. An environment with the pinned dependencies**, the same ones CI uses:

    python3.12 -m venv ~/juliet-env
    source ~/juliet-env/bin/activate
    python -m pip install -r tests/requirements-pinned.txt

**2. The juliet to be measured.** The harness itself always comes from the checkout; only the installed juliet
changes. For what users have today:

    python -m pip install --force-reinstall --no-deps juliet==2.2.10

or, for the code of a branch or commit:

    python -m pip install --force-reinstall --no-deps .

Check which one is installed with `python -I -c "import juliet; print(juliet.__version__, juliet.__file__)"`: the
path must be in `site-packages`. (Without `-I`, Python run from the checkout imports the checkout's `juliet/` folder
instead. `run_reference.py` doesn't, because it is in `validation/`; it prints the version it uses when it starts.)

**3. A quick run first**, to check the environment (minutes; its bundles go to the scratch folder, not here):

    python validation/run_reference.py --reference quick --all --quick --jobs 8 --scratch ~/juliet-scratch

**4. The reference**, three runs per dataset (the first is bundled, the other two give the run-to-run scatter):

    python validation/run_reference.py --reference ref-2.2.10 --all --repeats 3 --jobs 8 --scratch ~/juliet-scratch

- It can be stopped and started again: finished runs are skipped.
- A run that fails writes `failure-<run>.json` in its bundle folder, and is tried again on the next start. A dataset
  that can't run on this juliet keeps its `failure-0.json`, which is committed as the record of why.
- If a run fails after its fit finished (while bundling), it refuses to fit again. Rebuild its bundle with the command
  it prints (`make_bundle.py`), or delete its scratch folder.
- juliet's own output (`posteriors.pkl` and the sampler's files) stays in `~/juliet-scratch/<reference>/<dataset>/run-<k>/`,
  with `log.txt` and `run.json`. `summary.json` records that path.

**5. Commit the bundles:**

    git add validation/references/ref-2.2.10
    git commit -m "Add the ref-2.2.10 reference fits (step 0.5b)"
    git push

The script fails a bundle over 1 MB or a reference over 15 MB, and prints the total of `validation/references/`
(budget 100 MB). A committed bundle is never regenerated in place: a rerun gets a new reference name.

## Reading the bundles

On any computer, after `git pull`:

    pytest tests/scientific                                   # replay and literature comparisons, no fitting
    python validation/compare_references.py ref-2.2.10 ref-2.2.11

Each bundle has `summary.json` (medians and 68% intervals, lnZ, settings, seed, run time, versions, input checksums),
`posteriors.dat` and `priors.dat` as juliet writes them, `samples.npz` (up to 1000 posterior samples), `replay.npz`
(200 of them with their log-likelihoods, and the model at the median), `model.npz` (the median model, its 68% band and
components per instrument) and `plots/`.

dynesty runs on juliet 2.2.10 can't be seeded (juliet doesn't pass `rstate` on to dynesty's static sampler), so two
runs give different posteriors; `summary.json` records `seeded`. That is why the comparison thresholds come from the
repeat runs (step 0.5c, `THRESHOLDS.json`).
