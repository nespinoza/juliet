# Scientific validation

The datasets and reference fits of the scientific validation (section 5 and step 0.5 of
`docs/dev/refactoring/fable_claude_refactoring.md`).

| Path | What it is |
|---|---|
| `data/<system>/` | Real data, each folder with a README giving the source and the reference paper. Files that the documentation links to (`tutorial1/`, `tutorial2/`, `docs/tutorials/`) are copied unchanged and stay where they are. |
| `data/sources.json` | URL, retrieval date and checksums of the TESS light curves. |
| `data/synthetic/` | Datasets with known truth. |
| `catalog.py` | The `juliet.load` and fit arguments of every dataset, by ID (R1 to R9c, S1a to S6, A1; R5b, R6d and R6e are the tutorials of 2.2.11; R11a and R11b, Gaia-4, are the one of 2.3.0). |
| `analytic.py` | The exact posterior and evidence of A1, which checks the samplers. |
| `settings.py` | The runs of a reference: every dataset with dynesty, and some with each other sampler. |
| `environment.yml` | The conda environment the reference fits run in. |
| `run_reference.py` | Runs the reference fits and writes their bundles. |
| `make_bundle.py` | Turns a finished fit into its bundle; called by `run_reference.py`, or alone to rebuild one. |
| `compare_references.py` | Compares two references, dataset by dataset. |
| `measure_thresholds.py` | Sets the comparison thresholds from the scatter between a reference's repeat runs. |
| `evidence_scatter.py` | Compares each fit's `lnZerr` with the scatter of `lnZ` between its repeats, in `EVIDENCES.md`, and draws the figure of `docs/developers/validation.rst`. |
| `diagnose_replay.py` | Why a stored sample's log-likelihood differs now: recomputes a fit's posterior samples from its scratch folder. |
| `references/<reference>/<dataset>/` | The bundles, committed. |
| `make_tess_data.py`, `make_synthetic_data.py` | Remake the stored data. |

    import sys; sys.path.insert(0, 'validation')
    from catalog import DATASETS, arguments
    load_kwargs, fit_kwargs = arguments('R5')

## Running the reference fits on a server

The fits take hours, so they run on a server and come back as small bundles (about 0.5 MB per fit) that are
committed. Everything below is run from the root of a checkout of the branch that holds this harness (`dev-2.2.11`).

**1. The environment**, created once and reused for every reference: Python 3.12, the pinned dependencies that CI
uses (`tests/requirements-pinned.txt`), and MultiNest with pymultinest from conda-forge (`validation/environment.yml`):

    conda env create -f validation/environment.yml
    conda activate juliet-validation

After a change to `tests/requirements-pinned.txt`, bring it up to date with
`conda env update -f validation/environment.yml --prune`. Without conda, a venv with
`python -m pip install -r tests/requirements-pinned.txt` works too, but has no MultiNest.

On a cluster, two things in the shell can get in the way, both while creating the environment and while fitting:

- `TMPDIR` must be on a local disk that allows running programs: pip compiles catwoman there, which fails on a `/tmp`
  mounted `noexec` ("failed to map segment from shared object") and on NFS ("Directory not empty"). `/var/tmp` usually
  works: `mkdir -p /var/tmp/$USER; export TMPDIR=/var/tmp/$USER`. (`findmnt -T <folder>` shows its type and options.)
- `unset LD_LIBRARY_PATH` if it points at another MultiNest or MPI build: pymultinest loads `libmultinest.so` by name,
  and would take that one instead of the environment's.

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

**4. The reference**, three repeats of every run (the first is bundled, the other two give the run-to-run scatter):

    python validation/run_reference.py --reference ref-2.2.10 --all --repeats 3 --jobs 8 --scratch ~/juliet-scratch

- A run is a dataset fitted one way (`settings.py`): `R5` is the main fit, with dynesty's static sampler; `R3@multinest`
  and `R3@dynamic_dynesty` fit the same data with other samplers. Which sampler fits which dataset
  is in `settings.py` (`SAMPLER_DATASETS`). `--main` runs the main fits only; `--dataset R3@multinest` runs one.
- MultiNest runs need pymultinest and the MultiNest library, which the conda environment has and a venv doesn't.
  Without them they fail, which is recorded, and the rest go on.
- It can be stopped (Ctrl+C) and started again: finished runs are skipped. Ctrl+Z doesn't stop it: it suspends the
  fits, which stay in memory.
- The scratch folder grows to about 5.5 GB per reference (114 runs). If your home folder has a quota, pass `--scratch` a
  folder on another disk.
- If a row of `settings.py` or a dataset's inputs in `catalog.py` change after runs were stored (more live points, or
  other priors), the script lists those runs and stops. `--rerun-changed` deletes their bundles (or repeat summaries) and scratch folders and fits them again;
  the scratch folder has to go too, because juliet reloads the results it finds there (before 2.2.11, any; from 2.2.11, it raises an error if they are of other inputs, but not if only the sampler's options changed).
- A change to what a bundle records (such as the peaks of `catalog.MODES`) needs no refit: rebuild the bundle and repeat
  summaries from the scratch folders, for example
  `for k in 0 1 2; do python validation/make_bundle.py --reference ref-2.2.10 --dataset R4b --scratch ~/juliet-scratch --repeat $k; done`.
- A run that fails writes `failure-<run>.json` in its bundle folder, and is tried again on the next start. A dataset
  that can't run on this juliet keeps its `failure-0.json`, which is committed as the record of why.
- If a run fails after its fit finished (while bundling), it refuses to fit again. Rebuild its bundle with the command
  it prints (`make_bundle.py`), or delete its scratch folder.
- juliet's own output (`posteriors.pkl` and the sampler's files) stays in `~/juliet-scratch/<reference>/<dataset>/run-<k>/`,
  with `log.txt` and `run.json`. `summary.json` records that path.
- A dynesty fit writes a line of progress to its `log.txt` every five minutes (iteration, calls, log-evidence and the
  remaining dlogz against the stopping value), so `tail -f` shows how far it is. The other samplers write there only
  what juliet prints.

**4b. The same juliet with the newest samplers.** A new juliet is measured twice: with the samplers pinned as for the
previous reference (step 4, `ref-2.2.11`), which tells what juliet changed, and with the newest release of every
sampler, the other packages unchanged (`ref-2.2.11-samplers`), which tells what the samplers changed. In a copy of the
environment:

    conda create --name juliet-validation-samplers --clone juliet-validation
    conda activate juliet-validation-samplers
    conda install -y -c conda-forge numpy=2.2.6 scipy=1.17.1 ultranest=4.6.3 pymultinest multinest
    python -m pip install --upgrade dynesty emcee
    python -m pip list | grep -iE "dynesty|ultranest|emcee|multinest|numpy|scipy"
    python validation/run_reference.py --reference ref-2.2.11-samplers --all --repeats 3 --jobs 8 --scratch ~/juliet-scratch

Check the versions that `pip list` prints before starting the fits. (Without `-y`, conda asks for a confirmation, and
takes the next pasted line as the answer. `ultranest=4.6.3` was the newest when this was written: without a number,
conda may keep the one installed.)

`compare_references.py ref-2.2.11 ref-2.2.11-samplers` then reports every run that moved as a warning, because only the
samplers differ (it checks the recorded versions). A sampler that juliet can't run any more fails its runs, and that is
recorded like any other failure.

**4c. Gaia-4** (issue #211). Its two fits have astrometry, so they need `juliet` 2.3.0 or later, and they are in a reference of
their own: `ref-2.3.0` doesn't change. With the `juliet` to be measured installed as in step 2:

    python validation/run_reference.py --reference ref-gaia4 --dataset R11a --dataset R11b --repeats 3 --jobs 6 --scratch ~/juliet-scratch

Their `summary.json` also has the eccentricity, the angles and the mass of the planet (`derived`), and the chi^2 of the residuals
(`residuals`); `plots/astrometry_orbit_p1.png` is the orbit of the star on the sky.

**5. Commit the bundles on a branch of their own**, and open a pull request into the development branch, so that CI
runs the replay, literature and sampler tests on them before they are merged:

    git checkout -b ref-2.2.10
    git add validation/references/ref-2.2.10
    git commit -m "Add the ref-2.2.10 reference fits (step 0.5b)"
    git push -u origin ref-2.2.10
    gh pr create --base dev-2.2.11 --title "Add the ref-2.2.10 reference fits"

Only the bundles are added: juliet's own output stays in the scratch folder, outside the repository.

The script fails a bundle over 1 MB or a reference over 15 MB, and prints the total of `validation/references/`
(budget 100 MB). A committed bundle is never regenerated in place: a rerun gets a new reference name.

## Reading the bundles

On any computer, after `git pull`:

    pytest tests/scientific        # replay, literature, synthetic truths and sampler checks; no fitting
    python validation/compare_references.py ref-2.2.10 ref-2.2.11

Each bundle has `summary.json` (medians and 68% intervals, lnZ, settings, seed, run time, versions, input checksums),
`posteriors.dat` and `priors.dat` as juliet writes them, `samples.npz` (up to 1000 posterior samples), `replay.npz`
(200 of them with their log-likelihoods, and the model at the median), `model.npz` (the median model, its 68% band and
components per instrument) and `plots/`. The runs with other samplers have light bundles: `summary.json`,
`posteriors.dat`, `priors.dat` and `samples.npz` only.

The tests that read them (`tests/scientific`):

| Test | Checks |
|---|---|
| `test_replay.py` | juliet gives the stored samples the same log-likelihood, and the same model at the median, as when the reference was made. |
| `test_tutorials.py` | The fits of K2-140, K2-32, TOI-141 and HATS-46 agree with the papers to 2σ. |
| `test_gaia4_fits.py` | The fits of Gaia-4 (R11a and R11b) agree with Yahalomi et al. (2026) to 2σ, with the mass of the planet too. |
| `test_synthetic_truth.py` | The fits of S1 to S6 and A1 contain the values they were made with, to 3σ. |
| `test_samplers.py` | Every sampler's fit of A1 matches its exact posterior and evidence. The other samplers' fits of R3, R4b, R5 and S2 (MultiNest: R3 and S2; UltraNest fits only A1) are compared with dynesty's, and a difference is a warning with the samplers' versions, not a failure. |

`compare_references.py` starts its report with the samplers' versions and the package versions that differ between
the two references. A dataset whose posterior moved with every sampler points at juliet or a model package; one that
moved with one sampler points at that sampler. Only the main fits fail the comparison; a run with another sampler that
moved is listed as a warning. juliet hands every sampler the same likelihood and prior transform
(`tests/contract/test_fit_likelihood.py` checks it), so a difference between samplers is how they sample: it is
recorded and followed from one reference to the next, and explaining it is for the samplers, not juliet's tests.
Bundles record each sampler's version (`summary.json`, `dependencies`), and the MultiNest library's when it came from
conda. CI checks the samplers on every PR too (`tests/sampler/test_analytic.py`, with the pinned
versions and with the latest).

dynesty runs on juliet 2.2.10 can't be seeded (juliet doesn't pass `rstate` on to dynesty's static sampler), so two
runs give different posteriors; `summary.json` records `seeded`. That is why the comparison thresholds come from the
repeat runs (step 0.5c):

    python validation/measure_thresholds.py --reference ref-2.2.10

compares each run's three repeats with one another and writes `THRESHOLDS.json` (each run's limits: its largest
repeat-to-repeat difference times a margin, never tighter than a floor) and `THRESHOLDS.md` (the measurements). Two
samplers' fits of a dataset agree when they differ by no more than the repeats of either one do. Within a posterior with
two peaks, a peak is compared only when both fits give it at least 10% of the weight; and the parameters in
`catalog.NOT_COMPARED` (a t0 whose prior is wider than the period, an undetected planet, a sign the data don't fix) are
left out, with the reason in the report.
