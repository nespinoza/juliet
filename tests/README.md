# juliet's tests

    pip install pytest pytest-cov
    pytest                            # everything fast: no sampler, no plots
    pytest --cov                      # with coverage
    pytest tests/sampler --run-sampler         # small real fits, in minutes

The old scripts that did real fits at import time are now in `examples/validation/`. They are useful to look at, but aren't tests.

## The layers

| Folder | What it checks | Runs |
|---|---|---|
| `unit/` | Single functions against scipy and closed forms. `test_gp_dense.py` checks every GP kernel against a dense calculation. | Always |
| `unit/test_orbits.py` | `juliet/orbits.py` against batman, radvel and an independent orbit; whose argument of periastron `omega` is. | Always |
| `unit/test_astrometry.py` | The model of the astrometry against an independent simulator (`support/astrometry.py`) and closed forms; what each parameter means; errors in the inputs. | Always |
| `engine/` | The orbit engine (`docs/dev/refactoring/orbit_engine.md`), that no model uses yet, against orbits solved with 40 digits: transits, eclipses and phase curves in ppm, RVs in m/s, astrometry in mas, and the light-travel delay in seconds. Also against batman, catwoman, radvel and today's juliet. The limits are in `engine/tolerances.py`. | Always |
| `engine/test_timing.py` | That the engine and today's codes calculate the same thing. With `--save-timing FILE`, also how long each one takes (`benchmarks/README.md`). | Always |
| `golden/` | Models, likelihoods and `evaluate` output at fixed parameters, against stored baselines. | Always |
| `contract/` | The evaluation matrix, state handling, public signatures and attributes, the functions `fit` hands to samplers, pickling, reading and writing files. Known bugs live here. | Always |
| `contract/test_astrometry_fits.py` | Fits with astrometry, alone and with other data, from the priors to the results. No sampler runs: `fit` reads a posterior that the test wrote. | Always |
| `contract/test_benchmark.py` | The likelihood benchmark (`benchmarks/README.md`) runs. How long the likelihood takes isn't tested. | Always |
| `contract/test_tutorial_replay.py` | Every Python block of the documentation, run in order with 50 live points. | `--run-tutorials` |
| `sampler/` | Each installed sampler recovers injected values, and finds the exact posterior and evidence of A1 (`test_analytic.py`; CI runs it with the pinned sampler versions and with the latest). | `--run-sampler` |
| `scientific/test_datasets.py` | The validation datasets load offline, match their sources, and (synthetic ones) juliet's model at the true values equals the generator's. | Every run |
| `scientific/test_replay.py` | For every reference bundle in `validation/references`: juliet's log-likelihood of the 200 stored posterior samples, and its model at the median, equal what juliet gave when the reference was made. | Every run; skips datasets without a bundle |
| `scientific/test_tutorials.py` | The reference fits against the literature (the juliet paper, the TOI-141 and HATS-46 papers), within 2σ. | Every run; skips datasets without a bundle |
| `scientific/test_synthetic_truth.py` | The reference fits of the synthetic datasets (S1 to S6, A1) contain their true values, within 3σ. | Every run; skips runs without a bundle |
| `scientific/test_samplers.py` | Every sampler's reference fit of A1 matches the exact posterior and evidence; the other samplers' fits of R3, R4b, R5 and S2 (MultiNest: R3 and S2; UltraNest fits only A1) agree with dynesty's. | Every run; skips runs without a bundle |

## What to do when a test fails

**A golden test fails.** Your change altered results. Unless that is what you meant to do, the change is very likely wrong, and the baseline right.

**A strict xfail reports `XPASS(strict)`.** A known bug no longer happens. If you fixed it on purpose, delete the marker. If you didn't, find out why it changed.

**`test_public_signatures_are_unchanged` fails.** If it's on purpose, run `python tests/contract/test_signatures.py` to update the snapshot. Adding a keyword at the end is safe. Removing, renaming or reordering breaks user scripts.

## Every PR has a category

| Category | Meaning | Rule |
|---|---|---|
| **A: pure refactor** | No numerical change | Baselines and xfails untouched. |
| **B: crash to working** | Something that raised now works | Remove the matching xfail. No previously valid output changes. |
| **C: science change** | Valid inputs give different numbers | Separate PR, maintainer's approval, a "Changed results" entry in `CHANGELOG.md`, and a regenerated baseline with the reason. |

## Updating baselines

Only for category C, or for a configuration you just added:

    JULIET_GOLDEN_REASON="Why these numbers changed" pytest tests/golden --update-golden -k "test_against_baseline and <id>"

Without a reason, this refuses to run. The reason, commit, date and dependency versions are added to `golden/CHANGES.md`, and CI fails if `golden/data/` changes without an entry there. Review the diff of what you regenerated, and limit it with `-k` to what should change.

## Adding a capability

1. Add a configuration to `golden/configs.py`. It's only data: an id, a data builder, parameters and options.
2. Generate its baseline as above. Check by some independent means that the numbers are right, because from then on they define correct.
3. If it has a closed form, add a unit test too.
4. If some `evaluate` route doesn't work, leave it out of the configuration's `ops`, and add a strict xfail in `contract/test_known_bugs.py`.

## Tolerances

They're all in `golden/tolerances.py`: `1e-8` absolute on log-likelihoods, `1e-10` relative on arrays, plus an absolute `1e-12` and `1e-9` of the array's largest value for its elements near zero. catwoman configurations get `1e-8` relative on arrays and `1e-6` on log-likelihoods.

They were measured, comparing all baselines with fresh runs on one macOS machine:

| Environment | Largest log-likelihood difference | Largest relative array difference |
|---|---:|---:|
| Same environment, repeated | 0 | 0 |
| Python 3.13, radvel 1.6.6 | 0 | 0 |
| Python 3.9, numpy 1.24, scipy 1.10, batman 2.4.9, radvel 1.4.11, george 0.4.0, celerite 0.4.2 | `2e-8` (on a value of `-8e6`) | `3e-13` |

The relative tolerance of `1e-13` on log-likelihoods exists for that `-8e6` case. 

The first CI runs (PR #139, Linux x86-64 against baselines made on macOS arm64) gave two differences, and the tolerances above were widened for them only:

| Where | Difference | Tolerance now |
|---|---:|---:|
| catwoman light curves (it integrates numerically) | `7e-10` relative | `1e-8` |
| catwoman log-likelihood | up to `1.2e-7` relative (`1.7e-4` on `-1376`, supersampled case) | `1e-6` |
| Near-zero elements of a celerite prediction (`gp_rv_global_CeleriteQPKernel`) | `1.4e-10`, which is `1.5e-11` of the array's largest value | `1e-9` of the largest value |

The celerite difference appears on some Linux runners and not others with the same Python and packages, so it follows the runner's CPU.

## The references of the orbit engine

`engine/data/references.npz` has the 40-digit orbits, rounded to double precision. `python tests/engine/make_references.py` makes it again in a few seconds, and needs mpmath. The tests don't.

## Fits without a sampler

Most contract tests need a finished fit but not a sampler. `contract/helpers.py` has `fit_without_sampling`, which writes a results file as juliet does and lets `fit()` read it. One thing to know:

- A test that leaves result files in its working directory fails, because a fit without `out_folder` reads whatever results it finds there. Always pass `out_folder`. The few tests that check this behaviour are marked `writes_to_cwd`.

## Saving and reloading a dataset

`load(out_folder=...)` writes data with ten decimals, so `load(input_folder=...)` gives a slightly different dataset. Measured over the golden configurations (`contract/test_file_round_trip.py`):

| Data | Largest change in the log-likelihood |
|---|---:|
| Photometry | `2e-5` (and `3e-4` on a log-likelihood of `-8e6`) |
| Photometry and RVs | `9e-5` |
| RVs | `2e-9` |

`ld_laws`, the supersampling arguments and `matern_eps` aren't written, so they must be given again when reloading (a strict xfail, documented in the docstring of `load`; saving them is left for 3.0). If the folder has results made with others, `fit` raises an error (`contract/test_stale_results.py`).

## Tutorials

`pytest --run-tutorials` runs the code blocks of `docs/user/quicktest.rst` and `docs/tutorials/*.rst`, about ten minutes. Fits are forced to dynesty with 50 live points, so this checks that the documented calls work, not their numbers. The TESS light curves the pages download from MAST are read from their text copies in `validation/data` instead, so nothing uses the network. A CI job runs these on every pull request. Blocks that fail today are listed with reasons in `FAILING`, in `contract/test_tutorial_replay.py`. To see what one page does:

    python tests/contract/tutorial_replay.py docs/tutorials/rvfits.rst

## Validation data

`validation/data` holds every dataset of the scientific validation: the paper's K2 systems, the tutorials' data, the TESS light curves the tutorials download (as text, made by `validation/make_tess_data.py`), and synthetic datasets with known truth (made by `validation/make_synthetic_data.py`). `validation/catalog.py` gives the `juliet.load` arguments for each, by the IDs of section 5 of the refactoring plan; the tests import it as `scientific.datasets`:

    from scientific.datasets import DATASETS, arguments
    load_kwargs, fit_kwargs = arguments('R8a')     # TOI-141 RVs with a global GP

To change a synthetic dataset, edit the script, rerun it and commit the files; `test_datasets.py` fails if the stored files and the script disagree.

## Reference fits

The full fits of every dataset run on a server with `validation/run_reference.py`, and come back as small bundles in `validation/references/<reference>/<dataset>/` (posterior samples, log-likelihoods, models, plots). `validation/README.md` has the commands. The tests above read the bundles and never fit; `validation/compare_references.py` compares two references. To try the tests on bundles made elsewhere, for example by `run_reference.py --quick`, point `JULIET_REFERENCES` at their folder.

## Samplers

These tests allow 5 posterior standard deviations from the true values. Measured on this problem, without seeds (before 2.2.11, juliet didn't pass them on to dynesty: issue #138):

| Sampler | Runs | Failures | Largest offset |
|---|---:|---:|---:|
| `dynesty` | 40 | 0 | 0.87σ |
| `dynamic_dynesty` | 5 | 0 | 0.72σ |
| `ultranest` | 3 | 0 | 0.72σ |
| `emcee` | 5 | 0 | 0.83σ |
| `multinest` | 5 | 0 | 0.83σ |

MultiNest has a limit on the length of its paths, and going over it stops the whole process with a Fortran error, so its test uses a short relative folder.

## Optional packages

catwoman and kelp configurations are skipped when the package is missing. A kelp baseline hasn't been generated yet, because no installable kelp was available when these were made: run the update command above with kelp installed for the four `lc_kelp_*` configurations. Their parameters haven't been tried, so they may need adjusting.
