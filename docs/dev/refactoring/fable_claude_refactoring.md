# juliet refactoring plan (Fable review)

Written 2026-11-24 against `dev` at `986724e` (juliet 2.2.11 in preparation) and the unpushed branch `tests/framework` (`69f2634`, `8399ef6`). It reviews `claude_refactoring.md` (the "Opus plan"), proposes changes, and gives a step-by-step plan that another model can execute one step at a time. No code was changed to write it.

Evidence labels used below: **[ran]** I executed it here, **[read]** from reading the code, **[issue]** from GitHub, **[Opus]** taken from the Opus plan and not re-verified.

---

## 0. Summary

**The Opus plan is a good diagnosis and a good test design, and I would keep most of it.** Its test suite exists and works: `pytest` gave 442 passed, 69 strict xfails and 23 skipped in 17 s here **[ran]**. Its plan for the refactor itself needs five changes:

1. **Fix first, then refactor.** The Opus plan spreads the bug fixes through the refactor: multi-planet TTVs wait for its step 3B, dynesty keywords for 5A, the missing `return` for step 4. I move every fix that can be made surgically into one legacy release, 2.2.11, before any restructuring. That is the order you asked for, and it gives users the fixes without exposing them to refactoring risk.
2. **Make the scientific validation real before touching anything.** The scientific layer has never run and has no stored baseline. It covers two systems, and none of the datasets in the docs. I add reference fits on the code users run today, and a deterministic "posterior replay" test that brings those real datasets into the fast suite.
3. **Reorder the refactor by dependency.** The Opus plan rewrites evaluation (its 2B) while `generate_lc_model` is still a 1052-line method reading everything from `self`. I refactor the forward models into pure functions first. Stateless evaluation then becomes a small step instead of the riskiest one.
4. **Add the seam that astrometry needs.** The Opus design keeps the light-curve/RV dichotomy. A third data type would mean a third copy of everything. I add a "data kind" abstraction, a shared orbit layer and a likelihood built from terms, so astrometry is a plug-in.
5. **Plan the plotting suite.** It isn't in the Opus plan. It depends on structured evaluation results and derived parameters, so I schedule those earlier and add a plotting phase.

**Full code review (2026-11-24, second pass).** I have now read every line of `juliet/fit.py`, `juliet/utils.py` and the packaging files, and probed what looked wrong. The architecture and the order of the phases stand. The review adds eleven defects that neither plan had (section 2.6), six of which return wrong results without any error, and it changes twelve steps and adds one, 1.7b (listed at the end of section 2.6).

**Fastest route to astrometry.** Gaia DR4 is out (2 December 2026) and the full refactor is not. juliet already has an `extra_loglikelihood` hook that receives every sampled parameter. Once its `NameError` is fixed (step 1.4), an astrometric likelihood written as a standalone module can be mixed with transits and RVs on the legacy code. Step 9.0 does this, and step 9.2 later promotes the same code to a first-class data type. **Decided (2026-12-26):** step 9.0 comes right after step 2.1, includes fits of astrometry alone, and is released as 2.3.0 before the rest of the refactor.

**Confirmed by the maintainer (2026-11-24).** Existing usage must keep working: every existing script, prior file, input folder and output folder keeps working, and anything new is added alongside. The fixes ship as 2.2.11 from a `dev-2.2.11` branch, the refactor is 3.0 on its own branch cut from 2.2.11, and the reference fits run on the maintainer's server and come back as lightweight bundles (sections 4 and 5.5).

---

## 1. What must not break

juliet (Espinoza, Kossakowski & Brahm 2019) fits transits and RVs jointly and compares models with Bayesian evidences. Users drive it through prior names (`r1_p1`, `q1_TESS`, `GP_sigma_HARPS`) and a small set of calls. That surface is the compatibility contract:

| Surface | Examples | How it is protected |
|---|---|---|
| Calls and signatures | `juliet.load(...)`, `dataset.fit(...)`, `results.lc.evaluate(...)`, `juliet.utils.*` | Signature snapshot (exists) |
| Prior names and prior files | Every name family, `priors.dat`, mixed case distributions | Parser snapshots (step 6.1) |
| Input and output folders | `lc.dat`, `rvs.dat`, `GP_*_regressors.dat`, `posteriors.dat`, `*posteriors.pkl` | Persistence tests (exist), round trip (step 0.3) |
| Attributes that tutorials read | `dataset.times_lc`, `results.posteriors['posterior_samples']`, `results.lc.model[inst]['deterministic']` | Attribute snapshot and tutorial replay (step 0.3) |
| Numbers | Likelihoods, models, GP predictions, posteriors, evidences | Golden baselines (exist), scientific suite (steps 0.4, 0.5) |
| Running in parallel | `nthreads=`, MPI with MultiNest | Pickling and pool tests (step 0.3) |

Two facts about the current code make the contract easier to keep than it looks **[read]**:

- **The result pickle holds a plain dictionary,** not juliet objects. Moving classes between modules can't break old `posteriors.pkl` files. The raw dynesty and UltraNest objects stored inside it depend on those packages' versions, which is outside juliet's control.
- **`results` is the `fit` object itself.** `results.lc` and `results.rv` are `model` objects. Any new results API has to be reachable from those same objects.

---

## 2. Review of the Opus plan

### 2.1 What I checked

| Claim in the Opus plan | Check | Result |
|---|---|---|
| The suite passes in about 21 s | Ran `pytest` in the `transitspectroscopy` conda environment | 442 passed, 69 xfailed, 23 skipped, 17 s. The 6 extra skips are catwoman, which isn't installed in this environment. |
| 132 baselines | Counted configurations and files | 136 configurations, 132 with a stored baseline. The other 4 are kelp placeholders. |
| Baseline environment is pinned | Compared `pip list` with `tests/requirements-pinned.txt` | Not reproducible as recorded: catwoman is absent here, and celerite reports version `0.0.0` |
| The same, in a clean environment (step 0.2) | Built a fresh Python 3.12 virtual environment from the pinned file alone | Every stored baseline reproduces: 453 passed, 71 xfailed, 18 skipped. One package was missing from the file, `setuptools` (now added). The `0.0.0` was a quirk of the conda environment, not of the pins. |
| `evaluate_model` rewrites model state | Read the function | Confirmed. It rebuilds batman objects, narrows `self.inames`, and swaps times and indexes back and forth. |
| The result pickle and prior parsing | Read `fit.__init__`, `readpriors`, `generate_datadict` | See 2.4 for what I found beyond the Opus plan |
| The whole package | Second pass: read all of `fit.py` (5782 lines) and `utils.py` (1265), and ran probes in a scratch directory | See 2.6 |
| Open issues | Read the 38 open issues and PRs (the first 1100 characters of each, without comments), and the titles of the closed ones | The Opus themes hold. Section 2.5 adds the pitfalls I'd draw from them. |

I did not re-run the Opus probes behind its **[ran]** findings. I treat them as correct, because the strict xfails in the suite encode them and those xfails behave as recorded.

### 2.2 What to keep unchanged

- **The A/B/C rule:** every PR is a pure refactor, a crash fix, or a science change, and never two at once.
- **Known bugs as strict xfails,** so a fix can't land unnoticed.
- **The dense-matrix check of every GP kernel.** It found two real kernel bugs.
- **"Conventions that differ from the docs are frozen, not fixed"** (`GP_sigma`, `GP_timescale`, `GP_alpha`).
- **Measured tolerances and deliberate-break testing** of the safety net.
- **The acceptance tests it proposes:** Nautilus (#95) for the sampler interface, and PRs #134 and #114 for the forward-model interface.
- **Its list of open decisions** (its section 6). My recommendations match on all eight.

### 2.3 What I would change

| # | Opus plan | Problem | Change |
|---|---|---|---|
| 1 | Bug fixes are interleaved with refactor steps (TTVs at 3B, dynesty at 5A, likelihood crashes at 4). | Users wait for fixes behind unrelated restructuring, and each fix lands on freshly moved code. | Phase 1: all surgical fixes on legacy code, released as 2.2.11. |
| 2 | The scientific layer is two K2 systems, never run, with no stored baseline. Its thresholds (2σ, 1σ) are guesses. | The "before" half of before/after doesn't exist. | Steps 0.4 and 0.5: nine real-data fits from the paper and the docs, synthetic truth-recovery fits, thresholds calibrated from repeat runs, references captured on the code users run today. |
| 3 | Stateless evaluation (2B) comes before the forward-model refactor (3A). | 2B must build models at new times while `generate_lc_model` still reads times, batman objects and regressors from `self`. It either hides a rewrite of 3A or adds a workaround that 3A discards. It is the largest and riskiest step, in one prompt. | Phases 4 then 5: pure forward models first. The cheap evaluation crashes are patched in step 1.5 so users aren't kept waiting. |
| 4 | New kernel and signal classes (2A, 3A) are written against the legacy flag dictionaries, and the single parameter system arrives in step 4. | Components get written twice: once against string-built names, once against `ModelConfig`. | Step 2.2: a frozen `ModelSpec` built from the legacy dictionaries, which every new component consumes. Phase 6 only replaces how it is built. |
| 5 | The design is "LC and RV share code". | Nothing lets a third data type join. Astrometry would add `t_astrometry`, a third `model` branch and a third evaluation path. | Section 3: data kinds, likelihood terms and a shared orbit layer. |
| 6 | Plotting: "fix or remove `plots.py`". | No plotting suite, and its prerequisites (component samples for #40 and #56, derived parameters for #21, #61 and #115) come late. | Step 5.3 delivers the prerequisites. Phase 8 builds the suite. |
| 7 | Release plan: a checkpoint after 2B, CI on pushes to `master` only. | No maintenance branch and no way to try the refactor without it being the default `pip install`. | Section 4: 2.2.x maintenance branch, 3.0 pre-releases, CI on `dev`. |
| 8 | Tutorials are replayed in the last step (5B, item 6). | The tutorials are the clearest statement of what users do. They should guard the whole refactor. | Step 0.3. |
| 9 | Prompts are large. 1A to 1C ran as one session and one commit, against the plan's own rule. | Steps like 2B, 3A and 4 are too big to review. | About 35 smaller steps, each one PR. |

### 2.4 What I found that the Opus plan doesn't mention

| Finding | Evidence |
|---|---|
| **Distribution names are lower-cased in some places and not in others.** `set_prior_transform` compares the raw string with `'jeffreys'` and `'loguniform'`. `fit.__init__` compares the raw string with `'fixed'` when building `paramnames`, in the emcee and zeus starting points, and when mapping samples back to names. `model.set_posterior_samples` and `evaluate_model` do the same. | **[read]**, 9 sites. A dictionary prior with `'Fixed'` or `'LogUniform'` is likely to be mishandled. Prior files are safe, because `readpriors` lower-cases them. This is a second cause behind #94. Step 1.6 tests it before fixing. |
| **The likelihood must stay picklable.** `nthreads` hands `self.loglike` to a `multiprocessing` pool, so the whole `fit` object, with its batman and GP objects, is pickled. | **[read]**. No test covers it, and #87 and #105 show it has broken before. Step 0.3. |
| **`extra_loglikelihood` is a ready-made extension point.** Parameters that no light-curve or RV model uses are still sampled and passed to it. | **[read]**. It currently raises `NameError` **[Opus]**. Step 9.0 uses it for astrometry. |
| **`convert_time` only converts to UTC.** Any other target scale returns the input unchanged. | **[read]**. It matters for astrometry, where Gaia epochs are barycentric TCB. |
| ~~No `baseline-2.2.11` tag exists~~ **Corrected in step 0.1:** both tags exist. `v.2.2.10` is on `01836b5` (also on `origin`), and `baseline-2.2.11` is a local tag on `986724e`. My first check read a list sorted as text, where `v.2.2.10` sorts before `v.2.2.5`. | **[ran]** `git tag --sort=creatordate` |
| **Golden tests don't go through `fit.loglike`.** They call `model.generate` and `get_log_likelihood` directly. | **[read]**, from the test layout. The unit-cube to likelihood path, with its `-1e101` returns and period-ordering check, is covered only by the slow sampler tests. Step 0.3. |

### 2.5 Pitfalls from the issue tracker

These recur across the tracker and should shape the design, not only the bug list.

- **Evaluation is where users get hurt most.** Thirteen issues over six years (#13, #33, #42, #43, #46, #51, #57, #121, #125, #128, #132, and the component issues #40 and #56) are all "I fitted fine, then `evaluate` failed or returned something I didn't expect". Each fix was local, and the next combination broke.
- **Silent wrong answers are worse than crashes.** #135 (TTVs), #138 (dynesty keywords) and #54 (period order ending a run after one iteration) all ran without an error. New code should warn loudly when a parameter or keyword has no effect.
- **Everything is inferred from names, and names collide.** #2 and #29 are instrument names clashing with tokens. #116, #30 and #45 look like parametrization confusion, judging by their titles. A `describe()` that prints what juliet understood would have answered most of them.
- **Each new feature multiplies code paths.** TTVs (#81, #82, #97, #110, #111), eclipses (#44, #73) and phase curves (#131) each needed follow-up fixes, because every feature touches four copies of the light-curve code plus `evaluate_model`.
- **Samplers and parallelism break with upstream releases** (#71, #74, #105, #107, #109, #138). CI needs a job on the latest dependencies. The Opus plan has one, and it must be watched.
- **Users want derived quantities and plots** (#21, #27, #61, #115). These are cheap once the orbit functions and structured results exist.
- **GP hyperparameters shared across data types** (#35) is the same need astrometry has: one physical quantity constrained by different kinds of data.

### 2.6 Findings from the full code review

Each row was checked against the Opus plan, this plan and the test suite, and none of them covers it. **[ran]** means a probe reproduced it on the current branch, and **[read]** means it follows from the code.

**Wrong results with no error:**

| Finding | Evidence | Step |
|---|---|---|
| **A fit without `out_folder` reads and writes its results in the current directory.** `fit.__init__` sets `out_folder` to `os.getcwd()` and loads `<prefix>posteriors.pkl` if one is there. A second fit of different data in the same directory returns the first fit's posterior. | **[ran]**: two RV datasets, the second returned the first's samples and printed only "Detected dynesty sampler output files". 18 of the 27 `juliet.load(` calls in the docs have no `out_folder`. In the code since 2020. | 1.7b |
| **The same happens inside an `out_folder`:** `load.save()` never overwrites `lc.dat`, `rvs.dat` or `priors.dat`, and `fit` never overwrites the pickle or `posteriors.dat`. Changing the priors and rerunning into the same folder returns the old fit. | **[read]** `fit.py:1086–1140`, `1924`, `2483` | 1.7b |
| **`evaluate()` returns zeros when the posterior has fewer than `nsamples` (default 1000) samples.** The output array is allocated with `nsamples` rows, only the available samples are filled, and the median is taken over all rows. | **[ran]**: 400 emcee samples gave an all-zero model and a 68% band 70 times too wide. `all_samples=True` is correct, and the Opus matrix always uses it, which is why it was missed. | 1.5 |
| **`inc_p1` in `posteriors.dat` is wrong when one of `ecc`, `omega` is free and the other fixed.** The fixed or free `omega` is used in degrees inside `np.sin`. | **[ran]**: true 87.62°, written 88.28°. The branch was added in 2.2.8. | 1.6 |
| **An instrument name containing `_` silently loses its transit.** Name matching splits on `_`, so `q1_LCO_i` never matches instrument `LCO_i`. | **[ran]**: `TransitFit` is `False` and no error is raised at `load`. Issue #2 (2019) is closed but the behaviour remains. | 1.7 |
| **The `Exponential` prior is a Gamma distribution.** `transform_exponential` calls `gamma.ppf(x, a)`: shape `a`, scale 1. It is exponential only for `a = 1`. It also returns a one-element array, which numpy is deprecating as a scalar. | **[ran]**: hyperparameter 2 gives a median of 1.68, where an exponential of rate 2 gives 0.35. | 1.6, D12 |

**Crashes:**

| Finding | Evidence | Step |
|---|---|---|
| **Capitalised distribution names in a prior dictionary crash** (confirms 2.4). `'Fixed'` gives `IndexError`, `'LogUniform'` gives `KeyError`. | **[ran]** | 1.6 |
| **A blank line in a prior file crashes `readpriors`** with "not enough values to unpack". | **[ran]** | 1.6 |
| **`ld_laws='TESS-S1-quadratic,...'` crashes** for instrument names containing `-`, because the string is split on `-`. | **[ran]** | 1.7 |
| **`load.save()` copies files with `os.system('cp ...')`.** It fails on Windows and on paths with spaces, without raising. | **[read]** `fit.py:1088–1131`. #133 shows there are Windows users. | 1.7 |
| **`from juliet import *` fails,** because `__all__` lists `plots`, which can't be imported. | **[ran]** | 1.7 |
| Smaller ones, to record as strict xfails in step 6.1 and fix in 6.4: `LMlceparamfile` with array inputs (`NameError`); reading an old pickle with `sigma_w_rv_*` names (`fit` has no `sigmaw_iname`); `nthreads=1` with emcee (`Pool(0)`); `r1, r2` together with catwoman (`p1` undefined); the period-order check tests `'truncated normal'`, which never matches `'truncatednormal'`. | **[read]** | 6.1, 6.4 |

**Facts that constrain the refactor:**

- **`fit.py` gets `pickle` from `from .utils import *`.** It has no `import pickle` of its own. Giving `utils` an `__all__`, or splitting it, breaks saving results. The same star import puts `juliet.pickle`, `juliet.np`, `juliet.beta`, `juliet.os` and every `utils` function in the top-level namespace. **[ran]**
- **The likelihood rebuilds batman objects on every call in two modes:** TTVs (one `init_batman` per planet with TTVs, per instrument) and `light_travel_delay` (one per planet per instrument). The times depend on the sampled parameters, so a cache keyed by the time array can't help. **[read]** `fit.py:3917–3935`, `4229–4261`.
- **The `T` parametrization writes derived `P_p1` and `t0_p1` into `posterior_samples`, and `evaluate` then reads them from there.** A user-supplied `parameter_values` without them fails. The `dt` parametrization writes derived `T_p1_<inst>_<n>` samples. So `posterior_samples` already mixes sampled and derived quantities, plus `unnamed` and `loglike`. **[read]** `fit.py:2304–2362`, `3574`.
- **`posterior_samples['loglike']` is already stored** for every posterior sample, recomputed serially after sampling. The replay test needs nothing new from juliet.
- **The default sampler depends on the machine:** `multinest` when pymultinest imports, `dynesty` otherwise. A script with no `sampler=` gives different samplers on a laptop and on a server.
- **dynesty runs on 2.2.10 can't be seeded.** Because of #138 no keyword reaches dynesty, including `rstate`, and dynesty 2 draws from its own unseeded generator.
- **The model description is spread over `load` and `fit`:** `pl`, `pu`, `ecclim`, `ta`, `light_travel_delay`, `stellar_radius`, `stellar_teff` and the seven kelp options are `fit` arguments. `matern_eps`, `george_hodlr`, supersampling, `ld_laws`, `non_linear_functions` and `extra_loglikelihood` are `load` arguments. The last two hold user callables, and neither is documented outside the CHANGELOG.
- **`mag_to_flux`, `lctimedef` and `rvtimedef` are accepted by `load` and never used.** **[read]**
- **The astrometry bridge has three limits** that step 9.0 must state: `load` refuses to run without photometry or RVs; a planet seen only by astrometry (no `K_pN`, `r1_pN` or `b_pN`) isn't counted, so the period-order check ignores it; and the extra likelihood must be picklable for `nthreads`, so it must be a module-level class and not a closure. **Step 9.0 removed the first two:** an extra likelihood can be the only data, and the class checks the order of the periods itself. It is a module-level class.

**What this changes in the plan:**

| Step | Change |
|---|---|
| 0.3 | Tests for the rows above as strict xfails. Every test and tutorial replay runs in a temporary working directory with an explicit `out_folder`. The round-trip test compares to the ten decimals that `save_data` writes. |
| 0.5a | The harness passes `sampler=` explicitly, always sets `out_folder`, evaluates with `all_samples=True`, reads `loglike` from the pickle, and records that 2.2.10 dynesty runs are unseeded. |
| 0.6 | Two more benchmark configurations: TTVs and light-travel delay. |
| 1.5 | New item: the `nsamples` fix. |
| 1.6 | New items: `inc` in `posteriors.dat`, blank lines in prior files, the `Exponential` prior (decision D12). |
| 1.7 | New items: file copies without the shell, warnings for instrument names with `_` or `-`, an explicit `import pickle`. |
| 1.7b | New step: guard against stale results (decision D11). |
| 2.2 | The spec also carries the `fit`-time options, the kelp options and the user callables. |
| 4.4 | The cache rule excludes the TTV and light-travel paths. |
| 5.1, 5.3 | The predictor reproduces the derived `P`, `t0` of the `T` parametrization. `derived_samples()` includes the quantities `fit` already derives. |
| 9.0 | The three limits of the bridge. |

---

## 3. Target architecture

The principle is a **strangler refactor**: `juliet.load`, `juliet.fit`, `juliet.model`, `juliet.gaussian_process` and `juliet.utils` stay as the public face, with the same attributes. Their bodies move, piece by piece, into small modules that the old classes call.

```text
juliet/
  __init__.py     load, fit, model, gaussian_process, utils: unchanged public names
  fit.py          thin legacy classes that delegate (shrinks over time)
  spec.py         ModelSpec: frozen description of the model (what was parsed)
  parameters.py   prior-name grammar → ModelSpec; priors and transforms
  orbits.py       parametrizations and Kepler geometry, shared by every data kind
  data.py         InstrumentData, DataKind registry
  models/         photometry.py, radial_velocity.py, phase_curves.py, astrometry.py
  noise/          kernels.py, models.py
  likelihood.py   Likelihood = sum of terms; picklable
  predict.py      stateless evaluation
  results.py      ModelEvaluation, derived parameters
  samplers/       one adapter per sampler
  io.py           reading and writing files and pickles
  plots/          data.py (arrays), draw.py (matplotlib)
```

### 3.1 The five ideas

**1. `ModelSpec` is the only description of the model.** It is a frozen dataclass tree: data kinds, instruments, planets, which signal components each instrument has, which sampled name feeds each physical quantity (so `q1_TESS_LCOGT` is resolved once), the noise model and its bindings, and the global options (`pl`, `pu`, `ecclim`, `ta`, light-travel delay). No other module splits a parameter name. It is first built from today's `lc_options`, `rv_options` and `*_iname` dictionaries (step 2.2) and later directly from the grammar (step 6.2).

**2. Forward models are pure functions of `(spec, params, times, regressors, cache)`.** They never read times from an object. The cache holds batman and catwoman objects keyed by instrument and time array, so the likelihood path keeps today's speed. This is what makes evaluation at new times trivial.

**3. A data kind is a plug-in.** Photometry and RVs become two entries in a registry. Each declares its data columns, its parameter families, its forward model, the unit of its jitter and its default noise model. `fit.loglike` becomes a sum over registered terms plus `extra_loglikelihood`. Astrometry is a third entry.

**4. Orbits are shared.** `orbits.py` owns every conversion (`r1,r2 → b,p`; `rho → a`; the three eccentricity forms; inclination; `t0 ↔` periastron time). Photometry, RVs, `writepp`, derived parameters and astrometry all call it. One planet has one set of orbital elements, however many data kinds see it.

**5. Evaluation returns a structure, and plotting consumes only that.** `evaluate_full()` returns a `ModelEvaluation`: median, quantiles, optional samples, and named components (each planet, GP, linear model, non-linear model, trend). The existing `evaluate()` tuples are views of it. Plot functions take a `ModelEvaluation` and never touch model internals.

### 3.2 What astrometry needs from this design

These are design constraints to respect from phase 2 on, so astrometry doesn't force a second refactor.

| Need | Consequence |
|---|---|
| **Data with extra columns per point.** Gaia epoch astrometry is a 1-D along-scan measurement with a scan angle and a parallax factor per epoch. Relative astrometry has two coordinates and a correlation. | `InstrumentData` carries named auxiliary columns, not only `t, y, yerr`. |
| **System-level parameters** that belong to no planet and no instrument: parallax, proper motion, position offsets. | The grammar has a "system" family. Today only `rho`, `rv_slope` and similar behave this way. |
| **Orbital elements that transits and RVs don't need:** longitude of the ascending node, inclination over 0–180°, photocentre semi-major axis. | The orbit layer accepts them, and detects conflicts such as `b_p1` together with an inclination. |
| **Couplings between data kinds:** `K`, the astrometric semi-major axis, parallax and inclination are tied by geometry. | Decide whether juliet samples them independently or through masses (decision D4). The spec must be able to express a derived binding. |
| **A pinned ω convention.** juliet passes the same `omega_p1` to batman and radvel. Astrometry makes the orientation observable. | Step 2.1 adds a test that pins the convention on both paths before anything depends on it. |
| **Time scales.** Gaia epochs are barycentric TCB. | `convert_time` must really convert (see 2.4). |
| **A name for the node.** `omega_p1` exists, and `Omega_p1` differs only by case. | **Decided (2026-12-26):** `Omega_p1` (decision D4). Names are case-sensitive, and juliet warns about an `Omega_p1` without astrometry. |

### 3.3 What the plotting suite needs

- **Structured components with samples** (step 5.3), so a phased plot of planet 2 can subtract everything else with correct uncertainties (#40, #56).
- **Derived-parameter samples** (step 5.3) for corner plots and tables (#21, #61, #115).
- **Compute separated from drawing:** `juliet.plots.data` returns arrays (phased, binned, residuals, O−C), and `juliet.plots.draw` only draws. The arrays can be tested exactly, and the drawing only needs smoke tests.
- **matplotlib stays optional.** Importing juliet must not import it.

---

## 4. Branching and releases

**Current state.** `origin/master` is 2.2.10 (`01836b5`). `origin/dev` is one commit ahead (`986724e`). `tests/framework` is `dev` plus two unpushed commits, so it branches from `dev` cleanly. Your local `master` is 89 commits behind `origin/master` and should be fast-forwarded.

```text
master       2.2.10 ───────────────────────────── 2.2.11 ──────────── 2.3.0 ────────────────────────── 3.0.0
                                                    ↑ (3) tag v2.2.11   ↑                                ↑
dev          986724e ─────────────────────────── merge ────────────── merge ─ later 2.x fixes ──┐        │
               │                                  ↑ (2)                 ↑                       │        │
dev-2.2.11     └─ phase 0 ─ phase 1 ─ tested (1) ─┘                     │                       ↓        │
                                                                        │               (merged forward) │
dev-3.0                               (cut from v2.2.11) ─ 2.1 ─ 9.0 ───┴─ phases 2–7 (3.0.0a1 … rc1) ───┴─ phases 8–9 (3.1)
```

**Rules:**

- **Phases 0 and 1 happen on `dev-2.2.11`,** cut from `dev` at `986724e`. One step, one branch, one PR into `dev-2.2.11`. Step branches are named `<phase>/<short-name>`, such as `p1/ttv-multiplanet`. Every PR states its category and passes CI.
- **2.2.11 moves through three gates:**
  1. `dev-2.2.11` passes the code suite and the scientific suite (step 1.8).
  2. It merges into `dev`, and the suites run again there.
  3. `dev` merges into `master`, which is tagged `v.2.2.11` and published.
- **`master` only receives releases.**
- **The refactor lives on `dev-3.0`,** cut from the `v.2.2.11` tag. Phases 2 to 9 are PRs into `dev-3.0`. It merges into `dev`, and then `master`, only for the 3.0.0 release, with one exception.
- **The exception is 2.3.0 (decided on 2026-12-26):** the astrometry of step 9.0, right after step 2.1. At that point the package on `dev-3.0` differs from 2.2.11 only by those two steps, and step 2.1 changes no results. So it merges into `dev`, with the version 2.3.0, and then into `master`, through the same gates as 2.2.11. The refactor continues on `dev-3.0` after it.
- **`dev` stays the 2.x line until 3.0.0.** A bug found after a release is fixed on `dev`, released from `master` as the next 2.x version, and merged forward into `dev-3.0` in the same week, so the two lines never drift.
- **The refactor ships as 3.0 pre-releases** (`3.0.0a1`, and so on), tagged on `dev-3.0`, which pip installs only with `--pre`. Default installs stay on 2.x until the scientific suite passes on a release candidate and volunteers have tried it.
- **The public API doesn't change in 3.0.** The major version signals that the internals are new, and it gives room for the few approved result changes.
- **Golden baselines change only in category C PRs,** with the reason recorded. This rule already exists.

---

## 5. Validation strategy

Two suites answer two different questions.

| | Code validation | Scientific validation |
|---|---|---|
| Question | Did any number or behavior change? | Do fits of data with known answers still give those answers? |
| Layers | Unit, golden, contract (exist), plus the additions in step 0.3 | Posterior replay, synthetic recovery, reference fits |
| When | Every PR, in seconds | Replay on every PR. Fits at each milestone and before each release. |

### 5.1 Real datasets

All of these are already used by the paper or the docs. Three need a TESS file from MAST, which step 0.4 stores locally so tests never use the network.

| ID | System and data | Source | What it exercises |
|---|---|---|---|
| R1 | K2-140: K2 + LCOGT photometry, CORALIE + HARPS + FIES RVs | Paper Table 8, `tutorial1/` | Joint fit, supersampling, two limb-darkening laws |
| R2 | K2-32: K2 photometry with GP, HIRES + HARPS + PFS RVs | Paper Table 10, `tutorial2/` | Three planets, `rho`, celerite GP. The GP values in Table 10 are not a target (the Opus caveat stands). |
| R3 | TOI-141: TESS transit | `quicktest.rst` | Simplest transit, input and output folders |
| R4 | TOI-141: RVs with 1, 2 and 3 planets, and a linear trend | `rvfits.rst` | RV-only fits. The ordering of the evidences tests `lnZ`. |
| R5 | TOI-141: TESS + RVs | `jointfits.rst` | Joint fit, `return_components` |
| R6 | HATS-46: TESS, and LCOGT + SWOPE | `transitfits.rst`, Brahm et al. 2017 | Multi-instrument photometry, other limb-darkening laws |
| R7 | HATS-46: TESS with a Matérn GP | `gps.rst` | Per-instrument photometric GP |
| R8 | TOI-141 RVs with a GP, global and per-instrument | `gps.rst`, `GP_regressors_rv*.dat` | The global RV path that fails most in the issues |
| R9 | CHAT light curve with linear regressors; the TTV tutorial | `linearmodels.rst`, `ttvs.rst` | Linear models, TTVs on real data |

### 5.2 Synthetic datasets with known truth

One small simulated dataset per mode that no real dataset covers. Each is generated from fixed seeds by a script in the repository.

- Two-planet TTVs, in both the `dt` and `T` parametrizations
- Eclipse and phase curve, with and without light-travel delay
- Global photometric GP over two instruments
- RVs with a quadratic trend, a linear model and shared jitter
- catwoman, when installed
- One problem per sampler (dynesty, dynamic dynesty, UltraNest, emcee, MultiNest), reusing `tests/sampler`

### 5.3 Three kinds of scientific test

**Posterior replay (every PR, deterministic).** For each reference fit, the bundle (section 5.5) holds 200 posterior samples and the log-likelihood juliet gave each one. The test rebuilds the dataset and model, recomputes the log-likelihood at those samples, and requires agreement to the golden tolerance. It also stores and compares `evaluate()` output at the median. This puts real data, real prior files and realistic parameter values into the fast suite. A refactor that changes any likelihood on K2-32 fails within seconds.

**Reference fits (milestones).** Rerun the full fit and compare the posterior with the stored reference, parameter by parameter: the shift of the median in units of σ, the ratio of the widths, and `lnZ`. **The thresholds come from measurement:** step 0.5 runs each reference three times and sets the thresholds from the scatter between runs.

**Truth recovery (milestones).** For synthetic data and literature values, the truth must lie inside the posterior at a level calibrated in the same way.

### 5.4 Which code produces the references

| Reference | Code | Purpose |
|---|---|---|
| `ref-2.2.10` | `origin/master` | What users have today |
| `ref-2.2.11` | `dev-2.2.11` after phase 1 | The target that every later phase must reproduce |

The difference between the two is the measured effect of the phase 1 fixes. It should be zero outside multi-planet TTVs and the two corrected kernels, and that comparison is itself a test of phase 1.

### 5.5 The reference bundle

The fits run on the maintainer's server. What comes back must be small enough to commit, pull on any computer, and read without rerunning anything. Each fit produces one directory, `validation/references/<reference>/<dataset>/`:

| File | Content | Typical size |
|---|---|---|
| `summary.json` | Medians and 68% intervals, `lnZ` and its error, sampler and settings, seed, run time, juliet commit, the version of every dependency, and checksums of the input data | 10 kB |
| `posteriors.dat` | The file juliet itself writes, unchanged | 5 kB |
| `priors.dat` | The prior file used | 2 kB |
| `samples.npz` | 1000 equally weighted posterior samples of every sampled parameter, in float64, with a `names` array | 100–300 kB |
| `replay.npz` | 200 of those samples with the log-likelihood juliet gave each, and `evaluate()` output at the median | 50 kB |
| `model.npz` | Per instrument: the median model and its 68% band at the data times and on a dense grid, the components (per planet, linear model, GP) and the residuals | 100–300 kB |
| `plots/*.png` | Per instrument: data, model and residuals against time; per planet, the phase-folded data with residuals (a transit zoomed to three durations, in hours from mid-transit, plus the whole phase when the light curve has an eclipse or a phase curve); one corner plot of the physical parameters. 100 dpi. | 50–150 kB each |

- **Budget (decision D2):** 1 MB per fit, 15 MB per reference, and 100 MB for all references together. The collection script fails if a bundle exceeds the first two, and prints the running total of `validation/references/`.
- **Write once.** A committed bundle is never regenerated in place: a rerun gets a new reference name. git keeps every version of a binary file, so rewriting bundles is what would make the repository grow.
- **Left on the server:** `posteriors.pkl`, the sampler's own state files and MultiNest's output. The script writes them to a scratch directory outside the repository. `summary.json` records that path so a full posterior can be found later.
- **Repeat runs** (for the thresholds) store only `summary.json`, as `<dataset>/repeat-<n>.json`.
- **The plots are for people.** No test reads a PNG. Tests read `summary.json`, `samples.npz`, `replay.npz` and `model.npz`.
- **The plots are drawn by the validation script with plain matplotlib,** because juliet has no plotting suite yet. Phase 8 replaces that code with calls to the new suite, and `model.npz` is the first draft of the plot-data layer of step 8.1.

**The round trip:**

```text
laptop:  git push origin dev-2.2.11            (harness and data, steps 0.3 to 0.5)
server:  git pull
         python validation/run_reference.py --reference ref-2.2.10 --all --repeats 3 --jobs 8
         git add validation/references/ref-2.2.10 && git commit && git push
laptop:  git pull
         pytest tests/scientific                (replay and comparisons, no fitting)
```

The script is resumable: a fit whose bundle has a complete `summary.json` is skipped, so an interrupted run continues where it stopped.

---

## 6. The steps

Each step is written to be handed to a model on its own. **Every step starts the same way: read this file's sections 3 to 5 and the step itself, create the branch from an up-to-date `dev-2.2.11` (phases 0 and 1) or `dev-3.0` (phases 2 to 9), and confirm that `pytest` passes before changing anything. Every step ends the same way: run `pytest`, report the result, the category and anything unexpected, and don't push or open a PR without the maintainer's approval.** I don't repeat these in each step.

Common rules for all steps:

- **Never change `tests/golden/data` except in a category C step,** using `--update-golden` with a reason.
- **If a test shows behavior that looks wrong, don't fix it.** Mark it strict xfail, report it, and continue.
- **Line numbers in the Opus plan refer to `986724e`.** Find code by function name.
- **Benchmark every phase 3 to 6 step** with the harness from step 0.6. A likelihood slowdown above 5% needs approval.

### Phase 0: land the safety net

#### Step 0.1: branch hygiene and splitting the existing work

- **Category:** none (repository only). **Depends on:** nothing.
- **Do:**
  1. Fast-forward local `master` to `origin/master`.
  2. Confirm the tags `v.2.2.10` (on `origin/master`) and `baseline-2.2.11` (on `986724e`, local only). Both exist, so none is created.
  3. Create `dev-2.2.11` from `dev` at `986724e`. Split `tests/framework` into two step branches off it: `p0/test-framework` holding `69f2634`, and `p1/gp-kernel-fixes` holding `8399ef6` on top of that.
  4. In `.github/workflows/tests.yml`, add `dev` and `dev-*` to the `push` branches, and make pull requests into them trigger the suite.
  5. Leave the empty `claude-refactoring` branch (local and on `origin`, identical to `dev`) alone, and ask the maintainer whether to delete it.
  6. Move `tests/test_transit_and_eclipse_ltd.py` (untracked, from 2024) to `examples/validation/` or delete it, as the maintainer chooses, and remove its entry from `collect_ignore`.
  7. Ask where the two plan files should live (decision D7).
- **Done when:** two clean branches exist, each passing `pytest`.

#### Step 0.2: reproducible environment and first CI run

- **Category:** none. **Depends on:** 0.1.
- **Do:**
  1. Create a fresh virtual environment from `tests/requirements-pinned.txt` only, and run `pytest`. Record every package that fails to install or reports a different version. Known suspects: celerite reports `0.0.0` in the current environment, and catwoman is missing from it.
  2. Correct the pinned file so that a clean install reproduces the baselines exactly. If a baseline differs in the clean environment, stop and report. Don't regenerate.
  3. After approval, push `dev-2.2.11` and `p0/test-framework`, and open the PR into `dev-2.2.11` so CI runs for the first time.
  4. Read the Linux results. If golden tests fail only by floating-point noise, measure the largest difference and propose new tolerances with the measurements. Don't loosen a tolerance without numbers.
  5. Fix the roughly 22,000 numpy deprecation warnings only if they come from test code. If they come from `juliet/`, list their sources for step 1.6.
- **Done when:** the pinned job and the Python 3.10 to 3.13 matrix are green on Linux and macOS, or each failure is explained.
- **Status:** done on 2026-11-24 (PR #139, all 9 jobs green on `e875740`). Results:
  - Linux differs from the macOS baselines in two places only: catwoman light curves (`7e-10` relative, up to `1.2e-7` in the log-likelihood) and near-zero elements of one celerite prediction (`1.5e-11` of the array's largest value, on some runners only). Tolerances were widened for those; measurements are in `tests/README.md`.
  - `six` was missing from the pinned file (ultranest 4.5.0 imports it without declaring it).
  - All the numpy deprecation warnings come from one line in a dependency, `george/metrics.py:59` (george 0.4.4), not from `juliet/` or the tests. Nothing to do in step 1.6.
  - Python 3.10 to 3.13 all pass, which answers D6's question of what CI supports.
  - Test failures now appear as annotations on the PR's checks page (`tests/conftest.py`).

#### Step 0.3: widen the compatibility contract

- **Category:** none (tests only). **Depends on:** 0.2.
- **Do**, each as its own test module under `tests/contract/`:
  1. **Tutorial replay.** Extract every Python code block from `docs/tutorials/*.rst` and `docs/user/quicktest.rst`. Run each tutorial as a test with the smallest sampler settings that finish (for example `n_live_points=50`), a temporary `out_folder`, the Agg backend, and data from step 0.4. Assert only that the calls succeed and return the documented shapes. Record blocks that fail today as strict xfails with the reason. Several doc errors are listed in the Opus prompt 5B.
  2. **Attribute surface.** After a small fit of a joint dataset, snapshot the public attribute names of the `load`, `fit` and `model` objects, the keys of `results.posteriors`, `lc_options`, `rv_options` and `results.lc.model[instrument]`, and the type and shape of each value. Store it as JSON, as `signatures.json` is.
  3. **Fit-level likelihood.** Build a `fit` object without sampling, by pointing `out_folder` at a fixture that already holds a `posteriors.pkl`. For a subset of golden configurations, check `prior_transform`, `logprior`, `loglike` and `logprob` on fixed unit-cube vectors against stored values, including vectors that hit the eccentricity limit and the period-ordering check.
  4. **Pickling and pools.** Assert that `pickle.loads(pickle.dumps(results.loglike))` gives the same likelihood, for photometry with a celerite GP, photometry with a george GP, and RVs. Add a dynesty smoke fit with `nthreads=2` to the sampler layer.
  5. **File round trip.** `load(...)` with `out_folder`, then `load(input_folder=...)`, must give the same data to the ten decimals `save_data` writes, and identical options. Report the likelihood difference that this rounding causes for each golden configuration. Cover linear regressors, GP regressors and a global GP.
  6. **Dictionary-prior case handling.** Test `'Fixed'`, `'Uniform'`, `'LogUniform'` and `'TruncatedNormal'` in a prior dictionary through `fit` with emcee and dynesty at tiny settings. Mark what fails as strict xfail (section 2.4).
  7. **Findings of section 2.6**, each as a strict xfail stating the correct behaviour: two fits of different data without `out_folder` in one directory give different posteriors; `evaluate()` equals `evaluate(all_samples=True)` for a posterior of 400 samples; `inc_p1` in `posteriors.dat` for a fixed `omega`; a prior file with a blank line; an instrument named `LCO_i`; `ld_laws` with an instrument named `TESS-S1`; `from juliet import *`. Freeze, without an xfail, what the `Exponential` prior does today.
  8. **Isolation.** An autouse fixture changes into a temporary directory for every test, and every `load` in the suite and in the tutorial replay passes an explicit `out_folder`, because of the first row of section 2.6. With the small sampler settings of item 1, call `evaluate` with `all_samples=True`.
- **Don't:** change anything in `juliet/`.
- **Done when:** all eight modules exist, and every current failure is a strict xfail with a reason.
- **Status:** written on 2026-11-24 (branch `p0/contract-tests`). The tutorial replay needs `--run-tutorials` and the TESS light curves, which step 0.4 stores; until then it skips unless `JULIET_TEST_TESS_DATA` points at them. Found while writing it, all recorded as strict xfails:
  - `loglike` can't be called on the object `fit()` returns when a parameter is fixed (`KeyError`).
  - `ld_laws`, supersampling and `matern_eps` aren't written to `out_folder`, so `load(input_folder=...)` silently falls back to the defaults.
  - `non_linear_functions` is ignored, with no warning, whenever data come from files (`input_folder`, `lcfilename`).
  - An `exponential` prior in a dictionary together with `out_folder` raises `TypeError` in `save_priorfile`.
  - An `exponential` prior read from a prior file can't be sampled with recent numpy (seen with 2.5.5; found by CI on PR #140): its transform returns a one-element array, and `prior_transform_r` raises `ValueError` when storing it. It works with the pinned numpy 2.2.6. Fix with the other prior fixes in step 1.6.
  - `'Jeffreys'` fails like `'LogUniform'` in a prior dictionary. `'Uniform'`, `'Normal'`, `'TruncatedNormal'` and `'Beta'` work in any capitalisation.
  - Tutorials: 10 blocks fail today (two broken line continuations, `plt.subplot('211')`, a missing `import numpy` in `ttvs.rst`, a regressor file missing from `docs/tutorials`). They are listed in `FAILING` in `tests/contract/test_tutorial_replay.py`, for step 7.4.
  - The round trip through files changes the log-likelihood by up to `9e-5` (table in `tests/README.md`).

#### Step 0.4: store the validation data

- **Category:** none. **Depends on:** 0.1.
- **Do:**
  1. Download once the three TESS light curves the docs fetch from MAST (TOI-141 for `quicktest.rst` and `jointfits.rst`, HATS-46 for `transitfits.rst` and `gps.rst`, and the target in `ttvs.rst`). Convert each to juliet's plain-text format with the same calls the tutorials use, and record the URL, the date and a checksum.
  2. Put them, with the datasets already in `docs/tutorials/`, `tutorial1/` and `tutorial2/`, under `validation/data/<dataset>/`, each with a short README giving the source and the reference paper.
  3. Add a loader, `tests/scientific/datasets.py`, that returns the `juliet.load` arguments for R1 to R9 exactly as the tutorials write them.
  4. Add scripts that generate each synthetic dataset in section 5.2 from fixed seeds, and store the true parameter values beside them.
- **Done when:** every dataset in section 5 loads offline with one call.
- **Status:** written on 2026-11-25 (branch `p0/validation-data`). `validation/data` holds 17 real dataset variants (R1 to R9, with letters for the tutorials' variants: R4a to R4d are the 1, 2 and 3 planet and trend fits, R6a to R6c the TESS, TESS plus ground, and per-instrument laws fits, R8a and R8b the global and per-instrument GPs, R9a to R9c the linear model and the two TTV fits) and 7 synthetic ones (S1a to S6). `tests/scientific/datasets.py` returns `(load arguments, fit arguments)` for each; `tests/scientific/test_datasets.py` checks they load offline, that the copies equal the files the docs link to, that the TESS text matches `sources.json`, and that juliet's model at the true values equals the generator's. The tutorial replay now reads the stored light curves and runs in a new CI job, `tutorials`. Findings:
  - The two-planet TTV dataset disagrees with juliet's model at the true values: issue #135, already a strict xfail in `test_known_bugs.py`, now also on realistic data (S1a, S1b).
  - RV jitters can't be shared between instruments (`sigma_w_A_B`): only photometric models parse shared jitters. The docs promise sharing for limb darkening and dilution only, so this is a missing feature, not a 2.2.11 bug. S5 uses one jitter value as two parameters. Worth adding in 3.0, beside astrometry.
  - `RandomState.multivariate_normal` differs between LAPACK builds, so the GP draw uses a Cholesky factor instead.
  - The light-travel delay, the eclipse, the phase curve, the global-GP transit and the RV trend with a linear model agree with the generator to 1e-9 or better. The generator re-implements the formulas juliet uses (written separately, not calling juliet), so this freezes them against a refactor; it is not an independent check of the physics.

#### Step 0.5: capture the scientific references

This step has three parts, because the fits run on the maintainer's server and not in the session that writes the code.

**0.5a: the harness (a model writes it, on a branch off `dev-2.2.11`).** **Depends on:** 0.3, 0.4.

- **Do:**
  1. Write `validation/run_reference.py`. Arguments: `--reference <name>`, `--dataset <id>` or `--all`, `--repeats <n>`, `--jobs <n>`, `--scratch <dir>`, and `--quick`. It runs each fit with the settings fixed in one table, `validation/settings.py` (sampler, live points, threads, seed), sends juliet's `out_folder` to the scratch directory, and writes the bundle of section 5.5. `--quick` uses 50 live points, to test the harness itself.
  2. **Settings that the code review makes mandatory:** pass `sampler=` explicitly for every fit, because the default depends on whether pymultinest is installed; always pass an `out_folder` inside the scratch directory, and refuse to start if it already holds a `*posteriors.pkl`; call `evaluate` with `all_samples=True` on the thinned samples; take the per-sample log-likelihood from `posterior_samples['loglike']`. Seed numpy and pass `rstate` where the juliet version forwards it, and record in `summary.json` whether the run was seeded. dynesty runs on 2.2.10 are not (section 2.6), which is why the thresholds come from repeats.
  3. **It uses only juliet's public API as it exists in 2.2.10,** because it has to run unchanged on 2.2.10, on 2.2.11 and on every 3.0 pre-release. It imports nothing from `tests/`. It reports `juliet.__version__` and the installed commit in `summary.json`, and refuses to write into a reference whose recorded version differs.
  4. Write `validation/make_bundle.py`, called by the runner: it thins the posterior, evaluates the models, draws the plots, and enforces the size budget. It can also rebuild a bundle from a scratch directory without refitting.
  5. Write `validation/compare_references.py A B`: a Markdown table per dataset (shift of each median in σ, width ratio, difference in `lnZ`, each against its threshold), and overlay plots of the two posteriors and the two models, written to `validation/reports/A_vs_B/`.
  6. Write `validation/README.md` with the exact server commands: creating the environment from `tests/requirements-pinned.txt`, installing a given juliet version (`pip install juliet==2.2.10`, or `pip install .` from a checkout), running, and committing the bundles.
  7. Add `tests/scientific/test_replay.py`, the posterior replay test of section 5.3. It runs in the default suite and skips, with a clear message, any dataset whose bundle isn't there yet.
  8. Rewrite `tests/scientific/test_tutorials.py` to read the bundles: comparisons with the paper's tables for R1 and R2, with Brahm et al. 2017 for R6, and with the TOI-141 paper for R4 and R5. Enter each literature value from the publication itself.
  9. Run `--quick --all` locally once, to prove that every dataset fits, bundles and stays inside the budget.
- **Done when:** the quick run produces a valid bundle for every dataset and the README commands work in a fresh environment.
- **Status:** written on 2026-11-30 (branch `p0/reference-harness`).
  - **What it does.** The dataset catalog moved to `validation/catalog.py`, because the runner may not import `tests/`; `tests/scientific/datasets.py` re-exports it. `validation/settings.py` fixes dynesty, 500 live points (1000 for R1 and R2) and one seed per dataset. `run_reference.py --repeats n` bundles run 0 and writes `repeat-<k>.json` for the others.
  - **The quick run.** `--quick --all --repeats 2` ran on juliet 2.2.10 (PyPI, pinned dependencies): all 48 runs finished, the longest being R2 at 17 minutes. Bundles are 0.12 to 0.78 MB, and the reference 9.6 MB. The replay test passed on all 24 bundles with `dev-2.2.11` in another environment (46 passed; R8a and S4 have no model to replay). The README commands worked in a new virtual environment.
  - **Seeding.** dynesty runs on 2.2.10 are not seeded: juliet forwards a keyword only when it is an argument of the sampler class's own `__init__`, and `dynesty.NestedSampler` has none. `summary.json` records `seeded: false`.
  - **What can't be bundled on 2.2.10.** Each of these is recorded in `model_errors` in `summary.json`:
    - RV components (known: `RV_COMPONENTS`). The bundle falls back to the model without components, and computes each planet's RV signal from evaluations with the other planets' K set to zero.
    - Any evaluation of a global GP: R8a, S4 (known: `GLOBAL_STATE`).
    - `evaluate(t=...)` at other times than the data's, with TTVs (R9b, R9c, S1a, S1b, `fit.py:4268`) or with `light_travel_delay` (S3, `fit.py:3988`). **New findings:** both build part of the model from the dataset's times instead of `t`. They are not in the evaluate matrix yet, and are candidates for phase 1.
  - **Removed.** The weekly `scientific` workflow, `--run-scientific`, and `tests/scientific/fit_tutorial.py`: the fits run on the server now. `test_tutorials.py` reads the bundles and compares them with the literature: the paper for R1 and R2, Espinoza et al. (2020) Table 6 for R4b and R5, and Brahm et al. (2018) Table 5 for R6a–c and R7. It also compares the transit times, propagated with the published periods.
  - **Added on the maintainer's review (2026-12-01): truths and samplers.** The maintainer asked that the synthetic fits be checked against their truths, and that the samplers be validated apart from juliet's models: a new sampler release (or a changed default in juliet) may change posteriors, and a reference comparison has to say whether a shift came from the sampler or from juliet.
    - `tests/scientific/test_synthetic_truth.py`: every free parameter of the S1–S6 and A1 fits within 3σ of `truth.json` (S1a and S1b are non-strict xfails, issue #135).
    - **A1**, a new synthetic dataset (`validation/analytic.py`): RVs linear in three regressors, Gaussian noise of known size, normal priors and no jitter, so the posterior and the evidence are known in closed form. Two regressors are strongly correlated, to give the posterior a narrow, tilted direction. juliet's model for it equals the linear model exactly, and its log-likelihood equals the Gaussian's, constants included.
    - **Sampler runs.** A run is now a dataset fitted one way: `R3` with static dynesty (the main fit), and `R3@dynamic_dynesty`, `R3@multinest`. Dynamic dynesty fits R3, R4b, R5, S2 and A1; MultiNest fits R3, S2 and A1 (on R5 its importance sampling, on by default in juliet, wrote 2 GB and filled the disk); UltraNest and emcee fit A1. UltraNest was dropped from R3 and S2 on the maintainer's decision after ref-2.2.10 (2026-12-07): it took 14–17 h per repeat on S2 and about 45 h on R3 (plus pauses on the server), against seconds on A1, whose exact posterior already checks how juliet drives it. They have light bundles (summary and samples; no models or plots). `tests/scientific/test_samplers.py` checks every A1 fit against the exact posterior, and every other sampler run against the main fit of its dataset (provisional limits until 0.5c: 0.5σ, widths 0.8–1.25, lnZ 5σ). `compare_references.py` starts its report with the package versions that differ between A and B.
    - **CI.** `tests/sampler/test_analytic.py` fits A1 with every installed sampler in seconds; the `samplers` job runs with the pinned versions and, allowed to fail, with the latest releases. Over six runs of each sampler, none used more than half of the mean, width and lnZ tolerances.
    - **Seeding, checked:** UltraNest and emcee draw from numpy's global generator and MultiNest takes its own seed, so their runs repeat exactly; static dynesty's do not.
    - **Found:** MultiNest cuts its file names at 100 characters. With a long scratch path, two of its output files became one and its Fortran stopped the process, which also took down every fit waiting in the shared process pool. The runner now gives juliet the scratch folder as `./`, and runs each fit in a process of its own, so a crash fails only that run, with the end of its log recorded. juliet itself passes `out_folder + 'jomnest_'` unchanged to MultiNest, so a user with a long `out_folder` hits the same crash: a candidate for phase 1. Also for phase 1: juliet leaves MultiNest's importance nested sampling on (pymultinest's default), which writes every likelihood call to `jomnest_IS.points`; on a TESS light curve that file reached 1.9 GB in three hours.

**0.5b: the reference runs (the maintainer, on the server).** **Cost:** hours.

- **Do:**
  1. In an environment with **juliet 2.2.10** installed, run `python validation/run_reference.py --reference ref-2.2.10 --all --repeats 3`.
  2. Commit `validation/references/ref-2.2.10/` to `dev-2.2.11` and push.
- **Done when:** every dataset has a bundle and its repeat summaries, or a recorded reason why the fit can't run on 2.2.10 (multi-planet TTVs are expected to run and give wrong answers, which is itself the reference).
- **Status (2026-12-09):** first run finished on the server (35 runs, three repeats, no failures, 11.7 MB; PR #147). **Found:** with 500 live points (juliet's default) static dynesty lands in different posterior modes from one repeat to the next on several real datasets. On TOI-141 (R3, R5) and HATS-46 (R6b), two repeats out of three found a grazing solution (Rp/R★ 0.78 and 0.38) instead of the planet (0.0147 and 0.105), with lnZ 13 to 42 lower; the bundled repeat was the wrong one in all three. R2, R4b, R4c, R8a, R8b and S6 also disagree between repeats by 4 to 120σ. MultiNest found the same answer in every repeat. Decided with the maintainer: those datasets (R2, R3, R4b, R4c, R5, R6b, R8a, R8b, S6) are fitted with 2000 live points, and rerun into ref-2.2.10 before it is merged. The tutorials stay as they are; their live points are a documentation fix (step 1.7c).
- **Status (2026-12-10):** the refit at 2000 live points didn't help: TOI-141 still landed on the grazing solution in 3 of 6 fits (R3, R5 and their dynamic dynesty runs), with lnZ 13 to 27 lower, while MultiNest agreed in every repeat. **Cause** (the maintainer): the r1, r2 parametrization of the transit (Espinoza 2018), which the tutorials use and which behaves badly with dynesty; it is no longer recommended, and fixing it is not this plan's objective. Decided: every validation fit samples p and b instead (uniform on [0, 1]; the paper's prior files in `*_pb.dat` copies), and the literature tests compare with the published p and b (Table 8 and 11 of the paper, Table 6 of TOI-141). `run_reference.py --rerun-changed` also refits runs whose inputs changed: the 14 transit runs, 42 fits. The RV-only fits with two or three planets (R4b, R4c, R8a, R8b) still move between period aliases (P₂ 4.760 or 4.785 d; P₃ in R4c) at 2000 live points: they have no r1, r2. The maintainer: that is the posterior, not a sampler failure (Espinoza et al. 2020 find both peaks). Decided: `catalog.MODES` names the two peaks (P₂ in 4.740–4.772 d and 4.772–4.800 d, for R4b, R4c, R5, R8a and R8b); every bundle and repeat summary records each peak's weight and its own intervals, and the weight of samples in neither; `compare_references.py` compares parameters within each peak both fits sampled, and reports the weights without judging them; the literature tests use the peak with the published value (and skip, saying so, when a fit put fewer than 20 samples there). The RV bundles are rebuilt from the scratch folders with `make_bundle.py`, without refitting.
- **R2 (2026-12-18):** the GP took up the transits (p_pN unconstrained, 0.04 ± 0.03), with `GP_sigma_K2` and `GP_timescale_K2` on the lower edges of their priors. **Cause:** juliet's `CeleriteMaternExpKernel` uses `GP_sigma` as the variance of the exponential term in relative flux, and `GP_timescale` as its rate in 1/days, while the docs (`priorsnparameters.rst`) and the paper's prior file treat them as an amplitude in ppm and a timescale in days; the paper's lower edge of 0.1 then forces an amplitude of 0.32 in relative flux. At values that prior excludes (variance 3e-5, rate 0.1/d, rho 3 d), the log-likelihood of the best stored sample rises from 13,600 to 23,500. Shifting the GP regressor (the times) to start at zero changes the log-likelihood by less than 1e-7: not a cause. Decided: `K2-32_priors_pb.dat` gives `GP_sigma_K2` loguniform on [1e-10, 1e-2] and `GP_timescale_K2` loguniform on [1e-3, 50], in the code's units (and writes `loguniform` for `Jeffreys`); only R2 is refitted. No other bundle has a posterior piled on a prior edge. The same mismatch applies to `CeleriteExpKernel` (`GP_sigma` a variance, `GP_timescale` a rate) and, for the amplitude, to `CeleriteMaternKernel` (`GP_sigma` in relative flux, not ppm); only the george kernels use ppm. A finding for 0.5c: fixing the code or the docs changes what existing prior files mean.

**0.5c: thresholds and findings (a model, after pulling the bundles).**

- **Do:**
  1. Measure the run-to-run scatter of every median, width and `lnZ` from the repeats. Set the comparison thresholds from it, and write them with the measurements in `validation/THRESHOLDS.md`.
  2. Run the replay test and the literature comparisons on `dev-2.2.11`.
  3. Report every dataset where today's juliet disagrees with the literature or with the injected truth. Those are findings, not test failures to tune away.
- **Status (2026-12-20):** R2, refitted with the GP priors in the code's units (0.5b), recovers the transits; its three repeats agree. Differences from the target that the other publications explain are marked in `EXPLAINED` (`tests/scientific/test_tutorials.py`), with the reason; the test reports them instead of failing, and juliet's own value for them stays a reference followed from one reference to the next (`compare_references.py`). Decided by the maintainer. Marked so far: R1 `t0_p1` (the published t0 of K2-140 b falls in two groups 1.85 min apart; the fit is between them), and R2 `t0_p1`, `p_p1`, `p_p2` (the fit agrees with most other K2 analyses, Lillo-Box et al. 2020 and Howard et al. 2025 among them; Espinoza et al. 2019 is the outlier). The idea that the t0 shifts were TDB against UTC is ruled out: K2 and TESS times are BJD_TDB, and the other K2 analyses agree with the fits. Also marked: R5 `sigma_w_TESS` (the paper removes two noisier stretches of the TESS light curve that the tutorial keeps; the cuts account for the 16 ppm), and R6a–c `aR_p1` (one TESS sector and no stellar density prior: b and a/R* trade off, and the published a/R* falls in the tail of the posterior; R7 agrees). Both are differences of the tutorials' setup, not of juliet: step 1.7c, items 5 and 6, updates `jointfits.rst` and `transitfits.rst`.
- **Status (2026-12-21), thresholds and the other findings:**
  - **Thresholds (item 1):** `validation/measure_thresholds.py` writes `THRESHOLDS.json` and `THRESHOLDS.md` from ref-2.2.10: each run's limit is its largest repeat-to-repeat difference times 1.5 (for width ratios, their logarithm), never tighter than a floor. The provisional limits (0.5σ, widths 0.8–1.25) failed even between repeats of one sampler: on the two-peak RV fits, R5's repeats differ by up to 3.3σ within a peak and by 10.5 times dynesty's lnZ error. dynesty underestimates its lnZ error there, and on S2 and S4. A sampler's fit agrees with the main one when they differ by no more than either run's repeats. Within a two-peak posterior, a peak is compared only when both fits give it at least 10% of the weight (`compare_references.MIN_PEAK_WEIGHT`): the samples are drawn with the weights, so a peak with 0.3% of them repeats a few points. `catalog.NOT_COMPARED` leaves out, with the reason, t0_p2 in the TOI-141 RV fits (its prior, 2458325–2458330, is wider than the period, so fits split between t0 and t0 − P), the undetected third planet of R4c, and S6's phi_p1 (the light curve fixes |phi| and not its sign). Step 1.7c should narrow the t0 priors of `rvfits.rst` to one period.
  - **S4 q1_A (3.4σ from the truth):** not juliet. The white noise of instrument A (seed 302) alone, projected on the response of A's light curve to q1 and q2, gives Δχ² = 23.9 (chance 6.5e-6); with that white noise and any GP draw, fitting q1_A and q2_A alone gains 11–13 in lnL over the truth, against at most 2.5 for 25 other seeds. juliet's posterior is right for these data; the dataset is a very unlikely draw. Marked in `EXPLAINED` of `tests/scientific/test_synthetic_truth.py` (decided by the maintainer).
  - **Sampler differences: recorded, not failures (decided by the maintainer).** juliet is not a tester of samplers. Every sampler gets the same `fit.loglike` (dynesty, dynamic dynesty, MultiNest and UltraNest directly; emcee and zeus through `logprob` = `logprior` + `loglike`) and the nested samplers the same prior transform, checked by `tests/contract/test_fit_likelihood.py` (`test_every_sampler_gets_the_same_likelihood`). So two samplers that disagree on the same data disagree in how they sample. `test_samplers.py` warns, with the samplers' versions, and `compare_references.py` fails only on the main fits and lists the other samplers' runs that moved as warnings. A1, whose answer is known exactly, still fails if a sampler misses it, and always will: a sampler that misses a known answer most likely got something wrong from juliet, so it is a golden check of juliet, investigated and not recorded. In ref-2.2.10: R5@dynamic_dynesty puts the CORALIE14 jitter (an upper limit, loguniform down to 0.001) at 0.4–1.2 m/s in all three repeats, static dynesty at 0.03–0.24, within the 4.785 d peak (5.8σ, widths ×5.6); the other parameters agree. On S2, MultiNest's lnZ is 2.2 above static dynesty's in every repeat (7047.6 against 7045.0–7045.6; dynamic dynesty's repeats spread over 7043.7–7048.1), and every posterior parameter agrees. Sampler versions of ref-2.2.10: dynesty 2.1.5 (pinned; the latest is 3.2.0, 2026-11-10), pymultinest 2.12 (latest), MultiNest library 3.10 (conda-forge build `hc3a63e8_9`, its latest; read from the server's environment, since ref-2.2.10's bundles predate recording it), UltraNest 4.5.0 (pinned; latest 4.6.3), emcee 3.1.6 (latest), zeus not installed. Bundles now record `zeus-mcmc` and the MultiNest library too. The 2.2.11 reference is fitted twice (decided by the maintainer): with the samplers pinned as for ref-2.2.10 (`ref-2.2.11`, what juliet changed) and with the newest release of every sampler, the rest unchanged (`ref-2.2.11-samplers`, what the samplers changed; `validation/README.md`, step 4b). `compare_references.py` treats every difference between two references that differ only in their samplers as a warning.
  - **S2 replay: a juliet bug, fixed in 2.2.11.** batman's secondary-eclipse model finds the time of conjunction from `t_secondary` only when `t_secondary` differs from its previous call; otherwise it keeps the `t0` juliet has just set, and ignores `t_secondary`. Evaluating the same sample twice in a row gave two eclipses (sample 132: 7094.709, then 7094.047, the stored value). The posterior samples are equal-weight resamples whose copies sit next to each other, and juliet computes their stored lnL in one loop in order, so every repeat after the first copy was stored wrong. `validation/diagnose_replay.py` on the server reproduced all 27272 stored values in the stored order. The fit itself is unaffected (a sampler's new point has a new `t_secondary`), but any loop over the samples with copies next to each other is: the stored lnL, and models evaluated over the samples. Fixed by `utils.batman_light_curve`, which sets the time of conjunction before every eclipse call (`tests/unit/test_eclipse_repeated_sample.py`). The stored value is marked in `EXPLAINED` of `tests/scientific/test_replay.py`, which checks the sample against the right value.
- **Don't:** adjust a threshold to make a comparison pass.
- **Done when:** `ref-2.2.10` exists for every dataset, the replay test passes on `dev-2.2.11`, and the report lists each disagreement.

#### Step 0.6: benchmark harness

- **Category:** none. **Depends on:** 0.2.
- **Do:** add `benchmarks/likelihood.py`, timing 1000 likelihood calls on six configurations: a transit, a transit with supersampling, a phase curve, three photometric instruments, RVs with a celerite GP, the K2-32 joint dataset, a two-planet TTV fit, and an eclipse with `light_travel_delay`. The last two rebuild batman objects on every call (section 2.6), so they are the slowest paths and the ones a refactor can most easily slow further. It prints a table and can compare against a stored result from another commit. Store the result for `baseline-2.2.11`.
- **Done when:** repeated runs agree to within 2%, or the measured noise is reported so the 5% rule can be adjusted.
- **Status (2026-12-26):** done, on branch `p0/benchmarks`. Where it differs from the text above:
  - Nine configurations: the eight listed, and a small transit (300 points), where juliet's own Python code, rather than batman, takes most of the time. They use the datasets of `validation/` at their stored posterior samples.
  - It compares two versions by running both in turns (`--against v.2.2.11`), rather than with stored times, which hold for one computer only. `v.2.2.11` replaces `baseline-2.2.11` (which is before the fixes of phase 1) as the reference; its times on the maintainer's laptop are in `benchmarks/results/v.2.2.11.json`.
  - It also checks that both versions give the same log-likelihoods.
  - **Noise:** the same code against itself differs by at most 1%, so the 5% rule stands.
  - **2.2.11 against 2.2.10:** the phase curve is 6% slower (0.005 ms per call) and the light-travel delay 4.5%; the others are within about 2%. The log-likelihoods differ only where phase 1 fixed them: the TTVs of two planets, and the repeated eclipse sample of S2.

### Phase 1: fix the legacy code and release 2.2.11

Every step here is a minimal edit inside the existing functions. **No code moves and nothing is renamed.** Each fix gets a test that fails before it and passes after, and each removes its strict xfail.

**Scope (decided by the maintainer, 2026-12-21):** 2.2.11 is the cleanest "before" of the refactor, and ships before it starts. Every bug that gives wrong numbers, crashes, or changes the user's data is fixed here, so that `ref-2.2.11` → 3.0 compares the refactor alone. The limit "only where the fix is a few lines" of step 1.5 is lifted for the crashes of `evaluate`: they are fixed inside the existing functions, so that phase 5 reproduces working behaviour rather than xfails. Left for 3.0: behaviour that works as designed (a global `evaluate` after `t=` returns every instrument stacked, section 6 of the report), missing features (shared RV instrument parameters, `non_linear_functions` for RVs: 2.2.11 raises a clear error or warns), juliet's default of 500 live points, and the samplers' own behaviour (UltraNest pauses, MultiNest disk use: documented only).

**Every fix documents itself (decided by the maintainer).** For each fix:

1. Search the documentation (`docs/user`, `docs/tutorials`, `README.md`, docstrings, `CHANGELOG.md`) for what it touches, and correct every place that describes the old behaviour or never described it.
2. Where the behaviour changes, the page says so with a versioned note, in this form: "In juliet < 2.2.11, X. From 2.2.11, Y." Use Sphinx's `.. versionchanged:: 2.2.11` directive, so the notes look the same everywhere and can be searched.
3. Where an earlier change was badly documented (the CHANGELOG claims a fix the code doesn't have, a feature never reached the docs, or the docs give the wrong units), say so in the 2.2.11 CHANGELOG under "Documentation", and in the step's PR.

Found so far (step 0.5c, 2026-12-21):

| What | Where | Badly documented how |
|---|---|---|
| GP units | `priorsnparameters.rst`, `gps.rst` | Every GP table says `GP_sigma` is in ppm for photometry. Only the george kernels use ppm. The celerite Matérn's `GP_sigma` is an amplitude in relative flux; the celerite exponential and Matérn × exponential kernels take `GP_sigma` as a variance in relative flux and `GP_timescale` as a rate (1/time), not a time-scale. (K2-32's priors were wrong because of this, 0.5b.) Check every kernel, including the quasi-periodic `GP_B` and the SHO `GP_S0`. |
| ExpSine2 `Gamma` | CHANGELOG 2.2.6, `priorsnparameters.rst` | 2.2.6 says it fixed juliet fitting log(Gamma); the code still puts ln(Gamma) in the kernel (`test_exp_sine_squared_gamma_is_the_documented_coefficient`). Find what 2.2.6 changed before fixing it again (step 1.1). |
| Multi-planet TTVs | CHANGELOG 2.2.5 | Says #110 and #97 were fixed; #135 shows every planet still takes the last planet's times (step 1.2). |
| `CeleriteDoubleSHOKernel` | nowhere | Not in the user docs; its docstring cites celerite2's RotationTerm, which it doesn't follow (step 1.1). |
| Eclipses, phase curves, light-travel delay, `fp`, `t_secondary`, `phaseoffset` | nowhere | In the code since 2.2.0–2.2.9 (CHANGELOG), never in the user docs. Phase curves had no effect on an eclipse-only model before 2.2.11 (step 1.5). |
| `non_linear_functions`, `extra_loglikelihood`, the u1/u2 and c1–c4 limb-darkening coefficients, `dynesty_save_states`/`dynesty_resume`, `ecclim`, `starting_point`, catwoman's `phi`, kelp | nowhere | In the CHANGELOG or the code, never in the user docs. |
| `evaluate` with `nsamples` | `transitfits.rst`, `rvfits.rst` | Both say 1000 samples are used by default; with fewer posterior samples the median is taken over empty rows (step 1.5.6). |
| `get_quantiles`, `bin_data` | `transitfits.rst`, `jointfits.rst` | Used in the tutorials; their numbers change with the fixes of step 1.6. |
| MultiNest `out_folder` | `quicktest.rst` | The warning gives 69 characters; check MultiNest's actual limit when giving the clear error of step 1.7. |

#### Step 1.1: the two kernel fixes

- **Category:** C. **Depends on:** 0.2. **Status:** PR open from `p1/gp-kernel-fixes`, rebased on `dev-2.2.11` (2026-12-21).
- **Do:** open the PR from `p1/gp-kernel-fixes`. Confirm that the replay tests for R7 and R8 are unaffected, because those fits use the Matérn kernel.
- **What 2.2.6 changed (checked, 2026-12-21):** commit `856406a` ("fit for gamma and not for loggamma") wrapped `GP_Gamma` in `np.log`, after #118 suggested that george's parameter vector holds ln(gamma) for this kernel as for the others. It doesn't: in george 0.4.4, `ExpSine2Kernel(gamma=2, log_period=...)` has the parameter names `('gamma', 'log_period')` and the vector `[2, ...]`, and its value is `exp(-2 sin^2(pi tau/P))`. So 2.2.6 introduced the bug it said it fixed, and 2.2.11 reverts it. The last comment on #118 (unanswered) reports that a squared-exponential GP fit of RV FWHMs diverges from 2.2.6 on and worked up to 2.2.5. Between 2.2.5 and 2.2.6 the GP code changed only in `GP_Gamma`; the other changes are dynesty's keyword handling (`co_varnames`, which also passes local variable names) and the multiprocessing pool, so that report belongs to step 1.3.
- **Done when:** merged with the maintainer's approval of the CHANGELOG text.

#### Step 1.2: multi-planet TTVs (#135)

- **Category:** C. **Depends on:** 0.5. **Status:** PR open from `p1/multiplanet-ttvs` (2026-12-21).
- **Found while fixing (2026-12-21):** a second bug, fixed in the same PR. `Tparametrization` was set only for planets with `T_` priors, so a fit mixing the `T` parametrization with `dt` or no TTVs for other planets raised a KeyError in `generate_lc_model`. Both bugs date from when TTVs were added (January 2020). The 2.2.5 CHANGELOG entry for #110 and #97 (PR #111) fixed which parametrization each planet was recorded with, not the shifted times, so it is listed under "Documentation" in the 2.2.11 CHANGELOG. Not fixed, for a later step: in the TTV branch, the phase-curve terms of a transit + eclipse model use the instrument's unshifted times, and the per-planet batman model built from the shifted times ignores the light-travel correction.
- **Refit with the fix (2026-12-21, locally, the ref-2.2.10 settings):** S1a and S1b recover the truth. In ref-2.2.10, planet 1's TTVs were as wide as their priors (0.017 d, the symptom of #135), planet 2's were up to 23 sigma off, and S1b had `b_p1` 7.4 sigma and the jitter 15 sigma off. With the fix, planet 1's TTVs are 0.0004 d wide and every parameter is within 3 sigma, except planet 1's transit 3, 3.5 to 3.7 sigma early in both fits: the noise drawn there (explained in `test_synthetic_truth.py`). **S1a is a weak test as designed:** every transit has a `dt` while `t0` and `P` are free, so a line `a + b n` added to the `dt`s is taken up by `t0` and `P`, and the `dt`s are bounded only by their priors (0.02 d); its synthetic-truth test passes whatever juliet does. What the data constrain is the TTVs after removing the linear ephemeris, as checked here by hand. Step 1.8 or phase 0 should either test S1a that way or give it the tutorial's design (no `dt` for two transits).
- **How references fitted before the fix are read:** `CHANGED_BY_FIXES` in `validation/settings.py` lists the datasets whose results a fix changes on purpose (S1a, S1b, with the version of the fix). For a reference made with an earlier juliet, the replay tests require the stored values to change and warn, the synthetic-truth tests are non-strict xfails, and `compare_references.py` lists the runs that moved under "expected", not as failures. The next fix that changes a dataset's results adds its entry there.
- **Background:** in `generate_lc_model`, `dummy_time` is assigned inside the loop over planets and used for all planets in a later loop, so every planet gets the last planet's shifted times **[Opus, ran]**.
- **Do:**
  1. Add a strict xfail test with two and with three planets: changing one planet's `dt` must change only that planet's light curve. Add a second test that finds the maximum of the likelihood on a grid of `dt` and recovers the injected values for every planet. Cover both the `dt` and `T` parametrizations.
  2. Keep one shifted time array per planet (a dictionary keyed by planet number) and use each planet's own array. Check the eclipse and phase-curve branches, which use the times separately.
  3. Confirm that single-planet TTV baselines are unchanged, and regenerate only the multi-planet ones.
  4. Write the "Changed results" CHANGELOG entry, and draft a comment for #135 asking the reporter to confirm.
- **Done when:** the synthetic two-planet TTV fit recovers the truth for both planets, where `ref-2.2.10` does not.

#### Step 1.3: dynesty keywords and seeding (#138)

- **Category:** C (for users who pass keywords that were being dropped). **Depends on:** 0.3. **Status:** PR open from `p1/dynesty-keywords` (2026-12-21).
- **What was found (2026-12-21):** the bug isn't specific to dynesty 3. dynesty 2.1.5, pinned for ref-2.2.10, has no `NestedSampler.__init__` either, so static dynesty has dropped every constructor keyword since juliet 2.2.3 (#93 replaced `DynestySampler.__code__.co_varnames`, which worked on dynesty 1's function, with `vars(DynestySampler).keys()`); 2.2.6 (#109) looked up `__init__`, which fixed dynamic dynesty only. `run_nested`'s keywords were dropped in 2.2.3 to 2.2.5 and passed from 2.2.6, read from `co_varnames`, which also lists its local variables. A seeded run was still not repeatable: `resample_equal` drew the equal-weight samples from a new unseeded generator, so juliet now passes it the user's `rstate`. ref-2.2.10's static dynesty fits weren't seeded (`run_reference.py` recorded `seeded: false`), and the `ref-2.2.11` ones will be (`dynesty_forwards_rstate` detects the fix). The unanswered comment on #118 (a squared-exponential GP fit that diverges from 2.2.6 on) can't come from these keywords unless that user passed some to `fit`; 2.2.6 also added the multiprocessing pool, so ask whether the fit used `nthreads`.
- **Do:**
  1. Replace the `vars(DynestySampler)['__init__'].__code__.co_varnames` lookups, in the single-thread and pool branches, with `inspect.signature` on the sampler class and on `run_nested`. It must work on dynesty 2.x and 3.x.
  2. Pass `rstate` through, and warn once for every keyword that no sampler function accepts.
  3. Test that `bound`, `sample` and `rstate` reach the sampler, and that two runs with the same seed give identical samples. If they don't, find out why and report.
  4. Make the dynesty tests in `tests/sampler` seeded.
- **Don't:** touch the other samplers' keyword handling. That belongs to step 7.1.

#### Step 1.4: crashes in the likelihood

- **Category:** B. **Depends on:** 0.3.
- **Do**, one commit each:
  1. `get_log_likelihood`: add the missing `return` for a global model without a GP.
  2. `fit.loglike`: `extra_loglikelihood['loglikelihood']` becomes `self.extra_loglikelihood[...]`. Add a test with an extra likelihood that reads a parameter no model uses, which is the pattern step 9.0 relies on.
  3. Global GP likelihood: return `-inf` when the GP solver raises, as the per-instrument path does, catching the specific linear-algebra exceptions and counting them. This is Opus decision 4 and needs approval.
  4. `fit()` ends by replacing its dictionary of parameter values with the results, which drops the fixed parameters, so `loglike` raises KeyError on the object `fit()` returns (`restore_parameters` in the tests works around it).
  5. R8b: the CORALIE14 likelihood is NaN (0.5c). Find why before fixing.
- **Status:** done on `p1/likelihood-crashes` (2026-12-21), one commit per item. Item 3 as decided by the maintainer: both GP paths catch only `GP_SOLVER_ERRORS` (numpy's and celerite's `LinAlgError`), return `-inf`, count them in `model.gp_failures`, and `fit()` warns with the count. Item 4: the current values live in `fit.current_values`, and `fit.posteriors` is unchanged; `restore_parameters` is gone from the tests. `tests/contract/test_likelihood_crashes.py` covers items 1 to 4; its tests fail on 2.2.10.
- **What was found (2026-12-21):**
  - Item 1 dates from 2019. Any prior name with `_lc` or `_rv` as its instrument makes a model global (`load.check_global`), so the crash hit any such fit without a GP. **Not fixed, step 1.5 item 9:** a global linear model (`theta0_lc` with `linear_regressors_lc={'lc': ...}`) is sampled and has no effect. Its likelihood equals that of the model without it, so the coefficient is silently ignored.
  - Item 2: `extra_loglikelihood` arrived in 2.2.8 (commit `4f6248f`) without a CHANGELOG entry, and raised `NameError` in every fit since. It now receives every sampled parameter, including those no model uses, which step 9.0 relies on.
  - Item 5 isn't a NaN likelihood. R8b's likelihood is finite at every stored sample. What is NaN is `evaluate`: the models of CORALIE14 (1 of 8 points) and CORALIE07 (3 of 7), and most of their dense grids in `model.npz`. **Cause:** celerite 0.4.3's `predict` overflows when consecutive regressors are more than about 709/c apart, with c the decay rate of a term. For R8b's Matern GP (rho = 0.23 d, c = sqrt(3)/rho), that is any gap over about 95 days, and the CORALIE RVs are years apart. celerite's likelihood uses a stable algorithm, so fits were never affected. **Fix (the maintainer chose it):** `gaussian_process.predict` splits the data at gaps where even the slowest term has decayed by more than e^-700, and predicts each block on its own. The result matches a dense GP to round-off. The model replay accepts NaN points only in references made before 2.2.11, and requires them to be finite now.

#### Step 1.5: evaluation fixes

- **Category:** B. **Depends on:** 0.3. **Status:** done: `p1/evaluation-fixes` (PR #164), and `p1/eclipse-only-phase-curves` for `phaseoffset` (item 7), category C, approved by the maintainer on 2026-12-22.
- **Found while fixing (2026-12-21):**
  - `phaseoffset` on an eclipse-only model isn't category B: that model runs today, and the golden baseline `lc_eclipse_sin_phase_curve` stores its result with the parameter ignored. The Cowan & Agol, Lambertian and kelp terms are ignored in the same way, in four copies of the code. It went in its own PR, with the maintainer's approval: all of them now act without a transit, and only that baseline changed. (`kelp` isn't installed in the test environment, so its terms share the code but were not run.)
  - For RVs, `return_components` gives `components['lm']` at every posterior sample, not its median as for every other component and for photometry. The fix changes the shape of the output, and eleven golden baselines store it: also category C, approved by the maintainer on 2026-12-22 and done on `p1/rv-linear-model-component`.
  - Item 9: `linearmodels.rst` defines linear models for each instrument, so regressors under `'lc'` or `'rv'` raise. A `theta0_lc` prior alone still makes the model global, with no other effect.
  - An instrument's celerite GP with regressors in descending order was accepted by juliet's check and then failed inside celerite. The check now accepts ascending order only, as celerite does, and `gps.rst` no longer says otherwise.
- **Do**, one commit each, inside the existing functions (the scope at the top of phase 1 lifts the earlier limit to fixes of a few lines). Only what the scope leaves for 3.0 stays a strict xfail.
  1. Set `original_GPregressors` when the model is built, so `evaluate(inst)` works on a global GP before any `t=` call (#125 and the first row of the Opus matrix).
  2. Restore `noise_model.X` after a per-instrument `t=` evaluation, so a later `evaluate(inst)` works.
  3. Wrap the body of `evaluate_model` in `try/finally` so `self.inames` and the instrument times are restored after an exception.
  4. Review and merge PR #137 for #132, keeping its author's credit.
  5. Make the RV linear model work with `t=` (the rest of #128).
  6. **Category C, with approval:** when the posterior has fewer samples than `nsamples`, use the number available, so `evaluate()` no longer returns a median over zero rows (section 2.6). The CHANGELOG entry says who is affected: anyone who called `evaluate` without `all_samples=True` on a posterior of fewer than 1000 samples, mostly short emcee runs.
  7. Also fixed here (scope above): the t= path of global photometric GPs (it uses variables only the RV path defines); `return_components` for an instrument without a transit, and RV components sized for one instrument; `evaluate()` with no instrument (`dictionary[None]`); a regressor dictionary, which the docstring asks for, against the array the code needs; replacing the non-linear function's regressor at evaluation; the RV `t=` path and `ndatapoints_per_instrument`; scalar `parameter_values` that silently ignore `t=` (raise, at least); `sort_GP` with a one-dimensional regressor; a shared `sigma_w_A_B` with a GP; `phaseoffset` on an eclipse-only model; an instrument named like a GP parameter (B, C, L, Q...).
  8. `load` keeps the user's dictionaries by reference, and a global celerite GP sorts them in place: work on copies.
  9. A global linear model (`theta0_lc` with `linear_regressors_lc={'lc': ...}`) is sampled and silently ignored: its likelihood equals the model's without it (found in step 1.4). Apply it, or raise if a global linear model isn't meant to be supported; the docs (linearmodels.rst) decide which.
- **Done when:** the matching xfails are removed, and the count of the remaining ones is reported.

#### Step 1.6: small utilities and prior names

- **Category:** C for items 1 to 3 and 5, B for items 4, 6 and 7. **Depends on:** 0.3. **Status:** done on `p1/utilities-and-priors` (2026-12-22), one commit per item; items 1, 2, 3 and 5 approved by the maintainer.
- **Found while fixing (2026-12-22):**
  - No golden baseline moves: they evaluate posteriors of identical samples, whose median and bounds don't depend on item 2. `posteriors.dat` of the persistence fixture (200 samples) changed, and was written again.
  - Item 2: the two bounds were one sample too high as well as the median. All three moved.
  - Item 5: the inclination was also wrong with both `ecc` and `omega` fixed (taken as circular), and with fixed `(s)ecosomega`, `(s)esinomega` (approved as part of item 5). `writepp` raised `KeyError` with a fixed `rho`, or with half of such a pair fixed: fixed too. `posteriors.dat` is only written if it doesn't exist, so an old one has to be deleted to be corrected.
  - Item 4: `load` now refuses periods out of order with truncated normals, as with normals.
  - Item 9: what an output folder lacks isn't one argument but `ld_laws`, the supersampling options, `matern_eps`, `george_hodlr`, `non_linear_functions` and `extra_loglikelihood`. Saving them needs a new file and a rule for conflicts, so it isn't small: documented in 2.2.11, left for 3.0, where the spec (step 2.2) can be saved. The strict xfail stays. Fixed instead: `non_linear_functions` was ignored for light curves read from files (category C: the parameters were sampled and had no effect).
- **Do**, one commit each, each with approval:
  1. `evaluate_beta` tests `x`, not the hyperparameters.
  2. `get_quantiles` gives the true median for even-sized input.
  3. `bin_data` uses every point in each bin.
  4. Lower-case the distribution name once, where priors enter `load`, so the nine raw comparisons in section 2.4 behave the same for prior dictionaries as for prior files. Don't modify the user's dictionary: normalise a copy. Fix `'truncated normal'` in the period-order check in the same commit.
  5. `writepp`: convert `omega` to radians in the two branches where only one of `ecc` and `omega` is free, so `inc_pN` in `posteriors.dat` is right. Only the derived `inc` line changes.
  6. `readpriors` skips blank lines and lines of whitespace.
  7. The `Exponential` prior (decision D12, decided): keep what it computes, a Gamma distribution of shape `a` and scale 1, and say so in the docs and the docstring. Return a scalar in place of the one-element array, checking that no sampled value changes.
  8. `save_priorfile` writes an exponential prior's single hyperparameter.
  9. Check the file round trip: `load(out_folder=...)` doesn't write one argument, so a reload falls back to the default (`test_file_round_trip.py`). Fix it if the fix is small.

#### Step 1.7: packaging hotfix and input warnings

- **Category:** B. **Depends on:** 0.2.
- **Do:**
  1. `setup.py`: `extras_requires` becomes `extras_require`, and `python_requires` becomes the lowest version CI passes on (decision D6).
  1b. Add `setuptools` to `install_requires`. Found in step 0.2: in a fresh Python 3.12 environment `import juliet` fails, because batman 2.5.3 imports `distutils`, which Python 3.12 removed and only setuptools still provides. Conda environments hide this because they ship setuptools.
  2. Make `juliet/plots.py` importable on current matplotlib, or empty it. Its import of `mpl_toolkits.axes_grid` fails today.
  3. Warn, without raising, on NaN or infinite values in the data (#41), and on `light_travel_delay=True` together with a `t_secondary` prior (#119).
  4. `load.save()` copies files with `shutil.copyfile` in place of `os.system('cp ...')`. Same for the `rm -r` in `get_all_TESS_data`.
  5. Add `import pickle` to `fit.py`, so it no longer depends on the star import from `utils`.
  6. Warn at `load` when an instrument name contains `_`, or contains `-` while `ld_laws` names instruments. Both are certain to be misread today (section 2.6).
  7. Name the parameter in the error for an unknown GP parameter name (today "KeyError: None").
  8. A clear error when the MultiNest output path is longer than MultiNest accepts, in place of its own failure.
  9. Warn when `non_linear_functions` is given for RVs, which ignore it, and raise a clear error for shared RV instrument parameters (`sigma_w_A_B`), which only photometry supports.
- **Don't:** add any check that could reject an input that runs today.
- **Status (2026-12-22):** done, on branch `p1/packaging-and-warnings`. Where it differs from the list above:
  - Item 1 (D6): `python_requires='>=3.10'`. CI no longer installs setuptools by itself, so it tests item 1b.
  - Item 2: `plots.py` had only unused imports, so it is empty now. `__all__` also names `load`, `model` and `gaussian_process`.
  - Item 6: `-` is fixed instead of warned about (`ld_laws` splits on the last `-`; it raised an error before). For `_`, RV instruments give the warning only with a GP or a linear model, since plain RV models work.
  - Item 8: measured with MultiNest 3.10. Output paths of up to 78 characters (`out_folder` of 69) work; from 79 the fit fails after sampling, and from 100 Fortran stops Python. Later MultiNest versions accept longer paths, so juliet warns before the run and raises the clear error only if the results are missing after it.
  - Item 9: the error for shared RV parameters comes when the model is built, not in `load`, which worked. A `non_linear_functions` key that is no instrument also gives the warning.

#### Step 1.7b: guard against stale results

- **Category:** C (decision D11, decided). **Depends on:** 0.3.
- **Background:** the first two rows of section 2.6. juliet treats any existing `<prefix>posteriors.pkl` as the answer, in the output folder or, when none is given, in the current directory.
- **Do:**
  1. From now on, store in the result pickle a fingerprint of the fit: a hash of the data arrays, the regressors, the prior dictionary and the model options. Old pickles don't have one and stay readable.
  2. When a pickle is found and its fingerprint matches, load it, with or without an `out_folder`. Reloading a finished fit behaves as today.
  3. When the fingerprint differs (decision D11, decided):
     - **explicit `out_folder`:** raise an error that names the folder, says that its results were made with different data, priors or options, and tells the user to choose a new folder or delete the old results. Never overwrite a finished fit.
     - **no `out_folder`:** ignore the pickle found in the current directory, say so in one printed line, and run the fit.
  4. When a pickle has no fingerprint (written before this version), load it as today. Warn loudly if its parameter names differ from the priors, or if no `out_folder` was given. "Same model, different data" can't be detected for these files, and the docs say so.
  5. Leave `load.save()` as it is, and include in the same error the case where `priors.dat` or the data files in the folder differ from the inputs.
- **Don't:** change the file names or the pickle's existing keys. The fingerprint is one new key.
- **Done when:** the two-fits xfail of step 0.3 passes, and loading every fixture and every reference bundle's folder still works.
- **Status (2026-12-22):** done, on branch `p1/stale-results-guard`; tests in `tests/contract/test_stale_results.py`. Where the list above left a choice:
  - The fingerprint is a dictionary with one entry per prior, instrument and option (data as hashes), so the error lists what differs. Data are hashed with the ten decimals of juliet's files, so a folder read back matches.
  - Item 3, no `out_folder`: the old results file is renamed to `<name>.old` when the new one is saved. UltraNest then samples in a new subfolder, since it refuses to resume from the points of another fit (checked with real fits).
  - Item 5: the folder's files are compared even if it has no results, or old ones, so changed data are detected for old results too when there is an `out_folder`. `load.save()` now does the comparison, and writes each file under a temporary name first, so MPI processes never read half a file. It still never overwrites.
  - The sampler, its options and `starting_point` are not compared. A function given by the user (`non_linear_functions`, `extra_loglikelihood`) whose source changed gives a warning only.

#### Step 1.7c: live points and the transit parametrization in the tutorials

- **Category:** documentation. **Depends on:** 0.5b.
- **Background:** ref-2.2.10 (step 0.5b) fitted the tutorials' datasets with their own priors and juliet's default of 500 live points. The wrong modes in the transit fits came from the r1, r2 parametrization: the references now fit p and b, and the tutorials should do the same (item 4). Static dynesty then often converges on a wrong mode: in two of three repeats, the TOI-141 transit (`quicktest.rst`, `jointfits.rst`) and HATS-46 (`transitfits.rst`) came out as grazing giants instead of the planets. The RV fits with two and three planets (`rvfits.rst`), the K2-32 fit of the paper, and the GP fits (`gps.rst`) also moved between modes. A user who follows these tutorials can get a wrong answer without any warning.
- **Do:**
  1. In each of those tutorials, pass `n_live_points` large enough that repeats agree (2000 in the references) and say in one sentence why: with few live points, nested sampling can miss the mode that holds most of the evidence, and the way to check is to run the fit twice.
  2. In the fit documentation (`juliet.fit`), say the same next to `n_live_points`, and recommend comparing lnZ and posteriors between two runs, or with a second sampler, when a posterior may have several modes.
  3. Don't change juliet's default (500): a new default changes every existing user's results, which is a 3.0 decision.
  4. Replace `r1_pN` and `r2_pN` with `p_pN` and `b_pN` in the tutorials' priors (`quicktest.rst`, `jointfits.rst`, `transitfits.rst`, `gps.rst`, `linearmodels.rst`, `ttvs.rst`), and say in the prior documentation that r1, r2 is kept for old fits but not recommended. The paper's prior files stay as published.
  5. In `jointfits.rst` (TOI-141), remove the two stretches of the TESS light curve that Espinoza et al. (2020, Section 2) remove: BJD − 2457000 from 1347.5 to 1349.3 (increased pointing jitter) and after 1352 (a drop in flux), and say why. Without them, the TESS jitter comes out 16 ppm above the paper's (R5, 0.5c).
  6. In `transitfits.rst` (HATS-46), add a prior on the stellar density and say why: with one TESS sector and no density prior, b and a/R* trade off, and a/R* comes out 2σ above the four publications that agree on it (R6a–c, 0.5c).
  7. The literature test marks these differences in `EXPLAINED` (`tests/scientific/test_tutorials.py`). Once the tutorials change, the next reference fits them as the tutorials do; remove those entries when the new fits agree.
- **Done when:** the tutorials' text and code use the new values, and the tutorial replay test (`tests/contract/test_tutorial_replay.py`) passes.
- **Status (2026-12-22):** done, on branch `p1/tutorial-live-points`. All the figures that come from fits, and the numbers in the text, were remade with MultiNest (importance nested sampling off, one seed). Where the list above left a choice, or it changed:
  - Item 1: with p and b, 500 live points are enough for the transit fits (`quicktest.rst`, `transitfits.rst`, `ttvs.rst`, `linearmodels.rst`, HATS-46 in `gps.rst`), so they use juliet's default. 2000 are used where the second planet's period is free: the two- and three-planet and trend fits of `rvfits.rst`, the RV GP fits of `gps.rst` and `jointfits.rst`. Repeats agree: lnZ to 0.35 or better, 0.43 for the linear trend. Run only once: `linearmodels.rst`, the one-planet RV fit, the transit-times fit of `ttvs.rst`, and the detrending and detrended-transit fits of `gps.rst`. The two joint fits of `jointfits.rst` took 5.2 and 6.4 hours on a busy laptop.
  - The prior on `t0_p2` (TOI-141) moved from 2458325 to 2458330, to 2458327 to 2458332. The old one cut the 4.760 d solution at both edges. The two solutions (4.785 and 4.760 d) remain, and the text says so.
  - The stellar density prior (item 6) is also in the HATS-46 fits of `ttvs.rst` and `gps.rst`.
  - Item 7: the catalog has three new datasets for the next reference, R5b (TOI-141 without the two stretches), R6d and R6e (HATS-46 with the density prior). R5 and R6a to R6c stay, to compare with ref-2.2.10, and so do their `EXPLAINED` entries. R4b, R4c, R8a and R8b keep the old `t0_p2` prior, to avoid more server time. Local fit of R5b: TESS jitter 111 ± 4 ppm.
  - The ten blocks of the tutorials that raised an error, planned for step 7.4, were fixed here, since the figures needed them. `FAILING` in the replay test is empty.
  - lnZ from dynesty (static, 500 or 2000 live points) is lower than MultiNest's, by 1.7 (R3, HATS-46) to 7.7 (the HATS-46 joint fit), with the same posteriors where compared. Compare log-evidences only within one sampler.
  - Left: `docs/notebooks/Using juliet for TESS analysis in 5 minutes.ipynb` still samples r1, r2, with stored outputs. R4d in the catalog is one planet with a trend, while the tutorial has two.

#### Step 1.7d: document what never reached the docs

- **Category:** documentation. **Depends on:** 1.1 to 1.7c (each fix has already corrected the pages it touches).
- **Do:** write the user documentation of the features in the table at the top of phase 1 that are in the code but not in the docs: eclipses, phase curves and light-travel delay (`fp`, `t_secondary`, `phaseoffset`), `non_linear_functions`, `extra_loglikelihood`, the u1/u2 and c1–c4 limb-darkening coefficients, `dynesty_save_states` and `dynesty_resume`, `ecclim`, `starting_point`, catwoman and kelp, `CeleriteDoubleSHOKernel`. Each says what it does in 2.2.11 and since which version it exists, and its units. Fix the GP tables of `priorsnparameters.rst` kernel by kernel, with a `.. versionchanged:: 2.2.11` note where only the documentation changed ("Before 2.2.11 this page gave X; the code has always used Y").
- **Done when:** every row of that table is documented or struck through with the reason, and the tutorial replay test passes.
- **Status (2026-12-23):** done, on branch `p1/documentation-gaps`. Only documentation and docstrings changed. Every row of the table at the top of phase 1 is documented: the ExpSine2, TTV, double SHO, `evaluate`, `get_quantiles`/`bin_data` and MultiNest rows by the steps they name, the rest here, in `priorsnparameters.rst`, `gps.rst` and the docstrings of `load` and `fit`. Everything was checked by running the code, except the kelp models: kelp doesn't build in our environments, so they are documented from the code. Also added: the multi-dimensional Matérn 3/2 and the Matérn + SHO kernels, and radius ratios for each instrument, which weren't in the docs either.
- **Found on the way** (documented as they were here, and fixed in step 1.7e):
  1. The `george` kernels (`SEKernel`, `M32Kernel`) with n external parameters have n times the variance `GP_sigma**2`. Fixing it changes results (category C).
  2. `dynesty_resume=True` with `dynamic_dynesty` starts again from the beginning unless `resume=True` is given too. Static `dynesty` resumes either way.
  3. `catwoman` transits raise an error when combined with an eclipse, or with the nonlinear limb-darkening law.
  4. `starting_point` is ignored without a warning if the priors are in a file.
  5. The exponential and power2 laws with `q1`, `q2` raise an `UnboundLocalError` instead of a clear message; so do `C1`, `D1`, `C2`, `D2` given for other instruments than `fp` (a `KeyError`).
  6. `docs/tutorials/photometry.rst` is a leftover from the first version of the docs, in no table of contents.

#### Step 1.7e: fix what step 1.7d found

- **Category:** C for the kernels (approved by the maintainer), B for the rest. **Depends on:** 1.7d.
- **Do:** fix the six items listed in step 1.7d, with tests, docs and CHANGELOG entries.
- **Status (2026-12-23):** done, on branch `p1/remaining-bugs`. The kernels' variance is `GP_sigma**2` whatever the number of external parameters, checked against dense matrices (`tests/unit/test_gp_dense.py`); eight golden baselines (`gp_*_two_regressors`) were updated. catwoman transits work with eclipses, phase curves and the nonlinear law, checked against batman with equal halves (`tests/unit/test_catwoman.py`); in the eclipse, the planet is a disk with the area of the two halves.
- **Found on the way:**
  1. The Lambertian phase curve (`aglambert`) of an instrument with TTVs used the orbit, radius and eccentricity the model was created with, not the ones being fitted. Fixed here (category C, approved by the maintainer); no baseline has this case. It also raised an error with supersampling. The four copies of its equation are now `utils.lambertian_phase_curve`.
  2. Left for 3.0 (decided by the maintainer): with `p1` and `p2`, transits with `b > 1 + min(p1, p2)` are rejected, although those up to `1 + max(p1, p2)` can graze the star.

#### Step 1.8: release 2.2.11

- **Category:** none. **Depends on:** 1.1 to 1.7e.
- **Do:**
  1. The maintainer runs `validation/run_reference.py --reference ref-2.2.11 --all --repeats 3` on the server with `dev-2.2.11` installed, and pushes the bundles. Then `ref-2.2.11-samplers`, the same juliet with the newest release of every sampler (`validation/README.md`, step 4b).
  2. Run `validation/compare_references.py ref-2.2.10 ref-2.2.11`. Every difference beyond the thresholds must be explained by a phase 1 fix. Report the table and the overlay plots.
     - **Status (2026-12-24):** `ref-2.2.11` is done (38 runs, 3 repeats each, no failures), and compared.
       - S1a and S1b moved, as expected: the TTV fix (#135). lnZ rises by 111 and 204, and the fits recover the truth.
       - Seven static dynesty runs are beyond the thresholds: R3, R9a and S5 (a parameter by 0.1 to 0.5 sigma), and R4b, R4c, S3 and S6 (lnZ). The cause is the random numbers: 2.2.10 dropped the seed of static dynesty (#138), 2.2.11 passes it. The likelihood did not change: with the same seed forced on both versions (60 live points), R3, R4b, R4c, R9a, R9b, S2, S3, S5 and S6 give the same samples, calls and lnZ, number for number; the runs that were already seeded in 2.2.10 (the other samplers) agree; and the replay test passes. The thresholds are narrower than the scatter between unseeded runs for these datasets (the three repeats of R4c in 2.2.10 span 14 in lnZ).
       - Against the literature, one new difference: R6d `p_p1`, 2.3 sigma from Brahm et al. (2018), marked in `EXPLAINED`.
       - **`ref-2.2.11-samplers` (2026-12-25)** is done too: 38 runs, 3 repeats each, no failures; dynesty 2.1.5 → 3.2.0 and UltraNest 4.5.0 → 4.6.3, nothing else changed. Eight dynesty runs moved (warnings): R3, R9a, S3, S5, S6, and dynamic dynesty on R3, R4b and R5, all of which scatter between repeats of one version too. A1 agrees with every sampler. Run times are the same.
       - Against the literature, one new difference: R5b `rho` and `b_p1` (2.6 and 2.2 sigma), marked in `EXPLAINED` (decided by the maintainer): they trade off, and each run covers part of the range, even with 2000 live points.
       - `lnZerr` is often too small: with dynesty 3.2.0, which changed its formula, the scatter between repeats is typically 3.5 times larger, and up to 31. `validation/evidence_scatter.py` measures it, `docs/developers/validation.rst` shows it, and the tutorials that compare evidences warn about it.
  3. Finish the CHANGELOG, with a "Documentation" section listing what earlier versions documented badly (the table at the top of phase 1). Merge `dev-2.2.11` into `dev` and run the code suite and the replay test there.
     - **Status (2026-12-25):** the CHANGELOG is finished, and `dev` passes all tests with `dev-2.2.11` merged (PR #177 and before). The CHANGELOG starts with a table of the fits that may have to be repeated.
  4. Merge `dev` into `master` and tag `v.2.2.11`. The maintainer publishes.
     - **Status (2026-12-25):** merged and tagged (`d0401aa`), with all checks passing on `master`. Published on PyPI on 2026-12-25 and as a GitHub release on 2026-12-26, and the fixed issues are closed.
  5. Once 2.2.11 is on `master`, close the issues phase 1 fixed, each with a one-line comment that the fix is in 2.2.11. Each step PR has already commented on its issues. The list grows with each step; so far:
     - #135, multi-planet TTVs (PR #161);
     - #138, dynesty keywords (PR #162);
     - #125, #128 and #132, `evaluate` with `t` (step 1.5, PR #164). Close PR #137 too, whose fix #164 includes with its author's credit;
     - #94, capitalised distribution names, and #91, the `ModJeffreys` prior missing from the docs (step 1.6).
     - #41, NaN values in the data, and #119, `light_travel_delay` with a `t_secondary` prior (step 1.7).
     The issues commented on but already closed need nothing more: #110 and #109 (also fixed by #161 and #162), and #118 (corrected by #160; its last question to a user is open).
  6. Create `dev-3.0` from the `v.2.2.11` tag, and set its version to `3.0.0.dev0`. Done (2026-12-25).
- **Done when:** the maintainer has published, and the issues fixed here are closed.

### Phase 2: foundations

#### Step 2.1: orbit and parametrization functions

- **Category:** A. **Depends on:** 1.8.
- **Do:**
  1. Create `juliet/orbits.py` with pure, vectorized functions: `(r1, r2, pl, pu) → (b, p)`; `(rho, P) → a/R*`; each eccentricity form to `(e, ω)`; `(a, b, e, ω) → inclination`; the time of transit to and from the time of periastron; and the derived quantities `writepp` computes (duration, depth and the rest).
  2. Unit test each against the paper's formulas and against the values `generate_lc_model`, `generate_rv_model` and `writepp` produce today.
  3. **Pin the ω convention.** For an eccentric orbit, record the phase of the transit and of the RV maximum that batman and radvel give for the same `omega_p1`, state in the module docstring whose argument of periastron this is, and freeze it in a test.
  4. In separate commits, make `writepp`, then `generate_rv_model`, then `generate_lc_model` call these functions. `posteriors.dat` for the fixture and all baselines must be unchanged.
- **Don't:** change constants. `G` stays as it is (#37 is a separate category C decision).
- **Status (2026-12-26):** done, on branch `p2/orbits`. Where it differs from the text above:
  - `writepp` computes no durations or depths, so there was nothing to move. They come with `derived_samples()` (step 5.3).
  - The function for the inclination is `cos_inclination`: the light curves need the cosine, to reject the orbits for which it is 1 or more.
  - There was no solver for Kepler's equation. Step 9.0, the first to need one, added `eccentric_anomaly`.
  - **ω convention:** `omega_p1` is the argument of periastron of the **star's** orbit, from the node where the star moves away from us, for both batman and radvel. The planet's is 180° larger. It is in the module docstring, in the docs, and in the tests, which check it against an orbit written independently.
  - **Nothing changed:** 544 `posteriors.dat` files are identical byte for byte, and the models of 9000 random RV orbits and 31800 random transiting ones are identical bit for bit.
  - **Speed:** the nine benchmarks are within 1% of 2.2.11. They have no `r1`/`r2`, which I timed apart: 0.2 to 0.3 µs slower per call with numpy numbers (under 2% for a transit of 1000 points).
  - **Two defects found, not fixed here (category A):** `a_p1` is missing from `posteriors.dat` when `rho` or `P_p1` is fixed (strict xfail in `test_review_findings.py`), and `inc_p1` is only written for fits with `r1` and `r2`, not with `p` and `b`. See step 5.3.

#### Step 2.2: `ModelSpec` from the legacy dictionaries

- **Category:** A. **Depends on:** 2.1.
- **Do:**
  1. Create `juliet/spec.py` with frozen dataclasses for everything in section 3.1, idea 1. Leave room for a data kind other than `lc` and `rv`, for auxiliary data columns, and for system-level parameters, without implementing them. Include everything that defines the model today, wherever the user passed it (section 2.6): the `fit` arguments (`pl`, `pu`, `ecclim`, `ta`, `light_travel_delay`, `stellar_radius`, `stellar_teff`, the kelp options) and the `load` arguments (`matern_eps`, `george_hodlr`, supersampling, limb-darkening laws, `non_linear_functions`, `extra_loglikelihood`). User callables and filter arrays appear in the JSON snapshot by name and shape only.
  2. Write `spec_from_legacy(dataset, lc_model, rv_model)`, which fills the spec from `lc_options`, `rv_options`, the `*_iname` dictionaries, the TTV tables and the GP objects. It parses no parameter name itself.
  3. Snapshot the spec, as JSON, for every golden configuration and for R1 to R9. These snapshots become the acceptance test of step 6.2.
  4. Add `dataset.describe()`, printing the spec in the format shown in the Opus plan's Priority 4. Nothing else uses the spec yet.
- **Done when:** the snapshots exist and `describe()` output has been reviewed on K2-32.

### Phase 3: noise

#### Step 3.1: kernel classes and registry

- **Category:** A. **Depends on:** 2.2.
- **Do:** as in the Opus prompt 2A, items 1, 2 and 6, with two differences. Each kernel class takes its parameter bindings from the spec, not from prior-name strings. `tests/support/kernels.py` already holds the closed forms, so move those into each class's `value()` and have the dense test iterate over the registry.
- **Don't:** change a convention. Remove `CeleriteTripleSHOKernel` only after showing it is unreachable.

#### Step 3.2: noise models

- **Category:** A. **Depends on:** 3.1.
- **Do:**
  1. Create `juliet/noise/models.py` with `WhiteNoise`, `PerInstrumentGP` and `GlobalGP`, sharing `log_likelihood(residuals, variances, params)` and `predict(residuals, variances, params, X_new)`.
  2. **`predict` never modifies the object:** it takes the conditioning inputs and the new inputs as arguments.
  3. Move the bodies of `get_log_likelihood` and `get_GP_plus_deterministic_model` into these classes, and make `juliet.gaussian_process` a wrapper with the same constructor and attributes.
  4. Keep the hidden white-noise term of global george GPs exactly as it is (Opus decision 8), and document it in the class.
- **Done when:** all baselines and the replay tests pass, and the pickling test from step 0.3 still passes.

### Phase 4: forward models

These steps first shrink `generate_lc_model` in place and then move it. Doing the extraction inside `fit.py` first keeps each diff reviewable.

#### Step 4.1: extract the parameter handling

- **Category:** A. **Depends on:** 2.2.
- **Do:** inside `fit.py`, extract into module-level functions that take the spec and the parameter dictionary and return plain values: limb-darkening coefficients for an instrument; the orbital elements of a planet as seen by an instrument, using `orbits.py`; the TTV-shifted times of a planet; and the validity checks that set `modelOK`. Replace each inline block with a call. One commit per function.

#### Step 4.2: one copy instead of four

- **Category:** A. **Depends on:** 4.1.
- **Do:**
  1. Before changing anything, add golden configurations for TTVs combined with an eclipse and with each phase-curve model, in both `log_like_calc` modes. The Opus plan suspects that these paths use unshifted times. Whatever they do today is frozen, and anything that looks wrong is reported.
  2. Merge the four copies of the transit, eclipse and phase-curve logic (likelihood or not, TTVs or not) into one function. The only difference between likelihood and evaluation mode is whether per-planet arrays are kept.
  3. If item 1 shows wrong physics, propose the fix as a separate category C step.

#### Step 4.3: signal registry

- **Category:** A. **Depends on:** 4.2.
- **Do:** create `juliet/models/phase_curves.py` with one class per model (sinusoid, Cowan & Agol, Lambert, and the three kelp models). Each declares its parameters and an `evaluate`. Replace the long flag conditions with a registry lookup driven by the spec. Verify the interface by writing a toy model that exists only in a test, and by checking how small PR #134 (depth) would become.

#### Step 4.4: move and finish photometry and RVs

- **Category:** A. **Depends on:** 4.3, 3.2.
- **Do:**
  1. Create `juliet/models/photometry.py` and `juliet/models/radial_velocity.py`, holding functions of `(spec, params, times, regressors, cache)` that return the deterministic model and its named components. Dilution and flux offset follow Eq. 5 of the paper, and the linear and non-linear terms Eqs. 1 and 2.
  2. Use one implementation of the linear model for both.
  3. `model.generate_lc_model` and `generate_rv_model` become wrappers that call these with the fitted times and fill `self.model[...]` exactly as today.
  4. The cache must reuse batman and catwoman objects between likelihood calls. Benchmark. Planets with TTVs and models with `light_travel_delay` build a new batman object on every call today, because their times depend on the parameters. Keep that, and don't try to cache it in this step. A faster scheme (shifting `t0` per transit window in place of the times) is a separate proposal, since it changes numbers at the rounding level.
- **Done when:** `generate_lc_model` is under about 100 lines, all baselines and replay tests pass, and the benchmark is within 5%.

### Phase 5: evaluation

#### Step 5.1: the stateless predictor

- **Category:** A (new code, not yet used by the legacy path). **Depends on:** 4.4.
- **Do:** create `juliet/predict.py` with one function for every data kind and noise mode:

  ```text
  predict(spec, data, samples, instrument=None, t=None, regressors=None)
    1. deterministic model at the DATA times     → residuals, variances
    2. deterministic model at the REQUESTED times (phase 4 functions, own cache)
    3. noise.predict(residuals, variances, params, X_new)
    4. return every sample of the full model and of each component
  ```

  A single dictionary of scalars is treated as one sample. For the `T` parametrization, compute `P` and `t0` from the transit times of every instrument, as the likelihood does, when the samples don't already contain them: today `evaluate` reads them from the posterior, where `fit` stored them (section 2.6). Test it against today's `evaluate` for every cell of the evaluation matrix that works today.

#### Step 5.2: `evaluate_model` on top of it

- **Category:** B. **Depends on:** 5.1.
- **Do:**
  1. Rewrite `evaluate_model` as argument handling plus a call to `predict` and a summary function. Keep the signature and the order of every returned tuple, including the per-component medians that #56 describes.
  2. `evaluate(inst)` on a global model returns that instrument's points, and `evaluate()` returns the whole model in the order of `self.t` (already decided).
  3. Accept `GPregressors` as an array or a dictionary, and correct the docstring.
  4. `load` copies its input dictionaries.
  5. Remove every evaluation xfail that now passes. Add a seeded test that calls `evaluate` in random orders and checks for identical results and unchanged state.
  6. Draft replies for #121, #125, #128 and #132.
- **Done when:** no xfail remains in `test_evaluate_matrix.py`, or each survivor is explained.

#### Step 5.3: structured results and derived parameters

- **Category:** B (additions). **Depends on:** 5.2.
- **Do:**
  1. Add `evaluate_full(...)`, returning a `ModelEvaluation` dataclass: times, median, quantiles, optional samples, and a dictionary of components (each planet, GP, linear model, non-linear model, trend, instrument offset), each with the same fields. Offer a choice between per-component medians and components taken from the sample closest to the median model, so they add up (#56).
  2. Add `results.derived_samples()`, built on `orbits.py`: `b`, `p`, `a/R*`, inclination, `e`, `ω`, durations and depths, for every posterior sample. It includes what `fit` already derives and stores among the samples: `T_pN_<inst>_<n>` from `dt`, and `P_pN`, `t0_pN` from `T`. Those stay in `posterior_samples` too, for compatibility. `posteriors.dat` keeps its format. It misses `a_pN` when `rho` or `P_pN` is fixed, and `inc_pN` when fitting `p` and `b` (step 2.1): `derived_samples()` must give both, and the maintainer decides whether `posteriors.dat` gets them too.
  3. Draft replies for #21, #40, #56, #61 and #115.
- **Milestone:** `3.0.0a1`, tagged on `dev-3.0`. The maintainer runs the reference fits as `ref-3.0.0a1` on the server, and `compare_references.py ref-2.2.11 ref-3.0.0a1` must show no difference beyond the thresholds.

### Phase 6: parameters, data kinds and the likelihood

#### Step 6.1: characterize name parsing

- **Category:** none (tests). **Depends on:** 2.2.
- **Do:** extend the spec snapshots of step 2.2 to edge cases: instrument names that contain each other, or that equal tokens such as `p1`, `rv`, `B` or `C`; more than 10 GP regressors; shared parameters across three instruments; every TTV name form; and prior files in the old `sigma_w_rv_<inst>` form. Record crashes as strict xfails.

#### Step 6.2: the grammar

- **Category:** A. **Depends on:** 6.1, 5.2.
- **Do:**
  1. Create `juliet/parameters.py`: a declarative table of every parameter family (name pattern, scope, units, which component uses it), and one `resolve(priors, data, options) → ModelSpec`.
  2. Run it alongside `spec_from_legacy` on every snapshot. They must agree exactly, including on the inconsistencies, which are listed for the maintainer.
  3. Switch consumers to the new resolver one family at a time, and delete the matching legacy parsing in `generate_datadict`, `model.__init__` and `gaussian_process` as each family moves. `lc_options`, `rv_options` and the `*_iname` attributes are then rebuilt from the spec for users who read them.
  4. Families register themselves, so a new data kind adds its families without editing the grammar.

#### Step 6.3: data containers, data kinds and the likelihood

- **Category:** A. **Depends on:** 6.2.
- **Do:**
  1. Create `juliet/data.py`: `InstrumentData` (times, values, errors, named auxiliary columns, linear and GP regressors, time scale) and a `DataKind` registry with entries for photometry and RVs.
  2. `load` fills these, and its existing attributes (`t_lc`, `times_lc`, `instrument_indexes_rv` and the rest) become views of them.
  3. Create `juliet/likelihood.py`: a `Likelihood` holding one term per data kind plus the extra likelihood, with `__call__(params)`. `fit.loglike` delegates to it. It must pass the pickling test.
  4. Replace the O(N²) loop in `sort_GP` with an inverse permutation (#120), checking that the indexes are identical.
  5. Make `convert_time` convert between the scales astropy supports. No baseline may change, and a result change for existing UTC or TDB inputs is a finding to report.

#### Step 6.4: consistency fixes and validation

- **Category:** B, and C where noted. **Depends on:** 6.3.
- **Do**, one commit each:
  1. Shared `sigma_w` and `mu` behave the same for photometry, RVs and GPs.
  2. RV `non_linear_functions` is implemented (Opus decision 3).
  3. (Done in 2.2.11, step 1.5: phase curves work for eclipse-only models, Opus decision 6.)
  4. Validation as warnings: unused priors, unphysical fixed values (#31), period order with mixed fixed and free periods (#54), and GP regressor length and order. Raise only for inputs that are certain to fail.
  5. A keyword or parameter that has no effect always produces a warning.
- **Report:** a table of every input that `load` now accepts, warns about or rejects differently.

#### Step 6.5: a new way to build a dataset (optional, decision D3)

- **Category:** B (addition). **Depends on:** 6.3.
- **Do:** add an alternative to the growing list of `load` keywords, without removing any:

  ```python
  dataset = juliet.load(priors=priors, datasets=[
      juliet.Photometry('TESS', t, f, ferr, ld_law='quadratic', gp_regressors=t),
      juliet.RadialVelocities('HARPS', t_rv, rv, rv_err),
  ])
  ```

  Both forms must produce the same spec and the same likelihood. The new form is the one astrometry will use.

### Phase 7: samplers, module split, packaging and docs

#### Step 7.1: sampler adapters

- **Category:** A, with one C commit. **Depends on:** 6.3.
- **Do:** as in the Opus prompt 5A, items 1 to 4. The dynesty keyword fix already landed in step 1.3, so the category C commit here covers only the other samplers' keyword filtering. File prefixes and pickle contents stay the same. Keep the Nautilus adapter as the acceptance test.

#### Step 7.2: results, input and output, and a thin `fit.py`

- **Category:** A. **Depends on:** 7.1.
- **Do:**
  1. Move reading and writing of data files, prior files, `posteriors.dat` and pickles to `juliet/io.py`, and posterior handling to `juliet/results.py`.
  2. `fit.py` keeps the four public classes as wrappers. `juliet.fit` must remain the class, as `from .fit import *` makes it today. Test the import surface.
  3. Replace the 19 bare `except:` statements with specific exceptions, one file at a time, checking that no baseline changes.
  4. Route `print` calls through `logging`, with a default handler that prints what is printed today, so `verbose` behaves the same.

#### Step 7.3: packaging

- **Category:** B. **Depends on:** 7.2.
- **Do:** as in the Opus prompt 5B, item 1. Add extras for `plots` and `astrometry`.

#### Step 7.4: documentation

- **Category:** none. **Depends on:** 7.2.
- **Do:** as in the Opus prompt 5B, items 2 to 6. The tutorial replay of step 0.3 becomes the docs' own test, and its xfails are fixed by correcting the docs.

#### Step 7.5: release 3.0.0

- **Category:** none. **Depends on:** 7.1 to 7.4.
- **Do:**
  1. Publish `3.0.0rc1` from `dev-3.0`. The maintainer runs the reference fits as `ref-3.0.0rc1`, and they are compared with `ref-2.2.11`.
  2. Ask the users who reported #121, #125, #128, #132 and #135 to try it on their own data.
  3. Release 3.0.0 when the suite passes and no report is open: merge `dev-3.0` into `dev`, then `dev` into `master`, and tag.

### Phase 8: plotting suite

#### Step 8.1: plot data

- **Category:** B (addition). **Depends on:** 5.3.
- **Do:** create `juliet/plots/data.py`, with functions that take `results` and return plain arrays ready to draw, built only on `evaluate_full` and `derived_samples`:
  - the phased light curve of one planet, with every other component removed, optionally binned;
  - the same for RVs;
  - the time series with the full model and each component;
  - residuals;
  - observed-minus-calculated transit times;
  - prior and posterior densities for a parameter.

  Add golden tests of these arrays.

#### Step 8.2: drawing

- **Category:** B (addition). **Depends on:** 8.1.
- **Do:**
  1. Create `juliet/plots/draw.py`: one matplotlib function per item above, each accepting an `ax` and returning it; a corner plot that includes derived parameters; and `results.plot_summary(out_folder)`, which writes the standard set for a fit (#27).
  2. matplotlib and corner are imported inside the functions.
  3. Test with the Agg backend that every function runs for every golden data kind and noise mode.
  4. Rewrite the tutorials' plotting code to use these, keeping the old code in one tutorial as an example of doing it by hand.
- **Note:** the old branches `origin/automated_plots` and `origin/errors_on_components` (both 2020) hold earlier attempts. Read them for intent, and don't merge them.

### Phase 9: astrometry

#### Step 9.0: astrometry through the extra likelihood (can start after 1.4 and 2.1, on `dev-3.0`)

- **Category:** B (addition). **Depends on:** 1.4, 2.1, and decision D4.
- **Do:**
  1. Create `juliet/models/astrometry.py` as a pure module: the position of the star's photocentre from the five astrometric parameters plus a Keplerian orbit in Thiele-Innes form, and its projection onto a scan direction for along-scan data. It uses `orbits.py` for Kepler's equation and for the conversion between transit time and periastron time.
  2. Unit test it against an independent implementation, and against closed-form cases: a circular face-on orbit, an edge-on orbit, and zero companion mass.
  3. Add a helper that builds an `extra_loglikelihood` dictionary from astrometric data, so a user can write the following on the legacy code:

     ```python
     astro = juliet.astrometry_likelihood(t, abscissa, err, scan_angle, parallax_factor, instrument='Gaia')
     dataset = juliet.load(priors=priors, t_rv=..., y_rv=..., yerr_rv=..., extra_loglikelihood=astro)
     ```

     The priors include the astrometric names, and `P_p1`, `t0_p1`, `ecc_p1` and `omega_p1` are shared with the RV and transit models automatically, because every sampled parameter reaches the extra likelihood.
  4. Add a synthetic joint RV and astrometry recovery test to the sampler layer.
- **Constraints from the code (section 2.6):** `load` needs photometry or RVs, so the bridge can't fit astrometry alone. (Tried on 2026-12-26 in a copy of the code: without that check in `load`, a dynesty fit with only an extra likelihood runs and recovers its parameters. Saving, reloading and the other samplers weren't tried.) A planet seen only by astrometry has no `K_pN`, `r1_pN` or `b_pN`, so juliet doesn't count it and the period-order check skips it: the helper must check the order itself. The object returned by `juliet.astrometry_likelihood` must be an instance of a module-level class, so it pickles for `nthreads`.
- **Limits to state in the docs:** no `results.astrometry.evaluate`, no astrometry in `posteriors.dat` beyond the sampled parameters, and no plots, until step 9.2.
- **Status (2026-12-26):** done (PR #184), and the names approved by the maintainer. Its release as 2.3.0 is being prepared: the PR into `dev`, from the branch `release-2.3.0`, has the version and the CHANGELOG. Once it is on `master`, merge it into `dev-3.0`, whose version stays `3.0.0.dev0`. Where it differs from the text above:
  - **Reference fits (2026-12-28):** `ref-2.3.0` has the 38 runs with one repeat, made on the server with the same packages as `ref-2.2.11`. The 1000 stored samples of 37 runs are identical to those of 2.2.11, bit for bit. In the other, S1b (transit times), `P` and `t0` changed by rounding (1e-9 days), because #183 computes them in another way.
  - **Astrometry alone works** (the maintainer asked for it): `load` accepts an extra likelihood as the only data.
  - `juliet.astrometry_likelihood` is a class, and `load` takes the object itself. The old dictionary, `{'loglikelihood': function}`, still works.
  - **`results.astrometry` exists already,** with `evaluate` (the model at the data, with its components) and `orbit` (the position of the star at any time). There are no plots, but the tutorial has the code of two.
  - **Both sizes of the orbit are supported.** With `alphastar_p1` in the priors it is a free parameter, independent of `K_p1`. Without it, it is computed from `K_p1`, the inclination and the parallax, which needs no masses. That is what a joint fit of a planet needs.
  - The step 1.7b guard covers the astrometry: results of a fit to other astrometric data are not reused.
  - **Found and fixed on the way:** in 2.2.11, `fit` could never warn that the code of the function in `extra_loglikelihood` had changed (it looked for the source of the dictionary). My tests of step 1.7b missed it.
  - **Gaia-4, with the data of DR4** (the example of the tutorial). From the astrometry alone (13 parameters, MultiNest, a bit more than a minute): P = 578.4 ± 3.6 d, e = 0.41 ± 0.08, i = 121.2 ± 2.8° and M<sub>p</sub> = 10.8 ± 0.5 M<sub>J</sub>. With the 23 radial-velocities of Stefansson et al. (2025) as well (19 parameters, dynesty, three minutes): 575.9 ± 1.3 d, 0.33 ± 0.03, 120.6 ± 2.2° and 10.8 ± 0.4 M<sub>J</sub>. Yahalomi et al. (2026), with the same data and another code, get 578.6 ± 3.7 d, 0.404 ± 0.078, 120.6 ± 2.8° and 10.93 ± 0.54 M<sub>J</sub>, and 575.8 ± 1.2 d, 0.328 ± 0.022, 120.2 ± 2.2° and 10.85 ± 0.41 M<sub>J</sub>.
  - **A sampler can miss the right solution, and the tutorial says so.** In the joint fit with a period prior from 400 to 800 days, 3 of 14 dynesty runs ended in a wrong one, with jitters several times larger. With the prior of the tutorial, from 540 to 620 days, 21 of 21 were right. In searches for periods from 10 to 3000 days with the astrometry alone, MultiNest found the planet 4 of 4 times, dynesty 3 of 4 with juliet's options, and 8 of 8 with `walks=100` or `sample='rslice'` (4 runs each). MultiNest didn't finish the joint fit in 16 minutes. Marginalizing the five linear parameters (step 9.1) should make all these fits easier.
  - **Transits and astrometry of the same planet can be fit together** (the maintainer asked for it). The obstacle was that the transit model already defines the inclination, from `b_p1`, the stellar density (or `a_p1`), the eccentricity and ω, while the astrometry wanted its own `inc_p1` or `cosi_p1`: two inclinations for one orbit. Now the astrometry takes the one of the transit model, and `load` raises if a planet has both. A simulated Gaia-4b that transits is in the tutorial and in the sampler tests.
  - `juliet.get_all_Gaia_data` downloads the epoch astrometry of DR4, as `get_all_TESS_data` does for TESS. Its times are converted from TCB to TDB (about 20 s in these years).
  - **juliet's default options for dynesty fell short in the fit of the simulated transits and astrometry** (19 free parameters). Two fits of the same data differed by 20 in log-evidence (errors of 0.8) and by about 1σ in the eccentricity (0.29 and 0.33). With `walks=100` (two seeds) or `sample='rslice'` (one), the posteriors agree to within 0.2σ of each other and about half a sigma of an MCMC, but the log-evidences still go from 2770 to 2783. The tutorial uses `walks=100` and says why. Worth remembering for joint fits in general, and when choosing the defaults of 3.0.
  - **Accelerations** (the maintainer asked for them): `accelra` and `acceldec`, in mas/yr², the change of the proper motion per year, as `accel_ra` and `accel_dec` in Gaia's catalogues. Both or none. Gaia's nine-parameter solutions also have the derivative of the acceleration, which isn't included.
  - **Gaussian processes** (the maintainer asked for them, for unknown systematics): the same kernels and names as for the other data (`GP_sigma_Gaia`, etc.), through `gaussian_process` with `model_type='astrometry'`. The GP is a function of time, or of `GP_regressors` (e.g., the scan angle), added to the abscissas. It isn't a motion on the sky, which would need covariances with the cosine of the difference of the scan angles; that is an idea for step 9.2. In Gaia-4 (dynesty, `walks=100`), the log-evidence of the fit with the planet is 128.4 ± 0.6 without a GP, 127.1 ± 0.5 with one in time and 127.5 ± 0.6 with one in scan angle, and nothing changes in the orbit. With the GP and no planet it is 79.5 ± 0.4.
  - **Fixed on the way, in their own PRs, for 2.3.0** (approved by the maintainer on 2026-12-26): fits with transit times as parameters (`T_p1_instrument_n`) and radial-velocities raised a `KeyError` (#182), and the `P` and `t0` in their posteriors left out some of the times when a transit was in two instruments or a time was fixed (#183, category C). Also, on 2026-12-27: `evaluate` with a celerite GP at `GPregressors` not in ascending order returned wrong values without an error (#185, category C, by an outside contributor), and `load` rejected data in such an order for the GP of one instrument (category B). The GP of one instrument now orders the data internally. A global GP still orders the data of the `load` object (`sort_GP`), so its models come back in that order: changing it would break the scripts that use `dataset.t_lc` with them, so it is only documented.
  - **Limits, in the docs:** the astrometry isn't saved in the `out_folder`, and a planet with an orbit on the sky can't have its transit-timing variations as transit times (`T_p1_instrument_n`), only as perturbations (`dt_p1_instrument_n`).
  - **Found on the way, not fixed** (older than this step): batman stops with a `RuntimeError` for some orbits with eccentricities above 0.99, which wide priors on `secosomega_p1` and `sesinomega_p1` allow unless `fit` has a lower `ecclim`.

#### Step 9.1: design note

- **Category:** none. **Depends on:** 9.0.
- **Do:** write `docs/dev/astrometry_design.md`. Step 9.0 settled the names, the conventions for inclination and node, the relation between `K` and the size of the orbit, and the reference epoch (an argument, J2017.5 by default): once 2.3.0 is out, they can't change. To settle with the maintainer:
  - which data types come next: two-dimensional relative astrometry, Hipparcos–Gaia proper-motion anomalies;
  - relative astrometry (direct imaging). The maintainer asked, before the release of 2.3.0, if its names and conventions allow it. They do (checked on 2026-12-28 with a likelihood given as `extra_loglikelihood`, without changing juliet). The planet as seen from the star is at minus the orbit of `sky.orbit`, with the size of the relative orbit: the same `Omega_p1`, and an argument of periastron 180° larger, as in the formulas of `orbitize!` (equal to 1e-11 mas for an orbit of 400 mas). The epochs of β Pic b in Nielsen et al. (2020) give the orbit that they adopted, within 1σ. A simulated system with Gaia, RVs and relative astrometry gives back the orbit and both masses within 1.5σ. What it needs: a likelihood of its own (with the covariance of the two coordinates, and a plate scale and a north angle for each instrument); a parameter for the size (e.g., the total mass, as `a_p1` is a/R\*); more than one astrometric likelihood in `load` (now they can only be added in a function, which loses `results.astrometry`); and, for errors of tens of µas, the light-travel time across the orbit;
  - whether to marginalize the position, proper motion and parallax analytically. The model is linear in them, so a fit would have five parameters fewer.

#### Step 9.2: astrometry as a data kind

- **Category:** B (addition). **Depends on:** 6.5, 9.1.
- **Do:**
  1. Register an `astrometry` data kind: its auxiliary columns, its parameter families (system and per planet), the forward model from step 9.0, jitter in milliarcseconds, and white noise by default. The noise classes of phase 3 apply unchanged.
  2. Add `juliet.Astrometry(...)` to the new-style `load`, an `astrometry.dat` file format for input folders, `results.astrometry.evaluate(...)` through `predict`, and derived parameters such as the companion mass.
  3. The likelihood must equal that of step 9.0 for the same inputs, to the golden tolerance.
  4. Add golden configurations and plot-data functions for the sky track and for along-scan residuals.

#### Step 9.3: validation

- **Category:** none. **Depends on:** 9.2.
- **Do:** (step 9.0 did the first two for one system each, on a laptop. What is left is to do it with repeats, and to calibrate.)
  1. Synthetic: simulate Gaia-like epochs with a realistic scan law for a known companion, alone and with RVs, and recover the truth.
  2. Literature: Gaia-4 b, a planet with DR4 epoch astrometry, published RVs, and a joint solution to compare with ([Yahalomi et al. 2026](https://arxiv.org/abs/2611.41873), which also gives ω for the star's orbit). It replaces Gaia BH3, which I had proposed from memory.
  3. Add both to the scientific suite with calibrated thresholds.

---

## 7. Decisions for you

| # | Decision | My recommendation |
|---|---|---|
| D1 | **Versions and branches.** | **Decided:** fixes as 2.2.11 on `dev-2.2.11`, merged to `dev` and then `master`. The refactor is 3.0 on `dev-3.0`, cut from 2.2.11. No separate maintenance branch: `dev` is the 2.x line until 3.0.0. **Added (2026-12-26):** the astrometry of step 9.0 is released before the refactor, as 2.3.0. |
| D2 | **Where validation data and references live.** | **Decided (2026-11-24):** in this repository, under `validation/`, excluded from the built package. No separate repository. It must stay well inside GitHub's limits (files under 50 MB, repository well under 1 GB), so: 1 MB per fit, 15 MB per reference, and 100 MB for all references over the whole project. Bundles are written once and never regenerated in place, because every rewrite of a binary file stays in the history. |
| D3 | **A new-style `load(datasets=[...])`** beside the keyword form. | Yes. Astrometry needs per-point columns that the `t_x, y_x, yerr_x` pattern can't carry. |
| D4 | **Astrometry conventions:** names, and whether `K_p1` and the size of the star's orbit on the sky are sampled independently. | **Names, decided (2026-12-26):** `plx`, `pmra`, `pmdec`, `dra_<inst>`, `ddec_<inst>`, `sigma_w_<inst>`, and per planet `alphastar_p1`, `inc_p1` or `cosi_p1`, and `Omega_p1`. The maintainer chose `Omega_p1`, although it differs from `omega_p1` only by case, and confirmed `alphastar_p1` (`alpha_p1` is taken by kelp's phase curves). A planet that transits has `b_p1`, and no inclination of its own. **Sampling:** both. The names define the model: with `alphastar_p1` it is independent of `K_p1`, and without it, it comes from `K_p1`. Neither needs a stellar mass. |
| D5 | **Global GP likelihood errors return `-inf`** (step 1.4, item 3). | Yes, catching specific exceptions and counting them. |
| D6 | **Minimum Python version.** | The lowest that CI passes in step 0.2: 3.10. |
| D7 | **Commit the two plan files?** | **Decided (2026-11-24):** yes, under `docs/dev/refactoring/`. Done in step 0.1. |
| D8 | **The eight open decisions in the Opus plan's section 6.** | I agree with its recommendation on each. Steps 1.2, 1.4, 1.6, 6.4 and 3.2 are where they take effect. |
| D9 | **Where the reference fits run.** | **Decided:** the maintainer's server, returning the lightweight bundles of section 5.5. The weekly CI job runs only the fits that finish in an hour. |
| D10 | **Reading of "legacy mode".** | **Decided:** existing usage must keep working. |
| D11 | **What juliet does when it finds results that don't match the current data or priors** (step 1.7b). Today it returns them silently. | **Decided (2026-11-24):** a matching fingerprint always loads. On a mismatch, raise when `out_folder` was given, and refit when it wasn't. Files without a fingerprint load as today, with a warning when the parameter names differ. |
| D12 | **The `Exponential` prior** is a Gamma distribution of shape `a` (step 1.6). | **Decided (2026-11-24):** keep the behaviour and correct the documentation. No new prior for now. |

---

## 8. Sequence and risks

```text
0.1 → 0.2 → 0.3 ─┬→ 0.5a → 0.5b (server) → 0.5c → 1.1 … 1.7e → 1.8 (2.2.11, then cut dev-3.0)
      0.4 ───────┘         │
      0.6                  ↓
            2.1 → 9.0 (2.3.0) → 2.2 → 3.1 → 3.2 ─┐
                                 └→ 4.1 → 4.2 → 4.3 → 4.4 → 5.1 → 5.2 → 5.3 (3.0.0a1)
                                                                    │       └→ 8.1 → 8.2
                                            6.1 → 6.2 → 6.3 → 6.4 → 6.5 → 7.1 … 7.5 (3.0.0)
                                                                     └→ 9.1 → 9.2 → 9.3 (3.1)
```

| Risk | Mitigation |
|---|---|
| A refactor step changes results in a mode no test covers. | Posterior replay on nine real datasets on every PR. Step 4.2 adds goldens before merging code paths. |
| The reference fits are too noisy to detect small shifts. | Thresholds are calibrated from repeats. The exact comparison is the replay test, not the refit. |
| Phase 1 fixes disturb users in the middle of an analysis. | A "Changed results" entry per fix that states who is affected. `ref-2.2.10` against `ref-2.2.11` shows that nothing else moved. |
| The likelihood gets slower. | The benchmark of step 0.6 runs on every phase 3 to 6 step, with a 5% limit. |
| The refactor stalls halfway. | Every step leaves `dev-3.0` passing both suites, and the 2.x line on `dev` is untouched by it. Phases 0 and 1 are worth doing on their own. |
| The astrometry bridge of step 9.0 sets conventions that step 9.2 regrets. | The maintainer confirms decision D4 before 2.3.0 is released, and the step 9.0 module is the one step 9.2 reuses. |
| Upstream packages change during the work (dynesty 3, numpy). | The latest-dependencies CI job, and pinned baselines. |

**What this review didn't cover:**

- **I didn't re-run the Opus probes,** only its test suite.
- **I read all of `juliet/fit.py`, `juliet/utils.py`, `__init__.py`, `__main__.py`, `setup.py` and `pyproject.toml`** in the second pass, and ran probes for the findings marked **[ran]** in section 2.6.
- **I only skimmed** `KeplerOrbit.py` (706 lines, used only by the light-travel correction), `plots.py` (it can't be imported), the kelp functions' physics, and the scripts in `examples/validation/`.
- **I didn't run** catwoman, kelp, MultiNest, UltraNest or zeus paths, or anything with `nthreads`.
- **I read no fit output,** because no scientific fit has been run.
- **The astrometry section was a design, not a tested model.** Step 9.0 has since tested it.
- **GitHub issues were read through the public API** on 2026-11-24: the first 1100 characters of each open issue, without comments, and closed issues by title only.
