# Changelog
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed results
- **Grazing asymmetric transits:** fits with `p1_pN` and `p2_pN` now accept all the transits that can be seen, up to `b = 1 + p` with `p` the *larger* of the two radii. Before, `juliet` used the smaller one, so it rejected some grazing transits as if the planet didn't pass in front of the star: with `p1 = 0.05` and `p2 = 0.2`, for example, all the ones with `b` above 1.05, although at `b = 1.1` the transit can be deeper than 2000 ppm. **Who is affected:** fits of asymmetric transits, in every earlier version, whose posterior gets to `b` close to `1 + min(p1, p2)`: they have to be repeated. For the similar radii of most planets the rejected range is tiny (0.005 in `b` for radii of 0.100 and 0.105), and transits that aren't grazing don't change.
- **Negative impact parameters:** `juliet` now rejects samples with `b` below `-(1 + p)`, and impossible orbits with a negative `b` (`cos(i)` below -1), as it does with their mirror images at positive `b`. Before, they were accepted, with a light curve without a transit. **Who is affected:** fits in every earlier version with a prior for `b_pN` that goes below `-(1 + p)`: samples without a transit were allowed on one side only, which changes the evidence and, if the transit is weak, the posteriors. With a prior from -1 to 1 (as in the documentation), only the impossible orbits are new rejections, and those need a very eccentric orbit or an `a` close to 1. Fits with positive `b`, or with `r1` and `r2`, don't change.
- **Eclipses without a transit:** on an eccentric orbit, a planet can be eclipsed without transiting. For instruments with an eclipse, `juliet` now accepts these orbits, and rejects the ones in which neither the transit nor the eclipse can be seen. Before, it only checked the transit (`b` above `1 + p`), so it rejected orbits whose eclipse can be seen completely. **Who is affected:** fits with an eclipse and an eccentric orbit, in versions 2.2.0 to 2.3.0, with a prior for `b_pN` that goes above `1 + p`: the evidence can change, and also the posteriors if the planet doesn't transit. With a prior for `b_pN` from 0 to 1, or with `r1` and `r2`, nothing changes. Instruments without an eclipse still need a transit.
- **`juliet.utils.mag_to_flux`:** fluxes are now `10**(-m / 2.5)` (Pogson's ratio). Before, the code divided by 2.51, so a magnitude of 1 gave a flux 0.37% too high, and a magnitude of 10 one 3.7% too high. **Who is affected:** code that calls `juliet.utils.mag_to_flux` directly, in every earlier version. Fits are not affected: `juliet` doesn't call it (nor uses the `mag_to_flux` argument of `load`).
- **`juliet.utils.convert_time`:** it now converts to any time scale astropy knows. Before, it converted only to UTC (`'tdb->utc'`), and returned the times unchanged for any other output, without an error: `'utc->tdb'` was 69.18 s off for times after 2017. A time scale that astropy doesn't know (for example `'utc->foo'`) now raises an `AttributeError`; before, the times were returned unchanged. **Who is affected:** code that calls `juliet.utils.convert_time` directly with an output other than `utc`, in every earlier version. Fits are not affected: `juliet` doesn't call it.

### Added
- **Validation of the astrometry against another code:** for the data of Gaia-4 and 30 orbits, a test compares the models and the log-likelihood of `juliet` with the ones of [`kepmodel`](https://gitlab.unige.ch/delisle/kepmodel) (J.-B. Delisle), without running a sampler. They agree (#211). `juliet` itself doesn't change.

### Documentation
- **`Omega_p1` with transits:** transits, just like radial-velocities, tell apart the two orbits that look the same on the sky, so the prior on `Omega_p1` can go from 0 to 360 degrees. The tutorial on astrometry now does so in its fit with transits, and says that its astrometry is simulated with `juliet` itself (#208).
- **The prior on `t0` without transits:** how wide it should be, and what happens if it isn't (#209). Thanks to @judelahage, who proposed a text for this and for the next one in #214.
- **`get_ccds=True` in `juliet.get_all_Gaia_data`:** the likelihood takes the CCDs as independent, so we recommend the default. The tutorial explains how to include an error common to the CCDs of a crossing (#209).

## [2.3.0] - 2026-12-28
This version adds astrometry: `juliet` can now fit transits, radial-velocities and the epoch astrometry of *Gaia* DR4, alone or together. It also fixes a few bugs. The only fits to be repeated are the ones with a celerite GP whose regressors were given as integers. Some numbers computed from a finished fit also change (see "Changed results"): `P` and `t0` in some fits with transit times as parameters, and the models of `evaluate` with a celerite GP, if the regressors given to it were not in ascending order.

### Added
- **Astrometry:** `juliet` can now fit astrometry measured along scans, like the epoch astrometry of *Gaia* DR4, alone or together with the transits and radial-velocities of the same star. Create a `juliet.astrometry_likelihood` with the data, and give it to `load` as `extra_loglikelihood`. The parameters of the star are `plx`, `pmra`, `pmdec`, `dra_instrument` and `ddec_instrument`, with a jitter `sigma_w_instrument`, and, optionally, an acceleration (`accelra` and `acceldec`) for companions with periods much longer than the data. The noise can have any of `juliet`'s Gaussian processes, with priors like `GP_sigma_Gaia` and `GP_rho_Gaia`; it depends on time unless `astrometry_likelihood` gets other `GP_regressors`. The new parameters of each planet are `Omega_p1`, `inc_p1` (or `cosi_p1`) and `alphastar_p1`. Without a prior for `alphastar_p1`, it is computed from `K_p1`. In the results, `results.astrometry` evaluates the model (`evaluate`) and the orbit of the star on the sky (`orbit`). If a planet also transits, its inclination is that of the transit model (from `b_p1`, and `rho` or `a_p1`), so the transits, the radial-velocities and the astrometry of the *same* planet can be fit together. Note that names are case-sensitive: `Omega_p1` is the angle of the node, and `omega_p1` the argument of periastron. See the new tutorial, "Fitting astrometry", and "Astrometry" in "Models, priors and outputs".
- `juliet.get_all_Gaia_data`: downloads the *Gaia* DR4 epoch astrometry of a star, given its name, and returns the arrays `astrometry_likelihood` needs. As `get_all_TESS_data`, it needs `astroquery`.
- `extra_loglikelihood` can be the only data of a fit. Before, `load` raised an error without photometry or radial-velocities.
- `extra_loglikelihood` can be the function itself. Before, it had to be in a dictionary, as `{'loglikelihood': function}`, which still works.
### Fixed
- `fit` now warns when the code of the function in `extra_loglikelihood` has changed since the results in the `out_folder` were made, as it does for `non_linear_functions`. In 2.2.11 this warning never appeared, because `juliet` looked for the source code of the dictionary that has the function.
- Fits with the transit times of a planet as parameters (`T_pN_instrument_n`) can now include radial-velocities of that planet (`K_pN`), and photometric instruments without transit times of it. Before, they stopped with a `KeyError` (`'P_p1'` or `'t0_p1'`). Its period and `t0` are the ones of the straight line that best fits the transit times, as in the light curves with them.
- The data of an instrument with a celerite GP can now be in any order of the GP regressor. Before, `load` raised an error if the regressor was not in ascending order, as happens with the airmass or the roll angle of a time series. The data, and the models `evaluate` returns, stay in the order given.
- Fits of transits or eclipses with wide priors on the eccentricity no longer stop with `RuntimeError: Eccentric anomaly computation reached the maximum number of interations`. It comes from `batman`, which can't compute some of the orbits with eccentricities above 0.97 or so. `juliet` now rejects those samples, as it does with the ones above `ecclim`, and `fit` warns at the end with how many there were. Fits that ended before don't change. For planets with lower eccentricities, `ecclim = 0.95` avoids them (see "Models, priors and outputs").
### Changed results
- **`P` and `t0` of fits with transit times:** for planets fitted with their transit times (`T_pN_instrument_n`), the `P_pN` and `t0_pN` in the posteriors are now the ones used by the likelihood: those of the straight line that best fits *all* the transit times. Before, they left out some of the transit times in two cases: if the same transit had a time in more than one instrument (only one of them was used), or if some of the times were fixed. **Who is affected:** the `P_pN` and `t0_pN` of those two kinds of fits (in `posteriors.dat` and in the results), and what is computed with them, like the models of `evaluate` and O-C plots. The transit times and the other sampled parameters don't change, so there is no need to repeat a fit: reading its results with this version corrects them (delete its `posteriors.dat` first, for `juliet` to write it again).
- **`evaluate` with a celerite GP, at regressors that are not in ascending order:** the GP is now right for `GPregressors` in any order. Before, `evaluate` with `t` returned wrong values without an error, often larger than the GP by orders of magnitude, because the prediction of `celerite` assumes ascending regressors. **Who is affected:** models from `evaluate` with `t` and `GPregressors` not in ascending order (for example, the times of several instruments one after the other, or a regressor other than the time), with a celerite kernel, in every earlier version. Fits are not affected, nor `evaluate` without `t`.
- **`evaluate` with `t` of some kinds of arrays:** the model is now right for any array (or list) of numbers. Before, it was wrong without an error for photometry with `t` read from a FITS file (big-endian) or with integers; and, for asymmetric transits (`p1_pN`, `p2_pN`), also with a column of a table, like the ones of `np.loadtxt(..., unpack=True)`, or any other array that is not contiguous. With 32-bit floats Python crashed, and radial-velocities stopped with an error for big-endian times, integers and 32-bit floats. The reason is that `batman` and `catwoman` read the times as contiguous 64-bit floats, whatever they are. **Who is affected:** models from `evaluate` with such a `t`, in every earlier version. Fits are not affected, nor `evaluate` without `t`.
- **Fits with a celerite GP whose regressors are integers:** the errors of the data are now right if `GP_regressors_lc` or `GP_regressors_rv` are integers, like an image number (`np.arange(N)`). Before, without an error, celerite dropped the decimals of the errors: the ones of the photometry were taken as zero, and an error of 2.7 m/s as 2 m/s. The jitter (`sigma_w`) was still added, so it could make up for part of this. The reason is that celerite gives the errors the type of the regressors. **Who is affected:** fits with a celerite kernel and arrays of integers as its regressors, in every earlier version: they have to be repeated. Fits whose regressors are floats (times, for example) or are read from a file (`GPlceparamfile`, `GPrveparamfile`) are not affected, nor fits with a `george` kernel.
### Documentation
- Whose argument of periastron `omega_p1` is: the one of the orbit of the star, for transits and radial-velocities (see "Models, priors and outputs" in the docs). This was always so, but wasn't stated.
- The order of the models of a global GP: if its regressors are not in ascending order, `juliet` orders the data by them, and `evaluate` returns the model in that order (the one of `dataset.t_lc` or `dataset.t_rv`), not in the one of the arrays given. This was always so for celerite kernels, but wasn't stated (see the Gaussian processes tutorial).

## [2.2.11] - 2026-12-25
This version fixes bugs and documentation. Some of the fixes change the results of earlier fits. **You may have to repeat a fit, or revisit its priors, if it had:**

| Your fit had | Made with | Entry under "Changed results" |
|---|---|---|
| TTVs for two or more planets | any earlier version | Multi-planet TTVs |
| The Exp-sine-squared kernel (`GP_Gamma`) | 2.2.6 to 2.2.10 | Exp-sine-squared kernel |
| The double SHO kernel (`GP_dQ`) | any earlier version | Double SHO kernel |
| The squared-exponential or Matern 3/2 kernel, with two or more external parameters | any earlier version | GP kernels with two or more external parameters (only `GP_sigma` and the log-evidence change) |
| Phase-curve parameters, for an instrument with an eclipse and no transit | 2.2.5 to 2.2.10 | Phase curves without a transit |
| A Lambertian phase curve (`aglambert`), for an instrument with TTVs | 2.2.9 and 2.2.10 | Lambertian phase curve with TTVs |
| `non_linear_functions`, with the light curves read from files | 2.2.8 to 2.2.10 | Non-linear functions with data from files |
| An `out_folder` (or, without one, a current directory) where a fit with other data, priors or options had left its results | any earlier version | Results of another fit |
| A celerite kernel, with priors set from the units in the docs | any earlier version | "GP kernels", under "Documentation" |

The rest of "Changed results" is about what is computed from a finished fit (`evaluate`, `posteriors.dat`, `bin_data`), which doesn't need to be repeated, and about fits that could not run.

### Added
- `non_linear_regressors`, an option of `evaluate`: the regressors of the non-linear functions at the times `t`.
- `fit` writes in its results file what the fit was made with (`fingerprint`), to recognize the results of another fit (see "Changed results").
- `juliet` is now tested automatically, with every change, on Python 3.10 to 3.13 (see `tests/README.md`), and compared with reference fits of real and synthetic datasets (see `validation/README.md`).
### Fixed
- An eclipse evaluated twice in a row with the same `t_secondary` was placed from `t0` instead (batman finds the time of conjunction only when `t_secondary` changes), so the stored log-likelihoods of repeated posterior samples, and models evaluated over the samples, were wrong for eclipse fits.
- **dynesty keywords (#138):** keywords given to `fit` for dynesty's `NestedSampler` (`bound`, `sample`, `walks`, `slices`, `rstate`...) reach it. Since 2.2.3 (dynesty 2 builds `NestedSampler` in `__new__`, and juliet looked for its `__init__`) they were dropped without a warning, so every static dynesty fit used `bound='multi'` and `sample='rwalk'`; the keywords of `run_nested` were dropped in 2.2.3 to 2.2.5. juliet now reads them with `inspect`, for dynesty 2 and 3, and warns about any keyword no dynesty function accepts.
- The documented `dynesty_bound`, `dynesty_sample`, `dynesty_nthreads`, `dynesty_n_effective`, `dynesty_use_stop` and `dynesty_use_pool` arguments of `fit` were applied only together with the deprecated `use_dynesty=True`; they now also work with `sampler='dynesty'` or `'dynamic_dynesty'`.
- A dynesty fit given `rstate` can be repeated exactly: the equal-weight posterior samples are now drawn with it, not from a new unseeded generator.
- A fit with TTVs in the `T` parametrization (`T_pN_instrument_n`) for some planets, and the `dt` parametrization or no TTVs for others, raised a `KeyError`.
- A model whose priors make it global (any parameter name with `_lc` or `_rv` as its instrument, such as `theta0_lc`) and that has no GP had no log-likelihood: `get_log_likelihood` returned `None`, so fits with such a model raised a `TypeError`.
- `extra_loglikelihood` (an argument of `load`, added in 2.2.8) raised a `NameError` in every fit. It now adds its value to the log-likelihood. It receives the current value of every parameter, including those no light-curve or RV model uses, so a likelihood juliet doesn't compute can be added to a fit.
- `loglike` (and `logprob`) of the object `fit` returns raised a `KeyError` when a parameter was fixed: `fit` ends by replacing `posteriors` with the results, and `loglike` read the current parameter values from it. They are now kept in `current_values`. `posteriors` is unchanged.
- A fit with a global GP stopped with an error when the GP solver could not factorize the covariance matrix for a set of parameters (for example, one that isn't positive definite). Such a parameter set now gets a log-likelihood of `-inf`, as it already did with per-instrument GPs, and `fit` warns at the end with how many there were. Per-instrument GPs gave `-inf` for any error, which hid other problems as rejected parameters: both now catch only the solvers' linear-algebra errors (`numpy.linalg.LinAlgError` and celerite's `LinAlgError`).
- Models evaluated with a celerite GP (`evaluate`, and the plots made from it) had NaN or infinite points after any gap between data points much longer than the GP's time scale (more than about 709/c, with c the decay rate of a kernel term: about 95 days for a Matern GP with rho = 0.23 d). celerite's prediction overflows there. The data are now split at such gaps, across which they are independent to double precision, and each block is predicted on its own. Fits were not affected: the likelihood does not use the prediction.
- `evaluate` (`results.lc.evaluate`, `results.rv.evaluate`): on a global GP it raised `AttributeError` unless a call with `t` came first (#125); after a call with `t` on an instrument's GP, the next call used the input regressors and failed; with `t` on a global photometric GP, with no instrument on a global photometric model, and with `return_components` on RVs or global photometry it raised; and a failed call left the model (and, for a global model, the user's time dictionaries) changed. Single parameter values silently ignored `t`, and `GPregressors` couldn't be a dictionary as documented. All of these work now, and every call leaves the model as it found it. `t` without an instrument raises a clear `ValueError`. For a global model, `evaluate(instrument)` still returns every instrument's points, stacked.
- `evaluate` with `t` on a fit with `light_travel_delay=True` (eclipses and phase curves) or with TTVs raised a broadcasting `ValueError`: the light-travel correction and the TTV shifts started from the data times, not the times given (#132; PR #137 by @shaneraphel).
- `evaluate` with `t` on an RV model with a linear model raised a broadcasting `ValueError`: the RV path kept the data's number of points, and after the first sample it went back to the input regressors (the rest of #128).
- A photometric jitter shared by several instruments (`sigma_w_TESS1_TESS2`) raised a `KeyError` when any of them had a GP, or the model was global.
- An instrument with a GP and named like a GP parameter (`B`, `C`, `L`, `Q`...) was mistaken for that parameter and raised a `KeyError`.
- `load` changed the user's dictionaries: with a global celerite GP it sorted the arrays of GP regressors in place, so loading the same dictionaries again paired the data with the wrong regressors, and it converted light-curve times to `float64` in them. It now works on copies.
- A global celerite GP failed when its regressors were a one-dimensional array that needed sorting (`IndexError`), or were in descending order (`ValueError`).
- `evaluate` with `t` failed for an instrument with a non-linear function, whose regressor stayed at the times of the data. It is now evaluated at `t` if its regressor was the instrument's times; otherwise, give the regressor at `t` with the new option `non_linear_regressors`.
- `return_components=True` raised a `KeyError` for light curves of an instrument without a transit or an eclipse. Its planet components are now ones.
- Linear regressors for all the instruments at once (`linear_regressors_lc={'lc': ...}` with a `theta0_lc` prior, or the same for RVs) were silently ignored while the coefficient was sampled. This now raises an error: linear models are defined for each instrument.
- `fit` raised a `KeyError` when writing `posteriors.dat` with `r1_pN`, `r2_pN` and a fixed `rho`, or with only one parameter of `ecosomega_pN`, `esinomega_pN` (or `secosomega_pN`, `sesinomega_pN`) fixed. The derived `ecc_pN` and `omega_pN` are written if either of the two is free.
- Distribution names in a prior dictionary are accepted in any capitalisation, as in prior files and in the docs. Before, `LogUniform`, `Jeffreys` and `Fixed` (anything but lower case) raised a `KeyError` or an `IndexError` when fitting (#94). The names are lower case in `dataset.priors`; the user's dictionary isn't changed.
- `load` checks the order of the periods of planets with `truncatednormal` priors, as it always did for `normal` and `fixed` ones (it looked for `truncated normal`, which isn't a distribution of `juliet`). **Who is affected:** `load` now raises an error if the mean of the truncated normal of a planet's period is below that of a planet with a lower number.
- Blank lines in a prior file, even at its end, raised a `ValueError`. They are now skipped.
- The `Exponential` prior from a prior file stopped fits with an error in recent versions of `numpy`, which refuse to store a one-element array as a number. The sampled values are the same as before.
- `load` raised a `TypeError` for an `Exponential` prior in a dictionary when an `out_folder` was given: it could not write its single hyperparameter to `priors.dat`.
- **Packaging:** `import juliet` failed in a new environment with Python 3.12 or later, because batman imports `distutils`, which only setuptools still provides; setuptools is now a dependency. The optional dependencies were ignored by pip (`extras_requires` instead of `extras_require` in `setup.py`), so `pip install juliet[pymultinest]` now works as intended. `setup.py` now asks for Python 3.10 or later, the oldest version juliet is tested with.
- `from juliet import *` and `import juliet.plots` raised an `ImportError` with current versions of matplotlib. The star import now also gives `load`, `model` and `gaussian_process`.
- `load` warns about NaN or infinite values in the times, data, errors and regressors, and names the instrument (#41). They made every log-likelihood of a fit equally bad, without a warning.
- `fit` warns that a prior on `t_secondary` is ignored with `light_travel_delay=True`, which computes the time of secondary eclipse itself (#119).
- `load` warns when the name of a photometric instrument (or of a radial-velocity one with a GP or a linear model) contains `_`. Its parameters are not recognized, and the transit was left out of the model silently.
- `ld_laws` raised a `ValueError` for instruments with a `-` in their names. They now work.
- `load` warns when `non_linear_functions` has a function that is ignored: for a radial-velocity instrument, or for a name that is no instrument.
- Clear errors for GP parameters that belong to no kernel (it was `KeyError: None`), and for `mu` or `sigma_w` shared by radial-velocity instruments, which only photometry supports (it was a `KeyError` when fitting).
- MultiNest versions up to 3.10 fail, or stop Python, when the path of `out_folder` has more than 69 characters. `fit` now warns before running, and explains the error if MultiNest wrote no results.
- Data files given to `load` were not copied to `out_folder` if either path had spaces, or on Windows, and no error was raised. The same applied to deleting the files downloaded by `get_all_TESS_data`.
- Asymmetric transits (`p1_pN`, `p2_pN`, `phi_pN`, with `catwoman`) raised an error when combined with an eclipse, a phase curve or the nonlinear limb-darkening law. They now work with all of them. In the eclipse and the phase curve, the planet is a disk with the same area as its two halves.
- `dynesty_resume=True` with `sampler='dynamic_dynesty'` started the fit again from the beginning, unless `resume=True` was given too. It now resumes the saved fit.
- `starting_point` was ignored without a warning if the priors were in a file. It is now used, over the values in the fourth column of the file.
- `q1` and `q2` with the exponential, power2 or nonlinear laws, which don't have that parametrization, raised an `UnboundLocalError` when fitting. `load` now raises an error that says which parameters to use.
- The Cowan & Agol phase-curve coefficients (`C1`, `D1`, `C2`, `D2`) raised a `KeyError` if they were given for other instruments than `fp` (for example, `fp_p1_TESS` with `C1_p1`).
- The Lambertian phase curve (`aglambert`) raised a `ValueError` for instruments with supersampling.
- A page left over from the first version of the docs (`docs/tutorials/photometry.rst`), in no table of contents, was deleted.
### Changed results
These fixes change the results of valid fits, or of the models evaluated from them.
- **Exp-sine-squared kernel (`ExpSineSquaredSEKernel`):** `GP_Gamma` is now the coefficient in `exp(-Gamma sin^2(pi tau/Prot))`, as documented. This reverts the change made in 2.2.6: the `gamma` parameter of `george`'s `ExpSine2Kernel` is not a logarithm in its parameter vector, unlike the other `george` parameters, so that change made the coefficient `ln(Gamma)`. **Who is affected:** fits with this kernel using versions 2.2.6 to 2.2.10. In those fits, a value `G` of `GP_Gamma` meant a coefficient of `ln(G)`, and any value below 1 meant a negative coefficient, which doesn't give a valid covariance in general. Priors written for those versions should be revisited. Versions up to 2.2.5 used the correct form.
- **Double SHO kernel (`CeleriteDoubleSHOKernel`):** the frequency of the second oscillator is now `omega2 = 8 pi Q2 / (P sqrt(4 Q2^2 - 1))`, as in the `celerite2` `RotationTerm` this kernel follows. It used `Q1` before. **Who is affected:** fits with this kernel using versions before 2.2.11 and with `GP_dQ` not close to 0. The kernels are identical for `GP_dQ = 0`, and the difference shrinks as `GP_Q0` grows. `GP_Q0` must now be greater than 0, since `omega2` diverges at `GP_Q0 = 0`.
- **Multi-planet TTVs (#135):** each planet's light curve now uses the times shifted by its own TTVs. Before, the shifted times were kept in one array that every planet with TTVs overwrote, so every planet took the shifts of the last planet with TTVs (in the order of their numbers). **Who is affected:** fits with TTVs (`dt_pN_instrument_n` or `T_pN_instrument_n`) for two or more planets, with every version since TTVs were added (2020). Those fits constrain the TTVs of every planet but the last poorly or wrongly (in #135, the inner planets' transit times came out as wide as their priors). Fits with TTVs for one planet only are not affected.
- **`evaluate` with a small posterior:** called without `all_samples=True`, `evaluate` took the median and the credibility intervals over `nsamples` rows (1000 by default) when the posterior had fewer samples, filling only as many rows as there were samples and leaving the rest at zero. Every available sample is used now. **Who is affected:** models and intervals from `evaluate` (and plots made from them) on posteriors of fewer than `nsamples` samples, in every version: a 300-sample posterior gave a model of 0, a 600-sample one the 17th percentile of the models instead of their median. Mostly short emcee runs, and `parameter_values` arrays passed by hand. Posteriors of `nsamples` samples or more are not affected, and fits never were.
- **Phase curves without a transit:** the phase-curve terms (`phaseoffset`, Cowan & Agol, Lambertian and `kelp`) are now part of the model of an instrument with an eclipse and no transit. Before, they were ignored without a warning: the model was the eclipse alone, and the phase-curve parameters returned their priors. With these terms, the model is 1 during the eclipse, as in models with a transit. **Who is affected:** fits with phase-curve parameters on an instrument that has no transit (that is, no limb-darkening priors), using versions 2.2.5 to 2.2.10 for `phaseoffset`, or 2.2.9 and 2.2.10 for the other terms. Models with a transit and an eclipse, and eclipse-only models without phase-curve parameters, don't change.
- **Linear-model component of RVs:** with `return_components=True`, `evaluate` now returns the median of the linear model in `components['lm']`, as for photometry and for every other component. Before, it was a two-dimensional array with the linear model at every posterior sample. **Who is affected:** scripts that use `components['lm']` from `results.rv.evaluate` (for example, taking its median themselves over the first axis, which is no longer needed). It has this shape also without a linear model, when it is zero. The fits, the models and the other components don't change.
- **Beta priors with emcee and zeus:** the log-prior of a `Beta` prior whose second hyperparameter is 1 or more is now the Beta distribution's. Before, it was minus infinity everywhere, because the code compared the hyperparameters, not the parameter's value, with the limits 0 and 1. **Who is affected:** `emcee` and `zeus` fits with such a prior (for example, the common eccentricity prior `Beta(0.867, 3.03)`), which could not sample anything. Nested samplers never used this function, and are not affected.
- **Medians and credibility intervals:** with an even number of samples, `juliet.utils.get_quantiles` returned a median and bounds that were one sample too high in the ordered samples. The median is now the mean of the two central samples (as `numpy.median`), and the bounds are at equal distances from them. The difference is one sample in the ordered list, so it shrinks with the number of samples. **Who is affected:** the values in `posteriors.dat`, and the intervals (and the median returned with them) of `evaluate(..., return_err=True)`, when the number of samples used is even (`evaluate` uses 1000 by default). The posterior samples are unchanged. To update the `posteriors.dat` of an earlier fit, delete that file, load the folder and call `fit` again: the samples are read from the results file, and `posteriors.dat` is written again.
- **`bin_data`:** every point of each bin is now used. Before, the last point of every full bin was left out of the binned times, values and errors (and `n_bin=1` returned NaNs). The errors of the bins are smaller by about `sqrt((n_bin - 1)/n_bin)`. **Who is affected:** anyone using `juliet.bin_data`, usually for plots. No fit uses it.
- **Inclination in `posteriors.dat`:** `inc_pN` is now right when `ecc_pN` or `omega_pN` is fixed. With only one of them fixed, `omega_pN` was used in degrees where radians were needed; with both fixed, the orbit was taken as circular, whatever their values. The same happened with fixed `ecosomega_pN`, `esinomega_pN` and `secosomega_pN`, `sesinomega_pN`. **Who is affected:** the `inc_pN` line of `posteriors.dat` of fits with `r1_pN` and `r2_pN`, and a fixed non-zero eccentricity or a fixed `omega_pN` with a free eccentricity. Orbits with `ecc_pN` fixed to 0 are not affected. The model, the posteriors and `b_pN` are unchanged. To correct an earlier fit, delete its `posteriors.dat`, load the folder and call `fit` again.
- **Non-linear functions with data from files:** `non_linear_functions` now acts on light curves read from files (`input_folder` or `lcfilename`). Before, it was ignored without a warning, while its parameters were sampled. **Who is affected:** fits that gave both, and models evaluated after loading a finished fit from its folder, since `load(input_folder=..., non_linear_functions=...)` dropped the function from the model.
- **Results of another fit:** `fit` no longer returns results made with other data, priors, regressors or model options. Before, it returned any results file found in the `out_folder` or, without an `out_folder`, in the current directory: a second dataset fitted from the same directory got the first one's posterior. Now the results file says what it was made with (one new key, `fingerprint`). If it differs, or the input files in the folder do, `fit` raises an error that lists the differences and overwrites nothing; without an `out_folder`, it ignores the old results, does the fit, and keeps them with `.old` at the end of their name. Repeating the same fit reads its results, as before. To read a folder back, options such as `ld_laws` have to be given again. Results of juliet < 2.2.11 are still read, with a warning if their parameters don't match the priors or if there is no `out_folder`; that only the data changed can't be detected for those in the current directory.
- **GP kernels with two or more external parameters:** the variance of the squared-exponential (`SEKernel`) and Matern 3/2 (`M32Kernel`) kernels is now `GP_sigma**2`, so `GP_sigma` is the standard deviation of the GP. Before, it was `n*GP_sigma**2`, with `n` the number of external parameters (GP regressors), because `george` adds up the constant that multiplies a kernel once per dimension. **Who is affected:** fits with these kernels and two or more external parameters, with every version before 2.2.11. The fitted GP was right, but its `GP_sigma` was low by `sqrt(n)`: multiply it (and the limits of its prior) by `sqrt(n)` to compare it with a new fit. Log-evidences also change if the prior isn't scaled like that. With one external parameter nothing changes.
- **Lambertian phase curve with TTVs:** the phase curve of `aglambert_pN` now uses the orbit and the radius of the planet being fitted for instruments with TTVs. Before, it used the ones `juliet` creates its models with, whatever the parameters, so the phase curve was wrong even with TTVs of zero. The eclipse and the other phase curves were right. **Who is affected:** fits with `aglambert` for an instrument with TTVs (`dt_pN_instrument_n` or `T_pN_instrument_n`), with versions 2.2.9 and 2.2.10. Their geometric albedos should not be trusted: run them again.

### Documentation
Earlier changes that were badly documented, corrected in 2.2.11:
- An output folder doesn't have every input: `ld_laws`, the supersampling options, `matern_eps`, `george_hodlr`, `non_linear_functions` and `extra_loglikelihood` have to be given again to `load(input_folder=...)`, or the defaults apply without a warning. The docs said that all the inputs are saved. The docstring of `load` now lists them.
- The `Exponential` and `ModJeffreys` priors were not in the user docs (#91). They are now in the table of priors in "Priors and parameters". `Exponential` is a Gamma distribution of shape `a` and scale 1, so it is an exponential distribution only for `a = 1`: this was not said anywhere.
- `bin_data` had no docstring, and the joint-fit tutorial called its third argument the number of bins; it is the number of points in each bin.
- The 2.2.6 entry "Fixed `Gamma` parameter on the Exp-sine-squared kernel, for which `juliet` was actually fitting log(`Gamma`)" was wrong: `juliet` was fitting `Gamma`, and that change made it fit log(`Gamma`). It is reverted under "Changed results" above (#118).
- `CeleriteDoubleSHOKernel` (in the code since January 2021) was not in the user docs. It is now in the table of kernels in "Priors and parameters", with its equations.
- `extra_loglikelihood`, an argument of `load` added in 2.2.8, had no CHANGELOG entry and no documentation. It is now in the docstring of `load` (and it works: see "Fixed" above).
- The 2.2.5 entry "Bug of multi-planet TTV fits (issues #110 and #97)" fixed which parametrization (`dt` or `T`) each planet's TTVs were recorded with (PR #111). Multi-planet TTV fits stayed wrong until 2.2.11 (#135, under "Changed results" above).
- **GP kernels:** the tables of kernels in "Priors and parameters" said that `GP_B` and every `GP_sigma` are amplitudes in ppm for photometry. Only the `george` kernels (squared-exponential, Matern 3/2 and Exp-sine-squared) use ppm. The celerite ones use relative flux: `GP_sigma` is a standard deviation in the Matern, double SHO and Matern + SHO kernels, and a variance in the exponential and Matern x exponential ones, as is `GP_B` in the quasi-periodic one. `GP_timescale` is the inverse of a time-scale, not a time-scale. The code has always worked like this and hasn't changed, but **priors set from that page should be revisited**. The page now has the covariance of each kernel, and the two that were missing: the multi-dimensional Matern 3/2 (`GP_malpha0`, since 2.0.26) and the Matern + SHO (since 2.2.3). The Gaussian processes tutorial had the same error for its Matern kernel.
- Features that were only in this CHANGELOG or in the code are now in "Priors and parameters": eclipses (`fp`, `t_secondary`), phase curves (`phaseoffset`, Cowan & Agol, Lambertian and `kelp`), `light_travel_delay`, asymmetric transits with `catwoman` (`p1`, `p2`, `phi`), radius ratios for each instrument, the `u1`, `u2` and `c1` to `c4` limb-darkening coefficients, `non_linear_functions`, `extra_loglikelihood`, `ecclim`, `starting_point` (and its column in prior files), and `dynesty_save_states` and `dynesty_resume`.
- The 2.2.8 entry on `non_linear_functions` left out the instrument: the function goes in `non_linear_functions['instrument']['function']`, and the regressor in `non_linear_functions['instrument']['regressor']`. It didn't mention the `multiplicative` option either.
- The docstring of `load` had the names for global models swapped (they are `lc` in `GP_regressors_lc` and `rv` in `GP_regressors_rv`), and said that `LMlceparamfile` and `LMrveparamfile` accept global linear models, which don't exist. The one of `fit` didn't have `zeus`, `dynesty_save_states`, `dynesty_resume`, `stellar_teff` and most of the `kelp` options.

- `lnZerr`, the error on the log-evidence that samplers give, can be much smaller than how much the log-evidence changes between repeated fits. "The reference fits" shows by how much in our fits, and the tutorials that compare evidences now warn about it.

Tutorials:
- The transit tutorials (quick test, transit fits, joint fits, Gaussian processes, linear models, transit-timing variations) sampled `r1_p1` and `r2_p1`. They now sample `p_p1` and `b_p1`. The `r1`, `r2` parametrization still works, but it is no longer recommended: in our tests with `dynesty`, fits with it often ended in a grazing transit instead of in the planet's.
- Fits whose posterior can have several modes use 2000 live points instead of 300, with the way to check that they are enough. With 300 to 500, repeated fits could give different answers. The others use `juliet`'s default (500), which has not changed. The docstring of `fit` says the same next to `n_live_points`.
- The HATS-46 fits have a prior on the stellar density (Louden & Hartman 2021): without it, the impact parameter and a/R* trade off, and a/R* came out about 2 sigma above the published values.
- The joint fit of TOI-141 leaves out the two stretches of the TESS light curve that the paper leaves out. With them, the TESS jitter came out 16 ppm above the paper's.
- The prior on `t0_p2` in the TOI-141 fits cut the posterior at both of its edges. It is as wide as before, and shifted by two days.
- The figures and numbers were remade with these fits. Ten blocks of code that raised an error now run, and the file with the regressors of the FEROS-only GP fit, which was missing, is in `docs/tutorials`.

## [2.2.10] - 2026-02-16
### Fixed
- Bug on catwoman check.

## [2.2.9] - 2026-02-16
### Added
- Support for phase-curves (see PR #131 by Jayshil Patel).
- `dynesty_save_states` and `dynesty_resume` (also see PR #131 by Jayshil Patel).
- Warning to users using `catwoman` < 1.1.0 to account for major bug fix (see https://github.com/KathrynJones1/catwoman/blob/master/CHANGELOG.rst).
### Fixed
- Linear models for RVs now work.
- Long wait times to load large datasets (see issue #120).

## [2.2.8] - 2025-05-27 
### Added
- Users can now fit either for the Kipping (2013) parametrization (q1, q2) or fit directly for coefficients (u1, u2). The former allows for linear, quadratic, square-root and logarithmic laws. The latter for the same plus exponential and power2.
- Users can now also fit for the non-linear law by using the (c1, c2, c3, c4) coefficients.
- Users can now add their own non-linear (additive) functions by passing `non_linear_functions` to `juliet.load`. It has to contain the actual function to be evaluated under `non_linear_functions['function']` and the regressor it will be evaluated on `non_linear_functions['regressor']`.
 
### Fixed
- Now user can print posteriors of fits with eccentricity free and omega fixed.
- Bug on circular orbits with travel time light-delay (see PR #124) thanks to @JeffValenti.

## [2.2.7] - 2024-05-31
### Fixed
- Now dynesty inputs can be given to `juliet` for both, the general properties (e.g., `bound`) _and_ the sampler properties (e.g., nlive).

## [2.2.6] - 2024-05-30
### Fixed
- New dynesty version not using all cores with how multiprocessing is incorporated in `juliet`. Now it works, but one has to add the pesky `if __name__ == '__main__':` to the start of scripts using this.
- Fixed `Gamma` parameter on the Exp-sine-squared kernel, for which `juliet` was actually fitting log(`Gamma`) and not `Gamma`, as pointed out in #118.
- Fixed bug on binning with given errorbars pointed out in #117.
- Fixed bug that didn't let `dynesty` args to be passed with newest `dynesty` version (as noted in #109).

### Added
- Exception if user tries to fit `a_p1` and `rho` (covering issue #116).


## [2.2.5] - 2024-03-01 
### Fixed
- Bug of multi-instrument fits not updating posteriors by @Jayshil (PR #112).
- Bug of multi-planet TTV fits (issues #110 and #97) by @melissa-hobson (PR #111).
- Bug on joint transit and eclipse models; now remove fp component to out-of-eclipse component --- joint 
  transit and eclipse models have thus, by default, and out-of-eclipse and out-of-transit value equal to 1.
- Bug on setup file that didn't install h5py by default (needed for radvel) (PR #113).

### Added
- Now `get_all_TESS_lightcurves` has an extra flag to save lightcurves (`save_data = True`; PR #106 by @melissa-hobson).
- Tests for transit, eclipse and joint transit and eclipse fits in `tests`.
- Implemented phase-curve toy model (simple sinusoid with phase-offset; amplitude set by secondary depth).
- Added phase-curve test suite under `tests`.
- Support for light-travel time delay in eclipse and transit+eclipse fits (PR #113 by Taylor Bell). Activate by `dataset.fit(..., light_travel_delay = True, stellar_radius = your_value)`. Note this applies the correction in this PR only on the eclipses via comparing radial distances from the eclipses to the time-of-transit center, which generates time delays which are subtracted iteratively to the measured time-stamps. This means the transits (or, really, the time-of-transit t0) are used as the references for the correction. In general practice this has little impact, except for (a) distortions that might be injected in phase-curves and (b) for comparisons with codes that apply this to the entire orbit (e.g., starry). On this latter ones, the reference to measure times of the orbit is typically at the center of mass of the system (or the star); in `juliet`, the reference for the time-stamps is the mid-transit point. As a practical example: for Earth, starry would measure a transit 8 mins earlier and an eclipse 8 minutes late. With `juliet`, you would measure the transit at t0, and the eclipse 16 minutes late to the no-delay case. The impact on the orbital parameters is the same in both cases.

## [2.2.4] - 2023-11-14 
### Fixed
- Homogeneized instrument namings on code, which fixed a photometry-only fit bug (fixes #104).
- Removed the `posteriors.dat` file printing out only `omega` values larger than 0 (fixes #90).

## [2.2.3] - 2023-10-30 
### Added
- Support to instrument-dependant `fp`, `p`, `p1` and `p2` thanks to @Jayshil (#85).
- Matern+SHO kernel thanks to @Jayshil (#85).
- Support to instrument-dependant `mflux`, `sigma_w`, and linear models (e.g., `theta0_inst1_inst2`).
- Added `method` to `utils.bin_data`.
- Upgraded list of contributors.

### Fixed
- Made changes in #85 back-compatible with non-instrument dependant `fp`, `p`, `p1` and `p2`.
- Issue with new version of `dynesty` thanks to @andres-jordan (#98).
- Fixed bug when evaluating `catwoman` models thanks to @Jayshil (#96).
- Fixed deprecated `is` comparisons with `==` on samplers thanks to @rosteen (#86).
- Fixed issue #81 thanks to @ssagear (#82).

## [2.2.1] - 2022-08-17
### Fixed
- Changed `ac` for `t_secondary` as the fitting parameter for time of eclipses.

## [2.2.0] - 2022-08-02
### Added
- Upgraded list of contributors.
- `tests` folder where code tests will be saved.
- `zeus` sampler thanks to contribution from Rachel Cooper.
- Secondary eclipse fitting thanks to contribution from Jayshil Patel.
- Additional GP kernels thanks to contribution from Jonas Kemmer.
- Added lowercase priors (thanks to @rosteen; #80).
- Option to activate/deactivate HODLR solver when using `george` GP kernels.

### Fixed
- Bug when multiple planets using and not `efficient_bp` thanks to @tronsgaard.
- Keywords that made `juliet` incompatible with `dynesty` 1.2.2 (this makes `juliet` incompatible with pervious `dynesty` versions)
- `exponential` prior which was not working.
- Problem with `dynesty`, whose newest version crashed with `juliet`.

### Removed
- Removed the `juliet.py` (and associated `utils.py`, `FLAGS.md`) which hosted the original version of the code, to not confuse contributors.

### Fixed
- Supersampling bug when evaluating models.

## [2.1.2] - 2021-03-20
### Removed
- Files for pink noise in deference of building a new package.

### Fixed
- Error on importing `__init__.py` after new versioning file.
- All `np.int` calls have been changed for `int` calls.

## [2.1.1] - 2021-03-19
### Added
- Support for multithreading with `emcee`.
- Added `stepsampler_ultranest` to use Ultranest's stepsampler (see https://johannesbuchner.github.io/UltraNest/example-sine-highd.html).
- `setup.py` automatically installs `ultranest` and `emcee` now, as both are supported by `juliet`.
- Added canonical `_version.py` file to store versions of the code, following user Zooko in stackoverflow question 458550. Modified `__init__.py` and `setup.py` accordingly.
- Added `test_juliet.py` script to give `juliet` a test run with all the samplers.

### Fixed
- `juliet.fit` docstring parsing.
- Bug when both `input_folder` and `out_folder` are given, introduced by the addition of support to `emcee`.

## [2.1.0] - 2021-02-23
### Added
- PR #47, which adds function to `juliet.utils` to read AstroImageJ tables.
- PR #22, which started a unit test script (`test_utils.py`); also added a `.gitignore`.
- Created `CHANGELOG.md` (this file).
- Deprecated the use of several flags (e.g., `use_dynesty`, `use_ultranest`, `dynamic`, etc.); now samplers can be selected using the `sampler` string via `juliet.fit`. Options for each sampler can be directly ingested to `juliet.fit` via `**kwargs`.
- Outputs from multinest are kept in the output folder now (were removed in previous juliet versions).
- Support for `emcee`.

### Fixed
- Fixed bug that was making `juliet` runs with `dynesty` always go to Dynamic Nested Sampling by default. 
- Bug that made the `juliet.utils.get_all_TESS_data()` call to download _all_ files. Now by default only lightcurves are downloaded.
- Refactored the `juliet.fit` class of the code; much easier to read, much easier to pass arguments around, much easier to implement new samplers.
- Removed the `delta_z_lim` flag which didn't do anything; the `delta_z` limit can be inputted through the `kwargs` via `juliet.fit`.
