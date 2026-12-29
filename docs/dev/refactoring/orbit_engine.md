# The orbit engine: design

**Status:** approved by the maintainer on 2026-12-27. Steps E1 (the NumPy version, the references and their tests), E2 (the C version), E3 (saving the timing) and E4 (the eccentric datasets, and the timing on x86) are done. E5 waits for phase 4 of the refactor. Phase curves and light-travel were added to it at the maintainer's request. The decisions of section 9 that this opened are approved too.

juliet gets its orbits from five different solvers of Kepler's equation. This document proposes one engine for the transits, the eclipses, the radial velocities, the astrometry and the light-travel correction, and says how it is tested, how its speed is recorded and how it reaches users.

**Decided by the maintainer (2026-12-27):**

- The engine doesn't go into 3.0. It is developed on `dev-orbits`.
- It is **optional in 3.1**, with today's code as the default, and becomes **the default in 3.2**, after feedback from users.
- The tests save their timing, so that the improvement can be measured and reported.
- The tolerances are set on a grid of orbits, in the units of each kind of data: ppm, m/s and mas.
- Users get it as section 6 says.

## 1. Why

All the times in this section were measured with prototypes on one laptop (Apple M2). They are the reason to build the engine, not its results.

**Speed.** With an eccentricity of 0.2, batman's calculation of the separation between the planet and the star takes 48 to 97% of the time of juliet's likelihood in the datasets with photometry of `benchmarks/likelihood.py`. Most of it isn't the solver, but constants computed again at each time, and trigonometric functions that can be avoided:

| Separations at e = 0.3 | ns per time |
|---|---|
| batman 2.5.3 | 148 |
| the same solver, with the constants out of the loop | 98 |
| and with `sin(E)` and `cos(E)` instead of the true anomaly | 70 |
| and with a solver that the compiler can vectorize | 20 |
| and only for the times that can be in transit | about 1 |

With the last one, the likelihood was 1.4 to 23 times faster with e = 0.2, and 0.8 to 3.5 times with the eccentricities of the datasets, which are mostly zero. The 0.8 is a dataset of 300 points, 5 microseconds slower.

**Accuracy.** batman and catwoman stop their solver at 1e-7 radians. In random transiting orbits (1800 to 4000 per row), this is the largest error along each light curve, in ppm:

| e | median | 99th percentile | largest | prototype, largest |
|---|---|---|---|---|
| 0 | 3e-9 | 2e-7 | 5e-7 | 8e-7 |
| 0.001 to 0.1 | 3e-5 | 0.26 | 1.1 | 7e-7 |
| 0.3 to 0.6 | 6e-4 | 0.44 | 1.6 | 1.5e-6 |
| 0.8 to 0.93 | 6e-3 | 1.7 | 4.7 | 1.5e-6 |
| 0.93 to 0.98 | 0.06 | 4.3 | 9.4 | 1.1e-6 |

These orbits have planets of up to 0.15 stellar radii. The wider sample of section 4 reaches 19 ppm for e up to 0.95, and 76 ppm at 0.99. This is below the noise of most datasets. It isn't a reason to distrust published fits.

**Edge cases.** radvel replaces any eccentricity above 0.99 by 0.99 without saying so (up to 21 m/s of error at e = 0.992 with K = 100 m/s). batman raised an error in about a third of the random orbits tried with e = 0.999. With more orbits (step E4), it does so from e = 0.97: in 1 of 10,000 between 0.97 and 0.98, in 14% above 0.995, and in none of 700,000 below 0.97. The error stopped the fit if the priors let the eccentricity reach 1 and `ecclim` had its default. Both datasets of step E4 stopped like that in seconds, and use `ecclim = 0.95`. PR #194 (for 2.3.0) rejects those samples instead, but an orbit above 0.97 can still be missed: the new engine has no such gap.

**Maintenance.** The engine replaces radvel, `KeplerOrbit.py` and the solver of `juliet/orbits.py` with one piece of code, and leaves a place to add the Rossiter-McLaughlin effect and relative astrometry.

## 2. What it computes

### Conventions

Those of `juliet/orbits.py`, which batman and radvel share: `omega` is the argument of periastron of the orbit of the **star**, and the transit is at a true anomaly of `pi/2 - omega`. Times and periods are in days, angles in radians.

Positions are those of the **planet with respect to the star**, as in Winn (2010) and catwoman: `x = -r cos(f + omega)`, `y = -r sin(f + omega) cos(i)`, and `z = r sin(f + omega) sin(i)`, which is positive when the planet is in front of the star. The star moves the opposite way, scaled by the masses.

### Functions

| Function | Gives | Used by |
|---|---|---|
| `kepler(M, ecc)` | `sin(E), cos(E)` | everything below, derived parameters |
| `in_plane(t, P, t0, ecc, omega)` | `X = cos(E) - ecc` and `Y = sqrt(1 - ecc^2) sin(E)` | astrometry (Thiele-Innes) |
| `positions(t, P, t0, ecc, omega, inc, a)` | `x, y, z` | catwoman; later, Rossiter-McLaughlin and relative astrometry |
| `direction_of_motion(t, P, t0, ecc, omega, inc)` | the angle of the motion on the sky, from x towards y, in radians | catwoman |
| `separations(t, P, t0, ecc, omega, inc, a, side, dmax)` | the separation in stellar radii, or 100 where it can't be below `dmax` | batman, catwoman |
| `phase_angle(t, P, t0, ecc, omega, inc, a)` | the angle between the star and the observer seen from the planet, and the distance to the star | phase curves |
| `light_travel_delay(t, P, t0, ecc, omega, inc, a, stellar_radius)` | days, 0 at the transit | the light-travel correction |
| `time_to_eclipse(P, ecc, omega)` | days from the transit to the eclipse | eclipses, phase curves |
| `radial_velocity(t, P, t0, ecc, omega, K)` | m/s | RVs |

- **A parameter that isn't finite or has no meaning raises a `ValueError`:** an eccentricity outside [0, 1), an inclination outside [0, pi], or a period, `a` or stellar radius that isn't positive. Nothing is replaced silently. A time that is NaN gives NaN.
- **`t - t0` is computed first,** and the phase is reduced in units of the period. Subtracting a computed time of periastron from a raw BJD loses about 40 microseconds.
- **No threads and no state.** Calling it twice gives the same bits.

### The solver

The starting point of Markley (1995), followed by one Householder step of third order. It has no tables, no branches and no iterations, so its time doesn't depend on the eccentricity. The largest errors of `(sin(E), cos(E))` against 40-digit references were:

| Solver | e = 0.5 | 0.7 | 0.9 | 0.99 | ns per time |
|---|---|---|---|---|---|
| Contour of Philcox et al. (2021), N = 3, and one Halley step | 6e-16 | 9e-13 | 3e-8 | 1e-4 | 11.7 |
| The same, with one Householder step of third order | 6e-16 | 9e-16 | 4e-10 | 2e-5 | 11.9 |
| orvara (Brandt et al. 2021) | 2e-16 | 5e-16 | 6e-16 | 1e-15 | 8 to 10 |
| **Markley (1995) and one Householder step** | 5e-16 | 8e-16 | 2e-15 | 2e-14 | 15.6 |
| batman's | 2e-7 | 3e-7 | 1e-6 | 1e-5 | 67 to 280 |

The contour is faster and as accurate up to e of about 0.5 to 0.7, but it needs a second method above that. orvara's is the fastest, with a table for each eccentricity and special cases. Once only the times near transit are solved, the difference between them can't be seen in a fit. If that changes, `kepler` can be replaced without touching the rest.

### The times that can be in transit

In the plane of the sky `|x| = r |sin(f - f_transit)|`, and `r` is at least `a (1 - ecc)`. So the separation can be below `dmax` only if

    |sin(f - f_transit)| < dmax / (a (1 - ecc))

on the side of the transit. This gives two mean anomalies in closed form, and the times outside them need no solver. If the right side is 1 or more, all of them are solved. The limit is exact, not a guess: in 20000 random orbits, none of 973945 points with a separation below 1.2 was missed.

### Phase curves and light-travel

**Phase curves.** Of the ones in juliet, only the Lambertian sphere needs the position of the planet, which `phase_angle` gives. The sinusoidal ones use the time of the eclipse, and the ones of kelp the phase.

**Light-travel.** `light_travel_delay` says how much later the light that leaves the planet at a time `t` arrives. But what is known is the time `T` at which it was observed, and `T = t + delay(t)`. juliet takes the delay at `T` instead of at `t`. This isn't exact, because the planet moves along the line of sight in the meantime. The largest errors in the orbits of the grid of section 4, for a star of one solar radius, were:

| e | one step (today), at any phase | one step (today), at the eclipse | two steps, at any phase |
|---|---|---|---|
| 0 | 0.15 s | 0.00001 s | 0.00001 s |
| 0.1 | 0.16 s | 0.02 s | 0.00001 s |
| 0.3 | 0.19 s | 0.06 s | 0.00002 s |
| 0.7 | 0.28 s | 0.11 s | 0.00002 s |
| 0.95 | 0.7 s | 0.09 s | 0.0001 s |
| 0.99 | 1.6 s | 0.10 s | 0.0005 s |

In random orbits they reached 2.1 s at any phase and 0.3 s at the eclipse with one step, and 0.001 s with two. This is far below the precision of most eclipse times.

The second step is `T - delay(T - delay(T))`. juliet does it only when it uses the engine (decision E-g).

## 3. The code

```text
juliet/engine/
  __init__.py    chooses the C or the NumPy version; the public functions
  _numpy.py      the reference version, easy to read
  _c.py          checks the parameters like _numpy.py, and calls _orbit.c
  _orbit.c       the same formulas in C
```

- **It imports nothing from juliet,** and until step E5 the branch only adds files. So it doesn't conflict with the refactor, and it could become a package of its own.
- **Plain C, compiled as an optional extension** (`Extension(..., optional=True)`). If there is no compiler, juliet still installs, and uses the NumPy version. In the prototypes, NumPy alone gave most of the improvement for large datasets with eccentric orbits, and was slower than today's code for small ones.
- **No headers of NumPy.** Arrays go through Python's buffer protocol, so the extension doesn't depend on the version of NumPy.
- **No `-ffast-math`.** It breaks the reduction of the phases and the handling of NaN. The loops are written so that compilers vectorize them without it.
- **The same instructions for every time.** The C code takes the times 32 by 32, and fills up the last block. So a time gives the same number, down to the last bit, whatever other times are with it. It is compiled without fused multiplications (`-ffp-contract=off`), so that x86 and ARM do the same operations. On an Apple M2 this makes the solver about 25% slower, and the separations of a transit, where most times are skipped, 4%.
- **Which version is in use:** `juliet.engine.compiled` is `True` for the C one.
- **Our own code, from the papers.** batman and catwoman are GPL and juliet is MIT, so none of theirs is copied.

### How batman and catwoman receive the separations

Their integrators stay. `TransitModel.light_curve` computes the separations only if the parameters differ from those it stored. So juliet sets `m.ds` and those parameters before calling it, and batman integrates our separations. This uses attributes, not private functions. It was tried with batman 2.5.3 for four limb-darkening laws, with and without supersampling, for transits and eclipses: batman never called its own orbit. catwoman 1.1.0 has the same structure, with `X`, `Y`, `psi` and `phi2` too, and it works the same way. The code is in `tests/support/separations.py`.

Trying catwoman showed four things in it. juliet has all of them today except the one of the threads:

- **The direction of motion leaves out the eccentricity.** `psi` turns the planet so that its two halves follow its motion on the sky, and catwoman uses `tan(psi) = -cos(i) cos(f + omega) / sin(f + omega)`, which is exact only for a circular orbit. The right one is `tan(psi) = -cos(i) (cos(f + omega) + e cos(omega)) / (sin(f + omega) + e sin(omega))`. In 240 random eccentric transits, with radii that differ by 10%, the flux changed by 0.5 to 2 ppm typically, and by up to 20 ppm. In a fit, `phi` absorbs almost all of it, so what changes is `phi`: by `-(b / a) e cos(omega) / (1 - e^2)` radians, which is 1.8 degrees for e = 0.6, b = 0.4 and a = 12. With the engine juliet gives catwoman the exact direction, and without it nothing changes (decision E-h). A test compares both with the light added up piece by piece.
- **A time exactly at the middle of the transit can be wrong by about 110 ppm.** There the separation is `|y|`, and in 157 of 400 orbits rounding left it just below. We give catwoman the larger of the two, which avoids it.
- **It gives wrong orbits with more than one thread,** if it was compiled with OpenMP: the threads share the variables of the loop. juliet uses one, and has to go on like that.
- **Its flux isn't smooth at the level of 0.005 ppm.** In some places, moving the planet by 1e-13 stellar radii changes it by that much.

A test checks, with each version of batman in the CI, that its own orbit isn't called. If a new version changes this, the test fails, instead of juliet getting slower or wrong in silence.

## 4. Tests

The tolerances are set here, before the engine exists. If one isn't met, the reason is found; the tolerance isn't moved.

### The orbits: a grid, in ppm, m/s and mas

Each orbit is compared with the same one solved with 40 digits. The limits apply to the **largest** error at any time of any orbit:

| Data | Limit | For scale | Prototype, largest | Today's code, e up to 0.95 | Today's code, e = 0.99 |
|---|---|---|---|---|---|
| Transits | **0.001 ppm** | the best binned light curves reach a few ppm | 0.0001 | 19 | 76 |
| Eclipses | **0.001 ppm** | the same | 0.0002 | 5 | 13 |
| RVs, K up to 1 km/s | **0.0001 m/s** | the best spectrographs reach about 0.1 m/s | 0.000006 | 0.0003 | 0.003 |
| RVs, K = 10 km/s | **0.001 m/s** | the same | 0.00006 | 0.003 | 0.03 |
| Astrometry, orbits of up to 1000 mas | **0.000001 mas** | the best measurements reach about 0.01 mas | 0.00000004 | 0.00002 | 0.00003 |
| Phase curves | **0.001 ppm** | the same as the transits | 0.0000001 | 0.04 | 0.07 |
| Light-travel delay | **0.000001 s** | a BJD in double precision is rounded to 0.00004 s | 0.00000000003 | 0.00002 | 0.00002 |
| Time of the eclipse | **0.00001 s** | the same | 0.0000003 | | |
| Phase angle, and direction of motion | **1e-9 radians** | | 1e-11 | | |

Today's code is batman, radvel and the astrometry of 2.3.0. The errors of the RVs and the astrometry were measured for K = 1 m/s and an orbit of 1 mas, and scaled. The limits are at least 100 times below the noise of the best data in the third column, and at least 4 times above the largest error of the prototypes, so that another processor or compiler can meet them too.

The grid has all the combinations of:

| Parameter | Values |
|---|---|
| `ecc` | 0, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99 |
| `omega` | every 45 degrees |
| Period (days) and `a` (stellar radii) | 0.5 and 3; 3 and 8; 30 and 40; 365.25 and 215; 4332.6 and 1120 |
| Impact parameter | 0, 0.5, 0.9, 1 |
| `rp` | 0.01, 0.1, 0.2 |
| `K` (m/s) | 1, 100, 1000, 10000 |
| Semi-major axis on the sky (mas) | 0.1, 10, 1000 |
| Cosine of the inclination, and node, for the astrometry | 0, 0.5 and -0.9, each with its own node |
| Inclination, for the phase curves and the light-travel delay | 90, 85, 45 and 5 degrees |

- **The times are BJDs over ten years.** Transits and eclipses are sampled from before the first contact to after the last one, in the first and the last orbit. RVs and astrometry are sampled over the whole orbit, with more times close to the periastron.
- **Orbits with a periastron below 1.5 stellar radii are left out** of the transits, the eclipses, the phase curves and the light-travel delay.
- **The same limits apply to thousands of random orbits,** so that the engine isn't tuned to the grid. The prototypes were tried with 1044 transits of the grid and 12528 random ones, and as many eclipses, and with 325 and 3780 orbits for the RVs and the astrometry.
- **The error of the orbit is measured alone.** Both separations, ours and the one with 40 digits, go through batman's own flux with the same limb darkening. Eclipses have a depth of a tenth of `rp^2`. catwoman has the same limit, with the same step in both integrations. Where its flux isn't smooth (3 of 2904 times) no orbit can meet it, so there catwoman has to give that same flux, within the limit, for the exact orbit moved by less than 1e-11 stellar radii.
- **The grid is also compared with batman, radvel and today's astrometry,** for e up to 0.95: 50 ppm, 0.01 m/s at K = 10 km/s, and 0.0001 mas. The phase curves and the light-travel correction of juliet are compared too: 1 ppm and 0.001 s. These limits are loose because of the errors of today's code. They are there to catch a wrong sign or a wrong angle, which our own reference could share.

### The other levels

| Level | Compared with | Tolerance |
|---|---|---|
| 1. `kepler` | 40-digit references stored in the repository, with M down to 1e-12 | 1e-14 for e up to 0.9; 1e-12 up to 0.999; 1e-10 up to 0.99999 |
| 2. Orbits | 40-digit references | the grid above, for the C and the NumPy versions |
| 2. The times skipped | the same function without skipping | none missed |
| 3. Likelihood | batman's formulas with its solver at 1e-14 instead of 1e-7, in every dataset | 1e-8, or 1e-10 of its value |
| 3. Likelihood | batman as released | no limit: the difference is reported |
| 4. Full fits | the same fit with today's code, on the server | the thresholds of `validation/THRESHOLDS.md` |

- **Full fits.** All the reference fits run with both engines on the same computer. Very small differences can send a sampler along another path, so posteriors are compared, and not samples.
- **Eccentric datasets.** Nearly all of those in `validation/` have circular orbits, where the engine changes least. Step E4 adds two: a real one (R10: HD 80606 b, with e = 0.93) and a synthetic one (S7: e = 0.4, with transits, RVs and astrometry, and known true values). They are fitted like the others in every reference from then on.
  - **Fits with today's code (2026-12-28):** `validation/references/ref-eccentric`, made on the server with `dev-orbits` and three repeats each. They agree with the literature (R10, with the two differences explained in `tests/scientific/targets.py`) and with the true values (S7). Level 4 compares the new engine with them.
  - **They need their own thresholds before level 4.** `validation/THRESHOLDS.json` was measured before they existed, so they get its `default`, which allows shifts of 52σ and says nothing. The same rule applied to their three repeats gives limits of 0.32σ and 2.0 lnZ errors for R10, and 0.45σ and 3.3 for S7.
- **Platforms.** Linux on x86 and on ARM with gcc, and macOS with clang, for each version of Python juliet supports. Levels 1 to 3 run on all of them, for the C and the NumPy versions.
- Levels 1 to 3 stay in the test suite for good.

## 5. Timing

Each run of the tests at levels 1 to 4 can save how long both engines take, always **today's code and the engine in the same run, on the same computer, in turns**.

| What | How | Where |
|---|---|---|
| Functions: ns per time for 30, 300, 3000 and 30000 times, and e of 0, 0.3 and 0.9 | `pytest tests/engine --save-timing FILE` | the C and NumPy versions, batman, catwoman, radvel and the solver of `juliet/orbits.py` |
| Likelihoods: ms per call | `benchmarks/likelihood.py --engines`, from step E5, when a model can use the engine | its nine datasets, and new ones: eccentric, catwoman, astrometry |
| Full fits: hours, number of likelihood calls, and ms per call | the bundles of `validation/`, which already store the run time; the calls are added | the reference fits on the server |

- **Each record says what was measured:** commit, date, processor, system, compiler and its options, versions of the packages, the median, the scatter between repeats, and the ratio between the two engines. It has no names of users or computers. For the functions, the ratio is between the engine and the code that juliet uses today for the same calculation.
- **Records are kept, not overwritten,** in `benchmarks/results/engine/`: one file per run that we want to keep. The CI uploads its own as artifacts, one for each platform.
- **`benchmarks/report.py` turns the records into a table** for the CHANGELOG and the documentation of 3.1. No number is copied by hand, and what gets slower is in the table too, in bold.
- **A test never fails for being slow.** The computers of the CI are shared, and their times change too much. The rule of 5% of `benchmarks/README.md` applies on a quiet computer.
- **The number of calls matters:** a fit can take longer only because the sampler needed more of them. The ms per call says what the engine did.

**First results on the server (E4, 2026-12-29):** an Intel Xeon Gold 6254 with GCC 11.5 and SSE2 instructions, in `benchmarks/results/engine/2026-12-29-xeon-gold-6254.json`. `python benchmarks/report.py` with that file gives the whole table. With 3000 times:

| What | Today's code | e = 0 | e = 0.3 | e = 0.9 |
|---|---|---|---|---|
| Transit, over three periods | batman | 7.0 | 53 | 68 |
| Transit, only times inside of it | batman | 2.6 | 6.4 | 6.5 |
| Asymmetric transit, over three periods | catwoman | 3.9 | 3.9 | 4.7 |
| Phase curve | juliet, with batman | 1.0 | 4.0 | 5.0 |
| Light-travel time | juliet | 1.3 | 4.0 | 4.4 |
| Radial velocities | radvel | 1.5 | 5.8 | 6.9 |
| Astrometry | juliet | 4.3 | 3.4 | 5.1 |

The numbers are how many times faster the engine is. Next to the ones of the laptop (Apple M2), they are somewhat smaller for eccentric transits over three periods (53 and 68, instead of 63 and 91), and larger for the radial velocities and the astrometry. Of the 108 configurations of the whole table, 2 are slower than today's code, both on circular orbits: catwoman's with 30 times (0.89) and the phase curve with 30000 (0.96). These are the times of the orbits alone, not of a fit.

## 6. How users get it

**In 3.1** nothing changes unless they ask for it:

```python
dataset = juliet.load(..., orbit_engine = 'juliet')    # the default is 'legacy'
```

It is an argument of `load`, so fits and evaluations of the same dataset use the same engine. It is stored with the results, so that a fit made with one engine isn't loaded as if it was made with the other.

**To make feedback easy,** a function runs both engines on the user's own dataset and posterior samples, and prints a short text to paste in an issue: how much faster it is, the largest difference in the log-likelihood, and the versions. It sends nothing by itself.

**In 3.2** it becomes the default, if:

1. all the levels of section 4 pass, on x86 too;
2. no issue about the engine is open;
3. users have tried it on their own data, including eccentric orbits, RVs and astrometry.

`orbit_engine = 'legacy'` stays available. Results change slightly for those who don't choose, so 3.2 lists it under "Changed results".

## 7. Steps

Each step is a pull request into `dev-orbits`, and `dev-3.0` is merged into `dev-orbits` regularly.

| Step | What | Needs |
|---|---|---|
| E1 | The NumPy version, the 40-digit references and the tests of levels 1 and 2 | this document approved |
| E2 | The C version, its build, and the platforms in the CI | E1 |
| E3 | `--save-timing`, the records and the report | E2 |
| E4 | The new datasets, and the first timing on the server (x86) | E3 |
| E5 | RVs, astrometry and light-travel through the engine, with `orbit_engine` | phase 4 of the refactor |
| E6 | Transits, eclipses and phase curves | E5 |
| E7 | The likelihoods of level 3, and the fits of level 4 on the server | E6 |
| E8 | Wheels, documentation, the function for feedback, and the merge for 3.1 | E7, and 3.0.0 released |

E1 to E4 are done. E5 and E6 wait for the refactor to leave one place where each model gets its orbit (step 4.2 of the plan). That is the only thing this design asks from 3.0.

**Not included:** our own transit integrator, the Rossiter-McLaughlin effect, relative astrometry, derivatives of the models, and the mass of the companion in the relation between the stellar density and `a`. That last one changes results whatever the engine, and is a separate decision.

## 8. Risks

| Risk | What is done |
|---|---|
| The improvement is smaller on x86, where most fits run. | Measured on the server in step E4: it is similar to the one of the laptop (section 5). |
| juliet has to build and publish its own wheels. Until 2.2.11, one wheel was good for every computer. With the C code, a wheel is only good for one system and version of Python. | The extension is optional, and the NumPy version always works. For 3.1, either the CI builds the wheels, or only the source is uploaded and pip compiles it. To be decided before that release. Compiled wheels also need us to choose the processor instructions: in the CI's Linux x86 record, AVX2 came from the default of that image's compiler and not from juliet's options, and a wheel built like that would crash on processors without it. |
| A new version of batman or catwoman stops accepting our separations. | The test of section 3, and the CI job with the latest dependencies. |
| `dev-orbits` drifts away from `dev-3.0`. | It only adds files until E5. |
| 3.1 already has the plotting suite and astrometry as a data kind (phases 8 and 9). | The engine is optional, so it can't delay them: if it isn't ready, it moves to the next release. |

## 9. Decisions for the maintainer

| # | Decision | State |
|---|---|---|
| E-a | The name of the argument and its values. They become permanent with 3.1. | Approved: `orbit_engine = 'legacy'` or `'juliet'` |
| E-b | The tolerances of section 4 | Approved, with the grid |
| E-c | The real eccentric dataset | Approved: HD 80606 b, if its public data are enough |
| E-d | When 3.2 can change the default | Approved: the three conditions of section 6, with no fixed date |
| E-e | The function for feedback | Approved |
| E-f | The limits of section 4 for the phase curves, the light-travel delay, the eclipse time and the phase angle, and how catwoman's limit is measured | Approved |
| E-g | Whether the engine does the light-travel correction in two steps. Today's code would stay as it is. | Approved: yes |
| E-h | Whether juliet gives catwoman the exact direction of motion when it uses the engine | Approved: yes, and the authors of catwoman are told |

## References

- Brandt et al. (2021), orvara: [arXiv:2105.11671](https://arxiv.org/abs/2105.11671)
- Markley (1995): [doi:10.1007/BF00691917](https://doi.org/10.1007/BF00691917)
- Philcox et al. (2021): [arXiv:2103.15829](https://arxiv.org/abs/2103.15829)
- Winn (2010), Transits and occultations: [arXiv:1001.2010](https://arxiv.org/abs/1001.2010)
