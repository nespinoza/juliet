# How long juliet takes

## The likelihood

A fit calls juliet's log-likelihood from thousands to millions of times, so a slower likelihood is a slower fit. `likelihood.py` measures it, to notice when a change makes it slower:

    python benchmarks/likelihood.py --against v.2.2.11       # this checkout against a tag, branch or commit (about 2 minutes)
    python benchmarks/likelihood.py                          # this checkout only
    python benchmarks/likelihood.py --against dev-3.0 --only ttvs,light-travel

It needs juliet's dependencies, and nothing else. It times `fit.loglike`, the function that samplers call, for nine datasets of `validation/`, at the 200 posterior samples stored for each in `validation/references/ref-2.2.11`. No sampler runs.

**The rule:** in the refactor, a step that makes any configuration more than 5% slower needs the maintainer's approval. With `--against`, the script marks those as **slower** and exits with an error.

### Reading the table

- **Change (%)** is positive if this checkout is slower. Both versions run in turns on the same computer, in several processes each, and the error is the scatter between processes. The same code against itself gave changes of up to 1% on a laptop (Apple M2, 2026-12-26), so a change of 5% is well above the noise. If the errors are above 1% or so, the computer is busy: repeat it, or use more `--processes`.
- **"N of 200 log-likelihoods differ"** means that the two versions don't compute the same thing. In a pure refactor that is a mistake, whatever the time.
- Milliseconds depend on the computer. Compare them only within one table.

`results/v.2.2.11.json` has the times of juliet 2.2.11, where the refactor starts, on that laptop. To compare with it on any other computer, use `--against v.2.2.11`.

## The orbit engine

No model of juliet uses `juliet/engine` yet (`docs/dev/refactoring/orbit_engine.md`), so its functions are timed on their own, against the codes that juliet uses today for the same calculation: batman, catwoman, radvel and juliet itself.

    pytest tests/engine --save-timing FILE                # about half a minute. FILE can't exist
    python benchmarks/report.py FILE                      # how many times faster the engine is
    python benchmarks/report.py --all FILE                # also the nanoseconds of every code

The tests use the `juliet` of the checkout, so its C version has to be compiled there (`python setup.py build_ext --inplace`), even if `juliet` is installed. With `JULIET_ENGINE_IN_C=required` in front of `pytest`, they stop if it isn't.

All the codes run in the same process, in turns, for 25 rounds. Each round gives one ratio between today's code and the engine, and what is saved is the median, and half of the range with the central 68% of the values as the scatter. The test checks that all of them calculate the same thing. It never fails for being slow.

- **The orbit** has a period of 10 days and `a` of 20 stellar radii. Except inside the transit, the times are evenly spread over three periods, so few of them are in a transit or an eclipse. The engine skips the others, which is why it gains so much there. "Only times inside of it" is the opposite: no time can be skipped.
- **In bold, what is slower than today's code.** With 30 times, most of what the engine takes is the cost of calling its Python functions, from one to a few microseconds.
- **These are not the times of a fit.** The likelihood also needs the flux, the GPs, etc.

The records that we keep are in `results/engine/`, one file for each run. They say the commit, the date, the processor, the system, the compiler and the versions of the packages, and nothing about whose computer it was. If the commit ends in `-dirty`, there were changes without a commit: don't keep that one. The CI also makes one for each system, which can be downloaded from its page as `timing-*`, but its computers are shared, so their numbers change more.
