# How long the likelihood takes

A fit calls juliet's log-likelihood from thousands to millions of times, so a slower likelihood is a slower fit. `likelihood.py` measures it, to notice when a change makes it slower:

    python benchmarks/likelihood.py --against v.2.2.11       # this checkout against a tag, branch or commit (about 2 minutes)
    python benchmarks/likelihood.py                          # this checkout only
    python benchmarks/likelihood.py --against dev-3.0 --only ttvs,light-travel

It needs juliet's dependencies, and nothing else. It times `fit.loglike`, the function that samplers call, for nine datasets of `validation/`, at the 200 posterior samples stored for each in `validation/references/ref-2.2.11`. No sampler runs.

**The rule:** in the refactor, a step that makes any configuration more than 5% slower needs the maintainer's approval. With `--against`, the script marks those as **slower** and exits with an error.

## Reading the table

- **Change (%)** is positive if this checkout is slower. Both versions run in turns on the same computer, in several processes each, and the error is the scatter between processes. The same code against itself gave changes of up to 1% on a laptop (Apple M2, 2026-12-26), so a change of 5% is well above the noise. If the errors are above 1% or so, the computer is busy: repeat it, or use more `--processes`.
- **"N of 200 log-likelihoods differ"** means that the two versions don't compute the same thing. In a pure refactor that is a mistake, whatever the time.
- Milliseconds depend on the computer. Compare them only within one table.

`results/v.2.2.11.json` has the times of juliet 2.2.11, where the refactor starts, on that laptop. To compare with it on any other computer, use `--against v.2.2.11`.
