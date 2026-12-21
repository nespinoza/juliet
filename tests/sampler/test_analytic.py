"""
Each installed sampler, driven by juliet, against a posterior known exactly. Needs --run-sampler.

A1 (validation/analytic.py) is a linear model with a Gaussian likelihood and normal priors, so its posterior mean,
covariance and evidence are known in closed form. A fit that misses them points at the sampler, or at how juliet drives
it, and not at juliet's models. CI runs this with the pinned versions and with the latest ones, so that a new release
of a sampler that changes its posteriors shows up here before it reaches the reference fits.

Fewer live points and steps than the reference fits (validation/settings.py), to take seconds. The dynesty fits are
seeded through rstate, which juliet forwards from 2.2.11 (issue #138).
"""
import numpy as np
import pytest

import juliet
from scientific.datasets import arguments  # (puts validation/ on sys.path)
import analytic  # noqa: E402  validation/analytic.py

pytestmark = pytest.mark.sampler

SETTINGS = {
    'dynesty': dict(n_live_points=300),
    'dynamic_dynesty': dict(n_live_points=300),
    'ultranest': dict(n_live_points=300),
    'multinest': dict(n_live_points=300),
    'emcee': dict(nwalkers=32, nsteps=1500, nburnin=1000),
}
SEED = 138


@pytest.mark.parametrize('sampler,module', [
    ('dynesty', 'dynesty'),
    ('dynamic_dynesty', 'dynesty'),
    ('ultranest', 'ultranest'),
    ('emcee', 'emcee'),
    pytest.param('multinest', 'pymultinest', marks=pytest.mark.requires_multinest),
])
def test_sampler_finds_the_exact_posterior(sampler, module, out_folder):
    pytest.importorskip(module)
    load_kwargs, fit_kwargs = arguments('A1')
    # MultiNest stops the process when a path is too long; tests run in their own temporary directory (see
    # test_recovery.py):
    folder = 'fit/' if sampler == 'multinest' else out_folder
    seed = {'rstate': np.random.default_rng(SEED)} if 'dynesty' in sampler else {}
    results = juliet.load(out_folder=folder, **load_kwargs).fit(sampler=sampler, **SETTINGS[sampler], **seed,
                                                                **fit_kwargs)
    posteriors = results.posteriors
    assert analytic.discrepancies(posteriors['posterior_samples'], posteriors.get('lnZ'),
                                  posteriors.get('lnZerr')) == {}
