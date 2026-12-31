"""
juliet's models and likelihood for the data of Gaia-4, against those of another code (kepmodel), without a sampler.

The numbers are in validation/data/gaia-4/reference_vectors.json, made by validation/make_gaia4_vectors.py, which says how. The
vectors are the published orbit, the same one seen from the other side, circular, very eccentric, edge-on and almost face-on
orbits, and random ones from the priors of the tutorial.

The logic of the tolerances, which were written in issue #211 before comparing:

- Two codes that solve the same equations have to agree much better than the instruments. The best errors of these Gaia data are
  about 0.02 mas, and the best velocities of today have errors of about 0.3 m/s: MODEL_MAS and MODEL_MS are 200 000 and 30 000
  times smaller. Rounding is smaller still.
- What matters to a sampler are differences of the log-likelihood, and ln Z has an error of about 0.1 in these fits: LN_LIKELIHOOD
  is a thousand times smaller. The random vectors are so far from the data that their log-likelihoods are of millions, so for
  them it is relative (LN_LIKELIHOOD_REL).

If one of these tests fails, a model or a convention of juliet has changed. The tolerances are not to be adjusted.
"""
import json

import numpy as np
import pytest

import juliet
from contract.helpers import fit_without_sampling, free_vector
from scientific.datasets import DATA, ROOT

MODEL_MAS = 1e-7
MODEL_MS = 1e-5
LN_LIKELIHOOD = 1e-4
LN_LIKELIHOOD_REL = 1e-9

TUTORIALS = ROOT / 'docs' / 'tutorials'
VECTORS = json.loads((DATA / 'gaia-4' / 'reference_vectors.json').read_text())['vectors']


@pytest.fixture(scope='module')
def gaia():
    return juliet.astrometry_likelihood(*np.loadtxt(TUTORIALS / 'gaia4_astrometry.dat', unpack=True))


@pytest.mark.parametrize('name', VECTORS)
def test_the_models_and_the_likelihood_are_those_of_another_code(name, gaia, out_folder):
    expected = VECTORS[name]
    parameters = expected['parameters']
    np.testing.assert_allclose(gaia.evaluate('Gaia', parameters), expected['astrometry'], rtol=0., atol=MODEL_MAS)

    rvs = {}
    if 'velocities' in expected:
        rvs['rvfilename'] = str(TUTORIALS / 'gaia4_rvs.dat')
    results = fit_without_sampling(parameters, out_folder, extra_loglikelihood=gaia, **rvs)
    log_likelihood = results.loglike(free_vector(results, parameters))
    assert log_likelihood == pytest.approx(expected['log_likelihood'], rel=LN_LIKELIHOOD_REL, abs=LN_LIKELIHOOD)

    for instrument, velocities in expected.get('velocities', {}).items():
        t = np.sort(results.data.times_rv[instrument])
        model = results.rv.evaluate(instrument, t=t, parameter_values=parameters)
        np.testing.assert_allclose(model, velocities, rtol=0., atol=MODEL_MS)


def test_the_other_side_looks_the_same_on_the_sky_but_not_in_velocity():
    """The vectors do what they are for: astrometry can't tell the two orbits, and the radial velocities can."""
    def difference(name):
        return VECTORS[name]['log_likelihood'] - VECTORS[name + ', other side']['log_likelihood']

    assert abs(difference('astrometry')) < LN_LIKELIHOOD
    assert difference('joint') > 1000.
