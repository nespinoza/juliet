"""
Dataset A1: a fit whose posterior and evidence are known exactly, to check the samplers.

One spectrograph (A) and no planet signal: the RVs are mu_A + theta0_A x0 + theta1_A x1 + theta2_A x2 plus Gaussian
noise of known size, with independent normal priors on the four coefficients and every other parameter fixed (the
planet's K is 0 and there is no jitter). The likelihood is then Gaussian and linear in the parameters, so the posterior
is a Gaussian whose mean, covariance and evidence follow in closed form. x0 and x1 are strongly correlated, so the
posterior has a narrow, tilted direction, which samplers find harder than independent parameters.

Whatever a fit of A1 gets wrong comes from the sampler or from how juliet drives it, not from an astrophysical model.
validation/make_synthetic_data.py writes the data; the catalog's 'A1' fits it.
"""
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).resolve().parent / 'data' / 'synthetic' / 'analytic-linear-gaussian'
NAMES = ['mu_A', 'theta0_A', 'theta1_A', 'theta2_A']
PRIOR_MEAN, PRIOR_SD = 0., 5.
# The parameters juliet needs that don't change the model:
FIXED = {'P_p1': 10., 't0_p1': 2458461., 'K_p1': 0., 'ecc_p1': 0., 'omega_p1': 90., 'sigma_w_A': 0.}

# How close a fit has to come, in units of the exact posterior. Over six runs of each sampler with 300 live points
# (emcee: 32 walkers, 1500 steps), none used more than half of the mean, width and lnZ tolerances. They catch a
# sampler that is biased, too narrow or too wide, or that loses the correlation:
TOLERANCES = {
    'mean_sigma': 0.2,             # |fitted mean - exact mean| / exact standard deviation
    'sd_ratio': (0.85, 1.15),      # fitted standard deviation / exact
    # |fitted - exact| correlation coefficient, for each pair. Sampling noise reaches 0.06 with a few hundred
    # independent samples (measured over six runs of each sampler with 300 live points):
    'correlation': 0.12,
    'lnZ_errors': 3.,              # |fitted - exact| lnZ, in units of the sampler's own lnZ error...
    'lnZ_floor': 0.5,              # ...plus this, because nested samplers underestimate that error
}


def priors():
    out = {name: {'distribution': 'fixed', 'hyperparameters': value} for name, value in FIXED.items()}
    out.update({name: {'distribution': 'normal', 'hyperparameters': [PRIOR_MEAN, PRIOR_SD]} for name in NAMES})
    return out


def design(path=FOLDER / 'rvs.dat'):
    """(X, y, errors): the design matrix (a column of ones and the three regressors), the RVs and their errors."""
    columns = np.loadtxt(path, usecols=(0, 1, 2, 4, 5, 6))
    X = np.column_stack([np.ones(len(columns)), columns[:, 3:]])
    return X, columns[:, 1], columns[:, 2]


def exact(path=FOLDER / 'rvs.dat'):
    """{'names', 'mean', 'covariance', 'lnZ'} of the exact posterior."""
    X, y, errors = design(path)
    prior_covariance = np.eye(len(NAMES)) * PRIOR_SD ** 2
    inverse_noise = np.diag(1. / errors ** 2)
    covariance = np.linalg.inv(np.linalg.inv(prior_covariance) + X.T @ inverse_noise @ X)
    mean = covariance @ (X.T @ inverse_noise @ y + np.linalg.inv(prior_covariance) @ np.full(len(NAMES), PRIOR_MEAN))
    # The evidence is the density of y under the prior predictive, N(X prior_mean, noise + X prior_covariance X^T):
    marginal = np.diag(errors ** 2) + X @ prior_covariance @ X.T
    residual = y - X @ np.full(len(NAMES), PRIOR_MEAN)
    _, logdet = np.linalg.slogdet(2. * np.pi * marginal)
    lnZ = -0.5 * (logdet + residual @ np.linalg.solve(marginal, residual))
    return {'names': list(NAMES), 'mean': mean, 'covariance': covariance, 'lnZ': float(lnZ)}


def discrepancies(samples, lnZ=None, lnZerr=None, tolerances=TOLERANCES, path=FOLDER / 'rvs.dat'):
    """
    What in a fit of A1 is outside the tolerances, as {check: value}; empty when it agrees with the exact posterior.
    samples: {parameter: array of equally weighted posterior samples}. lnZ and lnZerr: None for an MCMC sampler.
    """
    truth = exact(path)
    values = np.column_stack([np.asarray(samples[name], dtype=float) for name in truth['names']])
    sd = np.sqrt(np.diag(truth['covariance']))
    found = {}
    for i, name in enumerate(truth['names']):
        shift = abs(values[:, i].mean() - truth['mean'][i]) / sd[i]
        if shift > tolerances['mean_sigma']:
            found['mean ' + name] = round(float(shift), 3)
        ratio = values[:, i].std() / sd[i]
        if not tolerances['sd_ratio'][0] <= ratio <= tolerances['sd_ratio'][1]:
            found['sd ratio ' + name] = round(float(ratio), 3)
    fitted = np.corrcoef(values, rowvar=False)
    expected = truth['covariance'] / np.outer(sd, sd)
    for i in range(len(sd)):
        for j in range(i + 1, len(sd)):
            if abs(fitted[i, j] - expected[i, j]) > tolerances['correlation']:
                found['correlation {} {}'.format(truth['names'][i], truth['names'][j])] = round(float(fitted[i, j]), 3)
    if lnZ is not None:
        allowed = tolerances['lnZ_errors'] * (lnZerr or 0.) + tolerances['lnZ_floor']
        if abs(lnZ - truth['lnZ']) > allowed:
            found['lnZ'] = round(float(lnZ - truth['lnZ']), 3)
    return found
