# Import batman, for lightcurve models:
import batman
# Try to import catwoman:
try:
    import catwoman
    have_catwoman = True

    major,minor,bug = catwoman.__version__.split('.')
    if int(major) < 1 or (int(major) == 1 and int(minor) < 1):

        print('Warning: you are using a version of catwoman which is < 1.1.0; this can significantly bias your results (see Holmberg+2026). Please upgrade your version of catwoman to 1.1.0 and above.')

except:
    have_catwoman = False

# Import radvel, for RV models:
import radvel
# Import george for detrending:
try:
    import george
except:
    print(
        'Warning: no george installation found. No non-celerite GPs will be able to be used'
    )
# Import celerite for detrending:
try:
    import celerite
    from celerite import terms

    # This class was written by Daniel Foreman-Mackey for his paper:
    # https://github.com/dfm/celerite/blob/master/paper/figures/rotation/rotation.ipynb
    class RotationTerm(terms.Term):
        parameter_names = ("log_amp", "log_timescale", "log_period",
                           "log_factor")

        def get_real_coefficients(self, params):
            log_amp, log_timescale, log_period, log_factor = params
            f = np.exp(log_factor)
            return (
                np.exp(log_amp) * (1.0 + f) / (2.0 + f),
                np.exp(-log_timescale),
            )

        def get_complex_coefficients(self, params):
            log_amp, log_timescale, log_period, log_factor = params
            f = np.exp(log_factor)
            return (
                np.exp(log_amp) / (2.0 + f),
                0.0,
                np.exp(-log_timescale),
                2 * np.pi * np.exp(-log_period),

            )
except:
    print(
        'Warning: no celerite installation found. No celerite GPs will be able to be used'
    )

# Check existence of different samplers. First, import dynesty for (dynamic) nested sampling:
try:
    import dynesty
    from dynesty.utils import resample_equal
    force_pymultinest = False
except:
    force_pymultinest = True

# Import multinest for (importance) nested sampling:
try:
    import pymultinest
    force_dynesty = False
except:
    force_dynesty = True

# Emcee for MCMC-ing:
try:
  
    import emcee
    
except:

    print(
        "Warning: no emcee installation found. Will not be able to sample using sampler = 'emcee'."
    )

# Import zeus for fast MCMC:
try:
  
    import zeus
    
except:
  
    print(
        "Warning: no zeus installation found. Will not be able to sample using sampler = 'zeus'."
    )

# Import generic useful classes:
import os
import sys
import copy
import hashlib
import pickle
import shutil
import numpy as np
# Useful imports for parallelization:
import inspect
import warnings
import multiprocessing as mp
from multiprocessing import Pool
import contextlib

# Define constants on the code:
from .orbits import G  # Gravitational constant, mks
log2pi = np.log(2. * np.pi)  # ln(2*pi)

# Import all the utils functions:
from .utils import *
from . import orbits
from .astrometry import astrometry_likelihood

# What the GP solvers raise when a covariance matrix can't be factorized (for example, when it isn't positive definite
# for the parameters tried). A likelihood evaluation that raises one of them gets a log-likelihood of -inf and is
# counted (model.gp_failures); anything else is raised.
GP_SOLVER_ERRORS = (np.linalg.LinAlgError,)
try:
    GP_SOLVER_ERRORS += (celerite.solver.LinAlgError,)
except NameError:
    pass

# The start of the error (a RuntimeError) of batman when it can't solve Kepler's equation. It happens for some orbits with
# eccentricities above 0.97 or so, depending on the times:
BATMAN_KEPLER_ERROR = 'Eccentric anomaly computation'

__all__ = ['load', 'fit', 'gaussian_process', 'model']

def _accepted_keywords(function):
    """The names of the keyword arguments a function, method or class accepts.

    Read with inspect, which works for dynesty's samplers whatever the version: dynesty 2 and 3 build
    NestedSampler in __new__, with no __init__ of its own, and a function's __code__.co_varnames also lists its local
    variables. Before 2.2.11, juliet read them that way and dropped the keywords meant for dynesty's NestedSampler.
    """
    try:
        parameters = inspect.signature(function).parameters
    except (TypeError, ValueError):
        return set()
    return {name for name, parameter in parameters.items()
            if parameter.kind in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY)}


def _warn_unused_keywords(kwargs, used, sampler):
    """Warn once for each keyword given to fit that the sampler's functions don't accept."""
    unused = sorted(set(kwargs) - set(used))
    if unused:
        warnings.warn('These keywords were given to fit but are not accepted by {}, so they are ignored: {}.'.format(
            sampler, ', '.join(unused)))


def _warn_not_finite(description, values):
    """Warn if some of the values (numbers, or arrays of them) are NaN or infinite. Anything else is not checked."""
    try:
        nbad = np.sum(~np.isfinite(np.asarray(values, dtype=float)))
    except (TypeError, ValueError):
        return
    if nbad > 0:
        warnings.warn('{} of the values of {} are NaN or infinite. The log-likelihood can\'t be computed with them, so the '
                      'results of a fit would be meaningless. Remove those data points.'.format(nbad, description))


def _digest(*arrays):
    """
    A short hash of arrays of numbers, written with ten decimals, as juliet writes them to files. So data read back from
    an output folder give the hash of the data that were saved there.
    """
    sha = hashlib.sha256()
    for array in arrays:
        sha.update(','.join('{0:.10f}'.format(value) for value in np.ravel(array)).encode() + b';')
    return sha.hexdigest()[:16]


def _describe(value):
    """A string that identifies the value of an option: numbers and names as they are, arrays by their hash."""
    if isinstance(value, dict):
        return '{' + ', '.join('{}: {}'.format(key, _describe(value[key])) for key in sorted(value, key=str)) + '}'
    if value is None or isinstance(value, (str, bool, np.bool_)):
        return str(value)
    try:
        array = np.asarray(value, dtype=float)
        return repr(float(array)) if array.ndim == 0 else 'array ' + _digest(array)
    except (TypeError, ValueError):
        return type(value).__name__


def _prior_fingerprint(priors):
    """{description: value} of the priors. The same for a dictionary and for the file juliet writes with it."""
    out = {}
    for pname, prior in priors.items():
        if pname[:10] == 'sigma_w_rv':
            # (An old name, which readpriors changes.)
            pname = 'sigma_w_' + pname.split('_')[-1]
        values = ', '.join(repr(float(value)) for value in np.ravel(prior['hyperparameters']))
        out['prior on ' + pname] = '{}({})'.format(prior['distribution'].lower(), values)
    return out


def _data_fingerprint(kind, t, y, yerr, instrument_indexes):
    """{description: hash} of the data of each instrument."""
    return {'{} of {}'.format({'lc': 'photometry', 'rv': 'radial velocities'}[kind], instrument):
            _digest(t[indexes], y[indexes], yerr[indexes]) for instrument, indexes in instrument_indexes.items()}


def _regressor_fingerprint(name, regressors):
    """{description: hash} of the regressors of each instrument."""
    return {'{} regressors of {}'.format(name, instrument): _digest(values)
            for instrument, values in (regressors or {}).items()}


def _function_source(function):
    """A hash of a function's source code, or None if it can't be read (for example, if typed in a terminal)."""
    try:
        return hashlib.sha256(inspect.getsource(function).encode()).hexdigest()[:16]
    except (OSError, TypeError):
        return None


def _differences(old, new):
    """A list of lines, one for each key whose value is not the same in two fingerprints."""
    lines = []
    for key in sorted(set(old) | set(new)):
        if old.get(key) == new.get(key):
            continue
        if key not in new:
            lines.append(key + ': not in this fit')
        elif key not in old:
            lines.append(key + ': only in this fit')
        elif 'regressors of' in key or key.startswith(('photometry of', 'radial velocities of', 'astrometry of')):
            lines.append(key + ': not the same values')
        else:
            lines.append('{}: was {}, now {}'.format(key, old[key], new[key]))
    return lines


# Version of the fingerprints saved with the results. Change it if the same inputs get another fingerprint: results with
# another version are read as those that have none.
FINGERPRINT_VERSION = 1


# The longest outputfiles_basename (out_folder and "jomnest_") that works in every version of MultiNest: it adds up to 22
# characters, and versions up to 3.10 cut the names of its files at 100. Later versions accept up to 1000.
MULTINEST_MAX_BASENAME = 78


class load(object):
    """
    Given a dictionary with priors (or a filename pointing to a prior file) and data either given through arrays
    or through files containing the data, this class loads data into a juliet object which holds all the information
    about the dataset. Example usage:

               >>> data = juliet.load(priors=priors,t_lc=times,y_lc=fluxes,yerr_lc=fluxes_errors)

    Or, also,

               >>> data = juliet.load(input_folder = folder)

    :param priors: (optional, dict or string)
        This can be either a python ``string`` or a python ``dict``. If a ``dict``, this has to contain each of
        the parameters to be fit, along with their respective prior distributions and hyperparameters. Each key
        of this dictionary has to have a parameter name (e.g., ``p_p1``, ``sigma_w_TESS``), and each of
        those elements are, in turn, dictionaries as well containing two keys: a ``distribution``
        key which defines the prior distribution of the parameter and a ``hyperparameters`` key,
        which contains the hyperparameters of that distribution.

        Example setup of the ``priors`` dictionary:
            >>> priors = {}
            >>> priors['p_p1'] = {}
            >>> priors['p_p1']['distribution'] = 'Uniform'
            >>> priors['p_p1']['hyperparameters'] = [0.,1.]

        The distributions (in any capitalisation) are ``uniform`` (hyperparameters: lower and upper limits), ``normal`` (mean and
        standard deviation), ``truncatednormal`` (mean, standard deviation, lower and upper limits), ``loguniform`` or its synonym
        ``jeffreys`` (lower and upper limits), ``modjeffreys`` (turning point and upper limit), ``beta`` (its two shape
        parameters), ``exponential`` (one number; see below) and ``fixed`` (the value).

        ``exponential`` is a Gamma distribution, whose shape is the hyperparameter and whose scale is 1. Only with a
        hyperparameter of 1 is it an exponential distribution.

        If a ``string``, this has to contain the filename to a proper juliet prior file; the prior ``dict`` will
        then be generated from there. A proper prior file has in the first column the name of the parameter,
        in the second the name of the distribution, and in the third the hyperparameters of that distribution for
        the parameter. If using MCMC, a fourth column has the starting value of the parameter (see ``starting_point``).

        Note that this along with either lightcurve or RV data (or an ``extra_loglikelihood``) or a ``input_folder`` has to be
        given in order to properly load a juliet data object.

    :param starting_point: (mandatory if using MCMC, useless if using nested samplers, dict)
        Dictionary indicating the starting value of each of the parameters for the MCMC run (i.e., currently only of use for ``emcee`` and ``zeus``). Keys should be consistent with the ``prior`` namings above;
        each key should have an associated float with the starting value. This is of no use if using nested samplers (which sample directly from the prior).
        If ``priors`` is a prior file, the starting values can also be given in a fourth column of that file; the ones given here are used over those.

    :param input_folder: (optional, string)
        Python ``string`` containing the path to a folder containing all the input data --- this will thus be load into a
        juliet data object. This input folder has to contain at least a ``priors.dat`` file with the priors and either a ``lc.dat``
        file containing lightcurve data or a ``rvs.dat`` file containing radial-velocity data (unless the only data are those of an
        ``extra_loglikelihood``, which is not in the folder: see below). If in this folder a ``GP_lc_regressors.dat``
        file or a ``GP_rv_regressors.dat`` file is found, data will be loaded into the juliet object as well.

        A folder written by ``juliet`` (see ``out_folder``) has the data, the regressors and the priors, but not the other options
        of ``load``. Give again the ones you used, or their defaults apply: ``ld_laws``, the
        supersampling options (``lc_instrument_supersamp``, ``lc_n_supersamp`` and ``lc_exptime_supersamp``), ``matern_eps``,
        ``george_hodlr``, ``non_linear_functions`` and ``extra_loglikelihood``. ``fit`` raises an error if they are not those
        of the results in the folder.

        Note that at least this or a ``priors`` string or dictionary, along with either lightcurve or RV data (or an
        ``extra_loglikelihood``) has to be given in order to properly load a juliet data object.

    :param t_lc: (optional, dictionary)
        Dictionary whose keys are instrument names; each of those keys is expected to have arrays with the times corresponding to those instruments.
        For example,
                                    >>> t_lc = {}
                                    >>> t_lc['TESS'] = np.linspace(0,100,100)

        Is a valid input dictionary for ``t_lc``.

    :param y_lc: (optional, dictionary)
        Similarly to ``t_lc``, dictionary whose keys are instrument names; each of those keys is expected to have arrays with the fluxes corresponding to those instruments.
        These are expected to be consistent with the ``t_lc`` dictionaries.

    :param yerr_lc: (optional, dictionary)
        Similarly to ``t_lc``, dictionary whose keys are instrument names; each of those keys is expected to have arrays with the errors on the fluxes corresponding to those instruments.
        These are expected to be consistent with the ``t_lc`` dictionaries.

    :param GP_regressors_lc: (optional, dictionary)
        Dictionary whose keys are names of instruments where a GP is to be fit. On each name/element, an array of
        regressors of shape ``(m,n)`` containing in each column the ``n`` GP regressors to be used for
        ``m`` photometric measurements has to be given. Note that ``m`` for a given instrument has to be of the same length
        as the corresponding ``t_lc`` for that instrument. Also, note the order of each regressor of each instrument has to match
        the corresponding order in the ``t_lc`` array. That order can be any, also for ``celerite`` kernels (which need a single
        regressor, i.e., ``n = 1``).
        For example,

                                    >>> GP_regressors_lc = {}
                                    >>> GP_regressors_lc['TESS'] = np.linspace(-1,1,100)

        If a global model wants to be used, then the instrument should be ``lc``, and each of the ``m`` rows should correspond to the ``m`` times.
        If the regressor of a global ``celerite`` kernel is not in ascending order, ``juliet`` orders the data by it: the ``t_lc``, ``y_lc`` and ``yerr_lc`` of this object, and the models ``evaluate`` returns, are then in that order.

    :param linear_regressors_lc: (optional, dictionary)
        Similarly as for ``GP_regressors_lc``, this is a dictionary whose keys are names of instruments where a linear regression is to be fit.
        On each name/element, an array of shape ``(q,p)`` containing in each column the ``p`` linear regressors to be used for the ``q``
        photometric measurements. Again, note the order of each regressor of each instrument has to match the corresponding order in the ``t_lc`` array.

    :param GP_regressors_rv: (optional, dictionary)
        Same as ``GP_regressors_lc`` but for the radial-velocity data. If a global model wants to be used, then the instrument should be ``rv``, and each of the ``m`` rows should correspond to the ``m`` times.

    :param linear_regressors_rv: (optional, dictionary)
        Same as ``linear_regressors_lc``, but for the radial-velocities.

    :param t_rv: (optional, dictionary)
        Same as ``t_lc``, but for the radial-velocities.

    :param y_rv: (optional, dictionary)
        Same as ``y_lc``, but for the radial-velocities.

    :param yerr_rv: (optional, dictionary)
        Same as ``yerr_lc``, but for the radial-velocities.

    :param out_folder: (optional, string)
        If a path is given, results will be saved to that path as a ``pickle`` file, along with all inputs in the standard juliet format
        (the data, the regressors and the priors; see ``input_folder`` for the options that aren't saved).

        Use one folder for each fit. If the folder already has the results of this same fit, ``fit`` reads them instead of
        running the sampler. If it has the inputs or the results of another one (other data, priors, regressors or options that
        change the model), ``fit`` raises an error that lists what differs, and nothing in the folder is overwritten. The
        sampler, its options and ``starting_point`` are not compared.

        Without an ``out_folder``, ``fit`` saves its results in the current directory. Results of the same fit found there are
        read too; those of another fit are ignored (with a printed message), and renamed to end in ``.old`` when the new
        ones are saved.

        .. versionchanged:: 2.2.11
           In juliet < 2.2.11, ``fit`` returned any results it found in the folder, or in the current directory without an
           ``out_folder``, even if they were of other data or priors. From 2.2.11, it compares them. Results saved by
           juliet < 2.2.11 don't say what they were made with, so they are still read, with a warning if their parameters are not
           the ones of the priors or if no ``out_folder`` was given.

    :param lcfilename:  (optional, string)
        If a path to a lightcurve file is given, ``t_lc``, ``y_lc``, ``yerr_lc`` and ``instruments_lc`` will be read from there. The basic file format is a pure
        ascii file where times are in the first column, relative fluxes in the second, errors in the third and instrument names in the fourth. If more columns are given for
        a given instrument, those will be identified as linear regressors for those instruments.

    :param rvfilename: (optional, string)
        Same as ``lcfilename``, but for the radial-velocities.

    :param GPlceparamfile: (optional, string)
        If a path to a file is given, the columns of that file will be used as GP regressors for the lightcurve fit. The file format is a pure ascii file
        where regressors are given in different columns, and the last column holds the instrument name. The order of this file has to be consistent with
        ``t_lc`` and/or the ``lcfilename`` file. If a global model wants to be used, set the instrument names of all regressors to ``lc``.

    :param GPrveparamfile: (optional, string)
        Same as ``GPlceparamfile`` but for the radial-velocities. If a global model wants to be used, set the instrument names of all regressors to ``rv``.

    :param LMlceparamfile: (optional, string)
        If a path to a file is given, the columns of that file will be used as linear regressors for the lightcurve fit. The file format is a pure ascii file
        where regressors are given in different columns, and the last column holds the instrument name. The order of this file has to be consistent with
        ``t_lc`` and/or the ``lcfilename`` file. Linear models are always defined for each instrument, also if a global model is used.

    :param LMrveparamfile: (optional, string)
        Same as ``LMlceparamfile`` but for the radial-velocities.

    :param lctimedef: (optional, string)
        Time definitions for each of the lightcurve instruments. Default is to assume all instruments (in lcs and rvs) have the same time definitions. If more than one instrument is given, this string
        should have instruments and time-definitions separated by commas, e.g., ``TESS-TDB, LCOGT-UTC``, etc.

    :param rvtimedef: (optional, string)
        Time definitions for each of the radial-velocity instruments. Default is to assume all instruments (in lcs and rvs) have the same time definitions. If more than one instrument is given,
        this string should have instruments and time-definitions separated by commas, e.g., ``FEROS-TDB, HARPS-UTC``, etc.

    :param ld_laws: (optional, string)
        Limb-darkening law to be used for each instrument. Default is ``quadratic`` for all instruments. If more than one instrument is given,
        this string should have instruments and limb-darkening laws separated by commas, e.g., ``TESS-quadratic, LCOGT-linear``.
        The names of the instruments may contain ``-`` (in juliet < 2.2.11, those raised an error), but no name of an instrument
        should contain ``_``, which separates instruments in the names of the parameters.

    :param priorfile: (optional, string)
        If a path to a file is given, it will be assumed this is a prior file. The ``priors`` dictionary will be overwritten by the data in this
        file. The file structure is a plain ascii file, with the name of the parameters in the first column, name of the prior distribution in the
        second column and hyperparameters in the third column.

    :param lc_instrument_supersamp: (optional, array of strings)
        Define for which lightcurve instruments super-sampling will be applied (e.g., in the case of long-cadence integrations). e.g., ``lc_instrument_supersamp = ['TESS','K2']``

    :param lc_n_supersamp: (optional, array of ints)
        Define the number of datapoints to supersample. Order should be consistent with order in ``lc_instrument_supersamp``. e.g., ``lc_n_supersamp = [20,30]``.

    :param lc_exptime_supersamp: (optional, array of floats)
        Define the exposure-time of the observations for the supersampling. Order should be consistent with order in ``lc_instrument_supersamp``. e.g., ``lc_exptime_supersamp = [0.020434,0.020434]``

    :param verbose: (optional, boolean)
        If True, all outputs of the code are printed to terminal. Default is False.

    :param matern_eps: (optional, float)
        Epsilon parameter for the Matern approximation (see celerite documentation).

    :param george_hodlr: (optional, bool)
        Flag to define if you want to use the HODLR solver for george GP's or not (see http://dfm.io/george/current/user/solvers/).

    :param pickle_encoding: (optional, string)
        Define pickle encoding in case fit was done with Python 2.7 and results are read with Python 3.

    :param non_linear_functions: (optional, dict)
        Dictionary whose keys are names of instruments, containing any non-linear functions (``non_linear_functions['TESS']['function']``) and
        regressors (``non_linear_functions['TESS']['regressor']``) that want to be fit. The function receives the regressor and a dictionary with
        the current value of every parameter in the priors. Its output is added to the model, or multiplies it
        if ``non_linear_functions['TESS']['multiplicative']`` is ``True``. Added in 2.2.8.

        .. versionchanged:: 2.2.11
            They act on photometry only: from 2.2.11, ``juliet`` warns if they are given for a radial-velocity instrument.
            In juliet < 2.2.11, these functions were ignored if the light curves were read from a file (``input_folder`` or
            ``lcfilename``). From 2.2.11, they are part of the model.

    :param extra_loglikelihood: (optional, function)
        A log-likelihood to add to juliet's: a function that receives a dictionary with the current value of every parameter
        in the priors (fixed ones included) and returns a float. Parameters that no light-curve or RV model uses are sampled
        too, and reach only this function, so it can bring in data juliet doesn't model. To fit astrometry (e.g., of Gaia),
        give a :class:`juliet.astrometry_likelihood`. If there is more than one, give a function that returns their sum.
        Added in 2.2.8.

        .. versionchanged:: 2.3.0
            The data can be only those of this function: photometry and radial-velocities are optional with it. It can be
            given as it is. Before, it had to be in a dictionary, as ``extra_loglikelihood['loglikelihood']``, which still
            works.

        .. versionchanged:: 2.2.11
            In juliet < 2.2.11, any fit given ``extra_loglikelihood`` raised a ``NameError``. From 2.2.11, its value is
            added to the log-likelihood.

    """

    def data_preparation(self, times, instruments, linear_regressors, non_linear_functions):
        """
        This function generates f useful internal arrays for this class: inames which saves the instrument names, ``global_times``
        which is a "flattened" array of the ``times`` dictionary where all the times for all instruments are stacked, instrument_indexes,
        which is a dictionary that has, for each instrument the indexes of the ``global_times`` corresponding to each instrument, lm_boolean which saves booleans for each
        instrument to indicate if there are linear regressors and lm_arguments which are the linear-regressors for each instrument.
        """
        inames = []
        for i in range(len(times)):
            if instruments[i] not in inames:
                inames.append(instruments[i])
        ninstruments = len(inames)
        instrument_indexes = {}
        for instrument in inames:
            instrument_indexes[instrument] = np.where(
                instruments == instrument)[0]

        # Also generate lm_lc_boolean in case linear regressors were passed:
        lm_boolean = {}
        lm_arguments = {}
        if linear_regressors is not None:
            linear_instruments = linear_regressors.keys()
            for instrument in inames:
                if instrument in linear_instruments:
                    lm_boolean[instrument] = True
                else:
                    lm_boolean[instrument] = False
        else:
            for instrument in inames:
                lm_boolean[instrument] = False

        nlm_boolean = {}
        for instrument in inames:

            if instrument in list( non_linear_functions.keys() ):

                nlm_boolean[instrument] = True

            else:

                nlm_boolean[instrument] = False            

        return inames, instrument_indexes, lm_boolean, nlm_boolean

    def check_linear_regressors(self, linear_regressors, inames, dictype):
        """
        Linear models are defined per instrument. Regressors for all of them, under the key ``lc`` or ``rv`` as for a global GP,
        were silently ignored before 2.2.11, while their ``theta0_lc`` (or ``theta0_rv``) was sampled.
        """
        if (linear_regressors is not None) and (dictype in linear_regressors) and (dictype not in inames):
            raise ValueError("INPUT ERROR: linear_regressors_{0} has the key '{0}', but linear models are defined for each instrument: "
                             "use the names of the instruments ({1}) as keys, and one theta0_[instrument] prior (theta1_[instrument]...) "
                             "for each regressor.".format(dictype, ', '.join(inames)))

    def convert_input_data(self, t, y, yerr):
        """
        This converts the input dictionaries to arrays (this is easier to handle internally within juliet; input dictionaries are just asked because
        it is easier for the user to pass them).
        """
        instruments = list(t.keys())
        all_times = np.array([])
        all_y = np.array([])
        all_yerr = np.array([])
        all_instruments = np.array([])
        for instrument in instruments:
            all_times = np.hstack(( all_times, t[instrument] ))
            all_y = np.hstack(( all_y, y[instrument] ))
            all_yerr = np.hstack(( all_yerr, yerr[instrument] ))
            all_instruments = np.hstack(( all_instruments, np.repeat(instrument, len(t[instrument]) ) ))
        return all_times, all_y, all_yerr, all_instruments

    def convert_to_dictionary(self, t, y, yerr, instrument_indexes):
        """
        Convert data given in arrays to dictionaries for easier user usage
        """
        times = {}
        data = {}
        errors = {}
        for instrument in instrument_indexes.keys():
            times[instrument] = t[instrument_indexes[instrument]]
            data[instrument] = y[instrument_indexes[instrument]]
            errors[instrument] = yerr[instrument_indexes[instrument]]
        return times, data, errors

    def save_regressors(self, fname, GP_arguments):
        """
        This function saves the GP regressors to fname.
        """
        fout = open(fname, 'w')
        for GP_instrument in GP_arguments.keys():
            GP_regressors = GP_arguments[GP_instrument]
            multi_dimensional = False
            if len(GP_regressors.shape) == 2:
                multi_dimensional = True
            if multi_dimensional:
                for i in range(GP_regressors.shape[0]):
                    for j in range(GP_regressors.shape[1]):
                        fout.write('{0:.10f} '.format(GP_regressors[i, j]))
                    fout.write('{0:}\n'.format(GP_instrument))
            else:
                for i in range(GP_regressors.shape[0]):
                    fout.write('{0:.10f} {1:}\n'.format(GP_regressors[i],
                                                        GP_instrument))
        fout.close()

    def save_data(self, fname, t, y, yerr, instruments, lm_boolean,
                  lm_arguments):
        """
        This function saves t,y,yerr,instruments,lm_boolean and lm_arguments data to fname.
        """
        fout = open(fname, 'w')
        lm_counters = {}
        for i in range(len(t)):

            fout.write('{0:.10f} {1:.10f} {2:.10f} {3:}'.format(
                t[i], y[i], yerr[i], instruments[i]))

            if lm_boolean[instruments[i]]:

                if instruments[i] not in lm_counters.keys():

                    lm_counters[instruments[i]] = 0

                for j in range(lm_arguments[instruments[i]].shape[1]):

                    fout.write(' {0:.10f}'.format(lm_arguments[instruments[i]][

                        lm_counters[instruments[i]]][j]))

                lm_counters[instruments[i]] += 1

            fout.write('\n')

        fout.close()

    def save_priorfile(self, fname):
        """
        This function saves a priorfile file out to fname
        """
        fout = open(fname, 'w')
        for pname in self.priors.keys():
            if self.priors[pname]['distribution'].lower() != 'fixed':
                # (An exponential prior has only one hyperparameter, which can be given as a number.)
                value = ','.join(
                    np.atleast_1d(self.priors[pname]['hyperparameters']).astype(str))
                if self.starting_point is not None and pname in self.starting_point:
                    fout.write('{0: <20} {1: <20} {2: <20} {3: <20}\n'.format(
                        pname, self.priors[pname]['distribution'], value,
                        self.starting_point[pname]))
                else:
                    fout.write('{0: <20} {1: <20} {2: <20}\n'.format(
                        pname, self.priors[pname]['distribution'], value))
            else:
                value = str(self.priors[pname]['hyperparameters'])
                fout.write('{0: <20} {1: <20} {2: <20}\n'.format(
                    pname, self.priors[pname]['distribution'], value))
        fout.close()

    def check_global(self, name):
        for pname in self.priors.keys():
            if name in pname.split('_')[1:]:
                return True
        return False

    def append_GP(self, ndata, instrument_indexes, GP_arguments, inames):
        """
            This function appends all the GP regressors into one --- useful for the global models.
        """
        # First check if GP regressors are multi-dimensional --- check this just for the first instrument:
        if len(GP_arguments[inames[0]].shape) == 2:
            nregressors = GP_arguments[inames[0]].shape[1]
            multidimensional = True
            out = np.zeros([ndata, nregressors])
        else:
            multidimensional = False
            out = np.zeros(ndata)
        for instrument in inames:
            if multidimensional:
                out[instrument_indexes[instrument], :] = GP_arguments[
                    instrument]
            else:
                out[instrument_indexes[instrument]] = GP_arguments[instrument]
        return out

    def sort_GP(self, dictype):
        if dictype == 'lc':
            # Sort first times, fluxes, errors and the GP regressor:
            # (GP regressors with one dimension, or with one column.)
            regressors = self.GP_lc_arguments['lc']
            idx_sort = np.argsort(regressors if regressors.ndim == 1 else regressors[:, 0])
            self.t_lc = self.t_lc[idx_sort]
            self.y_lc = self.y_lc[idx_sort]
            self.yerr_lc = self.yerr_lc[idx_sort]

            self.GP_lc_arguments['lc'] = regressors[idx_sort]

            # Now with the sorted indices, iterate through the instrument indexes and change them according to the new
            # ordering:
            for instrument in self.inames_lc:
                new_instrument_indexes = np.zeros(
                    len(self.instrument_indexes_lc[instrument]))
                instrument_indexes = self.instrument_indexes_lc[instrument]
                counter = 0
                for i in instrument_indexes:
                    new_instrument_indexes[counter] = np.where(
                        i == idx_sort)[0][0]
                    counter += 1
                self.instrument_indexes_lc[
                    instrument] = new_instrument_indexes.astype('int')
        elif dictype == 'rv':
            # Sort first times, rvs, errors and the GP regressor:
            # (GP regressors with one dimension, or with one column.)
            regressors = self.GP_rv_arguments['rv']
            idx_sort = np.argsort(regressors if regressors.ndim == 1 else regressors[:, 0])
            self.t_rv = self.t_rv[idx_sort]
            self.y_rv = self.y_rv[idx_sort]
            self.yerr_rv = self.yerr_rv[idx_sort]

            self.GP_rv_arguments['rv'] = regressors[idx_sort]

            # Now with the sorted indices, iterate through the instrument indexes and change them according to the new
            # ordering:
            for instrument in self.inames_rv:
              
                new_instrument_indexes = np.zeros(
                    len(self.instrument_indexes_rv[instrument]))
                
                instrument_indexes = self.instrument_indexes_rv[instrument]
                
                counter = 0
                for i in instrument_indexes:

                    new_instrument_indexes[counter] = np.where(i == idx_sort)[0][0]
                    counter += 1
                    
                self.instrument_indexes_rv[instrument] = new_instrument_indexes.astype('int')

    def _check_period_order(self):
        """Raises an error if the priors give planets whose periods are not in the order of their numbers."""

        # Check that user gave periods in chronological order. If not, raise an exception, tell the user and stop this madness.
        # Note we only check if fixed or normal/truncated normal. In the uniform or log-uniform cases, we trust the user knows
        # what they are doing. We don't touch the Beta case because that would be nuts to put in a prior anyways most of the time.
        cp_pnumber = np.array([])
        cp_period = np.array([])
        for pri in self.priors.keys():
            if pri[0:2] == 'P_':
                if self.priors[pri]['distribution'].lower() in [
                        'normal', 'truncatednormal'
                ]:
                    cp_pnumber = np.append(cp_pnumber,
                                           int(pri.split('_')[-1][1:]))
                    cp_period = np.append(
                        cp_period, self.priors[pri]['hyperparameters'][0])
                elif self.priors[pri]['distribution'].lower() == 'fixed':
                    cp_pnumber = np.append(cp_pnumber,
                                           int(pri.split('_')[-1][1:]))
                    cp_period = np.append(cp_period,
                                          self.priors[pri]['hyperparameters'])
        if len(cp_period) > 1:
            idx = np.argsort(cp_pnumber)
            cP = cp_period[idx[0]]
            cP_idx = cp_pnumber[idx[0]]
            for cidx in idx[1:]:
                P = cp_period[cidx]
                if P > cP:
                    cP = P
                    cP_idx = cp_pnumber[cidx]
                else:
                    print('\n')
                    raise Exception('INPUT ERROR: planetary periods in the priors are not ordered in chronological order. '+\
                                    'Planet p{0:} has a period of {1:} days, while planet p{2:} has a period of {3:} days (P_p{0:}<P_p{2:}).'.format(int(cp_pnumber[cidx]),P,int(cP_idx),cP))

    def generate_datadict(self, dictype):
        """
        This generates the options dictionary for lightcurves, RVs, and everything else you want to fit. Useful for the
        fit, as it separaters options per instrument.

        :param dictype: (string)
            Defines the type of dictionary type. It can either be 'lc' (for the lightcurve dictionary) or 'rv' (for the
            radial-velocity one).
        """

        dictionary = {}

        if dictype == 'lc':

            inames = self.inames_lc
            ninstruments = self.ninstruments_lc
            instrument_supersamp = self.lc_instrument_supersamp
            n_supersamp = self.lc_n_supersamp
            exptime_supersamp = self.lc_exptime_supersamp
            numbering_planets = self.numbering_transiting_planets
            # Check if model is global based on the input prior names. If they include as instrument "rv", set to global model:
            self.global_lc_model = self.check_global('lc')
            global_model = self.global_lc_model
            #if global_model and (self.GP_lc_arguments is not None):
            #    self.GP_lc_arguments['lc'] = self.append_GP(len(self.t_lc), self.instrument_indexes_lc, self.GP_lc_arguments, inames)
            GP_regressors = self.GP_lc_arguments

        elif dictype == 'rv':

            inames = self.inames_rv
            ninstruments = self.ninstruments_rv
            instrument_supersamp = None
            n_supersamp = None
            exptime_supersamp = None
            numbering_planets = self.numbering_rv_planets
            # Check if model is global based on the input prior names. If they include as instrument "lc", set to global model:
            self.global_rv_model = self.check_global('rv')
            global_model = self.global_rv_model
            # If global_model is True, create an additional key in the GP_regressors array that will have all the GP regressors appended:
            #if global_model and (self.GP_rv_arguments is not None):
            #    self.GP_rv_arguments['rv'] = self.append_GP(len(self.t_rv), self.instrument_indexes_rv, self.GP_rv_arguments, inames)
            GP_regressors = self.GP_rv_arguments

        else:
            raise Exception(
                'INPUT ERROR: dictype not understood. Has to be either lc or rv.'
            )

        for i in range(ninstruments):

            instrument = inames[i]
            dictionary[instrument] = {}
            # Save if a given instrument will receive resampling (initialize this as False):
            dictionary[instrument]['resampling'] = False
            # Save if a given instrument has GP fitting ON (initialize this as False):
            dictionary[instrument]['GPDetrend'] = False
            # Save if transit fitting will be done for a given dataset/instrument (this is so users can fit photometry with, e.g., GPs):
            if dictype == 'lc':

                dictionary[instrument]['TransitFit'] = False
                dictionary[instrument]['TransitFitCatwoman'] = False
                dictionary[instrument]['EclipseFit'] = False
                dictionary[instrument]['PhaseCurveFit'] = False
                dictionary[instrument]['CowanAgolPCFit'] = False
                dictionary[instrument]['LambertPCFit'] = False
                dictionary[instrument]['KelpHomoPCFit'] = False
                dictionary[instrument]['KelpInhomoPCFit'] = False
                dictionary[instrument]['KelpThmPCFit'] = False
                dictionary[instrument]['TranEclFit'] = False

        if dictype == 'lc':

            # Extract limb-darkening law and parametrization to be used to explore limb-darkeining. If no limb-darkening law was given by the user, 
            # assume LD law depending on whether the user defined a prior for q1/u1 only for a given instrument (in which that instrument is set to 
            # the linear law) or a prior for q1/u1 and q2/u2, in which case we assume the user wants to use a quadratic law for that instrument. 
            # If user gave one limb-darkening law, assume that law for all instruments that have priors for q1/u1 and q2/u2 (if only q1/u1 is given, 
            # assume linear for those instruments). If LD laws given for every instrument, extract them:

            all_ld_laws = self.ld_laws.split(',')

            if len(all_ld_laws) == 1:

                for i in range(ninstruments):

                    instrument = inames[i]
                    coeff1_given = False
                    parametrization = 'kipping2013'
                    coeff2_given = False

                    for parameter in self.priors.keys():

                        if parameter[0:2] == 'q1' or parameter[0:2] == 'u1' or parameter[0:2] == 'c1':

                            if instrument in parameter.split('_')[1:]:

                                coeff1_given = True
                                
                                # Check which parametrization/law the user is choosing:
                                if parameter[0:2] == 'u1':

                                    parametrization = 'normal'

                                if parameter[0:2] == 'c1':

                                    parametrization = 'normal-nonlinear'

                        if parameter[0:2] == 'q2' or parameter[0:2] == 'u2':

                            if instrument in parameter.split('_')[1:]:

                                coeff2_given = True

                    if coeff1_given and (not coeff2_given):

                        if parametrization == 'normal-nonlinear':

                            dictionary[instrument]['ldlaw'] = 'nonlinear' 
                            dictionary[instrument]['ldparametrization'] = 'normal'

                        else:

                            dictionary[instrument]['ldlaw'] = 'linear'
                            dictionary[instrument]['ldparametrization'] = parametrization

                    elif coeff1_given and coeff2_given:

                        dictionary[instrument]['ldlaw'] = (
                            all_ld_laws[0].split('-')[-1]).split()[0].lower()

                        dictionary[instrument]['ldparametrization'] = parametrization

                    elif (not coeff1_given) and coeff2_given:
                      
                        raise Exception(
                            'INPUT ERROR: it appears q1/u1 for instrument ' +
                            instrument +
                            ' was not defined (but q2/u2 was) in the prior file.')
                        
                    elif (not coeff1_given) and (not coeff2_given):

                        dictionary[instrument]['ldlaw'] = 'none'
                        dictionary[instrument]['ldparametrization'] = 'none'

            else:

                # Extract limb-darkening law from user-input:
                for ld_law in all_ld_laws:

                    # (The law is what follows the last '-': the name of the instrument may have others.)
                    instrument, ld = ld_law.rsplit('-', 1)

                    dictionary[instrument.split()
                               [0]]['ldlaw'] = ld.split()[0].lower()

                # Now extract parametrization for each instrument depending on user priors file/dictionary:
                for i in range(ninstruments):

                    instrument = inames[i]
                    coeff1_given = False
                    parametrization = 'kipping2013'
                    coeff2_given = False

                    for parameter in self.priors.keys():

                        if parameter[0:2] == 'q1' or parameter[0:2] == 'u1' or parameter[0:2] == 'c1':

                            if instrument in parameter.split('_')[1:]:

                                coeff1_given = True 
     
                                # Check which parametrization the user is choosing:
                                if parameter[0:2] == 'u1':

                                    parametrization = 'normal'

                                if parameter[0:2] == 'c1':

                                    parametrization = 'normal-nonlinear'

                        if parameter[0:2] == 'q2' or parameter[0:2] == 'u2':

                            if instrument in parameter.split('_')[1:]:

                                coeff2_given = True 

                    if coeff1_given and (not coeff2_given):

                        if parametrization == 'normal-nonlinear':

                            dictionary[instrument]['ldparametrization'] = 'normal'

                        else:

                            dictionary[instrument]['ldparametrization'] = parametrization

                    elif coeff1_given and coeff2_given:

                        dictionary[instrument]['ldparametrization'] = parametrization

                    elif (not coeff1_given) and coeff2_given:
     
                        raise Exception(
                            'INPUT ERROR: it appears q1/u1 for instrument ' +
                            instrument +
                            ' was not defined (but q2/u2 was) in the prior file.')
     
                    elif (not coeff1_given) and (not coeff2_given):

                        dictionary[instrument]['ldlaw'] = 'none'
                        dictionary[instrument]['ldparametrization'] = 'none'

        # q1 and q2 only exist for some laws (before 2.2.11, this failed at the first evaluation of the model):
        if dictype == 'lc':
            for instrument in inames:
                ldlaw = dictionary[instrument].get('ldlaw')
                if dictionary[instrument]['ldparametrization'] == 'kipping2013' and ldlaw is not None \
                        and ldlaw not in kipping2013_ld_laws:
                    raise ValueError('INPUT ERROR: q1 and q2 are given for instrument ' + instrument + '. ' +
                                     no_kipping2013_message(ldlaw))

        # Extract supersampling parameters if given.
        # For now this only allows inputs from lightcurves; TODO: add supersampling for RVs.
        if instrument_supersamp is not None and dictype == 'lc':
            for i in range(len(instrument_supersamp)):
                if self.verbose:
                    print('\t Resampling detected for instrument ',
                          instrument_supersamp[i])
                dictionary[instrument_supersamp[i]]['resampling'] = True
                dictionary[
                    instrument_supersamp[i]]['nresampling'] = n_supersamp[i]
                dictionary[instrument_supersamp[i]][
                    'exptimeresampling'] = exptime_supersamp[i]

        self._check_period_order()

        # Now, if generating lightcurve dict, check whether for some photometric instruments only photometry, and not a
        # transit, will be fit. This is based on whether the user gave limb-darkening coefficients for a given photometric
        # instrument or not. If given, transit is fit. If not, no transit is fit. At the same time check if user wants to
        # fit TTVs for the desired instrument. For this latter, initialize as false for each instrument and only change to
        # true if the priors are found:
        if dictype == 'lc':
            for i in range(ninstruments):
                dictionary[inames[i]]['TTVs'] = {}
                for pi in numbering_planets:
                    dictionary[inames[i]]['TTVs'][pi] = {}
                    dictionary[inames[i]]['TTVs'][pi]['status'] = False
                    dictionary[inames[i]]['TTVs'][pi]['parametrization'] = 'dt'
                    dictionary[inames[i]]['TTVs'][pi]['transit_number'] = []

                for pri in self.priors.keys():

                    if pri[0:2] == 'q1' or pri[0:2] == 'u1' or pri[0:2] == 'c1':

                        if inames[i] in pri.split('_'):

                            dictionary[inames[i]]['TransitFit'] = True

                            if self.verbose:

                                print('\t Transit fit detected for instrument ',
                                      inames[i])

                    if pri[0:2] == 'p1':

                        # If CW defined on instrument, or, there's a single CW for all instruments:
                        if (inames[i] in pri.split('_')) or (len(pri.split('_')) == 2):

                            dictionary[inames[i]]['TransitFit'] = True
                            dictionary[inames[i]]['TransitFitCatwoman'] = True

                            if self.verbose:
                            
                                print('\t Transit (catwoman) fit detected for instrument ', inames[i])

                    if pri[0:11] == 'phaseoffset':
                        # If phase-offset defined on instrument, or, there's a single one for all instruments:
                        if (inames[i] in pri.split('_')) or (len(pri.split('_')) == 2):

                            dictionary[inames[i]]['PhaseCurveFit'] = True

                            if self.verbose:

                                print('\t Phase curve fit detected for instrument ', inames[i])

                    if pri[0:2] == 'C1':
                        # To check if the given instrument has Cowan & Agol (2008) phase curve fitting
                        if (inames[i] in pri.split('_')) or (len(pri.split('_')) == 2):

                            dictionary[inames[i]]['CowanAgolPCFit'] = True

                            if self.verbose:

                                print('\t Phase curve fit (Cowan & Agol 2008) detected for instrument ', inames[i])

                    if pri[0:9] == 'aglambert':

                        # To check if the given instrument has Lambertian phase curve fitting
                        if (inames[i] in pri.split('_')) or (len(pri.split('_')) == 2):

                            dictionary[inames[i]]['LambertPCFit'] = True

                            if self.verbose:

                                print('\t Phase curve fit (Lambertian) detected for instrument ', inames[i])
                            
                            # If Lambertian phase curve model is detected, then we have to manually turn on occultation model
                            # Because we still need an occultation model, however, since there will not be any fp_p1 parameter
                            # the occultation model will not be turned on automatically. So, manually turning it on

                            dictionary[inames[i]]['EclipseFit'] = True

                    if pri[0:10] == 'singlescat':

                        # To check if the given instrument has Kelp homogeneous phase curve fitting
                        if (inames[i] in pri.split('_')) or (len(pri.split('_')) == 2):

                            dictionary[inames[i]]['KelpHomoPCFit'] = True

                            if self.verbose:

                                print('\t Phase curve fit (kelp homogeneous reflection) detected for instrument ', inames[i])
                            
                            # If Kelp homogeneous reflection phase curve model is detected, then we have to manually turn on occultation model
                            # Because we still need an occultation model, however, since there will not be any fp_p1 parameter
                            # the occultation model will not be turned on automatically. So, manually turning it on

                            dictionary[inames[i]]['EclipseFit'] = True

                    if pri[0:5] == 'cml11':

                        # To check if the given instrument has Kelp thermal emission phase curve fitting
                        if (inames[i] in pri.split('_')) or (len(pri.split('_')) == 2):

                            dictionary[inames[i]]['KelpThmPCFit'] = True

                            if self.verbose:

                                print('\t Phase curve fit (kelp thermal emission) detected for instrument ', inames[i])
                            
                            # If Kelp homogeneous thermal emission phase curve model is detected, then we have to manually turn on occultation model
                            # Because we still need an occultation model, however, since there will not be any fp_p1 parameter
                            # the occultation model will not be turned on automatically. So, manually turning it on

                            dictionary[inames[i]]['EclipseFit'] = True

                    if pri[0:6] == 'agkelp':

                        # To check if the given instrument has kelp inhomogeneous reflection phase curve fitting
                        if (inames[i] in pri.split('_')) or (len(pri.split('_')) == 2):

                            dictionary[inames[i]]['KelpInhomoPCFit'] = True

                            if self.verbose:

                                print('\t Phase curve fit (kelp inhomogeneous reflection) detected for instrument ', inames[i])

                            # If kelp inhomogeneous reflection phase curve model is detected, then we have to manually turn on occultation model
                            # Because we still need an occultation mode, however, since there will not be any fp_p1 parameter
                            # the occultation model will not be turned on automatically. So, manually turning it on

                            dictionary[inames[i]]['EclipseFit'] = True


                    if pri[0:2] == 'fp':

                        # If an eclipse for instrument or there's a single depth for all instruments:
                        if (inames[i] in pri.split('_')) or (len(pri.split('_')) == 2):

                            dictionary[inames[i]]['EclipseFit'] = True

                            if self.verbose:
                                print('\t Eclipse fit detected for instrument ',inames[i])

                    if pri[0:2] == 'dt' or pri[0:2] == 'T_':
                      
                        planet_number, instrument, ntransit = pri.split('_')[1:]

                        if inames[i] == instrument:
                            if pri[0:2] == 'T_':
                                dictionary[inames[i]]['TTVs'][int(
                                    planet_number[1:])]['parametrization'] = 'T'

                            dictionary[inames[i]]['TTVs'][int(
                                planet_number[1:])]['status'] = True
                            dictionary[inames[i]]['TTVs'][int(
                                planet_number[1:])]['transit_number'].append(
                                    int(ntransit))

                if dictionary[inames[i]]['TransitFit'] and dictionary[inames[i]]['EclipseFit']:

                    dictionary[inames[i]]['TranEclFit'] = True
                    dictionary[inames[i]]['TransitFit'] = False
                    dictionary[inames[i]]['EclipseFit'] = False

                    if self.verbose:

                        print('\t Joint Transit and Eclipse fit detected for instrument ',inames[i])

            for pi in numbering_planets:
                for i in range(ninstruments):
                    if dictionary[inames[i]]['TTVs'][pi]['status']:

                        dictionary[
                            inames[i]]['TTVs'][pi]['totalTTVtransits'] = len(
                                dictionary[
                                    inames[i]]['TTVs'][pi]['transit_number'])

        # Now, implement noise models for each of the instrument. First check if model should be global or instrument-by-instrument,
        # based on the input instruments given for the GP regressors.
        if global_model:
            dictionary['global_model'] = {}
            if GP_regressors is not None:
                dictionary['global_model']['GPDetrend'] = True
                dictionary['global_model']['noise_model'] = gaussian_process(
                    self,
                    model_type=dictype,
                    instrument=dictype,
                    matern_eps=self.matern_eps, 
                    george_hodlr=self.george_hodlr)
                if not dictionary['global_model']['noise_model'].isInit:
                    # If not initiated, most likely kernel is a celerite one. Reorder times, values, etc. This is OK --- is expected:
                    if dictype == 'lc':
                        self.sort_GP('lc')
                    elif dictype == 'rv':
                        self.sort_GP('rv')
                    # Try again:
                    dictionary['global_model'][
                        'noise_model'] = gaussian_process(
                            self,
                            model_type=dictype,
                            instrument=dictype,
                            matern_eps=self.matern_eps,
                            george_hodlr=self.george_hodlr)
                    if not dictionary['global_model']['noise_model'].isInit:
                        # Check, blame the user:
                        raise Exception(
                            'INPUT ERROR: GP initialization for object for ' +
                            dictype + ' global kernel failed.')
            else:
                dictionary['global_model']['GPDetrend'] = False
        else:
            for i in range(ninstruments):
                instrument = inames[i]

                if (GP_regressors is not None) and (instrument in GP_regressors.keys()):

                    dictionary[instrument]['GPDetrend'] = True
                    dictionary[instrument]['noise_model'] = gaussian_process(
                        self,
                        model_type=dictype,
                        instrument=instrument,
                        matern_eps=self.matern_eps,
                        george_hodlr=self.george_hodlr)
                    if not dictionary[instrument]['noise_model'].isInit:
                        # (Regressors in any order are fine: gaussian_process orders them for celerite.) Blame the user:
                        raise Exception(
                            'INPUT ERROR: GP regressors for instrument ' +
                            instrument +
                            ' use celerite, which needs a single regressor, with a finite value for each data point. Please, give '
                            'the input in that way --- it will not work otherwise.'
                        )

        # Check which eccentricity parametrization is going to be used for each planet in the juliet numbering scheme.
        # 0 = ecc, omega  1: ecosomega,esinomega  2: sqrt(e)cosomega, sqrt(e)sinomega
        dictionary['ecc_parametrization'] = {}
        if dictype == 'lc':
            dictionary['efficient_bp'] = {}
        for i in numbering_planets:
            if 'ecosomega_p' + str(i) in self.priors.keys():
                dictionary['ecc_parametrization'][i] = 1
                if self.verbose:
                    print(
                        '\t >> ecosomega,esinomega parametrization detected for '
                        + dictype + ' planet p' + str(i))
            elif 'secosomega_p' + str(i) in self.priors.keys():
                dictionary['ecc_parametrization'][i] = 2
                if self.verbose:
                    print(
                        '\t >> sqrt(e)cosomega, sqrt(e)sinomega parametrization detected for '
                        + dictype + ' planet p' + str(i))
            else:
                dictionary['ecc_parametrization'][i] = 0
                if self.verbose:
                    print('\t >> ecc,omega parametrization detected for ' +
                          dictype + ' planet p' + str(i))
            if dictype == 'lc':
                # Check if Espinoza (2018), (b,p) parametrization is on:
                if 'r1_p' + str(i) in self.priors.keys():
                    dictionary['efficient_bp'][i] = True
                    if self.verbose:
                        print('\t >> (b,p) parametrization detected for ' +
                              dictype + ' planet p' + str(i))
                else:
                    dictionary['efficient_bp'][i] = False

        # Check if stellar density is in the prior:
        if dictype == 'lc':
            dictionary['fitrho'] = False
            if 'rho' in self.priors.keys():
                dictionary['fitrho'] = True

        # For RV dictionaries, check if RV trend will be fitted:
        if dictype == 'rv':
            dictionary['fitrvline'] = False
            dictionary['fitrvquad'] = False
            if 'rv_slope' in self.priors.keys():
                if 'rv_quad' in self.priors.keys():
                    dictionary['fitrvquad'] = True
                    if self.verbose:
                        print('\t Fitting quadratic trend to RVs.')
                else:
                    dictionary['fitrvline'] = True
                    if self.verbose:
                        print('\t Fitting linear trend to RVs.')

        # Save dictionary to self:
        if dictype == 'lc':
            self.lc_options = dictionary
        elif dictype == 'rv':
            self.rv_options = dictionary
        else:
            raise Exception(
                'INPUT ERROR: dictype not understood. Has to be either lc or rv.'
            )

    def set_lc_data(self, t_lc, y_lc, yerr_lc, instruments_lc,
                    instrument_indexes_lc, ninstruments_lc, inames_lc,
                    lm_lc_boolean, lm_lc_arguments, nlm_lc_boolean):
        self.t_lc = t_lc.astype('float64')
        self.y_lc = y_lc
        self.yerr_lc = yerr_lc
        self.inames_lc = inames_lc
        self.instruments_lc = instruments_lc
        self.ninstruments_lc = ninstruments_lc
        self.instrument_indexes_lc = instrument_indexes_lc
        self.lm_lc_boolean = lm_lc_boolean
        self.lm_lc_arguments = lm_lc_arguments
        self.nlm_lc_boolean = nlm_lc_boolean
        self.lc_data = True

    def _check_inputs(self):
        """
        Warns about inputs that juliet accepts, but whose results would not be what the user expects. It raises no errors.
        """

        for dictype, inames, times, values, errors, GP_arguments, lm_arguments in [
                ('lc', self.inames_lc, self.t_lc, self.y_lc, self.yerr_lc, self.GP_lc_arguments, self.lm_lc_arguments),
                ('rv', self.inames_rv, self.t_rv, self.y_rv, self.yerr_rv, self.GP_rv_arguments, self.lm_rv_arguments)]:

            if inames is None:
                continue

            indexes = self.instrument_indexes_lc if dictype == 'lc' else self.instrument_indexes_rv
            for instrument in inames:
                for name, array in [('t', times), ('y', values), ('yerr', errors)]:
                    _warn_not_finite('{}_{} for instrument {}'.format(name, dictype, instrument),
                                     array[indexes[instrument]])

            for name, regressors in [('GP', GP_arguments), ('linear', lm_arguments)]:
                for instrument in (regressors or {}):
                    _warn_not_finite('the {} regressors ({}) for {}'.format(name, dictype, instrument),
                                     regressors[instrument])

            for instrument in inames:
                # RVs look for some parameters by their full name (mu_, sigma_w_), so only GPs and linear models fail:
                misread = dictype == 'lc' or instrument in (GP_arguments or {}) or instrument in (lm_arguments or {})
                if '_' in instrument and misread:
                    warnings.warn('The name of instrument {} contains "_", which juliet uses to separate the names of '
                                  'instruments in a parameter (e.g., sigma_w_TESS1_TESS2). Its parameters will not be '
                                  'recognized: for example, a transit would be left out of its model. Use a name without '
                                  '"_".'.format(instrument))

        for instrument in (self.non_linear_functions or {}):
            if instrument in (self.inames_lc or []):
                continue
            if instrument in (self.inames_rv or []):
                warnings.warn('The non-linear function of instrument {} is ignored: non_linear_functions acts on '
                              'photometry only, and {} has radial velocities.'.format(instrument, instrument))
            else:
                warnings.warn('The non-linear function of {} is ignored: there is no photometric instrument with that '
                              'name.'.format(instrument))

    def set_rv_data(self, t_rv, y_rv, yerr_rv, instruments_rv,
                    instrument_indexes_rv, ninstruments_rv, inames_rv,
                    lm_rv_boolean, lm_rv_arguments, nlm_rv_boolean):
        self.t_rv = t_rv.astype('float64')
        self.y_rv = y_rv
        self.yerr_rv = yerr_rv
        self.inames_rv = inames_rv
        self.instruments_rv = instruments_rv
        self.ninstruments_rv = ninstruments_rv
        self.instrument_indexes_rv = instrument_indexes_rv
        self.lm_rv_boolean = lm_rv_boolean
        self.lm_rv_arguments = lm_rv_arguments
        self.nlm_rv_boolean = nlm_rv_boolean
        self.rv_data = True

    def save(self):
        """
        Saves the inputs to the output folder. Files already there are never overwritten: if they hold other inputs, the
        differences are kept in ``folder_differences``, and ``juliet.fit`` raises an error.
        """

        if self.out_folder[-1] != '/':
            self.out_folder = self.out_folder + '/'

        if not os.path.exists(self.out_folder):
            os.makedirs(self.out_folder, exist_ok=True)

        self.folder_differences = {}

        def save_file(name, source, write, fingerprints):
            """
            Copy source, or call write(filename) if there isn't one. If the file exists, compare it instead:
            fingerprints() returns those of the file and of the inputs.
            """
            path = self.out_folder + name
            if os.path.exists(path):
                try:
                    differences = _differences(*fingerprints())
                except Exception:
                    # Not a file that juliet can read, so there is nothing to compare:
                    return
                if differences:
                    self.folder_differences[name] = differences
                return
            # Write to a temporary file first: with MPI, other processes may be reading this folder.
            temporary = '{}.{}.tmp'.format(path, os.getpid())
            if source is not None:
                shutil.copyfile(source, temporary)
            else:
                write(temporary)
            os.replace(temporary, path)

        for kind, name, source, LM_source, t, y, yerr, instruments, indexes, lm_boolean, lm_arguments in [
                ('lc', 'lc.dat', self.lcfilename, self.LMlceparamfile, self.t_lc, self.y_lc, self.yerr_lc,
                 self.instruments_lc, self.instrument_indexes_lc, self.lm_lc_boolean, self.lm_lc_arguments),
                ('rv', 'rvs.dat', self.rvfilename, self.LMrveparamfile, self.t_rv, self.y_rv, self.yerr_rv,
                 self.instruments_rv, self.instrument_indexes_rv, self.lm_rv_boolean, self.lm_rv_arguments)]:

            def fingerprints():
                tf, yf, yerrf, _, indexesf, _, _, _, lmf = read_data(self.out_folder + name)
                if LM_source is not None:
                    # The regressors have their own file.
                    lmf = {}
                # (The regressors given apart from a data file are not in it, so compare only those that are.)
                return ({**_data_fingerprint(kind, tf, yf, yerrf, indexesf), **_regressor_fingerprint('linear', lmf)},
                        {**_data_fingerprint(kind, t, y, yerr, indexes),
                         **_regressor_fingerprint('linear', {key: lm_arguments[key] for key in lmf
                                                            if key in (lm_arguments or {})})})

            if source is not None or t is not None:
                save_file(name, source, lambda path: self.save_data(path, t, y, yerr, instruments, lm_boolean,
                                                                    lm_arguments), fingerprints)

        # Next, the GP regressors, and the linear ones if they were given in a file:
        for name, regressor, source, arguments in [
                ('GP_lc_regressors.dat', 'GP', self.GPlceparamfile, self.GP_lc_arguments),
                ('GP_rv_regressors.dat', 'GP', self.GPrveparamfile, self.GP_rv_arguments),
                ('LM_lc_regressors.dat', 'linear', self.LMlceparamfile, None),
                ('LM_rv_regressors.dat', 'linear', self.LMrveparamfile, None)]:

            def fingerprints():
                given = arguments if source is None else readGPeparams(source)[0]
                return (_regressor_fingerprint(regressor, readGPeparams(self.out_folder + name)[0]),
                        _regressor_fingerprint(regressor, given))

            if source is not None or arguments is not None:
                save_file(name, source, lambda path: self.save_regressors(path, arguments), fingerprints)

        # Finally, the priors:
        if (not os.path.exists(self.out_folder + 'priors.dat')):
            self.prior_fname = self.out_folder + 'priors.dat'
        save_file('priors.dat', None, self.save_priorfile,
                  lambda: (_prior_fingerprint(readpriors(self.out_folder + 'priors.dat')[0]),
                           _prior_fingerprint(self.priors)))

    def fit(self, **kwargs):
        """
        Perhaps the most important function of the juliet data object. This function fits your data using the nested
        sampler of choice. This returns a results object which contains all the posteriors information.
        """
        # Note this return call creates a fit *object* with the current data object. The fit class definition is below.
        return fit(self, **kwargs)

    def __init__(self,priors = None, starting_point = None, input_folder = None, t_lc = None, y_lc = None, yerr_lc = None, \
                 t_rv = None, y_rv = None, yerr_rv = None, GP_regressors_lc = None, linear_regressors_lc = None, \
                 GP_regressors_rv = None, linear_regressors_rv = None,
                 out_folder = None, lcfilename = None, rvfilename = None, GPlceparamfile = None,\
                 GPrveparamfile = None, LMlceparamfile = None, LMrveparamfile = None, lctimedef = 'TDB', rvtimedef = 'UTC',\
                 ld_laws = 'quadratic', priorfile = None, lc_n_supersamp = None, lc_exptime_supersamp = None, \
                 lc_instrument_supersamp = None, mag_to_flux = True, verbose = False, matern_eps = 0.01, george_hodlr = True, \
                 pickle_encoding = None, non_linear_functions = {}, extra_loglikelihood = None):

        # Work on copies of the user's dictionaries and arrays: juliet changes some of them (it converts times to float64,
        # and sorts the data of a global celerite GP).
        def copied(dictionary):
            if not isinstance(dictionary, dict):
                return dictionary
            return {key: np.array(value) if isinstance(value, np.ndarray) else copy.deepcopy(value)
                    for key, value in dictionary.items()}

        priors = copied(priors)
        # Any capitalisation of the distributions is accepted, as in prior files. The code compares them in lower case:
        if isinstance(priors, dict):
            for prior in priors.values():
                prior['distribution'] = prior['distribution'].lower()
        t_lc, y_lc, yerr_lc = copied(t_lc), copied(y_lc), copied(yerr_lc)
        t_rv, y_rv, yerr_rv = copied(t_rv), copied(y_rv), copied(yerr_rv)
        GP_regressors_lc, GP_regressors_rv = copied(GP_regressors_lc), copied(GP_regressors_rv)
        linear_regressors_lc, linear_regressors_rv = copied(linear_regressors_lc), copied(linear_regressors_rv)
        # (Their regressors only, not the functions.)
        if non_linear_functions is not None:
            non_linear_functions = {name: {key: copy.deepcopy(value) if key == 'regressor' else value
                                           for key, value in options.items()}
                                    for name, options in non_linear_functions.items()}

        self.lcfilename = lcfilename
        self.rvfilename = rvfilename
        self.GPlceparamfile = GPlceparamfile
        self.GPrveparamfile = GPrveparamfile
        self.LMlceparamfile = LMlceparamfile
        self.LMrveparamfile = LMrveparamfile
        self.verbose = verbose
        self.pickle_encoding = pickle_encoding
        self.starting_point = starting_point

        # GP options:
        self.matern_eps = matern_eps  # Epsilon parameter for celerite Matern32Term
        self.george_hodlr = george_hodlr # Wheter to use HODLR solver or not (see: http://dfm.io/george/current/user/solvers/)

        # Non-linear function options:
        self.non_linear_functions = non_linear_functions

        # The extra likelihood is a function, which can be given in a dictionary (the only way before 2.3.0):
        if callable(extra_loglikelihood):
            extra_loglikelihood = {'loglikelihood': extra_loglikelihood}
        elif extra_loglikelihood is not None and not (isinstance(extra_loglikelihood, dict) and
                                                      callable(extra_loglikelihood.get('loglikelihood'))):
            raise ValueError('INPUT ERROR: extra_loglikelihood has to be a function that receives a dictionary with the value of each '
                             'parameter and returns a log-likelihood.')
        self.extra_loglikelihood = extra_loglikelihood

        if extra_loglikelihood is None:

            self.extra_loglikelihood_boolean = False

        else:

            self.extra_loglikelihood_boolean = True

        # Initialize data options for lightcurves:
        self.t_lc = None
        self.y_lc = None
        self.yerr_lc = None
        self.instruments_lc = None
        self.ninstruments_lc = None
        self.inames_lc = None
        self.instrument_indexes_lc = None
        self.lm_lc_boolean = None
        self.lm_lc_arguments = None
        self.GP_lc_arguments = None
        self.LM_lc_arguments = None
        self.lctimedef = lctimedef
        self.ld_laws = ld_laws
        self.lc_n_supersamp = lc_n_supersamp
        self.lc_exptime_supersamp = lc_exptime_supersamp
        self.lc_instrument_supersamp = lc_instrument_supersamp
        self.lc_data = False
        self.global_lc_model = False
        self.lc_options = {}

        # Initialize data options for RVs:
        self.t_rv = None
        self.y_rv = None
        self.yerr_rv = None
        self.instruments_rv = None
        self.ninstruments_rv = None
        self.inames_rv = None
        self.instrument_indexes_rv = None
        self.lm_rv_boolean = None
        self.lm_rv_arguments = None
        self.GP_rv_arguments = None
        self.LM_rv_arguments = None
        self.rvtimedef = rvtimedef
        self.rv_data = False
        self.global_rv_model = False
        self.rv_options = {}

        self.out_folder = None
        # The files of out_folder that have other inputs, and what differs. Filled by save():
        self.folder_differences = {}

        if input_folder is not None:
            if input_folder[-1] != '/':
                self.input_folder = input_folder + '/'
            else:
                self.input_folder = input_folder
            if os.path.exists(self.input_folder + 'lc.dat'):
                lcfilename = self.input_folder + 'lc.dat'
            if os.path.exists(self.input_folder + 'rvs.dat'):
                rvfilename = self.input_folder + 'rvs.dat'
            if (not os.path.exists(self.input_folder + 'lc.dat')) and (
                    not os.path.exists(self.input_folder + 'rvs.dat')) and extra_loglikelihood is None:
                raise Exception('INPUT ERROR: No lightcurve data file (lc.dat) or radial-velocity data file (rvs.dat) found in folder '+self.input_folder+\
                                '. \n Create them and try again. For details, check juliet.load? (If it is the folder of a fit of only an '
                                'extra_loglikelihood, e.g., of astrometry, give it again: it is not saved there.)')
            if os.path.exists(self.input_folder + 'GP_lc_regressors.dat'):
                GPlceparamfile = self.input_folder + 'GP_lc_regressors.dat'
            if os.path.exists(self.input_folder + 'GP_rv_regressors.dat'):
                GPrveparamfile = self.input_folder + 'GP_rv_regressors.dat'
            if os.path.exists(self.input_folder + 'LM_lc_regressors.dat'):
                LMlceparamfile = self.input_folder + 'LM_lc_regressors.dat'
            if os.path.exists(self.input_folder + 'LM_rv_regressors.dat'):
                LMrveparamfile = self.input_folder + 'LM_rv_regressors.dat'
            if os.path.exists(self.input_folder + 'priors.dat'):
                priors = self.input_folder + 'priors.dat'
            else:
                raise Exception('INPUT ERROR: Prior file (priors.dat) not found in folder '+self.input_folder+'.'+\
                                'Create it and try again. For details, check juliet.load?')
            # If there is an input folder and no out_folder, then simply set the out_folder as the input_folder
            # for ease in the later functions (more for replotting purposes)
            # So, one can simply do this to obtain the posteriors:
            # > dataset = juliet.load(input_folder=folder) # to reload the priors, data, etc.
            # > results = dataset.fit() # to obtain the results already found in the input_folder
            # > posteriors = results.posteriors
            if out_folder is None:
                self.out_folder = self.input_folder
        else:
            self.input_folder = None

        if type(priors) == str:

           self.prior_fname = priors
           priors, n_transit, n_rv, numbering_transit, numbering_rv, n_params, file_starting_point = readpriors(priors)
           # Save information stored in the prior: the dictionary, number of transiting planets,
           # number of RV planets, numbering of transiting and rv planets (e.g., if p1 and p3 transit
           # and all of them are RV planets, numbering_transit = [1,3] and numbering_rv = [1,2,3]).
           # Save also number of *free* parameters (FIXED don't count here).
           self.priors = priors
           self.n_transiting_planets = n_transit
           self.n_rv_planets = n_rv
           self.numbering_transiting_planets = numbering_transit
           self.numbering_rv_planets = numbering_rv
           self.nparams = n_params
           # The starting points given by the user are used over the ones in the prior file (before 2.2.11, they were
           # ignored):
           if starting_point is None:
               self.starting_point = file_starting_point
           elif file_starting_point is not None:
               self.starting_point = {**file_starting_point, **starting_point}
            
        elif type(priors) == dict:
            # Dictionary was passed, so save it.
            self.priors = priors
            # Extract same info as above if-statement but using only the dictionary:
            n_transit, n_rv, numbering_transit, numbering_rv, n_params = readpriors(
                priors)
            # Save information:
            self.n_transiting_planets = n_transit
            self.n_rv_planets = n_rv
            self.numbering_transiting_planets = numbering_transit
            self.numbering_rv_planets = numbering_rv
            self.nparams = n_params
            self.prior_fname = None
        else:
            raise Exception(
                'INPUT ERROR: Prior file is not a string or a dictionary (and it has to). Do juliet.load? for details.'
            )

        # Define cases in which data is given through files:
        if (t_lc is None):
            if lcfilename is not None:
                t_lc,y_lc,yerr_lc,instruments_lc,instrument_indexes_lc,ninstruments_lc,inames_lc,lm_lc_boolean,lm_lc_arguments = \
                read_data(lcfilename)

                # Check if, for each instrument, linear regressors where given through arrays too:
                if linear_regressors_lc is not None:

                    for k in inames_lc:

                        if (k in linear_regressors_lc) and (lm_lc_boolean[k]):

                            # Raise exception if user gave both linear regressors both via arrays _and_ filename:
                            raise Exception(
                                'INPUT ERROR: linear regressors given both in '+lcfilename+' and via the linear_regressors_lc. Erase one; juliet cannot pick one over the other.'
                            )    

                        elif k in linear_regressors_lc:

                            lm_lc_boolean[k] = True 
                            lm_lc_arguments[k] = linear_regressors_lc[k]

                # Non-linear functions can't be in the file, but they can be given with it:
                nlm_lc_boolean = {} 
                for k in inames_lc:

                    nlm_lc_boolean[k] = non_linear_functions is not None and k in non_linear_functions

                # Save data to object:

                self.set_lc_data(t_lc, y_lc, yerr_lc, instruments_lc,
                                 instrument_indexes_lc, ninstruments_lc,
                                 inames_lc, lm_lc_boolean, lm_lc_arguments, nlm_lc_boolean)

        if (t_rv is None):
            if rvfilename is not None:
                t_rv,y_rv,yerr_rv,instruments_rv,instrument_indexes_rv,ninstruments_rv,inames_rv,lm_rv_boolean,lm_rv_arguments = \
                read_data(rvfilename)

                # Check if, for each instrument, linear regressors where given through arrays too:
                if linear_regressors_rv is not None:

                    for k in inames_rv:

                        if (k in linear_regressors_rv) and (lm_rv_boolean[k]):

                            # Raise exception if user gave both linear regressors both via arrays _and_ filename:
                            raise Exception(
                                'INPUT ERROR: linear regressors given both in '+rvfilename+' and via the linear_regressors_rv. Erase one; juliet cannot pick one over the other.'
                            )

                        elif k in linear_regressors_rv:

                            lm_rv_boolean[k] = True
                            lm_rv_arguments[k] = linear_regressors_rv[k]

                # Set null boolean for now for non-linear in data:
                nlm_rv_boolean = {} 
                for k in inames_rv:

                    nlm_rv_boolean[k] = False

                # Save data to object:
                self.set_rv_data(t_rv, y_rv, yerr_rv, instruments_rv,
                                 instrument_indexes_rv, ninstruments_rv,
                                 inames_rv, lm_rv_boolean, lm_rv_arguments, nlm_rv_boolean)

        if (t_lc is None and t_rv is None):
            # (An extra likelihood has its own data.)
            if (lcfilename is None) and (rvfilename is None) and extra_loglikelihood is None:
                raise Exception('INPUT ERROR: No complete dataset (photometric or radial-velocity) given.\n'+\
                      ' Make sure to feed times (t_lc and/or t_rv), values (y_lc and/or y_rv), \n'+\
                      ' errors (yerr_lc and/or yerr_rv).')

        # Read GP regressors if given through files or arrays. The former takes priority. First lightcurve:
        if GPlceparamfile is not None:
            self.GP_lc_arguments, self.global_lc_model = readGPeparams(
                GPlceparamfile)
        elif GP_regressors_lc is not None:
            self.GP_lc_arguments = GP_regressors_lc
            instruments = set(list(self.GP_lc_arguments.keys()))

        # Same thing for RVs:
        if GPrveparamfile is not None:
            self.GP_rv_arguments, self.global_rv_model = readGPeparams(
                GPrveparamfile)
        elif GP_regressors_rv is not None:
            self.GP_rv_arguments = GP_regressors_rv
            instruments = set(list(self.GP_rv_arguments.keys()))

        # Same thing for linear regressors in case they were given in a separate file:
        if LMlceparamfile is not None:
            LM_lc_arguments, dummy_var = readGPeparams(LMlceparamfile)
            for lmi in list(LM_lc_arguments.keys()):
                lm_lc_boolean[lmi] = True
                lm_lc_arguments[lmi] = LM_lc_arguments[lmi]

        # Same thing for RVs:
        if LMrveparamfile is not None:
            LM_rv_arguments, dummy_var = readGPeparams(LMrveparamfile)
            for lmi in list(LM_rv_arguments.keys()):
                lm_rv_boolean[lmi] = True
                lm_rv_arguments[lmi] = LM_rv_arguments[lmi]

        # If data given through direct arrays (i.e., not data files), generate some useful internal lightcurve arrays: inames_lc, which have the different lightcurve instrument names,
        # instrument_indexes_lc (dictionary that holds, for each instrument, the indexes that have the time/lightcurve data for that particular instrument), lm_lc_boolean (dictionary of
        # booleans; True for an instrument if it has linear regressors), lm_lc_arguments (dictionary containing the linear regressors for each instrument), etc.:
        if (lcfilename is None) and (t_lc is not None):
            # First check user gave all data:
            input_error_catcher(t_lc, y_lc, yerr_lc, 'lightcurve')
            # Convert times to float64 (batman really hates non-float64 inputs):
            for instrument in t_lc.keys():
                t_lc[instrument] = t_lc[instrument].astype('float64')
            # Create global arrays:
            tglobal_lc, yglobal_lc, yglobalerr_lc, instruments_lc = self.convert_input_data(
                t_lc, y_lc, yerr_lc)
            # Save data in a format useful for global modelling:
            inames_lc, instrument_indexes_lc, lm_lc_boolean, nlm_lc_boolean = self.data_preparation(
                tglobal_lc, instruments_lc, linear_regressors_lc, non_linear_functions)
            self.check_linear_regressors(linear_regressors_lc, inames_lc, 'lc')
            lm_lc_arguments = linear_regressors_lc
            ninstruments_lc = len(inames_lc)

            # Save data to object:
            self.set_lc_data(tglobal_lc, yglobal_lc, yglobalerr_lc,
                             instruments_lc, instrument_indexes_lc,
                             ninstruments_lc, inames_lc, lm_lc_boolean,
                             lm_lc_arguments, nlm_lc_boolean)

            # Save input dictionaries:
            self.times_lc = t_lc
            self.data_lc = y_lc
            self.errors_lc = yerr_lc
        elif t_lc is not None:
            # In this case, convert data in array-form to dictionaries, save them so user can easily use them:
            times_lc, data_lc, errors_lc = self.convert_to_dictionary(
                t_lc, y_lc, yerr_lc, instrument_indexes_lc)
            self.times_lc = times_lc
            self.data_lc = data_lc
            self.errors_lc = errors_lc

        # Same for radial-velocity data:
        if (rvfilename is None) and (t_rv is not None):
            input_error_catcher(t_rv, y_rv, yerr_rv, 'radial-velocity')
            tglobal_rv, yglobal_rv, yglobalerr_rv, instruments_rv = self.convert_input_data(
                t_rv, y_rv, yerr_rv)
            inames_rv, instrument_indexes_rv, lm_rv_boolean, nlm_rv_boolean = self.data_preparation(
                tglobal_rv, instruments_rv, linear_regressors_rv, non_linear_functions)
            self.check_linear_regressors(linear_regressors_rv, inames_rv, 'rv')
            lm_rv_arguments = linear_regressors_rv
            ninstruments_rv = len(inames_rv)

            # Save data to object:

            self.set_rv_data(tglobal_rv, yglobal_rv, yglobalerr_rv,
                             instruments_rv, instrument_indexes_rv,
                             ninstruments_rv, inames_rv, lm_rv_boolean,
                             lm_rv_arguments, nlm_rv_boolean)

            # Save input dictionaries:
            self.times_rv = t_rv
            self.data_rv = y_rv
            self.errors_rv = yerr_rv
        elif t_rv is not None:
            # In this case, convert data in array-form to dictionaries, save them so user can easily use them:
            times_rv, data_rv, errors_rv = self.convert_to_dictionary(
                t_rv, y_rv, yerr_rv, instrument_indexes_rv)
            self.times_rv = times_rv
            self.data_rv = data_rv
            self.errors_rv = errors_rv

        # Check that astrometry can be fit with these priors and data (before writing anything):
        if self.extra_loglikelihood_boolean and isinstance(self.extra_loglikelihood['loglikelihood'], astrometry_likelihood):
            self.extra_loglikelihood['loglikelihood']._check_inputs(self)
        elif not self.extra_loglikelihood_boolean and self.priors is not None:
            nodes = [name for name in self.priors if name.startswith('Omega_p') and name[7:].isdigit()]
            if nodes:
                # (The names of the parameters are case sensitive.)
                warnings.warn('{0} is in the priors, but there is no astrometry: {0} is the position angle of the ascending node of the '
                              'orbit, which only astrometry measures, so here it changes nothing. The argument of periastron is '
                              'omega{1}, in lowercase.'.format(nodes[0], nodes[0][5:]))

        # If out_folder does not exist, create it, and save data to it:
        if out_folder is not None:
            self.out_folder = out_folder
            self.save()

        # Warn about inputs that juliet is known to misread or ignore:
        self._check_inputs()

        # Finally, generate datadicts, that will save information about the fits, including gaussian_process objects for each instrument that requires it
        # (including the case of global models):
        if t_lc is not None:
            self.generate_datadict('lc')
        if t_rv is not None:
            self.generate_datadict('rv')
        if t_lc is None and t_rv is None:
            self._check_period_order()


mcmc_samplers = ['emcee', 'zeus']

class fit(object):
    """
    Given a juliet data object, this class performs a fit to the data and returns a results object to explore the
    results. Example usage:

               >>> results = juliet.fit(data)

    :param data: (juliet object)
        An object containing all the information regarding the data to be fitted, including options of the fit.
        Generated via juliet.load().

    On top of ``data``, a series of extra keywords can be included:

    :param sampler: (optional, string)
        String defining the sampler to be used on the fit. Current possible options include ``multinest`` to use `PyMultiNest <https://github.com/JohannesBuchner/PyMultiNest>`_ (via importance nested sampling),
        ``dynesty`` to use `Dynesty <https://github.com/joshspeagle/dynesty>`_'s importance nested sampling, ``dynamic_dynesty`` to use Dynesty's dynamic nested sampling algorithm, ``ultranest`` to use
        `Ultranest <https://github.com/JohannesBuchner/UltraNest/>`_, ``slicesampler_ultranest`` to use Ultranest's slice sampler, ``emcee`` to use `emcee <https://github.com/dfm/emcee>`_ and ``zeus`` to use `zeus <https://github.com/minaskar/zeus>`_. Default is
        ``multinest`` if PyMultiNest is installed; ``dynesty`` if not.

    :param n_live_points: (optional, int)
        Number of live-points to use on the nested sampling samplers. Default is 500. With few live-points, nested
        sampling can miss the mode that holds most of the evidence, without any warning. If the posterior may have
        several modes (e.g., radial-velocities with planets of unknown period, or transits with a low signal-to-noise),
        use more live-points (e.g., 2000), and run the fit twice (each in its own ``out_folder``): the
        log-evidences and the posteriors should agree within their errors. The posteriors of a second sampler should agree
        too, but its log-evidences can differ by more than their errors, so only compare log-evidences from the same sampler.

    :param nwalkers: (optional if using emcee, int)
        Number of walkers to use by emcee. Default is 100.

    :param nsteps: (optional if using MCMC, int)
        Number of steps/jumps to perform on the MCMC run. Default is 300.

    :param nburnin: (optional if using MCMC, int)
        Number of burnin steps/jumps when performing the MCMC run. Default is 500.

    :param emcee_factor: (optional, for emcee only, float)
        Factor multiplying the standard-gaussian ball around which the initial position is perturbed for each walker. Default is 1e-4.

    :param ecclim: (optional, float)
        Upper limit on the maximum eccentricity to sample. Default is ``1``. For transits and eclipses, samples whose orbits
        ``batman`` cannot compute (some of the ones with eccentricities above 0.97 or so) are rejected too.

    :param pl: (optional, float)
        If the ``(r1,r2)`` parametrization for ``(b,p)`` is used, this defines the lower limit of the planet-to-star radius ratio to be sampled.
        Default is ``0``.

    :param pu: (optional, float)
        Same as ``pl``, but for the upper limit. Default is ``1``.

    :param ta: (optional, float)
        Time to be substracted to the input times in order to generate the linear and/or quadratic trend to be added to the model.
        Default is 2458460.

    :param nthreads: (optinal, int)
        Define the number of threads to use within dynesty or emcee. Default is to use just 1. Note this will not impact PyMultiNest or UltraNest runs --- these can be parallelized via MPI only.

    :param light_travel_delay: (optinal, bool)
        Boolean indicating if light travel time delay wants to be included on eclipse time calculations. If ``True``, the time of
        secondary eclipse is computed from the orbit and the light travel time, so a prior on ``t_secondary_pN`` has no effect (from
        2.2.11, ``juliet.fit`` warns about it).

    :param stellar_radius: (optional, float)
        Stellar radius in units of solar-radii to use for the light travel time corrections.

    :param kelp_refl_interpolation_knots: (optional, int)
        Number of knots in case interpolation is to be performed along phases for kelp reflection phase curves. Default is None.

    :param kelp_thm_interpolation_knots: (optional, int)
        Same as ``kelp_refl_interpolation_knots``, but for the kelp thermal phase curves. Default is None.

    :param stellar_teff: (optional, float)
        Effective temperature of the star (in K). Needed for the kelp thermal phase curves.

    :param kelp_filt_wav: (optional, dict)
        Dictionary whose keys are instrument names, with an array of wavelengths (in meters) at which the transmittance of the bandpass of each
        instrument is given. Needed for the kelp thermal phase curves.

    :param kelp_filt_trans: (optional, dict)
        Same as ``kelp_filt_wav``, but with the transmittances at those wavelengths.

    :param kelp_ntheta: (optional, int)
        Number of grid points in latitude for the kelp thermal phase curves. Default is 5.

    :param kelp_nphi: (optional, int)
        Number of grid points in longitude for the kelp thermal phase curves. Default is 75.

    :param dynesty_save_states: (optional, boolean)
        If ``True``, the state of the ``dynesty`` sampler is saved to ``out_folder`` during the fit, every ``checkpoint_every`` seconds (an extra
        keyword that is passed to ``dynesty``, 60 by default). Default is ``False``. Added in 2.2.9.

    :param dynesty_resume: (optional, boolean)
        If ``True``, start from the state saved in ``out_folder`` by a fit with ``dynesty_save_states = True``. Default is ``False``. Added in 2.2.9.
        Before 2.2.11, ``dynamic_dynesty`` also needed ``resume = True``; without it, it started again from the beginning.

    In addition, any number of extra optional keywords can be given to the call, which will be directly ingested into the sampler of choice. For a full list of optional keywords for...

    - ...PyMultiNest, check the docstring of ``PyMultiNest``'s ``run`` `function <https://github.com/JohannesBuchner/PyMultiNest/blob/master/pymultinest/run.py>`_.

    - ...any of the nested sampling algorithms in ``dynesty``, see the docstring on the ``run_nested`` `function <https://dynesty.readthedocs.io/en/latest/api.html#dynesty.dynamicsampler.DynamicSampler.run_nested>`_.

    - ...the non-dynamic nested sampling algorithm implemented in ``dynesty``, see the docstring on ``dynesty.dynesty.NestedSampler`` in `dynesty's documentation <https://dynesty.readthedocs.io/en/latest/api.html>`_.

    - ...the dynamic nested sampling in ``dynesty`` check the docstring for ``dynesty.dynesty.DynamicNestedSampler`` in `dynesty's documentation <https://dynesty.readthedocs.io/en/latest/api.html>`_.

    - ...the ``ultranest`` sampler, see the docstring for `ultranest.integrationr.ReactiveNestedSampler` in `ultranest's documentation <https://johannesbuchner.github.io/UltraNest/ultranest.html#ultranest.integrator.ReactiveNestedSampler>`_

    .. versionchanged:: 2.2.11
       In juliet 2.2.3 to 2.2.10, the keywords for ``dynesty``'s ``NestedSampler`` (``bound``, ``sample``, ``walks``,
       ``slices``, ``rstate``...) were dropped without a warning, so static ``dynesty`` fits always used
       ``bound='multi'`` and ``sample='rwalk'`` and could not be seeded, and the keywords for ``run_nested`` were dropped
       in 2.2.3 to 2.2.5. The ``dynesty_*`` arguments below worked only together with ``use_dynesty=True``. From
       2.2.11, the keywords reach ``dynesty``, a keyword that no ``dynesty`` function accepts raises a warning, the
       ``dynesty_*`` arguments also work with ``sampler='dynesty'``, and a fit given ``rstate`` (a
       ``numpy.random.Generator``) draws its equal-weight posterior samples from it, so that it can be repeated
       exactly (issue #138).

    Finally, since ``juliet`` version 2.0.26, the following keywords have been deprecated, and are recommended to be removed from code using ``juliet`` as they
    will be removed sometime in the future:

    :param use_dynesty: (optional, boolean)
        If ``True``, use dynesty instead of `MultiNest` for posterior sampling and evidence evaluation. Default is
        ``False``, unless `MultiNest` via ``pymultinest`` is not working on the system.

    :param dynamic: (optional, boolean)
        If ``True``, use dynamic Nested Sampling with dynesty. Default is ``False``.

    :param dynesty_bound: (optional, string)
        Define the dynesty bound method to use (currently either ``single`` or ``multi``, to use either single ellipsoids or multiple
        ellipsoids). Default is ``multi`` (for details, see the `dynesty API <https://dynesty.readthedocs.io/en/latest/api.html>`_).

    :param dynesty_sample: (optional, string)
        Define the sampling method for dynesty to use. Default is ``rwalk``. Accorfing to the `dynesty API <https://dynesty.readthedocs.io/en/latest/api.html>`_,
        this should be changed depending on the number of parameters being fitted. If smaller than about 20, ``rwalk`` is optimal. For larger dimensions,
        ``slice`` or ``rslice`` should be used.

    :param dynesty_nthreads: (optional, int)
        Define the number of threads to use within dynesty. Default is to use just 1.

    :param dynesty_n_effective: (optional, int)
        Minimum number of effective posterior samples when using ``dynesty``. If the estimated “effective sample size” exceeds this number, sampling will terminate. Default is ``None``.

    :param dynesty_use_stop: (optional, boolean)
        Whether to evaluate the ``dynesty`` stopping function after each batch. Disabling this can improve performance if other stopping criteria such as maxcall are already specified.
        Default is ``True``.

    :param dynesty_use_pool: (optional, dict)
        A dictionary containing flags indicating where a pool in ``dynesty`` should be used to execute operations in parallel. These govern whether ``prior_transform`` is executed in parallel during
        initialization (``'prior_transform'``), loglikelihood is executed in parallel during initialization (``'loglikelihood'``), live points are proposed in parallel during a run
        (``'propose_point'``), and bounding distributions are updated in parallel during a run (``'update_bound'``). Default is True for all options.

    """

    def set_prior_transform(self):
        for pname in self.model_parameters:
            dist_name = self.data.priors[pname]['distribution'].lower()
            if dist_name != 'fixed':
                if dist_name == 'uniform':
                    self.transform_prior[pname] = transform_uniform
                if dist_name == 'normal':
                    self.transform_prior[pname] = transform_normal
                if dist_name == 'truncatednormal':
                    self.transform_prior[pname] = transform_truncated_normal

                if self.data.priors[pname][
                        'distribution'] == 'jeffreys' or self.data.priors[
                            pname]['distribution'] == 'loguniform':

                    self.transform_prior[pname] = transform_loguniform
                if dist_name == 'beta':
                    self.transform_prior[pname] = transform_beta
                if dist_name == 'exponential':
                    self.transform_prior[pname] = transform_exponential
                if dist_name == 'modjeffreys':
                    self.transform_prior[pname] = transform_modifiedjeffreys

    def set_logpriors(self):
        for pname in self.model_parameters:
            dist_name = self.data.priors[pname]['distribution'].lower()
            if dist_name != 'fixed':
                if dist_name == 'uniform':
                    self.evaluate_logprior[pname] = evaluate_uniform
                if dist_name == 'normal':
                    self.evaluate_logprior[pname] = evaluate_normal
                if dist_name == 'truncatednormal':
                    self.evaluate_logprior[pname] = evaluate_truncated_normal

                if self.data.priors[pname][
                        'distribution'] == 'jeffreys' or self.data.priors[
                            pname]['distribution'] == 'loguniform':

                    self.evaluate_logprior[pname] = evaluate_loguniform
                if dist_name == 'beta':
                    self.evaluate_logprior[pname] = evaluate_beta
                if dist_name == 'exponential':
                    self.evaluate_logprior[pname] = evaluate_exponential
                if dist_name == 'modjeffreys':
                    self.evaluate_logprior[pname] = evaluate_modifiedjeffreys

    # Prior transform for nested samplers:
    def prior_transform(self, cube, ndim=None, nparams=None):
        pcounter = 0
        for pname in self.model_parameters:
            if self.data.priors[pname]['distribution'].lower() != 'fixed':
                cube[pcounter] = self.transform_prior[pname](cube[pcounter], \
                                 self.data.priors[pname]['hyperparameters'])
                pcounter += 1

    # Prior transform for nested samplers (this one spits the transformed priors from the unit cube):
    def prior_transform_r(self, cube):
        pcounter = 0
        transformed_priors = np.copy(self.transformed_priors)
        for pname in self.model_parameters:
            if self.data.priors[pname]['distribution'].lower() != 'fixed':
                transformed_priors[pcounter] = self.transform_prior[pname](cube[pcounter], \
                                               self.data.priors[pname]['hyperparameters'])
                pcounter += 1
        return transformed_priors

    # Log-prior for MCMCs (returns evaluated prior):
    def logprior(self, theta):
        pcounter = 0
        total_logprior = 0.
        for pname in self.model_parameters:
            if self.data.priors[pname]['distribution'].lower() != 'fixed':
                total_logprior += self.evaluate_logprior[pname](theta[pcounter], \
                                  self.data.priors[pname]['hyperparameters'])
                pcounter += 1
        return total_logprior

    def loglike(self, cube, ndim=None, nparams=None):
        # Evaluate the joint log-likelihood. For this, first extract all inputs:
        pcounter = 0
        for pname in self.model_parameters:
            if self.data.priors[pname]['distribution'].lower() != 'fixed':
                self.current_values[pname] = cube[pcounter]
                pcounter += 1
        # Initialize log-likelihood:
        log_likelihood = 0.0

        # Planets fitted with their transit times (T_p1_instrument_n) have no priors for P and t0. The RVs, and the instruments
        # without transit times of the planet, need them too, so give them the ones those transit times imply:
        values = self.current_values
        if self.data.t_lc is not None and self.lc.Tflag:
            values = self.lc._add_ephemerides(values)

        # Evaluate photometric model first:
        if self.data.t_lc is not None:
            try:
                self.lc.generate(values)
            except RuntimeError as error:
                if BATMAN_KEPLER_ERROR not in str(error):
                    raise
                # Reject the sample, like the ones with eccentricities above ecclim:
                self.lc.kepler_failures += 1
                self.lc.modelOK = False
            if self.lc.modelOK:
                log_likelihood += self.lc.get_log_likelihood(values)
            else:
                return -1e101
        # Now RV model:
        if self.data.t_rv is not None:
            self.rv.generate(values)
            if self.rv.modelOK:
                log_likelihood += self.rv.get_log_likelihood(values)
            else:
                return -1e101

        # Evaluate any extra likelihoods:
        if self.extra_loglikelihood_boolean:

            log_likelihood += self.extra_loglikelihood['loglikelihood'](self.current_values)

        # This is an extra check if the log-likelihood is non-nan
        # (I found that fitting kelp inhomogeneous light curve often produces Nan likelihoods, 
        # so this if statement will prevent that)
        if np.isnan(log_likelihood):
            log_likelihood = -1e101

        # Return total log-likelihood:
        return log_likelihood

    # Log-probability for MCMC samplers:
    def logprob(self, theta):
        lp = self.logprior(theta) + self.loglike(theta)
        if np.isnan(lp):
            return -np.inf
        else:
            return lp

    def fingerprint(self):
        """
        Identifies what a fit depends on: the priors, the data, the regressors and the options that change the model. The
        sampler's options (e.g., ``n_live_points``) are not included.
        """
        data = self.data
        inputs = _prior_fingerprint(data.priors)
        functions = {}
        for kind, t, y, yerr, indexes, lm_arguments, GP_arguments, options in [
                ('lc', data.t_lc, data.y_lc, data.yerr_lc, data.instrument_indexes_lc, data.lm_lc_arguments,
                 data.GP_lc_arguments, data.lc_options),
                ('rv', data.t_rv, data.y_rv, data.yerr_rv, data.instrument_indexes_rv, data.lm_rv_arguments,
                 data.GP_rv_arguments, data.rv_options)]:
            if t is None:
                continue
            inputs.update(_data_fingerprint(kind, t, y, yerr, indexes))
            inputs.update(_regressor_fingerprint(kind + ' linear', lm_arguments))
            inputs.update(_regressor_fingerprint(kind + ' GP', GP_arguments))
            if GP_arguments:
                inputs['matern_eps'] = _describe(data.matern_eps)
                inputs['george_hodlr'] = _describe(data.george_hodlr)
            if kind == 'lc':
                for instrument in indexes:
                    if options[instrument]['TransitFit']:
                        inputs['limb-darkening law of ' + instrument] = _describe(options[instrument]['ldlaw'])
                    if options[instrument]['resampling']:
                        inputs['supersampling of ' + instrument] = '{} points in {} days'.format(
                            options[instrument]['nresampling'], options[instrument]['exptimeresampling'])
                    if instrument in (data.non_linear_functions or {}):
                        nonlinear = data.non_linear_functions[instrument]
                        inputs['non-linear function of ' + instrument] = 'given'
                        inputs['non-linear regressors of ' + instrument] = _describe(nonlinear.get('regressor'))
                        functions['non-linear function of ' + instrument] = _function_source(nonlinear.get('function'))
                if True in options['efficient_bp'].values():
                    inputs['pl'], inputs['pu'] = _describe(self.pl), _describe(self.pu)
            elif options['fitrvline'] or options['fitrvquad']:
                inputs['ta'] = _describe(self.ta)
        if self.extra_loglikelihood_boolean:
            inputs['extra_loglikelihood'] = 'given'
            functions['extra_loglikelihood'] = _function_source(self.extra_loglikelihood['loglikelihood'])
        if self.astrometry is not None:
            inputs.update({name: _describe(value) for name, value in self.astrometry._describe_inputs().items()})
        for option in ['ecclim', 'light_travel_delay', 'stellar_radius', 'stellar_teff', 'kelp_refl_interpolation_knots',
                       'kelp_thm_interpolation_knots', 'kelp_filt_wav', 'kelp_filt_trans', 'kelp_ntheta', 'kelp_nphi']:
            if option == 'stellar_radius' and not self.light_travel_delay:
                # It has no effect.
                continue
            inputs[option] = _describe(getattr(self, option))
        return {'version': FINGERPRINT_VERSION, 'inputs': inputs, 'functions': functions}

    def read_results(self, results_file):
        with open(results_file, 'rb') as fin:
            if self.data.pickle_encoding is None:
                return pickle.load(fin)
            return pickle.load(fin, encoding=self.data.pickle_encoding)

    def _add_ephemerides_to_samples(self, samples):
        """
        Write in the posterior samples the ``P`` and ``t0`` of the planets whose transit times are the parameters
        (``T_p1_instrument_n``), computed as in the likelihood: from all the transit times, also those that are fixed.
        """
        if self.data.t_lc is None or not self.lc.Tflag:
            return
        ones = np.ones(len(samples['unnamed']))
        values = {name: samples[name] if name in samples else self.data.priors[name]['hyperparameters'] * ones
                  for name in self.model_parameters if name.startswith('T_')}
        for i in self.lc.numbering:
            if self.lc.Tparametrization[i]:
                samples['t0_p' + str(i)], samples['P_p' + str(i)] = self.lc._ephemeris_from_transit_times(i, values)

    def compare_with_results(self, results_file):
        """
        A list of what differs between this fit and the one that wrote results_file, empty if they are the same. Results
        of juliet < 2.2.11 don't have this information, so they only give warnings.
        """
        results = self.read_results(results_file)
        saved = results.get('fingerprint')
        if saved is not None and saved['version'] == FINGERPRINT_VERSION:
            current = self.fingerprint()
            differences = _differences(saved['inputs'], current['inputs'])
            if not differences:
                for name, source in current['functions'].items():
                    earlier = saved['functions'].get(name)
                    if None not in (source, earlier) and source != earlier:
                        warnings.warn('The results in {} were made with another version of the {}: its source code has changed. If the '
                                      'function gives other values now, do the fit again in a new out_folder.'.format(results_file, name))
            return differences

        samples = results.get('posterior_samples', {})
        missing = [name for name in self.paramnames if name not in samples]
        extra = [name for name in samples if name in self.data.priors and name not in self.paramnames]
        if missing or extra:
            warnings.warn('The results in {} are probably of another fit, since their free parameters are not those of the priors. {}{}'
                          'Use a new out_folder to do this fit.'.format(
                              results_file, 'Not in the results: ' + ', '.join(missing) + '. ' if missing else '',
                              'Fixed in the priors: ' + ', '.join(extra) + '. ' if extra else ''))
        elif self.data.out_folder is None:
            warnings.warn('Reading the results found in the working directory, {}. They don\'t say which data and priors they were made '
                          'with (juliet < 2.2.11), so they may be of another fit. If so, use an out_folder.'.format(results_file))
        return []

    def different_inputs_message(self, differences):
        return ('INPUT ERROR: ' + self.out_folder + ' has the inputs or results of a fit with other data, priors or options:\n' +
                '\n'.join('  - ' + line for line in differences) +
                '\njuliet does not overwrite them. For a new fit, load the data with a new out_folder, or delete that folder first. To '
                'read the earlier results, give load and fit the same inputs and options as in that fit.')

    def __init__(self, data, sampler = 'multinest', n_live_points = 500, nwalkers = 100, nsteps = 300, nburnin = 500, emcee_factor = 1e-4, \
                 ecclim = 1., pl = 0.0, pu = 1.0, ta = 2458460., nthreads = None, light_travel_delay = False, stellar_radius = None, \
                 kelp_refl_interpolation_knots = None, kelp_thm_interpolation_knots = None, kelp_filt_wav = None, kelp_filt_trans = None,\
                 stellar_teff = None, kelp_ntheta = 5, kelp_nphi = 75, use_ultranest = False, use_dynesty = False, dynamic = False,\
                 dynesty_bound = 'multi', dynesty_sample='rwalk', dynesty_nthreads = None, dynesty_n_effective = np.inf, dynesty_use_stop = True,\
                 dynesty_use_pool = None, dynesty_save_states=False, dynesty_resume=False, **kwargs):

        # Define output results object:
        self.results = None

        # Save sampler inputs in case users are still using old definitions
        self.use_ultranest = use_ultranest
        self.use_dynesty = use_dynesty
        self.dynamic = dynamic
        self.dynesty_bound = dynesty_bound
        self.dynesty_sample = dynesty_sample
        self.dynesty_nthreads = dynesty_nthreads
        self.dynesty_n_effective = dynesty_n_effective
        self.dynesty_use_stop = dynesty_use_stop
        self.dynesty_use_pool = dynesty_use_pool
        self.dynesty_save_states = dynesty_save_states
        self.dynesty_resume = dynesty_resume

        # Now extract sampler options:
        self.sampler = sampler
        self.n_live_points = n_live_points
        self.nwalkers = nwalkers
        self.nsteps = nsteps
        self.emcee_factor = emcee_factor
        self.nburnin = nburnin
        self.nthreads = nthreads

        # For kelp models, we may not want to compute phase curve models for _all_ time points (because model computation can be expensive)
        # Instead we can compute phase curve models on discrete grid of phases and then interpolate over the rest of the phases
        # By default we don't do this, but there is an option to do this if the user want to do this.
        # User simply needs to provide number of knots to turn this on (different parameters for reflection and thermla phase curves)
        self.kelp_refl_interpolation_knots = kelp_refl_interpolation_knots
        self.kelp_thm_interpolation_knots = kelp_thm_interpolation_knots

        # Kelp emission phase curve also needs a transmission function...
        ## These need to be dicts; with keys corresponding to instrument names
        self.kelp_filt_wav = kelp_filt_wav
        self.kelp_filt_trans = kelp_filt_trans

        # ... and stellar effective temperatures and number of grid points along latitude (theta) and longitude (phi)
        self.stellar_teff = stellar_teff
        self.kelp_ntheta = kelp_ntheta
        self.kelp_nphi = kelp_nphi

        # Extract physical model details:
        self.light_travel_delay = light_travel_delay
        if self.light_travel_delay and (stellar_radius is None):

            raise Exception('Error: if light_travel_delay is activated, a stellar radius needs to be given as well via stellar_radius = yourvalue; e.g., dataset.fit(..., light_travel_delay = True, stellar_radius = 1.1234).')
        
        self.stellar_radius = stellar_radius

        if self.light_travel_delay:

            for pname in data.priors:

                if pname[:11] == 't_secondary':

                    warnings.warn('The prior on {} is ignored: with light_travel_delay = True, juliet computes the time of the secondary '
                                  'eclipse from the orbit and the light travel time. If {} is a free parameter, its posterior will be its '
                                  'prior. Remove it, or use light_travel_delay = False.'.format(pname, pname))

        # Update sampler inputs in case user still using deprecated inputs. We'll remove this in some future. First, define standard pre-fix and sufix for the warnings:
        ws1 = 'WARNING: use of the '
        ws2 = ' argument is deprecated and will be removed in future juliet versions. Use the '
        ws3 = ' instead; for more information, check the API of juliet.fit: https://juliet.readthedocs.io/en/latest/user/api.html#juliet.fit'
        if self.use_ultranest:
            self.sampler = 'ultranest'
            print(ws1 + 'use_ultranest' + ws2 + '"sampler" string' + ws3)
        if self.use_dynesty:
            print(ws1 + 'use_dynesty' + ws2 + '"sampler" string' + ws3)
            self.sampler = 'dynesty'
            if self.dynamic:
                self.sampler = 'dynamic_dynesty'
                print(ws1 + 'dynamic' + ws2 + '"sampler" string' + ws3)
        # Add the other deprecated flags to the kwargs. Before 2.2.11, this was done only with use_dynesty = True, so
        # the documented dynesty_* arguments were ignored with sampler = 'dynesty':
        if 'dynesty' in self.sampler:
            if self.dynesty_bound != 'multi':
                print(ws1 + 'dynesty_bound' + ws2 + '"bound" argument' + ws3)
                # kwargs take presedence:
                if 'bound' not in kwargs.keys():
                    kwargs['bound'] = self.dynesty_bound
            if self.dynesty_sample != 'rwalk':
                print(ws1 + 'dynesty_sample' + ws2 + '"sample" argument' + ws3)
                # kwargs take presedence:
                if 'sample' not in kwargs.keys():
                    kwargs['sample'] = self.dynesty_sample
            if self.dynesty_nthreads is not None:
                print(ws1 + 'dynesty_nthreads' + ws2 + '"nthreads" argument' +
                      ws3)
                # The nthreads argument takes presedence now:
                if nthreads is None:
                    self.nthreads = self.dynesty_nthreads
            if self.dynesty_n_effective is not np.inf:
                print(ws1 + 'dynesty_n_effective' + ws2 +
                      '"n_effective" argument' + ws3)
                # kwargs take presedence:
                if 'n_effective' not in kwargs.keys():
                    kwargs['n_effective'] = self.dynesty_n_effective
            if not self.dynesty_use_stop:
                print(ws1 + 'dynesty_use_stop' + ws2 + '"use_stop" argument' +
                      ws3)
                # kwargs take presedence:
                if 'use_stop' not in kwargs.keys():
                    kwargs['use_stop'] = self.dynesty_use_stop
            if self.dynesty_use_pool is not None:
                print(ws1 + 'dynesty_use_pool' + ws2 + '"use_pool" argument' +
                      ws3)
                # kwargs take presedence:
                if 'use_pool' not in kwargs.keys():
                    kwargs['use_pool'] = self.dynesty_use_pool

        # Define (exo-)algorithmic options:
        self.ecclim = ecclim
        self.pl = pl
        self.pu = pu
        self.ta = ta

        # Inhert data object:
        self.data = data

        # Inhert the output folder:
        self.out_folder = data.out_folder
        self.transformed_priors = np.zeros(self.data.nparams)

        # Inhert extra likelihood:
        self.extra_loglikelihood = data.extra_loglikelihood
        self.extra_loglikelihood_boolean = data.extra_loglikelihood_boolean

        # If it is one of astrometry, use a copy of it with the options of this fit (as self.lc and self.rv below):
        self.astrometry = None
        if self.extra_loglikelihood_boolean and isinstance(self.extra_loglikelihood['loglikelihood'], astrometry_likelihood):
            self.astrometry = self.extra_loglikelihood['loglikelihood']._for_fit(data.priors, self.ecclim, self.pl, self.pu,
                                                                                 data.matern_eps)
            self.extra_loglikelihood = {'loglikelihood': self.astrometry}

        # Define prefixes in case saving is turned on (i.e., user passed an out_folder). PyMultiNest and dynesty ones are set by hand. For the rest, use the new
        # sampler string directly:
        if self.sampler == 'multinest':
            self.sampler_prefix = ''
        elif self.sampler == 'dynesty':
            self.sampler_prefix = '_dynesty_NS_'
        elif self.sampler == 'dynamic_dynesty':
            self.sampler_prefix = '_dynesty_DNS_'
        else:
            self.sampler_prefix = self.sampler + '_'

        # Before starting, check if force_dynesty or force_pymultinest is on; change options accordingly:
        if force_dynesty and (self.sampler == 'multinest'):
            print(
                'PyMultinest installation not detected. Forcing dynesty as the sampler.'
            )
            self.sampler = 'dynesty'
            self.sampler_prefix = '_dynesty_NS_'
          
        if force_pymultinest and (self.sampler == 'dynesty'):
            print(
                'dynesty installation not detected. Forcing PyMultinest as the sampler.'
            )
            
            self.sampler = 'multinest'
            self.sampler_prefix = ''

        # The current value of every parameter, fixed ones included, which loglike fills from the sampler's vector. Kept
        # apart from self.posteriors, which fit() replaces with the results at the end. The initial value is unimportant
        # for nested samplers; for MCMC samplers, it is the starting point:
        self.current_values = {}
        self.model_parameters = list(self.data.priors.keys())
        self.paramnames = []
        for pname in self.model_parameters:

            if self.data.priors[pname]['distribution'] == 'fixed':
                self.current_values[pname] = self.data.priors[pname][
                    'hyperparameters']

            else:
                if self.sampler in mcmc_samplers:
                    self.current_values[pname] = self.data.starting_point[pname]
                else:
                    self.current_values[
                        pname] = 0.  #self.data.priors[pname]['cvalue']
                self.paramnames.append(pname)
        # For each of the variables in the prior that is not fixed, define an internal dictionary that will save the
        # corresponding transformation function to the prior corresponding to that variable. Idea is that with this one
        # simply does self.transform_prior[variable_name](value) and you get the transformed value to the 0,1 prior.
        # This avoids having to keep track of the prior distribution on each of the iterations. This is only useful for
        # nested samplers:
        if self.sampler not in mcmc_samplers:
            self.transform_prior = {}
            self.set_prior_transform()
        else:
            self.evaluate_logprior = {}
            self.set_logpriors()

        # Generate light-curve and radial-velocity models:
        if self.data.t_lc is not None:
            self.lc = model(self.data,
                            modeltype='lc',
                            pl=self.pl,
                            pu=self.pu,
                            ecclim=self.ecclim,
                            light_travel_delay = self.light_travel_delay,
                            stellar_radius = self.stellar_radius,
                            kelp_refl_interpolation_knots=self.kelp_refl_interpolation_knots,
                            kelp_thm_interpolation_knots=self.kelp_thm_interpolation_knots,
                            kelp_filt_wav=self.kelp_filt_wav,
                            kelp_filt_trans=self.kelp_filt_trans,
                            stellar_teff=self.stellar_teff,
                            kelp_ntheta=self.kelp_ntheta,
                            kelp_nphi=self.kelp_nphi,
                            log_like_calc=True)
        if self.data.t_rv is not None:

            self.rv = model(self.data,
                            modeltype='rv',
                            ecclim=self.ecclim,
                            ta=self.ta,
                            log_like_calc=True)

        # First, check if a run has already been performed with the user-defined sampler. If it hasn't, run it.
        # If it has (detected through its output filename), skip running again and jump straight to loading the
        # data:
        out = {}
        runSampler = False
        if self.out_folder is None:
            self.out_folder = os.getcwd() + '/'
        results_file = self.out_folder + self.sampler_prefix + 'posteriors.pkl'
        if self.data.folder_differences:
            raise ValueError(self.different_inputs_message(
                [name + ', ' + line for name, lines in self.data.folder_differences.items()
                 for line in lines]))
        # If results of another fit are found in the working directory, when they were made (see below):
        replaced_results = None
        if (not os.path.exists(results_file)):
            runSampler = True
        else:
            differences = self.compare_with_results(results_file)
            if differences and self.data.out_folder is not None:
                raise ValueError(self.different_inputs_message(differences))
            elif differences:
                print('Ignoring ' + results_file + ', which has the results of a fit with other inputs. This fit will be saved there, '
                      'and the earlier results moved to ' + results_file + '.old')
                replaced_results = os.stat(results_file).st_mtime_ns
                runSampler = True

        # If runSampler is True, then run the sampler of choice:
        if runSampler:
            # What the results are made with is saved with them, so that they are not taken for those of another fit. (Done
            # before sampling, so that no error here can lose a finished run.)
            fingerprint = self.fingerprint()
            if 'ultranest' in self.sampler:
                from ultranest import ReactiveNestedSampler

                # Match kwargs to possible ReactiveNestedSampler keywords. First, extract possible arguments of ReactiveNestedSampler:
                args = ReactiveNestedSampler.__init__.__code__.co_varnames
                rns_args = {}
                # First, define some standard ones:
                rns_args['transform'] = self.prior_transform_r
                rns_args['log_dir'] = self.out_folder
                # (UltraNest refuses to resume from the points of a fit with other inputs, so then start in a new subfolder.)
                rns_args['resume'] = True if replaced_results is None else 'subfolder'
                # Now extract arguments from kwargs; they take presedence over the standard ones above:
                for arg in args:
                    if arg in kwargs:
                        rns_args[arg] = kwargs[arg]
                # ...and load the sampler:
                sampler = ReactiveNestedSampler(self.paramnames, self.loglike,
                                                **rns_args)

                if 'slicesampler' in self.sampler:
                    import ultranest.stepsampler

                    # Match kwarfs to possible args in RegionSliceSampler:
                    args = ultranest.stepsampler.SliceSampler.__init__.__code__.co_varnames
                    rss_args = {}
                    # First, define standard ones:
                    rss_args['nsteps'] = 400
                    rss_args['adaptive_nsteps'] = 'move-distance'
                    # Extract kwargs, add them in:
                    for arg in args:
                        if arg in kwargs:
                            rss_args[arg] = kwargs[arg]

                    # Apply stepsampler:
                    sampler.stepsampler = ultranest.stepsampler.RegionSliceSampler(
                        **rss_args)

                # Now do the same for ReactiveNestedSampler.run --- load any kwargs the user has given as input:
                args = ReactiveNestedSampler.run.__code__.co_varnames
                rns_run_args = {}
                # Define some standard ones:
                rns_run_args['frac_remain'] = 0.1
                rns_run_args['min_num_live_points'] = self.n_live_points
                rns_run_args['max_num_improvement_loops'] = 1
                # Load the ones from the kwargs:
                for arg in args:
                    if arg in kwargs:
                        rns_run_args[arg] = kwargs[arg]
                # Run the sampler:
                results = sampler.run(**rns_run_args)
                sampler.print_results()
                sampler.plot()

                # Save ultranest outputs:
                out['ultranest_output'] = results
                # Get weighted posterior:
                posterior_samples = results['samples']
                # Get lnZ:
                out['lnZ'] = results['logz']
                out['lnZerr'] = results['logzerr']

            elif 'multinest' in self.sampler:
                # As done for ultranest above, scan possible arguments for pymultinest.run:
                args = pymultinest.run.__code__.co_varnames
                mn_args = {}
                # Define some standard ones:
                mn_args['n_live_points'] = self.n_live_points
                mn_args['max_modes'] = 100
                mn_args['outputfiles_basename'] = self.out_folder + 'jomnest_'
                mn_args['resume'] = False
                mn_args['verbose'] = self.data.verbose
                # Now extract arguments from kwargs:
                for arg in args:
                    if arg in kwargs:
                        mn_args[arg] = kwargs[arg]
                # MultiNest versions up to 3.10 can't write to long paths. Some then stop Python itself, with no exception
                # to catch, so warn first. Later versions can, so this isn't an error yet:
                basename_length = len(mn_args['outputfiles_basename'].encode())
                long_path = basename_length > MULTINEST_MAX_BASENAME
                path_message = ('The path of the MultiNest output files, {}, has {} characters, and MultiNest versions up to 3.10 accept '
                                '{} at most. Use a shorter out_folder (up to {} characters, not counting a "/" at the end); a path '
                                'relative to the current directory counts only the characters given.').format(
                                    mn_args['outputfiles_basename'], basename_length, MULTINEST_MAX_BASENAME,
                                    MULTINEST_MAX_BASENAME - len('/jomnest_'))
                if long_path:
                    warnings.warn(path_message)
                # Define the sampler:
                pymultinest.run(self.loglike, self.prior_transform,
                                self.data.nparams, **mn_args)
                if long_path and not os.path.exists(mn_args['outputfiles_basename'] + 'post_equal_weights.dat'):
                    raise RuntimeError('MultiNest did not write its results. ' + path_message)

                # Now, with the sampler defined, repeat the same as above for the pymultinest.Analyzer object:
                args = pymultinest.Analyzer.__init__.__code__.co_varnames
                mna_args = {}
                # Define standard ones:
                mna_args['outputfiles_basename'] = self.out_folder + 'jomnest_'
                mna_args['n_params'] = self.data.nparams
                # Load the ones from kwargs:
                for arg in args:
                    if arg in kwargs:
                        mna_args[arg] = kwargs[arg]
                # Run and get output:
                output = pymultinest.Analyzer(**mna_args)
                # Get out parameters: this matrix has (samples,n_params+1):
                posterior_samples = output.get_equal_weighted_posterior(
                )[:, :-1]
                # Get INS lnZ:
                out['lnZ'] = output.get_stats()['global evidence']
                out['lnZerr'] = output.get_stats()['global evidence error']

            elif 'dynesty' in self.sampler:

                if self.sampler == 'dynamic_dynesty':

                    DynestySampler = dynesty.DynamicNestedSampler

                elif self.sampler == 'dynesty':

                    DynestySampler = dynesty.NestedSampler

                # To run dynesty, we do it a little bit different depending if we are doing multithreading or not:
                if self.nthreads is None:

                    # As with the other samplers, first extract list of possible args:
                    args = _accepted_keywords(DynestySampler)

                    d_args = {}

                    # Define some standard ones (for back-compatibility with previous juliet versions):
                    d_args['bound'] = 'multi'
                    d_args['sample'] = 'rwalk'
                    d_args['nlive'] = self.n_live_points

                    # Match them with kwargs (kwargs take preference):
                    for arg in args:
                        if arg in kwargs:
                            d_args[arg] = kwargs[arg]

                    # Define the sampler:
                    ### NOTE: In case we are resuming a dynesty run, we need to restore from checkpoint file:
                    if not self.dynesty_resume:
                        sampler = DynestySampler(self.loglike,
                                                self.prior_transform_r,
                                                self.data.nparams, **d_args)
                    else:
                        sampler = DynestySampler.restore(self.out_folder + self.sampler_prefix + '_checkpoint.pkl')

                    # Now do the same for the actual sampler:
                    args = _accepted_keywords(sampler.run_nested)

                    ds_args = {}

                    # Load ones from kwargs:
                    for arg in args:
                        if arg in kwargs:
                            ds_args[arg] = kwargs[arg]

                    _warn_unused_keywords(kwargs, list(d_args) + list(ds_args), 'dynesty')

                    ### NOTE: If the user wants to save and resume dynesty runs, they need to provide one additional keyword to juliet.fit: checkpoint_every 
                    ### (sampler state will be saved every checkpoint_every seconds); we will automatically save the checkpoint file in the output directory location
                    ### See, #127 for more details.
                    if self.dynesty_save_states:
                        ds_args['checkpoint_file'] = self.out_folder + self.sampler_prefix + '_checkpoint.pkl'

                    # Without this, dynesty's dynamic sampler starts a new run instead of resuming the restored one:
                    if self.dynesty_resume:
                        ds_args.setdefault('resume', True)

                    # Now run:
                    sampler.run_nested(**ds_args)

                    # And extract results
                    results = sampler.results

                else:

                    # Before running the whole multithread magic, match kwargs with functional arguments:
                    args = _accepted_keywords(DynestySampler)

                    d_args = {}

                    # Define some standard ones (for back-compatibility with previous juliet versions):
                    d_args['bound'] = 'multi'
                    d_args['sample'] = 'rwalk'
                    d_args['nlive'] = self.n_live_points

                    # Match them with kwargs:
                    for arg in args:
                        if arg in kwargs:
                            d_args[arg] = kwargs[arg]

                    # Now define a mock sampler to retrieve variable names:
                    mock_sampler = DynestySampler(self.loglike,
                                                  self.prior_transform_r,
                                                  self.data.nparams, **d_args)
                    # Extract args:
                    args = _accepted_keywords(mock_sampler.run_nested)

                    ds_args = {}

                    # Load ones from kwargs:
                    for arg in args:
                        if arg in kwargs:
                            ds_args[arg] = kwargs[arg]

                    _warn_unused_keywords(kwargs, list(d_args) + list(ds_args), 'dynesty')
                    
                    ### NOTE: If the user wants to save and resume dynesty runs, they need to provide one additional keyword to juliet.fit: checkpoint_every 
                    ### (sampler state will be saved every checkpoint_every seconds); we will automatically save the checkpoint file in the output directory location
                    ### See, #127 for more details.
                    if self.dynesty_save_states:
                        ds_args['checkpoint_file'] = self.out_folder + self.sampler_prefix + '_checkpoint.pkl'

                    # Without this, dynesty's dynamic sampler starts a new run instead of resuming the restored one:
                    if self.dynesty_resume:
                        ds_args.setdefault('resume', True)

                    # Now run all with multiprocessing:
                    """
                    with contextlib.closing(Pool(processes=self.nthreads -
                                                 1)) as executor:
                        sampler = DynestySampler(self.loglike,
                                                 self.prior_transform_r,
                                                 self.data.nparams,
                                                 pool=executor,
                                                 queue_size=self.nthreads,
                                                 **d_args)
                        sampler.run_nested(**ds_args)
                        results = sampler.results

                    """
                    with mp.Pool(self.nthreads) as pool:

                        ### NOTE: In case we are resuming a dynesty run, we need to restore from checkpoint file:
                        if not self.dynesty_resume:
                            sampler = DynestySampler(self.loglike,
                                                    self.prior_transform_r,
                                                    self.data.nparams,
                                                    pool = pool, 
                                                    queue_size=self.nthreads,
                                                    **d_args)
                        else:
                            sampler = DynestySampler.restore(self.out_folder + self.sampler_prefix + '_checkpoint.pkl', pool=pool)

                        sampler.run_nested(**ds_args)

                    results = sampler.results 

                # Extract dynesty outputs:
                out['dynesty_output'] = results

                # Get weighted posterior:
                weights = np.exp(results['logwt'] - results['logz'][-1])
                # With the user's rstate, so that a seeded run gives the same samples (before 2.2.11, the resampling
                # drew from a new, unseeded generator):
                posterior_samples = resample_equal(results.samples, weights, rstate=d_args.get('rstate'))

                # Get lnZ:
                out['lnZ'] = results.logz[-1]
                out['lnZerr'] = results.logzerr[-1]

            elif 'emcee' in self.sampler:
                # Initiate starting point for each walker. To this end, first load starting values.
                initial_position = np.array([])
                for pname in self.model_parameters:

                    if self.data.priors[pname]['distribution'] != 'fixed':

                        initial_position = np.append(initial_position,
                                                     self.current_values[pname])

                # Perturb initial position for each of the walkers:
                pos = initial_position + self.emcee_factor * np.random.randn(
                    self.nwalkers, len(initial_position))

                # Before performing the sampling, catch any kwargs that go to EnsembleSampler; rest of kwargs are assumed to go
                # to run_mcmc:
                args = emcee.EnsembleSampler.__init__.__code__.co_varnames
                ES_args = {}
                runmcmc_args = {}

                # Match them with kwargs (kwargs take preference):
                for arg in args:
                    if arg in kwargs:
                        ES_args[arg] = kwargs[arg]
                        kwargs.pop(arg)

                # Now perform the sampling. If nthreads is defined, parallelize. If not, go the serial way:
                if self.nthreads is None:
                    sampler = emcee.EnsembleSampler(self.nwalkers,
                                                    self.data.nparams,
                                                    self.logprob, **ES_args)
                    sampler.run_mcmc(pos, self.nsteps + self.nburnin, **kwargs)
                else:
                    with contextlib.closing(Pool(processes=self.nthreads -
                                                 1)) as executor:
                        sampler = emcee.EnsembleSampler(self.nwalkers,
                                                        self.data.nparams,
                                                        self.logprob,
                                                        pool=executor,
                                                        **ES_args)
                        sampler.run_mcmc(pos, self.nsteps + self.nburnin,
                                         **kwargs)

                # Store posterior samples. First, store the samples for each walker:
                out['posteriors_per_walker'] = sampler.get_chain()

                # And now store posteriors with all walkers flattened out:
                posterior_samples = sampler.get_chain(discard=self.nburnin,
                                                      flat=True)

            elif 'zeus' in self.sampler:
                # Identical implementation to emcee...?
                # Initiate starting point for each walker. To this end, first load starting values.
                initial_position = np.array([])
                for pname in self.model_parameters:
                    if self.data.priors[pname]['distribution'] != 'fixed':
                        initial_position = np.append(initial_position, self.current_values[pname])

                # Perturb initial position for each of the walkers:
                pos = initial_position + self.emcee_factor * np.random.randn(self.nwalkers, len(initial_position))

                # Before performing the sampling, catch any kwargs that go to EnsembleSampler; rest of kwargs are assumed to go
                # to run_mcmc:
                args = zeus.EnsembleSampler.__init__.__code__.co_varnames
                zeus_args = {}
                runmcmc_args = {}

                # Match them with kwargs (kwargs take preference):
                for arg in args:
                    if arg in kwargs:
                        zeus_args[arg] = kwargs[arg]
                        kwargs.pop(arg)

                # Now perform the sampling. If nthreads is defined, parallelize. If not, go the serial way:
                if self.nthreads is None:
                    sampler = zeus.EnsembleSampler(self.nwalkers, self.data.nparams, self.logprob, **zeus_args)
                    sampler.run_mcmc(pos, self.nsteps + self.nburnin, **kwargs)
                else:
                    with contextlib.closing(Pool(processes=self.nthreads-1)) as executor:
                        sampler = zeus.EnsembleSampler(self.nwalkers, self.data.nparams, self.logprob, pool = executor, **zeus_args)
                        sampler.run_mcmc(pos, self.nsteps + self.nburnin, **kwargs)

                # Store posterior samples. First, store the samples for each walker:
                out['posteriors_per_walker'] = sampler.get_chain()

                # And now store posteriors with all walkers flattened out:

                posterior_samples = sampler.get_chain(discard = self.nburnin, 
                                                      flat = True)

            # Save posterior samples as outputted by Multinest/Dynesty:
            out['posterior_samples'] = {}
            out['posterior_samples']['unnamed'] = posterior_samples

            # Save log-likelihood of each of the samples:
            out['posterior_samples']['loglike'] = np.zeros(
                posterior_samples.shape[0])
            for i in range(posterior_samples.shape[0]):
                out['posterior_samples']['loglike'][i] = self.loglike(
                    posterior_samples[i, :])

            pcounter = 0
            for pname in self.model_parameters:
                if data.priors[pname]['distribution'] != 'fixed':
                    self.current_values[pname] = np.median(
                        posterior_samples[:, pcounter])
                    out['posterior_samples'][
                        pname] = posterior_samples[:, pcounter]
                    pcounter += 1

            # Go through the posterior samples to see if dt or T, the TTV parameters, are present. If they are, add to the posterior dictionary
            # (.pkl) and file (.dat) the corresponding time-of-transit center, if the dt parametrization is being used, which is the actual
            # observable folks doing dynamics usually want. If the T parametrization is being used, write down the period and t0 implied by
            # those T's:
            fitted_parameters = list(out['posterior_samples'].keys())
            for posterior_parameter in fitted_parameters:
                pvector = posterior_parameter.split('_')
                if pvector[0] == 'dt':
                    # Extract planet number (pnum, e.g., 'p1'), instrument (ins, e.g., 'TESS') and transit number (tnum, e.g., '-1'):
                    pnum, ins, tnum = pvector[1:]
                    # Extract the period; check if it was fitted. If not, assume it was fixed:
                    if 'P_' + pnum in fitted_parameters:
                        P = out['posterior_samples']['P_' + pnum]
                    else:
                        P = data.priors['P_' + pnum]['hyperparameters']
                    # Same for t0:
                    if 't0_' + pnum in fitted_parameters:
                        t0 = out['posterior_samples']['t0_' + pnum]
                    else:
                        t0 = data.priors['t0_' + pnum]['hyperparameters']
                    # Having extracted P and t0, generate the time-of-transit center for the current transit:
                    out['posterior_samples'][
                        'T_' + pnum + '_' + ins + '_' +
                        tnum] = t0 + np.double(tnum) * P + out[
                            'posterior_samples'][posterior_parameter]
            self._add_ephemerides_to_samples(out['posterior_samples'])
            if self.data.t_lc is not None:
                if True in self.data.lc_options['efficient_bp'].values():
                    out['pu'] = self.pu
                    out['pl'] = self.pl
            if self.data.t_rv is not None:
                if self.data.rv_options['fitrvline'] or self.data.rv_options[
                        'fitrvquad']:
                    out['ta'] = self.ta

            out['fingerprint'] = fingerprint

            # (If they replace those of another fit, keep the old ones. With MPI, another process may have done it.)
            if replaced_results is not None:
                try:
                    if os.stat(results_file).st_mtime_ns == replaced_results:
                        os.replace(results_file, results_file + '.old')
                except FileNotFoundError:
                    pass

            # Finally, save juliet output to pickle file:
            with open(results_file, 'wb') as fout:
                pickle.dump(out, fout)
            """
            if 'dynesty' in self.sampler:
                if (self.sampler == 'dynamic_dynesty') and (self.out_folder is not None):
                    pickle.dump(out,open(self.out_folder+'_dynesty_DNS_posteriors.pkl','wb'))
                elif (self.sampler == 'dynesty') and (self.out_folder is not None):
                    pickle.dump(out,open(self.out_folder+'_dynesty_NS_posteriors.pkl','wb'))
            elif 'multinest' in self.sampler:
                if (self.sampler == 'multinest') and (self.out_folder is not None):
                    pickle.dump(out,open(self.out_folder+'posteriors.pkl','wb'))
            elif 'ultranest' in self.sampler:
                if (self.sampler == 'ultranest') and (self.out_folder is not None):
                    pickle.dump(out,open(self.out_folder+self.sampler_prefix+'posteriors.pkl','wb'))
            """
        else:
            # If the sampler was already ran, then user really wants to extract outputs from previous fit:
            print('Detected ' + self.sampler +
                  ' sampler output files --- extracting from ' +
                  self.out_folder + self.sampler_prefix + 'posteriors.pkl')
            out = self.read_results(results_file)
            """
            if (self.use_dynesty) and (self.out_folder is not None):
                if self.dynamic:
                    if os.path.exists(self.out_folder +
                                      '_dynesty_DNS_posteriors.pkl'):
                        if self.data.verbose:
                            print(
                                'Detected (dynesty) Dynamic NS output files --- extracting...'
                            )
                        if self.data.pickle_encoding is None:
                            out = pickle.load(
                                open(
                                    self.out_folder +
                                    '_dynesty_DNS_posteriors.pkl', 'rb'))
                        else:
                            out = pickle.load(
                                open(
                                    self.out_folder +
                                    '_dynesty_DNS_posteriors.pkl', 'rb'),
                                encoding=self.data.pickle_encoding)
                else:
                    if os.path.exists(self.out_folder +
                                      '_dynesty_NS_posteriors.pkl'):
                        if self.data.verbose:
                            print(
                                'Detected (dynesty) NS output files --- extracting...'
                            )
                        if self.data.pickle_encoding is None:
                            out = pickle.load(
                                open(
                                    self.out_folder +
                                    '_dynesty_NS_posteriors.pkl', 'rb'))
                        else:
                            out = pickle.load(
                                open(
                                    self.out_folder +
                                    '_dynesty_NS_posteriors.pkl', 'rb'),
                                encoding=self.data.pickle_encoding)
            elif self.out_folder is not None:
                if self.data.verbose:
                    print(
                        'Detected (MultiNest) NS output files --- extracting...'
                    )
                if self.data.pickle_encoding is None:
                    out = pickle.load(open(self.out_folder+'posteriors.pkl','rb'))
                else:
                    out = pickle.load(open(self.out_folder+'posteriors.pkl','rb'), encoding = self.data.pickle_encoding)
            """
            if len(out.keys()) == 0:
                print(
                    'Warning: no output generated or extracted. Check the fit options given to juliet.fit().'
                )
            else:
                # For retro-compatibility, check for sigma_w_rv_instrument and add an extra variable on out
                # for sigma_w_instrument:
                out_temp = dict()
                for pname in out['posterior_samples'].keys():
                    if 'sigma_w_rv' == pname[:10]:
                        instrument = pname.split('_')[-1]
                        out_temp['sigma_w_' +
                                 self.sigmaw_iname[instrument]] = out['posterior_samples'][pname]
                for pname in out_temp.keys():
                    out['posterior_samples'][pname] = out_temp[pname]
                # Extract parameters:
                for pname in self.current_values.keys():
                    if data.priors[pname]['distribution'] != 'fixed':
                        self.current_values[pname] = np.median(
                            out['posterior_samples'][pname])
                posterior_samples = out['posterior_samples']['unnamed']
                if 'pu' in out.keys():
                    self.pu = out['pu']
                    self.pl = out['pl']
                    self.Ar = (self.pu - self.pl) / (2. + self.pl + self.pu)
                    # (The models too: juliet < 2.2.11 didn't save a fingerprint, so the ones of this fit may be the defaults.)
                    if self.data.t_lc is not None:
                        self.lc.pl, self.lc.pu, self.lc.Ar = self.pl, self.pu, self.Ar
                    if self.astrometry is not None:
                        self.astrometry.pl, self.astrometry.pu = self.pl, self.pu
                if 'ta' in out.keys():
                    self.ta = out['ta']
                    if self.data.t_rv is not None:
                        self.rv.ta = self.ta

                # (juliet < 2.3.0 saved another P and t0 for some of the fits with transit times.)
                self._add_ephemerides_to_samples(out['posterior_samples'])

        # Likelihood evaluations whose GP covariance the solver couldn't factorize got -inf. Count them (only those of
        # this process: with nthreads, the other processes' evaluations aren't counted):
        gp_failures = sum(model.gp_failures for model in (getattr(self, 'lc', None), getattr(self, 'rv', None), self.astrometry)
                          if model is not None)
        if gp_failures > 0:
            warnings.warn('The GP solver could not compute the likelihood of {} of the parameter sets tried (the GP '
                          'covariance matrix could not be factorized), so they were given a log-likelihood of -inf. '
                          'A few are expected near the edges of wide GP priors; many suggest priors that allow '
                          'covariances that are not positive definite.'.format(gp_failures))

        # The same for the orbits batman couldn't compute:
        kepler_failures = self.lc.kepler_failures if data.t_lc is not None else 0
        if kepler_failures > 0:
            warnings.warn('batman could not compute the orbit of {} of the parameter sets tried, so they were rejected. This '
                          'happens for some orbits with eccentricities above 0.97 or so. If the eccentricity of your planet is '
                          'lower than that, this does not change your results (you can avoid it with, e.g., ecclim = 0.95). If '
                          'it is not, they could be biased.'.format(kepler_failures))

        # Either fit done or extracted. If doesn't exist, create the posteriors.dat file:
        if self.out_folder is not None:
            if replaced_results is not None or not os.path.exists(self.out_folder + 'posteriors.dat'):
                outpp = open(self.out_folder + 'posteriors.dat', 'w')
                writepp(outpp, out, data.priors)

        # Save all results (posteriors) to the self.results object:
        self.posteriors = out

        # Save posteriors to lc, rv and astrometry:
        if self.data.t_lc is not None:
            self.lc.set_posterior_samples(out['posterior_samples'])
        if self.data.t_rv is not None:
            self.rv.set_posterior_samples(out['posterior_samples'])
        if self.astrometry is not None:
            self.astrometry.posteriors = out['posterior_samples']


class model(object):
    """
    Given a juliet data object, this kernel generates either a lightcurve or a radial-velocity object. Example usage:

               >>> model = juliet.model(data, modeltype = 'lc')

    :param data: (juliet.load object)
        An object containing all the information about the current dataset.

    :param modeltype: (optional, string)
        String indicating whether the model to generate should be a lightcurve ('lc') or a radial-velocity ('rv') model.

    :param pl: (optional, float)
        If the ``(r1,r2)`` parametrization for ``(b,p)`` is used, this defines the lower limit of the planet-to-star radius ratio to be sampled.
        Default is ``0``.

    :param pu: (optional, float)
        Same as ``pl``, but for the upper limit. Default is ``1``.

    :param ecclim: (optional, float)
        This parameter sets the maximum eccentricity allowed such that a model is actually evaluated. Default is ``1``.

    :param light_travel_delay: (optinal, bool)
        Boolean indicating if light travel time delay wants to be included on eclipse time calculations. If ``True``, the time of
        secondary eclipse is computed from the orbit and the light travel time, so a prior on ``t_secondary_pN`` has no effect (from
        2.2.11, ``juliet.fit`` warns about it).

    :param stellar_radius: (optional, float)
        Stellar radius in units of solar-radii to use for the light travel time corrections.

    :param log_like_calc: (optional, boolean)
        If True, it is assumed the model is generated to generate likelihoods values, and thus this skips the saving/calculation of the individual
        models per planet (i.e., ``self.model['p1']``, ``self.model['p2']``, etc. will not exist). Default is False.

    """

    def generate_rv_model(self, parameter_values, evaluate_global_errors=True):
        self.modelOK = True
        # Before anything continues, check the periods are chronologically ordered (this is to avoid multiple modes due to
        # periods "jumping" between planet numbering):
        first_time = True
        for i in self.numbering:
            if first_time:
                cP = parameter_values['P_p' + str(i)]
                first_time = False
            else:
                if cP < parameter_values['P_p' + str(i)]:
                    cP = parameter_values['P_p' + str(i)]
                else:
                    self.modelOK = False
                    return False

        # First, extract orbital parameters and save them, which will be common to all instruments:
        for n in range(self.nplanets):
            i = self.numbering[n]

            # Semi-amplitudes, t0 and P:
            K, t0, P = parameter_values['K_p' + str(i)], parameter_values[
                't0_p' + str(i)], parameter_values['P_p' + str(i)]

            # Extract eccentricity and omega depending on the used parametrization for each planet:
            if self.dictionary['ecc_parametrization'][i] == 0:
                ecc, omega = parameter_values[
                    'ecc_p' +
                    str(i)], parameter_values['omega_p' + str(i)] * np.pi / 180.
            elif self.dictionary['ecc_parametrization'][i] == 1:
                ecc, omega = orbits.ecc_omega_from_ecosomega(parameter_values['ecosomega_p' + str(i)],
                                                             parameter_values['esinomega_p' + str(i)])
            else:
                ecc, omega = orbits.ecc_omega_from_secosomega(parameter_values['secosomega_p' + str(i)],
                                                              parameter_values['sesinomega_p' + str(i)])

            # Generate lightcurve for the current planet if ecc is OK:
            if ecc > self.ecclim:
                self.modelOK = False
                return False

            # Save them to radvel:
            self.model['radvel']['per' + str(n + 1)] = radvel.Parameter(value=P)
            self.model['radvel']['tc' + str(n + 1)] = radvel.Parameter(value=t0)
            self.model['radvel']['w' + str(n + 1)] = radvel.Parameter(
                value=omega)  # note given in radians
            self.model['radvel']['e' + str(n + 1)] = radvel.Parameter(value=ecc)
            self.model['radvel']['k' + str(n + 1)] = radvel.Parameter(value=K)

        # If log_like_calc is True (by default during juliet.fit), don't bother saving the RVs of planet p_i:
        if self.log_like_calc:
            self.model['Keplerian'] = radvel.model.RVModel(
                self.model['radvel']).__call__(self.t)
        else:
            self.model['Keplerian'] = radvel.model.RVModel(
                self.model['radvel']).__call__(self.t)
            for n in range(self.nplanets):
                i = self.numbering[n]
                self.model['p' + str(i)] = radvel.model.RVModel(
                    self.model['radvel']).__call__(self.t, planet_num=n + 1)

        # If trends are being fitted, add them to the Keplerian+Trend model:
        if self.dictionary['fitrvline']:

            self.model['Keplerian+Trend'] = self.model[
                'Keplerian'] + parameter_values['rv_intercept'] + (
                    self.t - self.ta) * parameter_values['rv_slope']

        elif self.dictionary['fitrvquad']:
            self.model['Keplerian+Trend'] = self.model['Keplerian'] + parameter_values['rv_intercept'] + (self.t - self.ta)*parameter_values['rv_slope'] + \
                                                                      ((self.t - self.ta)**2)*parameter_values['rv_quad']
        else:
            self.model['Keplerian+Trend'] = self.model['Keplerian']

        # Populate the self.model[instrument]['deterministic'] array. This hosts the full (deterministic) model for each RV instrument.
        for instrument in self.inames:
          
            self.model[instrument]['deterministic'] = self.model[
                'Keplerian+Trend'][self.instrument_indexes[
                    instrument]] + parameter_values['mu_' + instrument]
            
            self.model[instrument]['deterministic_variances'] = self.errors[
                instrument]**2 + parameter_values['sigma_w_' + instrument]**2

            if self.lm_boolean[instrument]:
                self.model[instrument]['LM'] = np.zeros(
                    self.ndatapoints_per_instrument[instrument])
                for i in range(self.lm_n[instrument]):
                    self.model[instrument]['LM'] += parameter_values[
                        'theta' + str(i) + '_' +
                        self.theta_iname[str(i)+instrument]] * self.lm_arguments[instrument][:, i]
                self.model[instrument]['deterministic'] += self.model[
                    instrument]['LM']
            # If the model under consideration is a global model, populate the global model dictionary:
            if self.global_model:
                self.model['global'][self.instrument_indexes[
                    instrument]] = self.model[instrument]['deterministic']
                if evaluate_global_errors:
                    self.model['global_variances'][self.instrument_indexes[instrument]] = self.yerr[self.instrument_indexes[instrument]]**2 + \
                                                                                          parameter_values['sigma_w_'+instrument]**2

    def get_GP_plus_deterministic_model(self,
                                        parameter_values,
                                        instrument=None):

        if self.global_model:
            if self.dictionary['global_model']['GPDetrend']:
                #residuals = self.residuals #self.y - self.model['global']
                self.dictionary['global_model'][
                    'noise_model'].set_parameter_vector(parameter_values)
                self.dictionary['global_model']['noise_model'].yerr = np.sqrt(
                    self.variances)
                self.dictionary['global_model']['noise_model'].compute_GP(
                    X=self.original_GPregressors)
                # Return mean signal plus GP model:
                self.model['GP'] = self.dictionary['global_model']['noise_model'].predict(
                    self.residuals, self.dictionary['global_model']['noise_model'].X)
                return self.model['global'], self.model[
                    'GP'], self.model['global'] + self.model['GP']
            else:
                return self.model['global']
        else:
            if self.dictionary[instrument]['GPDetrend']:
                #residuals = self.residuals#self.data[instrument] - self.model[instrument]['deterministic']
                self.dictionary[instrument]['noise_model'].set_parameter_vector(
                    parameter_values)
                self.model[instrument]['GP'] = self.dictionary[instrument]['noise_model'].predict(
                    self.residuals, self.dictionary[instrument]['noise_model'].X)
                return self.model[instrument]['deterministic'], self.model[
                    instrument]['GP'], self.model[instrument][
                        'deterministic'] + self.model[instrument]['GP']
            else:
                return self.model[instrument]['deterministic']

    def evaluate_model(self, instrument = None, parameter_values = None,
                          all_samples = False, nsamples = 1000, return_samples = False, t = None, GPregressors = None, LMregressors = None,
                          return_err = False, alpha = 0.68, return_components = False, evaluate_transit = False,
                          non_linear_regressors = None):
        """
        This function evaluates the current lc or rv model given a set of posterior distribution samples and/or parameter values. Example usage:

                             >>> dataset = juliet.load(priors=priors, t_lc = times, y_lc = fluxes, yerr_lc = fluxes_error)
                             >>> results = dataset.fit()
                             >>> transit_model, error68_up, error68_down = results.lc.evaluate('TESS', return_err=True)

        Or:

                             >>> dataset = juliet.load(priors=priors, t_rv = times, y_rv = fluxes, yerr_rv = fluxes_error)
                             >>> results = dataset.fit()
                             >>> rv_model, error68_up, error68_down = results.rv.evaluate('FEROS', return_err=True)

        :param instrument: (optional, string)
        Instrument the user wants to evaluate the model on. It is expected to be given for non-global models, not necessary for global models.

        :param parameter_values: (optional, dict)
        Dictionary containing samples of the posterior distribution or, more generally, parameter valuesin it. Each key is a parameter name (e.g. 'p_p1',
        'q1_TESS', etc.), and inside each of those keys an array of N samples is expected (i.e., parameter_values['p_p1'] is an array of length N). The
        indexes have to be consistent between different parameters.

        :param all_samples: (optional, boolean)
        If True, all posterior samples will be used to evaluate the model. Default is False.

        :param nsamples: (optional, int)
        Number of posterior samples to be used to evaluate the model. Default is 1000 (note each call to this function will sample `nsamples` different samples
        from the posterior, so no two calls are exactly the same).

        .. versionchanged:: 2.2.11
            In juliet < 2.2.11, a posterior with fewer than ``nsamples`` samples gave a wrong model unless ``all_samples=True``: the median
            and the credibility intervals were taken over ``nsamples`` rows, of which only the available samples were filled and the rest
            were zeros. From 2.2.11, all the available samples are used.

        :param return_samples: (optional, boolean)
        Boolean indicating whether the user wants the posterior model samples (i.e., the models evaluated in each of the posterior sample draws) to be returned. Default
        is False.

        :param t: (optional, numpy array)
        Array with the times at which the model wants to be evaluated.

        .. versionchanged:: 2.3.0
            In juliet < 2.3.0, ``t`` had to be an array of contiguous 64-bit floats, or the model could be wrong without an error
            (e.g., with the times of a FITS file). From 2.3.0, any array or list of numbers works.

        :param GPRegressors: (optional, numpy array or dictionary)
        Array containing the GP Regressors onto which to evaluate the models. Dimensions must be consistent with input `t`. It can also be a dictionary:
        ``{'lc': array}`` (or ``'rv'``) for a global GP, ``{instrument: array}`` for an instrument's GP.

        .. versionchanged:: 2.2.11
            In juliet < 2.2.11, only an array worked, although this docstring asked for a dictionary for global models. From 2.2.11,
            both work.

        :param LMRegressors: (optional, numpy array or dictionary)
        If the model is not global, this is an array containing the Linear Regressors onto which to evaluate the model for the input instrument.
        Dimensions must be consistent with input `t`. If model is global, this needs to be a dictionary.

        :param non_linear_regressors: (optional)
        With `t`, the regressor on which to evaluate the instrument's non-linear function (see ``non_linear_functions`` in
        ``juliet.load``), in the same form as the one given to ``juliet.load``. It isn't needed if that regressor was the
        instrument's times: `t` is used then.

        .. versionadded:: 2.2.11
            In juliet < 2.2.11, ``evaluate`` with ``t`` failed for instruments with a non-linear function.

        :param return_err: (optional, boolean)
        If True, this returns the credibility interval on the evaluated model. Default credibility interval is 68%.

        :param alpha: (optional, double)
        Credibility interval for return_err. Default is 0.68, i.e., the 68% credibility interval.

        :param return_components: (optional, boolean)
        If True, each component of the model is returned (i.e., the Gaussian Process component, the Linear Model component, etc.).
        Over posterior samples, each component is the median of its samples. In juliet < 2.2.11, the Linear Model component of
        radial velocities (``'lm'``) was returned at every sample. From 2.2.11, it is the median, like the others.

        :param evaluate_transit: (optional, boolean)
        If True, the function evaluates only the transit model and not the Gaussian Process or Linear Model components.

        .. versionchanged:: 2.2.11
            In juliet < 2.2.11, ``evaluate`` could fail or leave the model changed in several cases: on a global GP before any call with ``t``;
            after a call with ``t`` on an instrument's GP (the next call used the input regressors); with ``t`` on a global photometric GP;
            with no instrument on a global photometric model; with ``return_components`` on RVs or global photometry; and after any call
            that failed. Single parameter values (not arrays) silently ignored ``t``. From 2.2.11, all of these work, single values are
            evaluated as one sample (so ``t``, ``return_err`` and ``return_components`` apply), every call leaves the model as it found it,
            and ``t`` without an instrument raises a ``ValueError`` (each instrument of a global model has its own deterministic model).
            For a global model, ``evaluate(instrument)`` still returns every instrument's points, stacked.

        :returns: By default, the function returns the median model as evaluated with the posterior samples. Depending on the options chosen by the user, this can return up to 5 elements (in that order): `model_samples`, `median_model`, `upper_CI`, `lower_CI` and `components`. The first is an array with all the model samples as evaluated from the posterior. The second is the median model. The third and fourth are the uppper and lower Credibility Intervals, and the latter is a dictionary with the model components.

        """
        # Evaluating changes the model's configuration (its instruments, times, regressors and model-generating objects)
        # on the way. Save it and put it back however the evaluation ends, so that a call, failed or not, leaves the model
        # as it was for the next call and for the likelihood. What the evaluation stores in self.model for the user
        # (deterministic, GP and so on) is kept.
        state = self._evaluation_state()
        # batman and catwoman read the memory of the times as contiguous 64-bit floats, whatever the array is:
        if t is not None:
            t = np.ascontiguousarray(t, dtype=float)
        try:
            return self._evaluate_model(instrument=instrument, parameter_values=parameter_values,
                                        all_samples=all_samples, nsamples=nsamples, return_samples=return_samples,
                                        t=t, GPregressors=GPregressors, LMregressors=LMregressors,
                                        return_err=return_err, alpha=alpha, return_components=return_components,
                                        evaluate_transit=evaluate_transit,
                                        non_linear_regressors=non_linear_regressors)
        finally:
            self._restore_evaluation_state(state)

    def _evaluation_state(self):
        """What evaluate_model may change in the model's configuration, to be put back by _restore_evaluation_state.
        Dictionaries are copied one level deep: evaluate_model replaces their entries, it doesn't modify them."""
        noise_models = {}
        for key, options in self.dictionary.items():
            if isinstance(options, dict) and 'GPDetrend' in options:
                noise_models[key] = (options['GPDetrend'],
                                     options['noise_model'].X if 'noise_model' in options else None)
        generators = {}
        for name in self.inames:
            if isinstance(self.model.get(name), dict):
                generators[name] = {key: self.model[name][key] for key in ('params', 'm', 'ones')
                                    if key in self.model[name]}
        return {'inames': list(self.inames), 'times': dict(self.times), 't': self.t,
                'instrument_indexes': dict(self.instrument_indexes),
                'ndatapoints_per_instrument': dict(self.ndatapoints_per_instrument),
                'lm_arguments': dict(self.lm_arguments) if self.lm_arguments is not None else None,
                'lm_boolean': dict(self.lm_boolean), 'log_like_calc': self.log_like_calc,
                'noise_models': noise_models, 'generators': generators,
                'non_linear_functions': self.non_linear_functions,
                'global': self.model['global'] if 'global' in self.model else None}

    def _restore_evaluation_state(self, state):
        self.inames = state['inames']
        self.t = state['t']
        # In place: some of these dictionaries are shared with the load object.
        for name in ('times', 'instrument_indexes', 'ndatapoints_per_instrument', 'lm_arguments', 'lm_boolean'):
            current = getattr(self, name)
            if state[name] is None or current is None:
                setattr(self, name, state[name])
                continue
            current.clear()
            current.update(state[name])
        self.log_like_calc = state['log_like_calc']
        self.non_linear_functions = state['non_linear_functions']
        for key, (gp_detrend, X) in state['noise_models'].items():
            self.dictionary[key]['GPDetrend'] = gp_detrend
            if X is not None:
                self.dictionary[key]['noise_model'].X = X
        for name, generators in state['generators'].items():
            self.model[name].update(generators)
        if state['global'] is not None:
            self.model['global'] = state['global']

    def _evaluate_model(self, instrument = None, parameter_values = None,
                        all_samples = False, nsamples = 1000, return_samples = False, t = None, GPregressors = None, LMregressors = None,
                        return_err = False, alpha = 0.68, return_components = False, evaluate_transit = False,
                        non_linear_regressors = None):
        # The body of evaluate_model (see its docstring), which restores what this changes.

        # GPregressors may be given as a dictionary, as the docstring describes for global models: {'lc' or 'rv': array}
        # for a global GP, {instrument: array} for an instrument's GP. (Before 2.2.11, only an array worked.)
        if isinstance(GPregressors, dict):
            key = self.modeltype if self.global_model else instrument
            if key not in GPregressors:
                raise ValueError('GPregressors is a dictionary without the key {!r}, which this model needs.'.format(key))
            GPregressors = GPregressors[key]
        # Parameter values given as single numbers are one sample of the posterior. Evaluated as such, they go through the
        # same path as samples do, which handles t, return_err and return_components. (Before 2.2.11, single values
        # silently ignored t.)
        if parameter_values is not None and len(parameter_values) > 0:
            first = next(iter(parameter_values.values()))
            if not isinstance(first, np.ndarray):
                parameter_values = {name: np.atleast_1d(np.asarray(value, dtype=float)) for name, value in parameter_values.items()}
        if evaluate_transit:
            if self.modeltype != 'lc':
                raise Exception(
                    "Trying to evaluate a transit (evaluate_transit = True) in a non-lightcurve model is not allowed."
                )

            # Save LM and GP booleans, turn them off:
            true_lm_boolean = self.lm_boolean[instrument]
            self.lm_boolean[instrument] = False
            if self.global_model:
                true_gp_boolean = self.dictionary['global_model']['GPDetrend']
                self.dictionary['global_model']['GPDetrend'] = False
            else:
                true_gp_boolean = self.dictionary[instrument]['GPDetrend']
                self.dictionary[instrument]['GPDetrend'] = False

        # If no instrument is given, assume user wants a global model evaluation:
        if instrument is None:
            if not self.global_model:
                raise Exception(
                    "Input error: an instrument has to be defined for non-global models in order to evaluate the model."
                )
            if t is not None:
                raise ValueError('Give an instrument to evaluate a global model at new times (t): each instrument has '
                                 'its own deterministic model (offsets, dilution, limb darkening), so the model at new '
                                 'times is only defined for one of them.')

        if self.modeltype == 'lc':

            # (Every instrument of a global model when no instrument is given: before 2.2.11, this read dictionary[None].)
            for instrument_name in (self.inames if instrument is None else [instrument]):
                nresampling = self.dictionary[instrument_name].get('nresampling')
                etresampling = self.dictionary[instrument_name].get('exptimeresampling')

                if not self.dictionary[instrument_name]['TransitFitCatwoman']:

                    if self.dictionary[instrument_name]['TransitFit']:
                
                        self.model[instrument_name]['params'], [self.model[instrument_name]['m'],_] = init_batman(self.times[instrument_name], self.dictionary[instrument_name]['ldlaw'],
                                                                                                        nresampling=nresampling, etresampling=etresampling)
                    elif self.dictionary[instrument_name]['EclipseFit']:
                
                        self.model[instrument_name]['params'], [_,self.model[instrument_name]['m']] = init_batman(self.times[instrument_name], self.dictionary[instrument_name]['ldlaw'],
                                                                                                        nresampling=nresampling, etresampling=etresampling)
                    
                    elif self.dictionary[instrument_name]['TranEclFit']:
                
                        self.model[instrument_name]['params'], self.model[instrument_name]['m'] = init_batman(self.times[instrument_name], self.dictionary[instrument_name]['ldlaw'],
                                                                                                        nresampling=nresampling, etresampling=etresampling)
                else:
                    self.model[instrument_name]['params'], self.model[instrument_name]['m'] = init_catwoman(self.times[instrument_name], self.dictionary[instrument_name]['ldlaw'],
                                                                                                    nresampling=nresampling, etresampling=etresampling,
                                                                                                            eclipse=self.dictionary[instrument_name]['TranEclFit'])


        # Save the original inames in the case of non-global models, and set self.inames to the input model. This is because if the model
        # is not global, in general we don't care about generating the models for the other instruments (and in the lightcurve and RV evaluation part,
        # self.inames is used to iterate through the instruments one wants to evaluate the model):

        if not self.global_model:
            original_inames = copy.deepcopy(self.inames)
            self.inames = [instrument]
            instruments = self.dictionary.keys()
        else:
            instruments = self.inames
        # Check if user gave input parameter_values dictionary. If that's the case, generate again the
        # full lightcurve/rv model:
        if parameter_values is not None:
            # If return_components, generate the components dictionary:
            if return_components:
                self.log_like_calc = False
                components = {}
            # Now, consider two possible cases. If the user is giving a parameter_values where the dictionary contains *arrays* of values
            # in it, then iterate through all the values in order to calculate the median model. If the dictionary contains only individual
            # values, evaluate the model only at those values:
            parameters = list(self.priors.keys())
            input_parameters = list(parameter_values.keys())
            if type(parameter_values[input_parameters[0]]) is np.ndarray:
                # To generate a median model first generate an output_model_samples array that will save the model at each evaluation. This will
                # save nsamples samples of the posterior model. If all_samples = True, all samples from the posterior are used for the evaluated model
                # (this is slower, but user might not care). First create idx_samples, which will save the indexes of the samples:
                nsampled = len(parameter_values[input_parameters[0]])
                if all_samples:
                    nsamples = nsampled
                    idx_samples = np.arange(nsamples)
                else:
                    # With fewer samples than nsamples, use them all. (Before 2.2.11, nsamples rows were allocated and only
                    # nsampled were filled, so the median and intervals included rows of zeros.)
                    nsamples = min(nsamples, nsampled)
                    idx_samples = np.random.choice(np.arange(nsampled), nsamples, replace=False)
                    idx_samples = idx_samples[np.argsort(idx_samples)]

                # Create the output_model arrays: these will save on each iteration the full model (lc/rv + GP, output_model_samples), 
                # the GP-only model (GP, output_modelGP_samples) and the lc/rv-only model (lc/rv, output_modelDET_samples) --- the latter ones 
                # will make sense only if there is a GP model. If not, it will be a zero-array throughout the evaluation process:
                if t is None:
                    # If user did not give input times, then output samples follow the times on which the model was fitted:
                    if self.global_model:
                        output_model_samples = np.zeros(
                            [nsamples, self.ndatapoints_all_instruments])
                    else:
                        output_model_samples = np.zeros([
                            nsamples,
                            self.ndatapoints_per_instrument[instrument]
                        ])
                else:
                    # If user gave input times (usually extrapolating from the times the model was fitted on), then
                    # save the number of points in this input array:
                    nt = len(t)
                    # And modify the length of the output samples, which will now be a matrix with dimensions (number of samples, input times):
                    output_model_samples = np.zeros([nsamples, nt])
                    # Every instrument is evaluated at all the input times (photometry and RVs alike):
                    dummy_indexes = np.arange(nt)
                    original_instrument_indexes = copy.deepcopy(self.instrument_indexes)
                    if self.global_model:
                        # If model is global, it means there is an underlying global noise model, so we have to evaluate the model in *all* the instruments
                        # because the GP component is only extractable once we have the full residuals. Because of this, we generate dictionaries that save
                        # the original number of datapoints for each instrument and the original times of each instrument. This is useful because later we
                        # will switch back and forth from the original times (to evaluate the model and get the residuals) to the input times (to generate
                        # predictions):
                        nt_original, original_instrument_times = {}, {}
                        for ginstrument in instruments:
                            nt_original[ginstrument] = len(
                                self.times[ginstrument])
                            original_instrument_times[ginstrument] = copy.deepcopy(
                                self.times[ginstrument])
                    else:
                        # If model is not global, we don't care about generating the model for all the instruments --- we do it only for the instrument
                        # of interest. In this case, the nt_original and original_instrument_times are not dictionaries but "simple" arrays saving the
                        # number of datapoints for that instrument and the times for that instrument.
                        nt_original = len(self.times[instrument])
                        original_instrument_times = copy.deepcopy(
                            self.times[instrument])
                    if self.modeltype == 'lc':
                        # If we are trying to evaluate a lightcurve mode then, again what we do will depend depending if this is a global model or not. In both,
                        # the idea is to save the lightcurve generating objects both using the input times and the original times:
                        if self.global_model:
                            # If global model, then iterate through all the instruments of the fit. If the TransitFit or TransitFitCatwoman is true,
                            # then generate the model-generating objects for those instruments using both the input times and the model-fit times. Save
                            # those in dictionaries:
                            # (One dictionary for all instruments: these were reset for each instrument before 2.2.11.)
                            supersample_params, supersample_m = {}, {}
                            sample_params, sample_m = {}, {}
                            for ginstrument in instruments:

                                if self.dictionary[ginstrument]['TransitFit'] or self.dictionary[ginstrument]['TransitFitCatwoman'] or self.dictionary[ginstrument]['EclipseFit'] or self.dictionary[ginstrument]['TranEclFit']:
    
                                    nresampling = self.dictionary[ginstrument].get('nresampling')
                                    etresampling = self.dictionary[ginstrument].get('exptimeresampling')
            
                                    if not self.dictionary[ginstrument]['TransitFitCatwoman']:
                
                                        if self.dictionary[ginstrument]['TransitFit']:
                
                                            supersample_params[ginstrument],[supersample_m[ginstrument],_] = init_batman(t, self.dictionary[ginstrument]['ldlaw'],
                                                                                                                         nresampling=nresampling, etresampling=etresampling)
                                            sample_params[ginstrument],[sample_m[ginstrument],_] = init_batman(self.times[ginstrument], self.dictionary[ginstrument]['ldlaw'],
                                                                                                               nresampling=nresampling, etresampling=etresampling)
                    
                                        elif self.dictionary[ginstrument]['EclipseFit']:
                        
                                            supersample_params[ginstrument],[_,supersample_m[ginstrument]] = init_batman(t, self.dictionary[ginstrument]['ldlaw'],
                                                                                                                         nresampling=nresampling, etresampling=etresampling)
                                            sample_params[ginstrument],[_,sample_m[ginstrument]] = init_batman(self.times[ginstrument], self.dictionary[ginstrument]['ldlaw'],
                                                                                                               nresampling=nresampling, etresampling=etresampling)
                            
                                        elif self.dictionary[ginstrument]['TranEclFit']:
                                
                                            supersample_params[ginstrument],supersample_m[ginstrument] = init_batman(t, self.dictionary[ginstrument]['ldlaw'],
                                                                                                                     nresampling=nresampling, etresampling=etresampling)
                                            sample_params[ginstrument],sample_m[ginstrument] = init_batman(self.times[ginstrument], self.dictionary[ginstrument]['ldlaw'],
                                                                                                           nresampling=nresampling, etresampling=etresampling)                     
                        

                                    else:
                                        supersample_params[ginstrument],supersample_m[ginstrument] = init_catwoman(t, self.dictionary[ginstrument]['ldlaw'],
                                                                                                                   nresampling=nresampling, etresampling=etresampling,
                                                                                                                   eclipse=self.dictionary[ginstrument]['TranEclFit'])
                                        sample_params[ginstrument],sample_m[ginstrument] = init_catwoman(self.times[ginstrument], self.dictionary[ginstrument]['ldlaw'],
                                                                                                         nresampling=nresampling, etresampling=etresampling,
                                                                                                         eclipse=self.dictionary[ginstrument]['TranEclFit'])
                        else:
                            # If model is not global, the variables saved are not dictionaries but simply the objects, as we are just going to evaluate the
                            # model for one dataset (the one of the input instrument):

                            if self.dictionary[instrument]['TransitFit'] or self.dictionary[instrument]['TransitFitCatwoman'] or self.dictionary[instrument]['EclipseFit'] or self.dictionary[instrument]['TranEclFit']:
    
                                nresampling = self.dictionary[instrument].get('nresampling')
                                etresampling = self.dictionary[instrument].get('exptimeresampling')
        
                                if not self.dictionary[instrument]['TransitFitCatwoman']:
            
                                    if self.dictionary[instrument]['TransitFit']:

                                        supersample_params,[supersample_m,_] = init_batman(t, self.dictionary[instrument]['ldlaw'],
                                                                                           nresampling=nresampling, etresampling=etresampling)

                                        sample_params,[sample_m,_] = init_batman(self.times[instrument], self.dictionary[instrument]['ldlaw'],
                                                                                 nresampling=nresampling, etresampling=etresampling)
                    
                                    elif self.dictionary[instrument]['EclipseFit']:

                                         supersample_params,[_,supersample_m] = init_batman(t, self.dictionary[instrument]['ldlaw'],
                                                                                            nresampling=nresampling, etresampling=etresampling)

                                         sample_params,[_,sample_m] = init_batman(self.times[instrument], self.dictionary[instrument]['ldlaw'],
                                                                                  nresampling=nresampling, etresampling=etresampling)
                            
                                    elif self.dictionary[instrument]['TranEclFit']:

                                        supersample_params,supersample_m = init_batman(t, self.dictionary[instrument]['ldlaw'],
                                                                                       nresampling=nresampling, etresampling=etresampling)

                                        sample_params,sample_m = init_batman(self.times[instrument], self.dictionary[instrument]['ldlaw'],
                                                                             nresampling=nresampling, etresampling=etresampling)

                                else:
                                    supersample_params,supersample_m = init_catwoman(t, self.dictionary[instrument]['ldlaw'],
                                                                                     nresampling=nresampling, etresampling=etresampling,
                                                                                     eclipse=self.dictionary[instrument]['TranEclFit'])
                                    sample_params,sample_m = init_catwoman(self.times[instrument], self.dictionary[instrument]['ldlaw'],
                                                                           nresampling=nresampling, etresampling=etresampling,
                                                                           eclipse=self.dictionary[instrument]['TranEclFit'])

                    else:
                        # If we are trying to evaluate radial-velocities, we don't need to generate objects because radvel receives the times as inputs
                        # on each call. In this case then we save the original times (self.t has *all* the times of all the instruments) and instrument
                        # indexes (remember self.t[self.instrument_indexes[yourinstrument]] returns the times of yourinstrument):
                        original_t = copy.deepcopy(self.t)
                        if self.global_model:
                            # If global model, copy all the possible instrument indexes to the original_instrument_indexes:
                            original_instrument_indexes = copy.deepcopy(self.instrument_indexes)
                        else:
                            # If not global, assume indexes for selected instrument are all the user-inputted t's. Also, save only the instrument
                            # indexes corresponding to the instrument of interest. The others don't matter so we don't save them:
                            original_instrument_index = self.instrument_indexes[
                                instrument]
                        dummy_indexes = np.arange(len(t))
                # Fill the components dictionary in case return_components is true; use the output_model_samples for the size of each component array.
                # If global model, and the model being evaluated is a lightcurve, remember to give back one planet component per instrument because
                # each instrument might have different limb-darkening laws. To this, end, in that case, the components['p'+str(i)] dictionary is, itself,
                # a dictionary. Same thing for the components['transit'] dictionary:
                if return_components:
                    for i in self.numbering:
                        if self.global_model and self.modeltype == 'lc':
                            # Each instrument's array is sized at the first sample (instruments have different lengths):
                            components['p' + str(i)] = {}
                            for ginstrument in instruments:
                                components['p' + str(i)][ginstrument] = None
                        else:
                            components['p' + str(i)] = np.zeros(
                                output_model_samples.shape)
                    if self.global_model:
                        components['lm'] = {}
                        for ginstrument in instruments:
                            components['lm'][ginstrument] = None
                    else:
                        components['lm'] = np.zeros(output_model_samples.shape)
                    if self.modeltype == 'lc':
                        if self.global_model:
                            components['transit'] = {}
                            for ginstrument in instruments:
                                components['transit'][ginstrument] = None
                        else:
                            components['transit'] = np.zeros(
                                output_model_samples.shape)
                    else:

                        components['keplerian'] = np.zeros(output_model_samples.shape)
                        components['trend'] = np.zeros(output_model_samples.shape)

                        if self.global_model:
                            components['mu'] = {}
                            for ginstrument in instruments:
                                components['mu'][ginstrument] = np.zeros(
                                    output_model_samples.shape[0])
                        else:
                            components['mu'] = np.zeros(
                                output_model_samples.shape[0])

                # IF GP detrend, there is an underlying GP being applied. Generate arrays that will save the GP and deterministic component:
                if self.global_model:
                    if self.dictionary['global_model']['GPDetrend']:
                        output_modelGP_samples = copy.deepcopy(output_model_samples)
                        output_modelDET_samples = copy.deepcopy(output_model_samples)
                else:
                    if self.dictionary[instrument]['GPDetrend']:
                        output_modelGP_samples = copy.deepcopy(output_model_samples)
                        output_modelDET_samples = copy.deepcopy(output_model_samples)

                # Create dictionary that saves the current parameter_values to evaluate:
                current_parameter_values = dict.fromkeys(parameters)

                # Having defined everything, we now finally start evaluation the model. First go through all parameters in the prior; fix the ones
                # which are fixed:
                for parameter in parameters:
                    if self.priors[parameter]['distribution'] == 'fixed':

                        current_parameter_values[parameter] = self.priors[parameter]['hyperparameters']

                # If extrapolating the model, save the current GPregressors and current linear
                # regressors. Save the input GPRegressors to the self.dictionary. Note this is done because
                # we won't be evaluating the likelihood on each iteration, so we don't need the original GP Regressors,
                # but only the input ones ad the residuals are generated deterministically. These residuals are passed
                # to the GP objet to generate samples from the GP. This latter is not true for the linear model, because it
                # is a determinisitc model an needs to be evaluated on each iteration on both the input regressors of the
                # fit (to generate the residuals) and on the input regressors to this function (to generate predictions):
                if t is not None:
                    if self.global_model:
                        original_lm_arguments = copy.deepcopy(self.lm_arguments)
                        if self.dictionary['global_model']['GPDetrend']:
                            self.dictionary['global_model'][
                                'noise_model'].X = GPregressors
                            if GPregressors is None:
                                raise Exception(
                                    "\t Gobal model has a GP, and requires a GPregressors to be inputted to be evaluated."
                                )
                    else:
                        if self.dictionary[instrument]['GPDetrend']:
                            self.dictionary[instrument][
                                'noise_model'].X = GPregressors
                            if GPregressors is None:
                                raise Exception(
                                    "\t Model for instrument " + instrument +
                                    " has a GP, and requires a GPregressors to be inputted to be evaluated."
                                )
                        if self.lm_boolean[instrument]:
                            original_lm_arguments = copy.deepcopy(
                                self.lm_arguments[instrument])

                    # The same for the regressor of the instrument's non-linear function, which only photometry has:
                    if self.modeltype == 'lc' and self.nlm_boolean[instrument]:
                        original_non_linear_functions = self.non_linear_functions
                        if non_linear_regressors is None:
                            regressor = self.non_linear_functions[instrument]['regressor']
                            if not (isinstance(regressor, np.ndarray) and np.array_equal(regressor, self.times[instrument])):
                                raise ValueError('The non-linear function of instrument ' + instrument + ' needs its regressor at the '
                                                 'input times: give it as non_linear_regressors.')
                            non_linear_regressors = t
                        input_non_linear_functions = dict(self.non_linear_functions)
                        input_non_linear_functions[instrument] = dict(self.non_linear_functions[instrument],
                                                                      regressor=non_linear_regressors)

                # Now iterate through all samples:
                counter = 0
                for i in idx_samples:
                    # Get parameters for the i-th sample:
                    for parameter in input_parameters:
                        # Populate the current parameter_values
                        current_parameter_values[parameter] = parameter_values[
                            parameter][i]

                    # Evaluate rv/lightcurve at the current parameter values, calculate residuals, save them:
                    if self.modeltype == 'lc':
                        self.generate_lc_model(current_parameter_values,
                                               evaluate_lc=True)
                    else:
                        self.generate_rv_model(current_parameter_values,
                                               evaluate_global_errors=True)

                    # Save residuals (and global errors, in the case of global models):
                    if self.global_model:
                        self.residuals = self.y - self.model['global']
                        self.variances = self.model['global_variances']
                    else:
                        self.residuals = self.data[instrument] - self.model[
                            instrument]['deterministic']

                    # If extrapolating (t is not None), evaluate the extrapolated model with a lightcurve/rv model
                    # considering the input times and not the current dataset times:
                    if t is not None:
                        if self.modeltype == 'lc':
                            if self.nlm_boolean[instrument]:
                                self.non_linear_functions = input_non_linear_functions
                            if self.global_model:
                                # If global model, set all super-sample objects to evaluate at the input times:
                                for ginstrument in instruments:

                                    if self.dictionary[ginstrument]['TransitFit'] or self.dictionary[ginstrument]['TransitFitCatwoman'] or self.dictionary[ginstrument]['EclipseFit'] or self.dictionary[ginstrument]['TranEclFit']:
                                        self.model[ginstrument]['params'], self.model[ginstrument]['m'] = supersample_params[ginstrument],supersample_m[ginstrument]

                                    if self.lm_boolean[ginstrument]:
                                        self.lm_arguments[
                                            ginstrument] = LMregressors[
                                                ginstrument]
                                    self.model[ginstrument]['ones'] = np.ones(
                                        nt)
                                    self.ndatapoints_per_instrument[
                                        ginstrument] = nt
                                    self.instrument_indexes[
                                        ginstrument] = dummy_indexes
                                    self.times[ginstrument] = t
                                # As for RVs, the global model at the input times:
                                self.model['global'] = np.ones(nt)
                                original_inames = copy.deepcopy(self.inames)
                                self.inames = [instrument]
                                self.generate_lc_model(
                                    current_parameter_values,
                                    evaluate_global_errors=False,
                                    evaluate_lc=True)
                                self.inames = original_inames
                            else:
                                # If not, set them only for the instrument of interest:

                                if self.dictionary[instrument]['TransitFit'] or self.dictionary[instrument]['TransitFitCatwoman'] or self.dictionary[instrument]['EclipseFit'] or self.dictionary[instrument]['TranEclFit']:
                                    self.model[instrument]['params'], self.model[instrument]['m'] = supersample_params,supersample_m

                                if self.lm_boolean[instrument]:
                                    self.lm_arguments[instrument] = LMregressors
                                self.model[instrument]['ones'] = np.ones(nt)
                                self.ndatapoints_per_instrument[instrument] = nt
                                self.times[instrument] = t
                                # Generate lightcurve model:

                                self.generate_lc_model(
                                    current_parameter_values,
                                    evaluate_global_errors=False,
                                    evaluate_lc=True)

                        else:
                            # As with the lc case, RV model set-up depends on whether the model is global or not:
                            self.t = t
                            if self.global_model:
                                # If global, in the model evaluation part (generate_rv_model function), the model for each instrument is evaluated at
                                # certain indexes self.instrument_indexes[instrument]. We here decide that on each instrument we will evaluate the model
                                # at all the input times t (this is what the dummy_index variable does), so we fill up this dictionary with that.
                                self.model['global'] = np.ones(len(t))
                                for ginstrument in instruments:
                                    if self.lm_boolean[ginstrument]:
                                        self.lm_arguments[
                                            ginstrument] = LMregressors[
                                                ginstrument]
                                    self.times[ginstrument] = t
                                    self.instrument_indexes[
                                        ginstrument] = dummy_indexes
                                    self.ndatapoints_per_instrument[ginstrument] = nt
                                # Generate RV model only for the instrument under consideration:
                                original_inames = copy.deepcopy(self.inames)
                                self.inames = [instrument]
                                self.generate_rv_model(
                                    current_parameter_values,
                                    evaluate_global_errors=False)
                                self.inames = original_inames
                            else:
                                self.times[instrument] = t
                                self.instrument_indexes[
                                    instrument] = dummy_indexes
                                self.ndatapoints_per_instrument[instrument] = nt
                                if self.lm_boolean[instrument]:
                                    self.lm_arguments[instrument] = LMregressors
                                # Generate RV model:
                                self.generate_rv_model(
                                    current_parameter_values,
                                    evaluate_global_errors=False)

                    if self.global_model:
                        if self.dictionary['global_model']['GPDetrend']:
                            output_modelDET_samples[counter,:], output_modelGP_samples[counter,:], output_model_samples[counter,:] = \
                                                                     self.get_GP_plus_deterministic_model(current_parameter_values, \
                                                                                                             instrument = instrument)
                        else:
                            output_model_samples[counter,:] = self.get_GP_plus_deterministic_model(current_parameter_values, \
                                                                                                  instrument = instrument)
                    else:
                        if self.dictionary[instrument]['GPDetrend']:
                            output_modelDET_samples[counter,:], output_modelGP_samples[counter,:], output_model_samples[counter,:] = \
                                                                     self.get_GP_plus_deterministic_model(current_parameter_values, \
                                                                                                             instrument = instrument)
                        else:
                            output_model_samples[counter,:] = self.get_GP_plus_deterministic_model(current_parameter_values, \
                                                                                                  instrument = instrument)

                    # Now, if user wants component back, again all depends if global model is on or not but only for the lightcurves
                    # (which depend on limb-darkening). For the RVs it doesn't matter except for 'mu' (the systemic velocity), which
                    # for global models is actually a dictionary:
                    if return_components:
                        if self.modeltype == 'lc':
                            if self.global_model:
                                # If it is, then the components['p'+str(i)] dictionary will have to be a dictionary on itself,
                                # such that we return the global transit model for each of the instruments. Same thing for the
                                # components['transit'] dictionary.
                                for ginstrument in instruments:
                                    transit = 0.
                                    for i in self.numbering:
                                        # (An instrument without a transit or eclipse has no planet models: ones.)
                                        planet = self.model[ginstrument].get('p' + str(i), self.model[ginstrument]['ones'])
                                        if components['p' + str(i)][ginstrument] is None:
                                            components['p' + str(i)][ginstrument] = np.zeros([len(output_model_samples), len(planet)])
                                        components['p' + str(i)][ginstrument][counter, :] = planet
                                        transit += planet - 1.
                                    if components['transit'][ginstrument] is None:
                                        components['transit'][ginstrument] = np.zeros([len(output_model_samples), np.size(transit)])
                                    components['transit'][ginstrument][counter, :] = 1. + transit
                            else:
                                transit = 0.
                                for i in self.numbering:
                                    # (An instrument without a transit or eclipse has no planet models: ones.)
                                    components['p' + str(i)][counter, :] = self.model[instrument].get('p' + str(i), 1.)
                                    transit += (
                                        components['p' + str(i)][counter, :] -
                                        1.)
                                components['transit'][counter, :] = 1. + transit
                        else:
                          
                            # The RV model arrays hold every instrument's times (or the input times): keep this instrument's,
                            # unless the model is global (whose evaluate returns every instrument):
                            rows = slice(None) if self.global_model else self.instrument_indexes[instrument]
                            for i in self.numbering:

                                components['p'+str(i)][counter,:] = self.model['p'+str(i)][rows]
                                
                            components['trend'][counter,:] = (self.model['Keplerian+Trend'] - self.model['Keplerian'])[rows]
                            components['keplerian'][counter,:] = self.model['Keplerian'][rows]

                            if self.global_model:
                                for ginstrument in instruments:
                                    components['mu'][ginstrument][
                                        counter] = current_parameter_values[
                                            'mu_' + ginstrument]
                            else:
                                components['mu'][
                                    counter] = current_parameter_values[
                                        'mu_' + instrument]
                        if self.global_model:
                            for ginstrument in instruments:
                                if self.lm_boolean[ginstrument]:
                                    if components['lm'][ginstrument] is None:
                                        components['lm'][ginstrument] = np.zeros([len(output_model_samples),
                                                                                  len(self.model[ginstrument]['LM'])])
                                    components['lm'][ginstrument][counter, :] = self.model[ginstrument]['LM']
                        else:
                            if self.lm_boolean[instrument]:
                                components['lm'][
                                    counter, :] = self.model[instrument]['LM']

                    # Rollback in case t is not None:
                    if t is not None:
                        if self.modeltype == 'lc' and self.nlm_boolean[instrument]:
                            self.non_linear_functions = original_non_linear_functions
                        if self.global_model:

                            self.instrument_indexes = copy.deepcopy(original_instrument_indexes)

                            for ginstrument in instruments:
                                self.times[
                                    ginstrument] = original_instrument_times[
                                        ginstrument]
                                if self.modeltype == 'lc':

                                    if self.dictionary[ginstrument]['TransitFit'] or self.dictionary[ginstrument]['TransitFitCatwoman'] or self.dictionary[ginstrument]['EclipseFit'] or self.dictionary[ginstrument]['TranEclFit']:
                                        self.model[ginstrument]['params'], self.model[ginstrument]['m'] = sample_params[ginstrument],sample_m[ginstrument]

                                    self.model[ginstrument]['ones'] = np.ones(
                                        nt_original[ginstrument])
                                else:
                                    self.t = original_t
                                    self.model['global'] = np.ones(
                                        len(original_t))
                                # The data's linear regressors (photometry and RVs alike):
                                if self.lm_boolean[ginstrument]:
                                    self.lm_arguments[ginstrument] = original_lm_arguments[ginstrument]
                                self.ndatapoints_per_instrument[
                                    ginstrument] = nt_original[ginstrument]
                            if self.modeltype == 'lc':
                                # Back to the global model at the data times (set to the input times above):
                                self.model['global'] = np.ones(len(self.t))
                        else:
                            self.times[instrument] = original_instrument_times
                            if self.modeltype == 'lc':

                                if self.dictionary[instrument]['TransitFit'] or self.dictionary[instrument]['EclipseFit'] or self.dictionary[instrument]['TranEclFit']:
                                    self.model[instrument]['params'], self.model[instrument]['m'] = sample_params,sample_m

                                self.model[instrument]['ones'] = np.ones(
                                    nt_original)
                            else:
                                self.t = original_t

                                self.instrument_indexes[instrument] = original_instrument_index
                                
                            self.ndatapoints_per_instrument[instrument] = nt_original
                            # The data's linear regressors (photometry and RVs alike):
                            if self.lm_boolean[instrument]:
                                self.lm_arguments[instrument] = original_lm_arguments

                    counter += 1
                # If return_error is on, return upper and lower sigma (alpha x 100% CI) of the model(s):
                if return_err:
                    m_output_model, u_output_model, l_output_model = np.zeros(output_model_samples.shape[1]),\
                                                                     np.zeros(output_model_samples.shape[1]),\
                                                                     np.zeros(output_model_samples.shape[1])
                    if self.global_model:
                        if self.dictionary['global_model']['GPDetrend']:
                            mDET_output_model, uDET_output_model, lDET_output_model = np.copy(m_output_model), np.copy(u_output_model), \
                                                                                   np.copy(l_output_model)

                            mGP_output_model, uGP_output_model, lGP_output_model = np.copy(m_output_model), np.copy(u_output_model), \
                                                                                   np.copy(l_output_model)
                        for i in range(output_model_samples.shape[1]):
                            m_output_model[i], u_output_model[
                                i], l_output_model[i] = get_quantiles(
                                    output_model_samples[:, i], alpha=alpha)
                            if self.dictionary['global_model']['GPDetrend']:
                                mDET_output_model[i], uDET_output_model[
                                    i], lDET_output_model[i] = get_quantiles(
                                        output_modelDET_samples[:, i],
                                        alpha=alpha)
                                mGP_output_model[i], uGP_output_model[
                                    i], lGP_output_model[i] = get_quantiles(
                                        output_modelGP_samples[:, i],
                                        alpha=alpha)
                        if self.dictionary['global_model']['GPDetrend']:
                            self.model['deterministic'], self.model[
                                'GP'] = mDET_output_model, mGP_output_model
                            self.model['deterministic_uerror'], self.model[
                                'GP_uerror'] = uDET_output_model, uGP_output_model
                            self.model['deterministic_lerror'], self.model[
                                'GP_lerror'] = lDET_output_model, lGP_output_model
                    else:
                        if self.dictionary[instrument]['GPDetrend']:
                            mDET_output_model, uDET_output_model, lDET_output_model = np.copy(m_output_model), np.copy(u_output_model), \
                                                                                   np.copy(l_output_model)

                            mGP_output_model, uGP_output_model, lGP_output_model = np.copy(m_output_model), np.copy(u_output_model), \
                                                                                   np.copy(l_output_model)
                        for i in range(output_model_samples.shape[1]):
                          
                            m_output_model[i], u_output_model[
                                i], l_output_model[i] = get_quantiles(
                                    output_model_samples[:, i], alpha=alpha)
                            
                            if self.dictionary[instrument]['GPDetrend']:

                                mDET_output_model[i], uDET_output_model[i], lDET_output_model[i] = get_quantiles(output_modelDET_samples[:,i], alpha = alpha)
                                mGP_output_model[i], uGP_output_model[i], lGP_output_model[i] = get_quantiles(output_modelGP_samples[:,i], alpha = alpha)
                                
                        if self.dictionary[instrument]['GPDetrend']:
                          
                            self.model[instrument]['deterministic'], self.model[instrument]['GP'] = mDET_output_model, mGP_output_model
                            self.model[instrument]['deterministic_uerror'], self.model[instrument]['GP_uerror'] = uDET_output_model, uGP_output_model
                            self.model[instrument]['deterministic_lerror'], self.model[instrument]['GP_lerror'] = lDET_output_model, lGP_output_model

                else:
                    output_model = np.nanmedian(output_model_samples, axis=0)
                    if self.global_model:
                        if self.dictionary['global_model']['GPDetrend']:
                            self.model['deterministic'], self.model['GP'] = np.nanmedian(output_modelDET_samples,axis=0), \
                                                                            np.nanmedian(output_modelGP_samples,axis=0)
                    else:
                        if self.dictionary[instrument]['GPDetrend']:
                            self.model[instrument]['deterministic'], self.model[instrument]['GP'] = np.nanmedian(output_modelDET_samples,axis=0), \
                                                                                          np.nanmedian(output_modelGP_samples,axis=0)

                # If return_components is true, generate the median models for each part of the full model:
                if return_components:

                    if self.modeltype == 'lc':
                      
                        if self.global_model:
                          
                            for k in components.keys():
                                for ginstrument in instruments:
                                    if components[k][ginstrument] is not None:
                                        components[k][ginstrument] = np.median(components[k][ginstrument],axis=0)
                                    
                        else:
                          
                            for k in components.keys():
                                components[k] = np.median(components[k],axis=0)
                    else:
                      
                        for i in self.numbering:
                            components['p'+str(i)] = np.median(components['p'+str(i)], axis = 0)
                            
                        # (Before 2.2.11, the linear model was returned at every sample, not its median.)
                        if self.global_model:
                            for ginstrument in instruments:
                                if components['lm'][ginstrument] is not None:
                                    components['lm'][ginstrument] = np.median(components['lm'][ginstrument], axis = 0)
                        else:
                            components['lm'] = np.median(components['lm'], axis = 0)

                        components['trend'] = np.median(components['trend'], axis = 0)
                        components['keplerian'] = np.median(components['keplerian'], axis = 0)

                        if self.global_model:
                            for ginstrument in instruments:
                                components['mu'][ginstrument] = np.median(components['mu'][ginstrument])

                        else:
                            components['mu'] = np.median(components['mu'],
                                                             axis=0)
            else:
              
                if self.modeltype == 'lc':
                    self.generate_lc_model(parameter_values, evaluate_lc=True)
                else:
                    self.generate_rv_model(parameter_values)

                if self.global_model:
                    self.residuals = self.y - self.model['global']
                    self.variances = self.model['global_variances']
                    if self.dictionary['global_model']['GPDetrend']:
                        self.model['deterministic'], self.model[
                            'GP'], output_model = self.get_GP_plus_deterministic_model(
                                parameter_values)
                    else:
                        output_model = self.get_GP_plus_deterministic_model(
                            parameter_values)
                    if return_components:
                        if self.modeltype == 'lc':
                            for ginstrument in instruments:
                                transit = 0.
                                for i in self.numbering:
                                    components['p' + str(i)][
                                        ginstrument] = self.model[ginstrument][
                                            'p' + str(i)]
                                    transit += (
                                        components['p' + str(i)][ginstrument] -
                                        1.)
                                components['transit'][
                                    ginstrument] = 1. + transit
                        else:
                            for i in self.numbering:
                                components['p' + str(i)] = self.model['p' +
                                                                      str(i)]
                            components['trend'] = self.model[
                                'Keplerian+Trend'] - self.model['Keplerian']
                            components['keplerian'] = self.model['Keplerian']
                            for ginstrument in instruments:
                                components['mu'][
                                    ginstrument] = parameter_values['mu_' +
                                                                    instrument]
                        for ginstrument in instruments:
                            if self.lm_boolean[ginstrument]:
                                components['lm'][ginstrument] = self.model[
                                    ginstrument]['LM']
                else:
                    self.residuals = self.data[instrument] - self.model[
                        instrument]['deterministic']
                    if self.dictionary[instrument]['GPDetrend']:
                        self.model['deterministic'], self.model[
                            'GP'], output_model = self.get_GP_plus_deterministic_model(
                                parameter_values, instrument=instrument)
                    else:
                        output_model = self.get_GP_plus_deterministic_model(
                            parameter_values, instrument=instrument)
                    if return_components:
                        if self.modeltype == 'lc':

                            transit = 0.
                            for i in self.numbering:
                                components['p' +
                                           str(i)] = self.model[instrument][
                                               'p' + str(i)]
                                transit += (components['p' + str(i)] - 1.)
                            components['transit'] = 1. + transit
                        else:
                            for i in self.numbering:
                                components['p' + str(i)] = self.model['p' +
                                                                      str(i)]
                            components['trend'] = self.model[
                                'Keplerian+Trend'] - self.model['Keplerian']
                            components['keplerian'] = self.model['Keplerian']
                            components['mu'] = parameter_values['mu_' +
                                                                instrument]
                        if self.lm_boolean[instrument]:
                            components['lm'] = self.model[instrument]['LM']
        else:

            x = self.evaluate_model(instrument = instrument, parameter_values = self.posteriors, all_samples = all_samples,
                                              nsamples = nsamples, return_samples = return_samples, t = t, GPregressors = GPregressors,
                                              LMregressors = LMregressors, return_err = return_err, return_components = return_components, alpha = alpha,
                                              evaluate_transit = evaluate_transit, non_linear_regressors = non_linear_regressors)
            
            if return_samples:
                if return_err:
                    if return_components:
                        output_model_samples, m_output_model, u_output_model, l_output_model, components = x
                    else:
                        output_model_samples, m_output_model, u_output_model, l_output_model = x
                else:
                    if return_components:
                        output_model_samples, output_model, components = x
                    else:
                        output_model_samples, output_model = x
            else:
                if return_err:
                    if return_components:
                        m_output_model, u_output_model, l_output_model, components = x
                    else:
                        m_output_model, u_output_model, l_output_model = x
                else:
                    if return_components:
                        output_model, components = x
                    else:
                        output_model = x

        if not self.global_model:

            # Return original inames back in case of non-global models:
            self.inames = original_inames

        else:
                
            if t is not None and self.dictionary['global_model']['GPDetrend']:
            
                # Return GP regressors back:
                self.dictionary['global_model']['noise_model'].X = self.original_GPregressors

        if evaluate_transit:
            # Turn LM and GPs back on:
            self.lm_boolean[instrument] = true_lm_boolean
            if self.global_model:
                self.dictionary['global_model']['GPDetrend'] = true_gp_boolean
            else:
                self.dictionary[instrument]['GPDetrend'] = true_gp_boolean

        if return_samples:
            if return_err:
                if return_components:
                    return output_model_samples, m_output_model, u_output_model, l_output_model, components
                else:
                    return output_model_samples, m_output_model, u_output_model, l_output_model
            else:
                if return_components:
                    return output_model_samples, output_model, components
                else:
                    return output_model_samples, output_model
        else:
            if return_err:
                if return_components:
                    return m_output_model, u_output_model, l_output_model, components
                else:
                    return m_output_model, u_output_model, l_output_model
            else:
                if return_components:
                    return output_model, components
                else:
                    return output_model

    def _ephemeris_from_transit_times(self, i, parameter_values):
        """
        ``t0, P`` of planet ``i`` when its transit times are the parameters (``T_p1_instrument_n``): the intercept and slope of the
        least-squares line through them. The transit times in ``parameter_values`` can be numbers or arrays with their samples.
        """
        all_Ts, all_ns = [], []

        for instrument in self.inames:

            for transit_number in self.dictionary[instrument]['TTVs'][int(i)]['transit_number']:

                all_Ts.append(parameter_values['T_p' + str(i) + '_' + instrument + '_' + str(transit_number)])
                all_ns.append(transit_number)

        # (One row per sample, if there are samples.)
        all_Ts, all_ns = np.array(all_Ts, dtype=float).T, np.array(all_ns, dtype=float)

        XY, Y, X, X2 = np.sum(all_Ts * all_ns, axis=-1) / self.N_TTVs[i], np.sum(all_Ts, axis=-1) / self.N_TTVs[i], \
                       np.sum(all_ns) / self.N_TTVs[i], np.sum(all_ns**2) / self.N_TTVs[i]

        # Slope and intercept:
        P = (XY - X * Y) / (X2 - (X**2))
        return Y - P * X, P

    def _add_ephemerides(self, parameter_values):
        """
        A copy of ``parameter_values`` with the ``t0`` and ``P`` of the planets whose transit times are the parameters. Those of a
        planet that has both are kept.
        """
        values = dict(parameter_values)
        for i in self.numbering:
            t0, P = 't0_p' + str(i), 'P_p' + str(i)
            if self.Tparametrization[i] and not (t0 in values and P in values):
                values[t0], values[P] = self._ephemeris_from_transit_times(i, values)
        return values

    def generate_lc_model(self,
                          parameter_values,
                          evaluate_global_errors=True,
                          evaluate_lc=False):

        self.modelOK = True

        # If TTV parametrization is 'T' for planet i, store transit times. Check only if the noTflag is False (which implies
        # at least one planet uses the T-parametrization):
        if self.Tflag:

            planet_t0, planet_P = {}, {}

            for i in self.numbering:

                if self.Tparametrization[i]:

                    # If evaluate_lc flag is on, this means user is evaluating lightcurve. Here we do some tricks as to only evaluate
                    # models in the user-defined instrument (to speed up evaluation), so in that case we use the posterior t0 and P
                    # actually taken from the T-samples:
                    if not evaluate_lc:

                        planet_t0[i], planet_P[i] = self._ephemeris_from_transit_times(i, parameter_values)

                    else:

                        planet_t0[i], planet_P[i] = parameter_values['t0_p'+str(i)], parameter_values['P_p'+str(i)]

        # Start loop to populate the self.model[instrument]['deterministic_model'] array, which will host the complete lightcurve for a given
        # instrument (including flux from all the planets). Do the for loop per instrument for the parameter extraction, so in the
        # future we can do, e.g., wavelength-dependant rp/rs.
        for instrument in self.inames:

            # Set full array to ones by copying:
            self.model[instrument]['M'] = np.copy(
                self.model[instrument]['ones'])

            # If transit fit is on, then model the transit lightcurve:
            if self.dictionary[instrument]['TransitFit'] or self.dictionary[instrument]['EclipseFit'] or self.dictionary[instrument]['TranEclFit']:

                # Extract and set the limb-darkening coefficients for the instrument:
                if self.dictionary[instrument]['ldlaw'] != 'linear' and self.dictionary[instrument]['ldlaw'] != 'none':


                    if self.dictionary[instrument]['ldparametrization'] == 'kipping2013':

                        coeff1, coeff2 = reverse_ld_coeffs(self.dictionary[instrument]['ldlaw'],\
                                                           parameter_values['q1_'+self.ld_iname[instrument]],\
                                                           parameter_values['q2_'+self.ld_iname[instrument]])

                    elif self.dictionary[instrument]['ldparametrization'] == 'normal':

                        if self.dictionary[instrument]['ldlaw'] != 'nonlinear':

                            coeff1, coeff2 = parameter_values['u1_'+self.ld_iname[instrument]], \
                                             parameter_values['u2_'+self.ld_iname[instrument]]

                        else:

                            coeff1, coeff2, coeff3, coeff4 = parameter_values['c1_'+self.ld_iname[instrument]], \
                                                             parameter_values['c2_'+self.ld_iname[instrument]], \
                                                             parameter_values['c3_'+self.ld_iname[instrument]], \
                                                             parameter_values['c4_'+self.ld_iname[instrument]]

                elif self.dictionary[instrument]['ldlaw'] == 'none':

                    coeff1, coeff2 = 0.1, 0.3

                else:

                    if self.dictionary[instrument]['ldparametrization'] == 'kipping2013':

                        coeff1 = parameter_values['q1_' + self.ld_iname[instrument]]

                    elif self.dictionary[instrument]['ldparametrization'] == 'normal':

                        coeff1 = parameter_values['u1_' + self.ld_iname[instrument]]

                # First (1) check if TTV mode is activated. If it is not, simply save the sampled planet periods and time-of transit centers for check
                # in the next round of iteration (see below). If it is, depending on the parametrization, either shift the time-indexes accordingly (see below
                # comments for details).
                cP, ct0 = {}, {}
                # Times shifted by each planet's TTVs, one array per planet (before 2.2.11, a single array was overwritten by
                # every planet, so all planets took the last planet's shifts; issue #135):
                dummy_times = {}

                for i in self.numbering:

                    # Check if we will be fitting for TTVs. If not, all goes as usual. If we are, check which parametrization (dt or T):
                    if not self.dictionary[instrument]['TTVs'][i]['status']:

                        t0, P = parameter_values[
                            't0_p' + str(i)], parameter_values['P_p' + str(i)]

                        cP[i], ct0[i] = P, t0

                    else:

                        # If TTVs is on for planet i, compute the expected time of transit, and shift it. For this, use information encoded in the prior
                        # name; if, e.g., dt_p1_TESS1_-2, then n = -2 and the time of transit (with TTV) = t0 + n*P + dt_p1_TESS1_-2 in the case of the dt
                        # parametrization. In the case of the T-parametrization, the time of transit with TTV would be T_p1_TESS1_-2, and the period and t0
                        # will be derived from there from the least-squares slope and intercept, respectively, to the T's. Compute transit
                        # model assuming that time-of-transit; repeat for all the transits. Generally users will not do TTV analyses, so set this latter
                        # case to be the most common one by default in the if-statement:
                        dummy_time = dummy_times[i] = np.copy(self.times[instrument])

                        if self.dictionary[instrument]['TTVs'][i][
                                'parametrization'] == 'dt':

                            t0, P = parameter_values[
                                't0_p' + str(i)], parameter_values['P_p' +
                                                                   str(i)]

                            cP[i], ct0[i] = P, t0

                            for transit_number in self.dictionary[instrument][
                                    'TTVs'][int(i)]['transit_number']:

                                transit_time = t0 + transit_number * P + parameter_values[
                                    'dt_p' + str(i) + '_' + instrument + '_' +
                                    str(transit_number)]

                                # This implicitly sets maximum transit duration to P/2 days:
                                idx = np.where(
                                    np.abs(self.times[instrument] -
                                           transit_time) < P / 4.)[0]

                                dummy_time[idx] = self.times[instrument][
                                    idx] - parameter_values['dt_p' + str(i) +
                                                            '_' + instrument +
                                                            '_' +
                                                            str(transit_number)]

                        else:

                            t0, P = planet_t0[i], planet_P[i]

                            for transit_number in self.dictionary[instrument][
                                    'TTVs'][int(i)]['transit_number']:

                                dt = parameter_values[
                                    'T_p' + str(i) + '_' + instrument + '_' +
                                    str(transit_number)] - (t0 +
                                                            transit_number * P)

                                # This implicitly sets maximum transit duration to P/2 days:
                                idx = np.where(
                                    np.abs(self.times[instrument] -
                                           parameter_values[
                                               'T_p' + str(i) + '_' +
                                               instrument + '_' +
                                               str(transit_number)]) < P /
                                    4.)[0]

                                dummy_time[
                                    idx] = self.times[instrument][idx] - dt

                            cP[i], ct0[i] = P, t0

                # Whether there are TTVs or not, and before anything continues, check the periods are chronologically ordered (this is to avoid multiple modes
                # due to periods "jumping" between planet numbering):
                first_time = True
                for i in self.numbering:

                    if first_time:

                        ccP = cP[i]  #parameter_values['P_p'+str(i)]
                        first_time = False

                    else:

                        if ccP < cP[i]:  #parameter_values['P_p'+str(i)]:

                            ccP = cP[i]  #parameter_values['P_p'+str(i)]

                        else:

                            self.modelOK = False
                            return False

                # Once all is OK with the periods and time-of-transit centers, loop through all the planets, getting the lightcurve model for each:
                for i in self.numbering:

                    P, t0 = cP[i], ct0[i]

                    # A planet has an eclipse only if it has an fp, or one of the phase curves that define the depth of its eclipse. (Up to 2.3.0, the
                    # ones without any of them, in an instrument with the eclipse of another planet, had an eclipse of 100 ppm with
                    # light_travel_delay, and raised a KeyError without it.)
                    has_eclipse = any(instrument in inames['p' + str(i)] for inames in (self.fp_iname, self.aglambert_iname, self.kelphomo_iname,
                                                                                        self.kelpthm_iname, self.kelpinhomo_iname))

                    if self.dictionary[instrument]['EclipseFit'] and not has_eclipse:

                        # This instrument has eclipses but no transits, so there is nothing to see of this planet:
                        if not self.log_like_calc:
                            self.model[instrument]['p' + str(i)] = np.copy(self.model[instrument]['ones'])
                        continue

                    ### For instrument dependent eclipse depth:
                    ### We only want to make eclipse depth instrument depended, not the time correction factor
                    if has_eclipse:

                        ## This try and except loop is needed because even though when eclipse fit or transit-eclipse fit is enabled
                        ## it is possible that  there is no prior for fp -- this will happen when we fit Lambertian or kelp phase curve model
                        ## In that case, we will define a dummy fp value
                        try:
                            fp = parameter_values['fp_p' + str(i) + self.fp_iname['p' + str(i)][instrument]]
                        except:
                            fp = 100e-6

                        if self.dictionary[instrument]['PhaseCurveFit']:

                            phase_offset = parameter_values['phaseoffset_p' + str(i) + self.phaseoffset_iname['p' + str(i)][instrument]]
                        
                        if self.dictionary[instrument]['CowanAgolPCFit']:

                            C1_CA08 = parameter_values['C1_p' + str(i) + self.cowanagol_iname['C1']['p' + str(i)][instrument]]
                            D1_CA08 = parameter_values['D1_p' + str(i) + self.cowanagol_iname['D1']['p' + str(i)][instrument]]
                            C2_CA08 = parameter_values['C2_p' + str(i) + self.cowanagol_iname['C2']['p' + str(i)][instrument]]
                            D2_CA08 = parameter_values['D2_p' + str(i) + self.cowanagol_iname['D2']['p' + str(i)][instrument]]

                        if self.dictionary[instrument]['LambertPCFit']:

                            Ag_Lambert = parameter_values['aglambert_p' + str(i) + self.aglambert_iname['p' + str(i)][instrument]]

                        if self.dictionary[instrument]['KelpHomoPCFit']:

                            w_singlescat = parameter_values['singlescat_p' + str(i) + self.kelphomo_iname['p' + str(i)][instrument]]
                            g_scatasym = parameter_values['g_p' + str(i) + self.kelphomo_iname['p' + str(i)][instrument]]

                        if self.dictionary[instrument]['KelpThmPCFit']:

                            hotspot_off = parameter_values['hotspotoff_p' + str(i) + self.kelpthm_iname['p' + str(i)][instrument]]
                            wdrag = parameter_values['wdrag_p' + str(i) + self.kelpthm_iname['p' + str(i)][instrument]]
                            alpha_fluid = parameter_values['alpha_p' + str(i) + self.kelpthm_iname['p' + str(i)][instrument]]
                            cml11 = parameter_values['cml11_p' + str(i) + self.kelpthm_iname['p' + str(i)][instrument]]
                            fprime = parameter_values['fprime_p' + str(i) + self.kelpthm_iname['p' + str(i)][instrument]]

                        if self.dictionary[instrument]['KelpInhomoPCFit']:

                            w0 = parameter_values['w0_p' + str(i) + self.kelpinhomo_iname['p' + str(i)][instrument]]
                            wp = parameter_values['wp_p' + str(i) + self.kelpinhomo_iname['p' + str(i)][instrument]]
                            
                            try:
                                x1 = parameter_values['x1_p' + str(i) + self.kelpinhomo_iname['p' + str(i)][instrument]]
                                x2 = parameter_values['x2_p' + str(i) + self.kelpinhomo_iname['p' + str(i)][instrument]]
                            except:
                                # x1 and x2 are not provided, that means we are using x1' and x2' instead
                                # They are defined as follows: x1' = sin(x1), x2' = sin(x2), i.e., x1 = arcsin(x1'), x2 = arcsin(x2') (from Morris et al. 2024)
                                x1prime = parameter_values['x1prime_p' + str(i) + self.kelpinhomo_iname['p' + str(i)][instrument]]
                                x2prime = parameter_values['x2prime_p' + str(i) + self.kelpinhomo_iname['p' + str(i)][instrument]]

                                # Converting back to x1 and x2
                                x1 = np.rad2deg( np.arcsin( x1prime ) )
                                x2 = np.rad2deg( np.arcsin( x2prime ) )

                            agkelp = parameter_values['agkelp_p' + str(i) + self.kelpinhomo_iname['p' + str(i)][instrument]]

                        if not self.light_travel_delay:

                            t_secondary = parameter_values['t_secondary_p' + str(i)]

                    if self.dictionary['efficient_bp'][i]:
                        if not self.dictionary['fitrho']:
                            a,r1,r2   = parameter_values['a_p'+str(i)], parameter_values['r1_p'+str(i)],\
                                        parameter_values['r2_p'+str(i)]
                        else:
                            rho,r1,r2 = parameter_values['rho'], parameter_values['r1_p'+str(i)],\
                                        parameter_values['r2_p'+str(i)]
                            a = orbits.a_from_rho(rho, P)
                        b,p = orbits.bp_from_r1r2(r1, r2, self.pl, self.pu)
                    else:
                        if not self.dictionary['fitrho']:
                            if not self.dictionary[instrument][
                                    'TransitFitCatwoman']:
                                a,b,p = parameter_values['a_p'+str(i)], parameter_values['b_p'+str(i)],\
                                        parameter_values['p_p'+str(i) + self.p_iname['p' + str(i)][instrument]]
                            else:

                                a,b,p1,p2,phi = parameter_values['a_p'+str(i)], parameter_values['b_p'+str(i)],\
                                             parameter_values['p1_p'+str(i) + self.p1_iname['p' + str(i)][instrument]], \
                                             parameter_values['p2_p'+str(i) + self.p1_iname['p' + str(i)][instrument]], \
                                             parameter_values['phi_p'+str(i)]

                                # A grazing transit can be seen up to b = 1 + p, with p the larger of the two radii (up to 2.3.0, this was the smaller one):
                                p = np.max([p1, p2])

                        else:

                            if not self.dictionary[instrument][
                                    'TransitFitCatwoman']:

                                rho,b,p = parameter_values['rho'], parameter_values['b_p'+str(i)],\
                                          parameter_values['p_p'+str(i) + self.p_iname['p' + str(i)][instrument]]

                            else:

                                rho,b,p1,p2,phi = parameter_values['rho'], parameter_values['b_p'+str(i)],\
                                               parameter_values['p1_p'+str(i) + self.p1_iname['p' + str(i)][instrument]], \
                                               parameter_values['p2_p'+str(i) + self.p1_iname['p' + str(i)][instrument]],\
                                               parameter_values['phi_p'+str(i)]

                                p = np.max([p1, p2])

                            a = orbits.a_from_rho(rho, P)

                    # Now extract eccentricity and omega depending on the used parametrization for each planet:
                    if self.dictionary['ecc_parametrization'][i] == 0:
                        ecc, omega = parameter_values[
                            'ecc_p' + str(i)], parameter_values['omega_p' +
                                                                str(i)]
                    elif self.dictionary['ecc_parametrization'][i] == 1:
                        ecc, omega = orbits.ecc_omega_from_ecosomega(parameter_values['ecosomega_p' + str(i)],
                                                                     parameter_values['esinomega_p' + str(i)])
                        omega = omega * 180. / np.pi
                    else:
                        ecc, omega = orbits.ecc_omega_from_secosomega(parameter_values['secosomega_p' + str(i)],
                                                                      parameter_values['sesinomega_p' + str(i)])
                        omega = omega * 180. / np.pi

                    # Generate lightcurve for the current planet if ecc is OK:
                    if ecc > self.ecclim:

                        self.modelOK = False
                        return False

                    else:

                        inc_inv_factor = orbits.cos_inclination(a, b, ecc, omega * np.pi / 180.)

                        if not (b > 1. + p or inc_inv_factor >= 1.):

                            self.model[instrument]['params'].t0 = t0
                            self.model[instrument]['params'].per = P
                            self.model[instrument]['params'].a = a

                            self.model[instrument]['params'].inc = np.arccos(inc_inv_factor)*180./np.pi
                            self.model[instrument]['params'].ecc = ecc
                            self.model[instrument]['params'].w = omega

                            if has_eclipse:

                                self.model[instrument]['params'].fp = fp

                                if not self.light_travel_delay:

                                    self.model[instrument]['params'].t_secondary = t_secondary

                                else:

                                    # If light-travel time is activated, self-consistently calculate time of secondary eclipse:
                                    self.model[instrument]['params'].Rs = self.stellar_radius

                                    if self.dictionary[instrument]['EclipseFit']:

                                        self.model[instrument]['params'].t_secondary = self.model[instrument]['m'].get_t_secondary(self.model[instrument]['params'])

                                    elif self.dictionary[instrument]['TranEclFit']:

                                        self.model[instrument]['params'].t_secondary = self.model[instrument]['m'][1].get_t_secondary(self.model[instrument]['params'])

                                    # Get time-delayed times:
                                    corrected_t = correct_light_travel_time(self.times[instrument], self.model[instrument]['params'])

                                    # Dynamically modify the batman model for the eclipse part:
                                    if self.dictionary[instrument]['EclipseFit']:

                                        if self.dictionary[instrument]['resampling']:

                                            _, [_, self.model[instrument]['m']] = init_batman(corrected_t, self.dictionary[instrument]['ldlaw'], \
                                                                                         nresampling = self.dictionary[instrument]['nresampling'], \
                                                                                         etresampling = self.dictionary[instrument]['exptimeresampling'])

                                        else:

                                            _, [_, self.model[instrument]['m']] = init_batman(corrected_t, self.dictionary[instrument]['ldlaw'])

                                    elif self.dictionary[instrument]['TranEclFit']:

                                        if self.dictionary[instrument]['resampling']:

                                            _, [_, self.model[instrument]['m'][1]] = init_batman(corrected_t, self.dictionary[instrument]['ldlaw'], \
                                                                                         nresampling = self.dictionary[instrument]['nresampling'], \
                                                                                         etresampling = self.dictionary[instrument]['exptimeresampling'])

                                        else:

                                            _, [_, self.model[instrument]['m'][1]] = init_batman(corrected_t, self.dictionary[instrument]['ldlaw'])


                            if not self.dictionary[instrument]['TransitFitCatwoman']:

                                self.model[instrument]['params'].rp = p
                                
                            else:
                              
                                self.model[instrument]['params'].rp = p1
                                self.model[instrument]['params'].rp2 = p2
                                self.model[instrument]['params'].phi = phi
                                
                            if self.dictionary[instrument]['ldlaw'] == 'nonlinear':

                                self.model[instrument]['params'].u = [ coeff1, coeff2, coeff3, coeff4 ]

                            elif self.dictionary[instrument]['ldlaw'] == 'linear':

                                self.model[instrument]['params'].u = [coeff1]

                            else:
                              
                                self.model[instrument]['params'].u = [ coeff1, coeff2 ]

                            # A transit with an eclipse, or an eclipse with a phase curve, are built from parts below. (Before 2.2.11, the phase
                            # curve of an instrument with an eclipse and no transit was ignored.)
                            phase_curve = any(self.dictionary[instrument][name] for name in ('PhaseCurveFit', 'CowanAgolPCFit', 'LambertPCFit',
                                                                                             'KelpHomoPCFit', 'KelpThmPCFit', 'KelpInhomoPCFit'))
                            combined = has_eclipse and (self.dictionary[instrument]['TranEclFit'] or phase_curve)
                            # (A planet without an eclipse, in an instrument that fits transits and eclipses, only needs the transit model.)
                            only_transit = self.dictionary[instrument]['TranEclFit'] and not has_eclipse
                            if combined:
                                eclipse_object = self.model[instrument]['m'][1] if self.dictionary[instrument]['TranEclFit'] else self.model[instrument]['m']

                            # If TTVs is on for planet i, compute the expected time of transit, and shift it. For this, use information encoded in the prior
                            # name; if, e.g., dt_p1_TESS1_-2, then n = -2 and the time of transit (with TTV) = t0 + n*P + dt_p1_TESS1_-2. Compute transit
                            # model assuming that time-of-transit; repeat for all the transits. Generally users will not do TTV analyses, so set this latter
                            # case to be the most common one by default in the if-statement:

                            if not self.dictionary[instrument]['TTVs'][i][
                                    'status']:

                                # If log_like_calc is True (by default during juliet.fit), don't bother saving the lightcurve of planet p_i:

                                if self.log_like_calc:

                                    if not combined:

                                        self.model[instrument]['M'] += batman_light_curve(self.model[instrument]['m'][0] if only_transit else self.model[instrument]['m'], self.model[instrument]['params']) - 1.

                                    else:

                                        # In combined transit + eclipse models, assume either (a) by default any phase-curve variations are being modelled externally 
                                        # (by, e.g., systematics models, phase-curve variations added later, etc.). To this end, note batman has out-of-eclipse 
                                        # model variations 1 + fp --- with in-eclipse always being 1. Subtract fp then::
                                        # (Without a transit, the eclipse and its phase curve alone.)
                                        if self.dictionary[instrument]['TranEclFit']:
                                            transit_model = batman_light_curve(self.model[instrument]['m'][0], self.model[instrument]['params'])
                                            eclipse_model = batman_light_curve(self.model[instrument]['m'][1], self.model[instrument]['params'])
                                        else:
                                            transit_model = 1.
                                            eclipse_model = batman_light_curve(self.model[instrument]['m'], self.model[instrument]['params'])

                                        # Now, figure out if a phase-curve model is being fit or not:
                                        if not phase_curve:

                                            eclipse_model = eclipse_model - self.model[instrument]['params'].fp
                                            self.model[instrument]['M'] += transit_model * eclipse_model - 1.

                                        else:

                                            # We are creating one more variable, called phase_curve_model, and defining it outside of this if/else loop
                                            # This is because if there are more than one phase curve models (e.g., reflected + thermal), we can add them

                                            phase_curve_model = np.zeros( len( eclipse_object.t ) )

                                            if self.dictionary[instrument]['PhaseCurveFit']:

                                                orbital_phase = ( ( ( eclipse_object.t - self.model[instrument]['params'].t0 ) / self.model[instrument]['params'].per ) % 1 )
                                                center_phase = - np.pi / 2.

                                                # Build model. First, the basis sine function:
                                                sine_model = np.sin(2. * np.pi * (orbital_phase) + center_phase + phase_offset * (np.pi / 180.) )
                                                # Scale to be 1 at secondary eclipse, 0 at transit:
                                                sine_model = (sine_model + 1) * 0.5
                                                # Amplify by phase-amplitude:
                                                sine_model = (self.model[instrument]['params'].fp) * sine_model
                                                
                                                phase_curve_model = phase_curve_model + sine_model
                                                # Multiply by normed eclipse model: (we will do this outside of if/else loop) 
                                                #sine_model = 1. + sine_model * ((eclipse_model - 1.) / self.model[instrument]['params'].fp)

                                            if self.dictionary[instrument]['CowanAgolPCFit']:

                                                # Computing (sort of phase: I am following Zhang et al. 2024)
                                                omega_t = 2 * np.pi * (eclipse_object.t - self.model[instrument]['params'].t_secondary) / self.model[instrument]['params'].per

                                                # 2nd order Phase curve model: Fp + C1*cos(wt) - C1 + D1*sin(wt) + C2*cos(2wt) - C2 + D2*sin(2wt)
                                                pc_CA08 = self.model[instrument]['params'].fp + ( C1_CA08 * (np.cos( omega_t ) - 1.) ) + ( D1_CA08 * np.sin( omega_t ) ) + ( C2_CA08 * (np.cos( 2*omega_t ) - 1.) ) + ( D2_CA08 * np.sin( 2*omega_t ) )

                                                phase_curve_model = phase_curve_model + pc_CA08

                                                # And multiplying the PC model with the occultation model (we will do this outside of if/else loop)
                                                #sine_model = 1. + pc_CA08 * ((eclipse_model - 1.) / self.model[instrument]['params'].fp)

                                            if self.dictionary[instrument]['LambertPCFit']:

                                                # The Lambertian model is from Deline et al. (2022); see their Section 4.4.3.

                                                lambert_model = lambertian_phase_curve(eclipse_object.t, self.model[instrument]['params'], Ag_Lambert)

                                                # Finally, adding Lambert model to the phase curve model
                                                phase_curve_model = phase_curve_model + lambert_model

                                            if self.dictionary[instrument]['KelpHomoPCFit']:

                                                kelp_homo_refl_pc = kelp_homogeneous_refl_pc_model(times=eclipse_object.t,\
                                                                                                   t0=self.model[instrument]['params'].t0,\
                                                                                                   per=self.model[instrument]['params'].per,\
                                                                                                   ar=self.model[instrument]['params'].a,\
                                                                                                   rprs=full_disk_rp(self.model[instrument]['params']),\
                                                                                                   g=g_scatasym, single_scat_albedo=w_singlescat,\
                                                                                                   nknots=self.kelp_refl_interpolation_knots)
                                                
                                                # Finally, adding this model to the phase curve model
                                                phase_curve_model = phase_curve_model + kelp_homo_refl_pc

                                            if self.dictionary[instrument]['KelpThmPCFit']:

                                                kelp_thm_pc = kelp_thermal_pc_model(times=eclipse_object.t,\
                                                                                    t0=self.model[instrument]['params'].t0,\
                                                                                    per=self.model[instrument]['params'].per,\
                                                                                    ar=self.model[instrument]['params'].a,\
                                                                                    rprs=full_disk_rp(self.model[instrument]['params']),\
                                                                                    filter_wavelength=self.kelp_filt_wav[instrument],\
                                                                                    filter_transmittance=self.kelp_filt_trans[instrument],\
                                                                                    hotspot_offset=hotspot_off, c11=cml11, fprime=fprime,\
                                                                                    alpha=alpha_fluid, omega_drag=wdrag, Teff=self.stellar_teff,\
                                                                                    ntheta=self.kelp_ntheta, nphi=self.kelp_nphi,\
                                                                                    nknots=self.kelp_thm_interpolation_knots)
                                                
                                                # Finally, adding this model to the phase curve model
                                                phase_curve_model = phase_curve_model + kelp_thm_pc

                                            if self.dictionary[instrument]['KelpInhomoPCFit']:

                                                kelp_inhomorefl_pc = kelp_inhomogeneous_refl_pc_model(times=eclipse_object.t,\
                                                                                                      t0=self.model[instrument]['params'].t0,\
                                                                                                      per=self.model[instrument]['params'].per,\
                                                                                                      ar=self.model[instrument]['params'].a,\
                                                                                                      rprs=full_disk_rp(self.model[instrument]['params']),\
                                                                                                      w0=w0, wp=wp, Ag=agkelp, x1=x1, x2=x2,\
                                                                                                      nknots=self.kelp_refl_interpolation_knots)
                                                
                                                #print('___ +++: ', type(kelp_inhomorefl_pc))
                                                #print('>>> ---: ', np.where(np.isnan(kelp_inhomorefl_pc)))
                                                #if len( np.where(np.isnan(kelp_inhomorefl_pc))[0] ) != 0:
                                                #    print('---+++---: w0, wp, agkelp, x1, x2: ', w0, wp, agkelp, x1, x2)

                                                # Finally, adding this model to the total phase curve model
                                                phase_curve_model = phase_curve_model + kelp_inhomorefl_pc


                                            # Now, we will compute the full phase curve model (by takeing the phase curve model and multiplying it with normalised occultation model)
                                            phase_curve_model = 1 + phase_curve_model * ((eclipse_model - 1.) / self.model[instrument]['params'].fp)
                                            
                                            # And get all together:
                                            self.model[instrument]['M'] += transit_model * phase_curve_model - 1.

                                else:

                                    if not combined:

                                        self.model[instrument]['p'+str(i)] = batman_light_curve(self.model[instrument]['m'][0] if only_transit else self.model[instrument]['m'], self.model[instrument]['params'])
                                        self.model[instrument]['M'] += self.model[instrument]['p'+str(i)] - 1.

                                    else:

                                        # In combined transit + eclipse models, assume by default any phase-curve variations are being modelled externally 
                                        # by default (by, e.g., systematics models, phase-curve variations added later, etc.). To this end, note batman has out-of-eclipse 
                                        # model variations 1 + fp --- with in-eclipse always being 1. Subtract fp then::
                                        # (Without a transit, the eclipse and its phase curve alone.)
                                        if self.dictionary[instrument]['TranEclFit']:
                                            transit_model = batman_light_curve(self.model[instrument]['m'][0], self.model[instrument]['params'])
                                            eclipse_model = batman_light_curve(self.model[instrument]['m'][1], self.model[instrument]['params'])
                                        else:
                                            transit_model = 1.
                                            eclipse_model = batman_light_curve(self.model[instrument]['m'], self.model[instrument]['params'])

                                        # Now, figure out if a phase-curve model is being fit or not:
                                        if not phase_curve:

                                            eclipse_model = eclipse_model - self.model[instrument]['params'].fp
                                            self.model[instrument]['p'+str(i)] = transit_model * eclipse_model

                                        else:

                                            # We are creating one more variable, called phase_curve_model, and defining it outside of this if/else loop
                                            # This is because if there are more than one phase curve models (e.g., reflected + thermal), we can add them
                                            
                                            phase_curve_model = np.zeros( len( eclipse_object.t ) )

                                            if self.dictionary[instrument]['PhaseCurveFit']:

                                                orbital_phase = ( ( ( eclipse_object.t - self.model[instrument]['params'].t0 ) / self.model[instrument]['params'].per ) % 1 )
                                                center_phase = - np.pi / 2.

                                                # Build model. First, the basis sine function:
                                                sine_model = np.sin(2. * np.pi * (orbital_phase) + center_phase + phase_offset * (np.pi / 180.) )
                                                # Scale to be 1 at secondary eclipse, 0 at transit:
                                                sine_model = (sine_model + 1) * 0.5
                                                # Amplify by phase-amplitude:
                                                sine_model = (self.model[instrument]['params'].fp) * sine_model
                                                
                                                # Adding the sine model to the full phase curve model
                                                phase_curve_model = phase_curve_model + sine_model

                                                # Multiply by normed eclipse model (again, we will do this outside of if/else loop since we may want to add more than one phase curve models):
                                                #sine_model = 1. + sine_model * ((eclipse_model - 1.) / self.model[instrument]['params'].fp)

                                            if self.dictionary[instrument]['CowanAgolPCFit']:

                                                # Computing (sort of phase: I am following Zhang et al. 2024)
                                                omega_t = 2 * np.pi * (eclipse_object.t - self.model[instrument]['params'].t_secondary) / self.model[instrument]['params'].per

                                                # 2nd order Phase curve model: Fp + C1*cos(wt) - C1 + D1*sin(wt) + C2*cos(2wt) - C2 + D2*sin(2wt)
                                                pc_CA08 = self.model[instrument]['params'].fp + ( C1_CA08 * (np.cos( omega_t ) - 1.) ) + ( D1_CA08 * np.sin( omega_t ) ) + ( C2_CA08 * (np.cos( 2*omega_t ) - 1.) ) + ( D2_CA08 * np.sin( 2*omega_t ) )

                                                # Adding the pc_CA08 model to the full phase curve model
                                                phase_curve_model = phase_curve_model + pc_CA08

                                                # And multiplying the PC model with the occultation model (we will do this outside of this if/else loop)
                                                #sine_model = 1. + pc_CA08 * ((eclipse_model - 1.) / self.model[instrument]['params'].fp)

                                            if self.dictionary[instrument]['LambertPCFit']:

                                                # The Lambertian model is from Deline et al. (2022); see their Section 4.4.3.

                                                lambert_model = lambertian_phase_curve(eclipse_object.t, self.model[instrument]['params'], Ag_Lambert)

                                                # Finally, adding Lambert model to the phase curve model
                                                phase_curve_model = phase_curve_model + lambert_model

                                            if self.dictionary[instrument]['KelpHomoPCFit']:

                                                kelp_homo_refl_pc = kelp_homogeneous_refl_pc_model(times=eclipse_object.t,\
                                                                                                   t0=self.model[instrument]['params'].t0,\
                                                                                                   per=self.model[instrument]['params'].per,\
                                                                                                   ar=self.model[instrument]['params'].a,\
                                                                                                   rprs=full_disk_rp(self.model[instrument]['params']),\
                                                                                                   g=g_scatasym, single_scat_albedo=w_singlescat,\
                                                                                                   nknots=self.kelp_refl_interpolation_knots)
                                                
                                                # Finally, adding this model to the phase curve model
                                                phase_curve_model = phase_curve_model + kelp_homo_refl_pc

                                            if self.dictionary[instrument]['KelpThmPCFit']:

                                                kelp_thm_pc = kelp_thermal_pc_model(times=eclipse_object.t,\
                                                                                    t0=self.model[instrument]['params'].t0,\
                                                                                    per=self.model[instrument]['params'].per,\
                                                                                    ar=self.model[instrument]['params'].a,\
                                                                                    rprs=full_disk_rp(self.model[instrument]['params']),\
                                                                                    filter_wavelength=self.kelp_filt_wav[instrument],\
                                                                                    filter_transmittance=self.kelp_filt_trans[instrument],\
                                                                                    hotspot_offset=hotspot_off, c11=cml11, fprime=fprime,\
                                                                                    alpha=alpha_fluid, omega_drag=wdrag, Teff=self.stellar_teff,\
                                                                                    ntheta=self.kelp_ntheta, nphi=self.kelp_nphi,\
                                                                                    nknots=self.kelp_thm_interpolation_knots)
                                                
                                                # Finally, adding this model to the phase curve model
                                                phase_curve_model = phase_curve_model + kelp_thm_pc

                                            if self.dictionary[instrument]['KelpInhomoPCFit']:

                                                kelp_inhomorefl_pc = kelp_inhomogeneous_refl_pc_model(times=eclipse_object.t,\
                                                                                                      t0=self.model[instrument]['params'].t0,\
                                                                                                      per=self.model[instrument]['params'].per,\
                                                                                                      ar=self.model[instrument]['params'].a,\
                                                                                                      rprs=full_disk_rp(self.model[instrument]['params']),\
                                                                                                      w0=w0, wp=wp, Ag=agkelp, x1=x1, x2=x2,\
                                                                                                      nknots=self.kelp_refl_interpolation_knots)
                                                
                                                # Finally, adding this model to the total phase curve model
                                                phase_curve_model = phase_curve_model + kelp_inhomorefl_pc

                                            # Multiplying occultation model to the full phase curve model
                                            phase_curve_model = 1. + phase_curve_model * ((eclipse_model - 1.) / self.model[instrument]['params'].fp)

                                            self.model[instrument]['p'+str(i)] = transit_model * phase_curve_model

                                        self.model[instrument]['M'] += self.model[instrument]['p'+str(i)] - 1.

                            else:

                                if not self.dictionary[instrument]['TransitFitCatwoman']:
                                    if self.dictionary[instrument]['resampling']:
                                        if self.dictionary[instrument]['TransitFit']:
                                            pm, [m,_] = init_batman(dummy_times[i], self.dictionary[instrument]['ldlaw'], \
                                                                    nresampling = self.dictionary[instrument]['nresampling'], \
                                                                    etresampling = self.dictionary[instrument]['exptimeresampling'])
                                        elif self.dictionary[instrument]['EclipseFit']:
                                            pm, [_,m] = init_batman(dummy_times[i], self.dictionary[instrument]['ldlaw'],\
                                                                    nresampling = self.dictionary[instrument]['nresampling'], \
                                                                    etresampling = self.dictionary[instrument]['exptimeresampling'])
                                        elif self.dictionary[instrument]['TranEclFit']:
                                            pm, m = init_batman(dummy_times[i], self.dictionary[instrument]['ldlaw'],\
                                                                    nresampling = self.dictionary[instrument]['nresampling'], \
                                                                    etresampling = self.dictionary[instrument]['exptimeresampling'])
                                    else:
                                        if self.dictionary[instrument]['TransitFit']:
                                            pm, [m,_] = init_batman(dummy_times[i], self.dictionary[instrument]['ldlaw'])
                                        elif self.dictionary[instrument]['EclipseFit']:
                                            pm, [_,m] = init_batman(dummy_times[i], self.dictionary[instrument]['ldlaw'])
                                        elif self.dictionary[instrument]['TranEclFit']:
                                            pm, m = init_batman(dummy_times[i], self.dictionary[instrument]['ldlaw'])

                                else:
                                    if self.dictionary[instrument][
                                            'resampling']:
                                        pm, m = init_catwoman(dummy_times[i], self.dictionary[instrument]['ldlaw'], \
                                                                 nresampling = self.dictionary[instrument]['nresampling'], \
                                                                 etresampling = self.dictionary[instrument]['exptimeresampling'],
                                                              eclipse=self.dictionary[instrument]['TranEclFit'])
                                    else:
                                        pm, m = init_catwoman(
                                            dummy_times[i],
                                            self.dictionary[instrument]
                                            ['ldlaw'],
                                                              eclipse=self.dictionary[instrument]['TranEclFit'])

                                # The objects above are at the times shifted by the TTVs. If light-travel time is activated, the eclipse needs its delay
                                # too (up to 2.3.0, it was left out for planets with TTVs):
                                if self.light_travel_delay and has_eclipse:

                                    _, [_, eclipse_m] = init_batman(correct_light_travel_time(dummy_times[i], self.model[instrument]['params']),
                                                                    self.dictionary[instrument]['ldlaw'],
                                                                    nresampling = self.dictionary[instrument].get('nresampling'),
                                                                    etresampling = self.dictionary[instrument].get('exptimeresampling'))

                                    if self.dictionary[instrument]['TranEclFit']:

                                        m[1] = eclipse_m

                                    else:

                                        m = eclipse_m

                                # If log_like_calc is True (by default during juliet.fit), don't bother saving the lightcurve of planet p_i:
                                if self.log_like_calc:
                                  
                                    if not combined:

                                        self.model[instrument]['M'] += batman_light_curve(m[0] if only_transit else m, self.model[instrument]['params']) - 1. 

                                    else:

                                        # In combined transit + eclipse models, assume by default any phase-curve variations are being modelled externally 
                                        # by default (by, e.g., systematics models, phase-curve variations added later, etc.). To this end, note batman has out-of-eclipse 
                                        # model variations 1 + fp --- with in-eclipse always being 1. Subtract fp then::
                                        # (Without a transit, the eclipse and its phase curve alone.)
                                        if self.dictionary[instrument]['TranEclFit']:
                                            transit_model = batman_light_curve(m[0], self.model[instrument]['params'])
                                            eclipse_model = batman_light_curve(m[1], self.model[instrument]['params'])
                                        else:
                                            transit_model = 1.
                                            eclipse_model = batman_light_curve(m, self.model[instrument]['params'])

                                        # Now, figure out if a phase-curve model is being fit or not:
                                        if not phase_curve:

                                            eclipse_model = eclipse_model - self.model[instrument]['params'].fp
                                            self.model[instrument]['M'] += transit_model * eclipse_model - 1.

                                        else:

                                            # We are creating one more variable, called phase_curve_model, and defining it outside of this if/else loop
                                            # This is because if there are more than one phase curve models (e.g., reflected + thermal), we can add them

                                            phase_curve_model = np.zeros( len( eclipse_object.t ) )

                                            if self.dictionary[instrument]['PhaseCurveFit']:

                                                orbital_phase = ( ( ( eclipse_object.t - self.model[instrument]['params'].t0 ) / self.model[instrument]['params'].per ) % 1 )
                                                center_phase = - np.pi / 2.

                                                # Build model. First, the basis sine function:
                                                sine_model = np.sin(2. * np.pi * (orbital_phase) + center_phase + phase_offset * (np.pi / 180.) )
                                                # Scale to be 1 at secondary eclipse, 0 at transit:
                                                sine_model = (sine_model + 1) * 0.5
                                                # Amplify by phase-amplitude:
                                                sine_model = (self.model[instrument]['params'].fp) * sine_model

                                                # Adding the sine_model to the full phase curve model
                                                phase_curve_model = phase_curve_model + sine_model

                                                # Multiply by normed eclipse model (we will do this outside of this if/else loop so that we can add more than one phase curve models):
                                                #sine_model = 1. + sine_model * ((eclipse_model - 1.) / self.model[instrument]['params'].fp)

                                            if self.dictionary[instrument]['CowanAgolPCFit']:

                                                # Computing (sort of phase: I am following Zhang et al. 2024)
                                                omega_t = 2 * np.pi * (eclipse_object.t - self.model[instrument]['params'].t_secondary) / self.model[instrument]['params'].per

                                                # 2nd order Phase curve model: Fp + C1*cos(wt) - C1 + D1*sin(wt) + C2*cos(2wt) - C2 + D2*sin(2wt)
                                                pc_CA08 = self.model[instrument]['params'].fp + ( C1_CA08 * (np.cos( omega_t ) - 1.) ) + ( D1_CA08 * np.sin( omega_t ) ) + ( C2_CA08 * (np.cos( 2*omega_t ) - 1.) ) + ( D2_CA08 * np.sin( 2*omega_t ) )

                                                # Adding the pc_CA08 model to the full phase curve model
                                                phase_curve_model = phase_curve_model + pc_CA08

                                                # And multiplying the PC model with the occultation model (we will do this outside of this if/else loop)
                                                #sine_model = 1. + pc_CA08 * ((eclipse_model - 1.) / self.model[instrument]['params'].fp)

                                            if self.dictionary[instrument]['LambertPCFit']:

                                                # The Lambertian model is from Deline et al. (2022); see their Section 4.4.3.

                                                lambert_model = lambertian_phase_curve(eclipse_object.t, self.model[instrument]['params'], Ag_Lambert)

                                                # Finally, adding Lambert model to the phase curve model
                                                phase_curve_model = phase_curve_model + lambert_model

                                            if self.dictionary[instrument]['KelpHomoPCFit']:

                                                kelp_homo_refl_pc = kelp_homogeneous_refl_pc_model(times=eclipse_object.t,\
                                                                                                   t0=self.model[instrument]['params'].t0,\
                                                                                                   per=self.model[instrument]['params'].per,\
                                                                                                   ar=self.model[instrument]['params'].a,\
                                                                                                   rprs=full_disk_rp(self.model[instrument]['params']),\
                                                                                                   g=g_scatasym, single_scat_albedo=w_singlescat,\
                                                                                                   nknots=self.kelp_refl_interpolation_knots)
                                                
                                                # Finally, adding this model to the phase curve model
                                                phase_curve_model = phase_curve_model + kelp_homo_refl_pc

                                            if self.dictionary[instrument]['KelpThmPCFit']:

                                                kelp_thm_pc = kelp_thermal_pc_model(times=eclipse_object.t,\
                                                                                    t0=self.model[instrument]['params'].t0,\
                                                                                    per=self.model[instrument]['params'].per,\
                                                                                    ar=self.model[instrument]['params'].a,\
                                                                                    rprs=full_disk_rp(self.model[instrument]['params']),\
                                                                                    filter_wavelength=self.kelp_filt_wav[instrument],\
                                                                                    filter_transmittance=self.kelp_filt_trans[instrument],\
                                                                                    hotspot_offset=hotspot_off, c11=cml11, fprime=fprime,\
                                                                                    alpha=alpha_fluid, omega_drag=wdrag, Teff=self.stellar_teff,\
                                                                                    ntheta=self.kelp_ntheta, nphi=self.kelp_nphi,\
                                                                                    nknots=self.kelp_thm_interpolation_knots)
                                                
                                                # Finally, adding this model to the phase curve model
                                                phase_curve_model = phase_curve_model + kelp_thm_pc

                                            if self.dictionary[instrument]['KelpInhomoPCFit']:

                                                kelp_inhomorefl_pc = kelp_inhomogeneous_refl_pc_model(times=eclipse_object.t,\
                                                                                                      t0=self.model[instrument]['params'].t0,\
                                                                                                      per=self.model[instrument]['params'].per,\
                                                                                                      ar=self.model[instrument]['params'].a,\
                                                                                                      rprs=full_disk_rp(self.model[instrument]['params']),\
                                                                                                      w0=w0, wp=wp, Ag=agkelp, x1=x1, x2=x2,\
                                                                                                      nknots=self.kelp_refl_interpolation_knots)
                                                
                                                # Finally, adding this model to the total phase curve model
                                                phase_curve_model = phase_curve_model + kelp_inhomorefl_pc

                                            # Now multiplying the phase curve model with the occultation model
                                            phase_curve_model = 1 + phase_curve_model * ((eclipse_model - 1.) / self.model[instrument]['params'].fp)

                                            self.model[instrument]['M'] += transit_model * phase_curve_model - 1.
 
                                else:
                                  
                                    if not combined:

                                        self.model[instrument]['p'+str(i)] = batman_light_curve(m[0] if only_transit else m, self.model[instrument]['params'])
                                        self.model[instrument]['M'] += self.model[instrument]['p'+str(i)] - 1. 

                                    else:

                                        # In combined transit + eclipse models, assume by default any phase-curve variations are being modelled externally 
                                        # by default (by, e.g., systematics models, phase-curve variations added later, etc.). To this end, note batman has out-of-eclipse 
                                        # model variations 1 + fp --- with in-eclipse always being 1. Subtract fp then:
                                        # (Without a transit, the eclipse and its phase curve alone.)
                                        if self.dictionary[instrument]['TranEclFit']:
                                            transit_model = batman_light_curve(m[0], self.model[instrument]['params'])
                                            eclipse_model = batman_light_curve(m[1], self.model[instrument]['params'])
                                        else:
                                            transit_model = 1.
                                            eclipse_model = batman_light_curve(m, self.model[instrument]['params'])

                                        # Now, figure out if a phase-curve model is being fit or not:
                                        if not phase_curve:

                                            eclipse_model = eclipse_model - self.model[instrument]['params'].fp
                                            self.model[instrument]['p'+str(i)] = transit_model * eclipse_model

                                        else:

                                            # We are creating one more variable, called phase_curve_model, and defining it outside of this if/else loop
                                            # This is because if there are more than one phase curve models (e.g., reflected + thermal), we can add them

                                            phase_curve_model = np.zeros( len( eclipse_object.t ) )

                                            if self.dictionary[instrument]['PhaseCurveFit']:

                                                orbital_phase = ( ( ( eclipse_object.t - self.model[instrument]['params'].t0 ) / self.model[instrument]['params'].per ) % 1 )
                                                center_phase = - np.pi / 2.

                                                # Build model. First, the basis sine function:
                                                sine_model = np.sin(2. * np.pi * (orbital_phase) + center_phase + phase_offset * (np.pi / 180.) )
                                                # Scale to be 1 at secondary eclipse, 0 at transit:
                                                sine_model = (sine_model + 1) * 0.5
                                                # Amplify by phase-amplitude:
                                                sine_model = (self.model[instrument]['params'].fp) * sine_model
                                                
                                                # Adding the sine_model to the full phase curve model
                                                phase_curve_model = phase_curve_model + sine_model

                                                # Multiply by normed eclipse model (we will do this outside of this if/else loop):
                                                #sine_model = 1. + sine_model * ((eclipse_model - 1.) / self.model[instrument]['params'].fp)

                                            if self.dictionary[instrument]['CowanAgolPCFit']:

                                                # Computing (sort of phase: I am following Zhang et al. 2024)
                                                omega_t = 2 * np.pi * (eclipse_object.t - self.model[instrument]['params'].t_secondary) / self.model[instrument]['params'].per

                                                # 2nd order Phase curve model: Fp + C1*cos(wt) - C1 + D1*sin(wt) + C2*cos(2wt) - C2 + D2*sin(2wt)
                                                pc_CA08 = self.model[instrument]['params'].fp + ( C1_CA08 * (np.cos( omega_t ) - 1.) ) + ( D1_CA08 * np.sin( omega_t ) ) + ( C2_CA08 * (np.cos( 2*omega_t ) - 1.) ) + ( D2_CA08 * np.sin( 2*omega_t ) )

                                                # Adding the pc_CA08 model to the full phase curve model
                                                phase_curve_model = phase_curve_model + pc_CA08

                                                # And multiplying the PC model with the occultation model (we will do this outside of this if/else loop)
                                                #sine_model = 1. + pc_CA08 * ((eclipse_model - 1.) / self.model[instrument]['params'].fp)

                                            if self.dictionary[instrument]['LambertPCFit']:

                                                # The Lambertian model is from Deline et al. (2022); see their Section 4.4.3.

                                                lambert_model = lambertian_phase_curve(eclipse_object.t, self.model[instrument]['params'], Ag_Lambert)

                                                # Finally, adding Lambert model to the phase curve model
                                                phase_curve_model = phase_curve_model + lambert_model

                                            if self.dictionary[instrument]['KelpHomoPCFit']:

                                                kelp_homo_refl_pc = kelp_homogeneous_refl_pc_model(times=eclipse_object.t,\
                                                                                                   t0=self.model[instrument]['params'].t0,\
                                                                                                   per=self.model[instrument]['params'].per,\
                                                                                                   ar=self.model[instrument]['params'].a,\
                                                                                                   rprs=full_disk_rp(self.model[instrument]['params']),\
                                                                                                   g=g_scatasym, single_scat_albedo=w_singlescat,\
                                                                                                   nknots=self.kelp_refl_interpolation_knots)
                                                
                                                # Finally, adding this model to the phase curve model
                                                phase_curve_model = phase_curve_model + kelp_homo_refl_pc

                                            if self.dictionary[instrument]['KelpThmPCFit']:

                                                kelp_thm_pc = kelp_thermal_pc_model(times=eclipse_object.t,\
                                                                                    t0=self.model[instrument]['params'].t0,\
                                                                                    per=self.model[instrument]['params'].per,\
                                                                                    ar=self.model[instrument]['params'].a,\
                                                                                    rprs=full_disk_rp(self.model[instrument]['params']),\
                                                                                    filter_wavelength=self.kelp_filt_wav[instrument],\
                                                                                    filter_transmittance=self.kelp_filt_trans[instrument],\
                                                                                    hotspot_offset=hotspot_off, c11=cml11, fprime=fprime,\
                                                                                    alpha=alpha_fluid, omega_drag=wdrag, Teff=self.stellar_teff,\
                                                                                    ntheta=self.kelp_ntheta, nphi=self.kelp_nphi,\
                                                                                    nknots=self.kelp_thm_interpolation_knots)
                                                
                                                # Finally, adding this model to the phase curve model
                                                phase_curve_model = phase_curve_model + kelp_thm_pc

                                            if self.dictionary[instrument]['KelpInhomoPCFit']:

                                                kelp_inhomorefl_pc = kelp_inhomogeneous_refl_pc_model(times=eclipse_object.t,\
                                                                                                      t0=self.model[instrument]['params'].t0,\
                                                                                                      per=self.model[instrument]['params'].per,\
                                                                                                      ar=self.model[instrument]['params'].a,\
                                                                                                      rprs=full_disk_rp(self.model[instrument]['params']),\
                                                                                                      w0=w0, wp=wp, Ag=agkelp, x1=x1, x2=x2,\
                                                                                                      nknots=self.kelp_refl_interpolation_knots)
                                                
                                                # Finally, adding this model to the total phase curve model
                                                phase_curve_model = phase_curve_model + kelp_inhomorefl_pc

                                            # And finally multiplying the phase curve model with the occultation model
                                            phase_curve_model = 1 + phase_curve_model * ((eclipse_model - 1.) / self.model[instrument]['params'].fp)

                                            self.model[instrument]['p'+str(i)] = transit_model * phase_curve_model

                                        self.model[instrument]['M'] += self.model[instrument]['p'+str(i)] - 1.

                        else:
                            self.modelOK = False
                            return False

            # Once either the transit model is generated or after populating the full_model with ones if no transit fit is on,
            # convert the lightcurve so it complies with the juliet model accounting for the dilution and the mean out-of-transit flux:
            D, M = parameter_values[
                'mdilution_' +
                self.mdilution_iname[instrument]], parameter_values['mflux_' +
                                                                    self.mflux_iname[instrument]]
            self.model[instrument]['M'] = (self.model[instrument]['M'] * D +
                                           (1. - D)) * (1. / (1. + D * M))

            # Now, if a linear model was defined, generate it and add it to the full model:
            if self.lm_boolean[instrument]:

                self.model[instrument]['LM'] = np.zeros(self.ndatapoints_per_instrument[instrument])
                for i in range(self.lm_n[instrument]):

                    self.model[instrument]['LM'] += parameter_values['theta' + str(i) + '_' + self.theta_iname[str(i)+instrument]] * \
                                                    self.lm_arguments[instrument][:, i]

                self.model[instrument]['deterministic'] = self.model[instrument]['M'] + self.model[instrument]['LM']

            else:

                self.model[instrument]['deterministic'] = self.model[instrument]['M']
            
            # Now, if a non-linear model was defined, generate it and add it to the full model:
            if self.nlm_boolean[instrument]:

                self.model[instrument]['NLM'] = self.non_linear_functions[instrument]['function']( \
                                                     self.non_linear_functions[instrument]['regressor'], \
                                                     parameter_values,\
                                                                                                 )


                if self.multiplicative_non_linear_function[instrument]:

                    self.model[instrument]['deterministic'] *= self.model[instrument]['NLM']

                else:

                    self.model[instrument]['deterministic'] += self.model[instrument]['NLM']


            self.model[instrument][
                'deterministic_variances'] = self.errors[instrument]**2 + (
                    parameter_values['sigma_w_' + self.sigmaw_iname[instrument]] * 1e-6)**2

            # Finally, if the model under consideration is a global model, populate the global model dictionary:
            if self.global_model:
                self.model['global'][self.instrument_indexes[
                    instrument]] = self.model[instrument]['deterministic']
                if evaluate_global_errors:
                    self.model['global_variances'][self.instrument_indexes[instrument]] = self.yerr[self.instrument_indexes[instrument]]**2 + \
                                                                                          (parameter_values['sigma_w_' + self.sigmaw_iname[instrument]]*1e-6)**2

    def gaussian_log_likelihood(self, residuals, variances):

        taus = 1. / variances
        return -0.5 * (len(residuals) * log2pi + np.sum(-np.log(taus.astype(float)) + taus * (residuals**2)))

    def get_log_likelihood(self, parameter_values):
        if self.global_model:
            residuals = self.y - self.model['global']
            if self.dictionary['global_model']['GPDetrend']:
                self.dictionary['global_model'][
                    'noise_model'].set_parameter_vector(parameter_values)
                self.dictionary['global_model']['noise_model'].yerr = np.sqrt(
                    self.model['global_variances'])
                try:
                    self.dictionary['global_model']['noise_model'].compute_GP()
                    return self.dictionary['global_model'][
                        'noise_model'].GP.log_likelihood(residuals)
                except GP_SOLVER_ERRORS:
                    self.gp_failures += 1
                    return -np.inf
            else:
                return self.gaussian_log_likelihood(residuals,
                                                    self.model['global_variances'])
        else:
            log_like = 0.0

            for instrument in self.inames:
                residuals = self.data[instrument] - self.model[instrument][
                    'deterministic']
                if self.dictionary[instrument]['GPDetrend']:
                    self.dictionary[instrument][
                        'noise_model'].set_parameter_vector(parameter_values)
                    # Catch possible GP evaluation errors:
                    try:
                        log_like += self.dictionary[instrument][
                            'noise_model'].log_likelihood(residuals)
                    except GP_SOLVER_ERRORS:
                        self.gp_failures += 1
                        log_like = -np.inf
                        break
                else:

                    log_like += self.gaussian_log_likelihood(
                        residuals,
                        self.model[instrument]['deterministic_variances'])

            return log_like

    def set_posterior_samples(self, posterior_samples):
        self.posteriors = posterior_samples
        self.median_posterior_samples = {}
        for parameter in self.posteriors.keys():

            if parameter != 'unnamed':
                self.median_posterior_samples[parameter] = np.median(self.posteriors[parameter])

        for parameter in self.priors:
            if self.priors[parameter]['distribution'] == 'fixed':
                self.median_posterior_samples[parameter] = self.priors[
                    parameter]['hyperparameters']
        try:
            self.generate(self.median_posterior_samples)
        except:
            print(
                'Warning: model evaluated at the posterior median did not compute properly.'
            )

    def __init__(self,
                 data,
                 modeltype,
                 pl=0.0,
                 pu=1.0,
                 ecclim=1.,
                 ta=2458460.,
                 light_travel_delay = False,
                 stellar_radius = None,
                 kelp_refl_interpolation_knots = None,
                 kelp_thm_interpolation_knots = None,
                 kelp_filt_wav = None,
                 kelp_filt_trans = None,
                 stellar_teff = None,
                 kelp_ntheta = 5,
                 kelp_nphi = 75,
                 log_like_calc=False):
        # Inhert the priors dictionary from data:
        self.priors = data.priors
        # Define the ecclim value:
        self.ecclim = ecclim
        # Define ta:
        self.ta = ta
        # Define light travel time option:
        self.light_travel_delay = light_travel_delay
        if self.light_travel_delay and (stellar_radius is None):

            raise Exception('Error: if light_travel_delay is activated, a stellar radius needs to be given as well via stellar_radius = yourvalue; e.g., dataset.fit(..., light_travel_delay = True, stellar_radius = 1.1234).')

        self.stellar_radius = stellar_radius

        # This is for kelp models: user can, instead of computing kelp models for all phases in the data, choose to
        # compute kelp models for some grid values, and then interpolate over all phases to save time. We don't do this by default
        # User can turn this feature on by providing number of knots for interpolation (separate parameters for reflective and thermal phase curve)
        self.kelp_refl_interpolation_knots = kelp_refl_interpolation_knots
        self.kelp_thm_interpolation_knots = kelp_thm_interpolation_knots

        # Kelp thermal phase curve also needs transmission functions...
        ## These needs to be dict, with keys corresponding to instrument names
        self.kelp_filt_wav = kelp_filt_wav
        self.kelp_filt_trans = kelp_filt_trans

        # ... and stellar effective temperatures, and number of grid points along latitude (theta) and longitude (phi)
        self.stellar_teff = stellar_teff
        self.kelp_ntheta = kelp_ntheta
        self.kelp_nphi = kelp_nphi

        # Save the log_like_calc boolean:
        self.log_like_calc = log_like_calc
        # How many likelihood evaluations the GP solver couldn't compute (see GP_SOLVER_ERRORS):
        self.gp_failures = 0
        # How many were rejected because batman couldn't solve Kepler's equation (see BATMAN_KEPLER_ERROR):
        self.kepler_failures = 0
        # Define variable that at each iteration defines if the model is OK or not (not OK means something failed in terms of the
        # parameter space being explored):
        self.modelOK = True
        # Define a variable that will save the posterior samples:
        self.posteriors = None
        self.median_posterior_samples = None
        # Set nlm:
        self.non_linear_functions = data.non_linear_functions
        # Check if multiplicative of additive functions for each instrument:
        if self.non_linear_functions is not None:

           self.multiplicative_non_linear_function = {}

           for k in list(self.non_linear_functions.keys()):

                if 'multiplicative' in self.non_linear_functions[k].keys():

                    if self.non_linear_functions[k]['multiplicative']:

                        self.multiplicative_non_linear_function[k] = True

                    else:

                        self.multiplicative_non_linear_function[k] = False

                else:

                    # For back-compatibility:
                    self.multiplicative_non_linear_function[k] = False

        # Number of datapoints per instrument variable:
        self.ndatapoints_per_instrument = {}
        if modeltype == 'lc':
            self.modeltype = 'lc'
            # Inhert times, fluxes, errors, indexes, etc. from data.
            # FYI, in case this seems confusing: self.t, self.y and self.yerr save what we internally call
            # "global" data-arrays. These have the data from all the instruments stacked into an array; to recover
            # the data for a given instrument, one uses the self.instrument_indexes dictionary. On the other hand,
            # self.times, self.data and self.errors are dictionaries that on each key have the data of a given instrument.
            # Calling dictionaries is faster than calling indexes of arrays, so we use the latter in general to evaluate models.
            self.t = data.t_lc
            self.y = data.y_lc
            self.yerr = data.yerr_lc
            self.times = data.times_lc
            self.data = data.data_lc
            self.errors = data.errors_lc
            self.instruments = data.instruments_lc
            self.ninstruments = data.ninstruments_lc
            self.inames = data.inames_lc
            self.instrument_indexes = data.instrument_indexes_lc
            self.lm_boolean = data.lm_lc_boolean
            self.nlm_boolean = data.nlm_lc_boolean
            self.lm_arguments = data.lm_lc_arguments
            self.lm_n = {}
            self.theta_iname = {}
            self.pl = pl
            self.pu = pu
            self.Ar = (self.pu - self.pl) / (2. + self.pl + self.pu)
            self.global_model = data.global_lc_model
            self.dictionary = data.lc_options
            self.numbering = data.numbering_transiting_planets
            self.numbering.sort()
            self.nplanets = len(self.numbering)
            self.model = {}
            # First, if a global model, generate array that will save this:
            if self.global_model:
                self.model['global'] = np.zeros(len(self.t))
                self.model['global_variances'] = np.zeros(len(self.t))
                self.model['deterministic'] = np.zeros(len(self.t))
            # If limb-darkening, dilution factors or eclipse depth will be shared by different instruments, set the correct variable name for each:
            self.ld_iname = {}
            self.sigmaw_iname = {}
            self.mdilution_iname = {}
            self.mflux_iname = {}
            self.fp_iname = {}
            self.aglambert_iname = {}
            self.kelphomo_iname = {}
            self.kelpinhomo_iname = {}
            self.kelpthm_iname = {}
            self.phaseoffset_iname = {}
            # (Each of these coefficients can be given for its own instruments.)
            self.cowanagol_iname = {'C1': {}, 'D1': {}, 'C2': {}, 'D2': {}}
            # To make transit depth (for batman and catwoman models) will be shared by different instruments, set the correct variable name for each:
            self.p_iname = {}
            self.p1_iname = {}
            # Since p, p1 (p2) and fp are all planetary and instrumental parameters,
            # we want to make sure that we have correct variable name for each instruments (when the instruments are shared) for _every_ planets.
            for i in self.numbering:
                self.p_iname['p' + str(i)] = {}
                self.p1_iname['p' + str(i)] = {}
                self.fp_iname['p' + str(i)] = {}
                self.aglambert_iname['p' + str(i)] = {}
                self.kelphomo_iname['p' + str(i)] = {}
                self.kelpinhomo_iname['p' + str(i)] = {}
                self.kelpthm_iname['p' + str(i)] = {}
                self.phaseoffset_iname['p' + str(i)] = {}
                for coefficient in self.cowanagol_iname:
                    self.cowanagol_iname[coefficient]['p' + str(i)] = {}
            self.ndatapoints_all_instruments = 0
            # Variable that turns to false only if there are no TTVs. Otherwise, always positive:
            self.Tflag = False
            # Variable that sets the total number of transit times in the whole dataset:
            self.N_TTVs = {}
            # Variable that sets if the T-parametrization will be True:
            self.Tparametrization = {}
            for pi in self.numbering:
                self.N_TTVs[pi] = 0.
                # Every planet needs an entry: before 2.2.11 only planets with T-parametrized TTVs had one, so a fit
                # mixing them with planets that have dt or no TTVs raised a KeyError.
                self.Tparametrization[pi] = False

            for instrument in self.inames:
                for pi in self.numbering:
                    if self.dictionary[instrument]['TTVs'][pi]['status']:
                        if self.dictionary[instrument]['TTVs'][pi][
                                'parametrization'] == 'T':
                            self.Tparametrization[pi] = True
                            self.Tflag = True
                        self.N_TTVs[pi] += self.dictionary[instrument]['TTVs'][
                            pi]['totalTTVtransits']
                self.model[instrument] = {}
                # Extract number of datapoints per instrument:
                self.ndatapoints_per_instrument[instrument] = len(
                    self.instrument_indexes[instrument])
                self.ndatapoints_all_instruments += self.ndatapoints_per_instrument[
                    instrument]
                # Extract number of linear model terms per instrument:
                if self.lm_boolean[instrument]:
                    self.lm_n[instrument] = self.lm_arguments[instrument].shape[
                        1]
                # An array of ones to copy around:
                self.model[instrument]['ones'] = np.ones( len(self.instrument_indexes[instrument]) )

                # Generate internal model variables of interest to the user. First, the lightcurve model in the notation of juliet (Mi)
                # (full lightcurve plus dilution factors and mflux):
                self.model[instrument]['M'] = np.ones(
                    len(self.instrument_indexes[instrument]))
                # Linear model (in the notation of juliet, LM):
                self.model[instrument]['LM'] = np.zeros(
                    len(self.instrument_indexes[instrument]))
                # Now, generate dictionary that will save the final full, deterministic model (M + LM):
                self.model[instrument]['deterministic'] = np.zeros(
                    len(self.instrument_indexes[instrument]))
                # Same for the errors:

                self.model[instrument]['deterministic_errors'] = np.zeros( len(self.instrument_indexes[instrument]) )
                if self.dictionary[instrument]['TransitFit'] or self.dictionary[instrument]['EclipseFit'] or self.dictionary[instrument]['TranEclFit']:

                    # First, take the opportunity to initialize transit lightcurves for each instrument:
                    if self.dictionary[instrument]['resampling']:
                        if not self.dictionary[instrument]['TransitFitCatwoman']:
                            if self.dictionary[instrument]['TransitFit']:
                                self.model[instrument]['params'], [self.model[instrument]['m'],_] = init_batman(self.times[instrument], self.dictionary[instrument]['ldlaw'],\
                                                                                                            nresampling = self.dictionary[instrument]['nresampling'],\
                                                                                                            etresampling = self.dictionary[instrument]['exptimeresampling'])
                            elif self.dictionary[instrument]['EclipseFit']:
                                self.model[instrument]['params'], [_,self.model[instrument]['m']] = init_batman(self.times[instrument], self.dictionary[instrument]['ldlaw'], \
                                                                                                            nresampling = self.dictionary[instrument]['nresampling'],\
                                                                                                            etresampling = self.dictionary[instrument]['exptimeresampling'])
                            elif self.dictionary[instrument]['TranEclFit']:
                                self.model[instrument]['params'], self.model[instrument]['m'] = init_batman(self.times[instrument], self.dictionary[instrument]['ldlaw'], \
                                                                                                            nresampling = self.dictionary[instrument]['nresampling'],\
                                                                                                            etresampling = self.dictionary[instrument]['exptimeresampling'])
                        else:
                            self.model[instrument]['params'], self.model[instrument]['m'] = init_catwoman(self.times[instrument], self.dictionary[instrument]['ldlaw'],\
                                                                                                        nresampling = self.dictionary[instrument]['nresampling'],\
                                                                                                        etresampling = self.dictionary[instrument]['exptimeresampling'],
                                                                                                          eclipse=self.dictionary[instrument]['TranEclFit'])
                    else:
                        if not self.dictionary[instrument]['TransitFitCatwoman']:
                            if self.dictionary[instrument]['TransitFit']:
                                self.model[instrument]['params'], [self.model[instrument]['m'],_] = init_batman(self.times[instrument], \
                                                                                                                self.dictionary[instrument]['ldlaw'])
                            elif self.dictionary[instrument]['EclipseFit']:
                                self.model[instrument]['params'], [_,self.model[instrument]['m']] = init_batman(self.times[instrument], \
                                                                                                                self.dictionary[instrument]['ldlaw'])
                            elif self.dictionary[instrument]['TranEclFit']:
                                self.model[instrument]['params'], self.model[instrument]['m'] = init_batman(self.times[instrument], \
                                                                                                                self.dictionary[instrument]['ldlaw'])
                        else:
                            self.model[instrument]['params'], self.model[instrument]['m'] = init_catwoman(self.times[instrument], \
                                                                                                               self.dictionary[instrument]['ldlaw'],
                                                                                                          eclipse=self.dictionary[instrument]['TranEclFit'])
                    # Individual transit lightcurves for each planet:
                    for i in self.numbering:
                        self.model[instrument]['p' + str(i)] = np.ones(
                            len(self.instrument_indexes[instrument]))

                # First, check some edge cases of user input error. First, if user decided to use a_p1 and rho, raise an error:
                if ('a_p1' in self.priors.keys()) and ('rho' in self.priors.keys()):

                    raise Exception('Priors currently define a_p1 (a/Rstar) and rho (stellar density) --- these are redundant. Please choose to fit either a_p1 or rho in your fit.')

                # Now proceed with instrument namings:
                for pname in self.priors.keys():

                    # Check if variable name is a limb-darkening coefficient:
                    if pname[0:2] == 'q1' or pname[0:2] == 'u1' or pname[0:2] == 'c1':

                        vec = pname.split('_')
                        if len(vec) > 2:

                            if instrument in vec:

                                self.ld_iname[instrument] = '_'.join(vec[1:])

                        else:

                            if instrument in vec:

                                self.ld_iname[instrument] = vec[1]

                    # Check if it is a theta LM:
                    if pname[0:5] == 'theta':
                        vec = pname.split('_')
                        theta_number = vec[0][5:]
                        if len(vec) > 2: 
                            if instrument in vec:
                                self.theta_iname[theta_number+instrument] = '_'.join(
                                    vec[1:])
                        else:
                            if instrument in vec: 
                                self.theta_iname[theta_number+instrument] = vec[1]
                    # Check if sigma_w:
                    if pname[0:7] == 'sigma_w':
                        vec = pname.split('_')
                        if len(vec) > 3: 
                            if instrument in vec: 
                                self.sigmaw_iname[instrument] = '_'.join(
                                    vec[2:])
                        else:
                            if instrument in vec: 
                                self.sigmaw_iname[instrument] = vec[2] 
                    # Check if it is a dilution factor:
                    if pname[0:9] == 'mdilution':
                        vec = pname.split('_')
                        if len(vec) > 2:
                            if instrument in vec:
                                self.mdilution_iname[instrument] = '_'.join(
                                    vec[1:])
                        else:
                            if instrument in vec:
                                self.mdilution_iname[instrument] = vec[1]
                    if pname[0:5] == 'mflux':
                        vec = pname.split('_')
                        if len(vec) > 2:
                            if instrument in vec:
                                self.mflux_iname[instrument] = '_'.join(
                                    vec[1:])
                        else:
                            if instrument in vec:
                                self.mflux_iname[instrument] = vec[1]

                    if pname[0:2] == 'fp':

                        # Note that eclipse and transit depths can be a planetary and instrumental parameter
                        vec = pname.split('_')
                        if len(vec) > 3:

                            # This is the case in which multiple instruments share an eclipse depth, e.g., fp_p1_TESS1_TESS2
                            if instrument in vec:

                                self.fp_iname[vec[1]][instrument] = '_' + '_'.join(vec[2:])

                        elif len(vec) == 3:

                            # This is the case of a single instrument with fp, e.g., fp_p1_TESS
                            if instrument in vec:
                                
                                self.fp_iname[vec[1]][instrument] = '_' + vec[2]

                        elif len(vec) == 2:
                                
                            # This adds back-compatibility so users can define a common fp for all instruments (e.g., fp_p1):
                            self.fp_iname[vec[1]][instrument] = ''

                        else:

                            raise Exception('Prior for fp is not properly defined: must be, e.g., fp_p1, fp_p1_inst or fp_p1_inst1_inst2. Currently is '+pname)
                        
                    vec = pname.split('_')
                    if vec[0] in self.cowanagol_iname and len(vec) > 1 and vec[1] in self.cowanagol_iname[vec[0]]:

                        # As fp: C1_p1 is for all instruments; C1_p1_inst and C1_p1_inst1_inst2, for the ones named
                        if len(vec) == 2:

                            self.cowanagol_iname[vec[0]][vec[1]][instrument] = ''

                        elif instrument in vec[2:]:

                            self.cowanagol_iname[vec[0]][vec[1]][instrument] = '_' + '_'.join(vec[2:])

                    if pname[0:9] == 'aglambert':

                        # Note that amplitude can be a planetary and instrumental parameter
                        vec = pname.split('_')
                        if len(vec) > 3:

                            # This is the case in which multiple instrument share the parameter
                            if instrument in vec:
                                self.aglambert_iname[vec[1]][instrument] = '_' + '_'.join(vec[2:])

                        elif len(vec) == 3:

                            # This is the case of a single instrument
                            if instrument in vec:
                                self.aglambert_iname[vec[1]][instrument] = '_' + vec[2]
                        
                        elif len(vec) == 2:

                            # This adds back-compatibility so users can define a common prior for all instruments:
                            self.aglambert_iname[vec[1]][instrument] = ''
                        
                        else:

                            raise Exception('Prior for aglambert is not properly defined: must be, e.g., aglambert_p1, aglambert_p1_inst or aglambert_p1_inst1_inst2. Currently is '+pname)
                        
                    if pname[0:10] == 'singlescat':

                        # Note that single scattering albedo can be a planetary and instrumental parameter

                        vec = pname.split('_')
                        if len(vec) > 3:

                            # This is the case in which multiple instruments share the parameter:
                            if instrument in vec:

                                self.kelphomo_iname[vec[1]][instrument] = '_' + '_'.join(vec[2:])

                        elif len(vec) == 3:

                            # This is the case of a single instrument:
                            if instrument in vec:

                                self.kelphomo_iname[vec[1]][instrument] = '_' + vec[2]

                        elif len(vec) == 2:

                            # This adds back-compatibility so users can define a common for all instruments:
                            self.kelphomo_iname[vec[1]][instrument] = ''

                        else:

                            raise Exception('Prior for singlescat is not properly defined: must be, e.g., singlescat_p1, singlescat_p1_inst or singlescat_p1_inst1_inst2. Currently is '+pname)
                        
                    if pname[0:5] == 'cml11':

                        # Note that cml11 can be a planetary and instrumental parameter
                        vec = pname.split('_')
                        if len(vec) > 3:

                            # This is the case in which multiple instruments share the parameter:
                            if instrument in vec:

                                self.kelpthm_iname[vec[1]][instrument] = '_' + '_'.join(vec[2:])

                        elif len(vec) == 3:

                            # This is the case of a single instrument:
                            if instrument in vec:

                                self.kelpthm_iname[vec[1]][instrument] = '_' + vec[2]

                        elif len(vec) == 2:

                            # This adds back-compatibility so users can define a common for all instruments:
                            self.kelpthm_iname[vec[1]][instrument] = ''

                        else:

                            raise Exception('Prior for cml11 is not properly defined: must be, e.g., cml11_p1, cml11_p1_inst or cml11_p1_inst1_inst2. Currently is '+pname)
                        
                    if pname[0:6] == 'agkelp':

                        # Note that the agkelp parameter can be a planetary and instrumental parameter
                        vec = pname.split('_')
                        if len(vec) > 3:

                            # This is the case in which multiple instruments share the parameter:
                            if instrument in vec:

                                self.kelpinhomo_iname[vec[1]][instrument] = '_' + '_'.join(vec[2:])

                        elif len(vec) == 3:

                            # This is the case of a single instrument:
                            if instrument in vec:

                                self.kelpinhomo_iname[vec[1]][instrument] = '_' + vec[2]

                        elif len(vec) == 2:

                            # This adds back-compatibility so users can define a common for all instruments:
                            self.kelpinhomo_iname[vec[1]][instrument] = ''

                        else:

                            raise Exception('Prior for agkelp is not properly defined: must be, e.g., agkelp_p1, agkelp_p1_inst or agkelp_p1_inst1_inst2. Currently is '+pname)


                    if pname[0:11] == 'phaseoffset':
                    
                        # Note that amplitude can be a planetary and instrumental parameter
                        vec = pname.split('_')
                        if len(vec) > 3:

                            # This is the case in which multiple instruments share the parameter:
                            if instrument in vec:

                                self.phaseoffset_iname[vec[1]][instrument] = '_' + '_'.join(vec[2:])

                        elif len(vec) == 3:

                            # This is the case of a single instrument:
                            if instrument in vec:

                                self.phaseoffset_iname[vec[1]][instrument] = '_' + vec[2]

                        elif len(vec) == 2:

                            # This adds back-compatibility so users can define a common for all instruments:
                            self.phaseoffset_iname[vec[1]][instrument] = ''

                        else:

                            raise Exception('Prior for phaseoffset is not properly defined: must be, e.g., phaseoffset_p1, phaseoffset_p1_inst or phaseoffset_p1_inst1_inst2. Currently is '+pname)

                    if pname[0:2] == 'p_':

                        vec = pname.split('_')
                        if len(vec) > 3:

                            # This is the case in which multiple instruments share a planet-to-star ratio, e.g., p_p1_TESS1_TESS2
                            if instrument in vec:

                                self.p_iname[vec[1]][instrument] = '_' + '_'.join(vec[2:])

                        elif len(vec) == 3:

                            # This is the case of a single instrument with p, e.g., p_p1_TESS:
                            if instrument in vec:

                                self.p_iname[vec[1]][instrument] = '_' + vec[2]

                        elif len(vec) == 2:

                            # This adds back-compatibility so users can define a common p for all instruments (e.g., p_p1):
                            self.p_iname[vec[1]][instrument] = ''

                        else:

                            raise Exception('Prior for p is not properly defined: must be, e.g., p_p1, p_p1_inst or p_p1_inst1_inst2. Currently is '+pname)

                    if pname[0:2] == 'p1':

                        vec = pname.split('_')
                        if len(vec) > 3:

                            # This is the case in which multiple instruments share a CW semi-planet-to-star ratio, e.g., p1_p1_TESS1_TESS2
                            if instrument in vec:

                                self.p1_iname[vec[1]][instrument] = '_' + '_'.join(vec[2:])

                        elif len(vec) == 3:

                            # This is the case of a single instrument with p1, e.g., p1_p1_TESS:
                            if instrument in vec: 

                                self.p1_iname[vec[1]][instrument] = '_' + vec[2]

                        elif len(vec) == 2:

                            # This adds back-compatibility so users can define a common p for all instruments (e.g., p_p1):
                            self.p1_iname[vec[1]][instrument] = ''

                        else:  

                            raise Exception('Prior for p1/p2 is not properly defined: must be, e.g., p1_p1, p1_p1_inst or p1_p1_inst1_inst2. Currently is '+pname)

            # Set the model-type to M(t):
            self.evaluate = self.evaluate_model
            self.generate = self.generate_lc_model
            # The regressors a global GP was fitted on, which evaluate conditions the GP on (also after a t= call):
            if self.global_model and self.dictionary['global_model']['GPDetrend']:
                self.original_GPregressors = copy.deepcopy(self.dictionary['global_model']['noise_model'].X)

        elif modeltype == 'rv':
            self.modeltype = 'rv'
            # Inhert times, RVs, errors, indexes, etc. from data:
            self.t = data.t_rv
            self.y = data.y_rv
            self.yerr = data.yerr_rv
            self.times = data.times_rv
            self.data = data.data_rv
            self.errors = data.errors_rv
            self.instruments = data.instruments_rv
            self.ninstruments = data.ninstruments_rv
            self.inames = data.inames_rv
            self.instrument_indexes = data.instrument_indexes_rv
            self.nlm_boolean = data.nlm_rv_boolean
            self.lm_boolean = data.lm_rv_boolean
            self.nlm_boolean = data.nlm_rv_boolean
            self.lm_arguments = data.lm_rv_arguments
            self.lm_n = {}
            self.theta_iname = {}
            self.global_model = data.global_rv_model
            self.dictionary = data.rv_options
            self.numbering = data.numbering_rv_planets
            self.numbering.sort()
            self.nplanets = len(self.numbering)
            self.model = {}
            self.ndatapoints_all_instruments = 0
            # First, if a global model, generate array that will save this:
            if self.global_model:
                self.model['global'] = np.zeros(len(self.t))
                self.model['global_variances'] = np.zeros(len(self.t))
            # Only photometry can share a parameter among instruments. Say so, instead of failing to find mu_[instrument]:
            all_instruments = list(self.inames) + list(data.inames_lc or [])
            for instrument in self.inames:
                for prefix in ['mu_', 'sigma_w_']:
                    if prefix + instrument in self.priors:
                        continue
                    for pname in self.priors:
                        shared = pname[len(prefix):].split('_')
                        if pname.startswith(prefix) and len(shared) > 1 and instrument in shared and set(shared) <= set(all_instruments):
                            raise ValueError('INPUT ERROR: ' + pname + ' is shared by several instruments, which only photometry supports. '
                                             'Give each radial-velocity instrument its own prior (' + prefix + instrument + ').')
            # Initialize radvel:
            self.model['radvel'] = init_radvel(nplanets=self.nplanets)
            # First go around all planets to compute the full RV models:
            for i in self.numbering:
                self.model['p' + str(i)] = np.ones(len(self.t))
            # Now variable to save full RV Keplerian model:
            self.model['Keplerian'] = np.ones(len(self.t))
            # Same for Keplerian + trends:
            self.model['Keplerian+Trend'] = np.ones(len(self.t))
            # Go around each instrument:
            for instrument in self.inames:
                self.model[instrument] = {}
                # Extract number of datapoints per instrument:
                self.ndatapoints_per_instrument[instrument] = len(
                    self.instrument_indexes[instrument])
                self.ndatapoints_all_instruments += self.ndatapoints_per_instrument[
                    instrument]
                # Extract number of linear model terms per instrument:
                if self.lm_boolean[instrument]:

                    self.lm_n[instrument] = self.lm_arguments[instrument].shape[1]

                # Now proceed with instrument namings:
                for pname in self.priors.keys():

                    # Check if it is a theta LM:
                    if pname[0:5] == 'theta':
                        vec = pname.split('_')
                        theta_number = vec[0][5:]
                        if len(vec) > 2:
                            if instrument in vec:
                                self.theta_iname[theta_number+instrument] = '_'.join(
                                    vec[1:])
                        else:
                            if instrument in vec:
                                self.theta_iname[theta_number+instrument] = vec[1]
                
                # Generate internal model variables of interest to the user. First, the RV model in the notation of juliet (Mi)
                # (full RV model plus offset velocity, plus trend):
                self.model[instrument]['M'] = np.ones(
                    len(self.instrument_indexes[instrument]))
                # Linear model (in the notation of juliet, LM):
                self.model[instrument]['LM'] = np.zeros(
                    len(self.instrument_indexes[instrument]))
                # Now, generate dictionary that will save the final full model (M + LM):
                self.model[instrument]['deterministic'] = np.zeros(
                    len(self.instrument_indexes[instrument]))
                # Same for the errors:
                self.model[instrument]['deterministic_errors'] = np.zeros(
                    len(self.instrument_indexes[instrument]))
                # Individual keplerians for each planet:
                for i in self.numbering:
                    self.model[instrument]['p' + str(i)] = np.ones(
                        len(self.instrument_indexes[instrument]))
                # An array of ones to copy around:
                self.model[instrument]['ones'] = np.ones(
                    len(self.t[self.instrument_indexes[instrument]]))
            # Set the model-type to M(t):
            self.evaluate = self.evaluate_model
            self.generate = self.generate_rv_model
            # The regressors a global GP was fitted on, which evaluate conditions the GP on (also after a t= call):
            if self.global_model and self.dictionary['global_model']['GPDetrend']:
                self.original_GPregressors = copy.deepcopy(self.dictionary['global_model']['noise_model'].X)
        else:

            raise Exception(
                'Model type "' + lc +
                '" not recognized. Currently it can only be "lc" for a light-curve model or "rv" for radial-velocity model.'
            )

class gaussian_process(object):
    """
    Given a juliet data object (created via juliet.load), a model type (i.e., is this a GP for a RV or lightcurve dataset) and
    an instrument name, this object generates a Gaussian Process (GP) object to use within the juliet library. Example usage:

               >>> GPmodel = juliet.gaussian_process(data, model_type = 'lc', instrument = 'TESS')

    :param data (juliet.load object)
        Object containing all the information about the current dataset. This will help in determining the type of kernel
        the input instrument has and also if the instrument has any errors associated with it to initialize the kernel.

    :param model_type: (string)
        A string defining the type of data the GP will be modelling. Can be either ``lc`` (for photometry) or ``rv`` (for radial-velocities).
        (:class:`juliet.astrometry_likelihood` uses ``astrometry``, with an object of its own as ``data``.)

    :param instrument: (string)
        A string indicating the name of the instrument the GP is being applied to. This string simplifies cross-talk with juliet's ``posteriors``
        dictionary.

    :param george_hodlr: (optional, boolean)
        If True, this uses George's HODLR solver (faster).

    """

    def get_kernel_name(self, priors):

        # First, check all the GP variables in the priors file that are of the form GP_variable_instrument1_instrument2_...:
        variables_that_match = []
        for pname in priors.keys():
            vec = pname.split('_')
            # (The instrument is looked for after the variable name, which may be the same: B, C, L, Q...)
            if (vec[0] == 'GP') and (self.instrument in vec[2:]):
                variables_that_match = variables_that_match + [vec[1]]
        # Now we have all the variables that match the current instrument in variables_that_match. Check which of the
        # implemented GP models gives a perfect match to all the variables; that will give us the name of the kernel:
        n_variables_that_match = len(variables_that_match)
        if n_variables_that_match == 0:
            raise Exception(
                'Input error: it seems instrument ' + self.instrument +
                ' has no defined priors in the prior file for a Gaussian Process. Check the prior file and try again.'
            )

        for kernel_name in self.all_kernel_variables.keys():
            counter = 0
            for variable_name in self.all_kernel_variables[kernel_name]:
                if variable_name in variables_that_match:
                    counter += 1
            if (n_variables_that_match
                    == counter) and (len(self.all_kernel_variables[kernel_name])
                                     == n_variables_that_match):
                return kernel_name

        raise ValueError(
            'INPUT ERROR: the GP parameters of instrument ' + self.instrument + ' (' +
            ', '.join('GP_' + name for name in variables_that_match) + ') are not those of any kernel. The kernels are:\n' +
            '\n'.join('  ' + kernel_name + ': ' + ', '.join('GP_' + name for name in names)
                      for kernel_name, names in self.all_kernel_variables.items()))

    def init_GP(self):
        if self.use_celerite:
            self.GP = celerite.GP(self.kernel, mean=0.0)
        else:
            if self.global_GP:
                if self.george_hodlr:
                    self.GP = george.GP(self.kernel, mean = 0.0, fit_mean = False,\
                                        fit_white_noise = False, solver = george.HODLRSolver)
                else:
                    self.GP = george.GP(self.kernel, mean = 0.0, fit_mean = False,\
                                        fit_white_noise = False)
            else:
                # (Note no jitter kernel is given, as with george one defines this in the george.GP call):
                jitter_term = george.modeling.ConstantModel(1.)
                if self.george_hodlr:
                    self.GP = george.GP(self.kernel, mean = 0.0, fit_mean = False, white_noise = jitter_term,\
                                        fit_white_noise = True, solver = george.HODLRSolver)
                else:
                    self.GP = george.GP(self.kernel, mean = 0.0, fit_mean = False, white_noise = jitter_term,\
                                        fit_white_noise = True)
        self.compute_GP()

    def predict(self, residuals, X):
        """
        The GP's mean prediction at X, conditioned on the residuals at the regressors the GP was computed on.

        celerite's predict (0.4) overflows when the regressor jumps between two consecutive data points by more than
        about 709 / c, with c the decay rate of a term, and returns inf or NaN from there on. Across a gap where even the
        slowest term has decayed by more than e^-700, the data on either side are independent to double precision. So
        the data are split at those gaps, and each prediction point is conditioned on the block of data nearest to it
        (it is zero if even that block is farther than the same limit). Without such gaps, celerite predicts as before.

        celerite's predict also needs X in ascending order, and returns wrong values, without an error, if it isn't. So X
        is sorted for it, and the prediction is returned in the order of the X given.
        """
        if not self.use_celerite:
            return self.GP.predict(residuals, X, return_var=False, return_cov=False)
        X = np.ravel(X)
        if np.any(np.diff(X) < 0.):
            order = np.argsort(X)
            prediction = np.zeros(len(X))
            prediction[order] = self.predict(residuals, X[order])
            return prediction
        if self.order is not None:
            residuals = np.asarray(residuals)[self.order]
        coefficients = self.GP.kernel.coefficients
        rates = np.concatenate([coefficients[1], coefficients[4]])
        t = np.ravel(self.GP._t)
        if len(rates) == 0 or np.min(rates) <= 0. or len(t) < 2:
            return self.GP.predict(residuals, X, return_var=False, return_cov=False)
        independent = 700. / np.min(rates)
        starts = np.concatenate([[0], np.where(np.diff(t) > independent)[0] + 1])
        if len(starts) == 1:
            return self.GP.predict(residuals, X, return_var=False, return_cov=False)
        ends = np.concatenate([starts[1:], [len(t)]])
        # Distance from each prediction point to each block of data (0 inside a block):
        distance = np.maximum(t[starts][None, :] - X[:, None], X[:, None] - t[ends - 1][None, :]).clip(min=0.)
        nearest = np.argmin(distance, axis=1)
        prediction = np.zeros(len(X))
        yerr = np.ravel(self.GP._yerr)
        for block, (start, end) in enumerate(zip(starts, ends)):
            points = np.where((nearest == block) & (distance[:, block] <= independent))[0]
            if len(points) == 0:
                continue
            gp = celerite.GP(self.GP.kernel, mean=0.0)
            gp.compute(t[start:end], yerr[start:end])
            prediction[points] = gp.predict(np.asarray(residuals)[start:end], X[points], return_cov=False)
        return prediction

    def log_likelihood(self, residuals):
        """Log-likelihood of the residuals, given in the order of the data."""
        return self.GP.log_likelihood(residuals if self.order is None else residuals[self.order])

    def compute_GP(self, X=None):
        if self.order is not None:
            # celerite needs the regressors in ascending order (see __init__):
            self.GP.compute((self.X if X is None else X)[self.order],
                            **({} if self.yerr is None else {'yerr': self.yerr[self.order]}))
        elif self.yerr is not None:
            if X is None:
                self.GP.compute(self.X, yerr=self.yerr)
            else:
                self.GP.compute(X, yerr=self.yerr)
        else:
            if X is None:
                self.GP.compute(self.X)
            else:
                self.GP.compute(X)

    def set_input_instrument(self, input_variables):

        # This function sets the "input instrument" (self.input_instrument) name for each variable (self.variables).
        # If, for example, GP_Prot_TESS_K2_rv and GP_Gamma_TESS, and self.variables = ['Prot','Gamma'],
        # then self.input_instrument = ['TESS_K2_rv','TESS'].
        for i in range(len(self.variables)):
            GPvariable = self.variables[i]
            for pnames in input_variables.keys():
                vec = pnames.split('_')
                if (vec[0] == 'GP') and (GPvariable == vec[1]) and (self.instrument in vec[2:]):
                    self.input_instrument.append('_'.join(vec[2:]))

    def set_parameter_vector(self, parameter_values):
        # To update the parameters, we have to transform the juliet inputs to celerite/george inputs. Update this
        # depending on the kernel under usage. For this, we first define a base_index variable that will define the numbering
        # of the self.parameter_vector. The reason for this is that the dimensions of the self.parameter_vector array is
        # different if the GP is global (i.e., self.global_GP is True --- meaning a unique GP is fitted to all instruments) or
        # not (self.global_GP is False --- meaning a different GP per instrument is fitted). If the former, the jitter terms are
        # modified directly by changing the self.yerr vector; in the latter, we have to manually add a jitter term in the GP parameter
        # vector. This base_index is only important for the george kernels though --- an if statement suffices for the celerite ones.
        base_index = 0
        if (self.kernel_name == 'SEKernel') or (self.kernel_name
                                                == 'M32Kernel'):
            if not self.global_GP:
                self.parameter_vector[base_index] = np.log(
                    (parameter_values['sigma_w_' + self.jitter_instrument] *
                     self.sigma_factor)**2)
                base_index += 1
            # george adds this constant up once per dimension of the kernel, so we divide the variance by them:
            self.parameter_vector[base_index] = np.log(
                (parameter_values['GP_sigma_' + self.input_instrument[0]] *
                 self.sigma_factor)**2. / self.nX)
            alpha_name = 'alpha' if self.kernel_name == 'SEKernel' else 'malpha'
            for i in range(self.nX):
                self.parameter_vector[base_index + 1 + i] = np.log(
                    1. / parameter_values[f'GP_{alpha_name}' + str(i) + '_' +
                                          self.input_instrument[1 + i]])
        elif self.kernel_name == 'ExpSineSquaredSEKernel':
            if not self.global_GP:
                self.parameter_vector[base_index] = np.log(
                    (parameter_values['sigma_w_' + self.jitter_instrument] *
                     self.sigma_factor)**2)
                base_index += 1
            self.parameter_vector[base_index] = np.log(
                (parameter_values['GP_sigma_' + self.input_instrument[0]] *
                 self.sigma_factor)**2.)
            self.parameter_vector[base_index + 1] = np.log(
                1. / (parameter_values['GP_alpha_' + self.input_instrument[1]]))
            # Unlike the others, george's ExpSine2Kernel gamma is not a logarithm in the parameter vector:
            self.parameter_vector[base_index + 2] = parameter_values[
                'GP_Gamma_' + self.input_instrument[2]]
            self.parameter_vector[base_index + 3] = np.log(
                parameter_values['GP_Prot_' + self.input_instrument[3]])
        elif self.kernel_name == 'CeleriteQPKernel':
            self.parameter_vector[0] = np.log(
                parameter_values['GP_B_' + self.input_instrument[0]])
            self.parameter_vector[1] = np.log(
                parameter_values['GP_L_' + self.input_instrument[1]])
            self.parameter_vector[2] = np.log(
                parameter_values['GP_Prot_' + self.input_instrument[2]])
            self.parameter_vector[3] = np.log(
                parameter_values['GP_C_' + self.input_instrument[3]])
            if not self.global_GP:
                self.parameter_vector[4] = np.log(
                    parameter_values['sigma_w_' + self.jitter_instrument] *
                    self.sigma_factor)
        elif self.kernel_name == 'CeleriteExpKernel':
            self.parameter_vector[0] = np.log(
                parameter_values['GP_sigma_' + self.input_instrument[0]])
            self.parameter_vector[1] = np.log(
                parameter_values['GP_timescale_' + self.input_instrument[1]])
            if not self.global_GP:
                self.parameter_vector[2] = np.log(
                    parameter_values['sigma_w_' + self.jitter_instrument] *
                    self.sigma_factor)
        elif self.kernel_name == 'CeleriteMaternKernel':
            self.parameter_vector[0] = np.log(
                parameter_values['GP_sigma_' + self.input_instrument[0]])
            self.parameter_vector[1] = np.log(
                parameter_values['GP_rho_' + self.input_instrument[1]])
            if not self.global_GP:
                self.parameter_vector[2] = np.log(
                    parameter_values['sigma_w_' + self.jitter_instrument] *
                    self.sigma_factor)
        elif self.kernel_name == 'CeleriteMaternExpKernel':
            self.parameter_vector[0] = np.log(
                parameter_values['GP_sigma_' + self.input_instrument[0]])
            self.parameter_vector[1] = np.log(
                parameter_values['GP_timescale_' + self.input_instrument[1]])
            self.parameter_vector[3] = np.log(
                parameter_values['GP_rho_' + self.input_instrument[2]])
            if not self.global_GP:
                self.parameter_vector[4] = np.log(
                    parameter_values['sigma_w_' + self.jitter_instrument] *
                    self.sigma_factor)
        elif self.kernel_name == 'CeleriteSHOKernel':
            self.parameter_vector[0] = np.log(
                parameter_values['GP_S0_' + self.input_instrument[0]])
            self.parameter_vector[1] = np.log(
                parameter_values['GP_Q_' + self.input_instrument[1]])
            self.parameter_vector[2] = np.log(
                parameter_values['GP_omega0_' + self.input_instrument[2]])
            
            if not self.global_GP:

                self.parameter_vector[3] = np.log(
                    parameter_values['sigma_w_' + self.jitter_instrument] *
                    self.sigma_factor)
                
        elif self.kernel_name == 'CeleriteDoubleSHOKernel':
            # The parametrization follows the "RotationTerm" implemented in
            # celerite2 https://celerite2.readthedocs.io/en/latest/api/python/#celerite2.terms.RotationTerm
            sigma = parameter_values['GP_sigma_' + self.input_instrument[0]]
            Q0 = parameter_values['GP_Q0_' + self.input_instrument[1]]
            P = parameter_values['GP_period_' + self.input_instrument[2]]
            f = parameter_values['GP_f_' + self.input_instrument[3]]
            dQ = parameter_values['GP_dQ_' + self.input_instrument[4]]

            Q1 = 1 / 2 + Q0 + dQ
            omega1 = 4 * np.pi * Q1 / (P * np.sqrt(4 * Q1**2 - 1))
            S1 = sigma**2 / ((1 + f) * omega1 * Q1)

            Q2 = 1 / 2 + Q0
            omega2 = 8 * np.pi * Q2 / (P * np.sqrt(4 * Q2**2 - 1))
            S2 = f * sigma**2 / ((1 + f) * omega2 * Q2)

            self.parameter_vector[0] = np.log(S1)
            self.parameter_vector[1] = np.log(Q1)
            self.parameter_vector[2] = np.log(omega1)
            self.parameter_vector[3] = np.log(S2)
            self.parameter_vector[4] = np.log(Q2)
            self.parameter_vector[5] = np.log(omega2)

            if not self.global_GP:

                self.parameter_vector[6] = np.log(
                    parameter_values['sigma_w_' + self.jitter_instrument] *
                    self.sigma_factor)

        elif self.kernel_name == 'CeleriteTripleSHOKernel':
            self.parameter_vector[0] = np.log(
                parameter_values['GP_S0_' + self.input_instrument[0]])
            self.parameter_vector[1] = np.log(
                parameter_values['GP_Q0_' + self.input_instrument[1]])
            self.parameter_vector[2] = np.log(
                2 * np.pi /
                parameter_values['GP_period_' + self.input_instrument[2]])
            self.parameter_vector[3] = np.log(
                parameter_values['GP_f_' + self.input_instrument[3]] *
                parameter_values['GP_S0_' + self.input_instrument[0]])
            self.parameter_vector[4] = np.log(
                parameter_values['GP_Q0_' + self.input_instrument[1]] -
                parameter_values['GP_dQ_' + self.input_instrument[4]])
            self.parameter_vector[5] = np.log(
                np.pi /
                parameter_values['GP_period_' + self.input_instrument[2]])
            self.parameter_vector[6] = np.log(
                parameter_values['GP_S0sc_' + self.input_instrument[5]])
            self.parameter_vector[7] = np.log(
                parameter_values['GP_omega0sc_' + self.input_instrument[6]])

            if not self.global_GP:
                self.parameter_vector[8] = np.log(
                    parameter_values['sigma_w_' + self.jitter_instrument] *
                    self.sigma_factor)
        
        # For Matern+SHO kernel
        elif self.kernel_name == 'CeleriteMaternSHOKernel':
            self.parameter_vector[0] = np.log(parameter_values['GP_sigma_'+self.input_instrument[0]])
            self.parameter_vector[1] = np.log(parameter_values['GP_rho_'+self.input_instrument[1]])
            self.parameter_vector[2] = np.log(parameter_values['GP_S0_'+self.input_instrument[2]])
            self.parameter_vector[3] = np.log(parameter_values['GP_Q_'+self.input_instrument[3]])
            self.parameter_vector[4] = np.log(parameter_values['GP_omega0_'+self.input_instrument[4]])
            if not self.global_GP:
                self.parameter_vector[5] = np.log(parameter_values['sigma_w_' + self.jitter_instrument]*self.sigma_factor)
                
        self.GP.set_parameter_vector(self.parameter_vector)

    def __init__(self,
                 data,
                 model_type,
                 instrument,
                 george_hodlr=True,
                 matern_eps=0.01):
        self.isInit = False
        # The order in which celerite gets the data, if it isn't the one given by the user:
        self.order = None
        self.model_type = model_type.lower()
        # Perform changes that define the model_type. For example, the juliet input sigmas (both jitters and GP amplitudes) are
        # given in ppm in the input files, whereas for RVs they have the same units as the input RVs. This conversion factor is
        # defined by the model_type:
        if self.model_type == 'lc':
            if instrument is None:
                instrument = 'lc'
            self.sigma_factor = 1e-6
        elif self.model_type == 'rv':
            if instrument is None:
                instrument = 'rv'
            self.sigma_factor = 1.
        elif self.model_type == 'astrometry':
            self.sigma_factor = 1.
        else:
            raise Exception(
                'Model type ' + model_type +
                ' currently not supported. Only "lc" or "rv" can serve as inputs for now.'
            )

        # Name of input instrument if given:
        self.instrument = instrument
        # Name of its jitter, sigma_w_[jitter_instrument]: several instruments may share one (e.g., sigma_w_TESS1_TESS2):
        self.jitter_instrument = instrument
        for pname in data.priors.keys():
            vec = pname.split('_')
            if (vec[:2] == ['sigma', 'w']) and (instrument in vec[2:]):
                self.jitter_instrument = '_'.join(vec[2:])

        # Initialize global model variable:
        self.global_GP = False

        # Extract information from the data object:
        if self.model_type == 'lc':
            # Save input predictor:
            if instrument == 'lc':
                self.X = data.GP_lc_arguments['lc']
                self.global_GP = True
            else:
                self.X = data.GP_lc_arguments[instrument]
            # Save errors (if any):
            if data.yerr_lc is not None:
                if instrument != 'lc':
                    self.yerr = data.yerr_lc[
                        data.instrument_indexes_lc[instrument]]
                else:
                    self.yerr = data.yerr_lc
            else:
                self.yerr = None
        elif self.model_type == 'rv':
            # Save input predictor:
            if instrument == 'rv':
                self.X = data.GP_rv_arguments['rv']
                self.global_GP = True
            else:
                self.X = data.GP_rv_arguments[instrument]
            # Save errors (if any):
            if data.yerr_rv is not None:
                if instrument != 'rv':
                    self.yerr = data.yerr_rv[
                        data.instrument_indexes_rv[instrument]]
                else:
                    self.yerr = data.yerr_rv
            else:
                self.yerr = None
        elif self.model_type == 'astrometry':
            self.X, self.yerr = data.GP_astrometry_arguments[instrument], data.yerr_astrometry[instrument]

        # (celerite gives the errors the type of the regressors: with integers, it would drop their decimals.)
        self.X = np.asarray(self.X, dtype=float)

        # Fix sizes of regressors if wrong:
        if len(self.X.shape) == 2:
            if self.X.shape[1] != 1:
                self.nX = self.X.shape[1]
            else:
                self.X = self.X[:, 0]
                self.nX = 1
        else:
            self.nX = 1

        # Define all possible kernels available by the object:
        self.all_kernel_variables = {}
        self.all_kernel_variables['SEKernel'] = ['sigma']
        self.all_kernel_variables['M32Kernel'] = ['sigma']
        for i in range(self.nX):
            self.all_kernel_variables['SEKernel'] = self.all_kernel_variables[
                'SEKernel'] + ['alpha' + str(i)]
            self.all_kernel_variables['M32Kernel'] = self.all_kernel_variables[
                'M32Kernel'] + ['malpha' + str(i)]
        self.all_kernel_variables['ExpSineSquaredSEKernel'] = [
            'sigma', 'alpha', 'Gamma', 'Prot'
        ]
        self.all_kernel_variables['CeleriteQPKernel'] = ['B', 'L', 'Prot', 'C']
        self.all_kernel_variables['CeleriteExpKernel'] = ['sigma', 'timescale']
        self.all_kernel_variables['CeleriteMaternKernel'] = ['sigma', 'rho']
        self.all_kernel_variables['CeleriteMaternExpKernel'] = [
            'sigma', 'timescale', 'rho'
        ]
        self.all_kernel_variables['CeleriteSHOKernel'] = ['S0', 'Q', 'omega0']
        self.all_kernel_variables['CeleriteDoubleSHOKernel'] = [
            'sigma', 'Q0', 'period', 'f', 'dQ'
        ]
        # For Matern+SHO kernel
        self.all_kernel_variables['CeleriteMaternSHOKernel'] = ['sigma', 'rho', 'S0', 'Q', 'omega0']

        # Find kernel name (and save it to self.kernel_name):
        self.kernel_name = self.get_kernel_name(data.priors)
        # Initialize variable for the GP object:
        self.GP = None
        # Are we using celerite?
        self.use_celerite = False
        # Are we using george_hodlr?
        if george_hodlr:
            self.george_hodlr = True
        else:
            self.george_hodlr = False
        # Initialize variable that sets the "instrument" name for each variable (self.variables below). If, for example,
        # GP_Prot_TESS_K2_RV and GP_Gamma_TESS, and self.variables = [Prot,Gamma], then self.instrument_variables = ['TESS_K2_RV','TESS'].
        self.input_instrument = []

        # Initialize each kernel on the GP object. First, set the variables to the ones defined above. Then initialize the
        # actual kernel:
        self.variables = self.all_kernel_variables[self.kernel_name]
        phantomvariable = 0
        if self.kernel_name == 'SEKernel':
            # Generate GPExpSquared base kernel:
            self.kernel = 1. * george.kernels.ExpSquaredKernel(
                np.ones(self.nX), ndim=self.nX, axes=range(self.nX))
            # (Note no jitter kernel is given, as with george one defines this in the george.GP call):
        elif self.kernel_name == 'M32Kernel':
            # Generate GPMatern32 base kernel:
            self.kernel = 1. * george.kernels.Matern32Kernel(
                np.ones(self.nX), ndim=self.nX, axes=range(self.nX))
            # (Note no jitter kernel is given, as with george one defines this in the george.GP call):
        elif self.kernel_name == 'ExpSineSquaredSEKernel':
            # Generate the kernels:
            K1 = 1. * george.kernels.ExpSquaredKernel(metric=1.0)
            K2 = george.kernels.ExpSine2Kernel(gamma=1.0, log_period=1.0)
            self.kernel = K1 * K2
            # (Note no jitter kernel is given, as with george one defines this in the george.GP call):
        elif self.kernel_name == 'CeleriteQPKernel':
            # Generate rotational kernel:
            rot_kernel = terms.TermSum(RotationTerm(log_amp=np.log(10.),\
                                                    log_timescale=np.log(10.0),\
                                                    log_period=np.log(3.0),\
                                                    log_factor=np.log(1.0)))
            # Jitter term:
            kernel_jitter = terms.JitterTerm(np.log(100 * 1e-6))
            # Wrap GP kernel and object:

            if self.instrument in ['rv', 'lc']:

                self.kernel = rot_kernel
            else:
                self.kernel = rot_kernel + kernel_jitter
            # We are using celerite:
            self.use_celerite = True
        elif self.kernel_name == 'CeleriteExpKernel':
            # Generate exponential kernel:
            exp_kernel = terms.RealTerm(log_a=np.log(10.), log_c=np.log(10.))
            # Jitter term:
            kernel_jitter = terms.JitterTerm(np.log(100 * 1e-6))
            # Wrap GP kernel and object:
            if self.instrument in ['rv', 'lc']:
                self.kernel = exp_kernel
            else:
                self.kernel = exp_kernel + kernel_jitter
            # We are using celerite:
            self.use_celerite = True
        elif self.kernel_name == 'CeleriteMaternKernel':
            # Generate matern kernel:
            matern_kernel = terms.Matern32Term(log_sigma=np.log(10.),
                                               log_rho=np.log(10.),
                                               eps=matern_eps)
            # Jitter term:
            kernel_jitter = terms.JitterTerm(np.log(100 * 1e-6))
            # Wrap GP kernel and object:
            if self.instrument in ['rv', 'lc']:
                self.kernel = matern_kernel
            else:
                self.kernel = matern_kernel + kernel_jitter
            # We are using celerite:
            self.use_celerite = True
        elif self.kernel_name == 'CeleriteMaternExpKernel':
            # Generate matern and exponential kernels:
            matern_kernel = terms.Matern32Term(log_sigma=np.log(10.),
                                               log_rho=np.log(10.),
                                               eps=matern_eps)
            exp_kernel = terms.RealTerm(log_a=np.log(10.), log_c=np.log(10.))
            # Jitter term:
            kernel_jitter = terms.JitterTerm(np.log(100 * 1e-6))
            # Wrap GP kernel and object:
            if self.instrument in ['rv', 'lc']:
                self.kernel = exp_kernel * matern_kernel
            else:

                self.kernel = exp_kernel * matern_kernel + kernel_jitter

            # We add a phantom variable because we want to leave index 2 without value ON PURPOSE: the idea is
            # that here, that is always 0 (because this defines the log(sigma) of the matern kernel in the
            # multiplication, which we set to 1).
            phantomvariable = 1
            # We are using celerite:
            self.use_celerite = True
        elif self.kernel_name == 'CeleriteSHOKernel':
            # Generate kernel:
            sho_kernel = terms.SHOTerm(log_S0=np.log(10.),
                                       log_Q=np.log(10.),
                                       log_omega0=np.log(10.))
            # Jitter term:
            kernel_jitter = terms.JitterTerm(np.log(100 * 1e-6))
            # Wrap GP kernel and object:
            if self.instrument in ['rv', 'lc']:
                self.kernel = sho_kernel
            else:
                self.kernel = sho_kernel + kernel_jitter
            # We are using celerite:
            self.use_celerite = True
        elif self.kernel_name == 'CeleriteDoubleSHOKernel':
            # Generate kernel
            #This kernel is adapted from the "RotationTerm" in celerite2 https://celerite2.readthedocs.io/en/latest/api/python/#celerite2.terms.RotationTerm
            sho_kernel1 = terms.SHOTerm(log_S0=np.log(10.),
                                        log_Q=np.log(10.),
                                        log_omega0=np.log(10.))
            sho_kernel2 = terms.SHOTerm(log_S0=np.log(10.),
                                        log_Q=np.log(10.),
                                        log_omega0=np.log(10.))

            double_sho_kernel = sho_kernel1 + sho_kernel2

            phantomvariable = 1
            # Jitter term:
            kernel_jitter = terms.JitterTerm(np.log(100 * 1e-6))
            # Wrap GP kernel and object:
            if self.instrument in ['rv', 'lc']:
                self.kernel = double_sho_kernel
            else:
                self.kernel = double_sho_kernel + kernel_jitter
            # We are using celerite:
            self.use_celerite = True
        ## For Matern+SHO kernel
        elif self.kernel_name == 'CeleriteMaternSHOKernel':
            # Matern kernel:
            matern_kernel = terms.Matern32Term(log_sigma=np.log(10.), log_rho=np.log(10.), eps = matern_eps)
            # SHO kernel:
            sho_kernel = terms.SHOTerm(log_S0=np.log(10.), log_Q=np.log(10.),log_omega0=np.log(10.))
            # Jitter term:
            kernel_jitter = terms.JitterTerm(np.log(100*1e-6))
            # Wrap GP kernel and object:
            if self.instrument in ['rv','lc']:
                self.kernel = matern_kernel + sho_kernel
            else:
                self.kernel = matern_kernel + sho_kernel + kernel_jitter
            # And we are using celerite
            self.use_celerite = True
        # Check if use_celerite is True; if True, check that the regressor is ordered:
        if self.use_celerite and self.X.ndim == 1:
            # (Ascending: celerite doesn't accept a descending one.)
            if np.count_nonzero(self.X - self.X[np.argsort(self.X)]) == 0:
                self.init_GP()
                self.isInit = True
            elif not self.global_GP and np.all(np.isfinite(self.X)):
                # The GP of one instrument gives celerite the data in this order. The data, and what the model returns, stay in
                # the order given by the user. (For a global GP, load orders the data itself: see load.sort_GP.)
                self.order = np.argsort(self.X, kind='stable')
                self.init_GP()
                self.isInit = True
        elif not self.use_celerite:
            self.init_GP()
            self.isInit = True

        if self.global_GP:
            # If instrument is 'rv' or 'lc', assume GP object will fit for a global GP
            # (e.g., global photometric signal, or global RV signal) that assumes a given
            # GP realization for all instruments (but allows different jitters for each
            # instrument, added in quadrature to the self.yerr):
            self.parameter_vector = np.zeros(
                len(self.variables) + phantomvariable)
        else:
            # If GP per instrument, then there is one jitter term per instrument directly added in the model:
            self.parameter_vector = np.zeros(
                len(self.variables) + 1 + phantomvariable)
        self.set_input_instrument(data.priors)
