"""
Astrometry, alone or in a joint fit with transits and radial-velocities. The model is in ``juliet/models/astrometry.py``. This
file finds its parameters among the priors of a fit, and computes its likelihood.
"""
import copy
import functools
import re
import types
import warnings

import numpy as np

from . import orbits
from .models import astrometry as sky

__all__ = ['astrometry_likelihood']

# J2017.5 (BJD), the reference epoch of Gaia DR4:
GAIA_DR4_EPOCH = 2457936.875

# The (optional) acceleration of the star:
ACCELERATION = ('accelra', 'acceldec')

# What juliet.fit returns for parameters that no model accepts:
IMPOSSIBLE = -1e101


@functools.lru_cache(maxsize=16)
def _find_parameters(names, instruments):
    """
    Finds the parameters of the astrometric model among the names of all the parameters of a fit (a tuple).

    :return: ``planets, offsets``: for each planet that has an orbit on the sky, {parameter: its name in the fit}, and the same for
        each instrument. E.g., ``{1: {'P': 'P_p1', ...}}`` and ``{'Gaia': {'dra': 'dra_Gaia', ...}}``.
    """
    missing = [name for name in ('plx', 'pmra', 'pmdec') if name not in names]
    if any(name in names for name in ACCELERATION):
        missing += ['{} (needed with {})'.format(*pair) for pair in (ACCELERATION, ACCELERATION[::-1]) if pair[0] not in names]
    offsets = {}
    for instrument in instruments:
        offsets[instrument] = {}
        for parameter in ('dra', 'ddec', 'sigma_w'):
            # Instruments can share a parameter, as in the other models (e.g., sigma_w_Gaia_Hipparcos):
            found = [name for name in names if name.startswith(parameter + '_')
                     and instrument in name[len(parameter) + 1:].split('_')]
            if len(found) > 1:
                raise ValueError('INPUT ERROR: {} are the same parameter of the astrometry of {}. Give only one.'.format(
                    ' and '.join(found), instrument))
            if found:
                offsets[instrument][parameter] = found[0]
            else:
                missing.append(parameter + '_' + instrument)

    # A planet has an orbit on the sky if the position angle of its node is given:
    planets = {}
    for number in sorted(int(name[7:]) for name in names if re.fullmatch('Omega_p[0-9]+', name)):

        def given(*parameters):
            return {parameter: '{}_p{}'.format(parameter, number) for parameter in parameters
                    if '{}_p{}'.format(parameter, number) in names}

        planet = given('P', 't0', 'Omega')
        if len(given('P', 't0')) < 2 and any(name.startswith('T_p{}_'.format(number)) for name in names):
            raise ValueError('INPUT ERROR: the orbit of p{0} on the sky needs P_p{0} and t0_p{0}, so its transit-timing variations have to '
                             'be given as perturbations (dt_p{0}_instrument_n) and not as transit times (T_p{0}_instrument_n).'.format(number))
        missing += ['{}_p{}'.format(parameter, number) for parameter in ('P', 't0') if parameter not in planet]

        # The eccentricity, in any of the three forms that juliet accepts:
        forms = [('ecc', 'omega'), ('ecosomega', 'esinomega'), ('secosomega', 'sesinomega')]
        complete = [form for form in forms if len(given(*form)) == 2]
        if len(complete) > 1:
            raise ValueError('INPUT ERROR: the eccentricity of p{} is given in more than one way: {}.'.format(
                number, ', '.join(name for form in complete for name in given(*form).values())))
        if complete:
            planet.update(given(*complete[0]))
        else:
            missing.append('ecc_p{0} and omega_p{0} (for a circular orbit, fixed to 0 and 90)'.format(number))

        # The inclination. The one of a planet that transits is that of its transit model: it comes from the impact parameter
        # (in either of its two parametrizations) and the stellar density (or the semi-major axis in stellar radii). If both are
        # given, the transit model uses the density.
        inclination, transit = given('inc', 'cosi'), given('r1', 'r2') if given('r1') else given('b')
        if len(inclination) > 1:
            raise ValueError('INPUT ERROR: inc_p{0} and cosi_p{0} are both given. Give only one.'.format(number))
        if transit:
            if inclination:
                raise ValueError('INPUT ERROR: p{0} has {1} and {2}, and both define the inclination of its orbit. Remove {1}: the '
                                 'inclination of a planet with transits is computed from its impact parameter.'.format(
                                     number, *inclination.values(), ' and '.join(transit.values())))
            if 'r1' in transit and 'r2' not in transit:
                missing.append('r2_p{}'.format(number))
            if 'rho' in names:
                transit['rho'] = 'rho'
            elif given('a'):
                transit.update(given('a'))
            else:
                missing.append('a_p{} or rho'.format(number))
            planet.update(transit)
        elif not inclination:
            missing.append('inc_p{0} or cosi_p{0} (or, if it transits, b_p{0})'.format(number))
        planet.update(inclination)

        # The size of the orbit. With alphastar, K is free to differ (the photocenter of a binary is not at its brightest star):
        size = given('alphastar') or given('K')
        if not size:
            missing.append('alphastar_p{0} or K_p{0}'.format(number))
        planet.update(size)
        planets[number] = planet

    for name in names:
        match = re.fullmatch('(alphastar|inc|cosi)_p([0-9]+)', name)
        if match and int(match.group(2)) not in planets:
            missing.append('Omega_p{} (needed with {})'.format(match.group(2), name))

    if missing:
        raise ValueError('INPUT ERROR: there are no priors (or values) for these parameters of the astrometry: {}.'.format(
            '; '.join(missing)))
    return planets, offsets


def _gp_parameters(names, instrument):
    """The names of the parameters of the Gaussian process of an instrument (e.g., GP_sigma_Gaia, or GP_Prot_TESS_Gaia if it is shared)."""
    return [name for name in names if name.startswith('GP_') and instrument in name.split('_')[2:]]


class astrometry_likelihood(object):
    """
    The likelihood of along-scan astrometry, such as the epoch astrometry of Gaia. Give it to :class:`juliet.load` as
    ``extra_loglikelihood`` to fit it, either alone or with transits and radial-velocities. Example usage:

               >>> t, abscissa, err, scan_angle, parallax_factor = juliet.get_all_Gaia_data('Gaia-4')
               >>> gaia = juliet.astrometry_likelihood(t, abscissa, err, scan_angle, parallax_factor)
               >>> dataset = juliet.load(priors=priors, extra_loglikelihood=gaia, out_folder='my_fit')
               >>> results = dataset.fit()
               >>> model = results.astrometry.evaluate('Gaia')

    The model is the position, proper motion and parallax of the star, and its orbit around the barycenter for each planet that has
    an ``Omega_p1``, ``Omega_p2``, etc., in the priors. If the planet also transits, its inclination is the one of the transit model.
    With ``accelra`` and ``acceldec`` in the priors, the proper motion changes with time at a constant rate. With the parameters of one
    of juliet's Gaussian processes in the priors (e.g., ``GP_sigma_Gaia`` and ``GP_rho_Gaia``), the errors are correlated.
    The parameters are described in :ref:`priorsnparameters`.

    After the fit, ``results.astrometry`` is a copy of this object that has the priors and the posterior samples, as ``results.lc``
    and ``results.rv`` do. The data are in its attributes ``t``, ``abscissa``, ``err``, ``scan_angle`` and ``parallax_factor``:
    dictionaries with an array for each instrument, e.g., ``results.astrometry.abscissa['Gaia']``.

    :param t: (array, or dictionary)
        Times of the measurements, in BJD. Each of the data inputs can be an array, or (all of them) a dictionary with an array for
        each instrument, as ``t_rv`` in :class:`juliet.load`.

    :param abscissa: (array, or dictionary)
        Position of the star along the scan with respect to a fixed point of the sky, in mas.

    :param err: (array, or dictionary)
        Errors of ``abscissa``, in mas.

    :param scan_angle: (array, or dictionary)
        Position angle of each scan, in degrees, from north through east: 0 is a scan towards the north and 90 one towards the east.

    :param parallax_factor: (array, or dictionary)
        Change of ``abscissa`` for a parallax of 1 mas.

    :param instrument: (optional, string)
        Name of the instrument, if the data are given as arrays. It is the one in ``dra_Gaia``, ``ddec_Gaia`` and ``sigma_w_Gaia``. No
        photometric or radial-velocity instrument of the same fit can have this name.

    :param reference_epoch: (optional, float)
        Time (BJD) at which ``dra`` and ``ddec`` are the offsets of the star and, if it accelerates, ``pmra`` and ``pmdec`` are its
        proper motion. By default, J2017.5, which is that of Gaia DR4.

    :param GP_regressors: (optional, array, or dictionary)
        What the Gaussian process depends on, if there is one: an array with a value for each measurement or, for the kernels with
        several external parameters, one of shape [number of measurements, number of parameters]. If the data are dictionaries, a
        dictionary with an array for each instrument for which it isn't the time. By default, the times of the measurements.

    .. versionadded:: 2.3.0
    """

    def __init__(self, t, abscissa, err, scan_angle, parallax_factor, instrument='Gaia', reference_epoch=GAIA_DR4_EPOCH,
                 GP_regressors=None):
        data = {'t': t, 'abscissa': abscissa, 'err': err, 'scan_angle': scan_angle, 'parallax_factor': parallax_factor}
        dictionaries = [isinstance(values, dict) for values in data.values()]
        if not any(dictionaries):
            data = {name: {instrument: values} for name, values in data.items()}
        elif not all(dictionaries) or any(set(values) != set(t) for values in data.values()):
            raise ValueError('INPUT ERROR: give ' + ', '.join(data) + ' either all as arrays, or all as dictionaries with the same '
                             'instruments.')

        self.inames = tuple(data['t'])
        self.reference_epoch = float(reference_epoch)
        # juliet.fit gives these to its copy (see _for_fit):
        self.priors = {}
        self.posteriors = None
        self.ecclim, self.pl, self.pu, self.matern_eps = 1., 0., 1., 0.01
        # How many evaluations of the likelihood the solver of the Gaussian process couldn't compute:
        self.gp_failures = 0
        self._gps = {}
        for name, values in data.items():
            # (Masked values become NaN, which the checks below don't accept.)
            setattr(self, name, {instrument: np.ma.filled(np.ma.array(values[instrument], dtype=float, copy=True), np.nan)
                                 for instrument in self.inames})
        self._geometry = {}
        for instrument in self.inames:
            self._check_data(instrument)
            angle = np.radians(self.scan_angle[instrument])
            self._geometry[instrument] = ((self.t[instrument] - self.reference_epoch) / sky.YEAR, np.sin(angle), np.cos(angle))

        if GP_regressors is None:
            GP_regressors = {}
        elif isinstance(GP_regressors, dict) != any(dictionaries):
            raise ValueError('INPUT ERROR: give GP_regressors as the data: an array if they are arrays, or a dictionary if they are '
                             'dictionaries.')
        elif not isinstance(GP_regressors, dict):
            GP_regressors = {instrument: GP_regressors}
        self.GP_regressors = dict(self.t)
        for instrument, values in GP_regressors.items():
            if instrument not in self.inames:
                raise ValueError('INPUT ERROR: GP_regressors has {}, but there is no astrometry with that name.'.format(instrument))
            values = np.ma.filled(np.ma.array(values, dtype=float, copy=True), np.nan)
            if values.ndim not in (1, 2) or len(values) != len(self.t[instrument]) or not np.all(np.isfinite(values)):
                raise ValueError('INPUT ERROR: the GP_regressors of {} need one (finite) value, or one row, for each of its {} measurements. '
                                 'Their shape is {}.'.format(instrument, len(self.t[instrument]), values.shape))
            self.GP_regressors[instrument] = values

    def __getstate__(self):
        # (A copy, also one for another process, creates its own Gaussian processes.)
        return dict(self.__dict__, _gps={})

    def _check_data(self, instrument):
        """Raises an error if the data of an instrument can't be used."""
        t, err, scan_angle = self.t[instrument], self.err[instrument], self.scan_angle[instrument]
        if '_' in instrument or instrument in ('lc', 'rv'):
            # ("lc" and "rv" at the end of a parameter mean all the photometry and all the radial-velocities.)
            raise ValueError('INPUT ERROR: an instrument can\'t be called {}. The names of the parameters use "_" to separate those of '
                             'the instruments, and "lc" and "rv" for global models. Use another name.'.format(instrument))
        for name in ('t', 'abscissa', 'err', 'scan_angle', 'parallax_factor'):
            values = getattr(self, name)[instrument]
            if values.ndim != 1 or len(values) != np.size(t) or len(values) == 0:
                raise ValueError('INPUT ERROR: the data of {} have to be arrays with one value per measurement. {} has the shape {}, and '
                                 't has {}.'.format(instrument, name, values.shape, np.shape(t)))
            if not np.all(np.isfinite(values)):
                raise ValueError('INPUT ERROR: {} of the values of {} for {} are NaN, infinite or masked. Remove those '
                                 'measurements.'.format(np.sum(~np.isfinite(values)), name, instrument))
        if np.any(err <= 0.):
            raise ValueError('INPUT ERROR: the errors of {} have to be larger than zero.'.format(instrument))
        if abs(np.median(t) - self.reference_epoch) > 100. * sky.YEAR:
            raise ValueError('INPUT ERROR: the times of {} (around {}) are more than a century from the reference epoch, {}. Both have to '
                             'be in BJD.'.format(instrument, np.median(t), self.reference_epoch))
        if len(t) > 5 and np.all(t % 0.25 == 0.):
            # (In numpy 2, adding a number to one of the 32-bit columns of the Gaia archive gives a 32-bit number.)
            warnings.warn('All the times of {} are multiples of a quarter of a day, which is how 32-bit numbers round a BJD. If this is '
                          'not on purpose, convert every column to 64 bits before computing the times, e.g., with '
                          'np.array(column, dtype=float).'.format(instrument))
        if len(t) > 5 and np.max(np.abs(scan_angle)) <= 2. * np.pi:
            warnings.warn('The scan angles of {} go from {:.2f} to {:.2f}. They have to be in degrees: are they in radians?'.format(
                instrument, np.min(scan_angle), np.max(scan_angle)))

    def _check_inputs(self, dataset):
        """Raises an error if the priors or the other data of a juliet.load object can't be used with this astrometry."""
        planets, _ = _find_parameters(tuple(dataset.priors), self.inames)
        others = {'photometry': (dataset.inames_lc, dataset.t_lc), 'radial-velocities': (dataset.inames_rv, dataset.t_rv)}
        for kind, (names, t) in others.items():
            if t is None:
                continue
            for instrument in self.inames:
                if instrument in names:
                    raise ValueError('INPUT ERROR: {0} is the name of an instrument with {1} and of one with astrometry, so both would '
                                     'have the same sigma_w_{0}. Change one, e.g., with instrument = \'{0}Astrometry\'.'.format(
                                         instrument, kind))
                if abs(np.median(self.t[instrument]) - np.median(t)) > 100. * sky.YEAR:
                    raise ValueError('INPUT ERROR: the times of the {} (around {}) and those of the astrometry (around {}) are more than a '
                                     'century apart. All have to be in BJD.'.format(kind, np.median(t), np.median(self.t[instrument])))
        for number, planet in planets.items():
            if dataset.t_rv is None:
                continue
            if 'K_p{}'.format(number) not in dataset.priors:
                warnings.warn('p{0} has an orbit on the sky, but there is no K_p{0} in the priors, so the model of the radial-velocities '
                              'does not have this planet.'.format(number))
            elif 'K' in planet and np.median(dataset.yerr_rv) < 0.05:
                warnings.warn('The orbit of p{0} on the sky is computed from K_p{0}, which has to be in m/s, but the errors of the radial-'
                              'velocities are very small (their median is {1:.2g}): are they in km/s? If so, convert them to '
                              'm/s.'.format(number, np.median(dataset.yerr_rv)))
        # The Gaussian processes. (This raises an error if their parameters are not those of a kernel.)
        for instrument in self.inames:
            self._gp(dataset.priors, instrument)
            if self.GP_regressors[instrument] is not self.t[instrument] and not _gp_parameters(dataset.priors, instrument):
                warnings.warn('There are GP_regressors for {0}, but no parameters of a Gaussian process in the priors (e.g., GP_sigma_{0} and '
                              'GP_rho_{0}), so there is none in the fit.'.format(instrument))

    def _describe_inputs(self):
        """What this likelihood depends on, for juliet.fit to know if the results in a folder are of the same fit."""
        inputs = {'reference epoch of the astrometry': self.reference_epoch}
        for instrument in self.inames:
            inputs['astrometry of ' + instrument] = np.array([getattr(self, name)[instrument] for name in (
                't', 'abscissa', 'err', 'scan_angle', 'parallax_factor')])
            if _gp_parameters(self.priors, instrument):
                inputs['GP regressors of the astrometry of ' + instrument] = self.GP_regressors[instrument]
                inputs['matern_eps'] = self.matern_eps
        return inputs

    def _for_fit(self, priors, ecclim, pl, pu, matern_eps=0.01):
        """
        A copy of this object for a fit: with its priors, the largest eccentricity it allows, the limits of the planet-to-star
        radius ratio (which define the impact parameter of a planet with ``r1_p1`` and ``r2_p1``), and celerite's parameter for the
        Matern kernels.
        """
        new = copy.copy(self)
        new.priors, new.ecclim, new.pl, new.pu, new.matern_eps = priors, ecclim, pl, pu, matern_eps
        return new

    def _gp(self, names, instrument):
        """
        The Gaussian process of an instrument and the order of the data in it, or None if there are no parameters of one among
        these names.
        """
        gp_names = _gp_parameters(names, instrument)
        if not gp_names:
            return None
        jitters = [name for name in names if name.startswith('sigma_w_') and instrument in name.split('_')[2:]]
        key = (instrument, self.matern_eps, *gp_names, *jitters)
        if key not in self._gps:
            from .fit import gaussian_process  # (juliet/fit.py imports this file.)
            X = self.GP_regressors[instrument]
            if X.ndim == 2 and X.shape[1] == 1:
                X = X[:, 0]
            # (celerite needs them in order.)
            order = np.argsort(X, kind='stable') if X.ndim == 1 else np.arange(len(X))
            data = types.SimpleNamespace(priors=dict.fromkeys(gp_names + jitters), GP_astrometry_arguments={instrument: X[order]},
                                         yerr_astrometry={instrument: self.err[instrument][order]})
            # (With this few data, george's exact solver is fast enough.)
            self._gps[key] = gaussian_process(data, 'astrometry', instrument, george_hodlr=False, matern_eps=self.matern_eps), order
        return self._gps[key]

    def _orbits(self, parameters, planets):
        """The arguments of sky.orbit for each planet, or None if there are no such orbits or if the periods are not in order."""
        out = {}
        previous_P = 0.
        for number, planet in planets.items():
            values = {parameter: parameters[name] for parameter, name in planet.items()}
            if 'secosomega' in values:
                ecc, omega = orbits.ecc_omega_from_secosomega(values['secosomega'], values['sesinomega'])
            elif 'ecosomega' in values:
                ecc, omega = orbits.ecc_omega_from_ecosomega(values['ecosomega'], values['esinomega'])
            else:
                ecc, omega = values['ecc'], np.radians(values['omega'])
            P = values['P']
            # (The periods have to be in order so that two planets can't exchange their numbers, as in the other models.)
            if not (P > previous_P and 0. <= ecc < 1. and ecc <= self.ecclim):
                return None
            previous_P = P
            if 'cosi' in values:
                cosi = values['cosi']
            elif 'inc' in values:
                cosi = np.cos(np.radians(values['inc']))
            else:
                # The planet transits. This is the inclination of its transit model (a negative b is an inclination above 90 degrees):
                b = values['b'] if 'b' in values else orbits.bp_from_r1r2(values['r1'], values['r2'], self.pl, self.pu)[0]
                a = values['a'] if 'a' in values else orbits.a_from_rho(values['rho'], P)
                if not a > 0.:
                    return None
                cosi = orbits.cos_inclination(a, b, ecc, omega)
            if not abs(cosi) <= 1.:
                return None
            if 'alphastar' in values:
                alphastar = values['alphastar']
            elif abs(cosi) < 1.:
                alphastar = sky.alphastar_from_K(values['K'], P, ecc, cosi, parameters['plx'])
            else:
                # An orbit seen face-on has no radial-velocities.
                return None
            out[number] = (P, values['t0'], ecc, omega, cosi, np.radians(values['Omega']), alphastar)
        return out

    def _parts(self, parameters, instrument, offsets, planet_orbits):
        """The parts of the model along the scans of an instrument, which are added. {name: array}"""
        years, sin_scan, cos_scan = self._geometry[instrument]
        east = parameters[offsets['dra']] + parameters['pmra'] * years
        north = parameters[offsets['ddec']] + parameters['pmdec'] * years
        parts = {'position': sky.along_scan(east, north, sin_scan, cos_scan),
                 'parallax': parameters['plx'] * self.parallax_factor[instrument]}
        if ACCELERATION[0] in parameters:
            parts['acceleration'] = sky.along_scan(*(0.5 * parameters[name] * years**2 for name in ACCELERATION), sin_scan, cos_scan)
        for number, arguments in planet_orbits.items():
            parts['p{}'.format(number)] = sky.along_scan(*sky.orbit(self.t[instrument], *arguments), sin_scan, cos_scan)
        return parts

    def __call__(self, parameters):
        """
        The log-likelihood of the data, for a dictionary with the value of every parameter. Its errors are Gaussian, with ``sigma_w``
        added in quadrature, and correlated if there is a Gaussian process.
        """
        from .fit import GP_SOLVER_ERRORS
        planets, offsets = _find_parameters(tuple(parameters), self.inames)
        planet_orbits = self._orbits(parameters, planets)
        if planet_orbits is None:
            return IMPOSSIBLE
        log_likelihood = 0.
        for instrument in self.inames:
            residuals = self.abscissa[instrument] - sum(
                self._parts(parameters, instrument, offsets[instrument], planet_orbits).values())
            gp = self._gp(parameters, instrument)
            if gp is not None:
                process, order = gp
                try:
                    process.set_parameter_vector(parameters)
                    log_likelihood += process.GP.log_likelihood(residuals[order])
                except GP_SOLVER_ERRORS:
                    self.gp_failures += 1
                    return -np.inf
                continue
            variances = self.err[instrument]**2 + parameters[offsets[instrument]['sigma_w']]**2
            log_likelihood -= 0.5 * np.sum(residuals**2 / variances + np.log(2. * np.pi * variances))
        return log_likelihood

    def _add_gp(self, parts, parameters, instrument):
        """Adds, to the parts of the model, the prediction of the Gaussian process given the residuals (if there is one)."""
        gp = self._gp(parameters, instrument)
        if gp is not None:
            process, order = gp
            process.set_parameter_vector(parameters)
            prediction = np.empty(len(order))
            prediction[order] = process.predict((self.abscissa[instrument] - sum(parts.values()))[order], process.X)
            parts['GP'] = prediction
        return parts

    def _each_sample(self, parameter_values, all_samples, nsamples):
        """
        For each sample to evaluate: a dictionary with the value of every parameter, the orbits, and the names of the parameters of
        the instruments.
        """
        if parameter_values is None:
            if self.posteriors is None:
                raise ValueError('INPUT ERROR: give parameter_values. Only results.astrometry, which juliet.fit creates, has posterior '
                                 'samples to use without them.')
            parameter_values = self.posteriors
        values = {name: prior['hyperparameters'] for name, prior in self.priors.items() if prior['distribution'].lower() == 'fixed'}
        values.update(parameter_values)
        planets, offsets = _find_parameters(tuple(values), self.inames)
        names = ['plx', 'pmra', 'pmdec'] + [name for name in ACCELERATION if name in values]
        names += [name for group in (*planets.values(), *offsets.values()) for name in group.values()]
        names += sorted({name for instrument in self.inames for name in _gp_parameters(values, instrument)})

        # An array for each parameter. (The ones given as a number have the same value in all samples.)
        columns = np.broadcast_arrays(*[np.atleast_1d(values[name]) for name in names])
        chosen = np.arange(len(columns[0]))
        if not all_samples and len(chosen) > nsamples:
            chosen = np.sort(np.random.choice(chosen, nsamples, replace=False))
        for i in chosen:
            sample = {name: column[i] for name, column in zip(names, columns)}
            planet_orbits = self._orbits(sample, planets)
            if planet_orbits is None:
                raise ValueError('INPUT ERROR: there are no orbits with these parameters, or the periods of the planets are not in '
                                 'order.')
            yield sample, planet_orbits, offsets

    def evaluate(self, instrument=None, parameter_values=None, all_samples=False, nsamples=1000, return_samples=False,
                 return_err=False, alpha=0.68, return_components=False):
        """
        The model at the times and scans of the data (including the Gaussian process, if there is one). The arguments are those of :meth:`juliet.model.evaluate_model` with the same
        name.

        :param instrument: (optional, string)
            Name of the instrument. Only needed if there is more than one.

        :param parameter_values: (optional, dictionary)
            A number, or an array of samples, for each parameter. In ``results.astrometry``, the default is the posterior samples, and the
            parameters fixed in the priors don't have to be given.

        :param all_samples: (optional, boolean)
            If ``True``, use all the samples. By default, ``nsamples`` of them.

        :param nsamples: (optional, integer)
            Number of samples to use, chosen at random.

        :param return_samples: (optional, boolean)
            If ``True``, return the model of each sample too.

        :param return_err: (optional, boolean)
            If ``True``, return the limits of the credibility band of the model too.

        :param alpha: (optional, float)
            Credibility of that band.

        :param return_components: (optional, boolean)
            If ``True``, return also a dictionary with the median of each part of the model: ``position`` (the offsets and the proper
            motion), ``parallax``, ``acceleration`` and ``GP`` (if they are in the fit) and the orbit of each planet, ``p1``, ``p2``, etc.

        :return: The median of the models, in mas. If more is asked for, in this order: the models of the samples (an array of shape
            [number of samples, number of measurements]), their median, the upper limit, the lower limit, and the components.
        """
        if instrument is None and len(self.inames) == 1:
            instrument = self.inames[0]
        if instrument not in self.inames:
            raise ValueError('INPUT ERROR: there is no astrometry of {}. Give one of these as the instrument: {}.'.format(
                instrument, ', '.join(self.inames)))
        parts = [self._add_gp(self._parts(sample, instrument, offsets[instrument], planet_orbits), sample, instrument)
                 for sample, planet_orbits, offsets in self._each_sample(parameter_values, all_samples, nsamples)]
        models = np.array([sum(part.values()) for part in parts])
        out = [np.median(models, axis=0)]
        if return_samples:
            out.insert(0, models)
        if return_err:
            out += list(np.percentile(models, [50. * (1. + alpha), 50. * (1. - alpha)], axis=0))
        if return_components:
            out.append({name: np.median([part[name] for part in parts], axis=0) for name in parts[0]})
        return out[0] if len(out) == 1 else tuple(out)

    def orbit(self, t, planet=1, parameter_values=None, all_samples=False, nsamples=1000, return_samples=False):
        """
        The motion on the sky that a planet causes: the position of the star with respect to the barycenter.

        :param t: (array)
            Times (BJD).

        :param planet: (optional, integer)
            Number of the planet.

        :param parameter_values: (optional, dictionary)
            As in ``evaluate``.

        :param all_samples: (optional, boolean)
            As in ``evaluate``.

        :param nsamples: (optional, integer)
            As in ``evaluate``.

        :param return_samples: (optional, boolean)
            If ``True``, return the orbit of each sample too.

        :return: ``east, north``: the offsets towards the east and towards the north, in mas (an array of shape [2, number of times]).
            They are the medians of those of the samples. With ``return_samples = True``, first the orbits of the samples (an array of
            shape [number of samples, 2, number of times]), and then the medians.
        """
        t = np.asarray(t, dtype=float)
        orbits_of_samples = []
        for _, planet_orbits, _ in self._each_sample(parameter_values, all_samples, nsamples):
            if planet not in planet_orbits:
                raise ValueError('INPUT ERROR: p{0} has no orbit on the sky, as there is no Omega_p{0}.'.format(planet))
            orbits_of_samples.append(sky.orbit(t, *planet_orbits[planet]))
        median = np.median(orbits_of_samples, axis=0)
        return (np.array(orbits_of_samples), median) if return_samples else median
