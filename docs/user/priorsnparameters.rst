.. _priorsnparameters:

Models, priors and outputs
===================

As it was shown in the :ref:`quicktest` section, a typical ``juliet`` run will make use of two objects which form the core of 
the library: the ``load`` object and the ``fit`` object. The former is used to load a dataset, and the second is used to fit that 
dataset using the samplers supported within ``juliet``, which in turn spits out the result of the fit including posterior 
distributions, fits, etc. In general, a dataset can be loaded to ``juliet`` by the simple call 

.. code-block:: python

    import juliet
    dataset = juliet.load(priors=priors, t_lc = times, y_lc = fluxes, \
                          yerr_lc = fluxes_error, t_rv = rvtimes, y_rv = rvs, \
                          yerr_rv = rv_errs, out_folder = yourfolder)

Here ``times``, ``fluxes`` and ``fluxes_error`` are dictionaries containing the lightcurve data and 
``rvtimes``, ``rvs`` and ``rv_errs`` contain the radial-velocity data, where each key should have the 
instrument name and under each of those instruments an array should be given with the corresponding 
data. Alternatively, you might give paths to files that contain your data given they have times in the 
first column, data in the second, errors in the data in the third column and instrument names in the fourth 
via the ``lcfilename`` and ``rvfilename`` options (e.g., ``juliet.load(...,lcfilename = path_to_lc)``).

The ``priors`` variable, on the other hand, is either a dictionary or a filename containing the prior distribution 
information for each parameter in the model (see below) and ``yourfolder`` is a user-defined folder 
that is used to save the results (and the data!). 

Once a ``dataset`` is loaded it can be fit by doing ``dataset.fit()``. The options of the fit can of 
course be modified --- we refer the users to the API on this documentation for details on this front. 

Exoplanets with juliet, pt. I: planetary parameters
--------------------------------

To date, ``juliet`` is able to model transits, eclipses, phase curves, radial-velocities (RVs) and astrometry, each of which have their own set of
parameters. We have divided the types of parameters into what we call the **planetary parameters** and 
the **instrument parameters**. Within ``juliet``, the former set of parameters are always of the form 
``parameter_pN``, where ``N`` is a number identifier for a given planet (yes, ``juliet`` handles 
multiple-planet systems!). The instrument parameters, on the other hand, are always of the form 
``parameter_instrument``, where ``instrument`` is an instrument name.

The (basic) **planetary parameters** currently supported by ``juliet`` are:

+------------------+-----------------------------------------------------------------------+
| Parameter name   |           Description                                                 |
+==================+=======================================================================+
| ``P_p1``         | The planetary period of the planet under study (days).                |
+------------------+-----------------------------------------------------------------------+
| ``t0_p1``        | The time-of-transit center of the planet under study (days).          |
+------------------+-----------------------------------------------------------------------+
| ``p_p1``         | Planet-to-star radius ratio (Rp/Rs).                                  |
+------------------+-----------------------------------------------------------------------+
| ``b_p1``         | Impact parameter of the orbit.                                        |
+------------------+-----------------------------------------------------------------------+
| ``a_p1``         | Scaled semi-major axis of the orbit (a/R*).                           |
+------------------+-----------------------------------------------------------------------+
| ``ecc_p1``       | Eccentricity of the orbit.                                            |
+------------------+-----------------------------------------------------------------------+
| ``omega_p1``     | Argument of periastron passage of the orbit (in degrees).             |
+------------------+-----------------------------------------------------------------------+
| ``K_p1``         | RV semi-amplitude of the orbit of the planet (same units as RV data). |
+------------------+-----------------------------------------------------------------------+

Within ``juliet``, it is very important that the periods of the planets are in chronological order, 
i.e., that ``P_p1 < P_p2 < ....``. This is to avoid solutions in which the periods of the planets 
can be exchanged between the variables. When fitting for transit data, all of the above but ``K`` 
have to be defined for each planet. When fitting radial-velocities, only ``P``, ``t0``, ``ecc``, ``omega`` 
and ``K`` have to be defined. When fitting both, all of these have to be defined.

The argument of periastron, ``omega_p1``, is the one of the orbit of the **star** (as is usual in radial-velocity papers), measured from 
the point where the star crosses the plane of the sky moving away from us. The one of the orbit of the planet is 180 degrees larger. Keep 
this in mind when using values from the literature in your priors, as not all papers use the same convention (see `Householder & Weiss 2022 <https://arxiv.org/abs/2212.06966>`_).

Although the above are the basic planetary parameters allowed by ``juliet``, the library 
allows to perform three more advanced and efficient parametrizations for some of its 
parameters:

- **The first** is the one proposed by `Espinoza (2018) <https://ui.adsabs.harvard.edu/abs/2018RNAAS...2d.209E/abstract>`_, in which instead of fitting for ``p`` and ``b``, one fits for the parameters ``r1`` and ``r2`` which, if sampled with uniform priors between 0 and 1, are able to allow only physically plausible values for ``p`` and ``b`` (i.e., ``b < 1 + p``). This parametrization needs one to define the smallest planet-to-star radius ratio to be considered, ``pl`` and the maximum planet-to-star radius ratio to be considered, ``pu``. For a coarse search, one could set ``pl`` to zero and ``pu`` to 1 --- these are the default values within ``juliet``.

  **We no longer recommend this parametrization**: it is kept so that old fits still work. In our tests with TOI-141 b, half of the ``dynesty`` fits with it, even with 2000 live points, ended in a grazing transit of a large planet instead of in the true solution, which has a much larger evidence. Fit for ``p_p1`` and ``b_p1`` directly instead, as all the tutorials do, for example with uniform priors between 0 and 1. ``juliet`` rejects the combinations with ``b > 1 + p`` (and, since version 2.3.1, the ones with ``b < -(1 + p)``, if your prior allows a negative ``b_p1``).

- **The second parametrization** allowed by ``juliet`` is to define a prior for the stellar density, ``rho`` (in kg/m^3) instead of the scaled semi-major axis of the planets, ``a``. This is useful because setting this for a system, using Kepler's third law one can recover ``a`` for each planet using only the period, ``P``, which is a mandatory parameter for any ``juliet`` run. In this way, instead of fitting for ``a`` for different planetary systems, a single value of ``rho`` can be defined for the system.

- **The third parametrization** has to do with the eccentricity and the argument of periastron. ``juliet`` allows either to (1) fit for them directly (via the ``ecc`` and ``omega`` parameters), (2) to fit for the parameters ``esinomega`` = ``ecc*sin(omega*pi/180)`` and ``ecosomega`` = ``ecc*cos(omega*pi/180)`` or (3) to fit for the parameters ``sesinomega`` = ``sqrt(ecc)*sin(omega*pi/180)`` and ``secosomega`` = ``sqrt(ecc)*cos(omega*pi/180)``. The latter two are typically defined between -1 and 1, and within ``juliet`` it is always ensured that the eccentricity is smaller than 1. To set a lower limit than that on the largest eccentricity allowed, simply do ``dataset.fit(..., ecclim = yourlimit)``.

.. note::
   If you fit transits or eclipses with wide priors on the eccentricity, we recommend setting ``ecclim`` (e.g., ``ecclim = 0.95``), unless your planet might have an eccentricity larger than that. ``batman`` cannot compute some of the orbits with eccentricities above 0.97 or so. ``juliet`` rejects those samples, and ``fit`` warns you at the end with how many there were. This doesn't matter for a planet with a lower eccentricity, but it could bias the results of one that is above 0.97.

   .. versionchanged:: 2.3.0
      In juliet < 2.3.0, any of those orbits stopped the fit with the error ``Eccentric anomaly computation reached the maximum number of interations``.

Finally, for RVs there are three additional "planetary parameters" that can be passed, which are helpful to model long-period planets for 
which no full cycles have been observed in the data yet. These are the ``rv_intercept``, ``rv_slope`` and ``rv_quad``. These fit a long-term 
trend to the RVs which is added to the Keplerian model and is of the form ``rv_intercept + (t-ta)*rv_slope + (t-ta)**2*rv_quad``. ``ta`` is 
an arbitrary time, which within ``juliet`` is defined to be ``2458460`` --- this arbitrary time can of course be changed by the user. To 
do it, when fitting a ``dataset`` simply do ``dataset.fit(..., ta = yourdate)``.

Radius ratios for each instrument
++++++++++++++++++++++++++++++++++

The planet-to-star radius ratio can be different for different instruments (since ``juliet`` 2.2.3). To do this, simply add the name of the instrument
to the parameter, e.g., ``p_p1_TESS`` and ``p_p1_K2`` instead of ``p_p1``. As with the instrumental parameters below, instruments separated by underscores
share the parameter (e.g., ``p_p1_TESS_K2``).

Asymmetric transits
++++++++++++++++++++++++++++++++++

``juliet`` can also fit for transits in which the two halves of the planet have different radii (since version 2.0.9), using
`catwoman <https://catwoman.readthedocs.io>`_ (`Jones & Espinoza 2020 <https://arxiv.org/abs/2106.15643>`_,
`Espinoza & Jones 2021 <https://arxiv.org/abs/2106.15687>`_), which has to be installed separately (use version 1.1.0 or later --- ``juliet`` warns
about earlier ones, which have a bug that can bias your results). To use it, define these parameters instead of ``p_p1``:

+------------------------+--------------------------------------------------------------------------------------------+
| Parameter name         |           Description                                                                      |
+========================+============================================================================================+
| ``p1_p1``              | Planet-to-star radius ratio of the first half of the planet.                               |
+------------------------+--------------------------------------------------------------------------------------------+
| ``p2_p1``              | Planet-to-star radius ratio of the second half of the planet.                              |
+------------------------+--------------------------------------------------------------------------------------------+
| ``phi_p1``             | Angle between the line that divides the two halves and the direction of the orbital        |
|                        | motion (in degrees, between -90 and 90). For 90, the two halves are the limbs: ``p1``      |
|                        | is the trailing one (the last to leave the star), and ``p2`` the leading one.              |
+------------------------+--------------------------------------------------------------------------------------------+

``p1`` and ``p2`` can also be given for each instrument (e.g., ``p1_p1_TESS``). If you combine them with
an eclipse or a phase curve (see below), the planet in those is a disk with the same area as the two halves.

.. versionchanged:: 2.2.11
   In ``juliet`` < 2.2.11, asymmetric transits raised an error when combined with an eclipse, a phase curve or the nonlinear limb-darkening law. From 2.2.11, they work with all of them.

.. versionchanged:: 2.3.1
   ``juliet`` rejects the combinations with ``b > 1 + p``, with ``p`` the larger of ``p1`` and ``p2``. Before, it was the smaller one, so some grazing transits that can be seen were rejected. If your fit has ``p1`` and ``p2`` and a grazing transit, check the changelog.

Eclipses
++++++++++++++++++++++++++++++++++

To fit for (secondary) eclipses (since ``juliet`` 2.2.0), define these parameters on top of the ones used for transits:

+------------------------+--------------------------------------------------------------------------------------------+
| Parameter name         |           Description                                                                      |
+========================+============================================================================================+
| ``fp_p1``              | Planet-to-star flux ratio, i.e., the depth of the eclipse (in relative flux, **not**       |
|                        | in ppm).                                                                                   |
+------------------------+--------------------------------------------------------------------------------------------+
| ``t_secondary_p1``     | Time of secondary eclipse center (days).                                                   |
+------------------------+--------------------------------------------------------------------------------------------+

``juliet`` identifies what to fit for each photometric instrument from the priors. A transit is fit if the instrument has limb-darkening coefficients (see
below), and an eclipse if it has an ``fp``: either ``fp_p1``, which is common to all the instruments, or one for that instrument (e.g., ``fp_p1_TESS``, since
``juliet`` 2.2.3). With both, a joint transit and eclipse model is fit. So, to fit only an eclipse, simply don't give limb-darkening coefficients.

Note the normalization of these models. If only an eclipse is fit, the model is 1 during the eclipse, when we only see the star, and ``1 + fp`` out of it.
In the joint transit and eclipse model, the model is 1 out of transit and eclipse, and ``1 - fp`` during the eclipse.

Instead of fitting for ``t_secondary``, ``juliet`` can calculate the time of secondary eclipse from the orbit, including the light-travel time delay (since
version 2.2.5). To do this, pass the stellar radius (in solar radii) when fitting the dataset,
i.e., ``dataset.fit(..., light_travel_delay = True, stellar_radius = yourradius)``. The delay is measured with respect to the time of transit.

On an eccentric orbit, a planet can have an eclipse and no transit. ``b_p1`` is always the impact parameter of the transit, so to fit one of these planets its prior has to go above 1. The impact
parameter of the eclipse is :math:`b(1 + e\sin\omega)/(1 - e\sin\omega)`.

.. versionchanged:: 2.3.1
   ``juliet`` accepts the orbits with an eclipse and no transit, for the instruments with an eclipse. Before, it rejected all the ones with ``b > 1 + p``.

Phase curves
++++++++++++++++++++++++++++++++++

Several phase curve models can be added to an eclipse, or to a joint transit and eclipse model. ``juliet`` identifies which ones to use from the name of the
parameters in the priors --- if you give the parameters of more than one, the models are added up. In all of them the model is 1 during the eclipse, and 1 plus the phase
curve out of it (multiplied by the transit, if there is one). All the parameters below can be common to all the instruments (e.g., ``phaseoffset_p1``) or
be given for one or more of them (e.g., ``phaseoffset_p1_TESS``). They all need ``t_secondary_p1`` too, unless ``light_travel_delay = True``.

.. versionchanged:: 2.2.11
   In ``juliet`` < 2.2.11, phase curves were ignored for instruments with an eclipse and no transit. From 2.2.11, they are part of the model.

**Sinusoid** (since ``juliet`` 2.2.5). The phase curve is :math:`f_p [1 + \sin(2\pi\phi - \pi/2 + \theta)]/2`, with :math:`\phi` the orbital phase (zero at transit):

+------------------------+--------------------------------------------------------------------------------------------+
| Parameter name         |           Description                                                                      |
+========================+============================================================================================+
| ``fp_p1``              | Amplitude of the phase curve, from minimum to maximum (in relative flux).                  |
+------------------------+--------------------------------------------------------------------------------------------+
| ``phaseoffset_p1``     | Phase offset :math:`\theta` (in degrees). If positive, the maximum is before the eclipse.  |
+------------------------+--------------------------------------------------------------------------------------------+

**Second-order sinusoids** (since ``juliet`` 2.2.9), following `Cowan & Agol (2008) <https://arxiv.org/abs/0803.3622>`_ and
`Zhang et al. (2024) <https://arxiv.org/abs/2401.01400>`_. The phase curve is
:math:`f_p + C_1(\cos\omega t - 1) + D_1\sin\omega t + C_2(\cos 2\omega t - 1) + D_2\sin 2\omega t`, with :math:`\omega t = 2\pi(t - t_{secondary})/P`:

+------------------------+--------------------------------------------------------------------------------------------+
| Parameter name         |           Description                                                                      |
+========================+============================================================================================+
| ``fp_p1``              | Planet-to-star flux ratio at the center of the eclipse (in relative flux).                 |
+------------------------+--------------------------------------------------------------------------------------------+
| ``C1_p1``, ``D1_p1``   | Coefficients of the first-order terms (in relative flux).                                  |
+------------------------+--------------------------------------------------------------------------------------------+
| ``C2_p1``, ``D2_p1``   | Coefficients of the second-order terms (in relative flux).                                 |
+------------------------+--------------------------------------------------------------------------------------------+

All of them have to be defined; to leave a term out, fix it to zero.

.. versionchanged:: 2.2.11
   In ``juliet`` < 2.2.11, these coefficients had to be given for the same instruments as ``fp`` (e.g., all with ``fp_p1_TESS``); otherwise, an error was raised. From 2.2.11, each parameter can be given for its own instruments.

**Reflected light from a Lambertian sphere** (since ``juliet`` 2.2.9), following Section 4.4.3 of `Deline et al. (2022) <https://arxiv.org/abs/2201.04518>`_:

+------------------------+--------------------------------------------------------------------------------------------+
| Parameter name         |           Description                                                                      |
+========================+============================================================================================+
| ``aglambert_p1``       | Geometric albedo of the planet.                                                            |
+------------------------+--------------------------------------------------------------------------------------------+

Here ``fp`` is not needed: the depth of the eclipse follows from the albedo, ``p`` and ``a``. It is not needed for the models below either.

.. versionchanged:: 2.2.11
   In ``juliet`` < 2.2.11, this phase curve was wrong for instruments with transit timing variations (the orbit and the radius of the planet in it were not the ones being fit), and
   raised an error for instruments with supersampling. From 2.2.11, it works with both.

**Physical models with kelp** (since ``juliet`` 2.2.9). These use the `kelp <https://kelp.readthedocs.io>`_ package, which has to be installed separately along
with ``jax``. The first one is the reflected light of a homogeneous atmosphere (`Heng et al. 2021 <https://arxiv.org/abs/2103.02673>`_):

+------------------------+--------------------------------------------------------------------------------------------+
| Parameter name         |           Description                                                                      |
+========================+============================================================================================+
| ``singlescat_p1``      | Single scattering albedo.                                                                  |
+------------------------+--------------------------------------------------------------------------------------------+
| ``g_p1``               | Scattering asymmetry factor.                                                               |
+------------------------+--------------------------------------------------------------------------------------------+

The second one is the reflected light of an inhomogeneous atmosphere, with a darker region between two longitudes
(`Heng et al. 2021 <https://arxiv.org/abs/2103.02673>`_, `Morris et al. 2024 <https://arxiv.org/abs/2401.13635>`_):

+------------------------+--------------------------------------------------------------------------------------------+
| Parameter name         |           Description                                                                      |
+========================+============================================================================================+
| ``agkelp_p1``          | Geometric albedo of the planet.                                                            |
+------------------------+--------------------------------------------------------------------------------------------+
| ``w0_p1``              | Single scattering albedo of the darker region (between 0 and 1).                           |
+------------------------+--------------------------------------------------------------------------------------------+
| ``wp_p1``              | Single scattering albedo that the brighter region has on top of ``w0`` (between 0 and      |
|                        | ``1 - w0``).                                                                               |
+------------------------+--------------------------------------------------------------------------------------------+
| ``x1_p1``, ``x2_p1``   | Longitudes where the darker region starts and ends (in degrees, between -90 and 90).       |
|                        | You can fit for their sines instead, with ``x1prime_p1`` and ``x2prime_p1``.               |
+------------------------+--------------------------------------------------------------------------------------------+

The third one is the thermal emission of the planet (`Morris et al. 2022 <https://arxiv.org/abs/2110.11837>`_):

+------------------------+--------------------------------------------------------------------------------------------+
| Parameter name         |           Description                                                                      |
+========================+============================================================================================+
| ``hotspotoff_p1``      | Offset of the hotspot (in degrees).                                                        |
+------------------------+--------------------------------------------------------------------------------------------+
| ``cml11_p1``           | Power of the spherical harmonic with m = 1 and l = 1.                                      |
+------------------------+--------------------------------------------------------------------------------------------+
| ``fprime_p1``          | Greenhouse parameter.                                                                      |
+------------------------+--------------------------------------------------------------------------------------------+
| ``alpha_p1``           | Dimensionless fluid number.                                                                |
+------------------------+--------------------------------------------------------------------------------------------+
| ``wdrag_p1``           | Dimensionless drag frequency.                                                              |
+------------------------+--------------------------------------------------------------------------------------------+

The thermal model also needs the effective temperature of the star (in K) and the bandpass of each instrument when fitting the dataset, i.e.,
``dataset.fit(..., stellar_teff = yourteff, kelp_filt_wav = wavelengths, kelp_filt_trans = transmittances)``, where ``wavelengths`` (in meters) and
``transmittances`` are dictionaries with an array for each instrument. As these models can be slow, they can be calculated at a number of phases and
interpolated: check the ``kelp_*`` options of ``juliet.fit`` in the :ref:`api`.

Astrometry
++++++++++++++++++++++++++++++++++

``juliet`` can also fit for the motion of a star on the sky (since version 2.3.0), using measurements of its position along the scans of a telescope such as the ones in *Gaia* DR4.
To do this, create a ``juliet.astrometry_likelihood`` object with the data, and give it to ``juliet.load`` as ``extra_loglikelihood`` --- check out the
:ref:`astrometryfits` tutorial for the details. These parameters always have to be defined (``instrument`` is ``Gaia`` by default):

.. table::
   :class: wrapped

   +------------------------+--------------------------------------------------------------------------------------------+
   | Parameter name         |           Description                                                                      |
   +========================+============================================================================================+
   | ``plx``                | Parallax of the star (in mas).                                                             |
   +------------------------+--------------------------------------------------------------------------------------------+
   | ``pmra``, ``pmdec``    | Proper motion in right ascension (times the cosine of the declination) and in declination  |
   |                        | (in mas/year).                                                                             |
   +------------------------+--------------------------------------------------------------------------------------------+
   | ``dra_instrument``,    | Offsets in right ascension (times the cosine of the declination) and in declination, with  |
   | ``ddec_instrument``    | respect to the fixed point of the data, at the reference epoch (in mas).                   |
   +------------------------+--------------------------------------------------------------------------------------------+
   | ``sigma_w_instrument`` | A jitter (in mas) added in quadrature to the errorbars of `instrument`.                    |
   +------------------------+--------------------------------------------------------------------------------------------+

If the star has a companion with a period much longer than your data, you may only see a small part of its orbit, i.e., a proper motion that changes with time. To model this,
add an acceleration, which is analogous to ``rv_slope`` for the RVs. It moves the star by half of the acceleration times :math:`(t-t_{ref})^2`, where :math:`t_{ref}` is the
reference epoch (the proper motion is then the one at that time):

.. table::
   :class: wrapped

   +------------------------+--------------------------------------------------------------------------------------------+
   | Parameter name         |           Description                                                                      |
   +========================+============================================================================================+
   | ``accelra``,           | Acceleration in right ascension (times the cosine of the declination) and in declination,  |
   | ``acceldec``           | i.e., the change per year of ``pmra`` and ``pmdec`` (in mas/year^2). Define both or none.  |
   +------------------------+--------------------------------------------------------------------------------------------+

You can also add a `Gaussian Process` (GP) to the noise of an instrument, in case there are systematics in the data that you don't know about. To do this, define the parameters of any of the kernels listed
at the end of this page, e.g., ``GP_sigma_Gaia`` and ``GP_rho_Gaia``. The units of the data are mas here, so amplitudes are in mas and variances in mas^2. By default the GP depends on time; for anything else (e.g., the angle of the scans), use the ``GP_regressors``
of ``juliet.astrometry_likelihood``.

On top of those, each planet that moves the star needs ``P_p1``, ``t0_p1``, the eccentricity and the argument of periastron (in any of the three forms above) and:

.. table::
   :class: wrapped

   +------------------------+--------------------------------------------------------------------------------------------+
   | Parameter name         |           Description                                                                      |
   +========================+============================================================================================+
   | ``Omega_p1``           | Position angle of the ascending node, i.e., the point where the star crosses the plane of  |
   |                        | the sky moving away from us (in degrees, from north through east).                         |
   +------------------------+--------------------------------------------------------------------------------------------+
   | ``inc_p1``             | Inclination of the orbit (in degrees, between 0 and 180). You can fit for its cosine       |
   |                        | instead, with ``cosi_p1`` (between -1 and 1). For a planet that transits, don't give any   |
   |                        | of the two: see below.                                                                     |
   +------------------------+--------------------------------------------------------------------------------------------+
   | ``alphastar_p1``       | Semi-major axis of the orbit of the star (in mas), also called the astrometric signature.  |
   +------------------------+--------------------------------------------------------------------------------------------+

If ``alphastar_p1`` is not given, ``juliet`` computes it from ``K_p1`` (which has to be in m/s), the inclination and ``plx``. This is what you want in a joint fit with radial-velocities, as both see the
same orbit. If you give both ``K_p1`` and ``alphastar_p1``, they are independent parameters. This is useful if the companion is another star: *Gaia* sees the center of light of the
two, which usually moves less than the brightest one. With ``K_p1`` only, ``juliet`` assumes that the companion is dark; the :ref:`astrometryfits` tutorial explains when this matters for planets.

If the planet also transits, its inclination is already in the transit model, so don't give ``inc_p1`` nor ``cosi_p1``: just give the same parameters as for any other transit (e.g., ``p_p1``, ``b_p1`` and
``rho`` or ``a_p1``), and ``juliet`` computes the inclination from them, so that both the transits and the astrometry see the same orbit. A transit looks the same with an inclination :math:`i` or :math:`180-i`; if you want to
let the astrometry decide between the two, define ``b_p1`` between -1 and 1 (a negative ``b_p1`` is an inclination above 90 degrees). For most transiting planets, however, both are so close to 90 degrees that the astrometry can't tell.

Three details about the names and the priors. First, names in ``juliet`` are case-sensitive: ``Omega_p1`` is the angle of the node, and ``omega_p1`` is the argument of periastron. Second, with astrometry alone, an orbit with 180 degrees more in both ``omega_p1`` and ``Omega_p1`` looks exactly the same on the sky, so define ``Omega_p1`` in a range of 180 degrees; if
you have radial-velocities too, or if the planet transits, you can use the full 360 degrees, as both tell the two orbits apart. Third, without transits ``t0_p1`` is only known modulo the period, so make its prior at least as wide as the longest period you
consider: a shorter one can leave the right orbit out, whereas a longer one changes the log-evidence by less than :math:`\ln 2`. If you compare models, use the same prior on ``t0_p1`` in all of them.

Papers on directly imaged planets usually give the orbit of the *planet* around the star. For the same orbit, their argument of periastron is 180 degrees larger than ``omega_p1``, but ``Omega_p1`` is the same for both.

Exoplanets with juliet, pt. II: instrumental parameters
--------------------------------

The **instrument parameters** currently supported by ``juliet`` are:

+----------------------------+-------------------------------------------------------------------------------------+
| Parameter name             |           Description                                                               |   
+============================+=====================================================================================+
| ``mdilution_instrument``   | The dilution factor for the photometric `instrument`.                               |
+----------------------------+-------------------------------------------------------------------------------------+
| ``mflux_instrument``       | The offset relative flux for the photometric `instrument`.                          |
+----------------------------+-------------------------------------------------------------------------------------+
| ``sigma_w_instrument``     | A jitter (in ppm or RV units) added in quadrature to the errorbars of `instrument`. |
+----------------------------+-------------------------------------------------------------------------------------+
| ``q1_instrument``          | Limb-darkening parametrization for photometric `instrument`.                        |
+----------------------------+-------------------------------------------------------------------------------------+
| ``q2_instrument``          | Limb-darkening parametrization for photometric `instrument`.                        |
+----------------------------+-------------------------------------------------------------------------------------+
| ``u1_instrument``          | First limb-darkening coefficient for photometric `instrument`.                      |
+----------------------------+-------------------------------------------------------------------------------------+
| ``u2_instrument``          | Second limb-darkening coefficient for photometric `instrument`.                     |
+----------------------------+-------------------------------------------------------------------------------------+
| ``c1_instrument`` to       | Coefficients of the non-linear limb-darkening law for photometric `instrument`.     |
| ``c4_instrument``          |                                                                                     |
+----------------------------+-------------------------------------------------------------------------------------+
| ``mu_instrument``          | Systemic radial-velocity for a radial-velocity `instrument` (same units as data).   |
+----------------------------+-------------------------------------------------------------------------------------+

Here, ``q1`` and ``q2`` are the limb-darkening parametrizations of `Kipping (2013) <https://ui.adsabs.harvard.edu/#abs/arXiv:1308.0009>`_ 
for two-parameter limb-darkening laws for all laws except for the logarithmic, where they correspond to the transformations in 
`Espinoza & Jordan (2016) <http://adsabs.harvard.edu/abs/2016MNRAS.457.3573E>`_. If the linear law is to be used, the user has to only define 
``q1`` which will be interpreted directly as the limb-darkening coefficient of the linear law. For ``juliet`` analyses only using photometry, 
``mdilution, mflux, sigma_w, q1`` and ``q2`` have to defined. For analyses only using radial-velocity measurements, ``mu`` and ``sigma_w`` 
have to be defined. All must be defined in the case of joint fits. 

Since ``juliet`` 2.2.8, one can also fit directly for the limb-darkening coefficients, giving ``u1`` and ``u2`` instead of ``q1`` and ``q2`` (only ``u1`` for the
linear law). This works with the linear, quadratic, squareroot and logarithmic laws, and is the only way to use the exponential and power2 laws
(``juliet`` raises an error if ``q1`` and ``q2`` are given for them). The (four-parameter)
nonlinear law can be used too, giving ``c1``, ``c2``, ``c3`` and ``c4``. All of these follow the definitions
`in batman <https://lkreidberg.github.io/batman/docs/html/tutorial.html#limb-darkening-options>`_.

By default, the limb-darkening law assumed in the fits for all instruments is the quadratic law. However, one can define different 
limb-darkening laws for different instruments passing a string to the ``ld_laws`` input of the ``juliet.load()`` object, where the 
string defines the names and laws to be used for each instrument separated by commas (e.g., 
``juliet.load(...,ld_laws = 'TESS-quadratic,K2-logarithmic,LCOGT-linear')``. The names of the laws are ``linear``, ``quadratic``, ``squareroot``,
``logarithmic``, ``exponential``, ``power2`` and ``nonlinear``. Limb-darkening coefficients and dilution factors can be
common within instruments, too. To force this, simply give all the instruments that should be common to different instruments 
separated by underscores when passing the `priors` (see below) to ``juliet``, e.g., ``q1_TESS_K2``.

.. WARNING:: Because in ``juliet`` the names of the parameters use underscores (``_``) to separate instruments, the instrument names **should not** contain underscores: ``juliet`` would not recognize their parameters and, for example, would leave the transit out of the model. Instead of ``My_Instrument`` (as in, e.g., ``mdilution_My_Instrument``), use ``My-Instrument`` or ``MyInstrument``.

.. NOTE:: Sharing a parameter among instruments, as in ``q1_TESS_K2``, is not possible for the ``mu`` and ``sigma_w`` of radial-velocity instruments: give each its own (e.g., ``mu_HARPS`` and ``mu_FEROS``).

.. versionchanged:: 2.2.11
   In ``juliet`` < 2.2.11, an underscore in the name of an instrument gave no warning, a hyphen (``-``) raised an error if ``ld_laws`` named the instrument, and shared radial-velocity parameters raised a ``KeyError`` when fitting. From 2.2.11, ``juliet.load`` warns about underscores in photometric instruments (and in radial-velocity ones with a GP or a linear model), hyphens work, and the error for shared radial-velocity parameters says what to do.

Exoplanets with juliet, pt. III: linear models & gaussian processes
--------------------------------

There are additional instrument parameters that can be given to `juliet` to account for linear models in the data and/or gaussian-processes. 
For `linear models`, it is assumed each linear regressor ``X`` of instrument ``instrument`` will be weighted by a parameter ``thetaX_instrument``. There 
is no limit to the number of linear terms a given instrument can have, and the linear regressors can either be given directly as a dictionary through 
the ``juliet.load`` call (through the ``linear_regressors_lc`` input for lightcurve linear regressors and/or the ``linear_regressors_rv`` input for 
linear regressors for the radial-velocities), or as extra columns in any input lightcurve or radial-velocity file the user is giving as input to that 
same call. For details, check out the :ref:`linearmodels` tutorial.

If a linear model is not enough, you can also add your own function to the model of a photometric instrument (since ``juliet`` 2.2.8), via the
``non_linear_functions`` input. This is a dictionary that has, for each instrument, the function and the regressor on which to evaluate it. The function receives
the regressor and a dictionary with the current value of all the parameters in the priors, so you can simply add the parameters of your function to them, with any name that
is not already used by ``juliet``. For example, for a sinusoid with parameters ``amplitude`` and ``frequency``:

.. code-block:: python

    def sinusoid(regressor, parameters):
        return parameters['amplitude'] * np.sin(2. * np.pi * parameters['frequency'] * regressor)

    non_linear_functions = {}
    non_linear_functions['TESS'] = {}
    non_linear_functions['TESS']['function'] = sinusoid
    non_linear_functions['TESS']['regressor'] = times['TESS']

    dataset = juliet.load(..., non_linear_functions = non_linear_functions)

By default the function is added to the model. To multiply the model by it instead, set ``non_linear_functions['TESS']['multiplicative'] = True``.

In a similar way, you can add your own term to the log-likelihood (e.g., to include data that ``juliet`` doesn't model) via the ``extra_loglikelihood`` input. This is a
function that receives the parameters and returns the log-likelihood to add:

.. code-block:: python

    def my_loglikelihood(parameters):
        return -0.5 * ((parameters['rho'] - 1400.) / 100.)**2

    dataset = juliet.load(..., extra_loglikelihood = my_loglikelihood)

If you already use this input for astrometry (see above), give a function that returns the sum of the two terms. In that case ``juliet`` can't tell that there is astrometry in the
fit, so there is no ``results.astrometry``. To evaluate the model, use the ``evaluate`` function of the object that you created, with the posterior samples (and any fixed parameter)
as its ``parameter_values``.

.. versionchanged:: 2.3.0
   In ``juliet`` < 2.3.0, the function had to be given in a dictionary, i.e., ``extra_loglikelihood = {'loglikelihood': my_loglikelihood}`` (which still works), and only along with photometry
   or radial-velocities. From 2.3.0, no other data are needed.

.. versionchanged:: 2.2.11
   ``extra_loglikelihood`` was added in 2.2.8, but in ``juliet`` < 2.2.11 it raised an error in every fit. From 2.2.11, it works.

For `Gaussian Processes` (GPs), the regressors can be given in a similar manner as for linear regressors when doing the ``juliet.load`` call (i.e., via the 
analogous ``GP_regressors_lc`` and ``GP_regressors_rv`` inputs). Alternatively, the name of a file which contains the different regressors on each column with the 
last column being the instrument name can be given through the same ``juliet.load`` call using the ``GPlceparamfile`` for the file defining the GP regressors 
for the lightcurves and ``GPrveparamfile`` for the file defining the GP regressors for the radial-velocities. (For astrometry, the GP depends on time unless you
give ``GP_regressors`` to ``juliet.astrometry_likelihood``.)

``juliet`` automatically identifies which kernel the user wants to use for each instrument depending on the name of the GP hyperparameters in the `priors`. 
For instrument-by-instrument models (i.e., GP regressions which are individual to each instrument) the parameter names follow the ``pname_instrument`` form, 
where ``pname`` is any of the parameter names listed below and ``instrument`` is a given instrument (e.g., ``GP_sigma_TESS``). For so-called "global" models, 
which are models that are `not` instrument-specific (for more details on the difference between those types of models, check the ``juliet`` paper and/or the 
:ref:`gps` tutorial), the parameter names follow the ``pname_lc`` form for global lightcurve models, and ``pname_rv`` for radial-velocity global models. 

Below we list the GP kernels implemented so far within `juliet`. More kernels can be implemented upon request and/or via git push to the `juliet` repository --- 
again, for usage details, please check out the :ref:`gps` tutorial. In the expressions below, :math:`\tau` is the difference between two values of the external
parameter (e.g., the time), and "units of the data" are relative flux for the photometry (**not** ppm), the units of the measurements for RVs and mas for astrometry:

.. versionchanged:: 2.2.11
   Only the documentation of the celerite kernels changed here, not the code. Before 2.2.11, this page said that ``GP_B`` and ``GP_sigma`` are amplitudes in ppm for the
   photometry in all of them, and that ``GP_timescale`` is a time/length-scale. The code has always used the definitions below: these parameters are in the units of the data, ``GP_B`` and
   the ``GP_sigma`` of the exponential and Matern multiplied by exponential kernels are variances, and ``GP_timescale`` is the inverse of a time/length-scale. If you
   set your priors from this page, revisit them.

**Multi-dimensional squared-exponential kernel**

Its covariance is :math:`k = \sigma^2 \exp(-\sum_i \alpha_i \tau_i^2/2)`, with the sum over the external parameters.

.. versionchanged:: 2.2.11
   In ``juliet`` < 2.2.11, the variance of this kernel and of the Matern 3/2 one below was :math:`n\sigma^2`, with :math:`n` the number of external parameters. From 2.2.11, it is
   :math:`\sigma^2`, so ``GP_sigma`` is always the standard deviation of the GP. Nothing changes with one external parameter. With more, multiply the ``GP_sigma`` of earlier fits (and the
   limits of its prior) by :math:`\sqrt{n}` to get the same GP.

+------------------------------+--------------------------------------------------------------------------------------+
| Hyperparameters              |           Description                                                                |   
+==============================+======================================================================================+
| ``GP_sigma``                 |   Amplitude of the GP (in ppm for the photometry, units of measurements for RVs)     |
+------------------------------+--------------------------------------------------------------------------------------+
| ``GP_alpha0``                | Inverse (squared) length-scale/normalized amplitude of the first external parameter  |
+------------------------------+--------------------------------------------------------------------------------------+
| ``GP_alpha1``                | Inverse (squared) length-scale/normalized amplitude of the second external parameter |
+------------------------------+--------------------------------------------------------------------------------------+
| ...                          | ...                                                                                  |
+------------------------------+--------------------------------------------------------------------------------------+
| ``GP_alphan``                | Inverse (squared) length-scale/normalized amplitude of the n+1 external parameter    |
+------------------------------+--------------------------------------------------------------------------------------+

**Multi-dimensional Matern 3/2 kernel**

Its covariance is :math:`k = \sigma^2 (1 + r)\exp(-r)`, with :math:`r^2 = 3\sum_i \alpha_i \tau_i^2` (see the note on the variance in the kernel above). This kernel is in ``juliet`` since version 2.0.26.

+------------------------------+--------------------------------------------------------------------------------------+
| Hyperparameters              |           Description                                                                |
+==============================+======================================================================================+
| ``GP_sigma``                 |   Amplitude of the GP (in ppm for the photometry, units of measurements for RVs)     |
+------------------------------+--------------------------------------------------------------------------------------+
| ``GP_malpha0``               | Inverse (squared) length-scale of the first external parameter                       |
+------------------------------+--------------------------------------------------------------------------------------+
| ``GP_malpha1``               | Inverse (squared) length-scale of the second external parameter                      |
+------------------------------+--------------------------------------------------------------------------------------+
| ...                          | ...                                                                                  |
+------------------------------+--------------------------------------------------------------------------------------+
| ``GP_malphan``               | Inverse (squared) length-scale of the n+1 external parameter                         |
+------------------------------+--------------------------------------------------------------------------------------+

**Exp-sine-squared kernel**

Its covariance is :math:`k(\tau) = \sigma^2 \exp(-\alpha \tau^2/2) \exp\left[-\Gamma \sin^2(\pi\tau/P_{rot})\right]`.

.. versionchanged:: 2.2.11
   In juliet 2.2.6 to 2.2.10, the kernel used :math:`\ln \Gamma` instead of :math:`\Gamma` in this expression, so values of ``GP_Gamma``
   below 1 gave a negative coefficient. From 2.2.11, ``GP_Gamma`` is the coefficient :math:`\Gamma` itself, as in versions up to 2.2.5.
   If you fitted this kernel with 2.2.6 to 2.2.10, revisit your priors on ``GP_Gamma`` (see the changelog).

+------------------------------+-------------------------------------------------------------------------------------+
| Hyperparameters              |           Description                                                               |
+==============================+=====================================================================================+
| ``GP_sigma``                 |   Amplitude of the GP (in ppm for the photometry, units of measurements for RVs)    |
+------------------------------+-------------------------------------------------------------------------------------+
| ``GP_alpha``                 |          Inverse (squared) length-scale of the external parameter                   |
+------------------------------+-------------------------------------------------------------------------------------+
| ``GP_Gamma``                 |     Coefficient of the sine-part of the kernel (dimensionless, greater than 0)      |
+------------------------------+-------------------------------------------------------------------------------------+
| ``GP_Prot``                  |                   Period of the quasi-periodic kernel                               |
+------------------------------+-------------------------------------------------------------------------------------+

**celerite quasi-periodic kernel**

Its covariance is :math:`k(\tau) = \frac{B}{2+C} \exp(-\tau/L)\left[\cos(2\pi\tau/P_{rot}) + (1+C)\right]`.

+------------------------------+-------------------------------------------------------------------------------------+
| Hyperparameters              |           Description                                                               |
+==============================+=====================================================================================+
| ``GP_B``                     |         Variance of the GP (in units of the data squared, **not** in ppm)           |
+------------------------------+-------------------------------------------------------------------------------------+
| ``GP_C``                     |                   Additive factor impacting on the amplitude of the GP              |
+------------------------------+-------------------------------------------------------------------------------------+
| ``GP_L``                     |                           Length-scale of exponential part of the GP                |
+------------------------------+-------------------------------------------------------------------------------------+
| ``GP_Prot``                  |                           Period of the quasi-periodic GP                           |
+------------------------------+-------------------------------------------------------------------------------------+

**celerite Simple Harmonic Oscillator (SHO) kernel**

The variance of this GP is :math:`S_0 \omega_0 Q`, in units of the data squared (**not** in ppm). The frequency :math:`\omega_0` is an angular one, i.e.,
:math:`2\pi` over the period.

+------------------------------+-------------------------------------------------------------------------------------+
| Hyperparameters              |           Description                                                               |
+==============================+=====================================================================================+
| ``GP_S0``                    |                          Characteristic power of the SHO                            |
+------------------------------+-------------------------------------------------------------------------------------+
| ``GP_omega0``                |                        Characteristic frequency of the SHO                          |
+------------------------------+-------------------------------------------------------------------------------------+
|         ``GP_Q``             |                              Quality factor of the SHO                              |
+------------------------------+-------------------------------------------------------------------------------------+

**celerite double SHO (rotation) kernel**

The sum of two SHOs, at the rotation period and half of it. It's the same parametrization as the `RotationTerm of celerite2 
<https://celerite2.readthedocs.io/en/latest/api/python/#celerite2.terms.RotationTerm>`_. With :math:`Q_1 = 1/2 + Q_0 + \delta Q` and 
:math:`Q_2 = 1/2 + Q_0`, the oscillators have frequencies :math:`\omega_1 = 4\pi Q_1 / (P\sqrt{4Q_1^2 - 1})` and 
:math:`\omega_2 = 8\pi Q_2 / (P\sqrt{4Q_2^2 - 1})`, and powers :math:`S_1 = \sigma^2 / [(1 + f)\omega_1 Q_1]` and 
:math:`S_2 = f\sigma^2 / [(1 + f)\omega_2 Q_2]`. 

.. versionchanged:: 2.2.11
   In juliet < 2.2.11, :math:`\omega_2` used :math:`Q_1` instead of :math:`Q_2`, unlike celerite2's ``RotationTerm``. From 2.2.11, it uses
   :math:`Q_2`. The two are identical for :math:`\delta Q = 0`, and ``GP_Q0`` must now be greater than 0. This kernel was not in these
   docs before 2.2.11.

+------------------------------+-------------------------------------------------------------------------------------+
| Hyperparameters              |           Description                                                               |
+==============================+=====================================================================================+
| ``GP_sigma``                 |      Standard deviation of the GP (in the units of the data, **not** in ppm)        |
+------------------------------+-------------------------------------------------------------------------------------+
| ``GP_Q0``                    |  Quality factor of the secondary oscillator, minus 1/2 (must be greater than 0)     |
+------------------------------+-------------------------------------------------------------------------------------+
| ``GP_period``                |                                 Rotation period                                     |
+------------------------------+-------------------------------------------------------------------------------------+
| ``GP_f``                     |              Fractional amplitude of the secondary oscillator                       |
+------------------------------+-------------------------------------------------------------------------------------+
| ``GP_dQ``                    |            Difference between the two oscillators' quality factors                  |
+------------------------------+-------------------------------------------------------------------------------------+

**celerite (approximate) Matern kernel**

Its covariance is (approximately) :math:`k(\tau) = \sigma^2 (1 + \sqrt{3}\tau/\rho)\exp(-\sqrt{3}\tau/\rho)`.

+------------------------------+-------------------------------------------------------------------------------------+
| Hyperparameters              |           Description                                                               |
+==============================+=====================================================================================+
|       ``GP_sigma``           |      Standard deviation of the GP (in the units of the data, **not** in ppm)        |
+------------------------------+-------------------------------------------------------------------------------------+
|          ``GP_rho``          |                          Time/length-scale of the GP                                |
+------------------------------+-------------------------------------------------------------------------------------+

**celerite exponential kernel**

Its covariance is :math:`k(\tau) = \sigma_{GP} \exp(-T\tau)`, with :math:`\sigma_{GP}` being ``GP_sigma`` (note it is **not** squared) and :math:`T` being ``GP_timescale``.

+------------------------------+-------------------------------------------------------------------------------------+
| Hyperparameters              |           Description                                                               |
+==============================+=====================================================================================+
| ``GP_sigma``                 |         Variance of the GP (in units of the data squared, **not** in ppm)           |
+------------------------------+-------------------------------------------------------------------------------------+
| ``GP_timescale``             |         Inverse of the time/length-scale of the GP (e.g., in 1/days)                |
+------------------------------+-------------------------------------------------------------------------------------+

**celerite (approximate) Matern multiplied by exponential kernel**

Its covariance is the one of the exponential kernel above multiplied by a Matern of unit variance.

+----------------------------+-------------------------------------------------------------------------------------+
| Hyperparameters            |           Description                                                               |
+============================+=====================================================================================+
| ``GP_sigma``               |        Variance of the GP (in units of the data squared, **not** in ppm)            |
+----------------------------+-------------------------------------------------------------------------------------+
| ``GP_rho``                 |                  Time/length-scale of the Matern part of the GP                     |
+----------------------------+-------------------------------------------------------------------------------------+
| ``GP_timescale``           |    Inverse of the time/length-scale of the exponential part of the GP               |
+----------------------------+-------------------------------------------------------------------------------------+

**celerite (approximate) Matern plus SHO kernel**

The sum of the (approximate) Matern and the SHO kernels above, with the same definitions and units (since ``juliet`` 2.2.3).

+------------------------------+-------------------------------------------------------------------------------------+
| Hyperparameters              |           Description                                                               |
+==============================+=====================================================================================+
| ``GP_sigma``                 | Standard deviation of the Matern part (in the units of the data, **not** in ppm)    |
+------------------------------+-------------------------------------------------------------------------------------+
| ``GP_rho``                   |               Time/length-scale of the Matern part of the GP                        |
+------------------------------+-------------------------------------------------------------------------------------+
| ``GP_S0``                    |                          Characteristic power of the SHO                            |
+------------------------------+-------------------------------------------------------------------------------------+
| ``GP_omega0``                |                        Characteristic frequency of the SHO                          |
+------------------------------+-------------------------------------------------------------------------------------+
| ``GP_Q``                     |                              Quality factor of the SHO                              |
+------------------------------+-------------------------------------------------------------------------------------+


Priors
-------

As introduced at the beggining, a set of priors can be defined for the parameters under consideration via the ``priors`` variable, 
which can be either a filename containing a file with the priors as was done in the :ref:`quicktest` section, or a dictionary, as 
was also done in that section. Currently, `juliet` supports the following prior distributions to be defined for the parameters:

+---------------------+-----------------------------------------------------+----------------------+
|    Distribution     |     Description                                     | Hyperparameters      |
+=====================+=====================================================+======================+
| ``Uniform``         | A uniform distribution defined                      | ``a,b``              |
|                     | between a lower (``a``) and upper (``b``) limit.    |                      |
+---------------------+-----------------------------------------------------+----------------------+
| ``Normal``          |  A normal distribution defined by its mean ``mu``   | ``mu,sigma``         | 
|                     |  and standard-deviation ``sigma``.                  |                      |
+---------------------+-----------------------------------------------------+----------------------+
| ``TruncatedNormal`` |  A normal distribution defined by its mean ``mu``   |                      |
|                     |  and standard-deviation ``sigma``, along with a     | ``mu,sigma,a,b``     |
|                     |  lower (``a``) and upper (``b``) limit defining     |                      |
|                     |  its support.                                       |                      |
+---------------------+-----------------------------------------------------+----------------------+
| ``Jeffreys`` or     |  A log-uniform distribution defined between a       |  ``a,b``             |
| ``Loguniform``      |  lower (``a``) and upper (``b``) limit.             |                      |
+---------------------+-----------------------------------------------------+----------------------+
| ``Beta``            |  A beta distribution having support between 0 and 1 |  ``alpha,beta``      |
|                     |  defined by its ``alpha`` and ``beta`` parameters.  |                      |
+---------------------+-----------------------------------------------------+----------------------+
| ``Exponential``     |  A Gamma distribution of shape ``a`` and scale 1,   |  ``a``               |
|                     |  i.e., proportional to ``x^(a-1) exp(-x)``, for     |                      |
|                     |  ``x`` larger than 0. Its mean is ``a``. Only with  |                      |
|                     |  ``a = 1`` is it an exponential distribution.       |                      |
+---------------------+-----------------------------------------------------+----------------------+
| ``ModJeffreys``     |  A modified Jeffreys distribution, proportional to  |  ``a,b``             |
|                     |  ``1/(x + a)`` between 0 and an upper limit ``b``:  |                      |
|                     |  uniform for ``x`` well below ``a``, and            |                      |
|                     |  log-uniform well above it.                         |                      |
+---------------------+-----------------------------------------------------+----------------------+

Note that the hyperparameters have to be passed on the order defined above in the prior file or dictionary. The names of the 
distributions can be written in any capitalisation (e.g., ``loguniform`` or ``LogUniform``). In a prior file, blank lines and 
lines starting with ``#`` are skipped.
Further distributions can be made available for `juliet` upon request, as they are extremely easy to implement. 
If a parameter wants to be fixed to a known value, then the prior distribution can be set to `FIXED`. 

.. versionchanged:: 2.2.11
    In juliet < 2.2.11, ``loguniform``, ``jeffreys`` and ``fixed`` had to be in lower case in a prior dictionary (not in a prior
    file). From 2.2.11, any capitalisation works in both.

If you use the MCMC samplers (``sampler = 'emcee'``, since ``juliet`` 2.1.0, or ``sampler = 'zeus'``, since 2.2.0), you also have to give a starting value for each of the
free parameters. If the priors are in a dictionary, pass another dictionary with these values through the ``starting_point`` input, e.g.,
``juliet.load(..., starting_point = {'P_p1': 1.0079, 't0_p1': 1325.53, ...})``. If the priors are in a file, add them to it as a fourth column:

.. code-block:: bash

   P_p1       normal     1.0,0.1      1.0079
   t0_p1      normal     1325.5,0.1   1325.53

If you give both, the values in ``starting_point`` are used over the ones in the file.

.. versionchanged:: 2.2.11
   In ``juliet`` < 2.2.11, ``starting_point`` was ignored without a warning if the priors were in a file. From 2.2.11, it is used.

Outputs
-------

Once a ``juliet`` fit is ran (e.g., ``results = dataset.fit()``), this will generate a ``juliet.fit`` object which has several features 
the user can explore. The most important is the ``juliet.fit.posteriors`` dictionary, which contains three important keys: 
``posterior_samples``, which is a dictionary having the posterior samples for all the fitted parameters, ``lnZ``, which has the 
log-evidence for the current fit and ``lnZerr`` which has the error on the log-evidence (which can be too small, see 
:ref:`evidence_errors`). This same dictionary is also automatically 
saved to the output folder if there was one defined by the user as a .pkl file. 

In addition, a file called ``posteriors.dat`` file is also printed out if an output folder is given, which is of the form

.. code-block:: bash

   # Parameter Name                 Median                  Upper 68 CI             Lower 68 CI 
   q2_TESS                          0.4072409698            0.3509391055            0.2793487941
   P_p1                             1.0079166018            0.0000827690            0.0000545234
   a_p1                             4.5224665335            0.5972474545            1.3392152148
   q1_TESS                          0.2178116586            0.2583946746            0.1424332922
   p_p1                             0.0146632299            0.0008468341            0.0006147659
   b_p1                             0.5122384103            0.2961574900            0.3206523210
   inc_p1                           83.5179400288           4.3439922509            8.1734713106
   mflux_TESS                       -0.0000154812           0.0000021394            0.0000020902
   rho                              1722.5385338667         776.2573107345          1121.9672108451
   t0_p1                            1325.5386166342         0.0008056050            0.0012949209
   sigma_w_TESS                     127.3813413245          3.6857084428            3.3647860049

This contains on the first column the parameter name, in the second the median, in the third the upper 68% credibility band in 
the fourth column the 68% lower credibility band of the parameter (both as distances from the median), as extracted from the posterior distribution. For more output 
results (e.g., model evaluations, predictions, plots) check out the tutorials!

.. versionchanged:: 2.2.11
    In juliet < 2.2.11, with an even number of posterior samples, the medians and credibility bands were one sample too high in the
    ordered list of samples (a small difference, unless there are few samples). From 2.2.11, the median is the mean of the two
    central samples.

    In juliet < 2.2.11, the derived inclination (``inc_p1``) was wrong when ``ecc_p1`` or ``omega_p1`` was fixed, unless the orbit was
    circular. From 2.2.11, it uses the fixed values. This file is only written if it doesn't exist: to correct the one of an
    earlier fit, delete it, load the folder and call ``fit`` again, which reads the saved samples.

Saving and resuming dynesty fits
--------------------------------

Fits can take a long time, and sometimes they get interrupted. If you are using ``dynesty``, ``juliet`` can save the state of the sampler every now and then (since
version 2.2.9). To do this, simply do:

.. code-block:: python

    dataset = juliet.load(..., out_folder = yourfolder)
    results = dataset.fit(sampler = 'dynesty', dynesty_save_states = True, checkpoint_every = 600)

where ``checkpoint_every`` is the time between saves in seconds (60 by default). The state is saved in ``yourfolder``, in a file whose name ends in
``_checkpoint.pkl``. If the fit is interrupted, load the same dataset with the same ``out_folder`` and resume it with:

.. code-block:: python

    results = dataset.fit(sampler = 'dynesty', dynesty_resume = True, \
                          dynesty_save_states = True, checkpoint_every = 600)

This works in the same way with ``sampler = 'dynamic_dynesty'``.

.. versionchanged:: 2.2.11
   In ``juliet`` < 2.2.11, ``dynamic_dynesty`` fits started again from the beginning unless ``resume = True`` was given too. From 2.2.11, ``dynesty_resume = True`` is enough.
