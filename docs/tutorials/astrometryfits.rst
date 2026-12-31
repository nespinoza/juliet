.. _astrometryfits:

Fitting astrometry
===================

We have dealt so far with two of the marks that exoplanets leave in the data of their stars: the light they block when they transit, which we fitted in
the :ref:`transitfit` tutorial, and the back-and-forth motion they impose on the star in our line of sight, which we fitted in the :ref:`rvfits` tutorial.
The star, however, also moves *on the plane of the sky* because of its planets. If we could see that motion, we would learn something that the
radial-velocities alone don't tell us: the inclination of the orbit and, with it, the actual mass of the planet (and not only :math:`m\sin i`) --- even
if the planet doesn't transit!

So --- why aren't we all doing this? Because this motion is tiny. An observer 10 parsecs away from us would see Jupiter move the Sun in an orbit with a
semi-major axis of only 0.5 milliarcseconds (mas). That is about the size of a coin seen from 10,000 km away (!). The *Gaia* mission, however, has
been able to measure signals like this one, and since its fourth data release (DR4, December of 2026) the individual measurements behind them are
public. Since version 2.3.0, ``juliet`` can fit them as well --- either alone or simultaneously with transits and radial-velocities. In this tutorial, we
explore how.

The astrometric model
----------------------

Before going into the fits, it is useful to first understand what *Gaia* measures. As the satellite scans the sky, a given star crosses its detectors many
times over the years. In each of those crossings, *Gaia* measures the position of the star very precisely, but it does so (mostly) in *one* direction: the one of the scan.
This one-dimensional position is usually called the "abscissa". Each of them doesn't tell us much by itself, but as the direction of the scan
changes from one crossing to the next, all of them together constrain how the star moves in *two* dimensions.

In ``juliet``, the model for the abscissas is essentially of the same form as the ones already introduced for lightcurves and radial-velocities in the
previous tutorials, i.e.,

:math:`\mathcal{M}_{i}(t) + \epsilon_i(t)`,

where :math:`\epsilon_i(t)` is a noise model for instrument :math:`i`, which here we assume is white-gaussian noise --- we will play with Gaussian Processes below --- (i.e., :math:`\epsilon_i(t)\sim \mathcal{N}(0,\sqrt{\sigma_i(t)^2 + \sigma_{w,i}^2})`,
where :math:`\sigma_{w,i}` is a jitter term), and where the deterministic part of the model is given by

:math:`\mathcal{M}_{i}(t) = \left[\Delta\alpha_{*,i} + \mu_{\alpha*}(t-t_\mathrm{ref}) + E(t)\right]\sin\theta + \left[\Delta\delta_i + \mu_{\delta}(t-t_\mathrm{ref}) + N(t)\right]\cos\theta + \varpi f_\varpi`.

This looks scarier than it is. The first bracket is simply the position of the star towards the east, and the second one its position towards the north. Here, :math:`\Delta\alpha_{*,i}` and :math:`\Delta\delta_i`
are the offsets in right ascension and declination of the star with respect to a fixed point in the sky at a reference epoch :math:`t_\mathrm{ref}` (J2017.5 for *Gaia* DR4),
:math:`\mu_{\alpha*}` and :math:`\mu_{\delta}` are its proper motions and :math:`\varpi` is its parallax. The planets are in :math:`E(t)` and :math:`N(t)`, which are
the offsets of the star with respect to the center of mass of the system due to its Keplerian orbit (if there is more than one planet, their contributions are simply added). Finally, :math:`\theta` is the position
angle of the scan and :math:`f_\varpi` is the so-called parallax factor, which tells us how much the parallax moves the star along that scan. These last two are not parameters: they are known for each measurement,
and are thus given along with the data.

Astrometric fits
-----------------

To showcase the ability of ``juliet`` to fit astrometry, here we will play with the *Gaia* DR4 data of Gaia-4, a star with a planet that was discovered thanks to its *Gaia*
astrometry, and which was then confirmed with radial-velocities by `Stefansson et al. (2025) <https://arxiv.org/abs/2410.05654>`_.

First of all, we need the data. In the same way as ``juliet`` has functions to get *TESS* data, it also has one to download the *Gaia* DR4 data of your favorite star,
which only needs its name (and the ``astroquery`` package, which you can get with ``pip install astroquery``):

.. code-block:: python

    import juliet
    t, w, werr, angle, factor = juliet.get_all_Gaia_data('Gaia-4')

This returns the times (in BJD TDB), the abscissas and their errors (both in mas), the position angles of the scans (in degrees) and the parallax factors --- just what we need for the model above. The
download takes about a minute, so in case you prefer to follow this tutorial without it, we have uploaded the same dataset (credit: ESA/Gaia/DPAC) in a
``juliet``-friendly format [`here <https://github.com/nespinoza/juliet/blob/master/docs/tutorials/gaia4_astrometry.dat>`_]. Let us load it, and use it to create an
``astrometry_likelihood`` object, which is how we pass astrometry to ``juliet``:

.. code-block:: python

    import juliet
    import numpy as np

    # Load the data, and create the object with the likelihood of the astrometry:
    t, w, werr, angle, factor = np.loadtxt('gaia4_astrometry.dat', unpack = True)
    astrometry = juliet.astrometry_likelihood(t, w, werr, angle, factor)

Let us first try the simplest hypothesis: that this star has no planets. In this case, the model has five parameters: the parallax (``plx``, in mas), the proper motions in right ascension
and declination (``pmra`` and ``pmdec``, in mas per year) and the offsets at the reference epoch (``dra_Gaia`` and ``ddec_Gaia``, in mas). To these, we add a jitter term
(``sigma_w_Gaia``, in mas as well). We will assume wide priors for all of them, around the values in the *Gaia* catalogue. The object we just created goes into the ``extra_loglikelihood``
flag of ``juliet.load`` and, as we have neither lightcurves nor radial-velocities here, that is all the data we need to pass:

.. code-block:: python

    priors = {}

    # Name of the parameters to be fit:
    params = ['plx', 'pmra', 'pmdec', 'dra_Gaia', 'ddec_Gaia', 'sigma_w_Gaia']

    # Distributions:
    dists = ['uniform', 'uniform', 'uniform', 'uniform', 'uniform', 'loguniform']

    # Hyperparameters
    hyperps = [[10.,20.], [-85.,-65.], [5.,30.], [-5.,5.], [-5.,5.], [1e-3,1.]]

    # Populate the priors dictionary:
    for param, dist, hyperp in zip(params, dists, hyperps):
        priors[param] = {}
        priors[param]['distribution'], priors[param]['hyperparameters'] = dist, hyperp

    # Load and fit:
    dataset = juliet.load(priors = priors, extra_loglikelihood = astrometry,\
                          out_folder = 'gaia4_noplanet')
    results = dataset.fit()

.. note::
   It might be tempting to use the parallax and proper motions of the *Gaia* catalogue, along with their (small!) errors, as priors. Note, however, that those values were obtained from
   these very same measurements, so doing this would be using the data twice.

Now, let us add a planet to the model. The period, time-of-transit center, eccentricity and argument of periastron are the same parameters we already know from the previous tutorials (if the planet doesn't transit,
``t0_p1`` is simply the time at which it would do so if we saw its orbit edge-on). On top of those, we need three new parameters to define how the orbit looks on the sky:

- **The inclination of the orbit**, which can be either ``inc_p1`` (in degrees) or its cosine, ``cosi_p1``. Here we use the latter with a uniform prior between -1 and 1, which is the
  one that corresponds to orbits that are oriented at random. A negative cosine is an inclination larger than 90 degrees, in which case the star moves clockwise on the sky.
- **The position angle of the ascending node**, ``Omega_p1`` (:math:`\Omega`, in degrees, from north through east). This is the direction in which we see the star when it crosses the plane of the sky moving *away* from us. Careful with the capital
  letter: ``omega_p1`` (:math:`\omega`) is still the argument of periastron!
- **The semi-major axis of the orbit of the star**, ``alphastar_p1`` (:math:`\alpha_*`, in mas), which is usually called the "astrometric signature" of the planet.

Two details about the priors. The first is about the one on ``t0_p1`` which, as we discussed in the :ref:`rvfits` tutorial, should be about one period wide: without transits, we only know ``t0_p1``
modulo the period. If the prior is shorter than the period, it can leave the right solution out. If it is longer, some orbits are counted more than once, but this is not a big deal: it changes the log-evidence by less than :math:`\ln 2 = 0.69`. So, if you don't know
your period very well, make this prior at least as wide as the longest period you consider, and use the same one in all the models you compare. Here we already know that the period is around 570 days, so we use a prior that is 580 days wide.

The second one is about ``Omega_p1``. Astrometry alone
can't tell us if the star is moving towards us or away from us, and because of this for every orbit there is a second one that looks *exactly* the same on the sky: one with 180 degrees added to both
``omega_p1`` and ``Omega_p1`` (and with the corresponding change in ``t0_p1``). To avoid having the same planet twice in our posterior, we thus use a prior for ``Omega_p1`` that is 180 degrees wide. Any such range will do, as long as
the solution doesn't fall at one of its edges --- here we use one from 90 to 270 degrees:

.. code-block:: python

    # Add a planet to the priors:
    params = params + ['P_p1', 't0_p1', 'secosomega_p1', 'sesinomega_p1',\
                       'cosi_p1', 'Omega_p1', 'alphastar_p1']
    dists = dists + ['uniform', 'uniform', 'uniform', 'uniform',\
                     'uniform', 'uniform', 'loguniform']
    hyperps = hyperps + [[400.,800.], [2458150.,2458730.], [-1.,1.], [-1.,1.],\
                         [-1.,1.], [90.,270.], [0.01,10.]]

    # Repopulate priors dictionary:
    priors = {}

    for param, dist, hyperp in zip(params, dists, hyperps):
        priors[param] = {}
        priors[param]['distribution'], priors[param]['hyperparameters'] = dist, hyperp

    # Load and fit:
    dataset = juliet.load(priors = priors, extra_loglikelihood = astrometry,\
                          out_folder = 'gaia4_1planet')
    results1 = dataset.fit()

So, how did we do? Let's plot the residuals of both fits. To extract the models, we use the ``results.astrometry.evaluate()`` function, which works in an analogous fashion to the
``results.lc.evaluate()`` and ``results.rv.evaluate()`` functions of the previous tutorials (with the only difference that the model is evaluated at the times and scans of the data):

.. code-block:: python

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize = (12,6), sharex = True, sharey = True)
    for ax, fit, name in zip(axes, [results, results1], ['No planet', '1 planet']):
        # Residuals of the median model:
        residuals = w - fit.astrometry.evaluate()
        # Plot them with the original errorbars, and with the median jitter added in quadrature:
        jitter = np.median(fit.posteriors['posterior_samples']['sigma_w_Gaia'])
        ax.errorbar(t - 2457000, residuals, yerr = werr, fmt = 'o',\
                    mec = 'cornflowerblue', ecolor = 'cornflowerblue',\
                    elinewidth = 3, mfc = 'white', ms = 7, zorder = 10)
        ax.errorbar(t - 2457000, residuals, yerr = np.sqrt(werr**2 + jitter**2), fmt = 'none',\
                    ecolor = 'cornflowerblue', alpha = 0.5, zorder = 5)
        ax.axhline(0, color = 'black', zorder = 1)
        ax.set_ylabel('Residuals (mas)')
        ax.set_title(r'{0:} | Log-evidence: {1:.3f} $\pm$ {2:.3f}'.format(name,\
                     fit.posteriors['lnZ'], fit.posteriors['lnZerr']))
    ax.set_xlabel('Time (BJD - 2457000)')

.. figure:: gaia4_residuals.png
   :alt: Residuals of the fits without a planet and with one planet.

Woah! The planet is really there. The log-evidence of the 1-planet model is much larger than the one without planets, :math:`\Delta \ln Z = 97.8`. Note also what happened with the jitter: it is 0.122 mas for the
fit without a planet --- more than four times the typical errorbar in this dataset --- and it goes down to only 0.019 mas once we add the planet to the model.

.. note::
   We cheated a little bit here: we used a prior on the period from 400 to 800 days because we already knew it was around 570 days. What if you don't know the period of your planet? In that case, you can use a ``loguniform`` prior
   covering all the possible ones, and make the prior on ``t0_p1`` as wide as the longest of them. We tried this on this dataset with periods from 10 to 3000 days, and four out of four fits with ``MultiNest`` found this very same planet in
   a few minutes each. With ``dynesty`` one out of four fits got stuck before finding it, but all four found it with ``dataset.fit(sampler = 'dynesty', walks = 100)``, which makes the sampler take more steps before each
   new sample (and the fit about three times longer). As always, it is a good idea to repeat this kind of fit a few times, and compare the results.

Residuals are nice, but what we really want to see here is the star moving! The ``results.astrometry.orbit()`` function gives us exactly that: the position of the star in its orbit at any given time, towards the
east and towards the north. Let's use it to plot the orbit along with some samples from the posterior. We'll put the data on top of it as well, but remember that each measurement only tells us
where the star was *along the scan* --- this is why, in this plot, the errorbars all go in different directions:

.. code-block:: python

    posteriors = results1.posteriors['posterior_samples']

    # Times that cover one orbit:
    P = np.median(posteriors['P_p1'])
    orbit_times = np.linspace(2458000., 2458000. + P, 300)

    # Orbit for 50 samples of the posterior, and the median of (by default) 1000 of them:
    orbits, _ = results1.astrometry.orbit(orbit_times, nsamples = 50, return_samples = True)
    east, north = results1.astrometry.orbit(orbit_times)

    fig = plt.figure(figsize = (7,7))
    for orbit in orbits:
        plt.plot(orbit[0], orbit[1], color = 'grey', lw = 1, alpha = 0.2, zorder = 1)
    plt.plot(east, north, color = 'black', lw = 2, zorder = 10, label = 'Orbit of the star')
    plt.plot(0, 0, '+', color = 'black', ms = 12, zorder = 10, label = 'Center of mass')

    # Put each measurement where the star was at that time, plus its residual along the scan:
    x, y = results1.astrometry.orbit(t)
    residuals = w - results1.astrometry.evaluate()
    dx, dy = np.sin(np.radians(angle)), np.cos(np.radians(angle))
    x, y = x + residuals*dx, y + residuals*dy
    plt.plot(np.array([x - werr*dx, x + werr*dx]), np.array([y - werr*dy, y + werr*dy]),\
             color = 'cornflowerblue', alpha = 0.5, zorder = 4)
    plt.plot(x, y, 'o', mec = 'cornflowerblue', mfc = 'white', ms = 6,\
             label = 'Gaia DR4', zorder = 5)

    # On the sky, the east is to the left:
    plt.axis('equal')
    plt.gca().invert_xaxis()
    plt.xlabel('Towards the east (mas)')
    plt.ylabel('Towards the north (mas)')
    plt.legend()

.. figure:: gaia4_orbit.png
   :alt: Orbit of the star Gaia-4 on the sky, with the data of Gaia DR4.

Beautiful! That is a star being moved around by its planet, as seen on the sky.

The mass of the planet
+++++++++++++++++++++++

One of the nice things about astrometry is that the size of the orbit gives us the mass of the planet. The parallax is what allows us to go from mas to au, as :math:`a_* = \alpha_*/\varpi`. Then, from Kepler's
third law, we have that

:math:`M_p = a_* \left(\frac{M_* + M_p}{P}\right)^{2/3}`,

where the masses are in solar masses, the period is in years and :math:`a_*` is in au. Note that the mass of the planet is on both sides of this equation, but this is not a problem: we can start with a mass of zero on the right-hand side
and simply repeat the calculation until the result doesn't change. The only thing we need is the mass of the star, which is :math:`0.644 \pm 0.02` solar masses (`Stefansson et al. 2025 <https://arxiv.org/abs/2410.05654>`_):

.. code-block:: python

    def planet_mass(a_star, P):
        """
        Mass of the planet (in Jupiter masses), from the semi-major axis of the orbit
        of the star (in au) and the period (in days).
        """
        Ms = np.random.normal(0.644, 0.02, len(P))
        Mp = 0.
        for i in range(10):
            Mp = a_star * ((Ms + Mp) / (P / 365.25))**(2./3.)
        return Mp * 1047.57

    Mp = planet_mass(posteriors['alphastar_p1'] / posteriors['plx'], posteriors['P_p1'])
    print('Mass: {0:.1f} +/- {1:.1f} Jupiter masses'.format(np.median(Mp), np.std(Mp)))

This gives :math:`10.8 \pm 0.5` Jupiter masses --- and that's from the *Gaia* data alone.

What about systematics?
+++++++++++++++++++++++

So far we have assumed that the errors of the measurements are independent of each other. But what if there is something else in the data that we don't know about? Just as with lightcurves and radial-velocities, we can use a Gaussian Process
(GP) to find out. All the kernels described in the :ref:`gps` tutorial can be used here as well: to add one, simply define priors for its parameters, using the name of the instrument (``GP_sigma_Gaia``, ``GP_rho_Gaia``, etc.).
By default, the GP depends on time. Let us then add a Matern kernel to our 1-planet fit, for which ``GP_sigma_Gaia`` is the standard deviation of the GP (in mas) and ``GP_rho_Gaia`` its time-scale (in days):

.. code-block:: python

    # Add a GP to the priors of the 1-planet fit:
    params_gp = params + ['GP_sigma_Gaia', 'GP_rho_Gaia']
    dists_gp = dists + ['loguniform', 'loguniform']
    hyperps_gp = hyperps + [[1e-3,1.], [0.1,100.]]

    priors = {}

    for param, dist, hyperp in zip(params_gp, dists_gp, hyperps_gp):
        priors[param] = {}
        priors[param]['distribution'], priors[param]['hyperparameters'] = dist, hyperp

    # Load and fit:
    dataset = juliet.load(priors = priors, extra_loglikelihood = astrometry,\
                          out_folder = 'gaia4_1planet_gp')
    results_gp = dataset.fit()

    print('Log-evidence without a GP: {0:.1f}'.format(results1.posteriors['lnZ']))
    print('Log-evidence with a GP: {0:.1f}'.format(results_gp.posteriors['lnZ']))

This gives a log-evidence of 127.3 with the GP, versus 129.7 without it. In other words, the GP doesn't help, and the data are happy with just a jitter: ``GP_sigma_Gaia`` goes down to about 0.003 mas (ten times smaller than the typical errorbar), and
the parameters of the planet are the same as before --- the period is now :math:`578.5 \pm 3.6` days. It is nice to know that our planet was not a victim (or a product!) of this kind of systematics.

Systematics don't have to depend on time, though. If you suspect that they depend on, e.g., the direction of the scans, pass that to the ``GP_regressors`` flag when creating the object, i.e.,
``juliet.astrometry_likelihood(t, w, werr, angle, factor, GP_regressors = angle)``. The length-scale of the GP is then in degrees. We tried this one as well, with the same outcome.

.. warning::
   GPs are flexible --- so flexible that they can also explain your planet! We tried a fit with the GP and *without* the planet, and its log-evidence is almost 50 larger than the one of our first fit, which had neither of the two. In this case there is no doubt, because
   the model with the planet is still better than that one, by almost another 50. But for a smaller signal, or for one with a period similar to the time-span of the data, it might not be so clear. So always compare the evidence of the
   models with and without the GP and the planet, and be careful with GPs whose time-scales can be similar to the period of the planet.

Joint astrometry and radial-velocity fits
------------------------------------------

As was the case in the :ref:`jointfits` tutorial, joining datasets here is a matter of joining their priors. Astrometry and radial-velocities have, however, much more in common than transits and radial-velocities do, as they are
two different views of the very same motion: that of the star. Not only are the period, time-of-transit center, eccentricity and argument of periastron common to both, but so is the *size* of the orbit. In particular, if we know the semi-amplitude :math:`K`
of the radial-velocities, the inclination and the parallax, then we also know the astrometric signature:

:math:`\alpha_* = \varpi \frac{K P \sqrt{1-e^2}}{2\pi \sin i}`

(where the fraction is in au). Note how we don't even need the mass of the star for this. Because of this, in a joint fit we only have to define a prior for ``K_p1`` (in m/s) and *not* for ``alphastar_p1``: ``juliet`` will
compute the latter from the former. The radial-velocities also tell us when the star is moving away from us so, unlike above, there is now only one possible value for ``Omega_p1`` --- we can thus let it go all the way from 0 to 360 degrees.

Let us then use the 23 radial-velocities of Gaia-4 published by `Stefansson et al. (2025) <https://arxiv.org/abs/2410.05654>`_, which were obtained with the HPF, NEID and FIES spectrographs (you can download them
[`here <https://github.com/nespinoza/juliet/blob/master/docs/tutorials/gaia4_rvs.dat>`_]). One last detail before the fit: it has 19 (!) free parameters, and with that many it is easy for a sampler to miss the right solution. We can help it
with what we have just learned. The period from the astrometry was :math:`578.4 \pm 3.6` days so, instead of a prior from 400 to 800 days, here we use one from 540 to 620 days. This is still wide enough (its edges are about 10-sigma away from our solution), and
it is important that it is: the same astrometry is also in this fit, so using our previous result as a tight prior would be, again, using the data twice:

.. code-block:: python

    # Name of the parameters to be fit:
    params = ['plx', 'pmra', 'pmdec', 'dra_Gaia', 'ddec_Gaia', 'sigma_w_Gaia',\
              'P_p1', 't0_p1', 'secosomega_p1', 'sesinomega_p1',\
              'cosi_p1', 'Omega_p1', 'K_p1',\
              'mu_HPF', 'mu_NEID', 'mu_FIES', 'sigma_w_HPF', 'sigma_w_NEID', 'sigma_w_FIES']

    # Distributions:
    dists = ['uniform', 'uniform', 'uniform', 'uniform', 'uniform', 'loguniform',\
             'uniform', 'uniform', 'uniform', 'uniform',\
             'uniform', 'uniform', 'uniform',\
             'uniform', 'uniform', 'uniform', 'loguniform', 'loguniform', 'loguniform']

    # Hyperparameters
    hyperps = [[10.,20.], [-85.,-65.], [5.,30.], [-5.,5.], [-5.,5.], [1e-3,1.],\
               [540.,620.], [2458150.,2458730.], [-1.,1.], [-1.,1.],\
               [-1.,1.], [0.,360.], [0.,1000.],\
               [-1000.,1000.], [-1000.,1000.], [-1000.,1000.], [0.1,100.], [0.1,100.], [0.1,100.]]

    # Populate the priors dictionary:
    priors = {}

    for param, dist, hyperp in zip(params, dists, hyperps):
        priors[param] = {}
        priors[param]['distribution'], priors[param]['hyperparameters'] = dist, hyperp

    # Load both datasets, and fit them:
    dataset = juliet.load(priors = priors, rvfilename = 'gaia4_rvs.dat',\
                          extra_loglikelihood = astrometry, out_folder = 'gaia4_joint')
    results2 = dataset.fit(sampler = 'dynesty')

.. note::
   We used ``dynesty`` here because ``MultiNest`` struggles with this many parameters. This fit took about 3 minutes on a laptop with ``dynesty`` (1.6 million likelihood evaluations); with ``MultiNest``, we stopped it after twice as many evaluations, as
   it was still going and its files were already using 600 MB of disk space. Just be careful to not compare the log-evidence of this fit with the ones of fits made with another sampler (see :ref:`evidence_errors`).

The radial-velocity part of the results is, as always, in ``results.rv``. Let us plot it in the same way as we did in the :ref:`rvfits` tutorial:

.. code-block:: python

    posteriors = results2.posteriors['posterior_samples']

    # Evaluate the model, and subtract the systemic-velocity to get the Keplerian signal:
    model_times = np.linspace(2460000., 2460600., 1000)
    keplerian = results2.rv.evaluate('HPF', t = model_times) - np.median(posteriors['mu_HPF'])

    fig = plt.figure(figsize=(12,5))
    instruments = ['HPF', 'NEID', 'FIES']
    colors = ['cornflowerblue', 'orangered', 'darkmagenta']
    for instrument, color in zip(instruments, colors):
        jitter = np.median(posteriors['sigma_w_'+instrument])
        mu = np.median(posteriors['mu_'+instrument])
        # Plot original errorbars:
        plt.errorbar(dataset.times_rv[instrument]-2457000, dataset.data_rv[instrument]-mu,\
                     yerr = dataset.errors_rv[instrument], fmt = 'o',\
                     mec = color, ecolor = color, elinewidth = 3, mfc = 'white',\
                     ms = 7, label = instrument, zorder = 10)
        # Plot original errorbars + jitter:
        plt.errorbar(dataset.times_rv[instrument]-2457000, dataset.data_rv[instrument]-mu,\
                     yerr = np.sqrt(dataset.errors_rv[instrument]**2+jitter**2), fmt = 'none',\
                     ecolor = color, alpha = 0.5, zorder = 5)

    plt.plot(model_times-2457000, keplerian, color = 'black', zorder = 1)
    plt.ylabel('RV (m/s)')
    plt.xlabel('Time (BJD - 2457000)')
    plt.legend()

.. figure:: gaia4_rvs.png
   :alt: Radial-velocities of Gaia-4 with the model of the joint fit.

This looks very good. But how do we know that the sampler didn't miss the right solution? A nice trick is to look at the jitters, as they absorb what the model can't explain. If all went well, the one for *Gaia* should be similar to the one we found when
fitting the astrometry alone --- and it is: 0.019 mas in both cases. To be sure, we also repeated this fit 20 times with different seeds, and all of them gave the same solution. Interestingly, this is not what happens with the wider prior on the period from 400 to 800 days: in that case,
3 out of 14 fits ended up in the wrong place, with periods of 515 or 733 days. What gave them away was, precisely, the *Gaia* jitter, which was about 0.1 mas in those fits, i.e., five times larger. If you see something like this in your
own fits, help the sampler with better priors, and repeat them a few times.

And what about the mass of the planet? We can compute it as we did above, but now the size of the orbit comes from the radial-velocity semi-amplitude and the inclination:

.. code-block:: python

    # Semi-major axis of the orbit of the star, in au:
    e = posteriors['secosomega_p1']**2 + posteriors['sesinomega_p1']**2
    sini = np.sqrt(1. - posteriors['cosi_p1']**2)
    a_star = posteriors['K_p1'] * posteriors['P_p1'] * 86400. * np.sqrt(1. - e**2)
    a_star = a_star / (2. * np.pi * sini) / 1.495978707e11

    Mp = planet_mass(a_star, posteriors['P_p1'])
    print('Mass: {0:.1f} +/- {1:.1f} Jupiter masses'.format(np.median(Mp), np.std(Mp)))

Let's put the results from both fits side by side:

+------------------------+------------------------------+------------------------------+
| Parameter              | Astrometry                   | Astrometry and RVs           |
+========================+==============================+==============================+
| Period (days)          | 578.4 +- 3.6                 | 575.9 +- 1.2                 |
+------------------------+------------------------------+------------------------------+
| Eccentricity           | 0.41 +- 0.08                 | 0.33 +- 0.03                 |
+------------------------+------------------------------+------------------------------+
| Inclination (degrees)  | 121.2 +- 2.8                 | 120.5 +- 2.3                 |
+------------------------+------------------------------+------------------------------+
| Mass (Jupiter masses)  | 10.8 +- 0.5                  | 10.8 +- 0.4                  |
+------------------------+------------------------------+------------------------------+

Both agree very well with each other, and note how much better the period and the eccentricity are constrained once we add the radial-velocities. They also agree with what other groups have found. Using the same data,
`Yahalomi et al. (2026) <https://arxiv.org/abs/2611.41873>`_ find a mass of :math:`10.93 \pm 0.54` Jupiter masses from the astrometry alone and of :math:`10.85 \pm 0.41` from a joint fit, whereas
`Kanodia et al. (2026) <https://arxiv.org/abs/2611.15537>`_, who have more radial-velocities, find :math:`10.70 \pm 0.32`.

Fitting everything: transits and astrometry of the same planet
----------------------------------------------------------------

We already know from the :ref:`jointfits` tutorial that transits and radial-velocities complement each other very well. So --- what if a planet with a *Gaia* orbit *also* transits its star? Long-period planets are very unlikely
to do so (for a planet like Gaia-4b, the chances are of order 0.2%), but *Gaia* looks at a *lot* of stars, so it might be just a matter of time. The whole idea of ``juliet`` is to be able to fit everything, so let's see how we would analyze such a system.

As we don't have one at hand, let's make one! Let us imagine that the orbit of Gaia-4b is seen edge-on, and that we caught two of its transits with *TESS*. We will simulate astrometry with the very same scans and errorbars of the real dataset
and, with the ``batman`` package, a lightcurve around those two transits. Note that we use ``juliet`` itself to simulate the astrometry. This is fine to learn how to do this kind of fit, but it doesn't test if the model
is right (for that, the tests of ``juliet`` simulate the astrometry with an independent code):

.. code-block:: python

    import batman
    np.random.seed(1)

    # Properties of our imaginary system:
    truth = {'plx': 13.5, 'pmra': -75., 'pmdec': 18., 'dra_Gaia': 0., 'ddec_Gaia': 0., 'sigma_w_Gaia': 0.,\
             'P_p1': 576., 't0_p1': 2458100., 'ecc_p1': 0.33, 'omega_p1': 300.,\
             'inc_p1': 89.97, 'Omega_p1': 170., 'alphastar_p1': 0.25}

    # Simulate the astrometry, using the times and scans of the real data:
    w_sim = astrometry.evaluate(parameter_values = truth) + np.random.normal(0., werr)
    astrometry_sim = juliet.astrometry_likelihood(t, w_sim, werr, angle, factor)

    # Simulate two transits, with a point every 10 minutes and errors of 500 ppm:
    transit = batman.TransitParams()
    transit.t0, transit.per, transit.inc = truth['t0_p1'], truth['P_p1'], truth['inc_p1']
    transit.ecc, transit.w = truth['ecc_p1'], truth['omega_p1']
    transit.rp, transit.a = 0.16, 420.
    transit.limb_dark, transit.u = 'quadratic', [0.4, 0.2]

    window = np.arange(-0.75, 0.75, 10./60./24.)
    times = np.concatenate([2458100. + window, 2458676. + window])
    flux = batman.TransitModel(transit, times).light_curve(transit)
    flux = flux + np.random.normal(0., 500e-6, len(times))

    times, fluxes, fluxes_error = {'TESS': times}, {'TESS': flux}, {'TESS': np.ones(len(times))*500e-6}

Now to the priors. The period, time-of-transit center, eccentricity and argument of periastron are, once again, common to both datasets. The interesting one is the inclination. In a transit fit, we don't fit for it directly: it
is defined by the impact parameter ``b_p1`` and the stellar density ``rho`` (or ``a_p1``), along with the eccentricity and the argument of periastron. The planet has only one orbit so, if it transits, ``juliet`` uses *that* inclination for the astrometry as well.
In practice, this simply means that **for a transiting planet, we define a prior for the impact parameter and not for** ``inc_p1`` **or** ``cosi_p1``.

The other interesting one is ``Omega_p1``. Remember the second orbit that looks exactly the same on the sky, with 180 degrees added to both ``omega_p1`` and ``Omega_p1``? In that one the planet is *behind* the star when
it should be transiting it. So transits, just like radial-velocities, tell us which one of the two is right, and we can let ``Omega_p1`` go all the way from 0 to 360 degrees. All the rest is just joining the priors, as always:

.. code-block:: python

    # Name of the parameters to be fit:
    params = ['plx', 'pmra', 'pmdec', 'dra_Gaia', 'ddec_Gaia', 'sigma_w_Gaia',\
              'P_p1', 't0_p1', 'secosomega_p1', 'sesinomega_p1',\
              'Omega_p1', 'alphastar_p1',\
              'p_p1', 'b_p1', 'rho', 'q1_TESS', 'q2_TESS',\
              'mdilution_TESS', 'mflux_TESS', 'sigma_w_TESS']

    # Distributions:
    dists = ['uniform', 'uniform', 'uniform', 'uniform', 'uniform', 'loguniform',\
             'normal', 'normal', 'uniform', 'uniform',\
             'uniform', 'loguniform',\
             'uniform', 'uniform', 'loguniform', 'uniform', 'uniform',\
             'fixed', 'normal', 'loguniform']

    # Hyperparameters
    hyperps = [[10.,20.], [-85.,-65.], [5.,30.], [-5.,5.], [-5.,5.], [1e-3,1.],\
               [576.,0.1], [2458100.,0.1], [-1.,1.], [-1.,1.],\
               [0.,360.], [0.01,10.],\
               [0.,1.], [0.,1.], [100.,10000.], [0.,1.], [0.,1.],\
               1., [0.,0.1], [0.1,1000.]]

    # Populate the priors dictionary:
    priors = {}

    for param, dist, hyperp in zip(params, dists, hyperps):
        priors[param] = {}
        priors[param]['distribution'], priors[param]['hyperparameters'] = dist, hyperp

    # Load both datasets, and fit them:
    dataset = juliet.load(priors = priors, t_lc = times, y_lc = fluxes, yerr_lc = fluxes_error,\
                          extra_loglikelihood = astrometry_sim, out_folder = 'gaia4_transits')
    results3 = dataset.fit(sampler = 'dynesty', walks = 100, ecclim = 0.9)

Note the two extra flags we passed to the fit. ``ecclim = 0.9`` tells ``juliet`` to not consider eccentricities larger than 0.9. The wide priors we are using allow the eccentricity to go all the way to 1, and ``batman`` cannot
compute some of the orbits with eccentricities above 0.97 or so (``juliet`` rejects those). The other one, ``walks = 100``, is the trick we introduced above to make ``dynesty`` take more steps before each new sample. This makes the fit slower (it took about 25 minutes
on a laptop), but it is worth it here: when we tried without it, two fits to this very same dataset gave eccentricities of 0.29 and 0.33, i.e., about 1-sigma away from each other. With it, fits with different seeds agree much better, and
they also agree with an MCMC we ran as a check.

.. note::
   The log-evidence is a different story: even with ``walks = 100``, it changed by more than 10 units from one of these fits to the next, although its reported error is only 0.7. If you want to compare models for a system like this one, repeat each
   fit a few times to find out how much you can trust the evidences (see :ref:`evidence_errors`).

Let us plot both the transits and the orbit on the sky:

.. code-block:: python

    posteriors = results3.posteriors['posterior_samples']
    P, t0 = np.median(posteriors['P_p1']), np.median(posteriors['t0_p1'])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize = (12,5))

    # Transits, phase-folded, with the model on top:
    hours = juliet.utils.get_phases(times['TESS'], P, t0) * P * 24.
    model = results3.lc.evaluate('TESS')
    ax1.errorbar(hours, fluxes['TESS'], yerr = fluxes_error['TESS'], fmt = '.', alpha = 0.3)
    idx = np.argsort(hours)
    ax1.plot(hours[idx], model[idx], color = 'black', zorder = 10)
    ax1.set_xlabel('Hours from mid-transit')
    ax1.set_ylabel('Relative flux')

    # Orbit of the star on the sky:
    orbit_times = np.linspace(t0, t0 + P, 300)
    orbits, _ = results3.astrometry.orbit(orbit_times, nsamples = 50, return_samples = True)
    east, north = results3.astrometry.orbit(orbit_times)
    for orbit in orbits:
        ax2.plot(orbit[0], orbit[1], color = 'grey', lw = 1, alpha = 0.2)
    ax2.plot(east, north, color = 'black', lw = 2)
    ax2.plot(0, 0, '+', color = 'black', ms = 12)
    ax2.axis('equal')
    ax2.invert_xaxis()
    ax2.set_xlabel('Towards the east (mas)')
    ax2.set_ylabel('Towards the north (mas)')

.. figure:: gaia4_transits.png
   :alt: Transits and orbit on the sky of the simulated system.

Interesting. The orbit on the sky is now just a line, as we are seeing it edge-on --- and a single planet explains both datasets. So what do we gain from fitting them together? First of all, the mass of the planet *without a single
radial-velocity*. We can use the very same function as above:

.. code-block:: python

    Mp = planet_mass(posteriors['alphastar_p1'] / posteriors['plx'], posteriors['P_p1'])
    print('Mass: {0:.1f} +/- {1:.1f} Jupiter masses'.format(np.median(Mp), np.std(Mp)))

    # Eccentricity and stellar density:
    e = posteriors['secosomega_p1']**2 + posteriors['sesinomega_p1']**2
    print('Eccentricity: {0:.2f} +/- {1:.2f}'.format(np.median(e), np.std(e)))
    print('Stellar density: {0:.0f} +/- {1:.0f} kg/m3'.format(np.median(posteriors['rho']), np.std(posteriors['rho'])))

We get a mass of :math:`10.8 \pm 0.4` Jupiter masses (the one we simulated has 10.8). Astrometry gives us something else, too: the transits alone constrain the eccentricity very poorly, but the shape of the orbit on the sky tells us it is
:math:`0.31 \pm 0.03` (we simulated 0.33). As the duration of a transit depends on both the eccentricity and the density of the star, knowing the former allows us to measure the latter: we obtain
:math:`4040 \pm 550` kg/m3, consistent with the 4220 kg/m3 of our imaginary star. The transits, in turn, tell us the inclination to better than a hundredth of a degree (compare that to the 2.8 degrees we got from the astrometry of the real
Gaia-4b!).

And if you also have radial-velocities of your star, you now know what to do: give them to ``juliet.load`` as we did in the previous section, and use ``K_p1`` instead of ``alphastar_p1``. A single orbit for transits, radial-velocities and
astrometry!

A few details to have in mind
------------------------------

Before you go and fit your favorite star, here are some details that can be handy:

- **Several planets.** Just as in the other tutorials, to add another planet simply add its parameters (``P_p2``, ``Omega_p2``, etc.). Not all the planets have to be in all the datasets: only the ones with an ``Omega_p1``, ``Omega_p2``, etc., are included in
  the astrometric model. So a fit with an inner planet that transits and an outer one that is only seen by *Gaia* is possible too.
- **Companions that are not planets.** If the companion is another star, its light also matters: *Gaia* sees the center of light of the pair, which usually moves less than the brightest star does. In this case, define priors for both ``K_p1`` and ``alphastar_p1``, and ``juliet`` will fit
  them as independent parameters.
- **The light of the planet.** The mass we computed above assumes that the planet is dark. As *Gaia* sees the center of light, if the planet is not completely dark the orbit we measure is smaller than the one of the star, by a factor of about
  :math:`1 - \epsilon/q`, where :math:`\epsilon` is the flux of the planet divided by the one of the star (in the *Gaia* band) and :math:`q = M_p/M_*` (see `Winn 2022 <https://ui.adsabs.harvard.edu/abs/2022AJ....164..196W>`_). The mass is then
  underestimated by a fraction of about :math:`\epsilon/q`. For most planets this is negligible: for Gaia-4b (:math:`q = 0.016`) a flux ratio of :math:`10^{-4}` would change the mass by 0.6%, much less than its error. But it can matter for young and massive planets (and
  brown dwarfs), which are brighter, especially around small stars. If you have radial-velocities, you can check this with priors for both ``K_p1`` and ``alphastar_p1``, as in the previous point: the mass from ``K_p1`` doesn't depend on the light of the planet.
- **The light of other stars.** If there is another star so close to yours that *Gaia* doesn't separate them, and it gives a fraction :math:`f` of the total light, the orbit we measure is smaller by a factor of about :math:`1 - f`, and so is the mass. ``juliet`` doesn't correct for this.
- **Companions with very long periods.** If the period of a companion is much longer than the data, we only see a small piece of its orbit: the proper motion of the star seems to change with time. In this case, you can add an *acceleration* to the model with the parameters ``accelra`` and ``acceldec`` (in mas/year\ :sup:`2`), either alone or along with the orbits of other planets --- just as we did with the slopes in the :ref:`rvfits` tutorial. The very same parameters are useful for a few nearby, fast-moving stars, whose proper motion changes simply because their distance and our perspective do.
- **Transit-timing variations.** If a planet has both transits and an orbit on the sky, these have to be parametrized as perturbations (``dt_p1_instrument_n``; see the :ref:`ttvs` tutorial).
- **The individual detectors.** Up to nine CCDs measure the position of the star in each crossing. By default, ``juliet.get_all_Gaia_data`` returns their weighted mean, but you can get the individual measurements with ``get_ccds = True``. For Gaia-4 we tried both and the results are the same, but
  with the latter there are nine times more datapoints to fit. The mean has another advantage: if all the CCDs have an error in common in a given crossing, the jitter term takes care of it. With the individual measurements this is not the case, as ``juliet`` assumes they are
  independent, and your errorbars could end up being too small. So we recommend to use the mean. If you do need the individual measurements, you can include that common error with a GP: fix ``GP_rho_Gaia`` to 0.01 days, which is longer than a crossing (about 40 seconds) and
  shorter than the time between two of them (107 minutes or more), and ``GP_sigma_Gaia`` is then the size of the common error.
- **Which star did I download?** The function prints the *Gaia* DR4 source it found for the name you gave it. If it is not your star, you can pass its DR4 ``source_id`` instead of its name (or its DR3 one, as ``'Gaia DR3 1457486023639239296'``). With ``get_all = True`` it also returns the information
  on the star in the *Gaia* catalogue, which is useful for defining your priors.
- **Reading your results again.** The astrometry is not saved in the ``out_folder``. To read the results of a previous fit, create the ``astrometry_likelihood`` object as we did above and give it to ``juliet.load`` in ``extra_loglikelihood`` along with that ``out_folder``.

Finally, if you use these data in your research, note that *Gaia* asks for an acknowledgement and some citations --- you can find them `here <https://gea.esac.esa.int/archive/documentation/GDR4/Miscellaneous/sec_credit_and_citation_instructions/>`_.
