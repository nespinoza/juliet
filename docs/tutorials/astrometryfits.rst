.. _astrometryfits:

Fitting astrometry
===================

In the :ref:`rvfits` tutorial we dealt with how planets make their stars move towards and away from us. But they also make them
move *on the sky*, and that motion tells us something the radial-velocities don't: the inclination of the orbit and, with it, the mass of
the planet and not only its minimum mass --- even if the planet doesn't transit! The problem is that the motion is tiny. If we looked at the Sun
from 10 parsecs away, the orbit that Jupiter makes it follow would have a radius of 0.5 milliarcseconds (mas): that's how big a coin looks
from 8000 km away.

The *Gaia* mission can measure motions like that one and, since its fourth data release (DR4, December of 2026), all of its individual
measurements are public. From version 2.3.0, ``juliet`` can fit them, either alone or together with transits and radial-velocities.

What does Gaia measure?
------------------------

As *Gaia* scans the sky, the same star crosses its detectors many times over the years. Each time, *Gaia* measures the position of the star very well,
but only *along the direction of the scan*. That one-dimensional position is called the abscissa. As the direction of the scan
changes from one time to another, all the abscissas together tell us how the star moves on the sky.

As in the previous tutorials, the model of these data in ``juliet`` is of the form :math:`\mathcal{M}(t) + \epsilon(t)`, where
:math:`\epsilon(t)` is white-gaussian noise, with a jitter term added in quadrature to the errors of the data. The deterministic part is

:math:`\mathcal{M}(t) = \left[\Delta\alpha_* + \mu_{\alpha_*}(t-t_\mathrm{ref}) + E(t)\right]\sin\theta + \left[\Delta\delta + \mu_{\delta}(t-t_\mathrm{ref}) + N(t)\right]\cos\theta + \varpi f_\varpi`.

Here, :math:`\Delta\alpha_*` and :math:`\Delta\delta` are the offsets of the star in right ascension and declination, with respect to a fixed
point of the sky, at the reference epoch :math:`t_\mathrm{ref}` (which for *Gaia* DR4 is J2017.5), :math:`\mu_{\alpha_*}` and :math:`\mu_{\delta}` are its proper motion,
and :math:`\varpi` is its parallax. The planet is in :math:`E(t)` and :math:`N(t)`: the position of the star in its orbit around the center of mass
of the system, towards the east and towards the north (if there is more than one planet, their orbits are added). Finally, :math:`\theta` is the angle of the scan and :math:`f_\varpi` is
the parallax factor, which tells how much the parallax moves the star along the scan. Both are known for each measurement, so they are part of the data.

A fit to astrometry alone
--------------------------

Here we will analyze Gaia-4, a star whose planet was found thanks to the astrometry of *Gaia*, and then confirmed with radial-velocities by
`Stefansson et al. (2025) <https://arxiv.org/abs/2410.05654>`_. We have uploaded its *Gaia* DR4 data (credit: ESA/Gaia/DPAC) in a ``juliet``-friendly format
[`here <https://github.com/nespinoza/juliet/blob/master/docs/tutorials/gaia4_astrometry.dat>`_]; at the end of this tutorial we show how to
get the ones of your favorite star. The columns are the time (in BJD), the abscissa and its error (in mas), the angle of the scan (in degrees) and the parallax factor.
To fit them, we first create an ``astrometry_likelihood`` object with these data:

.. code-block:: python

    import juliet
    import numpy as np

    # Load the data, and create the likelihood of the astrometry:
    t, w, werr, angle, factor = np.loadtxt('gaia4_astrometry.dat', unpack = True)
    astrometry = juliet.astrometry_likelihood(t, w, werr, angle, factor)

Let's first pretend we don't know about the planet. Without it, a star has five parameters: the parallax (``plx``, in mas), the proper motion in right ascension
and declination (``pmra`` and ``pmdec``, in mas per year) and the offsets at the reference epoch (``dra_Gaia`` and ``ddec_Gaia``, in mas). We add to them a jitter term
(``sigma_w_Gaia``, also in mas). Let us use wide priors for all of them, around the values in the *Gaia* catalogue. The object we just created goes in the ``extra_loglikelihood``
argument of ``juliet.load``, and as we have neither lightcurves nor radial-velocities, that's all we need:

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
   The parallax and proper motion of the *Gaia* catalogue come from these same data. So don't use the errors in the catalogue to define tight priors: that would be
   using the data twice.

And now, let us add a planet. Its period, time-of-transit center and eccentricity have the same names as in all the other tutorials. For its orbit on the sky, we need three
more parameters:

- The inclination, either as ``inc_p1`` (in degrees) or as its cosine, ``cosi_p1``. Here we use the latter, with a uniform prior from -1 to 1:
  that means that all the orientations of the orbit are equally probable. A negative cosine is an inclination above 90 degrees, with which the star moves clockwise on the sky.
- The position angle of the ascending node, ``node_p1`` (:math:`\Omega`, in degrees, from north through east): the direction in which the star is when it crosses the plane of the sky moving away from us.
- The semi-major axis of the orbit of the star, ``alphastar_p1`` (:math:`\alpha_*`, in mas). This is what is usually called the astrometric signature of the planet.

Two of the priors need some care. The one of ``t0_p1`` should be about one period wide, as we saw in the :ref:`rvfits` tutorial
(if a planet doesn't transit, ``t0_p1`` is the time at which it would if we saw its orbit edge-on). And ``node_p1`` should have a range of 180 degrees and not
of 360. The reason is that astrometry doesn't tell us if the star is moving towards us or away from us, so for every orbit there is another one that looks exactly the same on the sky: the one
with 180 degrees more in both ``omega_p1`` and ``node_p1`` (and with ``t0_p1`` at the opposite side of the orbit). Any range of 180 degrees will do, as long as the
solution is not at one of its edges. Here we use the one from 90 to 270:

.. code-block:: python

    # Add a planet to the priors:
    params = params + ['P_p1', 't0_p1', 'secosomega_p1', 'sesinomega_p1',\
                       'cosi_p1', 'node_p1', 'alphastar_p1']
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

To see how we did, let's plot the residuals of both fits. The model comes from ``results.astrometry.evaluate()``, which works like the ``results.lc.evaluate()`` and
``results.rv.evaluate()`` functions of the previous tutorials, and gives the model at the times (and scans) of the data:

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

Woah! The log-evidence of the model with a planet is larger by :math:`\Delta \ln Z = 96.8`. Note also what happens with the jitter: it is
0.122 mas without the planet --- more than four times the typical error of these data --- and only 0.019 mas with it.

.. note::
   We used a prior from 400 to 800 days here because we knew that the period had to be around 570 days. If you don't know the period of your planet, use a ``loguniform`` prior that covers all the possible ones, and
   make the prior of ``t0_p1`` as wide as the longest of them. We tried it with these data, for periods from 10 to 3000 days. Four out of four fits with ``MultiNest`` found this same planet, in a few minutes each. With
   ``dynesty``, one out of four got stuck before finding it; with ``dataset.fit(sampler = 'dynesty', walks = 100)``, which makes it take more steps for each new sample (and three times longer), four out of four
   found it. In any case, repeat this kind of fit with different seeds, and compare the results.

So how does the star move? The function ``results.astrometry.orbit`` gives the position of the star in its orbit at any time, towards the
east and towards the north. Let's use it to plot the orbit, along with some samples from the posterior. We can also put the data in the plot, but remember that each of them only tells us where
the star was *along the scan*: that's why their errorbars go in that direction:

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

That's a star moving because of its planet!

The mass of the planet
-----------------------

The size of the orbit gives us the mass of the planet. The semi-major axis in mas divided by the parallax is the one in au, :math:`a_* = \alpha_*/\varpi`, and from Kepler's
third law, :math:`M_p = a_* \left[(M_* + M_p)/P\right]^{2/3}`, with masses in solar masses and the period in years. The mass of the planet is on both sides, but we just have to repeat the calculation a few
times until it doesn't change. We need the mass of the star, which is :math:`0.644 \pm 0.02` solar masses (`Stefansson et al. 2025 <https://arxiv.org/abs/2410.05654>`_):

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

We get :math:`10.8 \pm 0.5` Jupiter masses, from the data of *Gaia* alone.

A joint fit with radial-velocities
-----------------------------------

The radial-velocities and the astrometry of a star are two views of the same orbit. They share the period, the time-of-transit center, the eccentricity and the argument of periastron, but also the size of the orbit:
if we know the semi-amplitude :math:`K` of the radial-velocities, the inclination and the parallax, then we know :math:`\alpha_*` as well, without having to know the mass of the star:

:math:`\alpha_* = \varpi \frac{K P \sqrt{1-e^2}}{2\pi \sin i}` (with the fraction in au).

So, for a joint fit, just give a prior for ``K_p1`` (in m/s) and not for ``alphastar_p1``: ``juliet`` will compute one from the other. The radial-velocities also tell us when the star is moving
towards us, so now there is only one solution for ``node_p1``, and we can let it go from 0 to 360 degrees.

This fit has 19 (!) free parameters, and with that many it's easy for a sampler to miss the right solution. So let's help it with what we just learned: the astrometry alone gives a period of
578 days, with an error of 4, so instead of a prior from 400 to 800 days we can use one from 540 to 620. It is still a wide one: its edges are about 10 times that error away from the solution. This matters, because the same astrometry
is also in this fit: a wide prior only tells the sampler where to look, while a tight one around our first result would be using the data twice.

Let us then use the 23 radial-velocities that `Stefansson et al. (2025) <https://arxiv.org/abs/2410.05654>`_ obtained with the HPF, NEID and FIES spectrographs, which you can
download [`here <https://github.com/nespinoza/juliet/blob/master/docs/tutorials/gaia4_rvs.dat>`_]:

.. code-block:: python

    # Name of the parameters to be fit:
    params = ['plx', 'pmra', 'pmdec', 'dra_Gaia', 'ddec_Gaia', 'sigma_w_Gaia',\
              'P_p1', 't0_p1', 'secosomega_p1', 'sesinomega_p1',\
              'cosi_p1', 'node_p1', 'K_p1',\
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
   We used ``dynesty`` here because this many parameters are hard for ``MultiNest``. With ``dynesty`` this fit took 3 minutes on a laptop, and 1.6 million evaluations of the model. With ``MultiNest``, we stopped it
   after twice as many: it hadn't finished yet, and its files were already taking 600 MB. Just don't compare the log-evidence of this fit with one from another sampler (see :ref:`evidence_errors`).

The radial-velocities are in ``results2.rv`` as always, so we can plot them just as in the :ref:`rvfits` tutorial:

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

How do we know that the sampler didn't miss the right solution? A good way is to look at the jitters, because they tell us what the model doesn't explain. The one of *Gaia* should be about
the same as in the fit to the astrometry alone, and it is: 0.019 mas in that one, and 0.020 mas in this one. We also repeated this fit 20 times with different seeds, and all of them found the same solution. With the prior from 400 to 800 days, on the other hand,
3 out of 14 fits ended in another one, with a period of 515 or 733 days. Their jitters gave them away: the one of *Gaia* was about 0.1 mas, i.e., five times larger. If you see
something like that in your fits, help the sampler with better priors, and repeat them with other seeds.

And the mass? Now the size of the orbit comes from the radial-velocities and the inclination:

.. code-block:: python

    # Semi-major axis of the orbit of the star, in au:
    e = posteriors['secosomega_p1']**2 + posteriors['sesinomega_p1']**2
    sini = np.sqrt(1. - posteriors['cosi_p1']**2)
    a_star = posteriors['K_p1'] * posteriors['P_p1'] * 86400. * np.sqrt(1. - e**2)
    a_star = a_star / (2. * np.pi * sini) / 1.495978707e11

    Mp = planet_mass(a_star, posteriors['P_p1'])
    print('Mass: {0:.1f} +/- {1:.1f} Jupiter masses'.format(np.median(Mp), np.std(Mp)))

This is what we get from the two fits:

+------------------------+------------------------------+------------------------------+
| Parameter              | Astrometry                   | Astrometry and RVs           |
+========================+==============================+==============================+
| Period (days)          | 578.4 +- 3.6                 | 575.9 +- 1.3                 |
+------------------------+------------------------------+------------------------------+
| Eccentricity           | 0.41 +- 0.08                 | 0.33 +- 0.03                 |
+------------------------+------------------------------+------------------------------+
| Inclination (degrees)  | 121.2 +- 2.8                 | 120.6 +- 2.2                 |
+------------------------+------------------------------+------------------------------+
| Mass (Jupiter masses)  | 10.8 +- 0.5                  | 10.8 +- 0.4                  |
+------------------------+------------------------------+------------------------------+

Both agree, and the joint fit does better, especially for the period and the eccentricity. They also agree with what other groups have found. With these same data, `Yahalomi et al. (2026) <https://arxiv.org/abs/2611.41873>`_
get :math:`10.93 \pm 0.54` Jupiter masses from the astrometry alone, and :math:`10.85 \pm 0.41` from the joint fit. And with more radial-velocities, `Kanodia et al. (2026) <https://arxiv.org/abs/2611.15537>`_ get :math:`10.70 \pm 0.32`.

What is not in the model
-------------------------

There are some things that ``juliet`` doesn't do (yet!) with astrometry:

- A planet with an orbit on the sky can't have an impact parameter as well, i.e., ``juliet`` can't fit the transits and the astrometry of the *same* planet. A transiting
  planet and *another* one seen by astrometry are fine.
- The model has no accelerations, neither those due to a companion with a very long period nor the apparent ones of a few nearby, fast-moving stars.
- The errors of different measurements are assumed to be independent.
- The astrometry is not saved in the ``out_folder``. To read the results of a fit again, create the object with the data as we did above, and give it to ``juliet.load`` in ``extra_loglikelihood``.

If the companion is not a planet but another star, its light matters too: *Gaia* sees the center of light of the pair, which usually moves less than the star. In that case, give priors for both ``K_p1`` and
``alphastar_p1``. ``juliet`` then fits them as independent parameters.

Getting the data of your star
------------------------------

The measurements of *Gaia* DR4 can be downloaded with `astroquery <https://astroquery.readthedocs.io/en/latest/gaia/gaia.html>`_ (``pip install astroquery``). All we need is the number of the star in DR4, its ``source_id``. (It may not
be the one that it had in DR3.) *Gaia* has nine columns of detectors that measure the position of a star each time it crosses them, so to have one measurement for each of those times, we take their weighted mean.
This is how we made the file with the data of Gaia-4:

.. code-block:: python

    import numpy as np
    from astroquery.gaia import Gaia

    # Download the measurements (change the number by the DR4 source_id of your star):
    data = Gaia.load_data(ids = [1457486023639239296], data_release = 'Gaia DR4',\
                          retrieval_type = 'EPOCH_ASTROMETRY',\
                          data_structure = 'DATAMODEL_STANDARD')
    crossings = list(data.values())[0][0].to_table()

    rows = []
    for crossing in crossings:

        # Position along the scan measured by each detector (only the ones that Gaia used):
        w = np.ma.filled(crossing['centroid_pos_al'].astype(float), np.nan)
        good = np.ma.filled(crossing['used_by_agis_al'], False).astype(bool) & np.isfinite(w)
        if not np.any(good):
            continue
        weights = 1. / crossing['centroid_pos_error_al'][good].astype(float)**2

        # Times are in nanoseconds since 2010, at the spacecraft. Pass them to BJD:
        nanoseconds = crossing['obs_time_tcb'][good].astype(float)
        nanoseconds = nanoseconds + float(crossing['obs_time_bary_corr'])
        t = 2455197.5 + nanoseconds / 1e9 / 86400.

        # Take care of angles that go from 180 to -180:
        angle = np.unwrap(crossing['scan_pos_angle'][good].astype(float), period = 360.)

        # Weighted means of the time, the position (with its error) and the angle:
        rows.append([np.average(t, weights = weights), np.average(w[good], weights = weights),\
                     1. / np.sqrt(np.sum(weights)), np.average(angle, weights = weights),\
                     float(crossing['parallax_factor_al'])])

    rows = np.array(rows)
    np.savetxt('my_star.dat', rows[np.argsort(rows[:,0])], fmt = '%.6f')

.. note::
   Some of the columns are 32-bit numbers, which don't have enough digits for a BJD: with them, times are rounded to a quarter of a day. That's why the code above converts all of them with ``float``.

You could also fit all the individual detectors. For Gaia-4 we did, and the results are the same, but there are nine times more data to fit. The mean has another advantage: if the detectors have an error in common
in one crossing, the jitter takes it into account.

If you use these data in your research, *Gaia* asks for an acknowledgement and some citations: they are `here <https://gea.esac.esa.int/archive/documentation/GDR4/Miscellaneous/sec_credit_and_citation_instructions/>`_.
