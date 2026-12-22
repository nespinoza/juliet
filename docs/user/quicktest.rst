.. _quicktest:

Getting started
===================

Two ways of using juliet
-------------------------

In the spirit of accomodating the code for everyone to use, ``juliet`` can be used in two different ways: as 
an **imported library** and also in **command line mode**. Both give rise to the same results because the command 
line mode simply calls the ``juliet`` libraries in a python script.

To use ``juliet`` as an **imported library**, inside any python script you can simply do:

.. code-block:: python

    import juliet
    dataset = juliet.load(priors = priors, t_lc=times, y_lc=flux, yerr_lc=flux_error)
    results = dataset.fit()

In this example, ``juliet`` will perform a fit on a lightcurve dataset defined by a dictionary of times ``times``, 
relative fluxes ``flux`` and error on those fluxes ``flux_error`` given some prior information ``priors`` which, 
as we will see below, is also defined through a dictionary. 


In **command line mode**, ``juliet`` can be used through a simple call in any terminal. To do this, after 
installing juliet, you can from anywhere in your system simply do:

.. code-block:: bash

    juliet -flag1 -flag2 --flag3

In this example, ``juliet`` is performing a fit using different inputs defined by ``-flag1``, ``-flag2`` and ``--flag3``. 
There are several flags that can be used to accomodate your ``juliet`` runs through command-line which we'll explore 
in the tutorials. There is a third way of using ``juliet``, which is by calling the ``juliet.py`` code and applying 
these same flags (as it is currently explained in `project's wiki page <https://github.com/nespinoza/juliet/wiki>`_). 
However, no further updates will be done for that method, and the ones defined above should be the preferred ones to 
use.

A first fit to data with juliet
-----------------------------------------------

To showcase how ``juliet`` works, let us first perform an extremely simple fit to data using ``juliet`` as an *imported library*. 
We will fit the TESS data of TOI-141 b, which was shown to host a 1-day transiting exoplanet by 
`Espinoza et al. (2019) <https://arxiv.org/abs/1903.07694>`_. Let us first load the data corresponding to this 
object, which is hosted in MAST. For TESS data, ``juliet`` has already built-in functions to load the data arrays 
directly given a web link to the data --- let's load it and plot the data to see how it looks:

.. code-block:: python

    import juliet
    import numpy as np 
    # First, get times, normalized-fluxes and errors for TOI-141 from MAST:
    t,f,ferr  = juliet.get_TESS_data('https://archive.stsci.edu/hlsps/tess-data-alerts/'+\
                                     'hlsp_tess-data-alerts_tess_phot_00403224672-'+\
                                     's01_tess_v1_lc.fits')

    # Plot the data!
    import matplotlib.pyplot as plt
    plt.errorbar(t,f,yerr=ferr,fmt='.')

    plt.xlim([np.min(t),np.max(t)])
    plt.ylim([0.999,1.001])
    plt.xlabel('Time (BJD - 2457000)')
    plt.ylabel('Relative flux')

.. figure:: toi-141_data.png
   :alt: TESS data for TOI-141 taken from MAST.
    
This will save arrays of times, fluxes (``PDCSAP_FLUX`` fluxes, in particular) and errors on the ``t``, ``f`` and ``ferr`` arrays. Now, 
in order to load this dataset into a format that ``juliet`` likes, we need to put these into dictionaries. This, as we will 
see, will make it extremely easy to add data from more instruments, as these will be simply stored in different 
keys of the same dictionary. For now, let us just use this TESS data; we put them in dictionaries that ``juliet`` likes as 
follows:

.. code-block:: python

    # Create dictionaries:
    times, fluxes, fluxes_error = {},{},{}
    # Save data into those dictionaries:
    times['TESS'], fluxes['TESS'], fluxes_error['TESS'] = t,f,ferr
    # If you had data from other instruments you would simply do, e.g.,
    # times['K2'], fluxes['K2'], fluxes_error['K2'] = t_k2,f_k2,ferr_k2

The final step to fit the data with ``juliet`` is to define the priors for the different parameters that we
are going to fit. This can be done in two ways. The longest (but more jupyter-notebook-friendly?) is to
create a dictionary that, on each key, has the names of the parameter to be fitted. Each of those elements 
will be dictionaries themselves, containing the ``distribution`` of the parameter and their corresponding 
``hyperparameters`` (for details on what distributions ``juliet`` can handle, what are the hyperparameters and 
what each parameter name mean, see the next section of this document: :ref:`priorsnparameters`). 

Let us give normal priors for the period ``P_p1``, time-of-transit center ``t0_p1``, mean out-of-transit
flux ``mflux_TESS``, uniform distributions for the parameters ``r1_p1`` and ``r2_p1`` of the 
`Espinoza (2018) <https://ui.adsabs.harvard.edu/abs/2018RNAAS...2d.209E/abstract>`_ parametrization
for the impact parameter and planet-to-star radius ratio, same for the ``q1_p1`` and ``q2_p1`` 
`Kipping (2013) <https://ui.adsabs.harvard.edu/abs/2013MNRAS.435.2152K/abstract>`_
limb-darkening parametrization (``juliet`` assumes a quadratic limb-darkening by default --- other laws can 
be easily defined, as it will be shown in the tutorials), log-uniform distributions for the stellar density 
``rho`` (in kg/m3) and jitter term ``sigma_w_TESS`` (in parts-per-million, ppm), and leave the rest of the 
parameters (eccentricity ``ecc_p1``, argument of periastron (in degrees) ``omega_p1`` and dilution factor 
``mdilution_TESS``) fixed:

.. code-block:: python

    priors = {}

    # Name of the parameters to be fit:
    params = ['P_p1','t0_p1','r1_p1','r2_p1','q1_TESS','q2_TESS','ecc_p1','omega_p1',\
                  'rho', 'mdilution_TESS', 'mflux_TESS', 'sigma_w_TESS']

    # Distribution for each of the parameters:
    dists = ['normal','normal','uniform','uniform','uniform','uniform','fixed','fixed',\
                     'loguniform', 'fixed', 'normal', 'loguniform']

    # Hyperparameters of the distributions (mean and standard-deviation for normal 
    # distributions, lower and upper limits for uniform and loguniform distributions, and 
    # fixed values for fixed "distributions", which assume the parameter is fixed)
    hyperps = [[1.,0.1], [1325.55,0.1], [0.,1], [0.,1.], [0., 1.], [0., 1.], 0.0, 90.,\
                       [100., 10000.], 1.0, [0.,0.1], [0.1, 1000.]]

    # Populate the priors dictionary:
    for param, dist, hyperp in zip(params, dists, hyperps):
        priors[param] = {}
        priors[param]['distribution'], priors[param]['hyperparameters'] = dist, hyperp

With these definitions, to fit this dataset with ``juliet`` one would simply do:

.. code-block:: python

    # Load dataset into juliet, save results to a temporary folder called toi141_fit:
    dataset = juliet.load(priors=priors, t_lc = times, y_lc = fluxes, \
                          yerr_lc = fluxes_error, out_folder = 'toi141_fit')

    # Fit and absorb results into a juliet.fit object:
    results = dataset.fit(n_live_points = 300)

This code will run ``juliet`` and save the results both to the ``results`` object and to the ``toi141_fit`` 
folder.

The second way to define the priors for ``juliet`` (and perhaps the most simple) is to create a text file where
in the first column one defines the parameter name, in the second column the name of the ``distribution`` and
in the third column the ``hyperparameters``. The priors defined above would look like this in a text file:

.. code-block:: bash

    P_p1                 normal               1.0,0.1   
    t0_p1                normal               1325.55,0.1 
    r1_p1                uniform              0.0,1.0 
    r2_p1                uniform              0.0,1.0    
    q1_TESS              uniform              0.0,1.0 
    q2_TESS              uniform              0.0,1.0 
    ecc_p1               fixed                0.0 
    omega_p1             fixed                90.0
    rho                  loguniform           100.0,10000.0
    mdilution_TESS       fixed                1.0
    mflux_TESS           normal               0.0,0.1
    sigma_w_TESS         loguniform           0.1,1000.0

To run the same fit as above, suppose this prior file is saved under ``toi141_fit/priors.dat``. Then, to load this
dataset into ``juliet`` and fit it, one would do:

.. code-block:: python

    # Load dataset into juliet, save results to a temporary folder called toi141_fit:
    dataset = juliet.load(priors='toi141_fit/priors.dat', t_lc = times, y_lc = fluxes, \
                          yerr_lc = fluxes_error, out_folder = 'toi141_fit')

    # Fit and absorb results into a juliet.fit object:
    results = dataset.fit(n_live_points = 300)

And that's it! Cool ``juliet`` fact is that, once you have defined an ``out_folder``, **all your data will be saved there --- 
not only the prior file and the results of the fit, but also the photometry or radial-velocity you fed into juliet will 
be saved**. This makes it easy to come back later to this dataset without having to download the data all over again, or 
re-run your fits. So, for example, suppose we have already ran the code above, closed our terminals, and wanted to come back 
at this dataset again with another ``python`` session and say, plot the data and best-fit model. (What is saved are the data, the
regressors and the priors. If you gave ``juliet.load`` other options, like ``ld_laws`` or the ones for supersampling, give them again
when loading the folder: otherwise, ``juliet`` uses their default values, and ``fit`` stops if the results were made with others.) To do this one can simply do:

.. code-block:: python

   import juliet
 
   # Load already saved dataset with juliet:
   dataset = juliet.load(input_folder = 'toi141_fit', out_folder = 'toi141_fit')

   # Load results (the data.fit call will recognize the juliet output files in 
   # the toi141_fit folder generated when we ran the code for the first time):
   results = dataset.fit()

   import matplotlib.pyplot as plt

   # Plot the data:
   plt.errorbar(dataset.times_lc['TESS'], dataset.data_lc['TESS'], \
                yerr = dataset.errors_lc['TESS'], fmt = '.', alpha = 0.1)

   # Plot the model:
   plt.plot(dataset.times_lc['TESS'], results.lc.evaluate('TESS')) 

   # Plot portion of the lightcurve, axes, etc.:
   plt.xlim([1326,1332])
   plt.ylim([0.999,1.001])
   plt.xlabel('Time (BJD - 2457000)')
   plt.ylabel('Relative flux')
   plt.show()

Which will give us a nice plot of the data and the ``juliet`` fit:

.. figure:: juliet_transit_fit.png
   :alt: Juliet fit of TOI-141b.

.. WARNING:: Use a new ``out_folder`` for each fit. If you change the data, the priors or the options of the model and use the same folder, ``fit`` stops with an error that lists what changed, and leaves the folder as it was: choose another folder, or delete the old one. Changing only the sampler's options (``n_live_points``, for example) is not an error: ``juliet`` reads the results it finds. If you don't give an ``out_folder``, results are saved in the current directory. ``juliet`` reads them back if you repeat the same fit there, and ignores them if you do another one.

.. versionchanged:: 2.2.11
   In ``juliet`` < 2.2.11, ``fit`` returned any results it found in the folder (or in the current directory, without an ``out_folder``), even if they were of other data or priors. Results saved by those versions don't say what data they were made with, so ``juliet`` still reads them and can't tell if only the data changed: the files in the folder (``lc.dat``, ``rvs.dat``, ``priors.dat``) are compared, but the results in the current directory only give a warning. If in doubt, fit again in a new folder.

.. WARNING:: When using MultiNest, keep ``out_folder`` short: up to 69 characters, not counting a slash at the end. MultiNest versions up to 3.10 allow 100 characters for the whole path of their files (`see this fun discussion <https://github.com/JohannesBuchner/PyMultiNest/issues/107>`_), and ``juliet`` and MultiNest add up to 31 to the folder (``/jomnest_post_equal_weights.dat``). With a longer path these versions fail, sometimes stopping Python itself; later versions accept longer paths. What counts is the path as you give it, so a path relative to the current directory can be much shorter than the full one.

.. versionchanged:: 2.2.11
   In ``juliet`` < 2.2.11, a path that was too long failed with an error about a missing file, or with no Python error at all. From 2.2.11, ``juliet`` warns before running MultiNest, and the error, if there is one, gives the reason.
