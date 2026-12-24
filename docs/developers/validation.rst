.. _developers_validation:

The reference fits
==================

The :ref:`automatic tests <developers_tests>` check ``juliet``'s models and likelihoods at fixed parameters. But what
we use in our papers are posteriors and evidences, so before a release we also run full fits of a set of datasets, and
check that:

* Fits of real systems agree with the published values.
* Fits of simulated data recover the values used to simulate them.
* Nothing changed from the previous version, except for what we changed on purpose.
* Different samplers agree with each other.

All fits of all datasets with one version of ``juliet`` are a *reference*. For example, ``ref-2.2.10`` and
``ref-2.2.11`` have those of versions 2.2.10 and 2.2.11. Their results are in the repository, in
`validation/references <https://github.com/nespinoza/juliet/tree/master/validation/references>`_, so you can look at
them and compare against them without fitting anything.

.. figure:: ../../validation/references/ref-2.2.11/S2/plots/lc_phase_p1_full.png
   :alt: Simulated phase curve with a transit and an eclipse, with the fitted model and its residuals.

   One of the plots of ``ref-2.2.11``: dataset ``S2``, a simulated transit, eclipse and phase curve, with the model
   fitted by ``juliet``.

The datasets
------------

.. list-table::
   :class: wrapped
   :header-rows: 1
   :widths: 18 52 30

   * - ID
     - Dataset
     - Compared with
   * - R1, R2
     - K2-140 and K2-32: joint fits of photometry and radial velocities
     - `Espinoza et al. (2019) <https://arxiv.org/abs/1812.08549>`_, the ``juliet`` paper
   * - R3
     - TOI-141: the transit fit in :ref:`quicktest`
     - Previous reference
   * - R4a to R4d
     - TOI-141: radial velocities, with one to three planets and a linear trend
     - Espinoza et al. (2020) for R4b (two planets); previous reference for the rest
   * - R5, R5b
     - TOI-141: joint fit of TESS and radial velocities
     - Espinoza et al. (2020)
   * - R6a to R6e
     - HATS-46: transit fits, with TESS alone and with ground-based photometry
     - Brahm et al. (2018)
   * - R7
     - HATS-46: a transit together with a GP
     - Brahm et al. (2018)
   * - R8a, R8b
     - TOI-141: radial velocities with global and per-instrument GPs
     - Previous reference
   * - R9a to R9c
     - A linear model (R9a) and transit timing variations (R9b, R9c)
     - Previous reference
   * - S1a, S1b
     - Simulated: two planets with transit timing variations, with the ``dt`` and ``T`` parametrizations
     - Input values
   * - S2, S3
     - Simulated: a transit and an eclipse, with a phase curve (S2) and with light-travel time (S3)
     - Input values
   * - S4
     - Simulated: a global GP over two instruments
     - Input values
   * - S5
     - Simulated: radial velocities with a quadratic trend and a linear model
     - Input values
   * - S6
     - Simulated: an asymmetric transit (``catwoman``)
     - Input values
   * - A1
     - Simulated: a problem whose posterior and evidence are known exactly
     - The exact solution

R3 to R9 are the fits in the tutorials. All datasets are fitted with ``dynesty``; some are also fitted with the other
samplers, and those have the sampler in their name, e.g., ``R3@multinest``. A1 is fitted with ``dynesty`` (static and
dynamic), ``MultiNest``, ``ultranest`` and ``emcee``.

Looking at the results
----------------------

Each fit has a folder, e.g., ``validation/references/ref-2.2.11/R5``, with:

* ``summary.json``: medians and 68% intervals of the parameters, the evidence, and the settings, seed, run time and
  versions of the packages.
* ``posteriors.dat`` and ``priors.dat``, as ``juliet`` writes them.
* ``samples.npz``: up to 1000 samples of the posterior.
* ``model.npz`` and ``replay.npz``: the model, and the likelihood of some of the samples.
* ``plots``: the corner plot, and the data with the model.

(The fits with other samplers only have the first three.) To check them all, and to compare two references, run this
from the root of the repository:

.. code-block:: bash

    pytest tests/scientific
    python validation/compare_references.py ref-2.2.10 ref-2.2.11

The first checks the fits against the literature (within 2 sigma) and against the input values of the simulations
(within 3 sigma), and that the ``juliet`` you have installed gives the same likelihoods as when the fits were made. The
second writes a report in ``validation/reports``, with how much each parameter and evidence moved, and overlays of both
posteriors.

.. note::

    Two fits of the same dataset are not identical unless they use the same seed (and versions of the packages),
    because samplers use random numbers. How different they can be was measured by repeating every fit three times. This matters most for posteriors with several peaks, as for the
    period of TOI-141 c: there, two runs can differ by much more than their error bars suggest.

Running them yourself
---------------------

You don't need a server to try this. With ``--quick``, fits use only 50 live points, so many of them take seconds. With the
repository installed as in :ref:`developers_tests`:

.. code-block:: bash

    python validation/run_reference.py --reference try --dataset A1 --dataset R3 --quick --scratch ~/juliet-scratch

Quick results go to ``~/juliet-scratch/quick-references/try``, with the same files as above, and are not meant for
science. To run the tests on them:

.. code-block:: bash

    JULIET_REFERENCES=~/juliet-scratch/quick-references pytest tests/scientific

Without ``--quick`` you get the full fit of a dataset. Note that those are written inside the repository, in
``validation/references``, so give them a name of your own. With ``--all`` and ``--repeats 3`` you get a full
reference: that's 114 fits, which need a server, several hours and about 5.5 GB of disk. You can stop it with
``Ctrl+C`` and run the same command again to continue. How to prepare the server is explained step by step in
`validation/README.md <https://github.com/nespinoza/juliet/blob/master/validation/README.md>`_.

.. _developers_add_dataset:

Adding a dataset
----------------

A new dataset is a good idea when it has something that none of the ones above do: a new capability, or a kind of data
on which ``juliet`` once failed. The best ones are fast to fit, and have something to be compared with: a published
result or, even better, known input values.

Never change a dataset that is already in a reference, or its settings: the new fits could no longer be compared with
the old ones. Add a new one instead.

Simulated data
^^^^^^^^^^^^^^

As an example, let's add ``S7``, the radial velocities of one planet on a circular orbit.

1. **Simulate it.** Write a function in ``validation/make_synthetic_data.py`` that returns the files, the input values
   and the model without noise. Don't use ``juliet`` to calculate the model: a test compares it with ``juliet``'s, and
   that only means something if they are independent. Fix the seed of the noise, so that everyone gets the same data:

   .. code-block:: python

       def rv_circular():
           """One planet on a circular orbit, seen by one spectrograph."""
           planet = {'P': 3.1, 't0': 2458461.2, 'K': 12.}
           mu, jitter = 5., 1.5
           t = 2458460.5 + 1.37 * np.arange(40)
           model = mu + keplerian_circular(t, **planet)
           errors = np.full(len(t), 2.)
           y = model + white(701, len(t), np.sqrt(errors**2 + jitter**2))
           truth = {'P_p1': planet['P'], 't0_p1': planet['t0'], 'K_p1': planet['K'], 'ecc_p1': 0., 'omega_p1': 90.,
                    'mu_SIM': mu, 'sigma_w_SIM': jitter}
           return {'rvs.dat': table(t, y, errors, 'SIM')}, truth, model

   Add it to ``DATASETS`` at the end of that file, with the name of its folder (``'rv-circular': rv_circular``), and
   run it:

   .. code-block:: bash

       python validation/make_synthetic_data.py rv-circular

   This writes the data and ``truth.json``, with the input values, to ``validation/data/synthetic/rv-circular``. Add a
   row for it to the table in ``validation/data/synthetic/README.md``.

2. **Say how to load it.** In ``validation/catalog.py``, write a function that returns the arguments of
   ``juliet.load``. (If the fit needs arguments too, return both, as ``s_light_travel`` does.) Here ``broad_priors``
   makes wide priors around the input values, but you can write your own:

   .. code-block:: python

       def s_rv_circular():
           name = 'rv-circular'
           return dict(priors=broad_priors(truth(name)), rvfilename=str(SYNTHETIC / name / 'rvs.dat'))

   Then add the dataset to ``DATASETS`` and its folder to ``SYNTHETIC_FOLDERS``, in the same file:

   .. code-block:: python

       # In DATASETS:
       'S7': ('Synthetic: RVs of one planet on a circular orbit', s_rv_circular),
       # In SYNTHETIC_FOLDERS:
       'S7': 'rv-circular',

3. **Say how to fit it.** Add ``'S7'`` **at the end** of ``DATASET_IDS`` in ``validation/settings.py``: the seed of
   each fit comes from its position in that list. It will be fitted with ``dynesty`` and 500 live points. If its
   posterior has several peaks, add it to ``MULTIMODAL`` too, which uses 2000.

4. **Test it.** Add ``'S7'`` to ``AGREEMENT`` in ``tests/scientific/test_datasets.py``, which compares ``juliet``'s
   model with yours. The other tests find the dataset by themselves. Then do a quick fit, and check it:

   .. code-block:: bash

       pytest tests/scientific
       python validation/run_reference.py --reference try --dataset S7 --quick --scratch ~/juliet-scratch
       JULIET_REFERENCES=~/juliet-scratch/quick-references pytest tests/scientific -k S7

5. **Open a pull request** with all of the above. You don't have to include the full fit: we'll run it on the server
   with the next reference.

Real data
^^^^^^^^^

The steps are the same, except that:

* The data go in a folder of their own in ``validation/data``, in text files, with a ``README.md`` that says where they
  come from and which paper to cite. Please only add data that are already public. Datasets are read from there and
  never downloaded, so that the fits don't depend on a server being up.
* The dataset goes in ``DATASETS`` but not in ``SYNTHETIC_FOLDERS`` or ``AGREEMENT``, as there are no input values.
* If there are published values, add them to ``tests/scientific/targets.py``, as ``(median, upper error, lower error)``
  and saying from which table of which paper, and then to ``LITERATURE`` in ``tests/scientific/test_tutorials.py``.
* Fit for ``p`` and ``b`` rather than ``r1`` and ``r2``.

When a fit disagrees
^^^^^^^^^^^^^^^^^^^^

If a fit doesn't agree with the published or input values, don't make the test more tolerant: find out why. It might be
a bug, and finding those is what this is for! For example, ``S1a`` and ``S1b`` are how we measured what a bug in the
transit timing variations of systems with several planets did to the fits (fixed in version 2.2.11). If the reason
turns out to be in the data (e.g., an unlucky draw of the noise) or in the published values, write it down in
``EXPLAINED``, in the same file as the test: from then on, the test gives a warning with that reason instead of
failing.
