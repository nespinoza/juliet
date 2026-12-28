.. _developers_tests:

Testing juliet
==============

This page is for anyone who wants to check that their ``juliet`` installation gives the right numbers, fix a bug, or
add a new capability. ``juliet`` is tested in two ways:

* **Automatic tests**, which run in minutes, don't need a full fit, and run on every pull request. This page explains
  how to run them and how to add new ones.
* **Reference fits**: full fits of real and simulated datasets, compared with the literature, with the values the
  simulations were made with, and with the fits of previous ``juliet`` versions. Those have
  :ref:`their own page <developers_validation>`.

Running the tests
-----------------

The tests are in the repository, not in the package that ``pip`` installs, so you need a copy of it:

.. code-block:: bash

    git clone https://github.com/nespinoza/juliet.git
    cd juliet
    pip install -e .
    pip install pytest catwoman
    pytest

The tests take about a minute. Tests of optional packages you don't have (e.g., ``catwoman``)
are skipped. There are two more sets of tests, which do small fits and only run if you ask
for them:

.. code-block:: bash

    pytest tests/sampler --run-sampler   # Small fits, with every sampler
    pytest --run-tutorials               # Also runs the tutorials (ten minutes)

What is tested
--------------

.. list-table::
   :class: wrapped
   :header-rows: 1
   :widths: 25 75

   * - Folder in ``tests/``
     - What it checks
   * - ``unit``
     - Single functions against ``scipy`` and closed forms. For example, every GP kernel against a likelihood
       calculated with the full covariance matrix.
   * - ``golden``
     - Models, likelihoods and the output of ``evaluate`` at fixed parameters, against stored numbers (the
       *baselines*). These catch any change in the results, however small.
   * - ``contract``
     - How ``juliet`` behaves: which options work together, the names and arguments of public functions, reading and
       writing files, and that the code in the tutorials runs.
   * - ``engine``
     - The orbits of ``juliet/engine`` against orbits calculated with 40 digits, for its two versions: the one in C and
       the one in NumPy. If you change ``_orbit.c``, run ``pip install -e .`` again to compile it. With
       ``--save-timing FILE``, they also save how long the engine takes.
   * - ``sampler``
     - That every sampler recovers known values, posteriors and evidences.
   * - ``scientific``
     - The :ref:`reference fits <developers_validation>`. These tests read stored results, so they are fast too.

When a test fails
-----------------

If you haven't changed the code, first check the versions of your packages: the baselines were made with the ones in
``tests/requirements-pinned.txt``. If it still fails with those,
`open an issue <https://github.com/nespinoza/juliet/issues>`_ with the output of ``pytest`` and of ``pip list``.

If you have changed the code:

* **A golden test fails.** Your change altered the results. Unless that is what you meant to do, the change is very
  likely wrong, and the stored number right.
* **A test reports** ``XPASS(strict)``. Bugs we know about have a test marked as an expected failure, and this one now
  passes. If you fixed the bug on purpose, delete the marker (and thank you!). If you didn't, find out why it changed.
* **The test of public signatures fails.** You changed the arguments of a public function. Adding a keyword at the end
  is safe; removing, renaming or reordering them breaks users' scripts. If it's on purpose, run
  ``python tests/contract/test_signatures.py`` to update the stored signatures.

Adding a test
-------------

**For a bug**, write a test that fails because of it, and then fix it. The test goes in ``tests/unit`` if it's about
one function, and in ``tests/contract`` if it's about how several parts work together. For example, this one checks
that ``bin_data`` uses every point of a bin:

.. code-block:: python

    import numpy as np
    import pytest

    from juliet import utils

    pytestmark = pytest.mark.unit


    def test_bin_data_uses_every_point():
        x, y = np.arange(12.), np.arange(12.)**2
        x_bin, y_bin, y_bin_error = utils.bin_data(x, y, 4, method = 'mean')
        np.testing.assert_allclose(y_bin, [np.mean(y[i:i + 4]) for i in range(0, 12, 4)])

If you found a bug but don't know how to fix it, the test is still very useful! Add it to
``tests/contract/test_known_bugs.py``, marked as an expected failure.

**For a new capability** (a new kernel, limb-darkening law, parametrization, etc.):

1. Add a configuration to ``tests/golden/configs.py``. It's just a name, some parameters and, if needed, data and
   options. For example, this is the one for a transit parametrized with the stellar density instead of ``a_p1``:

   .. code-block:: python

       lc('lc_transit_rho', with_changes(BASE, remove=('a_p1',), rho=1500.))

2. Check that its numbers are right **by some independent means**: a closed form, another package, or a few lines of
   your own that don't call ``juliet``. If you can, make that check a test in ``tests/unit``. This matters because,
   from the next step on, those numbers are what we define as correct.

3. Store its baseline, giving the reason:

   .. code-block:: bash

       JULIET_GOLDEN_REASON="Add lc_my_new_model" pytest tests/golden --update-golden -k "test_against_baseline and lc_my_new_model"

   The reason is written to ``tests/golden/CHANGES.md``. Always use ``-k`` to update only what should change.

4. If it changes what a full fit does, consider also :ref:`adding a dataset to the reference fits <developers_add_dataset>`.

Sending your change
-------------------

Open a pull request on `GitHub <https://github.com/nespinoza/juliet>`_, and say in it which of these it is:

.. list-table::
   :class: wrapped
   :header-rows: 1
   :widths: 25 75

   * - Category
     - What it needs
   * - **A**: no number changes
     - Baselines are not touched.
   * - **B**: something that crashed now works
     - A test of it. No result that was valid before changes.
   * - **C**: results change
     - A pull request of its own, the maintainer's approval, an entry under "Changed results" in ``CHANGELOG.md`` that
       says who is affected, and new baselines with the reason.

The tests run by themselves on every pull request, on Linux and macOS, with several Python versions, and with both
the pinned and the latest versions of the packages. More details (tolerances and how they were measured, tests that
need a finished fit, etc.) are in
`tests/README.md <https://github.com/nespinoza/juliet/blob/master/tests/README.md>`_.
