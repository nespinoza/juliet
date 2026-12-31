# Gaia-4 (reference vectors)

- `reference_vectors.json`: for the data of Gaia-4, 30 parameter vectors with the astrometric and radial-velocity models and the
  log-likelihood of each one, calculated with [`kepmodel`](https://gitlab.unige.ch/delisle/kepmodel) (J.-B. Delisle), which
  isn't `juliet` and shares no code with it. Made by `validation/make_gaia4_vectors.py`, which explains how; the versions are in
  the file. `tests/scientific/test_gaia4_vectors.py` compares `juliet` with it, without running a sampler.
- The **data** are the ones of the tutorial, and they are not copied here: `docs/tutorials/gaia4_astrometry.dat` (epoch
  astrometry of *Gaia* DR4; Credit: ESA/Gaia/DPAC; license CC BY-NC 3.0 IGO) and `docs/tutorials/gaia4_rvs.dat` (radial velocities
  of Stefánsson et al. 2025, [arXiv:2410.05654](https://arxiv.org/abs/2410.05654)).
- The **orbits** of the vectors are those of Yahalomi et al. (2026, [arXiv:2611.41873](https://arxiv.org/abs/2611.41873)), changes
  of them (circular, very eccentric, edge-on, almost face-on) and random ones from the priors of the joint fit of the tutorial.
- `vectors_*.png`: plots of `juliet` against `kepmodel` for these vectors, made by `validation/plot_gaia4_vectors.py`, which says
  what each one is.
