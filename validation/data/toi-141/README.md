# TOI-141 (R3, R4, R5, R8)

- `TOI-141_TESS_s01.dat`: the TESS Sector 1 light curve (TIC 403224672) that `quicktest.rst` and `jointfits.rst`
  download from MAST, as `juliet.get_TESS_data` returns it (times in BJD − 2457000, PDCSAP flux divided by its median).
  Made by `validation/make_tess_data.py`; the URL, date and checksums are in `../sources.json`.
- `rvs_toi141.dat`: CORALIE (two setups), HARPS and FEROS radial velocities, in m/s. `GP_regressors_rv.dat` and
  `GP_regressors_rv_i-i.dat`: the GP regressors of `gps.rst`, global and per instrument. Copied unchanged from
  `docs/tutorials/`.
- **Reference:** Espinoza et al. (2020), MNRAS 491, 2982 ([arXiv:1903.07694](https://arxiv.org/abs/1903.07694)).
- The TESS file is from the TESS Data Alerts high-level science products at MAST.
