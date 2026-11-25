# HATS-46 (R6, R7, R9)

- `HATS-46_TESS_s01.dat` and `HATS-46_TESS_s02.dat`: the TESS Sector 1 and 2 light curves (TIC 281541555) that
  `transitfits.rst`, `gps.rst` and `ttvs.rst` download from MAST, as `juliet.get_TESS_data` returns them (times in
  BJD − 2457000, PDCSAP flux divided by its median). Made by `validation/make_tess_data.py`; the URLs, date and
  checksums are in `../sources.json`. Sector 1 is used by `gps.rst`, Sector 2 by the others.
- `hats-46_data_LCOGT.txt`, `hats-46_data_SWOPE.txt`: the ground-based follow-up of `transitfits.rst` (times in BJD),
  copied unchanged from `docs/tutorials/`.
- **Reference:** Brahm et al. (2018), AJ 155, 112 ([arXiv:1707.07093](https://arxiv.org/abs/1707.07093)), the
  discovery as HATS-46 b in the HATSouth survey; the TESS files are from the TESS Data Alerts high-level
  science products at MAST.
