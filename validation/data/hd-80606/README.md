# HD 80606 (R10)

A giant planet with an eccentricity of 0.93 and a period of 111 days.

- `HD80606_TESS_s21.dat`: the TESS Sector 21 light curve (TIC 457134360, 2-minute cadence) within a day of the transit, in
  BJD − 2457000 (TDB). Made by `validation/make_tess_data.py`; the URL, date and checksums are in `../sources.json`. It is
  the SAP flux of the points without quality flags, divided by its median. The PDCSAP flux isn't used because near this
  transit its scatter is larger, also in 1-hour bins (510 ppm, against 321 ppm for SAP).
- `HD80606_rvs.dat`: 264 radial velocities in m/s from ELODIE, HIRES (before and after its 2004 upgrade: `HIRESk`,
  `HIRESj`), HRS, SOPHIE and APF, with times in BJD (TDB). All those in Table 6 of Pearson et al. (2022), taken from
  [VizieR](https://doi.org/10.26093/cds/vizier.51640178), with `_` removed from the names of the instruments. If you use
  them, please also cite the papers they come from, which are listed there.
- **Reference:** Buelens et al. (2026, [arXiv:2611.40212](https://arxiv.org/abs/2611.40212)), who fit these RVs with more
  transits, and Pearson et al. (2022), AJ 164, 178 ([arXiv:2208.14520](https://arxiv.org/abs/2208.14520)). The TESS file
  is from the SPOC pipeline, at MAST.

What the fit (`r10` in `validation/catalog.py`) does with them:

- The 42 RVs less than 0.28 days from a conjunction are left out, because `juliet` doesn't model the Rossiter-McLaughlin
  effect. The transit lasts 0.5 days.
- The SAP flux isn't corrected for the light of other stars, and HD 80607, a star much like HD 80606, is 20" away. The prior on
  `mdilution_TESS` is centered on the fraction in the header of the TESS file (`CROWDSAP`, 0.623). Its width of 0.02 is our
  choice, as the file doesn't give an error.
- Eccentricities above 0.95 aren't considered (`ecclim`), because `batman` cannot compute some of the orbits above 0.97.
- A linear regressor with time takes care of a slope in the flux.
- `t0` in `juliet` is the time of conjunction. In such an eccentric orbit that's not when the planet is closest to the
  center of the star: the difference is 0.0088 days (12.7 minutes). Buelens et al. give the first, so that's what the fit
  is compared with.
