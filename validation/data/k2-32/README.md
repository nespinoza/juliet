# K2-32 (R2)

K2 photometry (with the times used as GP regressors, `K2-32_lceparams.dat`) and HIRES, HARPS and PFS radial
velocities (in m/s) of the three-planet system K2-32, with the paper's prior file. Copied unchanged from `tutorial2/`.
`K2-32_priors_pb.dat` is that prior file with each `r1_pN`, `r2_pN` replaced by `b_pN`, `p_pN` (uniform on [0, 1]),
which the reference fits use (plan, step 0.5b). It also writes `loguniform` for the paper's `Jeffreys` (the same prior in juliet), and
gives the GP priors in the units juliet's exp × Matern kernel uses: `GP_sigma_K2` is the variance of the exponential term
in relative flux, loguniform on [1e-10, 1e-2], and `GP_timescale_K2` is its rate in 1/days, loguniform on [1e-3, 50].
The paper's file reads them as an amplitude in ppm and a timescale in days, which in these units forced an amplitude of
at least 0.32 in relative flux (`GP_sigma_K2` ≥ 0.1), and pinned both at their lower edges (ref-2.2.10, first run).
`GP_rho_K2`, the Matern timescale, is in days in both.

- **Reference:** Espinoza et al. (2019), MNRAS 490, 2262 ([arXiv:1812.08549](https://arxiv.org/abs/1812.08549)),
  Section 4.2 and Table 10.
- **Note:** the GP hyperparameters of Table 10 are not a validation target until their units are settled (plan, section
  5.1).
