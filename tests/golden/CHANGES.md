# Baseline changes

Every change to `tests/golden/data/` is recorded here, automatically, by `pytest --update-golden`.

## 2026-11-04 01:48 UTC

- **Reason:** Initial baselines of the behaviour at tag baseline-2.2.11. The only change under juliet/ since that tag is the removal of juliet/test_utils.py, whose assertions moved to tests/unit.
- **Commit:** 986724e
- **Dependencies:** python=3.12.14, numpy=2.2.6, scipy=1.17.1, batman-package=2.5.3, radvel=1.6.4, george=0.4.4, celerite=0.4.3, dynesty=2.1.5, catwoman=1.1.0
- **Files (132):** gp_lc_global_CeleriteDoubleSHOKernel, gp_lc_global_CeleriteExpKernel, gp_lc_global_CeleriteMaternExpKernel, gp_lc_global_CeleriteMaternKernel, gp_lc_global_CeleriteMaternSHOKernel, gp_lc_global_CeleriteQPKernel, gp_lc_global_CeleriteSHOKernel, gp_lc_global_ExpSineSquaredSEKernel, gp_lc_global_M32Kernel, gp_lc_global_M32Kernel_two_regressors, gp_lc_global_SEKernel, gp_lc_global_SEKernel_exact_solver, gp_lc_global_SEKernel_two_regressors, gp_lc_global_on_transit, gp_lc_instrument_CeleriteDoubleSHOKernel, gp_lc_instrument_CeleriteExpKernel, gp_lc_instrument_CeleriteMaternExpKernel, gp_lc_instrument_CeleriteMaternKernel, gp_lc_instrument_CeleriteMaternSHOKernel, gp_lc_instrument_CeleriteQPKernel, gp_lc_instrument_CeleriteSHOKernel, gp_lc_instrument_ExpSineSquaredSEKernel, gp_lc_instrument_M32Kernel, gp_lc_instrument_M32Kernel_two_regressors, gp_lc_instrument_SEKernel, gp_lc_instrument_SEKernel_exact_solver, gp_lc_instrument_SEKernel_two_regressors, gp_lc_instrument_on_transit, gp_lc_shared_hyperparameters, gp_rv_global_CeleriteDoubleSHOKernel, gp_rv_global_CeleriteExpKernel, gp_rv_global_CeleriteMaternExpKernel, gp_rv_global_CeleriteMaternKernel, gp_rv_global_CeleriteMaternSHOKernel, gp_rv_global_CeleriteQPKernel, gp_rv_global_CeleriteSHOKernel, gp_rv_global_ExpSineSquaredSEKernel, gp_rv_global_M32Kernel, gp_rv_global_M32Kernel_two_regressors, gp_rv_global_SEKernel, gp_rv_global_SEKernel_exact_solver, gp_rv_global_SEKernel_two_regressors, gp_rv_global_on_planets, gp_rv_instrument_CeleriteDoubleSHOKernel, gp_rv_instrument_CeleriteExpKernel, gp_rv_instrument_CeleriteMaternExpKernel, gp_rv_instrument_CeleriteMaternKernel, gp_rv_instrument_CeleriteMaternSHOKernel, gp_rv_instrument_CeleriteQPKernel, gp_rv_instrument_CeleriteSHOKernel, gp_rv_instrument_ExpSineSquaredSEKernel, gp_rv_instrument_M32Kernel, gp_rv_instrument_M32Kernel_two_regressors, gp_rv_instrument_SEKernel, gp_rv_instrument_SEKernel_exact_solver, gp_rv_instrument_SEKernel_two_regressors, gp_rv_instrument_matern_eps, gp_rv_instrument_on_planets, joint_one_planet, joint_two_instruments, lc_catwoman, lc_catwoman_rho, lc_catwoman_supersampled, lc_cowan_agol, lc_cowan_agol_light_travel, lc_ecc_omega, lc_ecc_rho_r1r2, lc_eclipse, lc_eclipse_light_travel, lc_eclipse_sin_phase_curve, lc_ecosomega, lc_lambert, lc_lambert_light_travel, lc_lambert_plus_sin, lc_ld_linear_q, lc_ld_linear_u, lc_ld_logarithmic_q, lc_ld_nonlinear_c, lc_ld_per_instrument_laws, lc_ld_power2_u, lc_ld_quadratic_u, lc_ld_squareroot_q, lc_ld_squareroot_u, lc_linear_model, lc_model_refused_above_ecclim, lc_nonlinear_additive, lc_nonlinear_additive_explicit, lc_nonlinear_multiplicative, lc_one_instrument_no_transit, lc_per_instrument_depth, lc_per_instrument_eclipse_depth, lc_secosomega, lc_shared_dilution, lc_shared_eclipse_depth, lc_shared_jitter, lc_shared_ld, lc_shared_mflux, lc_supersampled, lc_supersampled_one_of_two, lc_supersampled_transit_eclipse, lc_three_instruments, lc_transit_ab, lc_transit_eclipse, lc_transit_eclipse_light_travel, lc_transit_eclipse_sin_phase_curve, lc_transit_fixed_priors, lc_transit_r1r2, lc_transit_r1r2_low_r1, lc_transit_r1r2_pl_pu, lc_transit_r1r2_rho, lc_transit_rho, lc_ttv_T, lc_ttv_dt, lc_two_instruments, lc_two_planets, lc_two_planets_mixed_ecc, lc_two_planets_two_instruments, paper_k2_140, paper_k2_32, rv_ecc_omega, rv_ecosomega, rv_fixed_priors, rv_linear_model, rv_one_planet, rv_secosomega, rv_three_instruments, rv_trend_custom_ta, rv_trend_line, rv_trend_quadratic, rv_two_instruments, rv_two_planets, rv_two_planets_two_instruments

## 2026-11-04 05:37 UTC

- **Reason:** Category C, approved by the maintainer. Exp-sine-squared kernel: GP_Gamma is now the coefficient, not ln(Gamma). Double SHO kernel: omega2 now uses Q2, not Q1, as in celerite2's RotationTerm.
- **Commit:** 69f2634, plus the kernel fixes in juliet/fit.py committed with this entry
- **Dependencies:** python=3.12.14, numpy=2.2.6, scipy=1.17.1, batman-package=2.5.3, radvel=1.6.4, george=0.4.4, celerite=0.4.3, dynesty=2.1.5, catwoman=1.1.0
- **Files (8):** gp_lc_global_CeleriteDoubleSHOKernel, gp_lc_global_ExpSineSquaredSEKernel, gp_lc_instrument_CeleriteDoubleSHOKernel, gp_lc_instrument_ExpSineSquaredSEKernel, gp_rv_global_CeleriteDoubleSHOKernel, gp_rv_global_ExpSineSquaredSEKernel, gp_rv_instrument_CeleriteDoubleSHOKernel, gp_rv_instrument_ExpSineSquaredSEKernel

## 2026-12-22 05:17 UTC

- **Reason:** Category C, approved by the maintainer. The phase curve (phaseoffset) of an instrument with an eclipse and no transit was ignored; it is now part of the model (step 1.5).
- **Commit:** 3a7dc03 (with uncommitted changes under juliet/)
- **Dependencies:** python=3.12.14, numpy=2.2.6, scipy=1.17.1, batman-package=2.5.3, radvel=1.6.4, george=0.4.4, celerite=0.4.3, dynesty=2.1.5, catwoman=1.1.0
- **Files (1):** lc_eclipse_sin_phase_curve

## 2026-12-22 05:22 UTC

- **Reason:** Category C, approved by the maintainer. components['lm'] of RVs is now the median of the linear model over the posterior samples, as for photometry and the other components; it was the linear model at every sample (step 1.5).
- **Commit:** 202799e (with uncommitted changes under juliet/)
- **Dependencies:** python=3.12.14, numpy=2.2.6, scipy=1.17.1, batman-package=2.5.3, radvel=1.6.4, george=0.4.4, celerite=0.4.3, dynesty=2.1.5, catwoman=1.1.0
- **Files (11):** joint_one_planet, rv_ecc_omega, rv_ecosomega, rv_fixed_priors, rv_linear_model, rv_one_planet, rv_secosomega, rv_trend_custom_ta, rv_trend_line, rv_trend_quadratic, rv_two_planets

## 2026-12-23 12:38 UTC

- **Reason:** Category C, approved by the maintainer. The variance of SEKernel and M32Kernel with n external parameters is now GP_sigma**2; it was n GP_sigma**2 (step 1.7e).
- **Commit:** 4212c3a (with uncommitted changes under juliet/)
- **Dependencies:** python=3.12.14, numpy=2.2.6, scipy=1.17.1, batman-package=2.5.3, radvel=1.6.4, george=0.4.4, celerite=0.4.3, dynesty=2.1.5, catwoman=1.1.0
- **Files (8):** gp_lc_global_M32Kernel_two_regressors, gp_lc_global_SEKernel_two_regressors, gp_lc_instrument_M32Kernel_two_regressors, gp_lc_instrument_SEKernel_two_regressors, gp_rv_global_M32Kernel_two_regressors, gp_rv_global_SEKernel_two_regressors, gp_rv_instrument_M32Kernel_two_regressors, gp_rv_instrument_SEKernel_two_regressors
