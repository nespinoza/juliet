# K2-32 (R2)

K2 photometry (with the times used as GP regressors, `K2-32_lceparams.dat`) and HIRES, HARPS and PFS radial
velocities (in m/s) of the three-planet system K2-32, with the paper's prior file. Copied unchanged from `tutorial2/`.
`K2-32_priors_pb.dat` is that prior file with each `r1_pN`, `r2_pN` replaced by `b_pN`, `p_pN` (uniform on [0, 1]),
which the reference fits use (plan, step 0.5b).

- **Reference:** Espinoza et al. (2019), MNRAS 490, 2262 ([arXiv:1812.08549](https://arxiv.org/abs/1812.08549)),
  Section 4.2 and Table 10.
- **Note:** the GP hyperparameters of Table 10 are not a validation target until their units are settled (plan, section
  5.1).
