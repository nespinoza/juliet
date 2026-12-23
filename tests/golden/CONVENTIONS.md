# GP conventions: what the code does today

These are checked by `tests/unit/test_gp_dense.py`, whose closed forms are in `tests/support/kernels.py`. Where they differ from the documentation, the baselines freeze **the code's** behaviour. Changing any of these changes results for existing prior files, so it's a category C change.

`τ` is the distance between two regressor values. `f` is the ppm factor: `1e-6` for photometry and `1` for RVs.

| Kernel | Covariance computed today | Differs from the documentation |
|---|---|---|
| `SEKernel` | `(f σ)² exp(−α τ²/2)` | The paper writes `exp(−α τ²)`. |
| `M32Kernel` | `(f σ)² (1 + r) exp(−r)`, with `r = sqrt(3 α) τ` | |
| `ExpSineSquaredSEKernel` | `(f σ)² exp(−α τ²/2) exp(−Γ sin²(π τ/P))` | The `exp(−α τ²/2)` factor, as for `SEKernel`. From 2.2.6 to 2.2.10, `Γ` entered as `ln(Γ)`. george's `gamma` is the one kernel parameter that isn't a logarithm in its parameter vector. |
| `CeleriteQPKernel` | `B/(2+C) exp(−τ/L) (cos(2πτ/P) + 1 + C)` | |
| `CeleriteExpKernel` | `σ exp(−T τ)` | **`GP_sigma` acts as a variance and isn't converted from ppm. `GP_timescale` acts as a rate**, not a time scale. |
| `CeleriteMaternKernel` | `σ² exp(−w τ) (cos(ε τ) + (w/ε) sin(ε τ))`, with `w = sqrt(3)/ρ`, `ε` = `matern_eps` | **`GP_sigma` isn't converted from ppm.** `ε` multiplies `τ`, and the paper has a slightly different expression. |
| `CeleriteMaternExpKernel` | `σ exp(−T τ) × [the Matern above with σ = 1]` | Same as the two above: **variance, no ppm conversion, and a rate.** |
| `CeleriteSHOKernel` | Standard celerite SHO | |
| `CeleriteDoubleSHOKernel` | Sum of two SHOs, the same as celerite2's `RotationTerm`, with `ω₂ = 8π Q₂ / (P sqrt(4 Q₂² − 1))` | Not in the kernel list of the paper. Before 2.2.11, `ω₂` used `Q₁`. |
| `CeleriteMaternSHOKernel` | Matern plus SHO | **`GP_sigma` isn't converted from ppm.** |

With several external parameters, `α τ²` in `SEKernel` and `M32Kernel` is `Σᵢ αᵢ τᵢ²`. Before 2.2.11, their variance was then `n (f σ)²`, with `n` the number of parameters.

## Noise terms

- **Jitter:** per-instrument GPs carry it as a kernel term. Global GPs add it to `yerr`. For celerite kernels the per-instrument jitter parameter is `log(f σ_w)`, for george kernels it is `log((f σ_w)²)`; both give the same variance.
- **Hidden white noise in global george GPs:** global GPs keep george's default white noise, `1.25e-12` in variance, or about 1.1 ppm added in quadrature. It has an effect only for photometry. On the two-instrument, 100-point dataset here, it shifts the log-likelihood by about 0.3.
- **Precision:** photometric log-likelihoods agree with a dense calculation to about `6e-6`, as celerite loses precision with variances near `1e-8`. RVs agree to about `1e-10`.

## See also

`tests/contract/test_known_bugs.py` keeps `test_exp_sine_squared_gamma_is_the_documented_coefficient` and `test_double_sho_matches_celerite2_rotation_term`, so that neither fix is undone.
