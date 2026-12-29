# Comparison thresholds

Measured on `ref-2.2.10` by `validation/measure_thresholds.py`: for each run, the largest difference between its three repeats (same settings, unseeded dynesty), over every parameter and both directions of each pair. The limit is that times 1.5 (for the width ratios, their logarithm times it), and never tighter than shift_sigma 0.1, width_ratio_low 0.9, width_ratio_high 1.1, lnZ_sigma 2.0. Within a posterior with two peaks, a peak is compared only when both fits give it at least 10% of the weight.

| Run | Rows | Shift (σ) | Width ratio | lnZ (σ of its error) | Limit: shift | Limit: width | Limit: lnZ |
|---|---|---|---|---|---|---|---|
| A1 | 4 | 0.09 | 0.92–1.08 | 0.9 | 0.13 | 0.89–1.13 | 2.0 |
| A1@dynamic_dynesty | 4 | 0.05 | 0.98–1.02 | 1.1 | 0.10 | 0.90–1.10 | 2.0 |
| A1@emcee | 4 | 0.05 | 0.96–1.04 | 0.0 | 0.10 | 0.90–1.10 | 2.0 |
| A1@multinest | 4 | 0.11 | 0.94–1.06 | 0.9 | 0.16 | 0.90–1.10 | 2.0 |
| A1@ultranest | 4 | 0.11 | 0.94–1.07 | 1.5 | 0.16 | 0.90–1.11 | 2.2 |
| R1 | 19 | 0.18 | 0.80–1.24 | 0.9 | 0.27 | 0.72–1.39 | 2.0 |
| R2 | 29 | 0.11 | 0.89–1.12 | 2.9 | 0.16 | 0.84–1.18 | 4.4 |
| R3 | 9 | 0.35 | 0.94–1.07 | 0.3 | 0.53 | 0.90–1.10 | 2.0 |
| R3@dynamic_dynesty | 9 | 0.27 | 0.88–1.14 | 0.3 | 0.41 | 0.82–1.22 | 2.0 |
| R3@multinest | 9 | 0.06 | 0.97–1.03 | 1.5 | 0.10 | 0.90–1.10 | 2.2 |
| R4a | 11 | 0.24 | 0.76–1.32 | 1.7 | 0.36 | 0.66–1.51 | 2.5 |
| R4b | 13 | 1.42 | 0.36–2.82 | 1.9 | 2.13 | 0.21–4.72 | 2.9 |
| R4b@dynamic_dynesty | 26 | 6.20 | 0.09–11.26 | 10.1 | 9.30 | 0.03–37.78 | 15.2 |
| R4c | 26 | 34.65 | 0.05–21.79 | 20.1 | 51.97 | 0.01–101.69 | 30.1 |
| R4d | 13 | 0.41 | 0.70–1.44 | 2.2 | 0.62 | 0.58–1.72 | 3.2 |
| R5 | 20 | 3.31 | 0.22–4.58 | 10.5 | 4.96 | 0.10–9.80 | 15.7 |
| R5@dynamic_dynesty | 40 | 2.66 | 0.22–4.50 | 4.4 | 4.00 | 0.10–9.55 | 6.6 |
| R6a | 9 | 0.20 | 0.88–1.14 | 1.3 | 0.29 | 0.83–1.21 | 2.0 |
| R6b | 17 | 0.25 | 0.71–1.41 | 1.9 | 0.38 | 0.60–1.67 | 2.9 |
| R6c | 17 | 0.55 | 0.73–1.37 | 5.9 | 0.83 | 0.63–1.60 | 8.9 |
| R7 | 11 | 0.26 | 0.68–1.47 | 1.1 | 0.38 | 0.56–1.78 | 2.0 |
| R8a | 15 | 8.38 | 0.11–9.48 | 10.5 | 12.56 | 0.03–29.19 | 15.7 |
| R8b | 18 | 2.72 | 0.20–5.11 | 15.2 | 4.08 | 0.09–11.55 | 22.8 |
| R9a | 9 | 0.18 | 0.92–1.08 | 1.0 | 0.27 | 0.89–1.13 | 2.0 |
| R9b | 11 | 0.32 | 0.82–1.22 | 1.5 | 0.48 | 0.74–1.35 | 2.3 |
| R9c | 10 | 0.27 | 0.81–1.23 | 0.3 | 0.41 | 0.73–1.37 | 2.0 |
| S1a | 27 | 0.64 | 0.61–1.64 | 4.3 | 0.96 | 0.48–2.10 | 6.4 |
| S1b | 23 | 1.36 | 0.47–2.14 | 4.0 | 2.05 | 0.32–3.12 | 6.1 |
| S2 | 12 | 0.29 | 0.75–1.34 | 1.0 | 0.43 | 0.65–1.54 | 2.0 |
| S2@dynamic_dynesty | 12 | 0.35 | 0.70–1.44 | 20.8 | 0.53 | 0.58–1.72 | 31.3 |
| S2@multinest | 12 | 0.07 | 0.86–1.16 | 1.7 | 0.11 | 0.80–1.25 | 2.5 |
| S3 | 10 | 0.20 | 0.78–1.27 | 3.3 | 0.30 | 0.69–1.44 | 5.0 |
| S4 | 15 | 0.34 | 0.79–1.27 | 11.7 | 0.52 | 0.70–1.42 | 17.5 |
| S5 | 12 | 0.13 | 0.93–1.07 | 1.8 | 0.20 | 0.90–1.11 | 2.7 |
| S6 | 10 | 1.23 | 0.55–1.81 | 2.6 | 1.84 | 0.41–2.43 | 3.9 |
| R10 | 26 | 0.21 | 0.70–1.43 | 0.8 | 0.32 | 0.58–1.72 | 2.0 |
| S7 | 21 | 0.30 | 0.87–1.15 | 2.2 | 0.45 | 0.81–1.23 | 3.3 |

R10, S7: measured in the same way on `ref-eccentric`, because `ref-2.2.10` doesn't have them. The repeats of `ref-eccentric` have different seeds.

A run with no limits of its own (no repeats) gets `default`, the loosest of the ones of `ref-2.2.10`.
