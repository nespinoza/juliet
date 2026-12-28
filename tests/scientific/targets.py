"""
Literature values the reference fits are compared with (tests/scientific/test_tutorials.py).

PAPER: the K2-140 and K2-32 analyses of Espinoza et al. (2019, arXiv:1812.08549), from the paper's PDF: Tables 8 and 10.
PAPER_PB: their p and b (Tables 8 and 11), which the reference fits are compared with, as they fit p and b.
TOI_141: Espinoza et al. (2020, arXiv:1903.07694), Table 6. HATS_46: Brahm et al. (2018, arXiv:1707.07093), Table 5.
HD_80606: Buelens et al. (2026, arXiv:2611.40212), Tables 12 to 16.

Each row is parameter: (median, upper error, lower error) in juliet's units, which differ from the tables' in places:
the RVs of K2-140 are in km/s, and M is relative flux rather than ppm.

Left out on purpose:
- Derived parameters, and the GP hyperparameters of K2-32. Those are passed to celerite in units that are still being
  checked against what Table 10 says (section 6 of claude_refactoring.md).
- Table 9's priors for K2-32, as its P and t0 rows are a copy of K2-140's. The prior file in validation/data/k2-32/ is used instead.
"""
from scientific.datasets import r1, r2

PROBLEMS = {'k2-140': r1(), 'k2-32': r2()}

PAPER = {
    # Table 8. RVs in km/s.
    'k2-140': {
        'P_p1': (6.569298, 0.000026, 0.000027), 't0_p1': (2457588.28381, 0.00024, 0.00024),
        'a_p1': (15.24, 0.13, 0.16), 'r1_p1': (0.402, 0.054, 0.047), 'r2_p1': (0.11437, 0.00083, 0.00087),
        'K_p1': (0.1038, 0.0048, 0.0045),
        'mflux_K2': (-35.5e-6, 8.4e-6, 8.0e-6), 'sigma_w_K2': (381.7, 5.7, 5.7),
        'q1_K2': (0.213, 0.127, 0.075), 'q2_K2': (0.57, 0.22, 0.18),
        'mflux_LCOGT': (230e-6, 230e-6, 220e-6), 'sigma_w_LCOGT': (18.8, 122.5, 16.3), 'q1_LCOGT': (0.586, 0.064, 0.065),
        'mu_CORALIE': (1.2149, 0.0075, 0.0079), 'sigma_w_CORALIE': (0.00116, 0.0053, 0.0009),
        'mu_HARPS': (1.2466, 0.0073, 0.0080), 'sigma_w_HARPS': (0.0135, 0.0103, 0.0093),
        'mu_FIES': (1.1318, 0.0036, 0.0036), 'sigma_w_FIES': (0.0016, 0.0067, 0.0014),
    },
    # Table 10. RVs in m/s.
    'k2-32': {
        'rho': (2122.6, 56.9, 62.3),
        'P_p1': (8.991854, 0.000089, 0.000093), 't0_p1': (2456909.91797, 0.00031, 0.00028),
        'r1_p1': (0.421, 0.049, 0.051), 'r2_p1': (0.05496, 0.00051, 0.00054), 'K_p1': (5.63, 0.78, 0.76),
        'P_p2': (20.65974, 0.00087, 0.00085), 't0_p2': (2456961.4058, 0.0017, 0.0016),
        'r1_p2': (0.538, 0.032, 0.037), 'r2_p2': (0.03108, 0.00054, 0.00056), 'K_p2': (1.68, 0.83, 0.82),
        'P_p3': (31.7143, 0.0013, 0.0011), 't0_p3': (2456903.7905, 0.0016, 0.0018),
        'r1_p3': (0.63156, 0.02001, 0.02124), 'r2_p3': (0.03673, 0.00059, 0.00064), 'K_p3': (2.43, 0.94, 0.87),
        'mflux_K2': (-3500e-6, 860e-6, 870e-6), 'sigma_w_K2': (83.6, 1.1, 1.1),
        'q1_K2': (0.334, 0.155, 0.104), 'q2_K2': (0.61, 0.19, 0.16),
        'mu_HIRES': (-1.722, 0.714, 0.705), 'sigma_w_HIRES': (3.65, 0.65, 0.56),
        'mu_HARPS': (1.092, 0.701, 0.706), 'sigma_w_HARPS': (3.92, 0.67, 0.58),
        'mu_PFS': (-6.5, 2.0, 2.0), 'sigma_w_PFS': (4.6, 2.2, 1.8),
    },
}

# The derived p and b of the paper (Table 8 for K2-140, Table 11 for K2-32), as the reference fits sample p and b and
# not r1 and r2. PAPER keeps r1 and r2: the golden baselines evaluate the likelihood at those values.
PAPER_PB = {
    'k2-140': {'p_p1': (0.11437, 0.00083, 0.00087), 'b_p1': (0.104, 0.081, 0.071)},
    'k2-32': {'p_p1': (0.05497, 0.00052, 0.00054), 'b_p1': (0.135, 0.074, 0.076),
              'p_p2': (0.03108, 0.00054, 0.00056), 'b_p2': (0.307, 0.048, 0.056),
              'p_p3': (0.03673, 0.00059, 0.00064), 'b_p3': (0.44734, 0.03001, 0.03186)},
}


def paper_rows(problem):
    """The paper's rows for a fit in p and b: PAPER without r1 and r2, plus PAPER_PB."""
    rows = {name: row for name, row in PAPER[problem].items() if not name.startswith(('r1_', 'r2_'))}
    rows.update(PAPER_PB[problem])
    return rows


# Table 10's GP values, as printed, to freeze a likelihood on real data. Whether T is a time scale or a rate is open.
K2_32_GP_AS_PRINTED = {'GP_sigma_K2': 10.46, 'GP_timescale_K2': 16647., 'GP_rho_K2': 49.}
FIXED = {
    'k2-140': {'ecc_p1': 0., 'omega_p1': 90., 'mdilution_K2': 1., 'mdilution_LCOGT': 1.},
    'k2-32': {'ecc_p1': 0., 'omega_p1': 90., 'ecc_p2': 0., 'omega_p2': 90., 'ecc_p3': 0., 'omega_p3': 90.,
              'mdilution_K2': 1.},
}


def paper_parameters(problem):
    """The paper's medians, plus the fixed values and (K2-32) the GP, as a parameter dictionary."""
    params = {name: row[0] for name, row in PAPER[problem].items()}
    params.update(FIXED[problem])
    if problem == 'k2-32':
        params.update(K2_32_GP_AS_PRINTED)
    return params


def data_arguments(problem):
    return {key: value for key, value in PROBLEMS[problem].items() if key != 'priors'}


# Espinoza et al. (2020), Table 6: the joint TESS and RV fit with two planets and a squared-exponential GP on the RVs.
# The documentation's fits have no GP, and its RV file has the systemic velocities removed, so the mu are left out.
# Times are BJD; the paper's Table 6 says UTC, while TESS times are TDB (69 s, under half an error bar of t0_p1).
TOI_141_RV = {
    'K_p1': (5.30, 0.39, 0.39),
    'P_p2': (4.78503, 0.00056, 0.00051), 'K_p2': (7.26, 0.48, 0.47),
}
TOI_141_TRANSIT = {
    'P_p1': (1.008035, 0.000021, 0.000020), 'rho': (1127.4, 31.8, 31.3),
    # p and b, derived in Table 6 (the fits sample p and b; the table's r1 is 0.783 and r2 0.01453):
    'p_p1': (0.01453, 0.00041, 0.00042), 'b_p1': (0.675, 0.033, 0.041),
    'sigma_w_TESS': (111.1, 4.0, 4.0), 'q1_TESS': (0.23, 0.31, 0.17), 'q2_TESS': (0.43, 0.35, 0.29),
}
# Transit times, (time, error), compared after propagating with the period: (T, error, P, error of P).
TOI_141_EPHEMERIS = {'p1': (2458379.97043, 0.0012, 1.008035, 0.0000205),
                     'p2': (2458396.635, 0.054, 4.78503, 0.000535)}

# Brahm et al. (2018), Table 5, HATS-46b (a circular orbit). Derived from juliet's parameters by the test: p and b
# from r1 and r2, a/R* from rho and P. Tc is BJD from UTC without leap seconds (their note a).
HATS_46 = {
    'P_p1': (4.7423729, 0.0000049, 0.0000049), 'p_p1': (0.1088, 0.0027, 0.0027), 'b_p1': (0.634, 0.042, 0.034),
    'aR_p1': (13.55, 0.45, 0.65),
}
HATS_46_EPHEMERIS = {'p1': (2457376.68539, 0.00060, 4.7423729, 0.0000049)}

# Buelens et al. (2026), Tables 12 to 16, HD 80606 b: a fit of the RVs in validation/data/hd-80606 and of more transits than
# ours. omega is that of the star, as in juliet (the paper gives -58.668). Chosen before fitting: the jitters are left out,
# as they depend most on which RVs are used. T_C is the time of conjunction, as t0 in juliet, in BJD TDB.
HD_80606 = {
    'P_p1': (111.437252, 0.000022, 0.000022), 'K_p1': (469.3, 1.2, 1.2),
    'p_p1': (0.09902, 0.00052, 0.00051), 'b_p1': (0.8155, 0.0036, 0.0037), 'aR_p1': (93.27, 0.52, 0.52),
    'ecc_p1': (0.93116, 0.00030, 0.00030), 'omega_p1': (301.332, 0.085, 0.085),
    'mu_ELODIE': (3777.5, 2.3, 2.3), 'mu_HIRESk': (-80.9, 1.1, 1.1), 'mu_HRS': (-31.9, 4., 4.),
    'mu_HIRESj': (-76.9, 0.5, 0.5), 'mu_SOPHIE': (3905.1, 1.2, 1.2), 'mu_APF': (147.8, 4.6, 4.6),
}
HD_80606_EPHEMERIS = {'p1': (2458888.07964, 0.00080, 111.437252, 0.000022)}
