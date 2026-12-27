"""
The grid of orbits, and how close the engine must be to the references. They are explained in section 4 of
docs/dev/refactoring/orbit_engine.md, which also says which ones the maintainer has approved. If a test fails, find the
reason: don't move the limit.
"""
# The grid. Every period goes with one semi-major axis, in stellar radii:
ECCENTRICITIES = (0., 0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99)
OMEGAS_DEG = (0., 45., 90., 135., 180., 225., 270., 315.)
PERIODS_AND_A = ((0.5, 3.), (3., 8.), (30., 40.), (365.25, 215.), (4332.6, 1120.))
IMPACT_PARAMETERS = (0., 0.5, 0.9, 1.)
RADII = (0.01, 0.1, 0.2)
SEMI_AMPLITUDES = (1., 100., 1000., 10000.)                     # m/s
ALPHASTARS = (0.1, 10., 1000.)                                  # mas
COSI_AND_NODES = ((0., 0.7), (0.5, 2.), (-0.9, 4.))             # for the astrometry; the nodes in radians
INCLINATIONS_DEG = (90., 85., 45., 5.)                          # for the phase curves and the light-travel delay
SMALLEST_PERIASTRON = 1.5                                       # stellar radii, for everything that needs a star
EPOCH = 2460000.123456                                          # the time of transit, BJD
BASELINE = 3650.                                                # days

# Largest error at any time of any orbit, against the references. The ones for the phase curves, the light-travel delay,
# the time of the eclipse and the phase angle are proposed, and wait for the approval of the maintainer:
TRANSIT_PPM = 1e-3
ECLIPSE_PPM = 1e-3
PHASE_CURVE_PPM = 1e-3
LIGHT_TRAVEL_SECONDS = 1e-6                                     # for a star of one solar radius
ECLIPSE_TIME_SECONDS = 1e-5                                     # a BJD in double precision is rounded to 4e-5 s
PHASE_ANGLE_RADIANS = 1e-9                                      # rounding alone gives 1e-11 after thousands of periods
ASTROMETRY_MAS = 1e-6


def rv_limit(K):
    """m/s, for a semi-amplitude K in m/s."""
    return 1e-4 if K <= 1000. else 1e-3


def kepler_limit(ecc):
    """For sin(E) and cos(E)."""
    return 1e-14 if ecc <= 0.9 else 1e-12 if ecc <= 0.999 else 1e-10


# Against the codes that juliet uses today, for eccentricities up to 0.95. These are loose because of the errors of those
# codes. They are here to find a wrong sign or a wrong angle, which our own references could share:
EXISTING_ECC = 0.95
EXISTING_TRANSIT_PPM = 50.
EXISTING_RV_AT_10_KMS = 0.01
EXISTING_ASTROMETRY_MAS = 1e-4
EXISTING_PHASE_CURVE_PPM = 1.
EXISTING_LIGHT_TRAVEL_SECONDS = 1e-3
