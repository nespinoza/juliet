"""
The astrometric model (juliet/models/astrometry.py) and its likelihood (juliet/astrometry.py), against the definitions of the
parameters, juliet's radial-velocities, and an orbit computed in another way (tests/support/astrometry.py).
"""
import numpy as np
import pytest
from astropy.constants import au
from scipy.stats import norm

import juliet
from juliet import orbits
from juliet.models import astrometry as sky
from tests.support.astrometry import J2017_5, PARAMETERS, orbit_of_the_star, scans, simulate, time_of_periastron
from tests.support.build import build
from tests.support.kernels import KERNELS

pytestmark = pytest.mark.unit

STAR = {name: PARAMETERS[name] for name in ('dra_Gaia', 'ddec_Gaia', 'pmra', 'pmdec', 'plx', 'sigma_w_Gaia')}
NOTHING = dict(dict.fromkeys(STAR, 0.), sigma_w_Gaia=0.02)
ORBITS = [(0., 90.), (0.35, 200.), (0.7, -75.), (0.9, 10.)]  # eccentricity, omega in degrees
SECOND = {name.replace('p1', 'p2'): value for name, value in PARAMETERS.items() if name.endswith('_p1')}
SECOND.update(P_p2=1500., alphastar_p2=0.1)


def without(parameters, *names):
    return {name: value for name, value in parameters.items() if name not in names}


@pytest.fixture
def data():
    return simulate()


@pytest.fixture
def likelihood(data):
    return juliet.astrometry_likelihood(**data)


# ------------------------------------------------------------------------------------------------------------ The model

@pytest.mark.parametrize('inc', [0., 50., 90., 120., 180.])
@pytest.mark.parametrize('ecc,omega', ORBITS)
def test_orbit(ecc, omega, inc):
    P, t0, node, alpha = 575., 2458100., 170., 0.26
    t, _, _ = scans()
    omega, inc, node = np.radians([omega, inc, node])
    north, east, _ = orbit_of_the_star(t, time_of_periastron(t0, P, ecc, omega), P, ecc, omega, inc, node)
    new_east, new_north = sky.orbit(t, P, t0, ecc, omega, np.cos(inc), node, alpha)
    np.testing.assert_allclose(new_east, alpha * east, atol=1e-8)
    np.testing.assert_allclose(new_north, alpha * north, atol=1e-8)


def test_directions_on_the_sky():
    """With an inclination below 90 degrees the star turns from north through east, and it starts at the node."""
    P, node = 100., np.radians(30.)
    # In a circular orbit, with omega = 90 degrees, the periastron is at the transit, and the node is a quarter of a turn before:
    t = -P / 4. + np.array([0., 0.01]) * P
    for cosi, turn in ((0.99, 1.), (-0.99, -1.)):
        east, north = sky.orbit(t, P, 0., 0., np.pi / 2., cosi, node, 1.)
        position_angles = np.arctan2(east, north)
        assert position_angles[0] == pytest.approx(node)
        assert (position_angles[1] - position_angles[0]) * turn > 0.05


@pytest.mark.parametrize('ecc,omega', ORBITS)
def test_the_orbit_has_the_radial_velocities_of_K(ecc, omega):
    """The orbit that alphastar_from_K gives, seen from the side, moves with the velocities of juliet's RV model."""
    P, t0, K, plx, inc = 575., 2458100., 317., 13.6, np.radians(120.)
    t = np.linspace(t0 - 0.5 * P, t0 + 0.5 * P, 20001)
    params = dict(P_p1=P, t0_p1=t0, ecc_p1=ecc, omega_p1=omega, K_p1=K, mu_A=0., sigma_w_A=1.)
    _, model = build(params, 'rv', t_rv={'A': t}, y_rv={'A': np.zeros(len(t))}, yerr_rv={'A': np.ones(len(t))})
    model.generate(params)

    alpha = sky.alphastar_from_K(K, P, ecc, np.cos(inc), plx)
    omega = np.radians(omega)
    _, _, z = orbit_of_the_star(t[::20], time_of_periastron(t0, P, ecc, omega), P, ecc, omega, inc, 0.)
    distance = z * alpha / plx * au.value  # m, away from us
    # (The integral of the velocities is the distance that the star moves.)
    velocity = model.model['Keplerian']
    integral = np.concatenate([[0.], np.cumsum(0.5 * (velocity[1:] + velocity[:-1]) * np.diff(t) * 86400.)])[::20]
    np.testing.assert_allclose(integral, distance - distance[0], atol=1e-5 * np.ptp(distance))


def test_the_signature_of_jupiter():
    """About 0.5 mas for the Sun at 10 pc, with a semi-amplitude of 12.5 m/s."""
    assert sky.alphastar_from_K(12.47, 4332.59, 0.0484, 0., 100.) == pytest.approx(5.2026 / 1048.35 * 100., rel=2e-3)


def test_each_parameter_moves_the_star_as_documented():
    t = J2017_5 + 365.25 * np.array([-1., 0., 2.])
    # Scans towards the north, the east, and in between:
    likelihood = juliet.astrometry_likelihood(t, np.zeros(3), np.ones(3), np.array([0., 90., 45.]), np.array([0.5, -0.7, 0.1]))

    def model(**changes):
        return likelihood.evaluate(parameter_values=dict(NOTHING, **changes))

    diagonal = np.sqrt(0.5)
    np.testing.assert_allclose(model(), 0.)
    np.testing.assert_allclose(model(ddec_Gaia=1.), [1., 0., diagonal], atol=1e-15)
    np.testing.assert_allclose(model(dra_Gaia=1.), [0., 1., diagonal], atol=1e-15)
    np.testing.assert_allclose(model(pmdec=1.), [-1., 0., 2. * diagonal], atol=1e-15)
    np.testing.assert_allclose(model(pmra=1.), [0., 0., 2. * diagonal], atol=1e-15)
    np.testing.assert_allclose(model(plx=2.), [1., -1.4, 0.2])
    # Half of the acceleration times the square of the time:
    np.testing.assert_allclose(model(accelra=0., acceldec=1.), [0.5, 0., 2. * diagonal], atol=1e-15)
    np.testing.assert_allclose(model(accelra=1., acceldec=0.), [0., 0., 2. * diagonal], atol=1e-15)


def test_an_acceleration_is_the_change_of_the_proper_motion(data):
    """Seen from another reference epoch, the same star has the proper motion of that time."""
    accelerated = dict(STAR, accelra=0.8, acceldec=-0.3)
    moved = dict(accelerated)
    for offset, motion, acceleration in (('dra_Gaia', 'pmra', 'accelra'), ('ddec_Gaia', 'pmdec', 'acceldec')):
        moved[offset] += STAR[motion] * 2. + 0.5 * accelerated[acceleration] * 2.**2
        moved[motion] += accelerated[acceleration] * 2.
    later = juliet.astrometry_likelihood(**data, reference_epoch=J2017_5 + 2. * 365.25)
    np.testing.assert_allclose(later.evaluate(parameter_values=moved),
                               juliet.astrometry_likelihood(**data).evaluate(parameter_values=accelerated), atol=1e-10)


def test_a_companion_with_a_very_long_period_is_an_acceleration(data):
    """Over a small piece of its orbit, the star moves as with a constant acceleration, plus an offset and a proper motion."""
    P = 1000. * 365.25
    companion = dict(NOTHING, P_p1=P, t0_p1=J2017_5, ecc_p1=0., omega_p1=90., alphastar_p1=5000., inc_p1=60., Omega_p1=30.)
    likelihood = juliet.astrometry_likelihood(**data)
    step = 0.1 * 365.25
    (e0, e1, e2), (n0, n1, n2) = likelihood.orbit(J2017_5 + step * np.array([-1., 0., 1.]), parameter_values=companion)
    parabola = dict(NOTHING, dra_Gaia=e1, ddec_Gaia=n1, pmra=(e2 - e0) / 0.2, pmdec=(n2 - n0) / 0.2,
                    accelra=(e2 - 2. * e1 + e0) / 0.01, acceldec=(n2 - 2. * n1 + n0) / 0.01)
    expected = likelihood.evaluate(parameter_values=companion)
    model, parts = likelihood.evaluate(parameter_values=parabola, return_components=True)
    np.testing.assert_allclose(model, expected, atol=2e-2 * np.ptp(parts['acceleration']))
    assert np.max(np.abs(expected - (model - parts['acceleration']))) > 0.1


def test_the_reference_epoch_moves_the_offsets(data):
    later = juliet.astrometry_likelihood(**data, reference_epoch=J2017_5 + 365.25)
    moved = dict(STAR, dra_Gaia=STAR['dra_Gaia'] + STAR['pmra'], ddec_Gaia=STAR['ddec_Gaia'] + STAR['pmdec'])
    np.testing.assert_allclose(later.evaluate(parameter_values=moved),
                               juliet.astrometry_likelihood(**data).evaluate(parameter_values=STAR), atol=1e-11)


# ------------------------------------------------------------------------------------------------------- The likelihood

def test_recovers_the_simulated_star(data):
    """The simulated data minus the model are the noise (written without juliet's model)."""
    likelihood = juliet.astrometry_likelihood(**data)
    residuals = data['abscissa'] - likelihood.evaluate(parameter_values=PARAMETERS)
    noise = np.random.RandomState(32).normal(0., np.hypot(0.03, 0.02), len(residuals))
    np.testing.assert_allclose(residuals, noise, atol=1e-7)


@pytest.mark.parametrize('parameters', [STAR, PARAMETERS, dict(PARAMETERS, **SECOND), dict(PARAMETERS, accelra=0.1, acceldec=-0.2)],
                         ids=['no planet', 'one', 'two', 'acceleration'])
def test_likelihood(likelihood, data, parameters):
    model = likelihood.evaluate(parameter_values=parameters)
    expected = norm.logpdf(data['abscissa'], model, np.hypot(data['err'], parameters['sigma_w_Gaia'])).sum()
    assert likelihood(parameters) == pytest.approx(expected, rel=1e-13)
    # The parameters of the other models don't change it (alpha_p1 is one of the phase curves with kelp):
    assert likelihood(dict(parameters, p_p1=0.1, alpha_p1=0.5, mu_HARPS=3., sigma_w_HARPS=1., K_p3=1.)) == likelihood(parameters)


def test_instruments_with_their_own_and_shared_parameters():
    one, other = simulate(), simulate(n=20, seed=5)
    parameters = dict(without(STAR, 'sigma_w_Gaia'), dra_Other=1., ddec_Other=2., sigma_w_Gaia_Other=0.05)
    both = juliet.astrometry_likelihood(**{name: {'Gaia': one[name], 'Other': other[name]} for name in one})
    alone = [juliet.astrometry_likelihood(**one), juliet.astrometry_likelihood(**other, instrument='Other')]
    assert both(parameters) == pytest.approx(sum(likelihood(parameters) for likelihood in alone), rel=1e-13)
    np.testing.assert_array_equal(both.evaluate('Other', parameters), alone[1].evaluate('Other', parameters))
    with pytest.raises(ValueError, match='no astrometry of None. Give one of these as the instrument: Gaia, Other'):
        both.evaluate(parameter_values=parameters)


def test_parametrizations_of_the_same_orbit(likelihood):
    ecc, omega, inc = 0.35, np.radians(200.), np.radians(120.)
    expected = likelihood(PARAMETERS)
    changes = [('ecc_p1', 'omega_p1', dict(ecosomega_p1=ecc * np.cos(omega), esinomega_p1=ecc * np.sin(omega))),
               ('ecc_p1', 'omega_p1', dict(secosomega_p1=np.sqrt(ecc) * np.cos(omega), sesinomega_p1=np.sqrt(ecc) * np.sin(omega))),
               ('inc_p1', dict(cosi_p1=np.cos(inc)))]
    # The semi-amplitude of this orbit:
    a = PARAMETERS['alphastar_p1'] / PARAMETERS['plx'] * au.value
    K = 2. * np.pi * a * np.sin(inc) / (PARAMETERS['P_p1'] * 86400. * np.sqrt(1. - ecc**2))
    changes.append(('alphastar_p1', dict(K_p1=K)))
    for *removed, new in changes:
        assert likelihood(dict(without(PARAMETERS, *removed), **new)) == pytest.approx(expected, rel=1e-9), new
    # With both, the orbit on the sky is the one of alphastar, and K can be another:
    assert likelihood(dict(PARAMETERS, K_p1=2. * K)) == expected


def test_the_inclination_of_a_planet_that_transits(likelihood):
    """It is the one of its transit model, which comes from the impact parameter. A negative one is an inclination above 90 degrees."""
    q, a = without(PARAMETERS, 'inc_p1'), 3.
    ecc, omega = q['ecc_p1'], np.radians(q['omega_p1'])
    # The impact parameter of an orbit with the inclination of PARAMETERS, 120 degrees, from its definition: the distance on the
    # sky between the centers of the star and the planet at the transit, where the true anomaly is pi/2 - omega.
    b = a * (1. - ecc**2) / (1. + ecc * np.cos(np.pi / 2. - omega)) * np.cos(np.radians(PARAMETERS['inc_p1']))
    assert b < 0.
    expected = likelihood(PARAMETERS)
    assert likelihood(dict(q, b_p1=b, a_p1=a, p_p1=0.1)) == pytest.approx(expected, rel=1e-12)
    # The same, with the stellar density (Kepler's third law):
    rho = 3. * np.pi * a**3 / (orbits.G * (q['P_p1'] * 86400.)**2)
    assert likelihood(dict(q, b_p1=b, rho=rho)) == pytest.approx(expected, rel=1e-9)
    # The transit model uses rho if there is an a_p1 too, and so does this one:
    assert likelihood(dict(q, b_p1=b, rho=rho, a_p1=a / 2.)) == pytest.approx(expected, rel=1e-9)
    # With the other sign, the star turns the other way:
    other = likelihood(dict(q, b_p1=-b, a_p1=a))
    assert other == pytest.approx(likelihood(dict(q, cosi_p1=0.5)), rel=1e-12) and other < expected - 100.

    # With r1 and r2, the impact parameter depends on the limits of the planet-to-star radius ratio, which are options of the fit:
    for pl, pu in ((0., 1.), (0.05, 0.5)):
        for r1, r2 in ((0.8, 0.3), (0.1, 0.6)):
            b = orbits.bp_from_r1r2(r1, r2, pl, pu)[0]
            cosi = orbits.cos_inclination(a, b, ecc, omega)
            assert 0.2 < cosi < 1.
            in_a_fit = likelihood._for_fit({}, 1., pl, pu)
            assert in_a_fit(dict(q, r1_p1=r1, r2_p1=r2, a_p1=a)) == pytest.approx(likelihood(dict(q, cosi_p1=cosi)), rel=1e-12)


def test_the_same_motion_with_omega_and_the_node_at_the_other_side(likelihood):
    """
    Astrometry alone can't tell apart (omega, node) from both plus 180 degrees: only the radial-velocities know if the star
    moves away from us at the node. t0 is then the time of the other conjunction.
    """
    q = PARAMETERS
    tp = orbits.time_of_periastron(q['t0_p1'], q['P_p1'], q['ecc_p1'], np.radians(q['omega_p1']))
    other_t0 = orbits.time_of_transit(tp, q['P_p1'], q['ecc_p1'], np.radians(q['omega_p1'] + 180.))
    opposite = dict(q, omega_p1=q['omega_p1'] + 180., Omega_p1=q['Omega_p1'] + 180., t0_p1=other_t0)
    assert abs(other_t0 - q['t0_p1']) > 50.
    assert likelihood(opposite) == pytest.approx(likelihood(q), rel=1e-9)
    assert likelihood(dict(opposite, Omega_p1=q['Omega_p1'])) < likelihood(q) - 1000.


def test_a_planet_without_mass_does_not_move_the_star(likelihood):
    assert likelihood(dict(PARAMETERS, alphastar_p1=0.)) == pytest.approx(likelihood(STAR), rel=1e-13)


@pytest.mark.parametrize('change', [
    {'ecc_p1': 1.}, {'ecc_p1': -0.1}, {'P_p1': 0.}, {'P_p1': np.nan}, {'P_p2': 500.},
    {'inc_p1': None, 'cosi_p1': 1.01}, {'ecc_p1': None, 'omega_p1': None, 'secosomega_p1': 0.8, 'sesinomega_p1': 0.8},
    {'inc_p1': None, 'cosi_p1': 1., 'alphastar_p1': None, 'K_p1': 10.},
    {'inc_p1': None, 'b_p1': 4., 'a_p1': 3.}, {'inc_p1': None, 'b_p1': -4., 'a_p1': 3.}, {'inc_p1': None, 'b_p1': 0.5, 'a_p1': 0.},
], ids=str)
def test_parameters_without_an_orbit(likelihood, change):
    parameters = {name: value for name, value in dict(PARAMETERS, **SECOND).items() if name not in change}
    parameters.update({name: value for name, value in change.items() if value is not None})
    assert likelihood(parameters) == -1e101
    with pytest.raises(ValueError, match='no orbits with these parameters, or the periods of the planets are not in order'):
        likelihood.evaluate(parameter_values=parameters)


# ---------------------------------------------------------------------------------------------------- Errors in the inputs

@pytest.mark.parametrize('removed,added,message', [
    (['plx', 'dra_Gaia'], {}, 'for these parameters of the astrometry: plx; dra_Gaia.'),
    (['P_p1', 'inc_p1', 'alphastar_p1'], {},
     r'astrometry: P_p1; inc_p1 or cosi_p1 \(or, if it transits, b_p1\); alphastar_p1 or K_p1.'),
    ([], {'b_p1': 0.2, 'a_p1': 10.}, 'p1 has inc_p1 and b_p1, and both define the inclination of its orbit. Remove inc_p1'),
    (['inc_p1'], {'cosi_p1': 0., 'r1_p1': 0.5, 'r2_p1': 0.1, 'rho': 1000.}, 'p1 has cosi_p1 and r1_p1 and r2_p1, and both define'),
    (['inc_p1'], {'b_p1': 0.2}, 'astrometry: a_p1 or rho.'),
    (['inc_p1'], {'r1_p1': 0.5, 'a_p1': 10.}, 'astrometry: r2_p1.'),
    (['P_p1', 't0_p1'], {'T_p1_TESS_0': 2458100.}, r'needs P_p1 and t0_p1, .* as perturbations \(dt_p1_instrument_n\)'),
    (['ecc_p1'], {}, r'astrometry: ecc_p1 and omega_p1 \(for a circular orbit, fixed to 0 and 90\).'),
    (['Omega_p1'], {}, r'astrometry: Omega_p1 \(needed with alphastar_p1\); Omega_p1 \(needed with inc_p1\).'),
    ([], {'cosi_p1': 0.}, 'inc_p1 and cosi_p1 are both given'),
    ([], {'ecosomega_p1': 0., 'esinomega_p1': 0.}, 'more than one way: ecc_p1, omega_p1, ecosomega_p1, esinomega_p1.'),
    ([], {'sigma_w_Gaia_Other': 0.}, 'sigma_w_Gaia and sigma_w_Gaia_Other are the same parameter of the astrometry of Gaia'),
])
def test_errors_in_the_parameters(likelihood, removed, added, message):
    with pytest.raises(ValueError, match=message):
        likelihood(dict(without(PARAMETERS, *removed), **added))


def test_errors_in_the_data(data):
    def give(message, instrument='Gaia', **changes):
        with pytest.raises(ValueError, match=message):
            juliet.astrometry_likelihood(**dict(data, **changes), instrument=instrument)

    broken = data['abscissa'].copy()
    broken[:2] = np.nan, np.inf
    give('2 of the values of abscissa for Gaia are NaN, infinite or masked', abscissa=broken)
    give('1 of the values of err for Gaia are NaN, infinite or masked', err=np.ma.masked_greater(np.append(data['err'][1:], 1.), 0.5))
    give('the errors of Gaia have to be larger than zero', err=np.zeros(90))
    give(r'err has the shape \(89,\), and t has \(90,\)', err=data['err'][1:])
    give(r'scan_angle has the shape \(90, 1\)', scan_angle=data['scan_angle'][:, None])
    give(r't has the shape \(0,\)', **{name: [] for name in data})
    give('either all as arrays, or all as dictionaries with the same instruments', t={'Gaia': data['t']})
    give('more than a century from the reference epoch', t=data['t'] - 2450000.)
    for name in ('Gaia_DR4', 'rv', 'lc'):
        give("an instrument can't be called " + name, instrument=name)
    with pytest.warns(UserWarning, match='The scan angles of Gaia go from .* They have to be in degrees: are they in radians?'):
        juliet.astrometry_likelihood(**dict(data, scan_angle=np.radians(data['scan_angle'])))
    # What a sum with one of the 32-bit columns of the archive does to the times:
    with pytest.warns(UserWarning, match='All the times of Gaia are multiples of a quarter of a day'):
        juliet.astrometry_likelihood(**dict(data, t=np.array(data['t'], dtype=np.float32)))


def test_changing_the_input_arrays_later_does_not_change_the_likelihood(data):
    likelihood = juliet.astrometry_likelihood(**data)
    before = likelihood(PARAMETERS)
    for array in data.values():
        array[:] = 0.
    assert likelihood(PARAMETERS) == before


# --------------------------------------------------------------------------------------------------- evaluate and orbit

def test_evaluate_samples(likelihood):
    samples = dict(PARAMETERS, alphastar_p1=np.array([0.2, 0.3, 0.7]), pmra=np.array([-75., -76., -75.5]))
    one_by_one = np.array([likelihood.evaluate(parameter_values=dict(samples, alphastar_p1=alpha, pmra=pmra))
                           for alpha, pmra in zip(samples['alphastar_p1'], samples['pmra'])])
    out = likelihood.evaluate('Gaia', samples, return_samples=True, return_err=True, return_components=True)
    models, median, upper, lower, components = out
    np.testing.assert_array_equal(models, one_by_one)
    np.testing.assert_array_equal(median, np.median(models, axis=0))
    np.testing.assert_allclose([upper, lower], np.percentile(models, [84., 16.], axis=0))
    assert list(components) == ['position', 'parallax', 'p1']
    np.testing.assert_allclose(components['parallax'], 13.6 * likelihood.parallax_factor['Gaia'])
    np.testing.assert_array_equal(likelihood.evaluate(parameter_values=samples), median)
    # Some of the samples:
    some, _ = likelihood.evaluate(parameter_values=samples, nsamples=2, return_samples=True)
    assert len(some) == 2 and all(any(np.array_equal(model, other) for other in models) for model in some)
    assert len(likelihood.evaluate(parameter_values=samples, nsamples=2, all_samples=True, return_samples=True)[0]) == 3


def test_orbit_samples(likelihood):
    samples = dict(PARAMETERS, **SECOND)
    samples['alphastar_p1'] = np.array([0.2, 0.3, 0.7])
    t = np.linspace(2457000., 2458000., 50)
    orbit_of_1_mas = np.array(sky.orbit(t, 575., 2458100., 0.35, np.radians(200.), np.cos(np.radians(120.)), np.radians(170.), 1.))
    of_samples, (east, north) = likelihood.orbit(t, parameter_values=samples, return_samples=True)
    assert of_samples.shape == (3, 2, 50)
    np.testing.assert_allclose(of_samples, samples['alphastar_p1'][:, None, None] * orbit_of_1_mas)
    np.testing.assert_allclose([east, north], 0.3 * orbit_of_1_mas)
    # The part of the model of the data is this orbit along the scans:
    angle = np.radians(likelihood.scan_angle['Gaia'])
    east, north = likelihood.orbit(likelihood.t['Gaia'], 2, samples)
    _, components = likelihood.evaluate(parameter_values=samples, return_components=True)
    np.testing.assert_allclose(components['p2'], east * np.sin(angle) + north * np.cos(angle), atol=1e-15)
    with pytest.raises(ValueError, match='p3 has no orbit on the sky, as there is no Omega_p3'):
        likelihood.orbit(t, 3, samples)


def test_evaluate_needs_values(likelihood):
    with pytest.raises(ValueError, match='give parameter_values. Only results.astrometry'):
        likelihood.evaluate()


# ----------------------------------------------------------------------------------------------- With a Gaussian process

VARIANCES = ('sigma', 'B', 'S0')  # what sets the amplitude of the kernels


def gp_values(kernel):
    """The parameters of a kernel for the astrometry (those of the radial-velocities, with smaller amplitudes)."""
    return {name: value * 0.01 if name in VARIANCES else value for name, value in KERNELS[kernel]['rv'].items()}


def named(values, instrument='Gaia'):
    return {'GP_{}_{}'.format(name, instrument): value for name, value in values.items()}


def dense(kernel, values, x, residuals, variances):
    """The log-likelihood of the residuals, and the prediction of the process at the data, from the whole covariance matrix."""
    K = KERNELS[kernel]['closed_form'](np.abs(x[:, None] - x[None, :]), values, 'rv', 0.01)
    C = K + np.diag(variances)
    solved = np.linalg.solve(C, residuals)
    return -0.5 * (len(x) * np.log(2. * np.pi) + np.linalg.slogdet(C)[1] + residuals @ solved), K @ solved


def shuffled(data):
    """The same data in another order: juliet must sort them for celerite, and return the model in the order of the user."""
    order = np.random.RandomState(1).permutation(len(data['t']))
    return {name: values[order] for name, values in data.items()}


@pytest.mark.parametrize('regressor', ['t', 'scan_angle'])
@pytest.mark.parametrize('kernel', KERNELS)
def test_gaussian_process(kernel, regressor, data):
    """The likelihood and the prediction of every kernel, against those of the dense matrices."""
    data, values = shuffled(data), gp_values(kernel)
    regressors = {} if regressor == 't' else {'GP_regressors': data[regressor]}
    likelihood = juliet.astrometry_likelihood(**data, **regressors)
    # (Two values in a row, as the object keeps the process from one evaluation to the next.)
    for amplitude in (1., 2.):
        values = {name: value * amplitude if name in VARIANCES else value for name, value in values.items()}
        parameters = dict(PARAMETERS, **named(values))
        white = likelihood.evaluate(parameter_values=PARAMETERS)
        variances = data['err']**2 + PARAMETERS['sigma_w_Gaia']**2
        loglike, prediction = dense(kernel, values, data[regressor], data['abscissa'] - white, variances)
        assert likelihood(parameters) == pytest.approx(loglike, abs=1e-6)
        model, parts = likelihood.evaluate(parameter_values=parameters, return_components=True)
        np.testing.assert_allclose(parts['GP'], prediction, atol=1e-7)
        np.testing.assert_allclose(model, white + prediction, atol=1e-7)


def test_gaussian_process_with_two_regressors(data):
    regressors = np.array([(data['t'] - J2017_5) / 100., data['scan_angle'] / 90.]).T
    values = {'sigma': 0.05, 'alpha0': 0.5, 'alpha1': 2.}
    likelihood = juliet.astrometry_likelihood(**data, GP_regressors=regressors)
    residuals = data['abscissa'] - likelihood.evaluate(parameter_values=PARAMETERS)
    differences = regressors[:, None, :] - regressors[None, :, :]
    C = 0.05**2 * np.exp(-0.5 * (0.5 * differences[..., 0]**2 + 2. * differences[..., 1]**2))
    C += np.diag(data['err']**2 + PARAMETERS['sigma_w_Gaia']**2)
    expected = -0.5 * (np.linalg.slogdet(2. * np.pi * C)[1] + residuals @ np.linalg.solve(C, residuals))
    assert likelihood(dict(PARAMETERS, **named(values))) == pytest.approx(expected, abs=1e-6)


def test_gaussian_processes_of_two_instruments(data):
    """Each instrument has its own process, or none; they can share its parameters, also with other data."""
    both = {name: {'Gaia': values, 'Other': values[:40]} for name, values in data.items()}
    likelihood = juliet.astrometry_likelihood(**both)
    parameters = dict(PARAMETERS, dra_Other=0.1, ddec_Other=0.3, sigma_w_Other=0.05)
    alone = {name: juliet.astrometry_likelihood(**{key: values[name] for key, values in both.items()}, instrument=name)
             for name in ('Gaia', 'Other')}
    gp = {'sigma': 0.05, 'rho': 30.}

    def expected(*instruments):
        values = {name: {key: value for key, value in parameters.items() if not key.endswith('_' + other)}
                  for name, other in (('Gaia', 'Other'), ('Other', 'Gaia'))}
        return sum(alone[name](dict(values[name], **(named(gp, name) if name in instruments else {}))) for name in alone)

    for instruments, names in (((), {}), (('Gaia',), named(gp)), (('Other',), named(gp, 'Other')),
                               (('Gaia', 'Other'), dict(named(gp), **named(gp, 'Other'))),
                               (('Gaia', 'Other'), named(gp, 'Gaia_Other')),
                               (('Gaia', 'Other'), {'GP_sigma_Gaia': 0.05, 'GP_sigma_Other': 0.05, 'GP_rho_TESS_Gaia_Other': 30.}),
                               ((), named(gp, 'TESS'))):
        assert likelihood(dict(parameters, **names)) == pytest.approx(expected(*instruments), rel=1e-10)
    assert abs(expected('Gaia') - expected()) > 0.1


def test_posterior_samples_with_a_gaussian_process(likelihood):
    """evaluate gives the median of the models of the samples, each one with its own process."""
    samples = {name: np.array([value, value]) for name, value in dict(PARAMETERS, **named({'sigma': 0.05, 'rho': 30.})).items()}
    samples['GP_rho_Gaia'][1], samples['plx'][1] = 100., 13.61
    models, _ = likelihood.evaluate(parameter_values=samples, return_samples=True)
    for i in range(2):
        one = likelihood.evaluate(parameter_values={name: values[i] for name, values in samples.items()})
        np.testing.assert_allclose(models[i], one, rtol=1e-12)
    # The orbit is only the one of the planet:
    without_gp = {name: values for name, values in samples.items() if not name.startswith('GP_')}
    np.testing.assert_array_equal(likelihood.orbit([2458000.], parameter_values=samples),
                                  likelihood.orbit([2458000.], parameter_values=without_gp))


def test_a_covariance_that_cant_be_factorized(likelihood):
    """It is an impossible set of parameters, and it is counted (juliet.fit gives a warning with their number)."""
    parameters = dict(PARAMETERS, GP_sigma_Gaia=1e12, GP_alpha0_Gaia=1e-9)
    assert likelihood(parameters) == -np.inf
    assert likelihood.gp_failures == 1


def test_errors_in_the_gaussian_process(data):
    with pytest.raises(ValueError, match=r'the GP parameters of instrument Gaia \(GP_sigma\) are not those of any kernel'):
        juliet.astrometry_likelihood(**data)(dict(PARAMETERS, GP_sigma_Gaia=1.))
    with pytest.raises(ValueError, match='GP_regressors of Gaia need one .* for each of its 90 measurements'):
        juliet.astrometry_likelihood(**data, GP_regressors=data['t'][1:])
    with pytest.raises(ValueError, match='give GP_regressors as the data'):
        juliet.astrometry_likelihood(**data, GP_regressors={'Gaia': data['t']})
    with pytest.raises(ValueError, match='GP_regressors has Hipparcos, but'):
        juliet.astrometry_likelihood(**{name: {'Gaia': values} for name, values in data.items()},
                                     GP_regressors={'Hipparcos': data['t']})
