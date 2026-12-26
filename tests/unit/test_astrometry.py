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


@pytest.mark.parametrize('parameters', [STAR, PARAMETERS, dict(PARAMETERS, **SECOND)], ids=['no planet', 'one', 'two'])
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


def test_the_same_motion_with_omega_and_the_node_at_the_other_side(likelihood):
    """
    Astrometry alone can't tell apart (omega, node) from both plus 180 degrees: only the radial-velocities know if the star
    moves away from us at the node. t0 is then the time of the other conjunction.
    """
    q = PARAMETERS
    tp = orbits.time_of_periastron(q['t0_p1'], q['P_p1'], q['ecc_p1'], np.radians(q['omega_p1']))
    other_t0 = orbits.time_of_transit(tp, q['P_p1'], q['ecc_p1'], np.radians(q['omega_p1'] + 180.))
    opposite = dict(q, omega_p1=q['omega_p1'] + 180., node_p1=q['node_p1'] + 180., t0_p1=other_t0)
    assert abs(other_t0 - q['t0_p1']) > 50.
    assert likelihood(opposite) == pytest.approx(likelihood(q), rel=1e-9)
    assert likelihood(dict(opposite, node_p1=q['node_p1'])) < likelihood(q) - 1000.


def test_a_planet_without_mass_does_not_move_the_star(likelihood):
    assert likelihood(dict(PARAMETERS, alphastar_p1=0.)) == pytest.approx(likelihood(STAR), rel=1e-13)


@pytest.mark.parametrize('change', [
    {'ecc_p1': 1.}, {'ecc_p1': -0.1}, {'P_p1': 0.}, {'P_p1': np.nan}, {'P_p2': 500.},
    {'inc_p1': None, 'cosi_p1': 1.01}, {'ecc_p1': None, 'omega_p1': None, 'secosomega_p1': 0.8, 'sesinomega_p1': 0.8},
    {'inc_p1': None, 'cosi_p1': 1., 'alphastar_p1': None, 'K_p1': 10.},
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
    (['P_p1', 'inc_p1', 'alphastar_p1'], {}, 'astrometry: P_p1; inc_p1 or cosi_p1; alphastar_p1 or K_p1.'),
    (['ecc_p1'], {}, r'astrometry: ecc_p1 and omega_p1 \(for a circular orbit, fixed to 0 and 90\).'),
    (['node_p1'], {}, r'astrometry: node_p1 \(needed with alphastar_p1\); node_p1 \(needed with inc_p1\).'),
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
    with pytest.raises(ValueError, match='p3 has no orbit on the sky, as there is no node_p3'):
        likelihood.orbit(t, 3, samples)


def test_evaluate_needs_values(likelihood):
    with pytest.raises(ValueError, match='give parameter_values. Only results.astrometry'):
        likelihood.evaluate()
