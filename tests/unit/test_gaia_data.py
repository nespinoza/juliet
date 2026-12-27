"""
juliet.get_all_Gaia_data, without internet: the archive of Gaia and MAST are replaced by tables with the columns of Gaia DR4.
"""
import sys
import types
import warnings

import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.table import MaskedColumn, Table

import juliet

pytestmark = pytest.mark.unit

STAR = 1457486023639239296


def crossings():
    """
    Three crossings of the focal plane, not in order of time: one with three good CCDs, a masked one and one that Gaia didn't use;
    one with an angle that goes from 180 to -180; and one with nothing to use.
    """
    nanoseconds = np.array([[3e8, 3e8 + 5., 3e8 + 10., 3e8 + 15., 3e8 + 20.]] * 3) * 1e9
    nanoseconds[1] -= 1e8 * 1e9
    position = np.ma.array([[1., 2., 4., 0., 100.], [5., 5., 5., 5., 5.], [9., 9., 9., 9., 9.]], dtype=float)
    position[0, 3] = np.ma.masked
    error = np.array([[0.1, 0.1, 0.2, 0.1, 0.1], [0.3] * 5, [0.1] * 5], dtype=np.float32)
    angle = np.array([[10., 10.1, 10.2, 10.3, 10.4], [179.8, 179.9, -180., -179.9, -179.8], [0.] * 5], dtype=np.float32)
    used = np.array([[True, True, True, True, False], [True] * 5, [False] * 5])
    return Table({'centroid_pos_al': MaskedColumn(position), 'centroid_pos_error_al': error, 'scan_pos_angle': angle,
                  'obs_time_tcb': nanoseconds.astype(np.int64), 'obs_time_bary_corr': np.array([100e9, -200e9, 0.]),
                  'used_by_agis_al': used, 'parallax_factor_al': np.array([0.5, -0.25, 0.], dtype=np.float32)})


class Archive(object):
    """The archive of Gaia. ``answers`` has the table for each query that has that text."""

    def __init__(self, **answers):
        self.answers, self.queries, self.downloads, self.tables, self.busy = answers, [], [], [crossings()], False

    def launch_job(self, query):
        if self.busy:
            raise RuntimeError('Server overloaded')
        return self.launch_job_async(query)

    def launch_job_async(self, query):
        self.queries.append(query)
        answer, = [table for text, table in self.answers.items() if text in query]
        return types.SimpleNamespace(get_results=lambda: answer)

    def load_data(self, **arguments):
        self.downloads.append(arguments)
        return {'EPOCH_ASTROMETRY.xml': self.tables} if self.tables else {}


@pytest.fixture
def archive(monkeypatch):
    fake = Archive()
    mast = types.SimpleNamespace(resolve_object=lambda name: SkyCoord(359.9999, 60., unit='deg'))
    for name, contents in {'astroquery': {}, 'astroquery.gaia': {'Gaia': fake}, 'astroquery.mast': {'Mast': mast}}.items():
        module = types.ModuleType(name)
        module.__dict__.update(contents)
        monkeypatch.setitem(sys.modules, name, module)
    return fake


def catalogue(*rows):
    """
    The stars around the position of a name, from rows with their source_id, their offsets towards the east and the north in J2017.5
    (in arcseconds) and their proper motions (in mas per year).
    """
    ra, dec, pmra, pmdec = np.array([(359.9999 + east / 3600. / 0.5, 60. + north / 3600., pmra, pmdec)
                                     for _, east, north, pmra, pmdec in rows]).T
    return Table({'source_id': np.array([row[0] for row in rows], dtype=np.int64), 'ra': ra % 360., 'dec': dec,
                  'pmra': MaskedColumn(pmra, mask=np.isnan(pmra)), 'pmdec': MaskedColumn(pmdec, mask=np.isnan(pmdec)),
                  'ref_epoch': np.full(len(rows), 2017.5), 'phot_g_mean_mag': np.full(len(rows), 12.)})


def test_one_measurement_per_crossing(archive):
    t, abscissa, err, scan_angle, parallax_factor = juliet.get_all_Gaia_data(STAR)
    assert archive.downloads == [{'ids': [STAR], 'data_release': 'Gaia DR4', 'retrieval_type': 'EPOCH_ASTROMETRY',
                                  'data_structure': 'DATAMODEL_STANDARD', 'dump_to_file': False}]
    # In order of time, and without the crossing that has nothing to use. The weights of the second one are 4, 4 and 1:
    np.testing.assert_allclose(abscissa, [5., 16. / 9.], rtol=1e-6)
    np.testing.assert_allclose(err, [0.3 / np.sqrt(5.), 0.1 / np.sqrt(2.25)], rtol=1e-6)
    np.testing.assert_allclose(scan_angle, [180., 10. + 0.6 / 9.], rtol=1e-6)
    np.testing.assert_allclose(parallax_factor, [-0.25, 0.5])
    # J2010 is JD 2455197.5. The weighted means of the times are 10 and 30 / 9 seconds after those of the first CCD:
    tcb = 2455197.5 + np.array([2e8 - 200. + 10., 3e8 + 100. + 30. / 9.]) / 86400.
    # TCB - TDB = 1.550519768e-8 (JD - 2443144.5003725) days + 6.55e-5 seconds (IAU 2006, resolution B3):
    tdb = tcb - 1.550519768e-8 * (tcb - 2443144.5003725) - 6.55e-5 / 86400.
    np.testing.assert_allclose((t - tdb) * 86400., 0., atol=1e-3)
    assert t.dtype == float and 15. < (tcb - t)[1] * 86400. < 25.


def test_each_ccd(archive):
    t, abscissa, err, scan_angle, parallax_factor = juliet.get_all_Gaia_data(STAR, get_ccds=True)
    np.testing.assert_array_equal(abscissa, [5., 5., 5., 5., 5., 1., 2., 4.])
    np.testing.assert_allclose(err, [0.3] * 5 + [0.1, 0.1, 0.2], rtol=1e-6)
    np.testing.assert_allclose(np.diff(t[5:]) * 86400., 5., atol=1e-3)
    np.testing.assert_allclose(scan_angle[:5], [179.8, 179.9, 180., 180.1, 180.2], rtol=1e-6)
    np.testing.assert_array_equal(parallax_factor, [-0.25] * 5 + [0.5] * 3)


def test_the_data_can_be_fit(archive):
    likelihood = juliet.astrometry_likelihood(*juliet.get_all_Gaia_data(STAR))
    assert np.isfinite(likelihood({'plx': 1., 'pmra': 0., 'pmdec': 0., 'dra_Gaia': 0., 'ddec_Gaia': 0., 'sigma_w_Gaia': 1.}))


def test_get_all_and_save_data(archive):
    archive.answers['SELECT * FROM gaiadr4.gaia_source WHERE source_id = {}'.format(STAR)] = Table({'source_id': [STAR], 'parallax': [13.5]})
    out = juliet.get_all_Gaia_data(STAR, get_all=True, save_data=True)
    assert len(out) == 6 and archive.downloads[0]['dump_to_file'] is True
    assert out[0]['source_id'] == STAR and out[0]['catalogue'] == {'source_id': STAR, 'parallax': 13.5}
    assert len(out[0]['epoch_astrometry']) == 3


@pytest.mark.parametrize('name', [STAR, str(STAR), 'Gaia DR4 {}'.format(STAR), 'GaiaDR4 {}'.format(STAR)])
def test_dr4_numbers(name, archive):
    juliet.get_all_Gaia_data(name)
    assert archive.downloads[0]['ids'] == [STAR] and not archive.queries


def test_dr3_numbers(archive):
    neighbours = Table({'source_id': np.array([7, STAR]), 'angular_distance': [0.1, 0.2], 'probable_match': [False, True]})
    archive.answers['dr3_source_id = 5 '] = neighbours
    juliet.get_all_Gaia_data('Gaia DR3 5')
    assert archive.downloads[0]['ids'] == [STAR]
    neighbours['probable_match'] = [True, True]
    with pytest.raises(ValueError, match='Gaia DR3 5 has 2 probable matches in Gaia DR4'):
        juliet.get_all_Gaia_data('Gaia DR3 5')


@pytest.mark.parametrize('busy', [False, True])
def test_names(busy, archive, capsys):
    """The star is where its proper motion says: 17.5 years after J2000. The position is next to a right ascension of 0."""
    archive.busy = busy
    archive.answers['CONTAINS'] = catalogue((1, 5., 0., np.nan, np.nan), (STAR, 17.5, -35., 1000., -2000.))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        juliet.get_all_Gaia_data('My star')
    assert archive.downloads[0]['ids'] == [STAR]
    assert 'My star is source {} of Gaia DR4 (G = 12.0), found 0.00 arcseconds'.format(STAR) in capsys.readouterr().out


def test_names_that_may_be_another_star(archive):
    archive.answers['CONTAINS'] = catalogue((1, 0.5, 0., 0., 0.), (STAR, 0., 0., 0., 0.))
    with pytest.warns(UserWarning, match='there are 1 stars within 2 arcseconds more. Check that it is source {}'.format(STAR)):
        juliet.get_all_Gaia_data('My star')
    archive.answers['CONTAINS'] = catalogue((STAR, 10., 0., 0., 0.))
    with pytest.warns(UserWarning, match='it is at 10.00 arcseconds'):
        juliet.get_all_Gaia_data('My star')
    # A star out of the radius:
    with pytest.raises(ValueError, match='Gaia DR4 has no stars within .001 deg of My star'):
        juliet.get_all_Gaia_data('My star', radius='.001 deg')


def test_stars_without_data(archive):
    archive.tables = [crossings()[2:]]
    with pytest.raises(ValueError, match='has no measurements used by Gaia'):
        juliet.get_all_Gaia_data(STAR)
    archive.tables = []
    with pytest.raises(ValueError, match='Gaia DR4 has no epoch astrometry for source {}'.format(STAR)):
        juliet.get_all_Gaia_data(STAR)


def test_without_astroquery(monkeypatch):
    monkeypatch.setitem(sys.modules, 'astroquery.gaia', None)
    with pytest.raises(ImportError, match='pip install astroquery'):
        juliet.get_all_Gaia_data(STAR)
