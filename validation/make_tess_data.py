"""
Stores the three TESS light curves that juliet's documentation downloads from MAST, as plain text.

    python validation/make_tess_data.py [folder with the FITS files]

Without a folder, the FITS files are downloaded to a temporary one. Each is read with juliet.get_TESS_data, as the
tutorials do, and written with enough digits to give back the same numbers. sources.json records where each came from.
"""
import datetime
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))

import juliet

DATA = Path(__file__).parent / 'data'
URL = 'https://archive.stsci.edu/hlsps/tess-data-alerts/'
# FITS file name: where its text version goes.
LIGHT_CURVES = {
    'hlsp_tess-data-alerts_tess_phot_00403224672-s01_tess_v1_lc.fits': 'toi-141/TOI-141_TESS_s01.dat',
    'hlsp_tess-data-alerts_tess_phot_00281541555-s01_tess_v1_lc.fits': 'hats-46/HATS-46_TESS_s01.dat',
    'hlsp_tess-data-alerts_tess_phot_00281541555-s02_tess_v1_lc.fits': 'hats-46/HATS-46_TESS_s02.dat',
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_text(path):
    """(times, fluxes, errors) with the types juliet.get_TESS_data returns: float64 times, float32 fluxes."""
    columns = np.loadtxt(path, usecols=(0, 1, 2), dtype=str, unpack=True)
    return columns[0].astype(np.float64), columns[1].astype(np.float32), columns[2].astype(np.float32)


def write_text(path, t, f, ferr):
    shortest = lambda value: np.format_float_positional(value, unique=True, trim='0')
    with open(path, 'w') as out:
        for row in zip(t, f, ferr):
            out.write('{} {} {} TESS\n'.format(*map(shortest, row)))


def download(name, folder):
    import requests
    response = requests.get(URL + name, timeout=300)
    response.raise_for_status()
    (folder / name).write_bytes(response.content)


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp())
    sources_path = DATA / 'sources.json'
    sources = json.loads(sources_path.read_text()) if sources_path.exists() else {}
    for name, target in LIGHT_CURVES.items():
        if not (folder / name).exists():
            download(name, folder)
        t, f, ferr = juliet.get_TESS_data(str(folder / name))
        write_text(DATA / target, t, f, ferr)
        back = read_text(DATA / target)
        for original, stored in zip((t, f, ferr), back):
            assert original.dtype.itemsize == stored.dtype.itemsize and np.array_equal(original, stored), target
        entry = {'url': URL + name, 'fits_sha256': sha256(folder / name), 'text_sha256': sha256(DATA / target),
                 'points': int(len(t)), 'flux': 'PDCSAP_FLUX divided by its median (juliet.get_TESS_data)',
                 'time': 'BJD - 2457000'}
        previous = sources.get(target, {})
        unchanged = all(previous.get(key) == value for key, value in entry.items())
        entry['retrieved'] = previous['retrieved'] if unchanged else datetime.date.today().isoformat()
        sources[target] = entry
        print(target, len(t), 'points')
    sources_path.write_text(json.dumps(sources, indent=1, sort_keys=True) + '\n')


if __name__ == '__main__':
    main()
