"""
The validation datasets, for the tests. They are defined in validation/catalog.py, which validation/run_reference.py
also uses (and which must not import anything from tests/).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'validation'))

from catalog import *  # noqa: E402,F401,F403
from catalog import DATA, DATASETS, ROOT, SYNTHETIC, SYNTHETIC_FOLDERS, TESS_JD, arguments, truth  # noqa: E402,F401
