"""
With --save-timing FILE, how long the engine and today's codes take (timing.py). It fails if they don't calculate the same
thing, and never for being slow: that needs a quiet computer, and somebody to read the numbers.
"""
import json
import subprocess
import sys

import numpy as np
import pytest

from benchmarks import report
from engine import timing

pytestmark = pytest.mark.unit


def row(case, ecc, n, code, numbers):
    about = timing.CASES[case]
    return dict(case=case, what=about.what, today_is=about.today_is, ecc=ecc, times=n, code=code, **numbers)


@pytest.mark.parametrize('n', timing.TIMES)
@pytest.mark.parametrize('ecc', timing.ECCENTRICITIES)
@pytest.mark.parametrize('case', [
    pytest.param(name, marks=pytest.mark.requires_catwoman) if case.today_is == 'catwoman' else name
    for name, case in timing.CASES.items()])
def test_timing(saved_timing, case, ecc, n):
    functions, about = timing.codes(case, ecc, n), timing.CASES[case]
    want = about.compare(functions['today']())
    assert np.all(np.isfinite(want)) and (n == 30 or np.ptp(want) > 0.)
    for name in timing.VERSIONS:
        np.testing.assert_allclose(about.compare(functions[name]()), want, rtol=0., atol=about.limit)
    if saved_timing is not None:
        for code, numbers in timing.measure(functions, n).items():
            saved_timing.append(row(case, ecc, n, code, numbers))


def small_record():
    results = []
    for ecc in (0., 0.3):
        for n in (30, 300):
            for code, numbers in timing.measure(timing.codes('rv', ecc, n), n, rounds=2).items():
                results.append(row('rv', ecc, n, code, numbers))
    return timing.record(results)


def test_record_and_report(tmp_path):
    record = small_record()
    assert record['cpu'] and record['commit'] and record['packages']['numpy'] == np.__version__
    assert (record['compiled'] is not None) == ('c' in timing.VERSIONS)
    assert all(r['ns_per_time'] > 0. for r in record['results'])
    for r in record['results']:  # with known numbers
        r.update(ns_per_time=10., scatter=1.)
        if r['code'] != 'today':
            r.update(times_faster=0.8 if r['ecc'] else 12.34, times_faster_scatter=0.1)
    file = tmp_path / 'record.json'
    file.write_text(json.dumps(record))

    text = report.table(json.loads(file.read_text()), 'numpy')
    assert '| Radial velocities | radvel | 0 | 12 | 12 |' in text
    assert '| Radial velocities | radvel | 0.3 | **0.80** | **0.80** |' in text
    script = subprocess.run([sys.executable, report.__file__, '--version', 'numpy', '--all', str(file)],
                            capture_output=True, text=True, check=True)
    assert text in script.stdout
    assert '| Radial velocities | 0.3 | 300 | engine (NumPy) | 10 ± 1.0 | 0.80 ± 0.10 |' in script.stdout


def test_records_are_not_overwritten(tmp_path, request):
    kept = tmp_path / 'record.json'
    kept.write_text('{}')
    run = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--save-timing', str(kept), __file__],
                         capture_output=True, text=True, cwd=str(request.config.rootpath))
    assert run.returncode == pytest.ExitCode.USAGE_ERROR and 'not overwritten' in run.stderr
    assert kept.read_text() == '{}'
