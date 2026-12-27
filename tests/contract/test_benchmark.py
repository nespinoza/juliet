"""The likelihood benchmark (benchmarks/likelihood.py) runs, and finds the same log-likelihoods in the same code. How
long they take isn't tested: that needs a quiet computer."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(not (ROOT / '.git').exists(), reason='needs the git repository')
def test_benchmark_runs_every_configuration(tmp_path):
    saved = tmp_path / 'times.json'
    run = subprocess.run([sys.executable, str(ROOT / 'benchmarks' / 'likelihood.py'), '--against', 'HEAD', '--processes', '1',
                          '--rounds', '1', '--limit', '1e9', '--save', str(saved)],
                         capture_output=True, text=True, cwd=str(tmp_path), env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
    assert run.returncode == 0, run.stderr
    times = json.loads(saved.read_text())['ms_per_call']
    assert len(times) == 2 and all(len(t) == 9 and min(t.values()) > 0 for t in times.values())
