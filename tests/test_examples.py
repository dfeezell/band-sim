"""Every example design solves and converges, and every example is listed in the page."""
import glob
import json
import os

import pytest

from band_sim import api

HERE = os.path.dirname(__file__)
EX = sorted(glob.glob(os.path.join(HERE, "..", "examples", "*.band.json")))


@pytest.mark.parametrize("path", EX, ids=[os.path.basename(p) for p in EX])
def test_example_converges(path):
    with open(path) as f:
        d = json.load(f)
    r = json.loads(api.solve_equilibrium(json.dumps(d)))
    assert r["ok"], r.get("error")
    assert r["summary"]["converged"]


def test_examples_listed_in_page():
    with open(os.path.join(HERE, "..", "web", "app.js")) as f:
        js = f.read()
    for p in EX:
        assert os.path.basename(p) in js
