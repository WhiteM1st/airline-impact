"""Check the reference inventory and ATLANTIC responses against the course data.

The tests look in ./data by default. Set QAEI_DATA to use a different
input directory.
"""

import os
from pathlib import Path

import numpy as np
import pytest

from qaei.composition import Response, nox_in_emissions_file

DATA = Path(os.environ.get("QAEI_DATA", Path(__file__).resolve().parents[1] / "data"))
pytestmark = pytest.mark.skipif(not (DATA / "GC_Output").is_dir(), reason="no input data")


def test_emissions_file_total():
    # The file integrates to 28.0 Gg/yr, within 1% of the stated 28.1.
    assert nox_in_emissions_file(DATA / "Emissions" / "ATLANTIC.nc") == pytest.approx(28.1e6, rel=0.01)


def test_atlantic_response():
    r = Response(DATA, "ATLANTIC")
    assert r.ozone_burden(28.1e6) == pytest.approx(68.91e6, rel=1e-3)
    assert r.population.sum() == pytest.approx(7.35e9, rel=0.01)
    assert r.grid["area"].sum() == pytest.approx(4 * np.pi * 6.371e6 ** 2, rel=2e-3)
    o3, pm = r.exposure(28.1e6)
    assert 0 < o3 < 0.1 and 0 < pm < 0.01
