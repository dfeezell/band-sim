"""Bias sweep with thermionic emission and tunnelling in the real browser engine (Pyodide, 32-bit numpy).

Native numpy is 64-bit and cannot show errors such as np.repeat/reduceat refusing int64 indices (v0.3.19 broke every
tunnelling sweep on the live site this way). Skipped unless PYODIDE_DIR names a local Pyodide distribution (the
version in index.html) holding the numpy wheel, and node is installed."""
import os, shutil, subprocess, pathlib, pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
DIR = os.environ.get("PYODIDE_DIR")
pytestmark = pytest.mark.skipif(not DIR or not shutil.which("node"), reason="set PYODIDE_DIR to a local Pyodide")


def test_led_sweep_with_both_switches_runs_in_pyodide():
    out = subprocess.run(["node", str(ROOT / "tests/pyodide/run_bias.mjs"), DIR, str(ROOT),
                          str(ROOT / "examples/ingan_mqw_led_cplane.band.json"), "1.0"],
                         capture_output=True, text=True, timeout=900).stdout
    assert "ERR" not in out, out
    assert "J [" in out, out


def test_nonpolar_led_both_switches_in_pyodide():
    out = subprocess.run(["node", str(ROOT / "tests/pyodide/run_bias.mjs"), DIR, str(ROOT),
                          str(ROOT / "examples/ingan_mqw_led_nonpolar.band.json"), "3.25"],
                         capture_output=True, text=True, timeout=1800).stdout
    assert "ERR" not in out, out
    assert "J [" in out, out


def test_semipolar_led_interface_tunnelling_in_pyodide():
    out = subprocess.run(["node", str(ROOT / "tests/pyodide/run_bias.mjs"), DIR, str(ROOT),
                          str(ROOT / "examples/ingan_mqw_led_semipolar.band.json"), "3.5", "interface"],
                         capture_output=True, text=True, timeout=900).stdout
    assert "ERR" not in out, out
    assert "J [" in out, out


@pytest.mark.parametrize("ex,vmax", [("gaas_esaki_diode", "0.5"), ("gan_tunnel_junction", "1.0")])
def test_band_to_band_in_pyodide(ex, vmax):
    out = subprocess.run(["node", str(ROOT / "tests/pyodide/run_bias.mjs"), DIR, str(ROOT),
                          str(ROOT / f"examples/{ex}.band.json"), vmax, "btbt"],
                         capture_output=True, text=True, timeout=900).stdout
    assert "ERR" not in out, out
    assert "J [" in out and "0.00e+00" in out, out
