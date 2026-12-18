"""Every engine module must be in web/app.js PY_FILES, or Pyodide can't import it."""
import json, pathlib, re

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_all_engine_modules_loaded_in_browser():
    js = (ROOT / "web" / "app.js").read_text()
    m = re.search(r"const PY_FILES = (\[.*?\]);", js)
    listed = set(json.loads(m.group(1)))
    modules = {p.name for p in (ROOT / "band_sim").glob("*.py")}
    assert modules - listed == set(), f"missing from PY_FILES: {modules - listed}"
    assert listed - modules == set(), f"PY_FILES names absent files: {listed - modules}"
