"""Automated browser test of the GAMMA-Band page.

Drives the real page in headless Chromium (Playwright) and checks, for every
example on every tab, that nothing breaks or overlaps:

* no JavaScript errors and no failed solves;
* every visible plot is drawn, and no two pieces of plot text (tick labels,
  axis titles, legend entries, annotations) overlap or spill outside the plot;
* the stacked depth plots share the same left and right margins (aligned axes);
* no NaN / undefined / Infinity is shown, and nothing makes the page scroll sideways;
* the stack panel and the tab panel do not overlap.

Workflows: edit then undo and redo; save then reopen; every CSV export and the
PNG/SVG buttons; a parameter sweep with every output; surface states,
depletion overlay, Si/Ge strain and the plot options; stack editing; every
material on the Materials tab. Browser zoom from 80 % to 150 % on every tab.

Run:   python -m pytest tests/browser -q          (about 3-4 minutes)
Needs: pip install pytest playwright  and  python -m playwright install chromium
       (skipped automatically when Playwright is missing).

By default the page talks to the Python engine through a small local server
(server.py + pyodide_stub.js), so no internet connection is needed and the test
checks the same Python code the unit tests check. Set GAMMA_REAL_PYODIDE=1 to
load the real Pyodide and Plotly from the CDN instead (slower; needs internet).
GAMMA_CHROME=/path/to/chrome picks the browser binary.
"""
import csv
import io
import json
import math
import os
import re

import pytest

pw = pytest.importorskip("playwright.sync_api")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
REAL = os.environ.get("GAMMA_REAL_PYODIDE") == "1"
TABS = ["bands", "sweep", "layers", "materials", "about"]
EXAMPLES = sorted(f for f in os.listdir(os.path.join(ROOT, "examples")) if f.endswith(".band.json"))
ZOOMS = [0.8, 0.9, 1.0, 1.1, 1.25, 1.5]
ZOOM_EXAMPLES = ["si_pn_junction.band.json", "ingan_mqw_led_cplane.band.json", "si_mos_inversion.band.json",
                 "si_sige_strained_si_modfet.band.json"]
BASE_W, BASE_H = 1280, 800


def _plotly_js():
    try:
        import plotly
        p = os.path.join(os.path.dirname(plotly.__file__), "package_data", "plotly.min.js")
        return p if os.path.exists(p) else None
    except ImportError:
        return None


# Runs in the page: returns a list of problems in what is visible now.
CHECK_JS = r"""
(opts) => {
  const out = [];
  const vis = (e) => { const r = e.getBoundingClientRect(); return e.offsetParent !== null && r.width > 0 && r.height > 0; };
  const R = (e) => e.getBoundingClientRect();
  const inter = (a, b, tol) => Math.min(a.right, b.right) - Math.max(a.left, b.left) > tol && Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top) > tol;
  const tab = document.querySelector(".tab.active");
  // plots
  for (const el of tab.querySelectorAll(".js-plotly-plot, .plot")) {
    if (!vis(el)) continue;
    const id = el.id || "(plot)";
    if (!el._fullLayout || !el.querySelector(".main-svg")) { if (!opts.allowEmpty || !opts.allowEmpty.includes(id)) out.push(`${id}: not drawn`); continue; }
    if (!el.data || !el.data.length) { out.push(`${id}: no traces`); continue; }
    const box = R(el);
    const sel = ".xtick text, .ytick text, .y2tick text, .x2tick text, .g-xtitle text, .g-ytitle text, .g-y2title text, .legendtext, .annotation-text";
    const texts = [...el.querySelectorAll(sel)].filter((t) => t.textContent.trim() && !t.closest(".hoverlayer"))
      .map((t) => ({ t, r: R(t), s: t.textContent.trim().slice(0, 30) })).filter((o) => o.r.width > 0 && o.r.height > 0);
    for (const o of texts) {
      if (o.r.left < box.left - 2 || o.r.right > box.right + 2 || o.r.top < box.top - 2 || o.r.bottom > box.bottom + 2)
        out.push(`${id}: text "${o.s}" spills outside the plot`);
    }
    for (let i = 0; i < texts.length; i++) for (let j = i + 1; j < texts.length; j++)
      if (inter(texts[i].r, texts[j].r, 1)) out.push(`${id}: "${texts[i].s}" overlaps "${texts[j].s}"`);
    for (const t of el.querySelectorAll(".xtick text, .ytick text, .y2tick text"))
      if (/NaN|undefined|Infinity/.test(t.textContent)) out.push(`${id}: bad tick "${t.textContent}"`);
  }
  // aligned stacked depth plots
  const sync = ["plot-bands", "plot-pot", "plot-field", "plot-rho", "plot-carriers"].map((i) => document.getElementById(i)).filter((e) => e && vis(e) && e._fullLayout);
  if (sync.length > 1) {
    const l = sync.map((e) => e._fullLayout._size.l), r = sync.map((e) => e._fullLayout._size.r);
    if (Math.max(...l) - Math.min(...l) > 1.5 || Math.max(...r) - Math.min(...r) > 1.5) out.push(`depth plots not aligned: l=${l.map(Math.round)} r=${r.map(Math.round)}`);
    const xs = sync.map((e) => R(e.querySelector(".nsewdrag") || e).left);
    if (Math.max(...xs) - Math.min(...xs) > 2) out.push(`depth plot areas start at different x: ${xs.map(Math.round)}`);
  }
  // shown text
  const shown = [tab, document.getElementById("stack"), document.getElementById("props"), document.querySelector("header")].filter(Boolean).map((e) => e.innerText).join("\n");
  const m = shown.match(/.{0,40}\b(NaN|undefined|Infinity)\b.{0,20}/);
  if (m) out.push(`shown text contains ${m[1]}: "${m[0].trim()}"`);
  // sideways overflow and overlap of the two panels
  const de = document.documentElement;
  if (de.scrollWidth > de.clientWidth + 1) out.push(`page scrolls sideways (${de.scrollWidth} > ${de.clientWidth})`);
  for (const c of tab.querySelectorAll(".card, .plot-opts, .kpis"))
    if (vis(c) && c.scrollWidth > c.clientWidth + 2) out.push(`${c.className} ${c.id || ""} overflows sideways (${c.scrollWidth} > ${c.clientWidth})`);
  const L = document.querySelector("section.left"), Rt = document.querySelector("section.right");
  if (L && Rt && inter(R(L), R(Rt), 1)) out.push("stack panel overlaps the tab panel");
  const st = document.getElementById("status");
  if (st && st.classList.contains("err")) out.push(`solver error: ${st.textContent}`);
  return out;
}
"""


@pytest.fixture(scope="module")
def server():
    import server as srvmod
    srv, port = srvmod.start(0)
    yield f"http://127.0.0.1:{port}"
    srv.shutdown()


@pytest.fixture(scope="module")
def browser():
    with pw.sync_playwright() as p:
        exe = os.environ.get("GAMMA_CHROME")
        try:
            b = p.chromium.launch(executable_path=exe) if exe else p.chromium.launch()
        except Exception as e:  # no browser installed
            pytest.skip(f"Chromium not available: {e}")
        yield b
        b.close()


class App:
    """A page with the app loaded, plus helpers."""

    def __init__(self, browser, base, w=BASE_W, h=BASE_H):
        self.ctx = browser.new_context(viewport={"width": w, "height": h}, accept_downloads=True)
        self.pg = self.ctx.new_page()
        self.errors = []
        self.pg.on("pageerror", lambda e: self.errors.append(f"page error: {e}"))
        self.pg.on("console", self._console)
        if not REAL:
            self.pg.route("**/pyodide.js", lambda r: r.fulfill(path=os.path.join(HERE, "pyodide_stub.js"), content_type="text/javascript"))
            pj = _plotly_js()
            if pj:
                self.pg.route("**/plotly.min.js", lambda r: r.fulfill(path=pj, content_type="text/javascript"))
            self.pg.route("**/fonts.googleapis.com/**", lambda r: r.abort())
            self.pg.route("**/fonts.gstatic.com/**", lambda r: r.abort())
        self.pg.goto(base + "/index.html")
        self.pg.wait_for_function("document.querySelector('#loading').classList.contains('hidden')", timeout=180000)
        self.settle_solve()

    def _console(self, m):
        if m.type != "error":
            return
        url = (m.location or {}).get("url", "")
        if not REAL and "Failed to load resource" in m.text and ("fonts." in url or not url):
            return      # web fonts are blocked on purpose in the offline test
        self.errors.append(f"console error: {m.text} {url}")

    def close(self):
        self.ctx.close()

    # -- waiting
    def mark(self):
        self.pg.evaluate("window.__res = S.res")

    def wait_solved(self, timeout=60000):
        self.pg.wait_for_function("S.res && S.res !== window.__res", timeout=timeout)
        self.pg.wait_for_timeout(450)      # plots render, then the margin alignment runs (120 + 250 ms)

    def settle_solve(self):
        self.pg.wait_for_function("!!S.res", timeout=60000)
        self.pg.wait_for_timeout(450)

    def do(self, js, solve=True):
        """Run js in the page; if solve, wait for the re-solve it triggers."""
        if solve:
            self.mark()
        self.pg.evaluate(js)
        if solve:
            self.wait_solved()

    def load(self, ex):
        self.mark()
        self.pg.evaluate(f"loadExample('{ex}')")
        self.wait_solved()

    def tab(self, name):
        self.pg.click(f"#tabs button[data-tab={name}]")
        self.pg.wait_for_timeout(350 if name in ("bands", "materials") else 120)

    def check(self, where, allow_empty=()):
        probs = self.pg.evaluate(CHECK_JS, {"allowEmpty": list(allow_empty)})
        return [f"{where}: {p}" for p in probs]

    def select_layer(self, path):
        """Select a stack item (switches the stack panel to the list view)."""
        if not self.pg.is_visible(f'#stack .row[data-path="{path}"]'):
            self.pg.click("#view-seg button[data-view=list]")
        self.pg.click(f'#stack .row[data-path="{path}"]')

    def summary(self):
        return self.pg.evaluate("S.res.summary")

    def download(self, click):
        with self.pg.expect_download() as d:
            click()
        path = d.value.path()
        with open(path, encoding="utf-8") as f:
            return d.value.suggested_filename, f.read()

    def run_sweep(self, steps=5, param=None):
        if param:
            self.pg.select_option("#sw-param", param)
        self.pg.fill("#sw-steps", str(steps))
        self.pg.click("#sw-run")
        self.pg.wait_for_function("!SW.running && SW.data", timeout=180000)
        self.pg.wait_for_timeout(300)


@pytest.fixture()
def app(browser, server):
    a = App(browser, server)
    yield a
    a.close()


def _close(a, b, rel=1e-6):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=rel, abs_tol=1e-12)
    return a == b


def _same_summary(s1, s2, rel=1e-6):
    keys = [k for k in s1 if isinstance(s1[k], (int, float)) and k not in ("iterations",)]
    return [k for k in keys if not _close(s1[k], s2.get(k), rel)]


def _check_csv(name, text):
    """A CSV export: one or more tables separated by blank lines, each with a header."""
    probs = []
    if re.search(r"\b(NaN|undefined|null)\b", text):
        probs.append(f"{name}: contains NaN/undefined/null")
    tables = [t for t in re.split(r"\n\s*\n", text.strip()) if t.strip()]
    for k, t in enumerate(tables):
        rows = [r for r in csv.reader(io.StringIO(t)) if r and not r[0].startswith("#")]
        if len(rows) < 2:
            probs.append(f"{name}, table {k + 1}: no data rows")
        widths = {len(r) for r in rows}
        if len(widths) > 1:
            probs.append(f"{name}, table {k + 1}: rows have different numbers of columns {sorted(widths)}")
    return probs


# ---------------------------------------------------------------------------------------- tests

def test_every_example_every_tab(app):
    """Load each example, visit every tab, and check plots, text and layout."""
    probs = []
    for ex in EXAMPLES:
        app.load(ex)
        s = app.summary()
        if not s.get("converged"):
            probs.append(f"{ex}: solver did not converge")
        for t in TABS:
            app.tab(t)
            if t == "sweep":
                app.run_sweep(steps=4)
                for out in app.pg.eval_on_selector_all("#sw-out option", "os => os.map(o => o.value)"):
                    app.pg.select_option("#sw-out", out)
                    app.pg.wait_for_timeout(60)
                    probs += app.check(f"{ex} / sweep / {out}")
            else:
                probs += app.check(f"{ex} / {t}")
        app.tab("bands")
    probs += app.errors
    assert not probs, "\n".join(probs)


def test_zoom_levels(browser, server):
    """Browser zoom 80-150 % (same window, larger or smaller CSS pixels) on every tab."""
    probs = []
    for z in ZOOMS:
        a = App(browser, server, w=round(BASE_W / z), h=round(BASE_H / z))
        try:
            for ex in ZOOM_EXAMPLES:
                a.load(ex)
                for t in TABS:
                    a.tab(t)
                    if t == "sweep":
                        a.run_sweep(steps=4)
                    probs += a.check(f"zoom {round(z * 100)}% / {ex} / {t}")
            probs += [f"zoom {round(z * 100)}%: {e}" for e in a.errors]
        finally:
            a.close()
    assert not probs, "\n".join(probs)


def test_edit_undo_redo(app):
    app.load("si_pn_junction.band.json")
    d0 = app.pg.evaluate("JSON.stringify(S.design)")
    s0 = app.summary()
    app.select_layer(0)
    t0 = app.pg.evaluate("S.design.stack[0].thickness")
    app.mark()
    inp = app.pg.locator('#props input[data-f=thickness]')
    inp.fill(str(t0 / 4))
    inp.press("Tab")              # commits the value (change event), as a user would
    app.wait_solved()
    assert app.pg.evaluate("S.design.stack[0].thickness") == pytest.approx(t0 / 4)
    # the arrows step the thickness by whole nanometres
    assert inp.get_attribute("step") == "1" and app.pg.evaluate("(() => { const e = document.createElement('input'); e.type = 'number'; e.min = 0; e.step = 1; e.value = 3; e.stepUp(); return e.value; })()") == "4"
    s1 = app.summary()
    assert _same_summary(s0, s1), "editing the thickness did not change the result"
    app.mark(); app.pg.click("#btn-undo"); app.wait_solved()
    assert app.pg.evaluate("JSON.stringify(S.design)") == d0
    assert not _same_summary(s0, app.summary())
    app.mark(); app.pg.click("#btn-redo"); app.wait_solved()
    assert app.pg.evaluate("S.design.stack[0].thickness") == pytest.approx(t0 / 4)
    # the arrows step the thickness by whole nanometres
    assert inp.get_attribute("step") == "1" and app.pg.evaluate("(() => { const e = document.createElement('input'); e.type = 'number'; e.min = 0; e.step = 1; e.value = 3; e.stepUp(); return e.value; })()") == "4"
    assert not _same_summary(s1, app.summary())
    # keyboard shortcuts
    app.pg.click("#tabs button[data-tab=bands]")
    app.mark(); app.pg.keyboard.press("Control+z"); app.wait_solved()
    assert app.pg.evaluate("JSON.stringify(S.design)") == d0
    app.mark(); app.pg.keyboard.press("Control+Shift+z"); app.wait_solved()
    assert app.pg.evaluate("S.design.stack[0].thickness") == pytest.approx(t0 / 4)
    # the arrows step the thickness by whole nanometres
    assert inp.get_attribute("step") == "1" and app.pg.evaluate("(() => { const e = document.createElement('input'); e.type = 'number'; e.min = 0; e.step = 1; e.value = 3; e.stepUp(); return e.value; })()") == "4"
    assert not app.errors, app.errors


def test_save_and_reopen(app, tmp_path):
    app.load("ingan_mqw_led_cplane.band.json")
    s0 = app.summary()
    d0 = app.pg.evaluate("S.design")

    def save():
        app.pg.click("[data-menu=file]") if app.pg.locator("[data-menu=file]").count() else None
        app.pg.evaluate("act('save')")
    name, text = app.download(save)
    assert name.endswith(".band.json")
    saved = json.loads(text)
    assert saved["app"] == "GAMMA-Band"
    f = tmp_path / name
    f.write_text(text, encoding="utf-8")
    app.load("si_pn_junction.band.json")
    app.mark()
    app.pg.set_input_files("#file-input", str(f))
    app.wait_solved()
    d1 = app.pg.evaluate("S.design")
    for k in ("app", "version"):
        d1.pop(k, None); d0.pop(k, None)
    assert d1 == d0
    assert not _same_summary(s0, app.summary())
    probs = app.check("reopened design")
    assert not probs and not app.errors, probs + app.errors


def _view_tools(app, pid):
    """Zoom in, Pan/Zoom mode, Reset and double-click on one plot: Reset and double-click return to the drawn view."""
    card = app.pg.locator(f".card:has(#{pid})").first
    rng = lambda: app.pg.evaluate(f"(() => {{ const L = document.getElementById('{pid}')._fullLayout; return ['xaxis', 'yaxis'].map(a => L[a].range.map(v => +(+v).toPrecision(6))); }})()")
    probs = []
    r0 = rng()
    for how in ("reset", "dblclick"):
        card.locator("[data-pb=in]").click(); app.pg.wait_for_timeout(250)
        if rng() == r0:
            probs.append(f"{pid}: zoom in did not change the axes")
        if how == "reset":
            card.locator("[data-pb=reset]").click()
        else:
            app.pg.dispatch_event(f"#{pid}", "dblclick")
        app.pg.wait_for_timeout(300)
        r1 = rng()   # equal to the drawn view within 0.5% of each axis span (autorange padding can shift by a pixel)
        if any(abs(a - b) > 5e-3 * abs(s[1] - s[0]) for q, s in zip(r1, r0) for a, b in zip(q, s)):
            probs.append(f"{pid}: {how} gave {rng()} instead of {r0}")
    for mode in ("pan", "zoom"):
        card.locator(f"[data-pb={mode}]").click(); app.pg.wait_for_timeout(100)
        if app.pg.evaluate(f"document.getElementById('{pid}')._fullLayout.dragmode") != mode:
            probs.append(f"{pid}: {mode} button did not set the drag mode")
    return probs


def test_exports(app):
    """Every CSV export (menu and plot bars), plus the PNG and SVG buttons."""
    probs = []
    app.load("gaas_pn_junction.band.json")
    for act in ("csv-bands", "csv-field", "csv-layers"):
        name, text = app.download(lambda: app.pg.evaluate(f"act('{act}')"))
        probs += _check_csv(f"menu {act} ({name})", text)
    for pid in ("plot-bands", "plot-pot", "plot-field", "plot-rho", "plot-carriers"):
        btn = app.pg.locator(f"#{pid}").locator("xpath=..").locator("[data-pb=csv]")
        name, text = app.download(lambda: btn.click())
        probs += _check_csv(f"{pid} CSV ({name})", text)
        probs += _view_tools(app, pid)
    for k in ("png", "svg"):
        btn = app.pg.locator("#plot-bands").locator("xpath=..").locator(f"[data-pb={k}]")
        with app.pg.expect_download() as d:
            btn.click()
        if not d.value.suggested_filename.endswith("." + k):
            probs.append(f"{k} download named {d.value.suggested_filename}")
        if os.path.getsize(d.value.path()) < 1000:
            probs.append(f"{k} download is nearly empty")
    app.tab("sweep")
    app.run_sweep(steps=6)
    btn = app.pg.locator("#plot-sweep").locator("xpath=..").locator("[data-pb=csv]")
    name, text = app.download(lambda: btn.click())
    probs += _check_csv(f"sweep CSV ({name})", text)
    probs += _view_tools(app, "plot-sweep")
    app.tab("materials")
    app.pg.select_option("#m-mat", app.pg.evaluate("Object.keys(S.mat).find(k => S.mat[k].ncomp >= 1)"))
    app.pg.wait_for_timeout(300)
    btn = app.pg.locator("#plot-mat").locator("xpath=..").locator("[data-pb=csv]")
    name, text = app.download(lambda: btn.click())
    probs += _check_csv(f"materials CSV ({name})", text)
    probs += _view_tools(app, "plot-mat")
    assert not probs and not app.errors, "\n".join(probs + app.errors)


def test_sweep_and_reset_on_load(app):
    app.load("si_mos_flatband.band.json")
    app.tab("sweep")
    app.run_sweep(steps=11, param="VG")
    data = app.pg.evaluate("SW.data")
    assert data and len(data["vals"]) == 11 and len(data["rows"]) == 11
    app.pg.select_option("#sw-out", "C")
    app.pg.wait_for_timeout(200)
    probs = app.check("MOS C-V sweep")
    # loading another structure resets the sweep tab to that structure
    app.load("ingan_mqw_led_cplane.band.json")
    assert app.pg.evaluate("SW.data") in (None, False)
    opts = app.pg.eval_on_selector_all("#sw-param option", "os => os.map(o => o.value)")
    assert "VG" not in opts, "sweep parameters still show the MOS gate voltage"
    assert not probs and not app.errors, probs + app.errors


def test_surface_states_toggle(app):
    app.load("algan_gan_hemt_surface_donors.band.json")
    assert app.pg.is_visible("#g-ss-on") and app.pg.is_checked("#g-ss-on")
    s_on = app.summary()
    assert "surface_states_sigma" in s_on
    app.mark(); app.pg.uncheck("#g-ss-on"); app.wait_solved()
    s_off = app.summary()
    assert "surface_states_sigma" not in s_off
    assert _same_summary(s_on, s_off), "turning surface states off changed nothing"
    for model in ("acceptor", "dit", "donor"):
        app.mark(); app.pg.check("#g-ss-on") if not app.pg.is_checked("#g-ss-on") else None
        app.pg.select_option("#g-ss-model", model); app.wait_solved()
        probs = app.check(f"surface states {model}")
        assert not probs, probs
    assert not _same_summary(s_on, app.summary(), rel=1e-4)
    assert not app.errors, app.errors


def test_depletion_overlay(app):
    app.load("si_pn_junction.band.json")
    assert app.pg.is_visible("#o-dep-l")
    app.pg.check("#o-dep")
    app.pg.wait_for_timeout(600)
    n = app.pg.evaluate("""['plot-bands','plot-pot','plot-field','plot-rho','plot-carriers']
        .map(i => document.getElementById(i).data.filter(t => t.line && t.line.dash === 'dash').length)""")
    assert all(k > 0 for k in n), f"dashed depletion traces per plot: {n}"
    assert app.pg.is_visible("#dep-note")
    probs = app.check("depletion overlay on")
    app.load("algan_gan_hemt.band.json")
    assert not app.pg.is_visible("#o-dep-l"), "depletion toggle shown for a HEMT"
    assert not app.pg.is_visible("#dep-note")
    app.load("gaas_schottky.band.json")
    assert app.pg.is_visible("#o-dep-l")
    app.pg.uncheck("#o-dep")
    assert not probs and not app.errors, probs + app.errors


def test_sige_strain_toggle(app):
    app.load("si_sige_pmos_channel.band.json")
    assert app.pg.is_visible("#g-ivstrain") and app.pg.is_checked("#g-ivstrain")
    s_on = app.summary()
    app.mark(); app.pg.uncheck("#g-ivstrain"); app.wait_solved()
    assert _same_summary(s_on, app.summary(), rel=1e-4), "Si/Ge strain toggle changed nothing"
    app.mark(); app.pg.check("#g-ivstrain"); app.wait_solved()
    assert not _same_summary(s_on, app.summary())
    app.load("algan_gan_hemt.band.json")
    assert not app.pg.is_visible("#g-ivstrain"), "Si/Ge strain toggle shown for a nitride design"
    assert app.pg.is_visible("#g-bstrain")
    assert not app.errors, app.errors


def test_plot_options(app):
    probs = []
    app.load("ingan_mqw_led_cplane.band.json")
    for sel in ("#o-valleys", "#o-vac", "#o-shade"):
        app.pg.click(sel); app.pg.wait_for_timeout(500)
        probs += app.check(f"toggle {sel}")
        app.pg.click(sel); app.pg.wait_for_timeout(300)
    for opt in ("pot", "field", "rho", "carriers"):
        app.pg.uncheck(f"#o-{opt}"); app.pg.wait_for_timeout(400)
        probs += app.check(f"hide {opt}")
        app.pg.check(f"#o-{opt}"); app.pg.wait_for_timeout(400)
    app.pg.select_option("#o-units", "um"); app.pg.wait_for_timeout(500)
    probs += app.check("x axis in um")
    app.pg.select_option("#o-units", "nm")
    app.pg.fill("#o-xmin", "100"); app.pg.fill("#o-xmax", "200"); app.pg.press("#o-xmax", "Enter")
    app.pg.wait_for_timeout(500)
    probs += app.check("x zoom 100-200 nm")
    # zoom buttons and double-click reset on a plot bar
    bar = app.pg.locator("#plot-bands").locator("xpath=..")
    for k in ("in", "out", "reset"):
        bar.locator(f"[data-pb={k}]").click(); app.pg.wait_for_timeout(250)
    probs += app.check("plot bar zoom")
    app.load("si_mos_inversion.band.json")
    app.pg.check("#o-valleys"); app.pg.wait_for_timeout(500)
    probs += app.check("MOS all valleys")
    assert not probs and not app.errors, "\n".join(probs + app.errors)


def test_stack_editing(app):
    probs = []
    app.load("ingan_mqw_led_cplane.band.json")
    for view in ("list", "diagram"):
        app.pg.click(f"#view-seg button[data-view={view}]"); app.pg.wait_for_timeout(300)
        probs += app.check(f"stack view {view}")
    app.pg.click("#view-seg button[data-view=list]")
    app.select_layer(0)
    n0 = app.pg.evaluate("S.design.stack.length")
    for a in ("add-layer", "dup", "down", "up", "add-group", "del"):
        app.mark(); app.pg.click(f".stack-tools [data-act={a}]"); app.wait_solved()
        probs += app.check(f"stack {a}")
    app.select_layer(0)
    app.mark(); app.pg.click(".stack-tools [data-act=del]"); app.wait_solved()
    assert app.pg.evaluate("S.design.stack.length") == n0 + 1   # +layer +dup +group -del -del
    # change a layer's material and doping through the property editor
    app.select_layer(1)
    app.mark(); app.pg.select_option('#props select[data-f=doping_type]', "n"); app.wait_solved()
    probs += app.check("doping type changed")
    # new empty design
    app.mark(); app.pg.evaluate("act('new')"); app.pg.wait_for_timeout(800)
    probs += app.check("new design", allow_empty=("plot-bands", "plot-pot", "plot-field", "plot-rho", "plot-carriers"))
    assert not probs and not app.errors, "\n".join(probs + app.errors)


def test_every_material(app):
    """Materials tab: every material, every plot kind."""
    probs = []
    app.tab("materials")
    mats = app.pg.eval_on_selector_all("#m-mat option", "os => os.map(o => o.value)")
    assert len(mats) > 20
    shows = app.pg.eval_on_selector_all("#m-show option", "os => os.map(o => o.value)")
    for m in mats:
        app.pg.select_option("#m-mat", m)
        for s in shows:
            if not app.pg.is_visible("#m-show"):
                break
            app.pg.select_option("#m-show", s)
            app.pg.wait_for_timeout(80)
            probs += app.check(f"material {m} / {s}")
    assert not probs and not app.errors, "\n".join(probs + app.errors)


def test_checker_catches_problems(app):
    """The checks above must fail on a broken page: make one on purpose."""
    app.load("si_pn_junction.band.json")
    assert app.check("clean") == []
    # huge tick labels on the band plot: they overlap each other and the axis title
    app.pg.evaluate("Plotly.relayout('plot-bands', {'yaxis.tickfont.size': 60, 'yaxis.automargin': false, 'margin.l': 20})")
    app.pg.wait_for_timeout(300)
    probs = app.check("broken")
    assert any("overlaps" in p or "spills" in p for p in probs), probs
    assert any("not aligned" in p or "different x" in p for p in probs), probs
    app.pg.evaluate("document.querySelector('#kpis').insertAdjacentHTML('beforeend', '<div>NaN</div>')")
    assert any("NaN" in p for p in app.check("NaN shown")), "NaN in the page was not caught"


def test_quantum_toggle(app):
    """Schrodinger-Poisson on and off: states card, wavefunction traces, sweep outputs, manual region."""
    app.load("ingan_mqw_led_cplane.band.json")
    s0 = app.summary()
    assert app.pg.is_visible("#g-q-on") and not app.pg.is_checked("#g-q-on")
    assert not app.pg.is_visible("#card-q") and not app.pg.is_visible("#o-wf-l")
    app.mark(); app.pg.check("#g-q-on"); app.wait_solved()
    s1 = app.summary()
    assert s1["quantum"]["converged"] and 2.5 < s1["quantum"]["transition"] < 3.0
    assert app.pg.is_visible("#card-q") and app.pg.is_visible("#o-wf-l")
    assert app.pg.locator("#qstates table").count() == 2
    nwf = app.pg.evaluate("document.getElementById('plot-bands').data.filter(t => (t.legendgroup || '').startsWith('wf')).length")
    assert nwf > 10
    probs = app.check("quantum on")
    # k.p nitride holes: shown for nitrides, re-solves, three hole bands
    assert app.pg.is_visible("#g-q-kp")
    app.mark(); app.pg.check("#g-q-kp"); app.wait_solved()
    assert app.pg.evaluate("S.design.quantum.hole_kp") is True
    assert 2.5 < app.summary()["quantum"]["transition"] < 3.0
    probs += app.check("k.p holes on")
    app.mark(); app.pg.uncheck("#g-q-kp"); app.wait_solved()
    app.pg.uncheck("#o-wf"); app.pg.wait_for_timeout(400)
    assert app.pg.evaluate("document.getElementById('plot-bands').data.filter(t => (t.legendgroup || '').startsWith('wf')).length") == 0
    app.pg.check("#o-wf"); app.pg.wait_for_timeout(300)
    # sweep offers the transition energy
    app.tab("sweep")
    app.run_sweep(steps=3)
    opts = app.pg.eval_on_selector_all("#sw-out option", "os => os.map(o => o.value)")
    assert "qT" in opts and "qO" in opts
    app.pg.select_option("#sw-out", "qT"); app.pg.wait_for_timeout(200)
    probs += app.check("sweep of the transition energy")
    app.tab("bands")
    # manual region
    app.mark(); app.pg.select_option("#g-q-region", "manual"); app.wait_solved()
    assert app.pg.is_visible("#g-q-x0")
    app.mark(); app.pg.fill("#g-q-x1", "160"); app.pg.press("#g-q-x1", "Tab"); app.wait_solved()
    assert app.pg.evaluate("S.res.bands.quantum.regions.length") == 1
    # off again: the classical result comes back exactly
    app.mark(); app.pg.uncheck("#g-q-on"); app.wait_solved()
    assert not _same_summary(s0, app.summary())
    assert not app.pg.is_visible("#card-q")
    assert not probs and not app.errors, "\n".join(probs + app.errors)


WF_VIS = "document.getElementById('plot-bands').data.filter(t => t.legend === 'legend2' && t.showlegend !== false && t.visible === true).length"


def test_wavefunction_toggles(app, tmp_path):
    """Each quantum state can be hidden/shown from the states table and the plot legend; the choice survives a re-solve."""
    app.load("inp_ingaas_inalas_hemt.band.json")
    app.mark(); app.pg.check("#g-q-on"); app.wait_solved()
    n = app.pg.locator("#qstates .wf-cb").count()
    assert n >= 4 and app.pg.evaluate(WF_VIS) == n
    # a tick in the table hides one state
    app.pg.locator("#qstates .wf-cb").first.uncheck(); app.pg.wait_for_timeout(300)
    assert app.pg.evaluate(WF_VIS) == n - 1
    # quick buttons
    app.pg.click("#qstates [data-wf=none]"); app.pg.wait_for_timeout(300)
    assert app.pg.evaluate(WF_VIS) == 0 and app.pg.locator("#qstates .wf-cb:checked").count() == 0
    app.pg.click("#qstates [data-wf=e]"); app.pg.wait_for_timeout(300)
    ne = app.pg.evaluate("S.res.bands.quantum.states.filter(s => s.kind === 'e').length")
    assert 0 < ne < n and app.pg.evaluate(WF_VIS) == ne
    app.pg.click("#qstates [data-wf=all]"); app.pg.wait_for_timeout(300)
    assert app.pg.evaluate(WF_VIS) == n
    # legend: click hides, double-click shows one state alone, double-click again shows all
    app.pg.wait_for_timeout(800)
    geo = "(() => { const L = document.getElementById('plot-bands')._fullLayout; return [L._size.l, L._size.w, ...L.yaxis.range, ...L.xaxis.range].map(v => +v.toFixed(3)); })()"
    g0 = app.pg.evaluate(geo)
    track = """(() => { window._geo = new Set(); const f = () => { const L = document.getElementById('plot-bands')._fullLayout;
        window._geo.add([L._size.l, L._size.w].map(v => v.toFixed(1)).join()); if (performance.now() < window._geoEnd) requestAnimationFrame(f); };
        window._geoEnd = performance.now() + 1200; f(); })()"""
    item = app.pg.locator("#plot-bands g.legend2 g.traces").nth(1)
    app.pg.evaluate(track); item.click(); app.pg.wait_for_timeout(1300)
    assert app.pg.evaluate("window._geo.size") == 1, "the plot jumped sideways while redrawing"
    assert app.pg.evaluate(WF_VIS) == n - 1 and app.pg.locator("#qstates .wf-cb:checked").count() == n - 1
    assert app.pg.evaluate(geo) == g0, "the plot moved when a state was hidden"
    # a human double-click (about 150 ms between clicks) shows one state alone
    item = app.pg.locator("#plot-bands g.legend2 g.traces").nth(2)
    app.pg.evaluate(track)
    item.click(); app.pg.wait_for_timeout(350); app.pg.locator("#plot-bands g.legend2 g.traces").nth(2).click(); app.pg.wait_for_timeout(1300)
    assert app.pg.evaluate("window._geo.size") == 1, "the plot jumped sideways while redrawing"
    assert app.pg.evaluate(WF_VIS) == 1
    assert app.pg.evaluate(geo) == g0, "the plot moved when one state was shown alone"
    # a tick in the table must not move the plot either
    app.pg.locator("#qstates .wf-cb").nth(0).check(); app.pg.wait_for_timeout(800)
    assert app.pg.evaluate(geo) == g0
    app.pg.locator("#qstates .wf-cb").nth(0).uncheck(); app.pg.wait_for_timeout(500)
    assert app.pg.evaluate(WF_VIS) == 1
    # survives a re-solve (temperature change)
    app.mark(); app.pg.fill("#g-temp", "310"); app.pg.press("#g-temp", "Tab"); app.wait_solved()
    assert app.pg.evaluate(WF_VIS) == 1
    app.pg.locator("#plot-bands g.legend2 g.traces").nth(2).dblclick(); app.pg.wait_for_timeout(900)   # fast double-click: all back
    assert app.pg.evaluate(WF_VIS) == app.pg.locator("#qstates .wf-cb").count()
    # "Show all states" by the plot
    app.pg.click("#qstates [data-wf=none]"); app.pg.wait_for_timeout(300)
    assert app.pg.evaluate(WF_VIS) == 0 and app.pg.is_visible("#wf-all")
    app.pg.click("#wf-all"); app.pg.wait_for_timeout(300)
    assert app.pg.evaluate(WF_VIS) == app.pg.locator("#qstates .wf-cb").count()
    # SVG export: the state legend only when asked for
    btn = app.pg.locator("#plot-bands").locator("xpath=..").locator("[data-pb=svg]")
    _, svg = app.download(lambda: btn.click())
    assert "Wavefunctions" not in svg and "E<" not in svg[:0]
    app.pg.check("#wf-export")
    _, svg2 = app.download(lambda: btn.click())
    assert "Wavefunctions" in svg2
    app.pg.uncheck("#wf-export")
    probs = app.check("wavefunction toggles")
    # a new structure shows every state again
    app.pg.click("#qstates [data-wf=none]"); app.pg.wait_for_timeout(300)
    app.load("ingan_mqw_led_cplane.band.json")
    app.mark(); app.pg.check("#g-q-on"); app.wait_solved()
    assert app.pg.evaluate(WF_VIS) == app.pg.locator("#qstates .wf-cb").count() > 0
    app.pg.locator("#plot-bands").screenshot(path=str(tmp_path / "wf.png"))
    assert not probs and not app.errors, "\n".join(probs + app.errors)


def test_every_example_with_quantum(app):
    """Every example with Schrodinger-Poisson on: converges, plots and the states table stay clean."""
    probs = []
    for ex in EXAMPLES:
        app.load(ex)
        app.mark(); app.pg.check("#g-q-on"); app.wait_solved()
        q = app.summary().get("quantum")
        if not q or not q["converged"]:
            probs.append(f"{ex}: Schrodinger-Poisson did not converge")
        probs += app.check(f"{ex} / quantum")
    assert not probs and not app.errors, "\n".join(probs + app.errors)


def test_shear_convention(app):
    """The e15 shear-term option changes semipolar fields only, and is saved with the design."""
    app.load("ingan_mqw_led_semipolar.band.json")
    assert app.pg.is_visible("#g-shear") and app.pg.input_value("#g-shear") == "textbook"
    fy = "document.getElementById('plot-field').data[0].y.slice()"
    f0 = app.pg.evaluate(fy)
    app.mark(); app.pg.select_option("#g-shear", "romanov2006"); app.wait_solved()
    assert app.pg.evaluate("S.design.polarization.shear") == "romanov2006"
    f1 = app.pg.evaluate(fy)
    assert len(f1) == len(f0) and max(abs(a - b) for a, b in zip(f0, f1)) > 0.1 * max(abs(v) for v in f0)
    probs = app.check("Romanov 2006 shear term")
    app.mark(); app.pg.select_option("#g-shear", "textbook"); app.wait_solved()
    f2 = app.pg.evaluate(fy)
    assert max(abs(a - b) for a, b in zip(f0, f2)) < 1e-6 * max(abs(v) for v in f0)
    # the plots stay put when a setting changes the warnings or the data range
    pos = """() => ['plot-bands', 'plot-field', 'plot-carriers', 'plot-rho'].map(id => { const r = document.querySelector('#' + id + ' .nsewdrag').getBoundingClientRect(); return [r.top, r.left, r.width, r.height].map(Math.round); })"""
    p0 = app.pg.evaluate(pos)
    for sel, v in (("#g-polset", "karpov2007"), ("#g-shear", "romanov2006"), ("#g-cbstrain", "hydrostatic"),
                   ("#g-polset", "prodhomme2013"), ("#g-cbstrain", "yan2014"), ("#g-cbstrain", "cc1996"), ("#g-cbstrain", "vm2003")):
        app.mark(); app.pg.select_option(sel, v); app.wait_solved()
        assert app.pg.evaluate(pos) == p0, f"plots moved after {sel} = {v}"
    app.mark(); app.pg.select_option("#g-polset", "karpov2007"); app.wait_solved()     # this set warns on tilted planes
    assert app.pg.is_visible("#warnings") and not app.pg.evaluate("document.getElementById('warnings').classList.contains('none')")
    app.pg.click("#warnings"); app.pg.wait_for_timeout(100)
    assert app.pg.evaluate("document.getElementById('warnings').classList.contains('open')")
    assert not probs, probs


def test_bias_tab(app):
    """Bias tab: run an I-V sweep on the GaAs diode, pick a point, export, edit a transport parameter, and reset."""
    app.load("gaas_pn_junction.band.json")
    app.tab("bias")
    app.pg.fill("#bi-from", "0"); app.pg.fill("#bi-to", "1.0"); app.pg.fill("#bi-step", "0.1")
    app.pg.click("#bi-run")
    app.pg.wait_for_function("!BI.running && BI.pts.length > 0", timeout=180000)
    app.pg.wait_for_timeout(300)
    J = app.pg.evaluate("BI.pts.map(p => p.J)")
    assert len(J) == 11 and J[0] == 0 and all(b > a for a, b in zip(J[1:], J[2:])) and J[-1] > 1e-3
    probs = app.check("bias tab")
    # a range across 0 V runs out from 0 V both ways; the current limit stops only the side that reaches it
    app.pg.fill("#bi-from", "-0.3"); app.pg.fill("#bi-to", "1.0"); app.pg.fill("#bi-jmax", "1e-6")
    app.pg.click("#bi-run")
    app.pg.wait_for_function("!BI.running && BI.pts.length > 0", timeout=180000)
    V2 = app.pg.evaluate("BI.pts.map(p => p.V)")
    assert V2 == sorted(V2) and V2[:4] == [-0.3, -0.2, -0.1, 0] and V2[-1] < 1.0, V2
    assert "Stopped: |J| >" in app.pg.text_content("#bi-status")
    app.pg.fill("#bi-from", "0"); app.pg.fill("#bi-jmax", "10000")
    app.pg.click("#bi-run")
    app.pg.wait_for_function("!BI.running && BI.pts.length === 11", timeout=180000)
    # linear J: legend sits in the top-left corner, away from the steep forward-bias current
    app.pg.uncheck("#bi-log"); app.pg.wait_for_timeout(300)
    assert app.pg.evaluate("document.getElementById('plot-iv').layout.legend.xanchor") == "left"
    app.pg.check("#bi-log"); app.pg.wait_for_timeout(300)
    # choose the 0.5 V point
    app.pg.evaluate("BI.sel = 5; biPlot()")
    app.pg.wait_for_timeout(200)
    ann = app.pg.evaluate("document.getElementById('plot-bias-bands').layout.annotations.map(a => a.text).join(' ')")
    assert "V = 0.5 V" in ann, ann
    name, text = app.download(lambda: app.pg.click("#plot-iv ~ * [data-pb=csv], .card:has(#plot-iv) [data-pb=csv]"))
    assert name.endswith("_iv.csv") and len(text.strip().splitlines()) == 12
    for pid in ("plot-iv", "plot-bias-bands", "plot-bias-carriers"):
        probs += _view_tools(app, pid)
    # transport override in the layer editor changes the current
    app.select_layer("1")
    app.pg.evaluate("document.querySelector('#props details.tr-sec').open = true")
    app.pg.fill("#props [data-f=mu_p]", "100"); app.pg.press("#props [data-f=mu_p]", "Tab")
    app.pg.wait_for_timeout(200)
    assert app.pg.evaluate("S.design.stack[1].mu_p") == 100
    app.pg.evaluate("document.querySelector('#props details.tr-sec').open = false; edClose()")   # the opened editor can cover the tabs
    app.tab("bias")
    app.pg.click("#bi-run")
    app.pg.wait_for_function("!BI.running && BI.pts.length === 11", timeout=180000)
    J2 = app.pg.evaluate("BI.pts.map(p => p.J)")
    assert J2[-1] < J[-1], "lower hole mobility should lower the diode current"
    # contact resistance: stored with the design, lowers the current, band diagram labelled with the device voltage
    app.mark(); app.pg.fill("#bi-rct", "0.001"); app.pg.press("#bi-rct", "Tab"); app.wait_solved()
    assert app.pg.evaluate("S.design.bias.rc_top") == 0.001
    app.mark(); app.pg.fill("#bi-rs", "2"); app.pg.press("#bi-rs", "Tab"); app.wait_solved()
    app.mark(); app.pg.fill("#bi-area", "1e-4"); app.pg.press("#bi-area", "Tab"); app.wait_solved()
    assert app.pg.evaluate("[S.design.bias.r_ohm, S.design.bias.area]") == [2, 1e-4]
    app.tab("bias"); app.pg.click("#bi-run")
    app.pg.wait_for_function("!BI.running && BI.pts.length === 11", timeout=180000)
    J3 = app.pg.evaluate("BI.pts.map(p => p.J)")
    assert J3[-1] < J2[-1] and app.pg.evaluate("BI.pts[10].Vd") < 1.0
    app.pg.evaluate("BI.sel = 10; biPlot()"); app.pg.wait_for_timeout(200)
    assert "device" in app.pg.evaluate("document.getElementById('plot-bias-bands').layout.annotations.map(a => a.text).join(' ')")
    app.pg.click("#tabs button[data-tab=bands]")
    for _ in range(3):
        app.mark(); app.pg.keyboard.press("Control+z"); app.wait_solved()
    assert app.pg.input_value("#bi-rs") == "" and app.pg.input_value("#bi-area") == ""
    assert app.pg.input_value("#bi-rct") == "" and not app.pg.evaluate("S.design.bias && S.design.bias.rc_top")
    # thermionic emission and tunnelling switches: stored in the design, used by the run, kept by undo
    app.load("gaas_algaas_heterojunction.band.json")
    app.tab("bias")
    assert not app.pg.is_checked("#bi-te") and not app.pg.is_checked("#bi-tun")
    app.mark(); app.pg.check("#bi-te"); app.wait_solved()
    app.mark(); app.pg.check("#bi-tun"); app.wait_solved()
    assert app.pg.evaluate("S.design.bias") == {"thermionic": True, "tunnel": True}
    app.pg.fill("#bi-from", "0"); app.pg.fill("#bi-to", "0.2"); app.pg.fill("#bi-step", "0.1")
    app.pg.click("#bi-run")
    app.pg.wait_for_function("!BI.running && BI.pts.length === 3", timeout=180000)
    app.pg.click("#tabs button[data-tab=bands]")
    app.mark(); app.pg.keyboard.press("Control+z"); app.wait_solved()
    app.tab("bias")
    assert app.pg.evaluate("S.design.bias.tunnel") is False and app.pg.is_checked("#bi-te") and not app.pg.is_checked("#bi-tun")
    # interface tunnelling: stored with the design, runs, and is restored on undo
    assert app.pg.input_value("#bi-tunm") == "full"
    app.mark(); app.pg.check("#bi-tun"); app.wait_solved()
    app.mark(); app.pg.select_option("#bi-tunm", "interface"); app.wait_solved()
    assert app.pg.evaluate("S.design.bias.tunnel_model") == "interface"
    app.pg.click("#bi-run")
    app.pg.wait_for_function("!BI.running && BI.pts.length === 3", timeout=180000)
    app.mark(); app.pg.keyboard.press("Control+z"); app.wait_solved()
    assert app.pg.input_value("#bi-tunm") == "full"
    # band-to-band: the Esaki diode example opens with the switch on; a sweep shows the peak and the negative
    # differential resistance; unticking it is stored and undone
    app.load("gaas_esaki_diode.band.json")
    app.tab("bias")
    assert app.pg.is_checked("#bi-btbt")
    app.pg.fill("#bi-from", "0"); app.pg.fill("#bi-to", "0.5"); app.pg.fill("#bi-step", "0.1")
    app.pg.click("#bi-run")
    app.pg.wait_for_function("!BI.running && BI.pts.length === 6", timeout=180000)
    Je = app.pg.evaluate("BI.pts.map(p => p.J)")
    assert Je[1] > 1e3 and Je[1] > Je[3] > Je[5], Je
    app.mark(); app.pg.uncheck("#bi-btbt"); app.wait_solved()
    assert app.pg.evaluate("S.design.bias.btbt") is False
    app.pg.click("#tabs button[data-tab=bands]")
    app.mark(); app.pg.keyboard.press("Control+z"); app.wait_solved()
    assert app.pg.is_checked("#bi-btbt")
    # a MOS structure is refused with a message, not an error
    app.load("si_mos_inversion.band.json")
    assert app.pg.evaluate("BI.pts.length") == 0
    app.tab("bias"); app.pg.click("#bi-run"); app.pg.wait_for_timeout(300)
    assert "gate" in app.pg.text_content("#toast")
    assert not probs and not app.errors, probs + app.errors


def test_conduction_band_deformation_option(app):
    """The conduction-band deformation-potential choice moves the nitride band edges, is saved with the design, and
    switching back restores the default exactly."""
    app.load("ingan_mqw_led_nonpolar.band.json")
    assert app.pg.is_visible("#g-cbstrain") and app.pg.input_value("#g-cbstrain") == "vm2003"
    ey = "document.getElementById('plot-bands').data[0].y.slice()"
    e0 = app.pg.evaluate(ey)
    app.mark(); app.pg.select_option("#g-cbstrain", "hydrostatic"); app.wait_solved()
    assert app.pg.evaluate("S.design.polarization.strain_set") == "hydrostatic"
    e1 = app.pg.evaluate(ey)
    assert len(e1) == len(e0) and max(abs(a - b) for a, b in zip(e0, e1)) > 0.01
    probs = app.check("hydrostatic conduction band")
    app.mark(); app.pg.select_option("#g-cbstrain", "yan2014"); app.wait_solved()
    assert app.pg.evaluate("S.design.polarization.strain_set") == "yan2014"
    e3 = app.pg.evaluate(ey)
    assert max(abs(a - b) for a, b in zip(e0, e3)) > 0.01
    probs += app.check("Yan 2014 strain set")
    app.mark(); app.pg.select_option("#g-cbstrain", "vm2003"); app.wait_solved()
    e2 = app.pg.evaluate(ey)
    assert max(abs(a - b) for a, b in zip(e0, e2)) < 1e-9
    assert not probs, probs
