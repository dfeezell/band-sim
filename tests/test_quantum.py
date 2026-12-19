"""Schrodinger-Poisson checks: the eigensolver against analytic wells, and self-consistent results against
textbook physics (Airy, BenDaniel-Duke finite well, Fang-Howard inversion layer, QCSE ordering)."""
import json
import os

import numpy as np
import pytest

from band_sim import api
from band_sim import materials as M
from band_sim.quantum import eigenstates, HB2M, regions, settings
from band_sim.structure import build
from band_sim.constants import Q, EPS0


def _ex(name, quantum=True, **q):
    with open(os.path.join(os.path.dirname(__file__), "..", "examples", name)) as fh:
        d = json.load(fh)
    if quantum:
        d["quantum"] = {"enabled": True, **q}
    return d


def solve(d):
    r = json.loads(api.solve_equilibrium(json.dumps(d)))
    assert r["ok"], r.get("trace")
    assert r["summary"]["converged"]
    return r


# --------------------------------------------------------------------------- eigensolver
def test_infinite_well():
    L, n = 10.0, 200
    w, _ = eigenstates(np.zeros(n), np.full(n, 0.067), np.full(n, L / n))
    for k in (1, 2, 3):
        assert w[k - 1] == pytest.approx(HB2M * (np.pi * k / L) ** 2 / 0.067, rel=2e-3)


def _finite_well_e1(m1, m2, V0, a):
    """Even ground state of a well of half width a with BenDaniel-Duke matching (bisection)."""
    def f(E):
        k = np.sqrt(E * m1 / HB2M); kap = np.sqrt((V0 - E) * m2 / HB2M)
        return np.tan(k * a) - (kap / m2) / (k / m1)
    lo, hi = 1e-6, min(V0, (np.pi / 2) ** 2 * HB2M / (m1 * a * a)) * (1 - 1e-9)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return lo


def test_finite_well_position_dependent_mass_nonuniform_mesh():
    m1, m2, V0 = 0.067, 0.092, 0.3
    h = np.concatenate([np.full(40, 0.5), np.full(100, 0.1), np.full(40, 0.5)])
    xc = np.cumsum(h) - h / 2
    inside = np.abs(xc - h.sum() / 2) < 5
    w, p2 = eigenstates(np.where(inside, 0, V0), np.where(inside, m1, m2), h)
    assert w[0] == pytest.approx(_finite_well_e1(m1, m2, V0, 5.0), rel=5e-3)
    assert np.sum(p2[0] * h) == pytest.approx(1.0, rel=1e-12)


def test_airy_triangular_well():
    F, m = 0.01, 0.067               # 100 kV/cm
    h = np.full(1500, 0.05)
    w, _ = eigenstates(F * (np.cumsum(h) - h / 2), np.full(1500, m), h)
    for k, a in enumerate((2.33811, 4.08795, 5.52056)):
        assert w[k] == pytest.approx((HB2M / m) ** (1 / 3) * F ** (2 / 3) * a, rel=1e-3)


# --------------------------------------------------------------------------- full app, flat bands
def test_gaas_algaas_single_well_matches_analytic():
    """Undoped Al0.3GaAs / 10 nm GaAs / Al0.3GaAs: flat bands, so e1 above the GaAs E_c is the finite-well value
    with the app's own offset and masses."""
    lay = lambda name, mat, x, t: dict(kind="layer", name=name, material=mat, x=x, y=0, thickness=t, doping_type="none", doping=0)
    d = dict(name="sqw", temperature=300, substrate=dict(material="GaAs", x=0), orientation=dict(theta=0),
             top_contact=dict(type="free"), bottom_contact=dict(type="free"),
             stack=[lay("b1", "AlGaAs", 0.3, 40), lay("w", "GaAs", 0, 10), lay("b2", "AlGaAs", 0.3, 40)],
             quantum=dict(enabled=True))
    r = solve(d)
    st = build(d)
    i_w = int(np.argmin(np.abs(st["x"] - 45)))
    # band edge in the well relative to E_F
    Ecw = [v for v in r["bands"]["Ec"]][int(np.argmin(np.abs(np.array(r["bands"]["x"]) - 45)))]
    e1 = min(s["E"] for s in r["bands"]["quantum"]["states"] if s["kind"] == "e" and s["band"] == "G")
    a = M.alloy("AlGaAs", 0.3); g = M.alloy("GaAs")
    V0 = a["valleys"][0]["E"] - g["valleys"][0]["E"]
    assert e1 - Ecw == pytest.approx(_finite_well_e1(0.067, a["valleys"][0]["m"], V0, 5.0), rel=0.02)
    hh1 = max(s["E"] for s in r["bands"]["quantum"]["states"] if s["kind"] == "h" and s["band"] == "hh")
    Evw = r["bands"]["Ev"][int(np.argmin(np.abs(np.array(r["bands"]["x"]) - 45)))]
    Vh = g["holes"][0]["E"] - a["holes"][0]["E"]
    assert Evw - hh1 == pytest.approx(_finite_well_e1(g["mhh_z"], a["mhh_z"], Vh, 5.0), rel=0.03)
    t = r["summary"]["quantum"]
    assert t["transition"] == pytest.approx(e1 - hh1, abs=1e-9)
    assert t["overlap"] > 0.95                 # symmetric flat well: e1 and hh1 nearly identical envelopes


# --------------------------------------------------------------------------- self-consistent results
def test_off_is_classical():
    a = solve(_ex("algan_gan_hemt.band.json", quantum=False))
    b = solve(_ex("algan_gan_hemt.band.json", quantum=False) | {"quantum": {"enabled": False}})
    assert a["summary"]["ns_total"] == b["summary"]["ns_total"]
    assert "quantum" not in b["bands"]


def test_hemt_2deg():
    r = solve(_ex("algan_gan_hemt.band.json"))
    q, s = r["bands"]["quantum"], r["summary"]
    assert s["quantum"]["converged"]
    # the sheet density hardly changes (it is set by the polarization charge), the distribution does
    assert s["ns_total"] == pytest.approx(s["quantum"]["ns_classical"], rel=0.02)
    e = sorted((t for t in q["states"] if t["kind"] == "e"), key=lambda t: t["E"])
    assert -0.25 < e[0]["E"] < -0.05                       # E0 below E_F at ~1e13 cm^-2
    assert e[0]["density"] > 0.6 * s["ns_total"]           # most electrons in the ground subband
    x_if = 25.0                                            # AlGaN / GaN interface
    assert 1.0 < e[0]["centroid"] - x_if < 3.5             # 2DEG centroid 1-3 nm into the GaN
    # the classical density peaks at the interface; the quantum one peaks about 1-2 nm away, and lower
    rc = solve(_ex("algan_gan_hemt.band.json", quantum=False))
    X = np.array(r["bands"]["x"])
    nq, nc = np.array(r["bands"]["n"]), np.array(rc["bands"]["n"])
    assert abs(np.array(rc["bands"]["x"])[np.argmax(nc)] - x_if) < 0.2
    assert 0.4 < X[np.argmax(nq)] - x_if < 2.5
    assert nq.max() < 0.6 * nc.max()


def test_si_inversion_layer():
    r = solve(_ex("si_mos_inversion.band.json"))
    e = [t for t in r["bands"]["quantum"]["states"] if t["kind"] == "e"]
    d2 = min((t for t in e if t["valley"] == "Δ2"), key=lambda t: t["E"])
    d4 = min((t for t in e if t["valley"] == "Δ4"), key=lambda t: t["E"])
    assert 0.03 < d4["E"] - d2["E"] < 0.09                 # the heavy m_z Delta2 ladder lies lowest
    rc = solve(_ex("si_mos_inversion.band.json", quantum=False))
    ns, nc = r["summary"]["ns_total"], rc["summary"]["ns_total"]
    assert 0.8 * nc < ns < nc                              # quantum confinement lowers the inversion charge
    # Fang-Howard average distance z = 3/b, b^3 = 12 m_z e^2 N* / (eps0 eps hbar^2), N* = N_depl + 11/32 N_inv
    tox = 5.0
    Na = 1e17 * 1e6
    W = np.sqrt(2 * 11.7 * EPS0 * 0.84 / (Q * Na))
    Nstar = Na * W + 11 / 32 * ns * 1e4
    hbar, m0 = 1.054571817e-34, 9.1093837e-31
    b = (12 * 0.916 * m0 * Q ** 2 * Nstar / (EPS0 * 11.7 * hbar ** 2)) ** (1 / 3)
    assert d2["centroid"] - tox == pytest.approx(3 / b * 1e9, rel=0.35)


def test_qcse_orientation_ordering():
    T, O = {}, {}
    for k in ("cplane", "semipolar", "nonpolar"):
        s = solve(_ex(f"ingan_mqw_led_{k}.band.json"))["summary"]["quantum"]
        T[k], O[k] = s["transition"], s["overlap"]
    assert T["cplane"] < T["semipolar"] < T["nonpolar"]        # quantum-confined Stark red shift
    assert O["cplane"] < O["semipolar"] < O["nonpolar"]
    assert 420 < 1239.84 / T["cplane"] < 480                    # blue c-plane InGaN QW
    assert 380 < 1239.84 / T["nonpolar"] < 430


@pytest.mark.parametrize("name,lo,hi", [("gaas_ingaas_qw.band.json", 900, 1100),
                                        ("inp_ingaasp_mqw.band.json", 1450, 1650),
                                        ("sb_ingaassb_qw_emitter.band.json", 1750, 2150)])
def test_qw_emission_wavelengths(name, lo, hi):
    s = solve(_ex(name))["summary"]["quantum"]
    assert lo < s["wavelength"] < hi


def test_auto_regions_split_mqw_at_barriers():
    st = build(_ex("ingan_mqw_led_cplane.band.json"))
    regs = regions(st, settings(_ex("ingan_mqw_led_cplane.band.json")))
    assert len(regs) == 7                                   # 5 wells, plus the EBL and the n-side interface
    st = build(_ex("sb_inas_gasb_t2sl.band.json"))
    regs = regions(st, settings({"quantum": {"enabled": True}}))
    sl = max(b - a for a, b in regs)
    assert st["x"][regs[0][1]] - st["x"][regs[0][0]] > 80   # the superlattice is one region (minibands)


def test_manual_region_and_no_region_warning():
    r = solve(_ex("si_pn_junction.band.json"))
    assert any("no quantum region" in w for w in r["warnings"])
    r = solve(_ex("si_mos_inversion.band.json", region="manual", x0=0, x1=20))
    q = r["bands"]["quantum"]
    assert len(q["regions"]) == 1 and q["regions"][0][1] <= 20.5


def test_every_example_converges_with_quantum():
    folder = os.path.join(os.path.dirname(__file__), "..", "examples")
    for f in sorted(os.listdir(folder)):
        if f.endswith(".band.json"):
            r = solve(_ex(f))
            if "quantum" in r["summary"]:
                assert r["summary"]["quantum"]["converged"], f


def test_sweep_point_with_quantum_warm_start():
    d = _ex("si_mos_inversion.band.json")
    a = json.loads(api.sweep_point(json.dumps(d), False))
    d["top_contact"]["voltage"] += 0.05
    b = json.loads(api.sweep_point(json.dumps(d), True))
    assert a["ok"] and b["ok"] and b["summary"]["quantum"]["converged"]
    assert b["summary"]["ns_total"] > a["summary"]["ns_total"]


# --------------------------------------------------------------------------- audit regressions (2026-12-18)
def _bulk(mat, typ, N, x=0.0, T=300, q=None):
    lay = dict(kind="layer", name="a", material=mat, x=x, y=0, thickness=600, doping_type=typ, doping=N)
    return dict(name="b", temperature=T, substrate=dict(material=mat, x=x), orientation=dict(theta=0),
                top_contact=dict(type="ohmic"), bottom_contact=dict(type="ohmic"), stack=[lay],
                quantum=q or dict(enabled=True, region="manual", x0=150, x1=450))


@pytest.mark.parametrize("mat,typ,x", [("GaAs", "n", 0), ("GaAs", "p", 0), ("Si", "n", 0), ("Si", "p", 0),
                                       ("Ge", "n", 0), ("GaN", "p", 0), ("AlAs", "n", 0), ("SiGe", "p", 0.3)])
def test_wide_region_recovers_classical_dos(mat, typ, x):
    """A wide quantum region in bulk gives the classical 3D density at the same potential (valley masses and
    in-plane DOS masses consistent, mesh fine enough), with no dip at the region's edges."""
    from band_sim import poisson, quantum as QM
    d = _bulk(mat, typ, 1e19 if mat == "GaN" else 1e18, x)
    st = build(d)
    st = build(d, refine=QM.region_intervals(st, QM.settings(d)), hq=QM.H_QUANTUM)
    r0 = poisson.solve(st)
    r, info, _ = QM.schrodinger_poisson(st, r0, QM.settings(d), poisson.solve)
    _, _, car = poisson.charge(st, r["phi"])
    k = "n" if typ == "n" else "p"
    for lo, hi in ((250, 350), (150, 160), (440, 450)):         # centre and both edges
        sel = (st["x"] > lo) & (st["x"] < hi)
        ratio = np.sum(r[k][sel] * st["h"][sel]) / np.sum(car[k][sel] * st["h"][sel])
        assert ratio == pytest.approx(1.0, abs=0.06 if lo != 250 else 0.01), (lo, ratio)


def test_low_temperature_inversion_layer_is_quantized():
    """At 4 K every level starts above E_F + 15 kT; the solver must still move them down and drop the classical
    charge (once a bug: the classical inversion charge stayed)."""
    d = _ex("si_mos_inversion.band.json"); d["temperature"] = 4
    r = solve(d)
    dc = _ex("si_mos_inversion.band.json", quantum=False); dc["temperature"] = 4
    assert r["summary"]["ns_total"] < 0.95 * solve(dc)["summary"]["ns_total"]
    assert r["summary"]["quantum"]["E1"] < 0              # the occupied ground subband lies below E_F


def _floating(t):
    lay = lambda n, m, x, th: dict(kind="layer", name=n, material=m, x=x, y=0, thickness=th, doping_type="none", doping=0)
    return dict(name="t", temperature=300, substrate=dict(material="GaAs", x=0), orientation=dict(theta=0),
                top_contact=dict(type="free"), bottom_contact=dict(type="free"),
                stack=[lay("b", "AlGaAs", 0.3, 30), lay("w", "GaAs", 0, t), lay("b2", "AlGaAs", 0.3, 30)])


@pytest.mark.parametrize("t", [0.28, 0.5, 10, 100])
def test_floating_undoped_structure_converges(t):
    """Both surfaces free and no doping: the potential level is fixed by global neutrality (once never converged)."""
    r = solve(_floating(t))
    assert r["summary"]["ns_total"] == pytest.approx(r["summary"]["ps_total"], rel=1e-6)
    d = _floating(t); d["quantum"] = {"enabled": True}
    r = solve(d)
    for s in r["bands"]["quantum"]["states"]:
        assert -3 < s["E"] < 3                            # no mesh-scale states at absurd energies


def test_too_long_region_warns_and_stays_classical():
    d = _ex("si_mos_inversion.band.json", region="manual", x0=0, x1=505)
    r = solve(d)
    assert any("too long" in w for w in r["warnings"])
    assert r["bands"]["quantum"]["states"] == []


@pytest.mark.parametrize("T", [4, 77, 600, 1000])
def test_examples_converge_at_extreme_temperatures(T):
    for name in ("algan_gan_hemt.band.json", "ingan_mqw_led_cplane.band.json", "si_mos_inversion.band.json",
                 "gaas_ingaas_qw.band.json"):
        d = _ex(name); d["temperature"] = T
        assert solve(d)["summary"]["quantum"]["converged"], (name, T)


def test_mesh_refinement_changes_little():
    out = []
    for f in (1.0, 0.5):
        d = _ex("ingan_mqw_led_cplane.band.json"); d["mesh"] = {"factor": f}
        out.append(solve(d)["summary"]["quantum"]["transition"])
    assert abs(out[0] - out[1]) < 0.002


def test_channel_next_to_region_edge_shows_electrons():
    """2DEG channels sitting near an artificial region edge (InP and AlSb HEMTs) still show their electron states."""
    for name, layer in (("inp_ingaas_inalas_hemt", "InGaAs channel"), ("sb_inas_alsb_hemt", "InAs channel")):
        d = _ex(f"{name}.band.json")
        st = api.equilibrium(d)["bands"]["quantum"]["states"]
        es = [s for s in st if s["kind"] == "e" and s["layer"] == layer]
        assert es and es[0]["E"] < 0, name


def test_quasi_bound_state_in_tilted_last_well():
    """Semipolar LED: the last well's e1 lies close to the top of its thin, tilted barrier toward the n side. It is
    still shown, with a transition close to the other wells'; superlattices get no quasi-bound extras."""
    q = api.equilibrium(_ex("ingan_mqw_led_semipolar.band.json"))["bands"]["quantum"]
    last = [s for s in q["states"] if s["kind"] == "e" and s["layer"] == "MQW #5 / InGaN well"]
    assert len(last) == 1
    tr = {t["layer"]: t for t in q["transitions"]}
    assert len(tr) == 5
    assert abs(tr["MQW #5 / InGaN well"]["wavelength"] - tr["MQW #1 / InGaN well"]["wavelength"]) < 5
    sl = api.equilibrium(_ex("sb_inas_gasb_t2sl.band.json"))["bands"]["quantum"]
    assert not any(s["quasi"] for s in sl["states"])


def test_quasi_bound_resonance_found():
    """A well whose level lies above the far side of a thin barrier (a resonance): _quasi_bound isolates it."""
    from band_sim.quantum import _quasi_bound
    h = np.full(300, 0.1)                                      # 30 nm
    x = np.cumsum(h) - h / 2
    V = np.where(x < 10, 1.0, 0.0) + np.where((x >= 13) & (x < 15), 0.6, 0.0) + np.where(x >= 15, 0.6 - 0.05 * (x - 15), 0.0)
    layer = np.where(x < 10, 0, np.where(x < 13, 1, 2))       # well 10-13 nm; barrier 0.6 eV falling to -0.15 eV
    out = _quasi_bound(V, np.full(300, 0.2), h, False, False, layer, {1}, set())
    assert 1 in out
    E, psi = out[1]
    assert 0.1 < E < 0.6 and np.sum(psi[(x >= 10) & (x < 13)] ** 2 * 0.1) > 0.5


def test_density_continuous_across_region_edges():
    """Tilted MQW (strong fields): carrier densities join smoothly where two quantum regions meet, and in the
    depleted barriers they stay close to the classical value (continuum above the subband cutoff counted)."""
    r = api.equilibrium(_ex("ingan_mqw_led_semipolar.band.json"))
    rc = api.equilibrium(_ex("ingan_mqw_led_semipolar.band.json", quantum=False))
    B = r["bands"]
    x, n, p = np.array(B["x"]), np.array(B["n"]), np.array(B["p"])
    for a, b in B["quantum"]["regions"][1:]:
        i = int(np.searchsorted(x, a))
        for c in (n, p):
            if c[i - 1] > 1e-30 and c[i] > 1e-30:
                assert abs(np.log10(c[i] / c[i - 1])) < 0.6, (a, c[i - 1], c[i])
    xc, pc = np.array(rc["bands"]["x"]), np.array(rc["bands"]["p"])
    k, kc = int(np.argmin(abs(x - 138))), int(np.argmin(abs(xc - 138)))
    assert 0.2 < p[k] / pc[kc] < 5


def test_density_smooth_at_quantum_classical_edge_and_in_deep_wells():
    """c-plane LED: the quantum density joins the classical n-GaN density smoothly at the region's outer edge, and
    holes in wells deep in the depletion region have no layer-shaped steps (all their subbands are counted)."""
    B = api.equilibrium(_ex("ingan_mqw_led_cplane.band.json"))["bands"]
    x, n = np.array(B["x"]), np.array(B["n"])
    end = B["quantum"]["regions"][-1][1]
    i = int(np.searchsorted(x, end))
    assert abs(np.log10(n[i] / n[i - 1])) < 0.3
    B = api.equilibrium(_ex("ingan_mqw_led_semipolar.band.json"))["bands"]
    x, p = np.array(B["x"]), np.array(B["p"])
    for a, b in ((141, 149), (154, 162)):                   # wells 2 and 3: no jump above 4x between cells
        sel = (x > a) & (x < b) & (p > 1e-30)
        assert np.max(np.abs(np.diff(np.log10(p[sel])))) < 0.6


# --------------------------------------------------------------------------- k.p nitride hole bands (v0.3.8)
def test_kp_hole_masses_match_vm2003():
    """6x6 k.p (VM2003 A1-A6): unstrained GaN's top band along c has m = -1/(A1 + A3) = 1.887 (decoupled, parabolic);
    AlN's top band is the crystal-field band, light along c (-1/A1 = 0.26) and heavy in plane. In strained
    In0.15GaN on GaN the top band stays heavy (~1.8) along the growth direction for c, (20-21) and m planes."""
    from band_sim import materials as Mm, strain as S
    g = Mm.alloy("GaN", 0, 0, 300)
    b = S.wz_hole_bands(g, np.zeros((3, 3)), 0)
    assert b[0][0] == 0 and b[0][1] == pytest.approx(1 / 0.53, rel=1e-3)
    assert -0.007 < b[1][0] < -0.003 and -0.03 < b[2][0] < -0.015
    a = S.wz_hole_bands(Mm.alloy("AlN", 0, 0, 300), np.zeros((3, 3)), 0)
    assert a[0][1] == pytest.approx(1 / 3.86, rel=0.02) and a[0][2] > 2
    w = Mm.alloy("InGaN", 0.15, 0, 300)
    for th in (0, 75.09, 90):
        bw = S.wz_hole_bands(w, S.wz_strain(w, g["a"], g["c"], th), th)
        assert 1.6 < bw[0][1] < 2.1, th


def test_kp_holes_toggle():
    """Off by default (results unchanged); on: nitride wells keep their transitions within a few nm, and a wide
    GaN region still recovers the classical hole density (DOS masses matched to the classical one)."""
    for name, wl in (("ingan_mqw_led_cplane.band.json", 455.0), ("ingan_mqw_led_nonpolar.band.json", 405.9)):
        off = api.equilibrium(_ex(name))["summary"]["quantum"]
        on = api.equilibrium(_ex(name, hole_kp=True))["summary"]["quantum"]
        assert off["wavelength"] == pytest.approx(wl, abs=0.3)
        assert on["converged"] and abs(on["wavelength"] - wl) < 4
    from band_sim import poisson, quantum as QM
    d = _bulk("GaN", "p", 1e19, q=dict(enabled=True, region="manual", x0=150, x1=450, hole_kp=True))
    st = build(d)
    st = build(d, refine=QM.region_intervals(st, QM.settings(d)), hq=QM.H_QUANTUM)
    assert st["mats"][0].get("kp_holes")
    r, _, _ = QM.schrodinger_poisson(st, poisson.solve(st), QM.settings(d), poisson.solve)
    _, _, car = poisson.charge(st, r["phi"])
    sel = (st["x"] > 250) & (st["x"] < 350)
    assert np.sum(r["p"][sel]) / np.sum(car["p"][sel]) == pytest.approx(1.0, abs=0.03)
