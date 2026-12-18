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
    assert abs(X[np.argmax(nc)] - x_if) < 0.2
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
