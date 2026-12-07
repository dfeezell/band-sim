"""Checks of the materials, strain/polarization and equilibrium Poisson solver against analytic results."""
import json

import numpy as np
import pytest

from band_sim import api
from band_sim import materials as M
from band_sim import strain as S
from band_sim.constants import Q, KB_EV, EPS0, eff_dos


def solve(d):
    r = json.loads(api.solve_equilibrium(json.dumps(d)))
    assert r["ok"], r.get("trace")
    assert r["summary"]["converged"]
    return r


# --------------------------------------------------------------------------- materials
def test_room_temperature_gaps():
    assert M.alloy("GaAs")["Eg"] == pytest.approx(1.424, abs=0.003)
    assert M.alloy("InP")["Eg"] == pytest.approx(1.35, abs=0.01)
    assert M.alloy("Si")["Eg"] == pytest.approx(1.12, abs=0.01)
    assert M.alloy("GaN")["Eg"] == pytest.approx(3.44, abs=0.01)
    assert M.alloy("InGaAs", 0.53)["Eg"] == pytest.approx(0.74, abs=0.01)
    assert M.alloy("InAlAs", 0.52)["Eg"] == pytest.approx(1.45, abs=0.03)


def test_algaas_direct_indirect_crossover():
    xs = np.linspace(0.3, 0.6, 301)
    direct = [M.alloy("AlGaAs", x)["valleys"][0]["E"] <= M.alloy("AlGaAs", x)["Ec"] + 1e-12 for x in xs]
    xc = xs[np.argmin(direct)]
    assert 0.38 < xc < 0.48


def test_algaas_band_offset_fraction():
    g, a = M.alloy("GaAs"), M.alloy("AlGaAs", 0.3)
    frac = (a["Ec"] - g["Ec"]) / (a["Eg"] - g["Eg"])
    assert 0.6 < frac < 0.7      # the familiar ~65:35 split


def test_lattice_matched_quaternaries():
    inp = M.alloy("InP")["a"]
    assert M.alloy("InGaAsP", 0.47 * 0.6, 0.6)["a"] == pytest.approx(inp, rel=2e-3)
    assert M.alloy("AlGaInAs", 0.2, 0.27)["a"] == pytest.approx(inp, rel=3e-3)


# --------------------------------------------------------------------------- strain and polarization
def test_cplane_biaxial_strain():
    g, m = M.alloy("GaN"), M.alloy("InGaN", 0.15)
    e = S.wz_strain(m, g["a"], g["c"], 0.0)
    exx = (g["a"] - m["a"]) / m["a"]
    assert e[0, 0] == pytest.approx(exx)
    assert e[2, 2] == pytest.approx(-2 * m["C13"] / m["C33"] * exx)
    assert abs(e[0, 2]) < 1e-12 and abs(e[1, 2]) < 1e-12


def test_nonpolar_and_npolar():
    g, m = M.alloy("GaN"), M.alloy("InGaN", 0.15)
    for th in (90.0,):
        e = S.wz_strain(m, g["a"], g["c"], th)
        psp, ppz = S.wz_polarization(m, e, th)
        assert abs(psp) < 1e-12 and abs(ppz) < 1e-12
    e0 = S.wz_strain(m, g["a"], g["c"], 0.0)
    e180 = S.wz_strain(m, g["a"], g["c"], 180.0)
    assert sum(S.wz_polarization(m, e180, 180.0)) == pytest.approx(-sum(S.wz_polarization(m, e0, 0.0)))


def test_semipolar_zero_crossing():
    """Romanov et al. (2006): the InGaN/GaN polarization discontinuity changes sign near 45 deg."""
    g, m = M.alloy("GaN"), M.alloy("InGaN", 0.10)
    def dP(th):
        a = sum(S.wz_polarization(m, S.wz_strain(m, g["a"], g["c"], th), th))
        b = sum(S.wz_polarization(g, S.wz_strain(g, g["a"], g["c"], th), th))
        return a - b
    ths = np.linspace(20, 70, 501)
    vals = np.array([dP(t) for t in ths])
    cross = ths[np.argmax(vals < 0)]
    assert 38 < cross < 50


def test_miller_angles():
    ca = M.WZ["GaN"]["c"] / M.WZ["GaN"]["a"]
    assert S.miller_angle(1, 0, 1, ca) == pytest.approx(62.0, abs=0.2)
    assert S.miller_angle(2, 0, 1, ca) == pytest.approx(75.1, abs=0.2)
    assert S.miller_angle(1, 1, 2, ca) == pytest.approx(58.4, abs=0.2)
    assert S.miller_angle(2, 0, -1, ca) == pytest.approx(104.9, abs=0.2)


def test_zb_compressive_ingaas_hh_above_lh():
    from band_sim.structure import _strained
    g = M.alloy("GaAs"); m = M.alloy("InGaAs", 0.2)
    s = _strained(m, g, 0, False, 1, True, True)
    assert s["holes"][0]["E"] > s["holes"][1]["E"]
    assert s["Eg"] > m["Eg"]       # compressive strain widens the gap


# --------------------------------------------------------------------------- Poisson at equilibrium
def test_pn_junction_built_in_voltage():
    N = 1e17
    d = dict(substrate=dict(material="GaAs"), stack=[
        dict(material="GaAs", thickness=600, doping_type="p", doping=N, Ea=0),
        dict(material="GaAs", thickness=600, doping_type="n", doping=N, Ea=0)])
    r = solve(d)
    Ec = np.array(r["bands"]["Ec"], dtype=float)
    Vbi = Ec[0] - Ec[-1]
    m = M.alloy("GaAs")
    T = 300.0; kT = KB_EV * T
    Nc = eff_dos(m["valleys"][0]["m"], T) * 1e-6
    Nv = (eff_dos(m["holes"][0]["m"], T) + eff_dos(m["holes"][1]["m"], T)) * 1e-6
    # Boltzmann estimate with full ionization (the solver uses Fermi-Dirac and Ea = 30 meV, so allow 2 %)
    Vbi_th = m["Eg"] - kT * np.log(Nc / N) - kT * np.log(Nv / N)
    assert Vbi == pytest.approx(Vbi_th, rel=0.02)


def test_pn_depletion_width_and_peak_field():
    N = 1e17
    d = dict(substrate=dict(material="Si"), stack=[
        dict(material="Si", thickness=800, doping_type="p", doping=N, Ea=0),
        dict(material="Si", thickness=800, doping_type="n", doping=N, Ea=0)])
    r = solve(d)
    Ec = np.array(r["bands"]["Ec"], dtype=float)
    Vbi = Ec[0] - Ec[-1]
    eps = 11.7 * EPS0
    kT = KB_EV * 300
    W = np.sqrt(2 * eps * (Vbi - 2 * kT) / Q * (2 / (N * 1e6)))
    Emax = Q * N * 1e6 * W / 2 / eps * 1e-5
    assert r["summary"]["max_field"] == pytest.approx(Emax, rel=0.05)


def test_charge_neutrality_overall():
    d = dict(substrate=dict(material="GaAs"), stack=[
        dict(material="GaAs", thickness=300, doping_type="p", doping=1e18),
        dict(material="AlGaAs", x=0.3, thickness=50),
        dict(material="GaAs", thickness=300, doping_type="n", doping=5e17)])
    r = solve(d)
    # ohmic contacts, field-free ends: total free charge per area ~ 0
    s = r["summary"]
    tot_d = sum(L["doping"] * L["thickness"] * 1e-7 * (1 if L["doping_type"] == "n" else -1)
                for L in r["layers"] if L["doping_type"] in "np")
    assert abs(r["field"]["E"][0]) < 1 and abs(r["field"]["E"][-1]) < 1
    assert s["converged"]


def test_algan_gan_2deg_density():
    """Compare with the Ambacher et al. (2000) electrostatics: ns = sigma/q - eps/(q^2 d) (phiB + EF - dEc)."""
    x, d_nm, phiB = 0.25, 25.0, 1.0
    d = dict(substrate=dict(material="GaN"), top_contact=dict(type="schottky", barrier=phiB),
             stack=[dict(material="AlGaN", x=x, thickness=d_nm),
                    dict(material="GaN", thickness=1500, doping_type="n", doping=1e15)])
    r = solve(d)
    sigma = r["interfaces"][0]["sigma_cm2"]
    ns = r["layers"][1]["ns"]
    a = M.alloy("AlGaN", x)
    dEc = r["interfaces"][0]["dEc"] * -1
    # Fermi level above the 2DEG band edge (triangular well, classical 3D DOS here): take it from the solution
    Ec = np.array(r["bands"]["Ec"], dtype=float)
    xs = np.array(r["bands"]["x"])
    ef_minus_ec = -Ec[np.searchsorted(xs, d_nm + 1e-6)]
    ns_th = sigma - a["eps"] * EPS0 / (Q * d_nm * 1e-9) * (phiB + ef_minus_ec - dEc) * 1e-4
    assert sigma == pytest.approx(1.39e13, rel=0.05)
    assert ns == pytest.approx(ns_th, rel=0.05)
    assert 0.9e13 < ns < 1.5e13


def test_nonpolar_has_no_2deg():
    d = dict(substrate=dict(material="GaN"), orientation=dict(theta=90),
             top_contact=dict(type="schottky", barrier=1.0),
             stack=[dict(material="AlGaN", x=0.25, thickness=25), dict(material="GaN", thickness=1000)])
    r = solve(d)
    assert r["layers"][1]["ns"] < 1e10


def test_groups_repeat():
    d = dict(substrate=dict(material="GaN"), stack=[
        dict(material="GaN", thickness=50, doping_type="p", doping=1e19),
        dict(kind="group", repeats=4, children=[dict(material="InGaN", x=0.1, thickness=3), dict(material="GaN", thickness=8)]),
        dict(material="GaN", thickness=50, doping_type="n", doping=1e18)])
    r = solve(d)
    assert len(r["layers"]) == 2 + 8
    assert r["layers"][-1]["end"] == pytest.approx(50 + 4 * 11 + 50)


def test_graded_layer_bulk_polarization_charge():
    """Linearly graded AlGaN on GaN (Ga-polar, grading toward the surface) gives a bulk 3D polarization charge."""
    d = dict(substrate=dict(material="GaN"), stack=[
        dict(material="AlGaN", x=0.3, x_end=0.0, thickness=100),
        dict(material="GaN", thickness=500)])
    r = solve(d)
    total = sum(i["sigma_cm2"] for i in r["interfaces"])
    assert abs(total) < 1e11          # no abrupt step at the bottom of a grade that ends on GaN
    assert r["layers"][0]["ns"] > 1e12  # the graded layer holds a 3D electron gas
