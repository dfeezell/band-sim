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
    """InGaN/GaN polarization discontinuity changes sign at a semipolar angle.

    With P1 = 2 e15 eps13 (Voigt engineering shear) the crossing is ~38-39 deg for the Romanov constants.
    Romanov et al. (2006) quote ~45 deg; their Eq. 14 uses e15*eps13 without the factor 2 (checked:
    removing it here gives 45.8 deg total, 46.6 deg piezo only, for x = 0.10)."""
    g, m = M.alloy("GaN"), M.alloy("InGaN", 0.10)
    def dP(th):
        a = sum(S.wz_polarization(m, S.wz_strain(m, g["a"], g["c"], th), th))
        b = sum(S.wz_polarization(g, S.wz_strain(g, g["a"], g["c"], th), th))
        return a - b
    ths = np.linspace(20, 70, 501)
    vals = np.array([dP(t) for t in ths])
    cross = ths[np.argmax(vals < 0)]
    assert 37.5 < cross < 40


def test_shear_convention_romanov2006():
    """The 'romanov2006' shear option (e15*eps_xz, Romanov 2006 Eq. 14) reproduces Fig. 2 of Feezell et al.,
    J. Display Technol. 9, 190 (2013): In0.20GaN on GaN, |dP| = 0.029 C/m^2 on c-plane, ~0.006 at 75 and 105 deg,
    zero near 45 deg. c-plane and m-plane are unchanged; the textbook default gives ~0.010 at 75 deg."""
    g, m = M.alloy("GaN"), M.alloy("InGaN", 0.20)
    def dP(th, f):
        a = sum(S.wz_polarization(m, S.wz_strain(m, g["a"], g["c"], th), th, f))
        b = sum(S.wz_polarization(g, S.wz_strain(g, g["a"], g["c"], th), th, f))
        return a - b
    assert abs(dP(0, 1.0)) == pytest.approx(0.029, abs=0.001)
    assert dP(0, 1.0) == pytest.approx(dP(0, 2.0)) and abs(dP(90, 1.0)) < 1e-12
    assert abs(dP(75, 1.0)) == pytest.approx(0.006, abs=0.001) and abs(dP(105, 1.0)) == pytest.approx(0.006, abs=0.001)
    assert abs(dP(75, 2.0)) == pytest.approx(0.010, abs=0.001)
    ths = np.linspace(30, 60, 301)
    cross = ths[np.argmax(np.sign([dP(t, 1.0) for t in ths]) != np.sign(dP(30, 1.0)))]
    assert 43 < cross < 47
    # and through the design key
    from band_sim import structure as ST
    jump = []
    for sh in ("textbook", "romanov2006"):
        d = dict(stack=[dict(kind="layer", material="GaN", thickness=20), dict(kind="layer", material="InGaN", x=0.2, thickness=3),
                        dict(kind="layer", material="GaN", thickness=20)], orientation=dict(theta=75), polarization=dict(shear=sh))
        st = ST.build(ST.with_defaults(d))
        Pn = np.asarray(st["Pn"])
        jump.append(Pn.max() - Pn.min())
    assert jump[1] == pytest.approx(0.6 * jump[0], rel=0.1)


def test_hydrostatic_conduction_band_option():
    """strain_set = 'hydrostatic': one deformation potential a_c = (a_cz + 2 a_ct)/3 times the strain trace, so the
    conduction-band shift depends only on the volume change; the default (VM2003, two potentials) is unchanged."""
    from band_sim import structure as ST
    m = M.alloy("InGaN", 0.23)
    ac = (m["a1"] + m["D1"] + 2 * (m["a2"] + m["D2"])) / 3
    for th in (0.0, 75.0, 90.0):
        out = {}
        for cb in ("vm2003", "hydrostatic"):
            d = dict(stack=[dict(kind="layer", material="GaN", thickness=20), dict(kind="layer", material="InGaN", x=0.23, thickness=3),
                            dict(kind="layer", material="GaN", thickness=20)], orientation=dict(theta=th), polarization=dict(strain_set=cb))
            L = json.loads(api.layer_properties(d))["layers"][1]
            out[cb] = L
        e = out["hydrostatic"]["strain"]
        tr = e["exx"] + e["eyy"] + e["ezz"]
        assert out["hydrostatic"]["band_shift"]["dEc"] == pytest.approx(ac * tr, rel=1e-9)
        assert out["hydrostatic"]["band_shift"]["dEv"] == pytest.approx(out["vm2003"]["band_shift"]["dEv"])
        if th == 0.0:
            exx, ezz = e["exx"], e["ezz"]
            vm = (m["a1"] + m["D1"]) * ezz + (m["a2"] + m["D2"]) * 2 * exx
            assert out["vm2003"]["band_shift"]["dEc"] == pytest.approx(vm, rel=1e-9)
    # strain shifts off still means off
    d = dict(stack=[dict(kind="layer", material="GaN", thickness=20), dict(kind="layer", material="InGaN", x=0.23, thickness=3)],
             polarization=dict(strain_set="hydrostatic", band_strain=False))
    assert json.loads(api.layer_properties(d))["layers"][1]["band_shift"] is None


def test_yan2014_strain_set():
    """strain_set = 'yan2014': Yan et al. PRB 90, 125118 (2014) band-gap deformation potentials (InN its own) and InGaN
    bowing 2.0 eV, interpolated linearly; nothing changes outside that build."""
    with M.nitride_set("yan2014"):
        m = M.alloy("InGaN", 0.23)
        g = M.alloy("GaN")
    assert m["a1"] == pytest.approx(0.23 * -3.64 + 0.77 * -6.07)
    assert m["D6"] == pytest.approx(0.23 * -3.02 + 0.77 * -3.88)
    assert g["Eg"] - m["Eg"] == pytest.approx(M.alloy("GaN")["Eg"] - M.alloy("InGaN", 0.23)["Eg"] + 0.6 * 0.23 * 0.77, abs=1e-3)
    assert M.alloy("InGaN", 0.23)["a1"] == pytest.approx(0.23 * -3.5 + 0.77 * -4.9)     # back to VM2003 afterwards
    d = dict(stack=[dict(kind="layer", material="GaN", thickness=20), dict(kind="layer", material="InGaN", x=0.23, thickness=3)])
    gaps = {}
    for s in ("vm2003", "yan2014"):
        d["polarization"] = dict(strain_set=s)
        L = json.loads(api.layer_properties(d))["layers"][1]
        gaps[s] = L["Eg"]
    assert gaps["yan2014"] < gaps["vm2003"] - 0.05      # larger bowing: narrower unstrained InGaN gap
    assert M._NITRIDE_SET[0] == "vm2003"


def test_cc1996_strain_set():
    """strain_set 'cc1996': a_cz = a_ct = -4.08 eV for every binary (Chuang & Chang 1996), VM2003 valence band and gap."""
    with M.nitride_set("cc1996"):
        m = M.alloy("InGaN", 0.23)
    v = M.alloy("InGaN", 0.23)
    assert m["a1"] + m["D1"] == pytest.approx(-4.08) and m["a2"] + m["D2"] == pytest.approx(-4.08)
    assert all(m[k] == v[k] for k in ("D1", "D2", "D3", "D4", "D5", "D6", "Eg"))
    d = dict(stack=[dict(kind="layer", material="GaN", thickness=20), dict(kind="layer", material="InGaN", x=0.23, thickness=3)],
             orientation=dict(theta=90))
    ec = {}
    for s in ("vm2003", "cc1996"):
        d["polarization"] = dict(strain_set=s)
        ec[s] = json.loads(api.layer_properties(d))["layers"][1]["Eg"]
    assert ec["cc1996"] < ec["vm2003"] - 0.05          # m-plane strained gap narrower (VM2003 InN a_ct = +1.0 eV)
    assert M._NITRIDE_SET[0] == "vm2003"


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
             polarization=dict(set="romanov"),   # sigma value below is for the Romanov constants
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


# --------------------------------------------------------------------------- MOS capacitor
def _mos(vg, wf=4.08, tox=5.0, Na=1e17, sheet=0.0):
    return dict(substrate=dict(material="Si"), top_contact=dict(type="gate", workfunction=wf, voltage=vg),
                stack=[dict(material="SiO2", thickness=tox),
                       dict(material="Si", thickness=600, doping_type="p", doping=Na, Ea=0, sheet_charge=sheet)])


def test_mos_flat_band_voltage():
    r = solve(_mos(0.0))
    si = M.alloy("Si")
    Vfb = 4.08 - (si["chi"] + r["bands"]["Ec"][-1])
    r = solve(_mos(Vfb))
    assert abs(r["summary"]["surface_potential"]) < 1e-6


def test_mos_inversion_charge_above_threshold():
    """Above threshold the inversion charge grows as Cox (VG - VT)."""
    tox, Na = 5.0, 1e17
    r0 = solve(_mos(0.0))
    si = M.alloy("Si")
    kT = KB_EV * 300
    Vfb = 4.08 - (si["chi"] + r0["bands"]["Ec"][-1])
    phiF = r0["bands"]["Ec"][-1] - si["Eg"] / 2 + 0.0   # ~ EF - Ei (approximate midgap)
    Cox = 3.9 * EPS0 / (tox * 1e-9)
    n1 = solve(_mos(2.0))["layers"][1]["ns"]
    n2 = solve(_mos(3.0))["layers"][1]["ns"]
    slope = (n2 - n1) * 1e4 * Q / 1.0       # C/m^2 per volt
    # the inversion-layer capacitance in series makes the slope a little smaller than Cox
    assert 0.8 * Cox < slope < 1.0 * Cox


def test_fixed_oxide_charge_shifts_flat_band():
    """A positive sheet charge Qf at the oxide/Si interface shifts V_FB by -Qf/Cox."""
    tox, Qf = 10.0, 1e12
    si = M.alloy("Si")
    r0 = solve(_mos(0.0, tox=tox))
    Vfb0 = 4.08 - (si["chi"] + r0["bands"]["Ec"][-1])
    Cox = 3.9 * EPS0 / (tox * 1e-9)
    Vfb = Vfb0 - Qf * 1e4 * Q / Cox
    r = solve(_mos(Vfb, tox=tox, sheet=Qf))
    assert abs(r["summary"]["surface_potential"]) < 1e-3     # sheet charge is shared by the two cells at the face


def test_antimonides_and_group_iv():
    assert M.alloy("GaSb")["Eg"] == pytest.approx(0.727, abs=0.01)
    assert M.alloy("InSb")["Eg"] == pytest.approx(0.174, abs=0.01)
    assert M.alloy("AlSb")["Eg"] == pytest.approx(1.62, abs=0.02)        # indirect (X)
    assert M.alloy("Ge")["Eg"] == pytest.approx(0.66, abs=0.01)          # indirect (L)
    ge = M.alloy("Ge")
    assert ge["Ec"] == min(v["E"] for v in ge["valleys"] if v["name"] == "L")
    assert M.alloy("InAsSb", 0.09)["a"] == pytest.approx(M.alloy("GaSb")["a"], rel=1e-3)
    assert M.alloy("GaAsSb", 0.49)["a"] == pytest.approx(M.alloy("InP")["a"], rel=1e-3)
    assert M.alloy("Si")["chi"] == pytest.approx(4.05, abs=0.01)
    assert M.alloy("GaAs")["chi"] == pytest.approx(4.07, abs=0.01)


def test_ge_pn_junction_converges():
    d = dict(substrate=dict(material="Ge"), stack=[
        dict(material="Ge", thickness=300, doping_type="p", doping=1e17),
        dict(material="Ge", thickness=300, doping_type="n", doping=1e17)])
    r = solve(d)
    Ec = np.array(r["bands"]["Ec"], dtype=float)
    assert 0.4 < Ec[0] - Ec[-1] < 0.66


# --------------------------------------------------------------------------- nitride band-edge strain shifts
def test_wz_band_shifts():
    gan = M.alloy("GaN")
    # unstrained: no shift
    sh = S.wz_band_shifts(gan, np.zeros((3, 3)))
    assert sh["dEc"] == 0 and abs(sh["dEv_top"]) < 1e-12
    # c-plane InGaN on GaN (biaxial compression): gap opens by ~0.05-0.12 eV at x = 0.15
    m = M.alloy("InGaN", 0.15)
    sh = S.wz_band_shifts(m, S.wz_strain(m, gan["a"], gan["c"], 0.0))
    assert 0.05 < sh["dEc"] - sh["dEv_top"] < 0.12
    # hydrostatic check: dEc = acz*ezz + act*(exx+eyy), acz = a1 + D1, act = a2 + D2 (GaN: -8.6, -6.8 eV)
    e = np.diag([0.001, 0.001, 0.001])
    assert S.wz_band_shifts(gan, e)["dEc"] == pytest.approx(-8.6e-3 - 2 * 6.8e-3, abs=1e-9)
    # tensile c-plane GaN-like strain lifts the crystal-field (CH) band toward the top
    m = M.alloy("AlGaN", 0.25)
    sh = S.wz_band_shifts(m, S.wz_strain(m, gan["a"], gan["c"], 0.0))
    assert sh["dEc"] - sh["dEv_top"] < 0


def test_band_strain_toggle():
    d = json.loads(open("examples/algan_gan_hemt.band.json").read())
    d["polarization"]["band_strain"] = False
    off = solve(d)["layers"][0]["Eg"]
    d["polarization"]["band_strain"] = True
    on = solve(d)["layers"][0]["Eg"]
    assert on < off - 0.05          # tensile AlGaN barrier: smaller gap with strain shifts


def test_nitride_offset_models():
    # 70:30 rule vs VM2003 absolute valence-band energies (GaN -2.64, AlN -3.44, InN -2.34 eV)
    gan = M.alloy("GaN")
    aln = M.alloy("AlN", nitride_offsets="vm2003"); inn = M.alloy("InN", nitride_offsets="vm2003")
    assert gan["Ev"] - aln["Ev"] == pytest.approx(0.80, abs=1e-9)
    assert inn["Ev"] - gan["Ev"] == pytest.approx(0.30, abs=1e-9)
    ingan = M.alloy("InGaN", 0.2, nitride_offsets="vm2003")
    assert ingan["Ev"] - gan["Ev"] == pytest.approx(0.06, abs=1e-9)
    r = M.alloy("InGaN", 0.2)
    assert (gan["Eg"] - r["Eg"]) * 0.3 == pytest.approx(r["Ev"] - gan["Ev"], abs=1e-9)


def test_polarization_sets():
    # end points and bowing as tabulated
    assert M.alloy("GaN", pol_set="ambacher2021")["e31"] == pytest.approx(-0.340)
    assert M.alloy("AlGaN", 0.5, pol_set="ambacher2021")["Psp"] == pytest.approx(0.5 * -0.090 + 0.5 * -0.034 + 0.25 * 0.019)
    assert M.alloy("InGaN", 0.5, pol_set="prodhomme2013")["e33"] == pytest.approx(0.5 * 1.14 + 0.5 * 0.75 + 0.25 * -0.550)
    assert M.alloy("GaN")["e31"] == pytest.approx(-0.49)          # default set unchanged
    assert M.alloy("InGaN", 0.5, pol_set="ambacher2002")["Psp"] == pytest.approx(0.5 * -0.042 + 0.5 * -0.034 + 0.25 * 0.037)
    d = json.loads(open("examples/algan_gan_hemt.band.json").read())
    ns = {}
    for st in ("romanov", "prodhomme2013", "ambacher2021"):
        d["polarization"]["set"] = st
        ns[st] = solve(d)["layers"][1]["ns"]
    assert ns["ambacher2021"] < ns["romanov"] < ns["prodhomme2013"]


def test_partial_relaxation():
    d = json.loads(open("examples/algan_gan_hemt.band.json").read())
    e = {}
    for R in (0, 50, 100):
        d["stack"][0]["relaxation"] = R
        e[R] = solve(d)["layers"][0]["strain"]["exx"]
    assert e[0] > 0 and e[100] == pytest.approx(0, abs=1e-12)
    assert e[50] == pytest.approx(0.5 * e[0], rel=0.02)


def test_karpov2007_set():
    """Karpov (2007) Table 14.1: own a, Cij, e's; c-plane Lambda = e31 - e33 C13/C33 linear in composition."""
    g = M.alloy("GaN", pol_set="karpov2007")
    assert (g["a"], g["C13"], g["e31"], g["e15"]) == pytest.approx((3.188, 115, -0.33, -0.33))
    lam = lambda p: p["e31"] - p["e33"] * p["C13"] / p["C33"]
    m = M.alloy("InGaN", 0.3, pol_set="karpov2007")
    n = M.alloy("InN", pol_set="karpov2007")
    assert lam(m) == pytest.approx(0.7 * lam(g) + 0.3 * lam(n))
    assert m["a"] == pytest.approx(0.7 * 3.188 + 0.3 * 3.540)


def test_dreyer2016_set():
    """Dreyer et al. PRX 2016: improper e31, H-reference Psp; auto picks Dreyer for c-plane, Prodhomme tilted."""
    g = M.alloy("GaN", pol_set="dreyer2016")
    assert g["e31"] == pytest.approx(-1.863) and g["Psp"] == pytest.approx(-0.035)
    # Psp differences equal Table I differences corrected to the experimental lattice via Eq. (18)
    a = M.alloy("AlN", pol_set="dreyer2016")
    corr = lambda n, aH, cH, e31, e33: 2 * (M.WZ[n]["a"] - aH) / aH * e31 + (M.WZ[n]["c"] - cH) / cH * e33
    exp = (1.351 + corr("AlN", 3.099, 4.959, -2.027, 1.569)) - (1.312 + corr("GaN", 3.205, 5.200, -1.863, 1.020))
    assert a["Psp"] - g["Psp"] == pytest.approx(exp)
    assert M.resolve_pol_set("auto", 0) == "dreyer2016"
    assert M.resolve_pol_set("auto", 62.0) == "prodhomme2013"
    assert M.resolve_pol_set("bogus", 0) == "romanov"


def _bulk(mat, typ, N, x=0.0):
    d = dict(substrate=dict(material=mat, x=x), stack=[dict(material=mat, x=x, thickness=2000, doping_type=typ, doping=N)])
    b = solve(d)["bands"]
    i = len(b["x"]) // 2
    return b["n"][i], b["p"][i]


def test_heavy_doping_ionization():
    """Above the Mott density dopants are fully ionized; below it the ionization energy is lowered."""
    from band_sim.structure import mott_density, ionization_energy
    assert mott_density(0.006, 12.9) / 1e6 == pytest.approx(2.2e16, rel=0.1)      # GaAs donors
    assert mott_density(0.045, 11.7) / 1e6 == pytest.approx(6.9e18, rel=0.1)      # Si:P, Si:B
    assert ionization_energy(0.17, 1e25, 9.5) == pytest.approx(0.17 * (1 - (1e25 / mott_density(0.17, 9.5)) ** (1 / 3)))
    assert _bulk("GaAs", "n", 1e18)[0] == pytest.approx(1e18, rel=0.01)
    assert _bulk("Si", "n", 1e20)[0] == pytest.approx(1e20, rel=0.01)
    n, p = _bulk("GaN", "p", 1e19)
    assert 3e17 < p < 3e18                                                          # Mg: a few % to ~20 % active


def test_input_validation_and_warnings():
    with pytest.raises(ValueError):
        M.alloy("AlInGaN", 0.7, 0.5)
    with pytest.raises(ValueError):
        M.alloy("AlGaN", 1.2)
    r = solve(dict(top_contact=dict(type="schottky", barrier=5.0),
                   stack=[dict(material="GaN", thickness=300, doping_type="n", doping=1e17)]))
    assert any("Schottky barrier" in w for w in r["warnings"])


def test_gauss_law_at_interface():
    """eps2 E2 - eps1 E1 = sigma (x toward the substrate) across a charged insulator/insulator interface."""
    sig = 5e12
    d = dict(substrate=dict(material="Si"), top_contact=dict(type="gate", workfunction=4.1, voltage=1.0),
             bottom_contact=dict(type="schottky", barrier=2.0),
             stack=[dict(material="SiO2", thickness=10), dict(material="HfO2", thickness=20, sheet_charge=sig)])
    r = solve(d)
    x = np.array(r["field"]["x"]); E = np.array(r["field"]["E"]) * 1e5
    e1, e2 = r["layers"][0]["eps"], r["layers"][1]["eps"]
    E1 = E[(x > 1) & (x < 9)].mean(); E2 = E[(x > 11) & (x < 29)].mean()
    assert (e2 * E2 - e1 * E1) * EPS0 == pytest.approx(sig * Q * 1e4, rel=1e-6)
    i = np.nonzero(np.diff(x) == 0)[0][0]               # one-sided values at the interface: the whole jump is there
    assert (e2 * E[i + 1] - e1 * E[i]) * EPS0 == pytest.approx(sig * Q * 1e4, rel=1e-6)
    assert E[i] == pytest.approx(E1, rel=1e-6) and E[i + 1] == pytest.approx(E2, rel=1e-6)


def test_mass_action_and_builtin_voltage():
    r = solve(json.load(open("examples/si_pn_junction.band.json")))
    b = r["bands"]; n = np.array(b["n"]); p = np.array(b["p"]); Ec = np.array(b["Ec"])
    ni2 = (n * p).max()
    assert (n * p).min() / ni2 > 0.999
    assert Ec[0] - Ec[-1] == pytest.approx(KB_EV * 300 * np.log(1e17 * 1e17 / ni2), abs=0.005)


def test_ingaas_offsets_by_substrate():
    def qc(sub, x, zbo):
        d = dict(substrate=dict(material=sub), polarization=dict(zb_offsets=zbo),
                 stack=[dict(material=sub, thickness=50), dict(material="InGaAs", x=x, thickness=50),
                        dict(material=sub, thickness=50)])
        i = solve(d)["interfaces"][0]
        return -i["dEc"] / (-i["dEc"] + i["dEv"])
    assert qc("GaAs", 0.2, "auto") == pytest.approx(0.65, abs=0.03)     # strained InGaAs/GaAs, model-solid
    assert qc("GaAs", 0.2, "vm2001") == pytest.approx(0.38, abs=0.03)
    assert qc("InP", 0.53, "auto") == pytest.approx(0.44, abs=0.03)     # lattice-matched, VM2001 bowing


# ---------------------------------------------------------------- surface states (free top surface)
def _ex(name):
    import os
    with open(os.path.join(os.path.dirname(__file__), "..", "examples", name)) as fh:
        return json.load(fh)


def test_surface_states_off_is_unchanged():
    d = _ex("algan_gan_hemt.band.json")
    d["top_contact"] = {"type": "free"}
    a = api.equilibrium(d)
    d["top_contact"]["surface_states"] = {"enabled": False, "model": "donor", "density": 1e14, "level": 1.65}
    b = api.equilibrium(d)
    assert np.allclose(a["bands"]["Ec"], b["bands"]["Ec"], atol=0, rtol=0)
    assert "states" not in b["surface_sigma"]


def test_surface_donors_ibbetson_critical_thickness():
    """Ibbetson et al., APL 77, 250 (2000): with surface donors pinning the surface, ns = sigma (1 - t_cr/t),
    t_cr = eps (Ed - dEc) / (q sigma). Below t_cr there is (almost) no 2DEG."""
    d = _ex("algan_gan_hemt.band.json")
    d["polarization"]["set"] = "romanov"
    d["top_contact"] = {"type": "free", "surface_states": {"enabled": True, "model": "donor", "density": 1e14, "level": 1.65}}
    res = {}
    for t in (3, 25):
        d["stack"][0]["thickness"] = t
        r = api.equilibrium(d)
        assert r["summary"]["converged"]
        res[t] = r
    r = res[25]
    sig = r["interfaces"][0]["sigma_cm2"] * 1e4 * Q
    dEc = -r["interfaces"][0]["dEc"]
    eps = r["layers"][0]["eps"] * EPS0 if "eps" in r["layers"][0] else 9.0 * EPS0
    tcr = eps * (1.65 - dEc) / sig * 1e9                  # nm
    ns_an = r["interfaces"][0]["sigma_cm2"] * (1 - tcr / 25)
    assert 2 < tcr < 8
    assert abs(r["summary"]["ns_total"] - ns_an) / ns_an < 0.15
    assert res[3]["summary"]["ns_total"] < 0.15 * r["summary"]["ns_total"]
    # surface pinned within ~kT-scale of the donor level, donors only partly ionized
    assert abs(r["summary"]["surface_Ec_minus_EF"] - 1.65) < 0.05
    assert 0 < r["surface_sigma"]["states_ionized_fraction"] < 1


def test_surface_dit_pins_at_neutral_level():
    d = _ex("gaas_schottky.band.json")
    d["top_contact"] = {"type": "free", "surface_states": {"enabled": True, "model": "dit", "dit": 1e15, "cnl": 0.8}}
    r = api.equilibrium(d)
    assert r["summary"]["converged"]
    assert abs(r["summary"]["surface_Ec_minus_EF"] - 0.8) < 0.02      # strong pinning: like a 0.8 eV Schottky barrier
    assert r["summary"]["surface_states_sigma"] < 0                    # n-type: states hold negative charge
    s = _ex("gaas_schottky.band.json")
    rs = api.equilibrium(s)
    assert abs(r["summary"]["ns_total"] - rs["summary"]["ns_total"]) / rs["summary"]["ns_total"] < 0.05


def test_surface_acceptors_deplete_n_gaas():
    d = _ex("gaas_schottky.band.json")
    d["top_contact"] = {"type": "free"}
    flat = api.equilibrium(d)["summary"]["Ec_surface"]
    d["top_contact"]["surface_states"] = {"enabled": True, "model": "acceptor", "density": 1e12, "level": 0.7}
    r = api.equilibrium(d)
    assert r["summary"]["converged"]
    assert r["summary"]["surface_states_sigma"] < 0
    assert r["summary"]["Ec_surface"] > flat + 0.2                    # band bending up (depletion)
    # Gauss: trapped surface charge + the semiconductor charge = 0 (free, field-free bottom contact region)
    net = r["summary"]["surface_states_sigma"] + (r["summary"]["ps_total"] - r["summary"]["ns_total"]) + 1e17 * 300e-7 + 1e18 * 200e-7
    assert abs(net) < 0.02 * abs(r["summary"]["surface_states_sigma"])


# ---------------------------------------------------------------- parameter sweeps
def test_sweep_point_warm_start_matches_cold():
    d = _ex("si_mos_flatband.band.json")
    out = []
    for vg in (-1.0, -0.5, 0.0, 0.5):
        d["top_contact"]["voltage"] = vg
        warm = json.loads(api.sweep_point(json.dumps(d), True))
        cold = api.equilibrium(d)
        assert warm["ok"] and warm["summary"]["converged"]
        assert abs(warm["summary"]["Q_semiconductor"] - cold["summary"]["Q_semiconductor"]) <= 1e-6 * abs(cold["summary"]["Q_semiconductor"]) + 1e-15
        out.append(warm["summary"]["Q_semiconductor"])
    assert all(b < a for a, b in zip(out, out[1:]))        # more gate voltage, more negative semiconductor charge


def test_low_frequency_cv_limits():
    """Accumulation and strong inversion approach C_ox; the minimum is near the depletion capacitance."""
    d = _ex("si_mos_flatband.band.json")
    tox = d["stack"][0]["thickness"] * 1e-7                       # cm
    cox = 3.9 * EPS0 * 1e-2 / tox                                  # F/cm^2 (EPS0 in F/m)
    def C(v, dv=0.02):
        q = []
        for x in (v - dv, v + dv):
            d["top_contact"]["voltage"] = x
            q.append(api.equilibrium(d)["summary"]["Q_semiconductor"])
        return -(q[1] - q[0]) / (2 * dv)
    assert 0.85 < C(-3.0) / cox < 1.0
    assert 0.85 < C(3.0) / cox < 1.0
    assert C(0.0) < 0.3 * cox


# ---------------------------------------------------------------- group-IV (Si/Ge/SiGe) strain
def _iv_layer(mat, x, sub, sx, iv=True):
    from band_sim import structure as ST
    d = {"substrate": {"material": sub, "x": sx}, "stack": [{"kind": "layer", "material": mat, "x": x, "thickness": 10}],
         "top_contact": {"type": "ohmic"}, "polarization": {"iv_strain": iv}}
    return ST.build(d)["layers"][0]["mid"], M.alloy(sub, sx, 0, 300)


def test_sige_on_si_compressive():
    m, si = _iv_layer("SiGe", 0.3, "Si", 0)
    v = {q["name"]: q["E"] for q in m["valleys"]}
    h = {q["name"]: q["E"] for q in m["holes"]}
    assert m["strain"]["exx"] < 0 < m["strain"]["ezz"]
    assert v["Δ4"] < v["Δ2"]                       # compressive: in-plane valleys lowest
    assert h["hh"] > h["lh"]                       # compressive: heavy hole on top
    assert 0.17 < m["Ev"] - si["Ev"] < 0.25        # People-Bean / Rieger-Vogl about 0.2 eV
    assert abs(m["Ec"] - si["Ec"]) < 0.08          # nearly flat conduction band (type II, small)
    g, _ = _iv_layer("Ge", 0, "Si", 0)
    assert 0.70 < g["Ev"] - si["Ev"] < 0.78        # strained Ge on Si: about 0.74 eV (People and Bean)
    off, _ = _iv_layer("SiGe", 0.3, "Si", 0, iv=False)
    assert off["strain"] is None


def test_strained_si_on_relaxed_sige_tensile():
    m, sg = _iv_layer("Si", 0, "SiGe", 0.3)
    v = {q["name"]: q["E"] for q in m["valleys"]}
    h = {q["name"]: q["E"] for q in m["holes"]}
    assert v["Δ2"] < v["Δ4"] and h["lh"] > h["hh"]
    assert 0.15 < sg["Ec"] - m["Ec"] < 0.19        # electron well in Si, ~0.17 eV (HSE, arXiv:2603.13219)
    assert 0.03 < sg["Ev"] - m["Ev"] < 0.08        # valence offset ~0.06 eV (same source)
    # hole DOS kept equal to unstrained Si's when the band splits
    assert abs(m["holes"][0]["m"] ** 1.5 + m["holes"][1]["m"] ** 1.5 - 1.15 ** 1.5) < 1e-9


def test_sige_hole_dos_continuous_with_si():
    a = M.alloy("Si", 0, 0, 300); b = M.alloy("SiGe", 1e-4, 0, 300)
    dos = lambda m: sum(h["m"] ** 1.5 for h in m["holes"])
    assert abs(dos(a) - dos(b)) / dos(a) < 1e-3


# ---------------------------------------------------------------- depletion-approximation overlay
def test_depletion_overlay_pn_textbook():
    r = api.equilibrium(_ex("si_pn_junction.band.json"))
    d = r["bands"]["depletion"]
    assert d["kind"] == "pn"
    kT = KB_EV * 300
    ni = 1.0e10                                                     # approximate, cm^-3
    assert abs(d["Vbi"] - kT * np.log(1e17 * 1e17 / ni ** 2)) < 0.03
    eps = 11.7 * EPS0
    W = np.sqrt(2 * eps * d["Vbi"] / Q * (1 / 1e23 + 1 / 1e23)) * 1e9
    assert abs(d["W"] - W) / W < 1e-6
    assert abs(d["xn"] * d["Nd"] - d["xp"] * d["Na"]) < 1e-6 * d["xn"] * d["Nd"]
    # the overlay reproduces Vbi and the triangle peak, and the full solution is close to it in Si
    assert abs(abs(d["phi"][-1] - d["phi"][0]) - d["Vbi"]) < 1e-3
    assert abs(np.max(np.abs(d["E"])) - d["Emax"]) / d["Emax"] < 0.01
    Efull = np.max(np.abs(r["field"]["E"]))
    assert abs(Efull - d["Emax"]) / d["Emax"] < 0.08


def test_depletion_overlay_schottky_and_none():
    d = api.equilibrium(_ex("gaas_schottky.band.json"))["bands"]["depletion"]
    assert d["kind"] == "schottky" and d["doping_type"] == "n"
    W = np.sqrt(2 * 12.9 * EPS0 * d["Vbi"] / (Q * 1e23)) * 1e9
    assert abs(d["W"] - W) / W < 0.02                                # GaAs eps ~12.9
    assert api.equilibrium(_ex("si_mos_flatband.band.json"))["bands"]["depletion"]["kind"] is None
