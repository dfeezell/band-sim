"""Textbook (Neamen-style) checks: abrupt Si pn junction and Si MOS threshold, complete ionization.

Neamen uses n_i = 1.5e10 cm^-3 for Si; this code's Si parameters give n_i ~ 1.07e10, so the analytic
formulas are evaluated with the simulator's own n_i. Expected differences from the depletion
approximation (majority-carrier tails, ~2kT/q) are noted in each test.
"""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from band_sim import api
from band_sim import materials as M
from band_sim.constants import Q, KB_EV, EPS0, eff_dos

EX = Path(__file__).resolve().parent.parent / "examples"
T = 300.0
kT = KB_EV * T
ES = 11.7 * EPS0 * 1e-2      # F/cm
EOX = 3.9 * EPS0 * 1e-2


def solve(d):
    r = json.loads(api.solve_equilibrium(json.dumps(d)))
    assert r["ok"], r.get("trace")
    assert r["summary"]["converged"]
    return r


def si_ni():
    m = M.alloy("Si", 0, 0, T)
    nc = sum(eff_dos(v["m"], T) for v in m["valleys"][:1]) * 1e-6
    nv = eff_dos(m["holes"][0]["m"], T) * 1e-6
    return m, nc, nv, np.sqrt(nc * nv) * np.exp(-m["Eg"] / (2 * kT))


def pn(Na, Nd, tp, tn):
    d = json.loads((EX / "si_pn_junction.band.json").read_text())
    d["stack"][0].update(thickness=tp, doping=Na, Ea=0.01)     # ~complete ionization
    d["stack"][1].update(thickness=tn, doping=Nd, Ea=0.01)
    return solve(d)


def test_neamen_pn_1e16_1e15():
    """Na = 1e16, Nd = 1e15 (Neamen's abrupt-junction example): V_bi, x_n, E_max."""
    Na, Nd = 1e16, 1e15
    r = pn(Na, Nd, 3000, 6000)
    _, _, _, ni = si_ni()
    Ec = np.array(r["bands"]["Ec"])
    vbi = Ec[0] - Ec[-1]
    assert vbi == pytest.approx(kT * np.log(Na * Nd / ni**2), abs=0.002)
    # depletion approximation with the 2kT/q majority-tail correction brackets the exact result
    W0 = np.sqrt(2 * ES * vbi / Q * (1 / Na + 1 / Nd))
    W1 = np.sqrt(2 * ES * (vbi - 2 * kT) / Q * (1 / Na + 1 / Nd))
    Emax = np.max(np.abs(r["field"]["E"])) * 1e3          # V/cm
    E0, E1 = Q * Nd * W0 * Na / (Na + Nd) / ES, Q * Nd * W1 * Na / (Na + Nd) / ES
    assert E1 * 0.99 < Emax < E0 * 1.01


def test_neamen_pn_vbi_2e17_1e15():
    """Na = 2e17, Nd = 1e15: V_bi (Neamen: 0.713 V with n_i = 1.5e10)."""
    r = pn(2e17, 1e15, 3000, 6000)
    _, _, _, ni = si_ni()
    Ec = np.array(r["bands"]["Ec"])
    assert Ec[0] - Ec[-1] == pytest.approx(kT * np.log(2e17 * 1e15 / ni**2), abs=0.002)


def test_neamen_mos_threshold():
    """p-Si Na = 1e16, 50 nm SiO2: at V_G = V_T the surface potential is 2 phi_fp and Q_s = -q Na x_dT."""
    Na, tox = 1e16, 50.0
    m, nc, nv, ni = si_ni()
    d = json.loads((EX / "si_mos_inversion.band.json").read_text())
    d["stack"][0]["thickness"] = tox
    d["stack"][1].update(doping=Na, thickness=3000, Ea=0.01)
    phifp = kT * np.log(Na / ni)
    xdT = np.sqrt(4 * ES * phifp / (Q * Na))
    Cox = EOX / (tox * 1e-7)
    ei = m["chi"] + m["Eg"] / 2 - kT / 2 * np.log(nv / nc)     # vacuum to intrinsic level
    vfb = d["top_contact"]["workfunction"] - (ei + phifp)
    vt = vfb + 2 * phifp + Q * Na * xdT / Cox
    d["top_contact"]["voltage"] = float(vfb)
    assert abs(solve(d)["summary"]["surface_potential"]) < 0.003
    d["top_contact"]["voltage"] = float(vt)
    s = solve(d)["summary"]
    assert s["surface_potential"] == pytest.approx(2 * phifp, abs=0.005)
    assert s["Q_semiconductor"] == pytest.approx(-Q * Na * xdT, rel=0.02)
