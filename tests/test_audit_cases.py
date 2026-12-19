"""Regression tests for the problems the property-based audit (tools/physics_audit.py) found on random structures
(Dec 2026). Each case is the random structure that exposed the problem."""
import json
import math
import os

import numpy as np

from band_sim import api

KT = 0.025852


def _case(name, quantum=None, **q):
    with open(os.path.join(os.path.dirname(__file__), "audit_cases", name + ".json")) as fh:
        d = json.load(fh)
    if quantum is not None:
        d["quantum"] = {"enabled": quantum, **q}
    return d


def _max_jump(r, key, x0=None, x1=None):
    """Largest jump (decades) between neighbouring points beyond what the band edge change allows."""
    B = r["bands"]
    x = np.asarray(B["x"]); c = np.asarray(B[key], float)
    E = np.asarray(B["Ec" if key == "n" else "Ev"], float)
    kT = KT * r["summary"]["T"] / 300.0
    worst = 0.0
    for i in range(2, len(x) - 3):
        if x0 is not None and not (x0 <= x[i] <= x1):
            continue
        a, b = c[i], c[i + 1]
        if max(a, b) < 1.0 or min(a, b) <= 0 or abs(x[i + 1] - x[i]) < 1e-6:
            continue
        dE = float(np.max(E[i - 1:i + 3]) - np.min(E[i - 1:i + 3]))
        worst = max(worst, abs(math.log10(b / a)) - dE / kT / math.log(10))
    return worst


def test_low_temperature_free_surface_converges():
    # 77 K, nonpolar, Mg-doped AlGaN at a free surface: Newton cycled between two states (deep acceptors frozen out)
    for T in (77, 40):
        d = _case("r1-20", False)
        d["temperature"] = T
        r = api.equilibrium(d)
        assert r["summary"]["converged"], T
    d = _case("r1-20", True)
    r = api.equilibrium(d)
    assert r["summary"]["converged"] and r["summary"]["quantum"]["converged"]


def test_tunnelling_tail_continuous_into_classical_neighbour():
    # a well's bound-state tail reaches past the cut into a region that held no carriers of its own: it was faded
    # into the classical density there, 16 decades lower
    r = api.equilibrium(_case("r1-5", True))
    assert _max_jump(r, "n", 100, 112) < 2.0


def test_surface_carriers_inside_region():
    # a region stopping 2 nm short of the surface left the surface electron sheet classical and cut in two
    r = api.equilibrium(_case("r1-28", True))
    assert r["bands"]["quantum"]["regions"][0][0] == 0.0
    r40 = api.equilibrium(_case("r1-28", True, margin=40.0))
    assert abs(r["summary"]["ns_total"] / r40["summary"]["ns_total"] - 1) < 0.01


def test_region_runs_through_doping_interface():
    # InGaN 0.17 / 0.15 is not a heterointerface: the region used to stop there and cut the electrons in two
    r = api.equilibrium(_case("r3-37", True))
    assert r["bands"]["quantum"]["regions"][0][0] == 0.0
    assert _max_jump(r, "n", 5, 20) < 2.0


def test_well_of_two_layers_is_one_region():
    # AlN / InGaN 0.18 / InGaN 0.21 / AlN: a 12 nm well made of two layers was split at its middle
    r = api.equilibrium(_case("r3-5", True))
    regs = r["bands"]["quantum"]["regions"]
    assert any(a <= 4.7 and b >= 16.7 for a, b in regs)
    for i, (a, b) in enumerate(regs[1:]):
        assert a >= regs[i][1] - 1e-6                 # regions never overlap


def test_ohmic_contact_is_not_a_hard_wall():
    # a region reaching an ohmic contact put psi = 0 there and depleted the holes of the first nanometres
    r = api.equilibrium(_case("r4-30", True, margin=40.0))
    rc = api.equilibrium(_case("r4-30", False))
    assert r["bands"]["quantum"]["regions"][0][0] == 0.0
    assert abs(math.log10(r["bands"]["p"][1] / rc["bands"]["p"][1])) < 0.3


def test_states_belong_to_their_region():
    # a resonance found in the padding of one region was listed there as well as in the neighbouring region
    r = api.equilibrium(_case("r3-1", True))
    Q = r["bands"]["quantum"]
    for s in Q["states"]:
        a, b = Q["regions"][s["region"]]
        assert a - 1 <= s["centroid"] <= b + 1, s["name"]


def test_surface_donors_thick_barrier_converges():
    # Heikman et al. benchmark: 30 nm Al0.32GaN with surface donors 1.7 eV below E_c. The clipped Newton step was not
    # a descent direction and the line search stalled (2DEG 4e14 instead of 1.6e13)
    r = api.equilibrium(_case("heikman30", False))
    assert r["summary"]["converged"]
    assert 1.4e13 < r["summary"]["ns_total"] < 1.8e13


def test_dense_surface_states_far_from_fermi_level_converge():
    # 7e13 cm^-2 surface donors on AlN at a free semipolar surface: Newton could not cross the flat surface-state
    # step from the neutral start; the density is now ramped up from 1 %
    r = api.equilibrium(_case("r4-13", False))
    assert r["summary"]["converged"]


def test_surface_inversion_layer_under_schottky_contact_is_quantized():
    # holes under a 1.0 eV barrier on InGaAs (gap 0.75 eV) sat 17 nm outside the nearest region and stayed classical
    r = api.equilibrium(_case("r2-12", True))
    assert r["bands"]["quantum"]["regions"][0][0] == 0.0
    r40 = api.equilibrium(_case("r2-12", True, margin=40.0))
    assert abs(r["summary"]["ps_total"] / r40["summary"]["ps_total"] - 1) < 0.03


def test_plots_agree_with_themselves():
    # field drawn = slope of the drawn potential, and its jump at each interface = the sheet charge there
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
    import physics_audit as A
    A.FAIL.clear()
    for name in ("ingan_mqw_led_semipolar", "algan_gan_hemt_surface_donors", "gan_mos_hemt", "si_mos_inversion"):
        with open(os.path.join(os.path.dirname(__file__), "..", "examples", name + ".band.json")) as fh:
            d = json.load(fh)
        A.check_plot(name, api.equilibrium(d), "classical")
    assert not A.FAIL, A.FAIL
