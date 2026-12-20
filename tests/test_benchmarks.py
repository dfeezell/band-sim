"""Published benchmarks (see benchmarks/): guard the agreement found in December 2026 so it does not drift."""
import importlib.util
import json
import copy
import os

from band_sim import api

HERE = os.path.dirname(__file__)
BASE = json.load(open(os.path.join(HERE, "..", "examples", "algan_gan_hemt_surface_donors.band.json")))


def _hemt(t, cap=0, ps="auto", x=0.32):
    d = copy.deepcopy(BASE)
    d["stack"][1]["thickness"] = 1000
    d["stack"][1]["doping"] = 1e15
    b = copy.deepcopy(d["stack"][0]); b.update(material="AlGaN", x=x, thickness=t)
    st = [b, d["stack"][1]]
    if cap:
        c = copy.deepcopy(b); c.update(name="cap", material="GaN", x=0, thickness=cap); st = [c] + st
    d["stack"] = st
    d["top_contact"]["surface_states"]["level"] = 0.95 if cap else 1.7
    d["polarization"]["set"] = ps
    r = api.equilibrium(d)
    assert r["summary"]["converged"]
    return r["summary"]["ns_total"]


def test_heikman_trends():
    # Heikman et al. 2003: 1.03e13 (10 nm), 1.45e13 (40 nm), 1.29e13 (20 nm), 5.9e12 (30 nm GaN cap on 20 nm)
    ns10, ns20, ns40 = _hemt(10, ps="karpov2007"), _hemt(20, ps="karpov2007"), _hemt(40, ps="karpov2007")
    assert ns10 < ns20 < ns40
    for v, m in ((ns10, 1.03e13), (ns20, 1.29e13), (ns40, 1.45e13)):
        assert abs(v / m - 1) < 0.15
    assert _hemt(20, cap=30, ps="karpov2007") < 0.7 * ns20          # a GaN cap lowers the 2DEG
    assert _hemt(4, ps="karpov2007") < 0.2 * ns20                    # critical thickness near 4-5 nm


def test_heikman_polarization_set_order():
    # interface charge (and 2DEG) ordering of the sets at Al0.32: Ambacher 2021 < Karpov < Romanov < Dreyer (auto)
    v = [_hemt(20, ps=p) for p in ("ambacher2021", "karpov2007", "romanov", "auto")]
    assert v == sorted(v)


def test_cao_jena_aln_gan_matches_their_solver():
    # Cao & Jena, APL 90, 182112 (2007), Fig. 2(a): their own Schrodinger-Poisson without AlN gap shrinkage
    # (surface barrier 3.0 eV) gives 2.25 / 3.35 / 4.4 / 4.9 e13 at 2 / 3 / 5 / 7 nm. GAMMA-Band (Romanov, 77 K)
    # agreed within 5 % in December 2026; the measured thin-barrier values are lower in both models (surface physics).
    spec = importlib.util.spec_from_file_location("cj", os.path.join(HERE, "..", "benchmarks", "cao_jena2007_aln_gan.py"))
    cj = importlib.util.module_from_spec(spec); spec.loader.exec_module(cj)
    cwd = os.getcwd(); os.chdir(os.path.join(HERE, ".."))
    try:
        for t, ref in ((2.0, 2.25), (3.0, 3.35), (5.0, 4.40), (7.0, 4.90)):
            r = api.equilibrium(cj.design(t, 77.0, "romanov", 3.0))
            assert r["summary"]["converged"]
            assert abs(r["summary"]["ns_total"] / 1e13 / ref - 1) < 0.05, (t, r["summary"]["ns_total"])
    finally:
        os.chdir(cwd)
