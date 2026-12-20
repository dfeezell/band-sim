"""Benchmark: AlN/GaN 2DEG sheet density vs AlN thickness.

Data: Y. Cao and D. Jena, Appl. Phys. Lett. 90, 182112 (2007), Fig. 2(a) (read from the figure; units 1e13 cm^-2).
Structure as in the paper: thin AlN on ~143 nm undoped GaN (MBE, semi-insulating GaN template), surface barrier
3.0 eV (the value the authors used: "a free-surface barrier height of 3.0 eV"), Schrodinger-Poisson.

The paper also shows the authors' own Schrodinger-Poisson results: without strain-induced shrinkage of the AlN gap
(blue, conduction-band offset 2.1 eV) and with it (red, the shrinkage put into the conduction-band offset).
GAMMA-Band uses the VM2003 deformation potentials, which put most of the AlN gap shrinkage (0.53 eV) into the
valence band (Ev +0.64 eV, Ec +0.10 eV), so its strained offset (2.0 eV) is close to the authors' unstrained one.

Run: PYTHONPATH=. python3 benchmarks/cao_jena2007_aln_gan.py [polarization sets ...] [--barrier 3.0]
"""
import copy
import json
import sys

from band_sim import api

T_NM = (2.0, 2.3, 3.0, 4.0, 5.0, 6.0, 7.0)
MEAS_RT = (0.60, 1.15, 2.50, 3.55, 3.95, 5.35, 6.00)
MEAS_77 = (0.72, 1.22, 2.42, 3.10, 3.30, 4.30, 5.30)
CALC_NO_SHRINK = (2.25, None, 3.35, 4.00, 4.40, 4.70, 4.90)    # paper, blue line
CALC_SHRINK = (1.65, None, 2.85, 3.75, 4.20, 4.45, 4.70)       # paper, red line


def design(t, T=77.0, pol_set="romanov", barrier=3.0):
    base = json.load(open("examples/algan_gan_hemt.band.json"))
    d = copy.deepcopy(base)
    d["stack"][0].update(material="AlN", x=0, thickness=t, name="AlN barrier")
    d["stack"][1].update(thickness=1000, doping_type="n", doping=1e15)
    d["temperature"] = T
    d["top_contact"] = {"type": "schottky", "barrier": barrier}
    d.setdefault("polarization", {})["set"] = pol_set
    d["quantum"] = {"enabled": True}
    return d


def main(argv):
    barrier = 3.0
    if "--barrier" in argv:
        i = argv.index("--barrier"); barrier = float(argv[i + 1]); argv = argv[:i] + argv[i + 2:]
    sets = argv or ["romanov"]
    fmt = lambda v: " -- " if v is None else f"{v:4.2f}"
    print("t (nm)            " + " ".join(f"{t:4.1f}" for t in T_NM))
    print("measured RT       " + " ".join(fmt(v) for v in MEAS_RT))
    print("measured 77 K     " + " ".join(fmt(v) for v in MEAS_77))
    print("paper, no shrink  " + " ".join(fmt(v) for v in CALC_NO_SHRINK))
    print("paper, shrink     " + " ".join(fmt(v) for v in CALC_SHRINK))
    for ps in sets:
        for T in (300.0, 77.0):
            row = [api.equilibrium(design(t, T, ps, barrier))["summary"]["ns_total"] / 1e13 for t in T_NM]
            print(f"{ps[:10]:10s} {int(T):3d} K  " + " ".join(fmt(v) for v in row))


if __name__ == "__main__":
    main(sys.argv[1:])
