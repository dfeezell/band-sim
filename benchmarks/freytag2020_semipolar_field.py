"""Benchmark: polarization field in semipolar InGaN/GaN quantum wells.

Data: Freytag et al., Appl. Phys. Lett. 116, 062106 (2020), Table I: their own (20-21) and (20-2-1) electroreflectance
results (3 x 3.3 nm wells, 13 nm GaN barriers, pin diodes) and five earlier measurements on (10-11), (11-22),
(10-1-1) and (11-2-2). F_pol there (their Eq. 1) is the field step between well and barrier, i.e. dP_n / eps,
negative when it points like the c-plane field (opposing the built-in field of a p-up diode). The (20-21) value is
an estimate (flat band not reached); (20-2-1) is from the flat-band voltage.

Prints the simulated F_pol (kV/cm) for each polarization set, with the shear term 2 e15 eps13 (as in the code,
engineering shear strain) and with e15 eps13 (Romanov 2006, Eq. 14). Run:
    PYTHONPATH=. python3 benchmarks/freytag2020_semipolar_field.py [sets ...]
"""
import json
import sys

import numpy as np

from band_sim import api, strain

EPS0 = 8.8541878e-12
# (label, theta deg, In fraction x, measured F_pol kV/cm, uncertainty or None)
# Shen et al., APL 95, 033503 (2009) (ref 25 of Freytag): nominal In 0.15, 4 nm; atom probe 13 %, 3.5 nm (used here).
# Grown toward N-polarity (theta = 118 deg in our convention), field c-plane-like (opposite to the built-in field).
CASES = [("(10-11) ref 23", 62, 0.15, -100, 100), ("(11-22) ref 24", 58, 0.12, 575, 150),
         ("(10-1-1) Shen 2009", 118, 0.13, -840, 150), ("(11-22) ref 26", 58, 0.38, 680, 200),
         ("(11-2-2) ref 26", 122, 0.49, -260, 200), ("(20-21) Freytag", 75, 0.13, 330, None),
         ("(20-2-1) Freytag", 105, 0.18, -458, 70)]
_ORIG = strain.wz_polarization


def _no_factor2(mat, eps, th):
    m = dict(mat); m["e15"] = 0.5 * mat["e15"]
    return _ORIG(m, eps, th)


def _layer(name, mat, x, t):
    return dict(kind="layer", name=name, material=mat, x=x, y=0, thickness=t, doping_type="none", doping=0)


def step_field(theta, x, pol_set):
    """dP_n / eps of the well (kV/cm), well minus barrier."""
    d = dict(name="s", temperature=300, substrate=dict(material="GaN", x=0, y=0), orientation=dict(theta=theta),
             polarization=dict(set=pol_set), top_contact=dict(type="ohmic"), bottom_contact=dict(type="ohmic"),
             stack=[_layer("b", "GaN", 0, 10), _layer("w", "InGaN", x, 3)])
    b, w = json.loads(api.layer_properties(d))["layers"]
    eps = w.get("eps") or (9.5 * (1 - x) + 15.3 * x)        # InGaN, linear (Romanov table)
    return (w["Pn"] - b["Pn"]) / (EPS0 * eps) / 1e5


def f_pol(theta, x, pol_set, factor2=True):
    strain.wz_polarization = _ORIG if factor2 else _no_factor2
    try:
        s0 = np.sign(step_field(0, 0.15, pol_set))       # Freytag's sign: c-plane-like field negative
        return -s0 * step_field(theta, x, pol_set)
    finally:
        strain.wz_polarization = _ORIG


def main(sets):
    print(f"{'':22s}" + " ".join(f"{c[0]:>17s}" for c in CASES))
    print(f"{'measured':22s}" + " ".join(f"{c[3]:+12.0f}" + (f" ±{c[4]:3d}" if c[4] else "     ") for c in CASES))
    for ps in sets:
        for f2 in (True, False):
            row = [f_pol(th, x, ps, f2) for _, th, x, _, _ in CASES]
            print(f"{ps[:13]:13s} {'2e15' if f2 else ' e15'}    " + " ".join(f"{v:+12.0f}     " for v in row))


if __name__ == "__main__":
    main(sys.argv[1:] or ["romanov", "prodhomme2013", "ambacher2021", "karpov2007"])
