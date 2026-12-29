"""Feezell et al., J. Display Technol. 9, 190 (2013), Figs. 3-5: a 3 nm In0.23Ga0.77N single quantum well between
n-GaN (1e18 cm^-3) and p-GaN (2e19 cm^-3), on c-plane, semipolar (20-21) and (20-2-1), and nonpolar m-plane,
simulated in that paper with SiLENSe. It plots the peak wavelength (Fig. 4) and the square of the ground-state
electron-hole overlap (Fig. 5) against current density.

GaMMA-Band solves drift-diffusion with classical carriers under bias, so the subbands here are computed afterwards on
the self-consistent band profile at each current (Schrodinger on the drift-diffusion potential). The emission energy is
taken as e1 - h1 (no exciton, no thermal broadening: the paper's peak is a little below that).

Run from the repository root:  PYTHONPATH=. python3 benchmarks/feezell2013_sqw_led.py [textbook|romanov2006] [thermionic] [hydrostatic|yan2014|cc1996]
"""
import sys, json, numpy as np
from band_sim import api, quantum as Q

PLANES = [("c-plane (0001)", 0.0), ("(20-21)", 75.09), ("(20-2-1)", 104.91), ("m-plane (10-10)", 90.0)]
# read off the paper's Figs. 4 and 5 at 1, 10 and 100 A/cm^2 (+-0.3 nm, +-0.01)
PAPER = {"c-plane (0001)": ((470.3, 467.9, 465.1), (0.29, 0.32, 0.35)),
         "(20-21)": ((462.7, 460.0, 457.2), (0.45, 0.52, 0.61)),
         "(20-2-1)": ((453.7, 453.5, 452.8), (0.885, 0.895, 0.905)),
         "m-plane (10-10)": ((454.3, 453.5, 452.5), (0.84, 0.88, 0.93))}
JS = (1.0, 10.0, 100.0)


def design(theta, shear, te, cb="vm2003"):
    L = lambda name, mat, x, t, typ, N: dict(kind="layer", name=name, material=mat, x=x, y=0, x_end=None, y_end=None,
                                             thickness=t, doping_type=typ, doping=N, Ea=None, relaxed=False)
    return dict(name="Feezell 2013 SQW", temperature=300, substrate=dict(material="GaN", x=0, y=0),
                orientation=dict(theta=theta), polarization=dict(scale=1.0, spontaneous=True, piezo=True, shear=shear, strain_set=cb),
                top_contact=dict(type="ohmic"), bottom_contact=dict(type="ohmic"),
                bias=dict(thermionic=te, tunnel=False),
                stack=[L("p-GaN", "GaN", 0, 100, "p", 2e19), L("InGaN SQW", "InGaN", 0.23, 3, "none", 0),
                       L("n-GaN", "GaN", 0, 200, "n", 1e18)])


def ground_pair(st, Ec, Ev):
    """e1 - h1 (eV) and |<e1|h1>|^2 on the given band profile, in a 30 nm window around the well."""
    x = np.asarray(st["x"]); well = np.nonzero(np.asarray(st["layer"]) == 1)[0]
    c0, c1 = np.searchsorted(x, x[well[0]] - 15), np.searchsorted(x, x[well[-1]] + 15)
    h = np.asarray(st["h"])[c0:c1 + 1]
    wl = (well - c0)
    Ec0, Ev0 = np.asarray(Ec)[c0:c1 + 1], np.asarray(Ev)[c0:c1 + 1]
    best = {}
    for kind in ("e", "h"):
        for lab, (E, mz, md) in Q._band_arrays(st, c0, c1, kind).items():
            off = E - (np.asarray(st["Ec"]).min(axis=0) if kind == "e" else np.asarray(st["Ev"]).max(axis=0))[c0:c1 + 1]
            V = (Ec0 + off) if kind == "e" else -(Ev0 + off)
            w, psi = Q.eigenstates(V, mz, h, signed=True)
            inw = np.sum(psi[:, wl] ** 2 * h[wl], axis=1)      # lowest state with most of its weight in the well
            k = int(np.argmax(inw > 0.3))                       # (not a state of a triangular notch outside it)
            if inw[k] > 0.3 and (kind not in best or w[k] < best[kind][0]):
                best[kind] = (w[k], psi[k])
    (Ee, pe), (Eh, ph) = best["e"], best["h"]
    return Ee + Eh, float(np.sum(pe * ph * h)) ** 2


def step(V):
    r = json.loads(api.bias_step(V))
    if not r.get("ok", True):
        raise RuntimeError(r)
    return r


def run(theta, shear, te, cb="vm2003"):
    r = json.loads(api.bias_begin(design(theta, shear, te, cb)))
    assert r.get("ok", True), r
    out, V, dV = [], 2.0, 0.05
    p = step(V)
    for Jt in JS:
        while p["J"] < Jt:                                   # walk up, then bisect onto the target current
            lo = V; V += dV; p = step(V)
        hi = V
        for _ in range(12):
            if abs(np.log(p["J"] / Jt)) < 0.02:
                break
            Vm = 0.5 * (lo + hi); pm = step(Vm)
            if pm["J"] < Jt: lo = Vm
            else: hi = Vm
            p, V = pm, Vm
        st = api._BIAS["dev"].st
        Eg, ov = ground_pair(st, p["Ec"], p["Ev"])
        out.append((p["V"], p["J"], 1239.84 / Eg, ov))
    return out


if __name__ == "__main__":
    shear = sys.argv[1] if len(sys.argv) > 1 else "textbook"
    te = "thermionic" in sys.argv
    cb = "hydrostatic" if "hydrostatic" in sys.argv else ("yan2014" if "yan2014" in sys.argv else ("cc1996" if "cc1996" in sys.argv else "vm2003"))
    print(f"shear {shear}, thermionic {te}, nitride strain set {cb}")
    print(f"{'plane':18s} {'J A/cm2':>8s} {'V':>6s} {'lambda nm':>10s} {'paper':>6s} {'overlap^2':>9s} {'paper':>6s}")
    for name, th in PLANES:
        for Jt, (V, J, lam, ov), lp, op in zip(JS, run(th, shear, te, cb), *PAPER[name]):
            print(f"{name:18s} {J:8.2f} {V:6.3f} {lam:10.1f} {lp:6.1f} {ov:9.3f} {op:6.3f}", flush=True)
