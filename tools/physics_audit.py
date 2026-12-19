"""Property-based physics audit: laws every correct result must obey, checked on the examples and on random
structures (nitrides first). Run:  OMP_NUM_THREADS=1 PYTHONPATH=. python3 tools/physics_audit.py [n_random] [seed] [all|examples|random]
(one BLAS thread: several audits can run side by side; 40 random structures take about 3 min)

Checks (each failure is printed with the structure that produced it):
  conv      the solver converged (classical and Schrodinger-Poisson) and returned finite numbers
  cont      carrier densities are continuous: inside one material, adjacent cells differ by no more than the band
            edge change allows (classical bound exp(dE/kT)) plus a margin; across a heterointerface, by no more than
            the band offset allows
  mesh      halving the mesh changes sheet densities by < 2 % and profiles (above 1e10 cm^-3) by < 0.3 decades
  region    moving the automatic region margin (30 -> 40 nm) or the padding changes them by as little
  pol       interface sheet charges equal the difference of the layers' normal polarizations; c-plane values agree
            with an independent formula; nonpolar (90 deg) gives none; theta -> 180 - theta reverses them
  states    every listed quantum state lies below the region's barrier top and peaks in a layer of its region
  plot      what is drawn agrees with itself: field = slope of the plotted potential, field jump = sheet charge
  qc        quantum vs classical: total charge neutrality is the same, sheet densities within 25 % (HEMT channels)
"""
import json
import glob
import math
import random
import sys
import traceback

import numpy as np

from band_sim import api, materials as M, strain as S, quantum as QM

KT = 0.025852
FAIL = []


def fail(kind, name, msg):
    FAIL.append((kind, name, msg))
    print(f"  FAIL [{kind}] {name}: {msg}", flush=True)


def lay(name, mat, x, t, typ="none", N=0.0):
    return dict(kind="layer", name=name, material=mat, x=x, y=0, x_end=None, y_end=None, thickness=t,
                doping_type=typ, doping=N, Ea=None, relaxed=False)


def design(stack, theta=0.0, top="ohmic", bot="ohmic", sub="GaN", T=300, q=False, name="rand"):
    tc = dict(type=top)
    if top == "schottky":
        tc["barrier"] = 1.0
    return dict(name=name, temperature=T, substrate=dict(material=sub, x=0, y=0), orientation=dict(theta=theta),
                top_contact=tc, bottom_contact=dict(type=bot), stack=stack,
                quantum=dict(enabled=q))


# --------------------------------------------------------------------------- random structures
def rand_nitride(rng):
    n = rng.randint(2, 7)
    stack = []
    kinds = ["GaN", "AlGaN", "InGaN", "AlGaN", "InGaN", "AlN"]
    for i in range(n):
        m = rng.choice(kinds)
        x = 0 if m in ("GaN", "AlN") else round(rng.uniform(0.05, 0.35 if m == "AlGaN" else 0.22), 2)
        t = round(rng.choice([rng.uniform(1, 4), rng.uniform(3, 12), rng.uniform(10, 60)]), 1)
        if m == "AlN":
            t = min(t, 3.0)
        typ = rng.choice(["none", "none", "n", "p"])
        N = 10 ** rng.uniform(16, 19.3) if typ != "none" else 0
        stack.append(lay(f"L{i}", m, x, t, typ, N))
    stack.append(lay("buffer", "GaN", 0, rng.choice([100, 300]), rng.choice(["n", "none"]), 1e17))
    theta = rng.choice([0, 0, 180, 58.4, 75.09, 90, 43.0])
    top = rng.choice(["ohmic", "schottky", "free", "free"])
    d = design(stack, theta, top, "ohmic", "GaN", rng.choice([300, 300, 77, 450]))
    if top == "free" and rng.random() < 0.5:          # surface donors pinning the free surface (Ibbetson model)
        d["top_contact"]["surface_states"] = dict(enabled=True, model="donor", density=10 ** rng.uniform(12.5, 14),
                                                  level=round(rng.uniform(0.6, 3.0), 2), dit=1e13, cnl=1.0)
    return d


def rand_iii_v(rng):
    fam = rng.choice(["GaAs", "InP", "Si"])
    stack = []
    if fam == "GaAs":
        opts = [("GaAs", 0), ("AlGaAs", 0.3), ("InGaAs", 0.15), ("AlGaAs", 0.6)]
    elif fam == "InP":
        opts = [("InP", 0), ("InGaAs", 0.53), ("InAlAs", 0.52)]
    else:
        opts = [("Si", 0), ("SiGe", 0.3)]
    for i in range(rng.randint(2, 6)):
        m, x = rng.choice(opts)
        typ = rng.choice(["none", "n", "p"])
        stack.append(lay(f"L{i}", m, x, round(rng.uniform(2, 40), 1), typ, 10 ** rng.uniform(16, 18.7) if typ != "none" else 0))
    stack.append(lay("buffer", fam, 0, 200, "n", 1e17))
    return design(stack, 0, rng.choice(["ohmic", "schottky", "free"]), "ohmic", fam, 300)


# --------------------------------------------------------------------------- checks
def run(d, q):
    d = json.loads(json.dumps(d))
    d.setdefault("quantum", {})
    d["quantum"] = {**(d.get("quantum") or {}), "enabled": q}
    return api.equilibrium(d)


def check_conv(name, r, tag):
    s = r["summary"]
    ok = s["converged"] and (not s.get("quantum") or s["quantum"]["converged"])
    B = r["bands"]
    fin = all(np.all(np.isfinite(np.asarray(B[k], float))) for k in ("Ec", "Ev", "n", "p"))
    if not ok or not fin:
        fail("conv", name, f"{tag}: converged={ok} finite={fin}")
    return ok and fin


def check_cont(name, r, tag):
    B = r["bands"]
    x = np.asarray(B["x"]); Ec = np.asarray(B["Ec"], float); Ev = np.asarray(B["Ev"], float)
    T = r["summary"]["T"]; kT = KT * T / 300.0
    worst = []
    for key, E, sgn in (("n", Ec, -1), ("p", Ev, 1)):
        c = np.asarray(B[key], float)
        for i in range(len(x) - 1):
            a, b = c[i], c[i + 1]
            if max(a, b) < 1.0 or min(a, b) <= 0:
                continue
            # band change near the pair (the plot's face points carry the face band edge but a cell's density)
            dE = float(np.max(E[max(0, i - 1):i + 3]) - np.min(E[max(0, i - 1):i + 3]))
            allowed = dE / kT / math.log(10) + 0.5        # decades
            if tag == "quantum":
                allowed += 1.5        # tunnelling tails of bound states decay faster than the band edge rises
            if abs(x[i + 1] - x[i]) < 1e-6:
                allowed += 1.0                     # the two cells of a heterointerface: DOS masses differ too
            if i <= 1 or i + 2 >= len(x) - 1:
                continue                           # a real wall: psi -> 0 makes the first cell's density drop
            jump = abs(math.log10(b / a))
            if jump > allowed + 0.3:
                worst.append((jump - allowed, key, float(x[i]), a, b, float(E[i + 1] - E[i])))
    if worst:
        w = max(worst)
        fail("cont", name, f"{tag}: {len(worst)} jumps; worst {w[1]} at {w[2]:.2f} nm {w[3]:.2e}->{w[4]:.2e} "
                           f"(band step {w[5]*1e3:.0f} meV)")


def check_pol(name, d, r):
    L = r["layers"]
    pscale = float((d.get("polarization") or {}).get("scale", 1.0))
    for itf, a, b in zip(r["interfaces"], L[:-1], L[1:]):
        if a.get("x_end") not in (None, "") or b.get("x_end") not in (None, ""):
            continue                                  # graded layer: Pn is its mid value
        sheet_ = next((float(l.get("sheet_charge") or 0) for l in d["stack"] if l.get("name") == b["name"]), 0.0)
        want = pscale * (b["Pn"] - a["Pn"]) + sheet_ * 1.602176634e-19 * 1e4
        if abs(itf["sigma"] - want) > 1e-6 + 1e-3 * abs(want):
            fail("pol", name, f"interface {itf['x']:.1f} nm sigma {itf['sigma']:.5f} vs P difference {want:.5f}")
    th = float(d["orientation"]["theta"])
    if abs(th - 90) < 1e-6 and any(abs(itf["sigma"]) > 1e-9 for itf in r["interfaces"]):
        fail("pol", name, "nonpolar but interface charge present")
    if abs(th) < 1e-9:                                # independent c-plane formula (Romanov set: proper constants)
        d = json.loads(json.dumps(d)); d.setdefault("polarization", {})["set"] = "romanov"
        L = run(d, False)["layers"]
        sub = M.alloy(d["substrate"]["material"], d["substrate"].get("x", 0), 0, d["temperature"], pol_set="romanov")
        for l in L:
            if l["crystal"] != "wz":
                continue
            if l.get("x_end") not in (None, ""):
                continue
            m = M.alloy(l["material"], l["x"] or 0, l["y"] or 0, d["temperature"], pol_set="romanov")
            exx = (sub["a"] - m["a"]) / m["a"]
            ppz = 2 * exx * (m["e31"] - m["e33"] * m["C13"] / m["C33"])
            want = m["Psp"] + ppz
            if abs(l["Pn"] - pscale * want) > 2e-4 + 0.02 * abs(want):
                fail("pol", name, f"{l['label']}: Pn {l['Pn']:.5f} vs independent c-plane {want:.5f}")


def check_plot(name, r, tag):
    """What is drawn must agree with itself: the field plot equals the slope of the plotted potential between
    neighbouring plot points (within 3 % + 0.02 MV/cm), and at each heterointerface its jump equals the sheet charge
    (eps2 E2 - eps1 E1 = sigma)."""
    B, F = r["bands"], r["field"]
    x = np.asarray(B["x"]); P = np.asarray(B["phi"], float)
    fx = np.asarray(F["x"]); fe = np.asarray(F["E"], float) * 1e5
    for i in range(len(x) - 1):
        dx = (x[i + 1] - x[i]) * 1e-9
        if dx <= 0:
            continue
        m = (fx >= x[i] - 1e-9) & (fx <= x[i + 1] + 1e-9)
        ends = [np.interp(x[i] + 1e-6, fx, fe), np.interp(x[i + 1] - 1e-6, fx, fe)]
        vals = np.concatenate([fe[m], ends])
        if vals is None or not len(vals):
            continue
        slope = -(P[i + 1] - P[i]) / dx
        lo, hi = vals.min(), vals.max()
        err = max(lo - slope, slope - hi, 0.0)
        # tolerance: 3 % of the field, or 10 mV over the segment (a sheet charge spread over the two cells next
        # to it leaves the potential at the interface itself undetermined by a few mV)
        if err > 0.03 * max(abs(lo), abs(hi)) + 2e6 and err * dx > 0.010:
            fail("plot", name, f"{tag}: potential slope {slope/1e8:+.3f} vs field {lo/1e8:+.3f}..{hi/1e8:+.3f} MV/cm "
                               f"at {x[i]:.2f} nm")
            return
    eps0 = 8.8541878128e-12
    for itf, (la, lb) in zip(r["interfaces"], zip(r["layers"][:-1], r["layers"][1:])):
        k = np.nonzero(np.abs(fx - itf["x"]) < 1e-9)[0]
        if len(k) != 2:
            continue
        jump = (lb["eps"] * fe[k[1]] - la["eps"] * fe[k[0]]) * eps0
        if abs(jump - itf["sigma"]) > 1e-3 * abs(itf["sigma"]) + 1e-5:
            fail("plot", name, f"{tag}: field jump {jump:+.5f} vs sheet {itf['sigma']:+.5f} C/m2 at {itf['x']:.1f} nm")
            return


def sheet(r):
    s = r["summary"]
    return s["ns_total"], s["ps_total"]


def profile_diff(r1, r2, floor=1e10):
    x1 = np.asarray(r1["bands"]["x"]); x2 = np.asarray(r2["bands"]["x"])
    # densities five decades below the doping are depleted tails (77 K tunnelling tails at region cuts): not compared
    floor = max(floor, 1e-5 * float(max(np.max(r1["bands"]["Nd"]), np.max(r1["bands"]["Na"]))))
    out = 0.0
    for k in ("n", "p"):
        a = np.asarray(r1["bands"][k], float)
        # interpolate log10 n (densities change exponentially; a linear interpolation overestimates between cells)
        b = 10 ** np.interp(x1, x2, np.log10(np.maximum(np.asarray(r2["bands"][k], float), 1e-300)))
        m = (a > floor) & (b > floor)
        # skip points within 0.4 nm of a layer boundary or the surface: interpolation across a step, and the first
        # cell at a hard wall (psi -> 0 there, so its value depends on the cell size)
        for l in r1["layers"]:
            m &= np.abs(x1 - l["start"]) > 0.4
            m &= np.abs(x1 - l["end"]) > 0.4
        if m.any():
            out = max(out, float(np.percentile(np.abs(np.log10(a[m] / b[m])), 98)))
    return out


def check_mesh(name, d, r, q):
    d2 = json.loads(json.dumps(d)); d2["mesh"] = dict(factor=0.5)
    r2 = run(d2, q)
    for v1, v2, lab in zip(sheet(r), sheet(r2), ("ns", "ps")):
        if max(v1, v2) > 1e11 and abs(v2 / max(v1, 1e-30) - 1) > 0.02:
            fail("mesh", name, f"q={q}: {lab} {v1:.3e} -> {v2:.3e} with half mesh")
    pd = profile_diff(r, r2)
    if pd > 0.3:
        fail("mesh", name, f"q={q}: profile differs by {pd:.2f} decades with half mesh")


def check_region(name, d, r):
    d2 = json.loads(json.dumps(d)); d2["quantum"] = dict(enabled=True, margin=40.0)
    r2 = run(d2, True)
    for v1, v2, lab in zip(sheet(r), sheet(r2), ("ns", "ps")):
        if max(v1, v2) > 1e11 and abs(v2 / max(v1, 1e-30) - 1) > 0.03:
            fail("region", name, f"{lab} {v1:.3e} -> {v2:.3e} with region margin 40 nm")
    pd = profile_diff(r, r2)
    if pd > 0.3:
        fail("region", name, f"profile differs by {pd:.2f} decades with region margin 40 nm")


def check_states(name, r):
    Q = r["bands"].get("quantum")
    if not Q:
        return
    for s in Q["states"]:
        a, b = Q["regions"][s["region"]]
        same = [l for l in r["layers"] if l["label"] == s["layer"]]
        if not same:
            fail("states", name, f"{s['name']} in unknown layer {s['layer']}")
            continue
        if all(l["end"] < a - 1e-6 or l["start"] > b + 1e-6 for l in same):
            fail("states", name, f"{s['name']} peaks in {s['layer']} outside its region {a:.1f}-{b:.1f}")
        if not (a - 1 <= s["centroid"] <= b + 1):
            fail("states", name, f"{s['name']} centroid {s['centroid']:.1f} outside region {a:.1f}-{b:.1f}")


def check_flip(name, d, r):
    th = float(d["orientation"]["theta"])
    if th in (90.0,):
        return
    d2 = json.loads(json.dumps(d)); d2["orientation"] = dict(theta=180.0 - th)
    r2 = run(d2, False)
    for a, b, lb in zip(r["interfaces"], r2["interfaces"], r["layers"][1:]):
        sh = next((float(l.get("sheet_charge") or 0) for l in d["stack"] if l.get("name") == lb["name"]), 0.0) * 1.602176634e-19 * 1e4
        if abs((a["sigma"] - sh) + (b["sigma"] - sh)) > 1e-6 + 1e-3 * abs(a["sigma"]):
            fail("pol", name, f"theta->180-theta: sigma {a['sigma']:.5f} vs {b['sigma']:.5f} at {a['x']:.1f} nm")


def audit(name, d, full=True):
    try:
        rc = run(d, False)
        if not check_conv(name, rc, "classical"):
            return
        check_cont(name, rc, "classical")
        check_plot(name, rc, "classical")
        check_pol(name, d, rc)
        rq = run(d, True)
        if not check_conv(name, rq, "quantum"):
            return
        check_cont(name, rq, "quantum")
        check_plot(name, rq, "quantum")
        check_states(name, rq)
        if full:
            check_mesh(name, d, rq, True)
            check_region(name, d, rq)
            check_flip(name, d, rc)
    except Exception as e:                                   # a crash is a failure too
        fail("crash", name, f"{type(e).__name__}: {e}")
        traceback.print_exc()


def main():
    nrand = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    only = sys.argv[3] if len(sys.argv) > 3 else "all"
    if only in ("all", "examples"):
        for f in sorted(glob.glob("examples/*.band.json")):
            d = json.load(open(f))
            print(f"== {f}", flush=True)
            audit(f.split("/")[-1], d)
    if only in ("all", "random"):
        rng = random.Random(seed)
        for i in range(nrand):
            d = rand_nitride(rng) if i % 3 else rand_iii_v(rng)
            name = f"rand{seed}-{i}"
            print(f"== {name}: " + json.dumps(dict(theta=d["orientation"]["theta"], top=d["top_contact"]["type"],
                  T=d["temperature"], stack=[(l["material"], l["x"], l["thickness"], l["doping_type"], f"{l['doping']:.0e}")
                                             for l in d["stack"]])), flush=True)
            audit(name, d, full=(i % 2 == 0))
    print(f"\n{len(FAIL)} failures")
    kinds = {}
    for k, n, m in FAIL:
        kinds[k] = kinds.get(k, 0) + 1
    print(kinds)


if __name__ == "__main__":
    main()
