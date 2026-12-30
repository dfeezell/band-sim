"""JSON entry points used by the web page (and handy from Python).

Every function takes and returns JSON strings: {"ok": true, ...} or {"ok": false, "error": "..."}.
"""
import json
import traceback

import numpy as np

from . import materials as M
from . import strain as S
from .constants import Q, EPS0
from .structure import build, with_defaults
from .materials import VACUUM_VM
from .poisson import solve
from . import quantum as QM

VERSION = "0.3.30"


def _clean(v):
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items() if not str(k).startswith("_")}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return _clean(v.tolist())
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return f if np.isfinite(f) else None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def _wrap(fn):
    def inner(*args):
        try:
            parsed = [json.loads(a) if isinstance(a, str) and a[:1] in "{[" else a for a in args]
            return json.dumps(_clean({"ok": True, **fn(*parsed)}))
        except Exception as e:  # noqa: BLE001  (report every problem to the page)
            msg = f"{type(e).__name__}: {e}" if not isinstance(e, ValueError) else str(e)
            return json.dumps({"ok": False, "error": msg, "trace": traceback.format_exc()})
    inner.__name__ = fn.__name__
    inner.raw = fn
    return inner


# --------------------------------------------------------------------------- catalog and materials
@_wrap
def material_catalog():
    return dict(materials=M.catalog(), version=VERSION)


@_wrap
def material_info(key, x=0.0, y=0.0, T=300.0, pol_set=None, offsets="70:30", theta=0.0):
    pset = M.resolve_pol_set(pol_set, float(theta or 0.0))
    m = M.alloy(key, float(x), float(y), float(T), "vm2003" if offsets == "vm2003" else "70:30", pset)
    m["pol_set"] = pset
    return dict(material=m)


@_wrap
def material_curve(key, T=300.0, y=0.0, npts=101):
    """Band edges versus x (unstrained) for the Materials tab."""
    xs = np.linspace(0, 1, int(npts))
    rows = []
    for x in xs:
        m = M.alloy(key, float(x), float(y), float(T))
        rows.append(dict(x=float(x), Ec=m["Ec"], Ev=m["Ev"], Eg=m["Eg"], a=m["a"],
                         valleys={v["name"]: v["E"] for v in m["valleys"]}, eps=m["eps"]))
    return dict(rows=rows)


@_wrap
def orientation_angle(h, k, l, c_over_a=None):
    if c_over_a is None:
        c_over_a = M.WZ["GaN"]["c"] / M.WZ["GaN"]["a"]
    return dict(theta=S.miller_angle(int(h), int(k), int(l), float(c_over_a)))


# --------------------------------------------------------------------------- solve
def _face_phi(st, r):
    """Potential on every cell face (n+1 values), flux-weighted between neighbouring cells."""
    phi = r["phi"]
    h = st["h"]; eps = st["eps"]
    g = eps / (0.5 * h)
    f = np.empty(len(phi) + 1)
    f[1:-1] = (g[:-1] * phi[:-1] + g[1:] * phi[1:]) / (g[:-1] + g[1:])
    # A sheet charge on a face (polarization at a heterointerface) is spread by the solver over the two cells next
    # to it, which rounds the kink of the potential there; the band edges drawn at the interface take the kink back:
    # each side extrapolates its cell value with its one-sided field (D -/+ sigma/2) and the two are averaged.
    s = np.asarray(r.get("sig_int", np.zeros(len(phi) - 1)), dtype=float)
    if np.any(s):
        D = r["gf"] * (phi[:-1] - phi[1:])                 # C/m^2 through each interior face
        up = phi[:-1] - (D - 0.5 * s) / (eps[:-1] * EPS0) * 0.5 * h[:-1] * 1e-9
        dn = phi[1:] + (D + 0.5 * s) / (eps[1:] * EPS0) * 0.5 * h[1:] * 1e-9
        f[1:-1] = np.where(s != 0, 0.5 * (up + dn), f[1:-1])
    f[0] = r["phiT"] if r["phiT"] is not None else phi[0]
    f[-1] = r["phiB"] if r["phiB"] is not None else phi[-1]
    if r["phiT"] is None and len(phi) > 1:
        # free surface: the field just inside it is not zero when a sheet charge sits there (polarization, surface
        # states); extrapolate the first cell with the mean of the fields on its two faces (Gauss over the cell)
        rho = Q * (r["p"][0] - r["n"][0] + r["Ndp"][0] - r["Nam"][0])
        D1 = r["gf"][0] * (phi[0] - phi[1])
        s0 = 0.5 * float(r["sig_int"][0]) if st["layer"][0] == st["layer"][1] else 0.0
        D0 = D1 - h[0] * 1e-9 * rho - s0
        f[0] = phi[0] + 0.5 * (D0 + D1) / (eps[0] * EPS0) * 0.5 * h[0] * 1e-9
    return f


def _bulk_pol(st, r):
    """Polarization charge inside layers (graded composition) as a volume density / q (m^-3).

    Sheet charges on faces between cells of the same layer are spread over the two neighbouring half cells,
    as in the solver; faces at layer boundaries are left out (they are reported as interface sheet charges).
    """
    s = np.array(r["sig_int"], dtype=float)
    same = st["layer"][1:] == st["layer"][:-1]
    s = np.where(same, s, 0.0)
    cell = np.zeros(len(st["x"]))
    cell[:-1] += 0.5 * s
    cell[1:] += 0.5 * s
    return cell / (st["h"] * 1e-9) / Q


def _depletion(st, r, fphi, X, Ec0, Ev0):
    """Depletion-approximation overlay for the first pn junction (adjacent n and p layers), or else for a Schottky
    top contact on a doped top layer.

    The textbook model: the charge is +qN_D+ (n side) or -qN_A- (p side) inside the depletion region and zero
    outside, with abrupt edges; widths from charge neutrality and the total band bending V_bi, which is taken from the
    full solution (potential difference between the neutral regions), so the comparison isolates the depletion
    assumption itself. N is the full dopant density of each side (all dopants in the depleted region are ionized)."""
    L = st["layers"]
    phi = r["phi"]
    epsc = st["eps"] * EPS0

    def bulk_cell(li, far_top):
        cells = np.nonzero(st["layer"] == li)[0]
        return cells[0] if far_top else cells[-1]

    def ion(c, typ):
        # every dopant in the depleted region is ionized (E_F is far from the levels there): use the full N
        return (st["Nd"][c] if typ == "n" else st["Na"][c])

    boxes, out = [], None
    for li in range(len(L) - 1):
        ta, tb = L[li]["doping_type"], L[li + 1]["doping_type"]
        if {ta, tb} == {"n", "p"} and L[li]["doping"] > 0 and L[li + 1]["doping"] > 0:
            x0 = L[li]["end"]
            ca, cb = bulk_cell(li, True), bulk_cell(li + 1, False)
            Na_, Nb_ = ion(ca, ta), ion(cb, tb)
            ea, eb = epsc[ca], epsc[cb]
            V = abs(phi[cb] - phi[ca])
            wa = np.sqrt(2 * V / (Q * Na_ * (1 / ea + Na_ / (Nb_ * eb))))      # m
            wb = Na_ * wa / Nb_
            sa, sb = (1 if ta == "n" else -1), (1 if tb == "n" else -1)
            boxes = [(x0 - wa * 1e9, x0, sa * Na_, li), (x0, x0 + wb * 1e9, sb * Nb_, li + 1)]
            xn, xp = (wa, wb) if ta == "n" else (wb, wa)
            out = dict(kind="pn", junction=x0, Vbi=V, xn=xn * 1e9, xp=xp * 1e9, W=(wa + wb) * 1e9,
                       Nd=(Na_ if ta == "n" else Nb_) * 1e-6, Na=(Nb_ if ta == "n" else Na_) * 1e-6,
                       Emax=Q * Na_ * wa / ea * 1e-5, layers=[L[li]["label"], L[li + 1]["label"]])
            ref_cell = cb
            break
    if out is None:
        tc = st["design"]["top_contact"]
        t0 = L[0]["doping_type"]
        if tc.get("type") == "schottky" and t0 in ("n", "p") and L[0]["doping"] > 0:
            cb = bulk_cell(0, False)
            N = ion(cb, t0)
            V = abs(phi[cb] - fphi[0])
            W = np.sqrt(2 * epsc[cb] * V / (Q * N))
            boxes = [(0.0, W * 1e9, (1 if t0 == "n" else -1) * N, 0)]
            out = dict(kind="schottky", Vbi=V, W=W * 1e9, N=N * 1e-6, doping_type=t0, Emax=Q * N * W / epsc[cb] * 1e-5,
                       layers=[L[0]["label"]])
            ref_cell = cb
    if out is None:
        return dict(kind=None, note="The depletion-approximation overlay needs a pn junction (an n layer next to a "
                                    "p layer) or a Schottky top contact on a doped top layer.")
    warn = []
    for a, b, _, li in boxes:
        if a < L[li]["start"] - 1e-9 or b > L[li]["end"] + 1e-9:
            warn.append(f"The depletion region runs past {L[li]['label']}: the textbook result assumes it stays in one layer.")
    # integrate Poisson from the deep (bottom) side: E = 0 there, phi = phi of the reference neutral cell
    total = st["total"]
    edges = sorted({0.0, total} | {min(max(v, 0.0), total) for a, b, _, _ in boxes for v in (a, b)})
    xs = np.unique(np.concatenate([np.linspace(0.0, total, 3001)] + [np.array([e - 1e-6, e + 1e-6]) for e in edges]))
    xs = xs[(xs >= 0) & (xs <= total)]
    rho = np.zeros_like(xs)
    for a, b, Nsig, _ in boxes:
        rho[(xs >= a) & (xs <= b)] = Nsig * Q
    xf = np.concatenate([[0.0], np.cumsum(st["h"])])
    cell = np.clip(np.searchsorted(xf, xs, side="right") - 1, 0, len(st["h"]) - 1)
    eps = epsc[cell]
    xm = xs * 1e-9
    E = np.zeros_like(xs); P_ = np.zeros_like(xs)
    for i in range(len(xs) - 2, -1, -1):
        dx = xm[i + 1] - xm[i]
        E[i] = E[i + 1] - 0.5 * (rho[i] / eps[i] + rho[i + 1] / eps[i + 1]) * dx
        P_[i] = P_[i + 1] + 0.5 * (E[i] + E[i + 1]) * dx
    P_ += phi[ref_cell]
    phiX = np.interp(X, xs, P_)
    # carriers in the depletion approximation: none inside the depletion region, n = N_D - N_A (or p = N_A - N_D) outside
    xf_ = np.concatenate([[0.0], np.cumsum(st["h"])])
    cx = np.clip(np.searchsorted(xf_, X, side="right") - 1, 0, len(st["h"]) - 1)
    net = (st["Nd"] - st["Na"])[cx] * 1e-6
    inside = np.zeros(len(X), dtype=bool)
    for a, b, _, _ in boxes:
        inside |= (X > a + 1e-9) & (X < b - 1e-9)
    net = np.where(inside, 0.0, net)
    out.update(x=xs, phi=P_, E=E * 1e-5, rho=rho / Q * 1e-6, Ec=Ec0 - phiX, Ev=Ev0 - phiX,
               n=np.maximum(net, 0.0), p=np.maximum(-net, 0.0), edges=[[a, b] for a, b, _, _ in boxes], warnings=warn)
    return out


def _solve_cold(design, st, r, iv):
    """Low temperature: carrier and ionized-dopant derivatives are tiny (deep levels frozen out), so Newton from the
    neutral guess can cycle. Continue in temperature from 300 K instead, each solution starting the next."""
    T = float(st["T"])
    temps = []
    t = 300.0
    while t > T * 1.05:
        temps.append(t)
        t *= 0.8
    phi = None
    for t in temps + [T]:
        d = dict(design, temperature=t)
        s_t = st if t == T else (build(d, refine=iv, hq=QM.H_QUANTUM) if iv else build(d))
        if len(s_t["x"]) != len(st["x"]):
            return r
        rt = solve(s_t, phi0=phi) if phi is not None else solve(s_t)
        if not rt["converged"] and t != T:
            return r
        phi = rt["phi"]
    return rt if rt["converged"] else r


def _solve_surface_ramp(design, st, r, iv):
    """Dense surface states far from E_F make the top cell's charge a flat step that Newton cannot cross from a
    poor start: ramp their density up from 1 % of the set value, each solution starting the next."""
    import copy
    phi = None
    rt = r
    for f in (0.01, 0.03, 0.1, 0.3, 1.0):
        d = copy.deepcopy(design)
        ss = d["top_contact"]["surface_states"]
        for k in ("density", "dit"):
            if ss.get(k) is not None:
                ss[k] = float(ss[k]) * f
        s_t = st if f == 1.0 else (build(d, refine=iv, hq=QM.H_QUANTUM) if iv else build(d))
        if len(s_t["x"]) != len(st["x"]):
            return r
        rt = solve(s_t, phi0=phi) if phi is not None else solve(s_t)
        if not rt["converged"]:
            return r
        phi = rt["phi"]
    return rt


def equilibrium(design, phi0=None):
    """Solve the design at thermal equilibrium; return plot arrays and tables (plain Python).

    phi0: optional starting potential (same mesh) for a warm start, as used by parameter sweeps."""
    qset = QM.settings(design)
    st = build(design)
    if qset.get("enabled"):
        iv = QM.region_intervals(st, qset)
        if iv:
            st = build(design, refine=iv, hq=QM.H_QUANTUM)
    r = None
    if phi0 is not None and len(phi0) == len(st["x"]):
        r = solve(st, phi0=np.asarray(phi0, dtype=float))
        if not r["converged"]:
            r = None
    if r is None:
        r = solve(st, max_iter=80 if float(st["T"]) < 250.0 else 200)
    if not r["converged"] and float(st["T"]) < 250.0:
        r = _solve_cold(design, st, r, iv if qset.get("enabled") else None)
    if not r["converged"] and ((design.get("top_contact") or {}).get("surface_states") or {}).get("enabled"):
        r = _solve_surface_ramp(design, st, r, iv if qset.get("enabled") else None)
    qout = None
    if qset.get("enabled"):
        r_cl = r
        r, qinfo, shown = QM.schrodinger_poisson(st, r_cl, qset, solve)
        qout = _quantum_out(st, qinfo, shown, r_cl)
    phi = r["phi"]
    fphi = _face_phi(st, r)
    xf = np.concatenate([[0.0], np.cumsum(st["h"])])
    nval, nhol = st["Ec"].shape[0], st["Ev"].shape[0]

    # plot points: for each layer its top face, its cell centres and its bottom face
    X, idx, P = [], [], []
    for li in range(len(st["layers"])):
        cells = np.nonzero(st["layer"] == li)[0]
        a, b = cells[0], cells[-1]
        X += [xf[a]] + list(st["x"][cells]) + [xf[b + 1]]
        idx += [a] + list(cells) + [b]
        P += [fphi[a]] + list(phi[cells]) + [fphi[b + 1]]
    X = np.array(X); idx = np.array(idx); P = np.array(P)

    def band(arr):
        out = arr[idx] - P
        return [None if not np.isfinite(v) else float(v) for v in out]

    to_cm3 = 1e-6
    bands = dict(
        x=X,
        Ec=st["Ec"].min(axis=0)[idx] - P,
        Ev=st["Ev"].max(axis=0)[idx] - P,
        valleys=[dict(name=st["valley_names"][k], E=band(st["Ec"][k])) for k in range(nval)],
        holes=[dict(name=st["hole_names"][k], E=band(st["Ev"][k])) for k in range(nhol)],
        vacuum=VACUUM_VM - P,
        n=r["n"][idx] * to_cm3, p=r["p"][idx] * to_cm3,
        Ndp=r["Ndp"][idx] * to_cm3, Nam=r["Nam"][idx] * to_cm3,
        Nd=st["Nd"][idx] * to_cm3, Na=st["Na"][idx] * to_cm3,
        phi=P,
        rho_pol=_bulk_pol(st, r)[idx] * to_cm3,
    )
    if qout is not None:
        bands["quantum"] = qout
    bands["depletion"] = _depletion(st, r, fphi, X, st["Ec"].min(axis=0)[idx], st["Ev"].max(axis=0)[idx])
    # electric field and displacement on faces (kV/cm); boundary faces use the boundary condition
    E_face = np.empty(len(xf))
    E_face[1:-1] = -(phi[1:] - phi[:-1]) / ((st["x"][1:] - st["x"][:-1]) * 1e-9)
    # boundary faces from Gauss's law over the first / last cell: the field just inside the surface or contact. A
    # sheet charge at the surface (polarization, surface states, contact charge) sits at the boundary itself, so only
    # the cell's volume charge (and half of a graded layer's sheet on its inner face) lies between the face and the
    # neighbouring face; a free surface without that sheet would show a field ramping to zero over half a cell
    rho_v = Q * (r["p"] - r["n"] + r["Ndp"] - r["Nam"])
    D1 = r["gf"][0] * (phi[0] - phi[1]); Dn = r["gf"][-1] * (phi[-2] - phi[-1])
    hm = st["h"] * 1e-9
    E_face[0] = (D1 - hm[0] * rho_v[0] - 0.5 * float(r["sig_int"][0]) * (st["layer"][0] == st["layer"][1])) / (st["eps"][0] * EPS0)
    E_face[-1] = (Dn + hm[-1] * rho_v[-1] + 0.5 * float(r["sig_int"][-1]) * (st["layer"][-1] == st["layer"][-2])) / (st["eps"][-1] * EPS0)
    # For the plot, the field is reported from the displacement D = eps E on each face, so that at a
    # heterointerface (dielectric step) both one-sided values D/eps_above and D/eps_below are shown.
    D_int = r["gf"] * (phi[:-1] - phi[1:])                 # C/m^2 on interior faces
    epsc = st["eps"] * EPS0
    FX, FE = [xf[0]], [E_face[0]]
    for k in range(len(D_int)):
        if st["layer"][k] != st["layer"][k + 1]:
            # the solver spreads an interface sheet charge over the two cells next to it (half in each), so the face
            # carries the mid value of D; the plot shows the jump at the interface itself: D -/+ sigma/2 either side
            sh = 0.5 * float(r["sig_int"][k])
            FX += [xf[k + 1], xf[k + 1]]; FE += [(D_int[k] - sh) / epsc[k], (D_int[k] + sh) / epsc[k + 1]]
        else:
            FX.append(xf[k + 1]); FE.append(E_face[k + 1])
    FX.append(xf[-1]); FE.append(E_face[-1])
    field = dict(x=np.array(FX), E=np.array(FE) * 1e-5)      # V/m -> kV/cm

    # per-layer table
    layers = []
    for li, L in enumerate(st["layers"]):
        cells = st["layer"] == li
        hcm = st["h"][cells] * 1e-7
        m = L["mid"]
        layers.append(dict(
            label=L["label"], name=L["name"], material=L["material"], x=L["x"], y=L["y"],
            x_end=L["x_end"], y_end=L["y_end"], start=L["start"], end=L["end"], thickness=L["thickness"],
            doping_type=L["doping_type"], doping=L["doping"],
            Eg=m["Eg"], Ec=m["Ec"], Ev=m["Ev"], a=m["a"], c=m["c"], eps=m["eps"],
            valleys=[dict(name=v["name"], E=v["E"], m=v["m"]) for v in m["valleys"]],
            holes=[dict(name=h["name"], E=h["E"], m=h["m"]) for h in m["holes"]],
            strain=m["strain"], band_shift=m.get("band_shift"), Psp=m["Psp_n"], Ppz=m["Ppz_n"], Pn=m["Pn"],
            ns=float(np.sum(r["n"][cells] * to_cm3 * hcm)), ps=float(np.sum(r["p"][cells] * to_cm3 * hcm)),
            crystal=m["crystal"],
        ))
    # interfaces: polarization sheet charge (in units of q cm^-2)
    interfaces = []
    for li in range(len(st["layers"]) - 1):
        cells = np.nonzero(st["layer"] == li)[0]
        f = cells[-1]
        s = r["sig_int"][f]
        interfaces.append(dict(x=st["layers"][li]["end"], above=st["layers"][li]["label"],
                               below=st["layers"][li + 1]["label"], sigma=s, sigma_cm2=s / Q * 1e-4,
                               dEc=float(st["Ec"].min(axis=0)[f + 1] - st["Ec"].min(axis=0)[f]),
                               dEv=float(st["Ev"].max(axis=0)[f + 1] - st["Ev"].max(axis=0)[f])))
    surf = dict(top=r["sig_top"] / Q * 1e-4, bottom=r["sig_bot"] / Q * 1e-4)
    if r.get("surface_states"):
        sst = r["surface_states"]
        surf["states"] = sst["sigma"] / Q * 1e-4
        surf["states_model"] = sst["model"]
        if sst["occupancy"] is not None:
            surf["states_ionized_fraction"] = float(sst["occupancy"])
    Ec_all = st["Ec"].min(axis=0) - phi
    summary = dict(
        converged=r["converged"], iterations=r["iterations"], cells=len(phi), total_thickness=st["total"],
        max_field=float(np.max(np.abs(field["E"]))),
        ns_total=float(np.sum(r["n"] * st["h"] * 1e-9) * 1e-4),
        ps_total=float(np.sum(r["p"] * st["h"] * 1e-9) * 1e-4),
        potential_drop=float(fphi[0] - fphi[-1]),
        Ec_surface=float(st["Ec"][:, 0].min() - fphi[0]), T=st["T"],
    )
    top = with_defaults(design)["top_contact"]
    if top.get("type") == "gate":
        summary["gate"] = dict(EF_metal=-float(top.get("voltage", 0.0)), workfunction=float(top.get("workfunction", 4.1)),
                               metal=top.get("metal", ""))
        # semiconductor surface: first non-insulator cell
        semi = [i for i, m in enumerate(st["mats"]) if m["crystal"] != "amorph"]
        if semi:
            i0 = semi[0]
            summary["surface_potential"] = float(phi[i0] - neutral_ref(st, i0))
            summary["Ec_semiconductor_surface"] = float(Ec_all[i0])
        q_semi = Q * float(np.sum((r["p"] - r["n"] + r["Ndp"] - r["Nam"]) * st["h"] * 1e-9)) * 1e-4
        summary["Q_semiconductor"] = q_semi            # C/cm^2 per unit area
    warnings = []
    if qout is not None:
        summary["quantum"] = dict(outer_iterations=qout["outer"], converged=qout["converged"],
                                  ns_classical=qout["ns_classical"], ps_classical=qout["ps_classical"])
        warnings += qout["warnings"]
        if qout["transitions"]:
            t = min(qout["transitions"], key=lambda t: t["E"])
            summary["quantum"].update(transition=t["E"], wavelength=t["wavelength"], overlap=t["overlap"],
                                      transition_layer=t["layer"])
        es = [s_ for s_ in qout["states"] if s_["kind"] == "e"]
        hs_ = [s_ for s_ in qout["states"] if s_["kind"] == "h"]
        if es:
            summary["quantum"]["E1"] = min(s_["E"] for s_ in es)
        if hs_:
            summary["quantum"]["H1"] = max(s_["E"] for s_ in hs_)
    if not r["converged"]:
        warnings.append("The Poisson solver did not fully converge; results may be inaccurate.")
    dd = with_defaults(design)
    theta = float(dd["orientation"].get("theta", 0.0))
    pset = M.resolve_pol_set(dd["polarization"].get("set"), theta)
    if any(m["crystal"] == "wz" for m in st["mats"]):
        summary["pol_set"] = pset
    if pset in ("dreyer2016", "karpov2007", "ambacher2021") and min(abs(theta), abs(180 - theta)) > 1e-6 \
            and any(m["crystal"] == "wz" for m in st["mats"]):
        warnings.append(f"The {pset} polarization set is a c-plane set; at this tilted orientation its shear "
                        "coefficient e15 is borrowed. Auto or Prodhomme 2013 is the consistent choice here.")
    tc = dd["top_contact"]
    if tc.get("type") == "schottky":
        phib = float(tc.get("barrier", 1.0))
        eg0 = float(st["mats"][0]["Eg"])
        if phib < 0 or phib > eg0:
            warnings.append(f"The Schottky barrier ({phib:g} eV) lies outside the band gap of the top layer "
                            f"(0 to {eg0:.2f} eV), which is not physical.")
    if "states" in surf:
        summary["surface_states_sigma"] = surf["states"]
        summary["surface_net_sigma"] = surf["top"] + float(tc.get("charge", 0.0) or 0.0) + surf["states"]
        summary["surface_Ec_minus_EF"] = float(Ec_all[0])
        if surf.get("states_ionized_fraction", 0.5) > 0.999 and abs(surf["top"]) > abs(surf["states"]):
            warnings.append("All surface states are ionized and still do not balance the polarization charge at the "
                            "surface: the surface is not pinned. Raise the surface-state density.")
    elif tc.get("type") == "free" and abs(surf["top"]) > 5e12:
        warnings.append(f"Free surface: the polarization bound charge there ({surf['top']:.2e} q/cm²) is left "
                        "uncompensated. Real surfaces are largely neutralized by surface states; consider a Schottky "
                        "top contact or a compensating surface charge, or turn on surface states.")
    amorph = np.array([m["crystal"] == "amorph" for m in st["mats"]])
    if amorph.any():
        cf = np.zeros(len(E_face), dtype=bool)
        cf[:-1] |= amorph; cf[1:] |= amorph
        Eox = float(np.max(np.abs(E_face[cf]))) * 1e-8     # MV/cm
        if Eox > 10:
            warnings.append(f"The field in the insulator reaches {Eox:.0f} MV/cm, beyond typical dielectric breakdown "
                            "(about 10 MV/cm for SiO2).")
    sa = M.alloy(dd["substrate"]["material"], float(dd["substrate"].get("x") or 0), float(dd["substrate"].get("y") or 0), st["T"])
    if dd["polarization"].get("iv_strain", True) is False and any(
            L["mid"]["crystal"] == "dia" and sa.get("a") and abs(L["mid"]["a"] - sa["a"]) / sa["a"] > 1e-3
            for L in st["layers"]):
        warnings.append("Si/Ge/SiGe strain is switched off: these layers are treated as unstrained (relaxed), "
                        "so a pseudomorphic SiGe layer on Si is not modeled exactly.")
    big = [L["label"] for L in st["layers"] if L["mid"].get("strain")
           and max(abs(v) for v in L["mid"]["strain"].values() if v is not None) > 0.04]
    if big:
        warnings.append("Coherent strain above 4 % in: " + ", ".join(big[:4]) + (" …" if len(big) > 4 else "")
                        + ". Linear elasticity and pseudomorphic growth are doubtful there; real layers this "
                        "mismatched relax unless very thin (set a relaxation %).")
    subst = dd["substrate"]
    if any(m["crystal"] not in (M.crystal_of(subst["material"]), "amorph") for m in st["mats"]):
        warnings.append("Some layers are a different crystal type from the substrate: they are treated as relaxed.")
    return dict(bands=bands, field=field, layers=layers, interfaces=interfaces, surface_sigma=surf,
                summary=summary, warnings=warnings, _phi=phi)


def _quantum_out(st, info, shown, r_cl):
    """Subband table, wavefunctions for plotting and the lowest interband transition in each well."""
    states = []
    nreg_valleys = {}
    for s_ in shown:
        nreg_valleys.setdefault((s_["region"], s_["kind"]), set()).add(s_["band"])
    for s_ in shown:
        many = len(nreg_valleys[(s_["region"], s_["kind"])]) > 1
        if s_["kind"] == "e":
            name = f"e{s_['index']}" + (f" ({s_['valley']})" if many else "")
        else:
            name = f"{s_['band']}{s_['index']}"
        c = s_["cells"]
        p2 = s_["psi"] ** 2
        k = int(c[int(np.argmax(p2))])            # the layer of the state's peak (a tilted well's centroid can sit in the barrier)
        states.append(dict(name=name, kind=s_["kind"], band=s_["band"], valley=s_["valley"], index=s_["index"],
                           region=s_["region"], E=s_["E"], density=s_["density"], centroid=s_["centroid"], quasi=bool(s_.get("quasi")),
                           layer=st["layers"][int(st["layer"][k])]["label"], _li=int(st["layer"][k]),
                           x=st["x"][c], psi2=p2 / max(float(p2.max()), 1e-30), _psi=s_["psi"], _cells=c))
    # lowest transition of each quantum well: the lowest electron and the highest hole state of the well's region
    # (each well has its own region in the automatic mode). The hole may sit partly in the barrier when the
    # valence-band offset is small and the field large; the overlap then says how well it is confined.
    trans = []
    Ls = st["layers"]

    def well_kind(li):
        if li == 0 or li == len(Ls) - 1:
            return None
        m, a, b = Ls[li]["mid"], Ls[li - 1]["mid"], Ls[li + 1]["mid"]
        e = m["Ec"] < min(a["Ec"], b["Ec"]) - 0.02
        h = m["Ev"] > max(a["Ev"], b["Ev"]) + 0.02
        return "I" if e and h else ("e" if e else ("h" if h else None))

    for reg in sorted({s_["region"] for s_ in states}):
        es = [s_ for s_ in states if s_["region"] == reg and s_["kind"] == "e"]
        hs = [s_ for s_ in states if s_["region"] == reg and s_["kind"] == "h"]
        if not es or not hs:
            continue
        e = min(es, key=lambda s_: s_["E"]); hh = max(hs, key=lambda s_: s_["E"])
        if well_kind(e["_li"]) not in ("I", "e") and well_kind(hh["_li"]) not in ("I", "h"):
            continue                                   # not a quantum well (a HEMT or MOS channel)
        li = e["_li"] if well_kind(e["_li"]) in ("I", "e") else hh["_li"]
        if well_kind(li) != "I":
            continue                                   # type II: electron and hole in different layers
        ov = float(np.sum(e["_psi"] * hh["_psi"] * st["h"][e["_cells"]])) ** 2
        dE = e["E"] - hh["E"]
        trans.append(dict(layer=Ls[li]["label"], electron=e["name"], hole=hh["name"], E=dE, quasi=e["quasi"] or hh["quasi"],
                          wavelength=1239.842 / dE if dE > 0 else None, overlap=ov))
    return dict(regions=info["regions"], outer=info["outer"], converged=info["converged"], warnings=info["warnings"],
                states=states, transitions=trans,
                ns_classical=float(np.sum(r_cl["n"] * st["h"] * 1e-9) * 1e-4),
                ps_classical=float(np.sum(r_cl["p"] * st["h"] * 1e-9) * 1e-4))


def neutral_ref(st, i):
    """Neutral (flat-band) potential of cell i's material, for the surface potential."""
    from .poisson import neutral_phi
    return float(neutral_phi(st, np.array([i]))[0])


@_wrap
def metals():
    return dict(metals=[dict(name=n, workfunction=w) for n, w in M.METALS])


@_wrap
def solve_equilibrium(design):
    return equilibrium(design)


@_wrap
def layer_properties(design):
    """Material, strain and polarization table without solving."""
    st = build(design)
    out = []
    for L in st["layers"]:
        m = L["mid"]
        out.append(dict(label=L["label"], material=L["material"], Eg=m["Eg"], Ec=m["Ec"], Ev=m["Ev"],
                        strain=m["strain"], band_shift=m.get("band_shift"), Psp=m["Psp_n"], Ppz=m["Ppz_n"], Pn=m["Pn"]))
    return dict(layers=out)


# --------------------------------------------------------------------------- parameter sweeps
_SWEEP_PHI = {}


@_wrap
def sweep_point(design, warm=True):
    """One point of an equilibrium parameter sweep: the summary numbers and the sheet densities per layer.

    The previous point's potential is used as the starting guess when the mesh is unchanged (warm start);
    a cold start is used otherwise, or if the warm start does not converge."""
    phi0 = _SWEEP_PHI.get("phi") if warm else None
    r = equilibrium(design, phi0)
    _SWEEP_PHI["phi"] = r["_phi"]
    return dict(summary=r["summary"], surface_sigma=r["surface_sigma"],
                layers=[dict(label=L["label"], ns=L["ns"], ps=L["ps"]) for L in r["layers"]],
                warnings=r["warnings"])


# --------------------------------------------------------------------------- bias (drift-diffusion, step 3a)
_BIAS = {}
AREA_DEFAULT = 1e-3     # cm^2 (about 316 um square): device area used with a series resistance in ohm when none is given


def bias_start(design):
    """Set up a drift-diffusion run: build the device, solve zero bias. Quantum (Schrodinger) corrections are not used
    under bias yet: carriers are classical (Fermi-Dirac)."""
    from . import transport as TR
    d = dict(design); d["quantum"] = {"enabled": False}
    st = build(d)
    r = solve(st, max_iter=80 if float(st["T"]) < 250.0 else 200)
    if not r["converged"]:
        raise RuntimeError("the zero-bias (equilibrium) solution did not converge")
    dev = TR.Device(st)
    z, ok, _ = dev.newton(dev.initial(r["phi"]), 0.0)
    b = d.get("bias") or {}
    # specific contact resistances rho_c (ohm cm^2) of each contact, plus a series resistance R (ohm) of a device of area A
    # (cm^2), which per unit area is R A; r_series (ohm cm^2) is read for designs saved by v0.3.26
    pos = lambda k, dflt=0.0: max(0.0, float(b.get(k) or dflt))
    area = pos("area", AREA_DEFAULT)
    rs = pos("rc_top") + pos("rc_bottom") + pos("r_series") + pos("r_ohm") * area     # ohm cm^2
    _BIAS.clear(); _BIAS.update(dev=dev, z=z, V=0.0, Rs=rs)
    Eg = float(np.max(st["Ec"].min(axis=0) - st["Ev"].max(axis=0)))
    egs = [float(L["mid"]["Eg"]) for L in st["layers"]]
    notes = []
    if dev.tfe:
        # the interface model treats each heterointerface on its own: tunnelling through a whole thin barrier (both
        # of its interfaces in one step) is not described; the full model is
        ec, ev, lay = st["Ec"].min(axis=0), st["Ev"].max(axis=0), st["layer"]
        thin = []
        for i, L in enumerate(st["layers"][1:-1], start=1):
            c = np.nonzero(lay == i)[0]
            if not len(c) or L["end"] - L["start"] >= 5.0:
                continue
            a, b = c[0], c[-1]
            for E, s in ((ec, 1.0), (ev, -1.0)):
                if s * (E[a] - E[a - 1]) > 2 * dev.kT and s * (E[b] - E[b + 1]) > 2 * dev.kT:
                    thin.append(L["label"]); break
        if thin:
            notes.append("Interface tunnelling does not describe tunnelling through whole barriers thinner than 5 nm ("
                         + ", ".join(dict.fromkeys(thin)) + "): it underestimates their current, by up to 30x for a 3 nm "
                         "AlGaN barrier. Use tunnelling along every path for these.")
    if dev.btbt and dev.tunnel and (dev.te_n is not None or dev.te_p is not None):
        notes.append("Band-to-band tunnelling with thermionic emission and tunnelling along every path can stall at high "
                     "current (a GaN tunnel junction above ~1 kA/cm2). If it does, set tunnelling to 'at interfaces'.")
    return dict(notes=notes, x=st["x"], layers=[dict(label=L["label"], start=L["start"], end=L["end"]) for L in st["layers"]],
                params=[dict(label=L["label"], material=L["material"], **{k: v for k, v in tp.items() if k != "tau"})
                        for L, tp in zip(st["layers"], dev.cp["params"])],
                Eg_min=min(egs), Eg_max=Eg)


def _follow_current(dev, z, V0, V, grow=2.0, max_steps=200):
    """Continue the I-V curve past a fold by stepping the current through the top contact (the voltage is then an
    unknown) until the voltage passes V. Returns (z, voltage) or (None, None)."""
    sgn = 1.0 if V > V0 else -1.0
    J0 = dev._jtop(z[0], V0)
    if not np.isfinite(J0) or abs(J0) < 1e-2:
        return None, None
    f = grow
    try:
        for _ in range(max_steps):
            dev.jtarget = J0 * f
            zn, ok, _ = dev.newton(z.copy(), V0)
            if ok:
                z, V0, J0 = zn, float(dev.V_cc), J0 * f
                if (V0 - V) * sgn >= 0:
                    return z, V0
                f = min(f * 1.5, 10.0)
            else:
                f = 1.0 + (f - 1.0) * 0.5
                if f < 1.0005:
                    return None, None
    finally:
        dev.jtarget = None
    return None, None


# after a failed voltage step, current-controlled continuation is tried once the step has been halved below this (V),
# where current flows: folds of the I-V curve are the usual cause of repeated failures there
CC_EARLY_STEP = 4e-3


def _jcm2(dev, z, V):
    """Current density (A/cm^2, positive = forward) of the solution z at device voltage V."""
    return float(dev._jtop(z[0], V)) * 1e-4


def bias_point(V, max_step=0.05):
    """Report the point at applied voltage V. With series/contact resistance Rs (ohm cm^2) the device voltage Vd solves
    Vd + Rs J(Vd) = V (safeguarded Newton-secant on the monotonic f(Vd), each trial a ramp of the device)."""
    Rs = _BIAS.get("Rs", 0.0)
    V = float(V)
    if Rs <= 0.0:
        _ramp(V, max_step)
        return _report(V)
    dev = _BIAS["dev"]
    Vd, J = _BIAS["V"], _jcm2(dev, _BIAS["z"], _BIAS["V"])
    lo, hi = -np.inf, np.inf                                    # bracket on Vd: f(lo) < 0 < f(hi)
    G = _BIAS.get("G", 0.0)                                     # dJ/dVd (A/cm^2/V) from the last points
    for _ in range(60):
        f = Vd + Rs * J - V
        if abs(f) < 2e-4:
            break
        if f < 0:
            lo = max(lo, Vd)
        else:
            hi = min(hi, Vd)
        dV = float(np.clip(-f / (1.0 + Rs * max(G, 0.0)), -0.25, 0.25))
        Vn = Vd + dV
        if not (lo < Vn < hi):
            Vn = 0.5 * (lo + hi) if np.isfinite(lo) and np.isfinite(hi) else Vn
        Vr = _ramp(Vn, max_step)                                 # the ramp may stop past Vn (fold continuation)
        Jn = _jcm2(dev, _BIAS["z"], Vr)
        if abs(Vr - Vd) > 1e-9:
            G = (Jn - J) / (Vr - Vd)
        Vd, J = Vr, Jn
    else:
        raise RuntimeError(f"series resistance: no consistent device voltage found near {V:.3f} V")
    _BIAS["G"] = G
    return _report(V)


def _ramp(V, max_step=0.05):
    """Ramp the stored run from its present device voltage to V (steps <= max_step, halved on failure); returns the
    device voltage reached (past V only after following the current through a fold)."""
    dev, z, V0 = _BIAS["dev"], _BIAS["z"], _BIAS["V"]
    V = float(V)
    step = max_step
    cc_tried = False
    while abs(V - V0) > 1e-12:
        Vn = V0 + float(np.clip(V - V0, -step, step))
        zn, ok, _ = dev.newton(z.copy(), Vn)
        if ok:
            z, V0 = zn, Vn
            step = min(max_step, step * 1.5)
        else:
            step *= 0.5
            if step < CC_EARLY_STEP and not cc_tried and abs(dev._jtop(z[0], V0)) > 1e2:
                # repeated failures at a voltage where current flows: most likely a fold (below); try following the
                # current at once rather than halving the step further (each failed solve is costly)
                zc, Vc = _follow_current(dev, z, V0, V)
                cc_tried = True
                if zc is not None:
                    z, V0, step = zc, Vc, max_step
                continue
            if step < 1e-4:
                # A fold of the I-V curve (the current rising without bound at a voltage, as when injected carriers
                # screen the polarization fields and lower the barriers further): no solution exists just beyond it
                # on the present branch. Follow the curve by controlling the current instead, until the voltage
                # passes the target, then return to voltage control.
                zc, Vc = (None, None) if cc_tried else _follow_current(dev, z, V0, V)
                cc_tried = True
                if zc is None:
                    _BIAS.update(z=z, V=V0)
                    raise RuntimeError(f"drift-diffusion did not converge near {Vn:.3f} V")
                z, V0, step = zc, Vc, max_step
    _BIAS.update(z=z, V=V0)
    return V0


def _report(Vapp):
    dev, z, V0 = _BIAS["dev"], _BIAS["z"], _BIAS["V"]
    o = dev.outputs(z, V0)
    qcm = Q * 1e-4
    to_cm3 = 1e-6
    Rs = _BIAS.get("Rs", 0.0)
    return dict(V=Vapp if Rs > 0 else V0, Vd=V0, J=o["J"] * 1e-4, Ec=o["Ec"], Ev=o["Ev"], Fn=o["Fn"], Fp=o["Fp"],
                n=o["n"] * to_cm3, p=o["p"] * to_cm3, R=o["R"] * to_cm3,
                J_srh=o["R_srh"] * qcm, J_rad=o["R_rad"] * qcm, J_aug=o["R_aug"] * qcm)


def bias(design, voltages, max_step=0.05):
    """Drift-diffusion I-V: applied voltage on the top contact (bottom grounded), classical carriers.

    Returns the current density at each voltage (A/cm^2, positive = conventional current flowing from the top contact
    into the device, i.e. forward current of a p-on-n diode), its recombination parts (A/cm^2, q times the integrated
    rate), and band profiles (eV) with the quasi-Fermi levels at every voltage."""
    info = bias_start(design)
    pts = [bias_point(v, max_step) for v in voltages]
    return dict(info, V=[p["V"] for p in pts], J=[p["J"] for p in pts], points=pts)


@_wrap
def solve_bias(design, voltages):
    return bias(design, voltages)


@_wrap
def bias_begin(design):
    return bias_start(design)


@_wrap
def bias_step(V):
    return bias_point(V)


@_wrap
def transport_defaults(layer):
    """Default transport parameters of one layer (its own overrides ignored)."""
    from . import transport as TR
    from .structure import TRANSPORT_KEYS
    L = {k: v for k, v in dict(layer).items() if k not in TRANSPORT_KEYS}
    tp = TR.layer_transport(L)
    return dict(mu_n=tp["mu_n"], mu_p=tp["mu_p"], tau_n=tp["tau_n"], tau_p=tp["tau_p"], B=tp["B"], C=tp["C"])
