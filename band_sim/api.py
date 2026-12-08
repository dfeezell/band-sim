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

VERSION = "0.2.26"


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
    f[0] = r["phiT"] if r["phiT"] is not None else phi[0]
    f[-1] = r["phiB"] if r["phiB"] is not None else phi[-1]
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


def equilibrium(design, phi0=None):
    """Solve the design at thermal equilibrium; return plot arrays and tables (plain Python).

    phi0: optional starting potential (same mesh) for a warm start, as used by parameter sweeps."""
    st = build(design)
    r = None
    if phi0 is not None and len(phi0) == len(st["x"]):
        r = solve(st, phi0=np.asarray(phi0, dtype=float))
        if not r["converged"]:
            r = None
    if r is None:
        r = solve(st)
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
    # electric field and displacement on faces (kV/cm); boundary faces use the boundary condition
    E_face = np.empty(len(xf))
    E_face[1:-1] = -(phi[1:] - phi[:-1]) / ((st["x"][1:] - st["x"][:-1]) * 1e-9)
    E_face[0] = -(phi[0] - fphi[0]) / (0.5 * st["h"][0] * 1e-9) if r["phiT"] is not None else 0.0
    E_face[-1] = -(fphi[-1] - phi[-1]) / (0.5 * st["h"][-1] * 1e-9) if r["phiB"] is not None else 0.0
    # For the plot, the field is reported from the displacement D = eps E on each face, so that at a
    # heterointerface (dielectric step) both one-sided values D/eps_above and D/eps_below are shown.
    D_int = r["gf"] * (phi[:-1] - phi[1:])                 # C/m^2 on interior faces
    epsc = st["eps"] * EPS0
    FX, FE = [xf[0]], [E_face[0]]
    for k in range(len(D_int)):
        if st["layer"][k] != st["layer"][k + 1]:
            FX += [xf[k + 1], xf[k + 1]]; FE += [D_int[k] / epsc[k], D_int[k] / epsc[k + 1]]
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
