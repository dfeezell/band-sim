"""Turn a design (JSON-like dict) into a 1D mesh of cells with material properties.

Position x is depth below the top surface (nm), increasing toward the substrate. Growth runs
from the substrate toward the surface, i.e. along -x. Each cell lies entirely inside one layer,
so heterointerfaces always fall on cell faces.
"""
import numpy as np

from . import materials as M
from . import strain as S
from .constants import eff_dos

DEFAULTS = dict(
    name="Untitled", temperature=300.0,
    substrate=dict(material="GaN", x=0.0, y=0.0),
    orientation=dict(theta=0.0),
    polarization=dict(scale=1.0, spontaneous=True, piezo=True, band_strain=True, strain_set="vm2003", offsets="70:30", set="romanov", zb_offsets="auto",
                      iv_strain=True),
    top_contact=dict(type="ohmic", barrier=1.0, charge=0.0, workfunction=4.08, voltage=0.0, metal="Al"),
    bottom_contact=dict(type="ohmic"),
    mesh=dict(factor=1.0),
)


def with_defaults(design):
    d = dict(design)
    for k, v in DEFAULTS.items():
        if isinstance(v, dict):
            d[k] = {**v, **(design.get(k) or {})}
        elif k not in d or d[k] is None:
            d[k] = v
    d.setdefault("stack", [])
    return d


def flatten(items, prefix=""):
    """Expand groups (repeated N times) into a flat list of layers, top to bottom."""
    out = []
    for it in items:
        if it.get("kind") == "group":
            n = max(1, int(it.get("repeats", 1)))
            for r in range(n):
                tag = f"{prefix}{it.get('name', 'Group')}" + (f" #{r + 1}" if n > 1 else "")
                out.extend(flatten(it.get("children", []), tag + " / "))
        else:
            lay = dict(it)
            lay["_label"] = prefix + str(it.get("name", it.get("material", "")))
            out.append(lay)
    return out


# optional per-layer transport overrides (drift-diffusion), carried into the built layer list
TRANSPORT_KEYS = ("mu_n", "mu_p", "tau_n", "tau_p", "B", "C")


def _cell_sizes(t, fine, coarse, ratio=1.2):
    """Cell sizes for a layer of thickness t: `fine` at both faces, growing by `ratio` up to `coarse`."""
    if t <= 0:
        return np.array([])
    if t <= 4 * fine:
        n = max(2, int(np.ceil(t / fine)))
        return np.full(n, t / n)
    half = []
    s, h = 0.0, fine
    while s + h < t / 2:
        half.append(h); s += h
        h = min(h * ratio, coarse)
    rem = t - 2 * s
    mid = [rem] if rem > 0 else []
    if mid and mid[0] > coarse:
        k = int(np.ceil(mid[0] / coarse))
        mid = [mid[0] / k] * k
    sizes = np.array(half + mid + half[::-1])
    return sizes * (t / sizes.sum())


def _relax(lay):
    """Degree of strain relaxation of a layer, 0 (pseudomorphic) .. 1 (fully relaxed)."""
    if lay.get("relaxed"):
        return 1.0
    try:
        return min(1.0, max(0.0, float(lay.get("relaxation") or 0.0) / 100.0))
    except (TypeError, ValueError):
        return 0.0


def layer_material(lay, f, T, offsets="70:30", pol_set="romanov", zb_offsets="vm2001"):
    """Alloy parameters at fractional position f (0 top, 1 bottom) inside a layer, with grading."""
    x0 = float(lay.get("x") or 0.0)
    y0 = float(lay.get("y") or 0.0)
    x1 = lay.get("x_end")
    y1 = lay.get("y_end")
    x = x0 if x1 in (None, "") else x0 + (float(x1) - x0) * f
    y = y0 if y1 in (None, "") else y0 + (float(y1) - y0) * f
    return M.alloy(lay["material"], x, y, T, offsets, pol_set, zb_offsets)


def _refine(hs, start, intervals, hq):
    """Split the cells of a layer (sizes hs, starting at depth `start`) that overlap one of the intervals (a, b) or
    (a, b, h_max) into cells no larger than h_max (default hq, nm). Used inside Schrodinger quantum regions."""
    out, x = [], start
    for h in hs:
        lim = min([iv[2] if len(iv) > 2 else hq for iv in intervals if x < iv[1] and x + h > iv[0]], default=None)
        if lim is not None and h > lim:
            k = int(np.ceil(h / lim - 1e-9))
            out += [h / k] * k
        else:
            out.append(h)
        x += h
    return np.array(out)


def build(design, refine=None, hq=0.2):
    """Return a dict of per-cell arrays and per-layer info.

    refine: depth intervals (nm) where the cells are made no larger than hq (the Schrodinger quantum regions)."""
    d = with_defaults(design)
    with M.nitride_set((d.get("polarization") or {}).get("strain_set")):
        return _build(d, refine, hq, design)


def _build(d, refine, hq, design):
    T = float(d["temperature"])
    layers = flatten(d["stack"])
    if not layers:
        raise ValueError("The stack is empty: add at least one layer.")
    for lay in layers:
        if float(lay.get("thickness", 0)) <= 0:
            raise ValueError(f"Layer '{lay['_label']}' has zero thickness.")
    sub = d["substrate"]
    theta = float(d["orientation"].get("theta", 0.0))
    pol = d["polarization"]
    pol_set = M.resolve_pol_set(pol.get("set"), theta)
    zbo = M.resolve_zb_offsets(pol.get("zb_offsets"), sub["material"])
    smat = M.alloy(sub["material"], float(sub.get("x") or 0), float(sub.get("y") or 0), T, pol_set=pol_set, zb_offsets=zbo)
    pscale = float(pol.get("scale", 1.0))
    use_sp = bool(pol.get("spontaneous", True))
    use_pz = bool(pol.get("piezo", True))
    shear_factor = 1.0 if pol.get("shear") == "romanov2006" else 2.0
    band_strain = bool(pol.get("band_strain", True))
    strain_set = pol.get("strain_set") if pol.get("strain_set") in ("hydrostatic", "yan2014", "cc1996") else "vm2003"
    if band_strain and strain_set == "hydrostatic":
        band_strain = "hydrostatic"                 # truthy: shifts on, one conduction-band deformation potential
    hole_kp = bool((design.get("quantum") or {}).get("hole_kp", False))
    iv_strain = bool(pol.get("iv_strain", True))
    offsets = "vm2003" if pol.get("offsets") == "vm2003" else "70:30"
    mf = float(d["mesh"].get("factor", 1.0)) or 1.0

    cells = []          # (x_center, h, layer_index, material dict, strained info)
    xpos = 0.0
    info = []
    cache = {}
    for li, lay in enumerate(layers):
        t = float(lay["thickness"])
        fine = 0.1 * mf
        coarse = min(1.0 * mf, max(fine, t / 8))
        graded = lay.get("x_end") not in (None, "") or lay.get("y_end") not in (None, "")
        if graded:
            coarse = min(coarse, max(fine, 0.5 * mf))
        hs = _cell_sizes(t, fine, coarse)
        if refine:
            hs = _refine(hs, xpos, refine, hq)
        start = xpos
        for h in hs:
            xc = xpos + h / 2
            f = (xc - start) / t
            key = (lay["material"], lay.get("x"), lay.get("y"), lay.get("x_end"), lay.get("y_end"),
                   round(f, 4) if graded else 0, _relax(lay))
            if key not in cache:
                cache[key] = _strained(layer_material(lay, f, T, offsets, pol_set, zbo), smat, theta, _relax(lay),
                                       pscale, use_sp, use_pz, band_strain, iv_strain, hole_kp, T, shear_factor)
            cells.append((xc, h, li, cache[key]))
            xpos += h
        mid = _strained(layer_material(lay, 0.5, T, offsets, pol_set, zbo), smat, theta, _relax(lay), pscale, use_sp, use_pz, band_strain, iv_strain, hole_kp, T, shear_factor)
        info.append(dict(label=lay["_label"], name=lay.get("name", ""), material=lay["material"],
                         x=lay.get("x"), y=lay.get("y"), x_end=lay.get("x_end"), y_end=lay.get("y_end"),
                         start=start, end=xpos, thickness=t,
                         doping_type=lay.get("doping_type", "none"), doping=float(lay.get("doping") or 0),
                         sheet=float(lay.get("sheet_charge") or 0.0), mid=mid,
                         **{k: lay[k] for k in TRANSPORT_KEYS if lay.get(k) not in (None, "")}))

    n = len(cells)
    xs = np.array([c[0] for c in cells])
    hs = np.array([c[1] for c in cells])
    li = np.array([c[2] for c in cells], dtype=int)
    mats = [c[3] for c in cells]
    nval = max(len(m["valleys"]) for m in mats)
    nhol = max(len(m["holes"]) for m in mats)
    Ec = np.full((nval, n), np.inf)
    mc = np.ones((nval, n))
    Ev = np.full((nhol, n), -np.inf)
    mv = np.ones((nhol, n))
    for i, m in enumerate(mats):
        for k, v in enumerate(m["valleys"]):
            Ec[k, i] = v["E"]; mc[k, i] = v["m"]
        for k, h in enumerate(m["holes"]):
            Ev[k, i] = h["E"]; mv[k, i] = h["m"]
    eps = np.array([m["eps"] for m in mats])
    Pn = np.array([m["Pn"] for m in mats])

    Nd = np.zeros(n); Na = np.zeros(n); Ed = np.zeros(n); Ea = np.zeros(n)
    for i, (c, m) in enumerate(zip(cells, mats)):
        lay = layers[c[2]]
        typ = lay.get("doping_type", "none")
        conc = float(lay.get("doping") or 0.0) * 1e6      # cm^-3 -> m^-3
        ion = lay.get("Ea")
        if typ == "n" and conc > 0:
            Nd[i] = conc
            Ed[i] = ionization_energy((m["Ed"] if ion in (None, "") else float(ion)) * 1e-3, conc, m["eps"])
        elif typ == "p" and conc > 0:
            Na[i] = conc
            Ea[i] = ionization_energy((m["Ea"] if ion in (None, "") else float(ion)) * 1e-3, conc, m["eps"])

    first_cell = np.array([np.argmax(li == k) for k in range(len(info))])
    return dict(design=d, T=T, layers=info, first_cell=first_cell, x=xs, h=hs, layer=li, Ec=Ec, mc=mc, Ev=Ev, mv=mv,
                Nc=eff_dos(mc, T), Nv=eff_dos(mv, T), eps=eps, Pn=Pn, Nd=Nd, Na=Na, Ed=Ed, Ea=Ea,
                valley_names=_names(mats, "valleys", nval), hole_names=_names(mats, "holes", nhol),
                mats=mats, total=xpos)


FULLY_IONIZED = -50.0     # eV: an ionization energy this negative makes the dopant level always empty


def mott_density(E0, eps):
    """Mott critical density (m^-3) of a dopant with ionization energy E0 (eV) in a host of permittivity eps.

    Hydrogenic radius from the ionization energy, a = Ry a0 / (eps E0) = e^2 / (8 pi eps0 eps E0), and the
    Mott criterion N_c^(1/3) a = 0.26 (Edwards and Sienko, PRB 17, 2575 (1978)). Gives about 2e16 cm^-3 for
    GaAs donors, 7e18 for Si:P and Si:B, 2e20 for Mg in GaN.
    """
    a = 13.605693 * 0.0529177e-9 / (eps * max(E0, 1e-6))
    return (0.26 / a) ** 3


def ionization_energy(E0, N, eps):
    """Ionization energy lowered by dopant concentration, Pearson-Bardeen form E = E0 - alpha N^(1/3).

    alpha is fixed by the Mott density: E = E0 (1 - (N/N_c)^(1/3)). At and above N_c the dopants form an
    impurity band merged with the host band and are counted as fully ionized.
    """
    if E0 <= 0 or N <= 0:
        return E0
    Nc = mott_density(E0, eps)
    if N >= Nc:
        return FULLY_IONIZED
    return E0 * (1.0 - (N / Nc) ** (1.0 / 3.0))


def _names(mats, which, k):
    names = [None] * k
    for m in mats:
        for i, v in enumerate(m[which]):
            names[i] = names[i] or v["name"]
    return names


def _strained(mat, smat, theta, relaxed, pscale, use_sp, use_pz, band_strain=True, iv_strain=True, hole_kp=False, T=300.0,
              shear_factor=2.0):
    """Copy of `mat` with strained band edges and the normal polarization Pn (C/m^2)."""
    m = {k: (list(v) if isinstance(v, list) else v) for k, v in mat.items()}
    m["valleys"] = [dict(v) for v in mat["valleys"]]
    m["holes"] = [dict(h) for h in mat["holes"]]
    m["strain"] = None
    m["band_shift"] = None
    m["Psp_n"] = 0.0
    m["Ppz_n"] = 0.0
    same_family = mat["crystal"] == smat["crystal"]
    if mat["crystal"] == "zb":
        R = 1.0 if not same_family else float(relaxed)
        a_ref = smat["a"] + R * (mat["a"] - smat["a"])
        s = S.zb_strain(mat, a_ref)
        m["strain"] = dict(exx=s["exx"], ezz=s["ezz"])
        for v in m["valleys"]:
            v["E"] += s["dEc"]
        m["holes"][0]["E"] += s["dEhh"]
        m["holes"][1]["E"] += s["dElh"]
    elif mat["crystal"] == "dia" and same_family and iv_strain and float(relaxed) < 1.0 \
            and abs(smat["a"] - mat["a"]) > 1e-9 * mat["a"]:
        a_ref = smat["a"] + float(relaxed) * (mat["a"] - smat["a"])
        s = S.iv_strain(mat, a_ref)
        m["strain"] = dict(exx=s["exx"], ezz=s["ezz"])
        vs = {v["name"]: v for v in m["valleys"]}
        x = vs["X"]
        # split the six X (Delta) valleys: Delta4 keeps index 0, Delta2 is appended; DOS mass per group from
        # N ~ m^(3/2) (two of six valleys: (1/3)^(2/3) of the six-valley DOS mass)
        d4 = dict(name="Δ4", E=x["E"] + s["dED4"], m=x["m"] * (2.0 / 3.0) ** (2.0 / 3.0))
        d2 = dict(name="Δ2", E=x["E"] + s["dED2"], m=x["m"] * (1.0 / 3.0) ** (2.0 / 3.0))
        vs["L"]["E"] += s["dEL"]
        vs["Γ"]["E"] += s["dEG"]
        m["valleys"] = [d4, vs["L"], vs["Γ"], d2]
        ev = mat["holes"][0]["E"]
        if len(m["holes"]) == 1:          # Si: one DOS hole band -> hh + lh with the same total DOS mass
            sc = mat["mh_dos"] / (mat["mhh"] ** 1.5 + mat["mlh"] ** 1.5) ** (2.0 / 3.0)
            m["holes"] = [dict(name="hh", E=ev, m=mat["mhh"] * sc), dict(name="lh", E=ev, m=mat["mlh"] * sc)]
        m["holes"][0]["E"] = ev + s["dEhh"]
        m["holes"][1]["E"] = ev + s["dElh"]
        m["band_shift"] = dict(dEhh=s["dEhh"], dElh=s["dElh"], dED2=s["dED2"], dED4=s["dED4"], dEL=s["dEL"])
    elif mat["crystal"] == "wz":
        R = 1.0 if not same_family else float(relaxed)
        if R < 1.0:
            e = S.wz_strain(mat, smat["a"] + R * (mat["a"] - smat["a"]), smat["c"] + R * (mat["c"] - smat["c"]), theta)
        else:
            e = np.zeros((3, 3))
        psp, ppz = S.wz_polarization(mat, e, theta, shear_factor)
        if band_strain:
            sh = S.wz_band_shifts(mat, e, "hydrostatic" if band_strain == "hydrostatic" else "vm2003")
            for v in m["valleys"]:
                v["E"] += sh["dEc"]
            m["holes"][0]["E"] += sh["dEv_top"]
            m["band_shift"] = sh
        if hole_kp and "A1" in mat:
            # Schrodinger solver: the three valence bands of the 6x6 k.p model (offsets and masses along the growth
            # direction), with their in-plane DOS masses scaled together so that the Boltzmann-weighted 3D density of
            # states equals the classical one (m_h), as for every other band
            bands = S.wz_hole_bands(mat, e if band_strain else np.zeros((3, 3)), theta)
            kT = 8.617333e-5 * T
            tot = sum(md * np.sqrt(mz) * np.exp(dE / kT) for dE, mz, md in bands)
            f = mat["holes"][0]["m"] ** 1.5 / tot
            m["kp_holes"] = [(dE, mz, md * f) for dE, mz, md in bands]
        m["strain"] = dict(exx=float(e[0, 0]), eyy=float(e[1, 1]), ezz=float(e[2, 2]),
                           eyz=float(e[1, 2]), exz=float(e[0, 2]))
        m["Psp_n"] = psp if use_sp else 0.0
        m["Ppz_n"] = ppz if use_pz else 0.0
    m["Pn"] = pscale * (m["Psp_n"] + m["Ppz_n"])
    m["Ec"] = min(v["E"] for v in m["valleys"])
    m["Ev"] = max(h["E"] for h in m["holes"])
    m["Eg"] = m["Ec"] - m["Ev"]
    return m
