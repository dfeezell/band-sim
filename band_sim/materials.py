"""Material parameters for band-diagram calculations.

Sources
-------
* Zinc-blende III-V binaries and ternary bowing parameters:
  I. Vurgaftman, J. R. Meyer and L. R. Ram-Mohan, J. Appl. Phys. 89, 5815 (2001) ("VM2001").
  Band gaps use the Varshni form with the VM2001 coefficients for the Gamma, X and L valleys.
  Valence-band offsets (VBO) are on the VM2001 absolute scale (InSb VBO = 0).
* Wurtzite III-nitrides:
  band gaps and bowing from I. Vurgaftman and J. R. Meyer, J. Appl. Phys. 94, 3675 (2003) ("VM2003");
  lattice, elastic, piezoelectric and spontaneous-polarization constants from the set used by
  A. E. Romanov, T. J. Baker, S. Nakamura and J. S. Speck, J. Appl. Phys. 100, 023522 (2006),
  which takes Psp from F. Bernardini, V. Fiorentini and D. Vanderbilt, PRB 56, R10024 (1997).
  Nitride heterojunction offsets use the common rule dEc : dEv = 70 : 30 (NITRIDE_CB_FRACTION).
* Silicon: Green, J. Appl. Phys. 67, 2944 (1990) effective masses for Nc, Nv at 300 K;
  Varshni coefficients from Thurmond (1975).

Every alloy result is a plain dict so the web page can show it in the Layer table and Materials tab.
"""
import numpy as np

NITRIDE_CB_FRACTION = 0.70

# --------------------------------------------------------------------------- zinc-blende binaries (VM2001)
# Valley DOS masses: m_dos = N^(2/3) (ml mt^2)^(1/3), N = 3 (X), 4 (L).
def _mv(ml, mt, n):
    return n ** (2.0 / 3.0) * (ml * mt * mt) ** (1.0 / 3.0)


ZB = {
    "GaAs": dict(a=5.65325, EgG=1.519, aG=0.5405e-3, bG=204, EgX=1.981, aX=0.460e-3, bX=204,
                 EgL=1.815, aL=0.605e-3, bL=204, meG=0.067, mX=_mv(1.3, 0.23, 3), mL=_mv(1.9, 0.0754, 4),
                 VBO=-0.80, g1=6.98, g2=2.06, mhh=0.51, mlh=0.082, eps=12.90, C11=1221, C12=566,
                 ac=-7.17, av=1.16, b=-2.0),
    "AlAs": dict(a=5.6611, EgG=3.099, aG=0.885e-3, bG=530, EgX=2.24, aX=0.70e-3, bX=530,
                 EgL=2.46, aL=0.605e-3, bL=204, meG=0.15, mX=_mv(0.97, 0.22, 3), mL=_mv(1.32, 0.15, 4),
                 VBO=-1.33, g1=3.76, g2=0.82, mhh=0.76, mlh=0.15, eps=10.06, C11=1250, C12=534,
                 ac=-5.64, av=2.47, b=-2.3),
    "InAs": dict(a=6.0583, EgG=0.417, aG=0.276e-3, bG=93, EgX=1.433, aX=0.276e-3, bX=93,
                 EgL=1.133, aL=0.276e-3, bL=93, meG=0.026, mX=_mv(1.13, 0.16, 3), mL=_mv(0.64, 0.05, 4),
                 VBO=-0.59, g1=20.0, g2=8.5, mhh=0.41, mlh=0.026, eps=15.15, C11=832.9, C12=452.6,
                 ac=-5.08, av=1.00, b=-1.8),
    "InP": dict(a=5.8697, EgG=1.4236, aG=0.363e-3, bG=162, EgX=2.384, aX=0.37e-3, bX=0,
                EgL=2.014, aL=0.363e-3, bL=162, meG=0.0795, mX=_mv(1.6, 0.27, 3), mL=_mv(1.64, 0.0886, 4),
                VBO=-0.94, g1=5.08, g2=1.60, mhh=0.60, mlh=0.12, eps=12.50, C11=1011, C12=561,
                ac=-6.0, av=0.6, b=-2.0),
    "GaP": dict(a=5.4505, EgG=2.886, aG=0.1081e-3, bG=164, EgX=2.35, aX=0.5771e-3, bX=372,
                EgL=2.72, aL=0.5771e-3, bL=372, meG=0.13, mX=_mv(2.0, 0.253, 3), mL=_mv(1.2, 0.15, 4),
                VBO=-1.27, g1=4.05, g2=0.49, mhh=0.52, mlh=0.17, eps=11.10, C11=1405, C12=620.3,
                ac=-8.2, av=1.7, b=-1.6),
    "AlP": dict(a=5.4672, EgG=3.63, aG=0.5771e-3, bG=372, EgX=2.52, aX=0.318e-3, bX=588,
                EgL=3.57, aL=0.318e-3, bL=588, meG=0.22, mX=_mv(2.68, 0.155, 3), mL=_mv(1.2, 0.15, 4),
                VBO=-1.74, g1=3.35, g2=0.71, mhh=0.63, mlh=0.20, eps=9.80, C11=1330, C12=630,
                ac=-5.7, av=3.0, b=-1.5),
}

# Ternary bowing parameters (eV), VM2001. Bowing is symmetric in x(1-x), so the pair order does not matter.
ZB_BOW = {
    frozenset(("AlAs", "GaAs")): dict(EgX=0.055, EgL=0.0),        # Gamma bowing is composition dependent, see below
    frozenset(("InAs", "GaAs")): dict(EgG=0.477, EgX=1.4, EgL=0.33, VBO=-0.38, meG=0.0091),
    frozenset(("InAs", "AlAs")): dict(EgG=0.70, VBO=-0.64, meG=0.049),
    frozenset(("InP", "GaP")): dict(EgG=0.65, EgX=0.20, EgL=1.03, meG=0.051),
    frozenset(("GaAs", "GaP")): dict(EgG=0.19, EgX=0.24, EgL=0.16),
    frozenset(("InAs", "InP")): dict(EgG=0.10, EgX=0.27, EgL=0.27),
    frozenset(("AlP", "InP")): dict(EgG=-0.48, EgX=0.38, VBO=-0.19),
    frozenset(("AlP", "GaP")): dict(EgX=0.13),
}

# --------------------------------------------------------------------------- wurtzite nitrides
WZ = {
    "GaN": dict(a=3.189, c=5.185, Eg0=3.510, alpha=0.909e-3, beta=830, me=0.20, mh=1.50, eps=9.5,
                C11=367, C12=135, C13=103, C33=405, C44=95, Psp=-0.029, e31=-0.49, e33=0.73, e15=-0.40,
                Ed=15.0, Ea=170.0),
    "AlN": dict(a=3.112, c=4.982, Eg0=6.25, alpha=1.799e-3, beta=1462, me=0.32, mh=2.70, eps=9.0,
                C11=396, C12=137, C13=108, C33=373, C44=116, Psp=-0.081, e31=-0.58, e33=1.55, e15=-0.48,
                Ed=250.0, Ea=510.0),
    "InN": dict(a=3.54, c=5.705, Eg0=0.78, alpha=0.245e-3, beta=624, me=0.07, mh=1.00, eps=15.3,
                C11=223, C12=115, C13=92, C33=224, C44=48, Psp=-0.032, e31=-0.49, e33=0.73, e15=-0.40,
                Ed=10.0, Ea=70.0),
}
WZ_BOW = {
    frozenset(("AlN", "GaN")): 0.8,
    frozenset(("InN", "GaN")): 1.4,
    frozenset(("AlN", "InN")): 2.5,
}
GAN_VBO = -2.64   # GaN valence band on the VM scale (only matters against other material systems)

# --------------------------------------------------------------------------- silicon
SI = dict(a=5.431, Eg0=1.170, alpha=0.473e-3, beta=636, mX=1.09, mh=1.15, eps=11.7, VBO=-0.476,
          Ed=45.0, Ea=45.0)


def varshni(E0, alpha, beta, T):
    return E0 - alpha * T * T / (T + beta) if (T + beta) > 0 else E0


# --------------------------------------------------------------------------- catalog shown in the page
CATALOG = [
    # key, label, system, composition description, number of composition variables
    ("GaAs", "GaAs", "GaAs/InP (zinc blende)", "", 0),
    ("AlAs", "AlAs", "GaAs/InP (zinc blende)", "", 0),
    ("AlGaAs", "AlₓGa₁₋ₓAs", "GaAs/InP (zinc blende)", "x = Al fraction", 1),
    ("InGaAs", "InₓGa₁₋ₓAs", "GaAs/InP (zinc blende)", "x = In fraction (0.53 matches InP)", 1),
    ("InAs", "InAs", "GaAs/InP (zinc blende)", "", 0),
    ("InP", "InP", "GaAs/InP (zinc blende)", "", 0),
    ("InAlAs", "InₓAl₁₋ₓAs", "GaAs/InP (zinc blende)", "x = In fraction (0.52 matches InP)", 1),
    ("InGaP", "InₓGa₁₋ₓP", "GaAs/InP (zinc blende)", "x = In fraction (0.49 matches GaAs)", 1),
    ("AlInP", "Al₁₋ₓInₓP", "GaAs/InP (zinc blende)", "x = In fraction (0.48 matches GaAs)", 1),
    ("GaAsP", "GaAs₁₋ₓPₓ", "GaAs/InP (zinc blende)", "x = P fraction", 1),
    ("InAsP", "InAsₓP₁₋ₓ", "GaAs/InP (zinc blende)", "x = As fraction", 1),
    ("GaP", "GaP", "GaAs/InP (zinc blende)", "", 0),
    ("AlP", "AlP", "GaAs/InP (zinc blende)", "", 0),
    ("InGaAsP", "In₁₋ₓGaₓAsᵧP₁₋ᵧ", "GaAs/InP (zinc blende)", "x = Ga, y = As (x ≈ 0.47y matches InP)", 2),
    ("AlGaInAs", "AlₓGaᵧIn₁₋ₓ₋ᵧAs", "GaAs/InP (zinc blende)", "x = Al, y = Ga (x + y = 0.47 matches InP)", 2),
    ("GaN", "GaN", "III-nitride (wurtzite)", "", 0),
    ("AlN", "AlN", "III-nitride (wurtzite)", "", 0),
    ("InN", "InN", "III-nitride (wurtzite)", "", 0),
    ("AlGaN", "AlₓGa₁₋ₓN", "III-nitride (wurtzite)", "x = Al fraction", 1),
    ("InGaN", "InₓGa₁₋ₓN", "III-nitride (wurtzite)", "x = In fraction", 1),
    ("AlInN", "Al₁₋ₓInₓN", "III-nitride (wurtzite)", "x = In fraction (0.18 matches GaN)", 1),
    ("AlInGaN", "AlₓInᵧGa₁₋ₓ₋ᵧN", "III-nitride (wurtzite)", "x = Al, y = In", 2),
    ("Si", "Si", "Silicon", "", 0),
]
CATALOG_KEYS = {c[0] for c in CATALOG}


def crystal_of(key):
    if key == "Si":
        return "dia"
    if key.endswith("N"):
        return "wz"
    return "zb"


# --------------------------------------------------------------------------- zinc-blende interpolation
_ZB_LINEAR = ("a", "meG", "mX", "mL", "mhh", "mlh", "g1", "g2", "eps", "C11", "C12", "ac", "av", "b")


def _zb_binary_T(name, T):
    b = ZB[name]
    p = {k: b[k] for k in _ZB_LINEAR}
    p["VBO"] = b["VBO"]
    p["EgG"] = varshni(b["EgG"], b["aG"], b["bG"], T)
    p["EgX"] = varshni(b["EgX"], b["aX"], b["bX"], T)
    p["EgL"] = varshni(b["EgL"], b["aL"], b["bL"], T)
    return p


def _zb_ternary(A, B, xa, T):
    """A_x B_(1-x) ternary from two binaries (common anion or common cation), x = fraction of A."""
    pa, pb = _zb_binary_T(A, T), _zb_binary_T(B, T)
    bow = dict(ZB_BOW.get(frozenset((A, B)), {}))
    if frozenset((A, B)) == frozenset(("AlAs", "GaAs")):
        xal = xa if A == "AlAs" else 1 - xa
        bow["EgG"] = -0.127 + 1.310 * xal
    out = {}
    for k in pa:
        out[k] = xa * pa[k] + (1 - xa) * pb[k] - xa * (1 - xa) * bow.get(k, 0.0)
    return out


def _zb_square(x, y, T):
    """Ga_x In_(1-x) As_y P_(1-y) by the VM2001 four-ternary interpolation."""
    x = float(np.clip(x, 0, 1)); y = float(np.clip(y, 0, 1))
    den = x * (1 - x) + y * (1 - y)
    if den < 1e-12:   # a corner: a binary
        cat = "Ga" if x > 0.5 else "In"
        an = "As" if y > 0.5 else "P"
        return _zb_binary_T(cat + an, T)
    T1 = _zb_ternary("GaAs", "InAs", x, T)
    T2 = _zb_ternary("GaP", "InP", x, T)
    T3 = _zb_ternary("GaAs", "GaP", y, T)
    T4 = _zb_ternary("InAs", "InP", y, T)
    out = {}
    for k in T1:
        out[k] = (x * (1 - x) * (y * T1[k] + (1 - y) * T2[k]) + y * (1 - y) * (x * T3[k] + (1 - x) * T4[k])) / den
    return out


def _triangle(fracs, ternary, binary):
    """Quaternary A_f1 B_f2 C_f3 D from its three ternaries (VM2001 eq. for the 'triangle' case)."""
    names = list(fracs)
    f = [max(0.0, fracs[n]) for n in names]
    s = sum(f)
    f = [v / s for v in f]
    pairs = [(0, 1), (1, 2), (0, 2)]
    den = sum(f[i] * f[j] for i, j in pairs)
    if den < 1e-12:
        return binary(names[int(np.argmax(f))])
    acc = None
    for i, j in pairs:
        w = f[i] * f[j]
        if w == 0:
            continue
        t = ternary(names[i], names[j], (1 + f[i] - f[j]) / 2)
        if acc is None:
            acc = {k: 0.0 for k in t}
        for k in t:
            acc[k] += w * t[k]
    return {k: v / den for k, v in acc.items()}


def _zb_params(key, x, y, T):
    x = float(np.clip(x, 0, 1)); y = float(np.clip(y, 0, 1))
    if key in ZB:
        return _zb_binary_T(key, T)
    if key == "AlGaAs":
        return _zb_ternary("AlAs", "GaAs", x, T)
    if key == "InGaAs":
        return _zb_ternary("InAs", "GaAs", x, T)
    if key == "InAlAs":
        return _zb_ternary("InAs", "AlAs", x, T)
    if key == "InGaP":
        return _zb_ternary("InP", "GaP", x, T)
    if key == "AlInP":
        return _zb_ternary("InP", "AlP", x, T)
    if key == "GaAsP":
        return _zb_ternary("GaP", "GaAs", x, T)
    if key == "InAsP":
        return _zb_ternary("InAs", "InP", x, T)
    if key == "InGaAsP":
        return _zb_square(x, y, T)
    if key == "AlGaInAs":
        return _triangle({"AlAs": x, "GaAs": y, "InAs": 1 - x - y},
                         lambda A, B, f: _zb_ternary(A, B, f, T), lambda n: _zb_binary_T(n, T))
    raise ValueError(f"Unknown material '{key}'")


# --------------------------------------------------------------------------- wurtzite interpolation
_WZ_LINEAR = ("a", "c", "me", "mh", "eps", "C11", "C12", "C13", "C33", "C44", "Psp", "e31", "e33", "e15", "Ed", "Ea")


def _wz_binary_T(name, T):
    b = WZ[name]
    p = {k: b[k] for k in _WZ_LINEAR}
    p["Eg"] = varshni(b["Eg0"], b["alpha"], b["beta"], T)
    return p


def _wz_ternary(A, B, xa, T):
    pa, pb = _wz_binary_T(A, T), _wz_binary_T(B, T)
    bow = WZ_BOW.get(frozenset((A, B)), 0.0)
    out = {k: xa * pa[k] + (1 - xa) * pb[k] for k in pa}
    out["Eg"] -= xa * (1 - xa) * bow
    return out


def _wz_params(key, x, y, T):
    x = float(np.clip(x, 0, 1)); y = float(np.clip(y, 0, 1))
    if key in WZ:
        p = _wz_binary_T(key, T)
    elif key == "AlGaN":
        p = _wz_ternary("AlN", "GaN", x, T)
    elif key == "InGaN":
        p = _wz_ternary("InN", "GaN", x, T)
    elif key == "AlInN":
        p = _wz_ternary("InN", "AlN", x, T)
    elif key == "AlInGaN":
        p = _triangle({"AlN": x, "InN": y, "GaN": 1 - x - y},
                      lambda A, B, f: _wz_ternary(A, B, f, T), lambda n: _wz_binary_T(n, T))
    else:
        raise ValueError(f"Unknown material '{key}'")
    eg_gan = _wz_binary_T("GaN", T)["Eg"]
    p["VBO"] = GAN_VBO - (1 - NITRIDE_CB_FRACTION) * (p["Eg"] - eg_gan)
    # Donor (Si) energy: shallow up to x(Al) = 0.6, then deepening toward AlN (DX-like).
    return p


# --------------------------------------------------------------------------- public: one alloy
def alloy(key, x=0.0, y=0.0, T=300.0):
    """Unstrained parameters of one material.

    Returns a dict with crystal, lattice (a, c), eps, valleys [{name, E, m}], holes [{name, E, m}],
    elastic and polarization constants, default dopant ionization energies (meV) and the
    quantum-well masses (me_qw, mhh_z, mlh_z) for the Schrodinger solver.
    Energies are absolute (VM2001 scale), not yet strained.
    """
    if key not in CATALOG_KEYS:
        raise ValueError(f"Unknown material '{key}'")
    cr = crystal_of(key)
    out = {"key": key, "crystal": cr, "x": x, "y": y, "T": T}
    if cr == "zb":
        p = _zb_params(key, x, y, T)
        ev = p["VBO"]
        out.update(a=p["a"], c=None, eps=p["eps"], C11=p["C11"], C12=p["C12"], ac=p["ac"], av=p["av"], b=p["b"])
        out["valleys"] = [dict(name="Γ", E=ev + p["EgG"], m=p["meG"]),
                          dict(name="X", E=ev + p["EgX"], m=p["mX"]),
                          dict(name="L", E=ev + p["EgL"], m=p["mL"])]
        out["holes"] = [dict(name="hh", E=ev, m=p["mhh"]), dict(name="lh", E=ev, m=p["mlh"])]
        out["me_qw"] = p["meG"]
        out["mhh_z"] = 1.0 / max(p["g1"] - 2 * p["g2"], 1e-3)
        out["mlh_z"] = 1.0 / (p["g1"] + 2 * p["g2"])
        is_inp_like = key in ("InP", "InGaAs", "InAlAs", "InGaAsP", "AlGaInAs", "InAs", "InAsP")
        out["Ed"] = 6.0
        out["Ea"] = 30.0 if not is_inp_like else 35.0
    elif cr == "wz":
        p = _wz_params(key, x, y, T)
        ev = p["VBO"]
        out.update(a=p["a"], c=p["c"], eps=p["eps"],
                   C11=p["C11"], C12=p["C12"], C13=p["C13"], C33=p["C33"], C44=p["C44"],
                   Psp=p["Psp"], e31=p["e31"], e33=p["e33"], e15=p["e15"])
        out["valleys"] = [dict(name="Γ", E=ev + p["Eg"], m=p["me"])]
        out["holes"] = [dict(name="hh", E=ev, m=p["mh"])]
        out["me_qw"] = p["me"]
        out["mhh_z"] = p["mh"]
        out["mlh_z"] = p["mh"]
        xal = x if key in ("AlGaN", "AlN", "AlInGaN") else (1 - x if key == "AlInN" else 0.0)
        if key == "AlN":
            xal = 1.0
        if key == "AlInN":
            xal = 1 - x
        out["Ed"] = 15.0 + max(0.0, xal - 0.6) / 0.4 * (WZ["AlN"]["Ed"] - 15.0)
        out["Ea"] = p["Ea"]
    else:
        Eg = varshni(SI["Eg0"], SI["alpha"], SI["beta"], T)
        ev = SI["VBO"]
        out.update(a=SI["a"], c=None, eps=SI["eps"])
        out["valleys"] = [dict(name="X", E=ev + Eg, m=SI["mX"])]
        out["holes"] = [dict(name="h", E=ev, m=SI["mh"])]
        out["me_qw"] = 0.916    # longitudinal mass of the two [001] valleys
        out["mhh_z"] = 0.49
        out["mlh_z"] = 0.16
        out["Ed"] = SI["Ed"]
        out["Ea"] = SI["Ea"]
    out["Ec"] = min(v["E"] for v in out["valleys"])
    out["Ev"] = max(h["E"] for h in out["holes"])
    out["Eg"] = out["Ec"] - out["Ev"]
    return out


def catalog():
    return [dict(key=k, label=l, system=s, comp=c, ncomp=n, crystal=crystal_of(k)) for k, l, s, c, n in CATALOG]
