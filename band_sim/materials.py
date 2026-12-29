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
  Nitride heterojunction offsets use the common rule dEc : dEv = 70 : 30 (NITRIDE_CB_FRACTION), or
  optionally the VM2003 absolute valence-band energies (Table II), linear in composition.
  Strain shifts of the nitride band edges: VM2003 interband deformation potentials a1 = acz - D1,
  a2 = act - D2, valence-band D1..D6, crystal-field and spin-orbit splittings (GaN and InN values
  all from VM2003 Table I (checked against the paper; AlN D1..D6 there are Shimada et al.'s). The valence-band edges come
  from the 6x6 strain Hamiltonian of S. L. Chuang and C. S. Chang, PRB 54, 2491 (1996), at k = 0.
* Silicon: Green, J. Appl. Phys. 67, 2944 (1990) effective masses for Nc, Nv at 300 K;
  Varshni coefficients from Thurmond (1975).

Every alloy result is a plain dict so the web page can show it in the Layer table and Materials tab.
"""
import numpy as np

NITRIDE_CB_FRACTION = 0.70
# Alternative: VM2003 Table II absolute valence-band maxima (GaN -2.64, AlN -3.44, InN -2.34 eV),
# i.e. VBO relative to GaN, interpolated linearly in the binary fractions (no VBO bowing, as VM2003).
VM2003_VBO_REL = {"GaN": 0.0, "AlN": -0.80, "InN": 0.30}

# --------------------------------------------------------------------------- polarization constant sets
# "romanov": the WZ table above (Romanov et al. 2006; Psp from Bernardini et al. 1997), linear in alloys.
# Alternative sets: binary values plus pair bowing X(x) = x X_A + (1-x) X_B + x(1-x) b_AB.
POL_SETS = {
    # P.-Y. Prodhomme, A. Beya-Wakata and G. Bester, PRB 88, 121304(R) (2013): proper first-order e's and
    # Psp (Table II, LDA) and composition bowing of e15, e31, e33 (Table III). Psp linear.
    "prodhomme2013": dict(
        binary={"AlN": dict(e15=-0.35, e31=-0.67, e33=1.67, Psp=-0.095),
                "GaN": dict(e15=-0.31, e31=-0.44, e33=0.75, Psp=-0.027),
                "InN": dict(e15=-0.43, e31=-0.59, e33=1.14, Psp=-0.035)},
        bow={frozenset(("GaN", "AlN")): dict(e15=-0.032, e31=0.106, e33=-0.671),
             frozenset(("GaN", "InN")): dict(e15=-0.275, e31=0.222, e33=-0.550),
             frozenset(("InN", "AlN")): dict(e15=-0.305, e31=0.540, e33=-2.178)}),
    # O. Ambacher et al., J. Phys.: Condens. Matter 14, 3399 (2002): e31, e33 of Zoroddu et al. (Table 3,
    # "theory 2", the values used in the paper), e15 experimental (Table 3), elastic constants as Romanov
    # (Wright, "theory 1"), Psp with bowing for all three ternaries (eq. 13). e's linear in alloys.
    "ambacher2002": dict(
        binary={"AlN": dict(e15=-0.48, e31=-0.53, e33=1.50, Psp=-0.090),
                "GaN": dict(e15=-0.30, e31=-0.34, e33=0.67, Psp=-0.034),
                "InN": dict(e15=-0.22, e31=-0.41, e33=0.81, Psp=-0.042)},
        bow={frozenset(("GaN", "AlN")): dict(Psp=0.021),
             frozenset(("GaN", "InN")): dict(Psp=0.037),
             frozenset(("InN", "AlN")): dict(Psp=0.070)}),
    # O. Ambacher et al., J. Appl. Phys. 129, 204501 (2021): e31, e33 linear (eqs. 17c-f), Psp with bowing
    # (eqs. 19a-b). InGaN is not covered there: linear between the GaN and InN end points. e15 is not
    # given (c-plane paper); Prodhomme 2013 values are used for it.
    "ambacher2021": dict(
        binary={"AlN": dict(e15=-0.35, e31=-0.593, e33=1.471, Psp=-0.090),
                "GaN": dict(e15=-0.31, e31=-0.340, e33=0.670, Psp=-0.034),
                "InN": dict(e15=-0.43, e31=-0.410, e33=0.810, Psp=-0.042)},
        bow={frozenset(("GaN", "AlN")): dict(Psp=0.019),
             frozenset(("InN", "AlN")): dict(Psp=0.071)}),
    # S. Yu. Karpov, "Visible light-emitting diodes", ch. 14 in J. Piprek (ed.), Nitride Semiconductor Devices:
    # Principles and Simulation (Wiley-VCH, 2007), Table 14.1 (the SiLENSe 2.0 set of that time): a, C_ij,
    # e_ij, Psp. Alloys by Vegard's law for a, C_ij, Psp and for Lambda = e31 - e33 C13/C33 (eqs. 14.1-14.4),
    # so the c-plane piezo polarization 2 eps_xx Lambda is linear in composition. c is not tabulated there
    # (c-plane only); it is kept from the default table.
    "karpov2007": dict(
        binary={"AlN": dict(a=3.112, C11=395, C12=140, C13=105, C33=395, C44=100,
                            e33=1.55, e31=-0.58, e15=-0.48, Psp=-0.081),
                "GaN": dict(a=3.188, C11=375, C12=140, C13=115, C33=385, C44=120,
                            e33=0.65, e31=-0.33, e15=-0.33, Psp=-0.029),
                "InN": dict(a=3.540, C11=225, C12=110, C13=95, C33=200, C44=45,
                            e33=0.43, e31=-0.22, e15=-0.22, Psp=-0.032)},
        bow={}, lambda_linear=True),
    # C. E. Dreyer, A. Janotti, C. G. Van de Walle and D. Vanderbilt, PRX 6, 021038 (2016): HSE, spontaneous
    # polarization referred to the layered hexagonal structure (Table I) used with the IMPROPER e31 (Table II),
    # Eqs. (16) and (18); e33 proper = improper; alloys linear; elastic constants from VM2003 (their Ref. 29).
    # Psp_H is a property of each binary at its own HSE lattice constants (their Table S2), and the
    # interface-charge cancellation the paper relies on needs strains measured in that same geometry. Here the
    # strains come from the experimental lattice constants, so each Psp_H is first carried from the HSE to the
    # experimental lattice with Eq. (18) itself: Psp += 2 e1 e31_imp + e3 e33 (see _dreyer_psp).
    # Only Psp differences matter at interfaces, so all Psp are then shifted by one constant that puts GaN at
    # its usual value (-0.035, ZB reference); this keeps free-surface charges on the familiar scale.
    # e15 is not given there (c-plane paper): the Prodhomme 2013 proper values are used, without an improper
    # shear correction, so tilted orientations with this set are approximate.
    "dreyer2016": dict(
        binary={"AlN": dict(Psp=1.351, e31=-2.027, e33=1.569, e15=-0.35,
                            C11=396, C12=137, C13=108, C33=373, C44=116),
                "GaN": dict(Psp=1.312, e31=-1.863, e33=1.020, e15=-0.31,
                            C11=390, C12=145, C13=106, C33=398, C44=105),
                "InN": dict(Psp=1.026, e31=-1.63, e33=1.238, e15=-0.43,
                            C11=223, C12=115, C13=92, C33=224, C44=48)},
        bow={}),
}
_DREYER_HSE_AC = {"GaN": (3.205, 5.200), "AlN": (3.099, 4.959), "InN": (3.587, 5.762)}


def _dreyer_psp():
    b = POL_SETS["dreyer2016"]["binary"]
    for n, (a, c) in _DREYER_HSE_AC.items():
        e1, e3 = (WZ[n]["a"] - a) / a, (WZ[n]["c"] - c) / c
        b[n]["Psp"] += 2 * e1 * b[n]["e31"] + e3 * b[n]["e33"]
    shift = b["GaN"]["Psp"] + 0.035
    for n in b:
        b[n]["Psp"] -= shift


GAAS_FAMILY = ("GaAs", "AlGaAs", "AlAs")


def resolve_zb_offsets(name, substrate_key):
    """'auto': linear (model-solid) In-As valence bands on GaAs-family substrates, VM2001 bowing otherwise."""
    if name in ("vm2001", "linear"):
        return name
    return "linear" if substrate_key in GAAS_FAMILY else "vm2001"


def resolve_pol_set(name, theta):
    """'auto': Dreyer 2016 for c-plane (theta 0 or 180), Prodhomme 2013 for tilted growth. None: the default,
    Romanov 2006 with Bernardini 1997 P_sp (the most widely used constants; default since v0.3.11)."""
    if name in (None, ""):
        return "romanov"
    if name == "auto":
        return "dreyer2016" if min(abs(theta), abs(180 - theta)) < 1e-6 else "prodhomme2013"
    return name if name in POL_SETS else "romanov"


def _binary_fractions(key, x, y):
    return {"AlGaN": {"AlN": x, "GaN": 1 - x}, "InGaN": {"InN": x, "GaN": 1 - x},
            "AlInN": {"InN": x, "AlN": 1 - x},
            "AlInGaN": {"AlN": x, "InN": y, "GaN": max(0.0, 1 - x - y)}}.get(key, {key: 1.0})


def _apply_pol_set(p, key, x, y, name):
    st = POL_SETS[name]
    f = _binary_fractions(key, x, y)
    for k in st["binary"]["GaN"]:
        v = sum(st["binary"][b][k] * w for b, w in f.items())
        names = list(f)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                v += f[names[i]] * f[names[j]] * st["bow"].get(frozenset((names[i], names[j])), {}).get(k, 0.0)
        p[k] = v
    if st.get("lambda_linear"):
        lam = sum((st["binary"][b]["e31"] - st["binary"][b]["e33"] * st["binary"][b]["C13"] / st["binary"][b]["C33"])
                  * w for b, w in f.items())
        p["e31"] = lam + p["e33"] * p["C13"] / p["C33"]

# --------------------------------------------------------------------------- zinc-blende binaries (VM2001)
# Valley DOS masses: m_dos = N^(2/3) (ml mt^2)^(1/3), N = 3 (X), 4 (L).
def _mv(ml, mt, n):
    return n ** (2.0 / 3.0) * (ml * mt * mt) ** (1.0 / 3.0)


ZB = {
    "GaAs": dict(a=5.65325, EgG=1.519, aG=0.5405e-3, bG=204, EgX=1.981, aX=0.460e-3, bX=204,
                 EgL=1.815, aL=0.605e-3, bL=204, meG=0.067, mX=_mv(1.3, 0.23, 3), mL=_mv(1.9, 0.0754, 4), Xl=1.3, Xt=0.23, Ll=1.9, Lt=0.0754,
                 VBO=-0.80, g1=6.98, g2=2.06, mhh=0.51, mlh=0.082, eps=12.90, C11=1221, C12=566,
                 ac=-7.17, av=1.16, b=-2.0),
    "AlAs": dict(a=5.6611, EgG=3.099, aG=0.885e-3, bG=530, EgX=2.24, aX=0.70e-3, bX=530,
                 EgL=2.46, aL=0.605e-3, bL=204, meG=0.15, mX=_mv(0.97, 0.22, 3), mL=_mv(1.32, 0.15, 4), Xl=0.97, Xt=0.22, Ll=1.32, Lt=0.15,
                 VBO=-1.33, g1=3.76, g2=0.82, mhh=0.76, mlh=0.15, eps=10.06, C11=1250, C12=534,
                 ac=-5.64, av=2.47, b=-2.3),
    "InAs": dict(a=6.0583, EgG=0.417, aG=0.276e-3, bG=93, EgX=1.433, aX=0.276e-3, bX=93,
                 EgL=1.133, aL=0.276e-3, bL=93, meG=0.026, mX=_mv(1.13, 0.16, 3), mL=_mv(0.64, 0.05, 4), Xl=1.13, Xt=0.16, Ll=0.64, Lt=0.05,
                 VBO=-0.59, g1=20.0, g2=8.5, mhh=0.41, mlh=0.026, eps=15.15, C11=832.9, C12=452.6,
                 ac=-5.08, av=1.00, b=-1.8),
    "InP": dict(a=5.8697, EgG=1.4236, aG=0.363e-3, bG=162, EgX=2.384, aX=0.37e-3, bX=0,
                EgL=2.014, aL=0.363e-3, bL=162, meG=0.0795, mX=_mv(1.6, 0.27, 3), mL=_mv(1.64, 0.0886, 4), Xl=1.6, Xt=0.27, Ll=1.64, Lt=0.0886,
                VBO=-0.94, g1=5.08, g2=1.60, mhh=0.60, mlh=0.12, eps=12.50, C11=1011, C12=561,
                ac=-6.0, av=0.6, b=-2.0),
    "GaP": dict(a=5.4505, EgG=2.886, aG=0.1081e-3, bG=164, EgX=2.35, aX=0.5771e-3, bX=372,
                EgL=2.72, aL=0.5771e-3, bL=372, meG=0.13, mX=_mv(2.0, 0.253, 3), mL=_mv(1.2, 0.15, 4), Xl=2.0, Xt=0.253, Ll=1.2, Lt=0.15,
                VBO=-1.27, g1=4.05, g2=0.49, mhh=0.52, mlh=0.17, eps=11.10, C11=1405, C12=620.3,
                ac=-8.2, av=1.7, b=-1.6),
    "AlP": dict(a=5.4672, EgG=3.63, aG=0.5771e-3, bG=372, EgX=2.52, aX=0.318e-3, bX=588,
                EgL=3.57, aL=0.318e-3, bL=588, meG=0.22, mX=_mv(2.68, 0.155, 3), mL=_mv(1.2, 0.15, 4), Xl=2.68, Xt=0.155, Ll=1.2, Lt=0.15,
                VBO=-1.74, g1=3.35, g2=0.71, mhh=0.63, mlh=0.20, eps=9.80, C11=1330, C12=630,
                ac=-5.7, av=3.0, b=-1.5),
    "GaSb": dict(a=6.0959, EgG=0.812, aG=0.417e-3, bG=140, EgX=1.141, aX=0.475e-3, bX=94,
                 EgL=0.875, aL=0.597e-3, bL=140, meG=0.039, mX=_mv(1.51, 0.22, 3), mL=_mv(1.3, 0.10, 4), Xl=1.51, Xt=0.22, Ll=1.3, Lt=0.10,
                 VBO=-0.03, g1=13.4, g2=4.7, mhh=0.40, mlh=0.044, eps=15.7, C11=884.2, C12=402.6,
                 ac=-7.5, av=0.8, b=-2.0),
    "AlSb": dict(a=6.1355, EgG=2.386, aG=0.42e-3, bG=140, EgX=1.696, aX=0.39e-3, bX=140,
                 EgL=2.329, aL=0.58e-3, bL=140, meG=0.14, mX=_mv(1.357, 0.123, 3), mL=_mv(1.64, 0.23, 4), Xl=1.357, Xt=0.123, Ll=1.64, Lt=0.23,
                 VBO=-0.41, g1=5.18, g2=1.19, mhh=0.90, mlh=0.13, eps=12.04, C11=876.9, C12=434.1,
                 ac=-4.5, av=1.4, b=-1.35),
    "InSb": dict(a=6.4794, EgG=0.235, aG=0.32e-3, bG=170, EgX=0.63, aX=0.0, bX=0,
                 EgL=0.93, aL=0.0, bL=0, meG=0.0135, mX=_mv(1.0, 0.2, 3), mL=_mv(1.0, 0.1, 4), Xl=1.0, Xt=0.2, Ll=1.0, Lt=0.1,
                 VBO=0.0, g1=34.8, g2=15.5, mhh=0.43, mlh=0.015, eps=16.8, C11=684.7, C12=373.5,
                 ac=-6.94, av=0.36, b=-2.0),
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
    frozenset(("InSb", "GaSb")): dict(EgG=0.415, EgX=0.33, EgL=0.4, meG=0.0092),
    frozenset(("AlSb", "GaSb")): dict(),                    # Gamma bowing is composition dependent, see below
    frozenset(("AlSb", "InSb")): dict(EgG=0.43),
    frozenset(("InAs", "InSb")): dict(EgG=0.67, EgX=0.6, EgL=0.6, meG=0.035),
    frozenset(("GaAs", "GaSb")): dict(EgG=1.43, EgX=1.2, EgL=1.2, VBO=-1.06),
    frozenset(("AlAs", "AlSb")): dict(EgG=0.8, EgX=0.28, EgL=0.28, VBO=-1.71),
}

# --------------------------------------------------------------------------- wurtzite nitrides
WZ = {
    "GaN": dict(a=3.189, c=5.185, Eg0=3.510, alpha=0.909e-3, beta=830, me=0.20, mh=1.50, eps=9.5,
                C11=367, C12=135, C13=103, C33=405, C44=95, Psp=-0.029, e31=-0.49, e33=0.73, e15=-0.40,
                Ed=15.0, Ea=170.0,
                a1=-4.9, a2=-11.3, D1=-3.7, D2=4.5, D3=8.2, D4=-4.1, D5=-4.0, D6=-5.5, dcr=0.010, dso=0.017,
                A1=-7.21, A2=-0.44, A3=6.68, A4=-3.46, A5=-3.40, A6=-4.90),
    "AlN": dict(a=3.112, c=4.982, Eg0=6.25, alpha=1.799e-3, beta=1462, me=0.32, mh=2.70, eps=9.0,
                C11=396, C12=137, C13=108, C33=373, C44=116, Psp=-0.081, e31=-0.58, e33=1.55, e15=-0.48,
                Ed=250.0, Ea=510.0,
                a1=-3.4, a2=-11.8, D1=-17.1, D2=7.9, D3=8.8, D4=-3.9, D5=-3.4, D6=-3.4, dcr=-0.169, dso=0.019,
                A1=-3.86, A2=-0.25, A3=3.58, A4=-1.32, A5=-1.47, A6=-1.64),
    "InN": dict(a=3.54, c=5.705, Eg0=0.78, alpha=0.245e-3, beta=624, me=0.07, mh=1.00, eps=15.3,
                C11=223, C12=115, C13=92, C33=224, C44=48, Psp=-0.032, e31=-0.49, e33=0.73, e15=-0.40,
                Ed=10.0, Ea=70.0,
                a1=-3.5, a2=-3.5, D1=-3.7, D2=4.5, D3=8.2, D4=-4.1, D5=-4.0, D6=-5.5, dcr=0.040, dso=0.005,
                A1=-8.21, A2=-0.68, A3=7.57, A4=-5.23, A5=-5.11, A6=-5.96),
}
_dreyer_psp()
WZ_BOW = {
    frozenset(("AlN", "GaN")): 0.8,
    frozenset(("InN", "GaN")): 1.4,
    frozenset(("AlN", "InN")): 2.5,
}
# Absolute energy scale: the VM2001 VBO scale shifted so that the vacuum level is at VACUUM_VM
# (fixed by the GaAs electron affinity, 4.07 eV). Electron affinity chi = VACUUM_VM - Ec.
VACUUM_VM = 4.694
# GaN valence band set from its electron affinity, 4.1 eV, at 300 K (Eg = 3.438 eV)
GAN_VBO = VACUUM_VM - 4.1 - 3.438

# --------------------------------------------------------------------------- insulators (amorphous)
# Band gap, electron affinity and static dielectric constant from J. Robertson,
# J. Vac. Sci. Technol. B 18, 1785 (2000) and Eur. Phys. J. Appl. Phys. 28, 265 (2004).
INSULATORS = {
    "SiO2": dict(Eg=9.0, chi=0.9, eps=3.9),
    "Si3N4": dict(Eg=5.3, chi=2.1, eps=7.0),
    "Al2O3": dict(Eg=8.8, chi=1.0, eps=9.0),
    "HfO2": dict(Eg=5.8, chi=2.5, eps=25.0),
    "ZrO2": dict(Eg=5.8, chi=2.5, eps=25.0),
}

# --------------------------------------------------------------------------- silicon
SI = dict(a=5.431, Eg0=1.170, alpha=0.473e-3, beta=636, mX=1.09, mh=1.15, eps=11.7, VBO=-0.476,
          Ed=45.0, Ea=45.0)

# Group IV: valley gaps (Varshni, eV), DOS masses, VBO on the absolute scale. Si: Thurmond (1975), Green (1990);
# Si L and Gamma edges taken as T-independent (2.0 and 3.4 eV). Ge: Thurmond (1975). Relaxed Ge valence band 0.60 eV
# above Si (model-solid, Van de Walle PRB 39, 1871 (1989): Ev,av offset plus the spin-orbit difference; Danny 2026-12-08),
# which puts the Ge electron affinity near 3.9 eV (measured 4.0-4.13).
# SiGe: valley gaps, masses and offsets interpolated linearly (crossover from X to L near x = 0.85, as in
# Weber and Alonso, PRB 40, 5683 (1989)); no strain.
IV = {
    "Si": dict(a=5.431, X=(1.170, 0.473e-3, 636), L=(2.0, 0.0, 0), G=(3.4, 0.0, 0), mX=1.09, mL=1.0, mG=0.3, Xl=0.916, Xt=0.19, Ll=1.59, Lt=0.0815,
               mhh=0.54, mlh=0.15, mh_dos=1.15, eps=11.7, VBO=-0.476, Ed=45.0, Ea=45.0, me_qw=0.916, mhh_z=0.29, mlh_z=0.20),
    "Ge": dict(a=5.658, X=(0.931, 0.4774e-3, 235), L=(0.7437, 0.4774e-3, 235), G=(0.8893, 0.6842e-3, 398),
               mX=_mv(1.35, 0.29, 6), mL=_mv(1.59, 0.0815, 4), mG=0.038, Xl=1.35, Xt=0.29, Ll=1.59, Lt=0.0815, mhh=0.28, mlh=0.044, mh_dos=0.29,
               eps=16.2, VBO=-0.476 + 0.60, Ed=12.0, Ea=11.0, me_qw=1.59, mhh_z=0.20, mlh_z=0.046),
}
# Strain (pseudomorphic (001) growth). Elastic constants (GPa): Si 165.8/63.9, Ge 128.5/48.3 (Landolt-Boernstein).
# Deformation potentials (eV) from C. G. Van de Walle, PRB 39, 1871 (1989), Table I (model-solid theory, Van de Walle and
# Martin PRB 34, 5621 (1986)): valence hydrostatic av, shear b, spin-orbit d0; conduction Delta (X) and L valleys:
# dilatation (Xi_d + Xi_u/3) on the absolute scale (= av + the tabulated Xi_d + Xi_u/3 - av), shear Xi_u(Delta).
# The Gamma valley (relevant only for Ge-rich alloys) uses the gap deformation potential -9.1 eV from the Ge E0 pressure
# coefficient (12.1 meV/kbar, bulk modulus 75 GPa), on top of av.
IV_STRAIN = {
    "Si": dict(C11=165.8, C12=63.9, av=2.46, b=-2.35, d0=0.044, acX=2.46 + 1.72, XiuX=9.16, acL=2.46 - 3.12, acG=2.46 - 9.1),
    "Ge": dict(C11=128.5, C12=48.3, av=1.24, b=-2.86, d0=0.29, acX=1.24 + 1.31, XiuX=9.42, acL=1.24 - 2.78, acG=1.24 - 9.1),
}
for _k in IV:
    IV[_k].update(IV_STRAIN[_k])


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
    ("GaSb", "GaSb", "Antimonides (zinc blende)", "", 0),
    ("AlSb", "AlSb", "Antimonides (zinc blende)", "", 0),
    ("InSb", "InSb", "Antimonides (zinc blende)", "", 0),
    ("InGaSb", "InₓGa₁₋ₓSb", "Antimonides (zinc blende)", "x = In fraction", 1),
    ("AlGaSb", "AlₓGa₁₋ₓSb", "Antimonides (zinc blende)", "x = Al fraction", 1),
    ("AlInSb", "Al₁₋ₓInₓSb", "Antimonides (zinc blende)", "x = In fraction", 1),
    ("InAsSb", "InAs₁₋ₓSbₓ", "Antimonides (zinc blende)", "x = Sb fraction (0.09 matches GaSb)", 1),
    ("GaAsSb", "GaAs₁₋ₓSbₓ", "Antimonides (zinc blende)", "x = Sb fraction (0.49 matches InP)", 1),
    ("AlAsSb", "AlAs₁₋ₓSbₓ", "Antimonides (zinc blende)", "x = Sb fraction (0.56 matches InP, 0.92 GaSb)", 1),
    ("AlGaAsSb", "AlₓGa₁₋ₓAsᵧSb₁₋ᵧ", "Antimonides (zinc blende)", "x = Al, y = As (y ≈ 0.08x matches GaSb)", 2),
    ("InGaAsSb", "InₓGa₁₋ₓAsᵧSb₁₋ᵧ", "Antimonides (zinc blende)", "x = In, y = As (y ≈ 0.9x matches GaSb)", 2),
    ("GaN", "GaN", "III-nitride (wurtzite)", "", 0),
    ("AlN", "AlN", "III-nitride (wurtzite)", "", 0),
    ("InN", "InN", "III-nitride (wurtzite)", "", 0),
    ("AlGaN", "AlₓGa₁₋ₓN", "III-nitride (wurtzite)", "x = Al fraction", 1),
    ("InGaN", "InₓGa₁₋ₓN", "III-nitride (wurtzite)", "x = In fraction", 1),
    ("AlInN", "Al₁₋ₓInₓN", "III-nitride (wurtzite)", "x = In fraction (0.18 matches GaN)", 1),
    ("AlInGaN", "AlₓInᵧGa₁₋ₓ₋ᵧN", "III-nitride (wurtzite)", "x = Al, y = In", 2),
    ("Si", "Si", "Group IV (diamond)", "", 0),
    ("Ge", "Ge", "Group IV (diamond)", "", 0),
    ("SiGe", "Si₁₋ₓGeₓ", "Group IV (diamond)", "x = Ge fraction (unstrained)", 1),
    ("SiO2", "SiO₂", "Insulators (gate oxides)", "", 0),
    ("Si3N4", "Si₃N₄", "Insulators (gate oxides)", "", 0),
    ("Al2O3", "Al₂O₃", "Insulators (gate oxides)", "", 0),
    ("HfO2", "HfO₂", "Insulators (gate oxides)", "", 0),
    ("ZrO2", "ZrO₂", "Insulators (gate oxides)", "", 0),
]
CATALOG_KEYS = {c[0] for c in CATALOG}


def crystal_of(key):
    if key in INSULATORS:
        return "amorph"
    if key in ("Si", "Ge", "SiGe"):
        return "dia"
    if key.endswith("N"):
        return "wz"
    return "zb"


# --------------------------------------------------------------------------- zinc-blende interpolation
_ZB_LINEAR = ("a", "meG", "mX", "mL", "Xl", "Xt", "Ll", "Lt", "mhh", "mlh", "g1", "g2", "eps", "C11", "C12", "ac", "av", "b")


def _zb_binary_T(name, T):
    b = ZB[name]
    p = {k: b[k] for k in _ZB_LINEAR}
    p["VBO"] = b["VBO"]
    p["EgG"] = varshni(b["EgG"], b["aG"], b["bG"], T)
    p["EgX"] = varshni(b["EgX"], b["aX"], b["bX"], T)
    p["EgL"] = varshni(b["EgL"], b["aL"], b["bL"], T)
    return p


_LINEAR_VBO_PAIRS = (frozenset(("InAs", "GaAs")), frozenset(("InAs", "AlAs")))


def _zb_ternary(A, B, xa, T, lin=False):
    """A_x B_(1-x) ternary from two binaries (common anion or common cation), x = fraction of A.

    lin=True drops the VM2001 valence-band-offset bowing of the In-Ga-As and In-Al-As pairs (model-solid,
    linear average valence band as in Van de Walle 1989 and Coldren and Corzine), used for layers on GaAs.
    """
    pa, pb = _zb_binary_T(A, T), _zb_binary_T(B, T)
    bow = dict(ZB_BOW.get(frozenset((A, B)), {}))
    if lin and frozenset((A, B)) in _LINEAR_VBO_PAIRS:
        bow.pop("VBO", None)
    if frozenset((A, B)) == frozenset(("AlAs", "GaAs")):
        xal = xa if A == "AlAs" else 1 - xa
        bow["EgG"] = -0.127 + 1.310 * xal
    if frozenset((A, B)) == frozenset(("AlSb", "GaSb")):
        xal = xa if A == "AlSb" else 1 - xa
        bow["EgG"] = -0.044 + 1.22 * xal
    out = {}
    for k in pa:
        out[k] = xa * pa[k] + (1 - xa) * pb[k] - xa * (1 - xa) * bow.get(k, 0.0)
    return out


def _zb_square(x, y, T, c1="Ga", c2="In", a1="As", a2="P", lin=False):
    """c1_x c2_(1-x) a1_y a2_(1-y) from its four ternaries (VM2001 quaternary interpolation)."""
    x = float(np.clip(x, 0, 1)); y = float(np.clip(y, 0, 1))
    den = x * (1 - x) + y * (1 - y)
    if den < 1e-12:   # a corner: a binary
        return _zb_binary_T((c1 if x > 0.5 else c2) + (a1 if y > 0.5 else a2), T)
    Ta1 = _zb_ternary(c1 + a1, c2 + a1, x, T, lin)
    Ta2 = _zb_ternary(c1 + a2, c2 + a2, x, T, lin)
    Tc1 = _zb_ternary(c1 + a1, c1 + a2, y, T, lin)
    Tc2 = _zb_ternary(c2 + a1, c2 + a2, y, T, lin)
    out = {}
    for k in Ta1:
        out[k] = (x * (1 - x) * (y * Ta1[k] + (1 - y) * Ta2[k]) + y * (1 - y) * (x * Tc1[k] + (1 - x) * Tc2[k])) / den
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


def _zb_params(key, x, y, T, lin=False):
    x = float(np.clip(x, 0, 1)); y = float(np.clip(y, 0, 1))
    if key in ZB:
        return _zb_binary_T(key, T)
    if key == "AlGaAs":
        return _zb_ternary("AlAs", "GaAs", x, T, lin)
    if key == "InGaAs":
        return _zb_ternary("InAs", "GaAs", x, T, lin)
    if key == "InAlAs":
        return _zb_ternary("InAs", "AlAs", x, T, lin)
    if key == "InGaP":
        return _zb_ternary("InP", "GaP", x, T, lin)
    if key == "AlInP":
        return _zb_ternary("InP", "AlP", x, T, lin)
    if key == "GaAsP":
        return _zb_ternary("GaP", "GaAs", x, T, lin)
    if key == "InAsP":
        return _zb_ternary("InAs", "InP", x, T, lin)
    if key == "InGaAsP":
        return _zb_square(x, y, T, lin=lin)
    if key == "InGaSb":
        return _zb_ternary("InSb", "GaSb", x, T, lin)
    if key == "AlGaSb":
        return _zb_ternary("AlSb", "GaSb", x, T, lin)
    if key == "AlInSb":
        return _zb_ternary("InSb", "AlSb", x, T, lin)
    if key == "InAsSb":
        return _zb_ternary("InSb", "InAs", x, T, lin)
    if key == "GaAsSb":
        return _zb_ternary("GaSb", "GaAs", x, T, lin)
    if key == "AlAsSb":
        return _zb_ternary("AlSb", "AlAs", x, T, lin)
    if key == "AlGaAsSb":
        return _zb_square(x, y, T, "Al", "Ga", "As", "Sb", lin=lin)
    if key == "InGaAsSb":
        return _zb_square(x, y, T, "In", "Ga", "As", "Sb", lin=lin)
    if key == "AlGaInAs":
        return _triangle({"AlAs": x, "GaAs": y, "InAs": 1 - x - y},
                         lambda A, B, f: _zb_ternary(A, B, f, T, lin), lambda n: _zb_binary_T(n, T))
    raise ValueError(f"Unknown material '{key}'")


# --------------------------------------------------------------------------- wurtzite interpolation
_WZ_LINEAR = ("a", "c", "me", "mh", "eps", "C11", "C12", "C13", "C33", "C44", "Psp", "e31", "e33", "e15", "Ed", "Ea",
              "a1", "a2", "D1", "D2", "D3", "D4", "D5", "D6", "dcr", "dso", "A1", "A2", "A3", "A4", "A5", "A6")


# Alternative strain set: Yan, Rinke, Janotti, Scheffler and Van de Walle, PRB 90, 125118 (2014), Table III, HSE
# (recommended): band-gap deformation potentials a1 = acz - D1, a2 = act - D2 and D3..D6 for each binary (InN its own,
# not GaN's), used with the InGaN gap bowing b = 2.0 eV that the same paper fits to McCluskey's data after removing its
# strain shifts (Sec. IV A). The paper does not separate D1 and D2 from the conduction band; they only decide how the
# shift divides between the bands (not the gap), and VM2003's are kept for that.
YAN2014 = {"AlN": dict(a1=-4.36, a2=-12.35, D3=9.17, D4=-3.72, D5=-2.93, D6=-4.58),
           "GaN": dict(a1=-6.07, a2=-8.88, D3=5.38, D4=-2.69, D5=-2.56, D6=-3.88),
           "InN": dict(a1=-3.64, a2=-4.58, D3=2.68, D4=-1.78, D5=-2.07, D6=-3.02)}
YAN2014_BOW = {frozenset(("InN", "GaN")): 2.0}
# Chuang & Chang, PRB 54, 2491 (1996), Table III: isotropic conduction-band deformation potential a_cz = a_ct = a_c = a/2
# (GaN, a = -8.16 eV), applied to all binaries; valence band (D1-D6) and gaps stay VM2003
CC1996_AC = -4.08
_NITRIDE_SET = ["vm2003"]          # set by structure.build for the duration of one build


class nitride_set:
    """with nitride_set("yan2014"): ... builds nitride alloys from the Yan 2014 deformation potentials and bowing."""
    def __init__(self, name):
        self.name = name if name in ("yan2014", "cc1996") else "vm2003"
    def __enter__(self):
        self.prev = _NITRIDE_SET[0]; _NITRIDE_SET[0] = self.name
    def __exit__(self, *a):
        _NITRIDE_SET[0] = self.prev


def _wz_binary_T(name, T):
    b = WZ[name]
    p = {k: b[k] for k in _WZ_LINEAR}
    if _NITRIDE_SET[0] == "yan2014":
        p.update(YAN2014.get(name, {}))
    elif _NITRIDE_SET[0] == "cc1996" and "D1" in p:
        p["a1"] = CC1996_AC - p["D1"]; p["a2"] = CC1996_AC - p["D2"]     # a_cz = a1 + D1 = a_ct = a2 + D2 = a_c
    p["Eg"] = varshni(b["Eg0"], b["alpha"], b["beta"], T)
    return p


def _wz_ternary(A, B, xa, T):
    pa, pb = _wz_binary_T(A, T), _wz_binary_T(B, T)
    bow = WZ_BOW.get(frozenset((A, B)), 0.0)
    if _NITRIDE_SET[0] == "yan2014":
        bow = YAN2014_BOW.get(frozenset((A, B)), bow)
    out = {k: xa * pa[k] + (1 - xa) * pb[k] for k in pa}
    out["Eg"] -= xa * (1 - xa) * bow
    return out


def _wz_params(key, x, y, T, offsets="70:30", pol_set="romanov"):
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
    if pol_set in POL_SETS:
        _apply_pol_set(p, key, x, y, pol_set)
    if offsets == "vm2003":
        f = _binary_fractions(key, x, y)
        p["VBO"] = GAN_VBO + sum(VM2003_VBO_REL[b] * w for b, w in f.items())
    else:
        p["VBO"] = GAN_VBO - (1 - NITRIDE_CB_FRACTION) * (p["Eg"] - eg_gan)
    # Donor (Si) energy: shallow up to x(Al) = 0.6, then deepening toward AlN (DX-like).
    return p


def _iv_binary_T(name, T):
    b = IV[name]
    p = {k: v for k, v in b.items() if k not in ("X", "L", "G")}
    for v in ("X", "L", "G"):
        p["Eg" + v] = varshni(*b[v], T)
    return p


def _iv_params(key, x, T):
    if key in IV:
        return _iv_binary_T(key, T)
    x = float(np.clip(x, 0, 1))
    si, ge = _iv_binary_T("Si", T), _iv_binary_T("Ge", T)
    return {k: (1 - x) * si[k] + x * ge[k] for k in si}


# --------------------------------------------------------------------------- public: one alloy
def alloy(key, x=0.0, y=0.0, T=300.0, nitride_offsets="70:30", pol_set="romanov", zb_offsets="vm2001"):
    """Unstrained parameters of one material.

    Returns a dict with crystal, lattice (a, c), eps, valleys [{name, E, m}], holes [{name, E, m}],
    elastic and polarization constants, default dopant ionization energies (meV) and the
    quantum-well masses (me_qw, mhh_z, mlh_z) for the Schrodinger solver.
    Energies are absolute (VM2001 scale), not yet strained.
    """
    if key not in CATALOG_KEYS:
        raise ValueError(f"Unknown material '{key}'")
    x, y = float(x or 0.0), float(y or 0.0)
    tol = 1e-9
    if not (-tol <= x <= 1 + tol and -tol <= y <= 1 + tol):
        raise ValueError(f"{key}: composition must lie between 0 and 1 (x = {x:g}, y = {y:g}).")
    if key in ("AlInGaN", "AlGaInAs") and x + y > 1 + tol:
        raise ValueError(f"{key}: x + y must not exceed 1 (x = {x:g}, y = {y:g}).")
    x, y = min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)
    if T <= 0:
        raise ValueError("Temperature must be positive.")
    cr = crystal_of(key)
    out = {"key": key, "crystal": cr, "x": x, "y": y, "T": T}
    if cr == "zb":
        p = _zb_params(key, x, y, T, lin=(zb_offsets == "linear"))
        ev = p["VBO"]
        out.update(a=p["a"], c=None, eps=p["eps"], C11=p["C11"], C12=p["C12"], ac=p["ac"], av=p["av"], b=p["b"])
        out["valleys"] = [dict(name="Γ", E=ev + p["EgG"], m=p["meG"]),
                          dict(name="X", E=ev + p["EgX"], m=p["mX"]),
                          dict(name="L", E=ev + p["EgL"], m=p["mL"])]
        out["holes"] = [dict(name="hh", E=ev, m=p["mhh"]), dict(name="lh", E=ev, m=p["mlh"])]
        out["valley_masses"] = dict(Xl=p["Xl"], Xt=p["Xt"], Ll=p["Ll"], Lt=p["Lt"])    # longitudinal / transverse
        out["me_qw"] = p["meG"]
        out["mhh_z"] = 1.0 / max(p["g1"] - 2 * p["g2"], 1e-3)
        out["mlh_z"] = 1.0 / (p["g1"] + 2 * p["g2"])
        is_inp_like = key in ("InP", "InGaAs", "InAlAs", "InGaAsP", "AlGaInAs", "InAs", "InAsP")
        out["Ed"] = 6.0
        out["Ea"] = 30.0 if not is_inp_like else 35.0
    elif cr == "wz":
        p = _wz_params(key, x, y, T, nitride_offsets, pol_set)
        ev = p["VBO"]
        out.update(a=p["a"], c=p["c"], eps=p["eps"],
                   C11=p["C11"], C12=p["C12"], C13=p["C13"], C33=p["C33"], C44=p["C44"],
                   Psp=p["Psp"], e31=p["e31"], e33=p["e33"], e15=p["e15"],
                   **{k: p[k] for k in ("a1", "a2", "D1", "D2", "D3", "D4", "D5", "D6", "dcr", "dso", "A1", "A2", "A3", "A4", "A5", "A6")})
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
    elif cr == "amorph":
        q = INSULATORS[key]
        ec = VACUUM_VM - q["chi"]
        out.update(a=None, c=None, eps=q["eps"])
        out["valleys"] = [dict(name="c", E=ec, m=0.5)]
        out["holes"] = [dict(name="h", E=ec - q["Eg"], m=1.0)]
        out["me_qw"] = 0.5
        out["mhh_z"] = 1.0
        out["mlh_z"] = 1.0
        out["Ed"] = 50.0
        out["Ea"] = 50.0
    else:
        p = _iv_params(key, x, T)
        out.update(a=p["a"], c=None, eps=p["eps"])
        ev = p["VBO"]
        out["valleys"] = [dict(name="X", E=ev + p["EgX"], m=p["mX"]), dict(name="L", E=ev + p["EgL"], m=p["mL"]),
                          dict(name="Γ", E=ev + p["EgG"], m=p["mG"])]
        if key == "Si":
            out["holes"] = [dict(name="h", E=ev, m=p["mh_dos"])]
        else:
            # hh and lh masses scaled so that their combined DOS mass equals the (interpolated) DOS mass:
            # identity for Ge, and SiGe joins Si continuously (Si's 1.15 includes warping and nonparabolicity)
            s_ = p["mh_dos"] / (p["mhh"] ** 1.5 + p["mlh"] ** 1.5) ** (2.0 / 3.0)
            out["holes"] = [dict(name="hh", E=ev, m=p["mhh"] * s_), dict(name="lh", E=ev, m=p["mlh"] * s_)]
        out.update({k: p[k] for k in ("C11", "C12", "av", "b", "d0", "acX", "XiuX", "acL", "acG", "mhh", "mlh", "mh_dos")})
        out["valley_masses"] = dict(Xl=p["Xl"], Xt=p["Xt"], Ll=p["Ll"], Lt=p["Lt"])
        out["me_qw"] = p["me_qw"]
        out["mhh_z"] = p["mhh_z"]
        out["mlh_z"] = p["mlh_z"]
        out["Ed"] = p["Ed"]
        out["Ea"] = p["Ea"]
    out["Ec"] = min(v["E"] for v in out["valleys"])
    out["Ev"] = max(h["E"] for h in out["holes"])
    out["Eg"] = out["Ec"] - out["Ev"]
    out["chi"] = VACUUM_VM - out["Ec"]
    return out


def catalog():
    return [dict(key=k, label=l, system=s, comp=c, ncomp=n, crystal=crystal_of(k)) for k, l, s, c, n in CATALOG]


# Gate metals: vacuum work functions (eV), typical values (H. B. Michaelson, J. Appl. Phys. 48, 4729 (1977);
# poly-Si gates from the Si band edges).
METALS = [
    ("n+ poly-Si", 4.05), ("Al", 4.08), ("Ti", 4.33), ("TiN", 4.6), ("Cr", 4.5), ("W", 4.55),
    ("Mo", 4.6), ("Cu", 4.65), ("Au", 5.1), ("Ni", 5.15), ("p+ poly-Si", 5.17), ("Pd", 5.12), ("Pt", 5.65),
]
