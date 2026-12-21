"""Drift-diffusion under bias (step 3a): Poisson + electron and hole continuity, steady state.

Unknowns per cell: electrostatic potential phi (V) and the electron and hole quasi-Fermi energies Fn, Fp (eV).
Band edges are E_i - phi_i as in poisson.py; at equilibrium Fn = Fp = EF = 0.

  carriers     n = sum_v Nc,v F1/2((Fn - Ec,v + phi)/kT),  p = sum_v Nv,v F1/2((Ev,v - phi - Fp)/kT)
               donors ionize against Fn, acceptors against Fp (same model as the equilibrium solver)
  currents     Jn = q mu_n n dFn/dx,  Jp = q mu_p p dFp/dx  (A/m^2, along +x, i.e. from the top surface down)
  continuity   dJn/dx = q R,  dJp/dx = -q R
  recombination R = n p (1 - exp(-(Fn - Fp)/kT)) [ 1/(tau_p (n + ni) + tau_n (p + ni)) + B + C (n + p) ]
               (equals the textbook SRH + radiative + Auger forms for Boltzmann carriers, and is exactly zero when
               Fn = Fp, so a zero-bias solution reproduces equilibrium with Fermi-Dirac statistics)

Face currents use the Scharfetter-Gummel scheme written with the effective potentials
psi_n = Fn - kT ln(n/N0) and psi_p = Fp + kT ln(p/N0), which hold band offsets, valleys and degeneracy:
  Jn,i+1/2 = q mu kT/d B(dpsi_n/kT) n_i (exp((Fn,i+1 - Fn,i)/kT) - 1)
  Jp,i+1/2 = q mu kT/d B(-dpsi_p/kT) p_i (1 - exp(-(Fp,i+1 - Fp,i)/kT))
with B(t) = t/(exp(t) - 1).

Thermionic emission (design bias.thermionic, default off for now): at a face between two layers whose band edges differ, the
face current is the net thermionic flux over the higher edge (the "barrier" cell h), per valley v:
  Jn = q sum_v v_v Nc,v [F1/2((phi_h + Fn,b - Ec,v,h)/kT) - F1/2((phi_h + Fn,a - Ec,v,h)/kT)],  v_v = sqrt(kT/2 pi m_v)
i.e. the electrons on each side that could sit at the barrier edge, moving at the thermal velocity (q v Nc = A* T^2,
the Richardson constant). It is zero when Fn is continuous, so equilibrium is unchanged; holes likewise over the lower
valence-band edge. Off, abrupt heterojunctions are a steep drift-diffusion step over one cell spacing.

Contacts: the applied voltage V is on the top contact, the bottom contact is ground. Ohmic: Fn = Fp = -qV and the
potential that makes the contact cell neutral; Schottky: Fn = Fp = -qV at the metal (infinite surface recombination)
and Ec - (-qV) = barrier. A free top surface carries no current.

The coupled system is solved by Newton's method with a block-tridiagonal (3x3) Jacobian; voltage steps are
subdivided when Newton fails.
"""
import numpy as np

from .constants import Q, KB_EV, EPS0
from .fermi import fd_half, fd_half_deriv
from . import poisson as P
from .materials import INSULATORS

# --------------------------------------------------------------------------- transport parameters
# Low-field mobilities (cm^2/Vs, lightly doped, 300 K), SRH lifetimes (s), radiative B (cm^3/s), Auger C (cm^6/s).
# Typical literature values (Sze & Ng; Levinshtein et al.; Piprek, Nitride Semiconductor Devices) chosen as defaults;
# every value can be overridden per layer (mu_n, mu_p, tau_n, tau_p, B, C in the layer).
BINARY = {
    "GaAs": dict(mu_n=8000, mu_p=400, tau=1e-8, B=2e-10, C=1e-30),
    "AlAs": dict(mu_n=200, mu_p=100, tau=1e-8, B=1e-10, C=1e-30),
    "InAs": dict(mu_n=30000, mu_p=450, tau=1e-8, B=1e-10, C=1e-28),
    "InP": dict(mu_n=4600, mu_p=150, tau=1e-8, B=1.2e-10, C=1e-30),
    "GaP": dict(mu_n=250, mu_p=150, tau=1e-8, B=1e-13, C=1e-30),
    "AlP": dict(mu_n=80, mu_p=50, tau=1e-8, B=1e-13, C=1e-30),
    "GaSb": dict(mu_n=3000, mu_p=1000, tau=1e-8, B=1e-10, C=1e-28),
    "AlSb": dict(mu_n=200, mu_p=400, tau=1e-8, B=1e-10, C=1e-28),
    "InSb": dict(mu_n=77000, mu_p=850, tau=1e-8, B=1e-10, C=1e-26),
    "GaN": dict(mu_n=1000, mu_p=30, tau=1e-8, B=2e-11, C=1e-31),
    "AlN": dict(mu_n=300, mu_p=14, tau=1e-8, B=2e-11, C=1e-31),
    "InN": dict(mu_n=3000, mu_p=30, tau=1e-8, B=2e-11, C=1e-31),
    "Si": dict(mu_n=1400, mu_p=450, tau=1e-6, B=1.1e-14, C=3e-31),
    "Ge": dict(mu_n=3900, mu_p=1900, tau=1e-6, B=6.4e-14, C=1e-31),
}
GENERIC = dict(mu_n=1000, mu_p=100, tau=1e-8, B=1e-10, C=1e-30)
# alloy key -> binaries weighted by the composition fractions x, y (as in materials._binary_fractions)
ALLOYS = {
    "AlGaAs": lambda x, y: {"AlAs": x, "GaAs": 1 - x},
    "InGaAs": lambda x, y: {"InAs": x, "GaAs": 1 - x},
    "InAlAs": lambda x, y: {"InAs": x, "AlAs": 1 - x},
    "GaAsP": lambda x, y: {"GaP": x, "GaAs": 1 - x},
    "InGaP": lambda x, y: {"InP": x, "GaP": 1 - x},
    "AlGaN": lambda x, y: {"AlN": x, "GaN": 1 - x},
    "InGaN": lambda x, y: {"InN": x, "GaN": 1 - x},
    "InAlN": lambda x, y: {"InN": x, "AlN": 1 - x},
    "SiGe": lambda x, y: {"Ge": x, "Si": 1 - x},
    "InGaAsP": lambda x, y: {"InAs": x * y, "GaAs": (1 - x) * y, "InP": x * (1 - y), "GaP": (1 - x) * (1 - y)},
}


def layer_transport(layer):
    """Transport parameters of one layer: composition-weighted (mobilities harmonically, the rest linearly), then
    the layer's own overrides."""
    key = layer["material"]
    if key in BINARY:
        out = dict(BINARY[key])
    elif key in ALLOYS:
        w = ALLOYS[key](float(layer.get("x") or 0.0), float(layer.get("y") or 0.0))
        w = {k: v for k, v in w.items() if v > 0}
        out = {}
        for k in GENERIC:
            vals = [(BINARY[b][k], f) for b, f in w.items()]
            if k.startswith("mu"):
                out[k] = 1.0 / sum(f / v for v, f in vals)
            else:
                out[k] = float(np.exp(sum(f * np.log(v) for v, f in vals)))
    else:
        out = dict(GENERIC)
    for k in ("mu_n", "mu_p", "B", "C"):
        if layer.get(k) not in (None, ""):
            out[k] = float(layer[k])
    out["tau_n"] = float(layer.get("tau_n") or out["tau"])
    out["tau_p"] = float(layer.get("tau_p") or out["tau"])
    return out


def cell_params(st):
    """Per-cell transport arrays in SI units."""
    lay = st["layer"]
    tp = [layer_transport(L) for L in st["layers"]]
    pick = lambda k: np.array([tp[l][k] for l in lay], dtype=float)
    kT = KB_EV * st["T"]
    ec = st["Ec"].min(axis=0); ev = st["Ev"].max(axis=0)
    nce = np.sum(st["Nc"] * np.exp(-(st["Ec"] - ec) / kT), axis=0)
    nve = np.sum(st["Nv"] * np.exp(-(ev - st["Ev"]) / kT), axis=0)
    with np.errstate(under="ignore"):
        ni = np.sqrt(nce * nve) * np.exp(-(ec - ev) / (2 * kT))
    return dict(mu_n=pick("mu_n") * 1e-4, mu_p=pick("mu_p") * 1e-4, tau_n=pick("tau_n"), tau_p=pick("tau_p"),
                B=pick("B") * 1e-6, C=pick("C") * 1e-12, ni=ni, params=tp)


# --------------------------------------------------------------------------- carriers
def _carriers(st, u, w, deriv=True):
    """n(u), p(w), Nd+(u), Na-(w) and their derivatives, with u = phi + Fn and w = phi + Fp (EF = 0 in poisson.py)."""
    kT = KB_EV * st["T"]
    with np.errstate(invalid="ignore", over="ignore", under="ignore"):
        en = (u[None, :] - st["Ec"]) / kT
        ep = (st["Ev"] - w[None, :]) / kT
        n = np.nan_to_num(np.sum(st["Nc"] * fd_half(en), axis=0))
        p = np.nan_to_num(np.sum(st["Nv"] * fd_half(ep), axis=0))
        if deriv:
            dn = np.nan_to_num(np.sum(st["Nc"] * fd_half_deriv(en), axis=0) / kT)
            dp = np.nan_to_num(-np.sum(st["Nv"] * fd_half_deriv(ep), axis=0) / kT)
        else:
            dn = dp = None
    ec = st["Ec"].min(axis=0); ev = st["Ev"].max(axis=0)
    a = P.G_D * P._exp((u - ec + st["Ed"]) / kT)
    b = P.G_A * P._exp((ev - w + st["Ea"]) / kT)
    ndp = st["Nd"] / (1 + a); nam = st["Na"] / (1 + b)
    with np.errstate(divide="ignore", over="ignore"):
        dndp = np.nan_to_num(-st["Nd"] / (a + 2.0 + 1.0 / a) / kT)
        dnam = np.nan_to_num(st["Na"] / (b + 2.0 + 1.0 / b) / kT)
    return n, p, ndp, nam, dn, dp, dndp, dnam


def _bern(t):
    """B(t) = t / (exp(t) - 1), stable for all t."""
    t = np.asarray(t, dtype=float)
    out = np.empty_like(t)
    small = np.abs(t) < 1e-6
    out[small] = 1.0 - 0.5 * t[small]
    big = ~small
    tb = t[big]
    with np.errstate(over="ignore"):
        out[big] = np.where(tb > 700, tb * np.exp(-np.minimum(tb, 700.0)), tb / np.expm1(np.minimum(tb, 700.0)))
    return out


def _bern_d(t):
    """dB/dt = B (1 - B - t) / t, with the series -1/2 + t/6 near 0."""
    t = np.asarray(t, dtype=float)
    b = _bern(t)
    small = np.abs(t) < 1e-4
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(small, -0.5 + t / 6.0, b * (1.0 - b - t) / np.where(small, 1.0, t))
    return out


def _jn_d(kT, d, mu, n0, n1, F0, F1):
    """Electron face current and its partial derivatives with respect to n0, n1, F0, F1."""
    tiny = 1e-300
    n0s = np.maximum(n0, tiny); n1s = np.maximum(n1, tiny)
    t = ((F1 - F0) - kT * (np.log(n1s) - np.log(n0s))) / kT
    K = Q * mu * kT / d
    b = _bern(t); bd = _bern_d(t)
    x = np.clip((F1 - F0) / kT, -700, 700)
    E = np.expm1(x)
    J = K * b * n0 * E
    j_n0 = K * E * (b + bd)
    j_n1 = -K * E * n0 * bd / n1s
    j_F0 = K * n0 * (-bd * E - b * (E + 1)) / kT
    j_F1 = K * n0 * (bd * E + b * (E + 1)) / kT
    return J, j_n0, j_n1, j_F0, j_F1


def _jp_d(kT, d, mu, p0, p1, F0, F1):
    """Hole face current and its partial derivatives with respect to p0, p1, F0, F1."""
    tiny = 1e-300
    p0s = np.maximum(p0, tiny); p1s = np.maximum(p1, tiny)
    t = -((F1 - F0) + kT * (np.log(p1s) - np.log(p0s))) / kT
    K = Q * mu * kT / d
    b = _bern(t); bd = _bern_d(t)
    x = np.clip(-(F1 - F0) / kT, -700, 700)
    G = np.expm1(x)
    J = -K * b * p0 * G
    j_p0 = -K * G * (b + bd)
    j_p1 = K * G * p0 * bd / p1s
    j_F0 = -K * p0 * (bd * G + b * (G + 1)) / kT
    j_F1 = K * p0 * (bd * G + b * (G + 1)) / kT
    return J, j_p0, j_p1, j_F0, j_F1


def _jn(kT, d, mu, n0, n1, F0, F1):
    """Electron current (A/m^2) across a face between nodes 0 and 1 (distance d, m)."""
    tiny = 1e-300
    psi0 = F0 - kT * np.log(np.maximum(n0, tiny)); psi1 = F1 - kT * np.log(np.maximum(n1, tiny))
    dF = np.clip((F1 - F0) / kT, -700, 700)
    return Q * mu * kT / d * _bern((psi1 - psi0) / kT) * n0 * np.expm1(dF)


def _jp(kT, d, mu, p0, p1, F0, F1):
    tiny = 1e-300
    psi0 = F0 + kT * np.log(np.maximum(p0, tiny)); psi1 = F1 + kT * np.log(np.maximum(p1, tiny))
    dF = np.clip((F1 - F0) / kT, -700, 700)
    return -Q * mu * kT / d * _bern(-(psi1 - psi0) / kT) * p0 * np.expm1(-dF)


def _recomb(cp, n, p, Fn, Fp, kT):
    """Net recombination rate (m^-3 s^-1) and its parts."""
    with np.errstate(over="ignore", under="ignore"):
        fac = -np.expm1(-np.clip((Fn - Fp) / kT, -700, 700))
        np_ = n * p
        srh = np_ * fac / (cp["tau_p"] * (n + cp["ni"]) + cp["tau_n"] * (p + cp["ni"]))
        rad = cp["B"] * np_ * fac
        aug = cp["C"] * (n + p) * np_ * fac
    return srh + rad + aug, srh, rad, aug


def _recomb_d(cp, n, p, Fn, Fp, kT):
    """R and dR/dn, dR/dp, dR/dFn, dR/dFp (Fn, Fp at fixed n, p)."""
    x = np.clip((Fn - Fp) / kT, -700, 700)
    with np.errstate(over="ignore", under="ignore"):
        ex = np.exp(-x)
        fac = -np.expm1(-x)
        D = cp["tau_p"] * (n + cp["ni"]) + cp["tau_n"] * (p + cp["ni"])
        S = 1.0 / D + cp["B"] + cp["C"] * (n + p)
        np_ = n * p
        R = np_ * fac * S
        r_n = p * fac * S + np_ * fac * (-cp["tau_p"] / D ** 2 + cp["C"])
        r_p = n * fac * S + np_ * fac * (-cp["tau_n"] / D ** 2 + cp["C"])
        r_F = np_ * S * ex / kT
    return R, r_n, r_p, r_F, -r_F


LM_SHIFT = 1e-10         # relative diagonal shift on the scaled continuity rows (see Device.newton)
J_CONS = 1e-2           # A/m^2 (1e-6 A/cm^2): tolerated difference of the contact currents
J_CELL = 1e-6           # A/m^2 (1e-10 A/cm^2): tolerated current imbalance per cell for a nearly absent carrier

# --------------------------------------------------------------------------- block tridiagonal solve
def _block_cr(A, B, C, d):
    """Block cyclic reduction (vectorized over the blocks of each level): same system as _block_thomas."""
    N = B.shape[0]
    if N == 1:
        return np.linalg.solve(B[0], d[0])[None, :]
    if N == 2:
        M = np.zeros((6, 6)); M[:3, :3] = B[0]; M[:3, 3:] = C[0]; M[3:, :3] = A[1]; M[3:, 3:] = B[1]
        return np.linalg.solve(M, d.reshape(6)).reshape(2, 3)
    ev = np.arange(0, N, 2); od = np.arange(1, N, 2)
    # B_odd^-1 [A_odd C_odd d_odd]
    rhs = np.concatenate((A[od], C[od], d[od][:, :, None]), axis=2)
    S = np.linalg.solve(B[od], rhs)
    SA, SC, Sd = S[:, :, :3], S[:, :, 3:6], S[:, :, 6]
    A2 = np.zeros((len(ev), 3, 3)); B2 = B[ev].copy(); C2 = np.zeros((len(ev), 3, 3)); d2 = d[ev].copy()
    # left neighbour of even i is odd i-1 (index k-1 in od for ev[k], k >= 1)
    k = np.arange(1, len(ev)); o = k - 1
    Ai = A[ev[k]]
    A2[k] = -Ai @ SA[o]
    B2[k] -= Ai @ SC[o]
    d2[k] -= np.einsum("kij,kj->ki", Ai, Sd[o])
    # right neighbour of even i is odd i+1 (index k in od), when it exists
    k = np.arange(len(ev)); k = k[ev[k] + 1 < N]; o = k
    Ci = C[ev[k]]
    C2[k] = -Ci @ SC[o]
    B2[k] -= Ci @ SA[o]
    d2[k] -= np.einsum("kij,kj->ki", Ci, Sd[o])
    xe = _block_cr(A2, B2, C2, d2)
    x = np.empty_like(d)
    x[ev] = xe
    xl = xe[: len(od)]                                   # x[i-1] for odd i
    xr = np.zeros((len(od), 3)); has = od + 1 < N
    xr[has] = xe[(od[has] + 1) // 2]
    x[od] = Sd - np.einsum("kij,kj->ki", SA, xl) - np.einsum("kij,kj->ki", SC, xr)
    return x


def _block_thomas(A, B, C, d):
    """Solve a block-tridiagonal system with 3x3 blocks: A[i] couples cell i to i-1, B[i] diagonal, C[i] to i+1."""
    n = B.shape[0]
    Cp = np.empty_like(C); dp = np.empty_like(d)
    M = B[0]
    Cp[0] = np.linalg.solve(M, C[0]); dp[0] = np.linalg.solve(M, d[0])
    for i in range(1, n):
        M = B[i] - A[i] @ Cp[i - 1]
        rhs = np.column_stack((C[i], d[i] - A[i] @ dp[i - 1]))
        sol = np.linalg.solve(M, rhs)
        Cp[i] = sol[:, :3]; dp[i] = sol[:, 3]
    x = np.empty_like(d)
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - Cp[i] @ x[i + 1]
    return x


# --------------------------------------------------------------------------- the coupled system
class Device:
    def __init__(self, st):
        self.st = st
        T = st["T"]; self.kT = KB_EV * T
        d = st["design"]
        for side in ("top_contact", "bottom_contact"):
            if d[side].get("type") == "gate":
                raise ValueError("Bias with a gate (MOS) contact is not supported yet: use ohmic or Schottky contacts.")
        if any(L["material"] in INSULATORS for L in st["layers"]):
            raise ValueError("Bias with insulator layers is not supported yet.")
        if d["bottom_contact"].get("type", "ohmic") == "free" or d["top_contact"].get("type") == "free":
            raise ValueError("Bias needs a contact at both ends of the stack (ohmic or Schottky).")
        self.x = st["x"] * 1e-9; self.h = st["h"] * 1e-9
        self.dface = self.x[1:] - self.x[:-1]
        eps = st["eps"] * EPS0
        epsf = self.dface / (0.5 * self.h[:-1] / eps[:-1] + 0.5 * self.h[1:] / eps[1:])
        self.gf = epsf / self.dface
        self.gT = eps[0] / (0.5 * self.h[0]); self.gB = eps[-1] / (0.5 * self.h[-1])
        self.phiT0, self.phiB0 = P.boundary_values(st)
        sig_int, sig_top, sig_bot = P.sheet_charges(st, self.phiT0, self.phiB0)
        n = len(self.x)
        self.sig = np.zeros(n)
        self.sig[:-1] += 0.5 * sig_int; self.sig[1:] += 0.5 * sig_int
        self.sig[0] += sig_top; self.sig[-1] += sig_bot
        self.cp = cell_params(st)
        mu = self.cp
        # face mobilities: harmonic mean over the two half cells
        self.mun_f = self.dface / (0.5 * self.h[:-1] / mu["mu_n"][:-1] + 0.5 * self.h[1:] / mu["mu_n"][1:])
        self.mup_f = self.dface / (0.5 * self.h[:-1] / mu["mu_p"][:-1] + 0.5 * self.h[1:] / mu["mu_p"][1:])
        self.V = 0.0
        # The quasi-Fermi level of the carrier that is the majority at the top contact is stored relative to the top
        # contact (F + V): near that contact it is then close to zero, where floating point resolves it finely. Stored
        # as F itself it would sit near -V, and its round-off (~1e-16 V) times the large conductance of a doped
        # layer would be a current error far above the device current at low bias.
        top_p = st["Na"][0] > st["Nd"][0]
        self.shift = np.array([0.0, 0.0 if top_p else 1.0, 1.0 if top_p else 0.0])
        self._setup_te()

    def _setup_te(self):
        """Faces where thermionic emission replaces the drift-diffusion flux, and the barrier-side constants."""
        st = self.st
        self.te_n = self.te_p = None
        if not (st["design"].get("bias") or {}).get("thermionic", False):
            return
        lay = st["layer"]
        f = np.nonzero(lay[:-1] != lay[1:])[0]
        kTJ = self.kT * Q
        ecm = st["Ec"].min(axis=0); evm = st["Ev"].max(axis=0)
        de = ecm[f + 1] - ecm[f]; dv = evm[f + 1] - evm[f]

        def pack(sel, hi, N):
            ff, hh = f[sel], hi[sel]
            m = (N[:, hh] / 2.0) ** (2.0 / 3.0) * 6.62607015e-34 ** 2 / (2 * np.pi * kTJ)    # valley DOS mass (kg)
            v = np.sqrt(kTJ / (2 * np.pi * m))
            return dict(f=ff, h=hh, vN=v * N[:, hh])

        sel = np.abs(de) > 1e-3
        if sel.any():
            self.te_n = pack(sel, np.where(de > 0, f + 1, f), st["Nc"]); self.te_n["E"] = st["Ec"][:, self.te_n["h"]]
        sel = np.abs(dv) > 1e-3
        if sel.any():
            self.te_p = pack(sel, np.where(dv < 0, f + 1, f), st["Nv"]); self.te_p["E"] = st["Ev"][:, self.te_p["h"]]

    def _te(self, phi, Fn, Fp, Ns, Ps, deriv=False):
        """Thermionic face currents (A/m^2) and derivatives: electrons w.r.t. (Fn_a, Fn_b, phi_h), holes (Fp_a, Fp_b, phi_h).
        F(x1) - F(x0) is evaluated as F(x0) expm1(dx + eta(x1) - eta(x0)), eta = ln F - x, with dx from the stored
        quasi-Fermi levels, so that a net current far below the one-way fluxes is not lost to round-off."""
        kT, out = self.kT, {}
        for key, F, Fs, sgn in (("n", Fn, Ns, 1.0), ("p", Fp, Ps, -1.0)):
            t = self.te_n if key == "n" else self.te_p
            if t is None:
                out[key] = None; continue
            f, h = t["f"], t["h"]
            with np.errstate(invalid="ignore", over="ignore", under="ignore", divide="ignore"):
                x0 = sgn * (phi[h] + F[f] - t["E"]) / kT
                dx = sgn * (Fs[f + 1] - Fs[f]) / kT
                x1 = x0 + dx
                f0, f1 = fd_half(x0), fd_half(x1)
                eta = np.log(np.maximum(f1, 1e-300)) - x1 - (np.log(np.maximum(f0, 1e-300)) - x0)
                J = sgn * Q * np.sum(t["vN"] * f0 * np.expm1(np.clip(dx + eta, -700, 700)), axis=0)
                if deriv:
                    g0 = Q * np.sum(t["vN"] * fd_half_deriv(x0), axis=0) / kT
                    g1 = Q * np.sum(t["vN"] * fd_half_deriv(x1), axis=0) / kT
                    out[key] = (J, -g0, g1, g1 - g0)
                else:
                    out[key] = J
        return out

    def unpack(self, z, V):
        """(phi, Fn, Fp) from the stored state."""
        return z[:, 0], z[:, 1] - self.shift[1] * V, z[:, 2] - self.shift[2] * V

    def contacts(self, V):
        """(phi, F) at the top and bottom contact faces for top-contact voltage V."""
        return (self.phiT0 + V, -V), (self.phiB0, 0.0)

    def _sub(self, idx):
        st = self.st
        return {k: (v[..., idx] if isinstance(v, np.ndarray) and v.shape[-1:] == st["x"].shape else v) for k, v in st.items()}

    def residual(self, z, V, parts=False):
        """Residuals (Poisson, electron, hole) per cell for the state z = [phi, Fn, Fp] (N x 3)."""
        st, kT = self.st, self.kT
        phi, Fn, Fp = self.unpack(z, V)
        n, p, ndp, nam, *_ = _carriers(st, phi + Fn, phi + Fp, deriv=False)
        (phT, FT), (phB, FB) = self.contacts(V)
        rho = Q * (p - n + ndp - nam)
        Rp = self.h * rho + self.sig
        fl = self.gf * (phi[1:] - phi[:-1])
        Rp[:-1] += fl; Rp[1:] -= fl
        Rp[0] -= self.gT * (phi[0] - phT); Rp[-1] -= self.gB * (phi[-1] - phB)
        # face currents (interior)
        # face currents depend on quasi-Fermi levels only through differences: use the stored values (see shift)
        Ns, Ps = z[:, 1], z[:, 2]
        FTn, FTp, FBn, FBp = FT + self.shift[1] * V, FT + self.shift[2] * V, FB + self.shift[1] * V, FB + self.shift[2] * V
        Jn = _jn(kT, self.dface, self.mun_f, n[:-1], n[1:], Ns[:-1], Ns[1:])
        Jp = _jp(kT, self.dface, self.mup_f, p[:-1], p[1:], Ps[:-1], Ps[1:])
        te = self._te(phi, Fn, Fp, Ns, Ps)
        if te["n"] is not None:
            Jn[self.te_n["f"]] = te["n"]
        if te["p"] is not None:
            Jp[self.te_p["f"]] = te["p"]
        # contact faces: a node at the face with the contact's potential and Fermi level, material of the edge cell
        first, last = np.array([0]), np.array([len(phi) - 1])
        cT, cB = self._contact_carriers(V)
        dT, dB = 0.5 * self.h[0], 0.5 * self.h[-1]
        JnT = _jn(kT, dT, self.cp["mu_n"][0], cT[0], n[:1], np.array([FTn]), Ns[:1])[0]
        JpT = _jp(kT, dT, self.cp["mu_p"][0], cT[1], p[:1], np.array([FTp]), Ps[:1])[0]
        JnB = _jn(kT, dB, self.cp["mu_n"][-1], n[-1:], cB[0], Ns[-1:], np.array([FBn]))[0]
        JpB = _jp(kT, dB, self.cp["mu_p"][-1], p[-1:], cB[1], Ps[-1:], np.array([FBp]))[0]
        R, srh, rad, aug = _recomb(self.cp, n, p, Fn, Fp, kT)
        Jn_all = np.concatenate(([JnT], Jn, [JnB]))      # faces 0..N
        Jp_all = np.concatenate(([JpT], Jp, [JpB]))
        Rn = Jn_all[1:] - Jn_all[:-1] - Q * self.h * R
        Rh = Jp_all[1:] - Jp_all[:-1] + Q * self.h * R
        res = np.column_stack((Rp, Rn, Rh))
        if parts:
            return res, dict(n=n, p=p, Ndp=ndp, Nam=nam, Jn=Jn_all, Jp=Jp_all, R=R, srh=srh, rad=rad, aug=aug)
        return res

    def _contact_carriers(self, V):
        key = round(V, 12)
        if getattr(self, "_cc_key", None) != key:
            (phT, FT), (phB, FB) = self.contacts(V)
            first, last = np.array([0]), np.array([len(self.x) - 1])
            self._cc = (_carriers(self._sub(first), np.array([phT + FT]), np.array([phT + FT]), deriv=False),
                        _carriers(self._sub(last), np.array([phB + FB]), np.array([phB + FB]), deriv=False))
            self._cc_key = key
        return self._cc

    def jacobian(self, z, V):
        """Analytic block-tridiagonal Jacobian: A[i] = d res_i / d z_(i-1), B[i] = d res_i / d z_i, C[i] = d res_i / d z_(i+1)."""
        st, kT = self.st, self.kT
        N = z.shape[0]
        phi, Fn, Fp = self.unpack(z, V)
        n, p, ndp, nam, dn, dp, dndp, dnam = _carriers(st, phi + Fn, phi + Fp)
        (phT, FT), (phB, FB) = self.contacts(V)
        A = np.zeros((N, 3, 3)); B = np.zeros((N, 3, 3)); C = np.zeros((N, 3, 3))
        h = self.h
        # Poisson
        B[:, 0, 0] = Q * h * (dp - dn + dndp - dnam)
        B[:, 0, 1] = Q * h * (-dn + dndp)
        B[:, 0, 2] = Q * h * (dp - dnam)
        B[:-1, 0, 0] -= self.gf; B[1:, 0, 0] -= self.gf
        B[0, 0, 0] -= self.gT; B[-1, 0, 0] -= self.gB
        C[:-1, 0, 0] = self.gf; A[1:, 0, 0] = self.gf
        # interior faces
        Ns, Ps = z[:, 1], z[:, 2]
        FTn, FTp, FBn, FBp = FT + self.shift[1] * V, FT + self.shift[2] * V, FB + self.shift[1] * V, FB + self.shift[2] * V
        J, jn0, jn1, jF0, jF1 = _jn_d(kT, self.dface, self.mun_f, n[:-1], n[1:], Ns[:-1], Ns[1:])
        a_phi, a_F = jn0 * dn[:-1], jF0 + jn0 * dn[:-1]          # w.r.t. cell a = i (left)
        b_phi, b_F = jn1 * dn[1:], jF1 + jn1 * dn[1:]            # w.r.t. cell b = i+1 (right)
        te = self._te(phi, Fn, Fp, Ns, Ps, deriv=True)
        if te["n"] is not None:
            f = self.te_n["f"]; a_phi[f] = a_F[f] = b_phi[f] = b_F[f] = 0.0
        # row i (left cell): + J ; row i+1 (right cell): - J
        B[:-1, 1, 0] += a_phi; B[:-1, 1, 1] += a_F; C[:-1, 1, 0] += b_phi; C[:-1, 1, 1] += b_F
        A[1:, 1, 0] -= a_phi; A[1:, 1, 1] -= a_F; B[1:, 1, 0] -= b_phi; B[1:, 1, 1] -= b_F
        J, jp0, jp1, jF0, jF1 = _jp_d(kT, self.dface, self.mup_f, p[:-1], p[1:], Ps[:-1], Ps[1:])
        a_phi, a_F = jp0 * dp[:-1], jF0 + jp0 * dp[:-1]
        b_phi, b_F = jp1 * dp[1:], jF1 + jp1 * dp[1:]
        if te["p"] is not None:
            f = self.te_p["f"]; a_phi[f] = a_F[f] = b_phi[f] = b_F[f] = 0.0
        B[:-1, 2, 0] += a_phi; B[:-1, 2, 2] += a_F; C[:-1, 2, 0] += b_phi; C[:-1, 2, 2] += b_F
        A[1:, 2, 0] -= a_phi; A[1:, 2, 2] -= a_F; B[1:, 2, 0] -= b_phi; B[1:, 2, 2] -= b_F
        # thermionic faces: J(F_a, F_b, phi_h) enters row a with + and row b with -
        for k, t in ((1, self.te_n), (2, self.te_p)):
            if t is None:
                continue
            _, dFa, dFb, dph = te["n" if k == 1 else "p"]
            f, hcell = t["f"], t["h"]
            a, b = f, f + 1
            np.add.at(B, (a, k, k), dFa); np.add.at(C, (a, k, k), dFb)
            np.add.at(A, (b, k, k), -dFa); np.add.at(B, (b, k, k), -dFb)
            left = hcell == a
            np.add.at(B, (a[left], k, 0), dph[left]); np.add.at(A, (b[left], k, 0), -dph[left])
            np.add.at(C, (a[~left], k, 0), dph[~left]); np.add.at(B, (b[~left], k, 0), -dph[~left])
        # contact faces (the contact node is fixed)
        cT, cB = self._contact_carriers(V)
        dT, dB = 0.5 * h[0], 0.5 * h[-1]
        _, _, j1, _, jF1 = _jn_d(kT, dT, self.cp["mu_n"][0], cT[0], n[:1], np.array([FTn]), Ns[:1])
        B[0, 1, 0] -= j1[0] * dn[0]; B[0, 1, 1] -= jF1[0] + j1[0] * dn[0]
        _, _, j1, _, jF1 = _jp_d(kT, dT, self.cp["mu_p"][0], cT[1], p[:1], np.array([FTp]), Ps[:1])
        B[0, 2, 0] -= j1[0] * dp[0]; B[0, 2, 2] -= jF1[0] + j1[0] * dp[0]
        _, j0, _, jF0, _ = _jn_d(kT, dB, self.cp["mu_n"][-1], n[-1:], cB[0], Ns[-1:], np.array([FBn]))
        B[-1, 1, 0] += j0[0] * dn[-1]; B[-1, 1, 1] += jF0[0] + j0[0] * dn[-1]
        _, j0, _, jF0, _ = _jp_d(kT, dB, self.cp["mu_p"][-1], p[-1:], cB[1], Ps[-1:], np.array([FBp]))
        B[-1, 2, 0] += j0[0] * dp[-1]; B[-1, 2, 2] += jF0[0] + j0[0] * dp[-1]
        # recombination: electron row -q h R, hole row +q h R
        R, r_n, r_p, r_Fn, r_Fp = _recomb_d(self.cp, n, p, Fn, Fp, kT)
        R_phi = r_n * dn + r_p * dp
        R_Fn = r_n * dn + r_Fn
        R_Fp = r_p * dp + r_Fp
        qh = Q * h
        B[:, 1, 0] -= qh * R_phi; B[:, 1, 1] -= qh * R_Fn; B[:, 1, 2] -= qh * R_Fp
        B[:, 2, 0] += qh * R_phi; B[:, 2, 1] += qh * R_Fn; B[:, 2, 2] += qh * R_Fp
        return A, B, C

    def jacobian_fd(self, z, V):
        """Block-tridiagonal Jacobian by central differences on the local variables (all cells at once)."""
        N = z.shape[0]
        A = np.zeros((N, 3, 3)); B = np.zeros((N, 3, 3)); C = np.zeros((N, 3, 3))
        dl = 1e-7
        # perturb variable k of every third cell (cells i = s mod 3) together: each residual row then sees only one
        # perturbed neighbour (its own cell or the one on either side)
        for k in range(3):
            for s in range(3):
                idx = np.arange(s, N, 3)
                zp = z.copy(); zm = z.copy()
                zp[idx, k] += dl; zm[idx, k] -= dl
                dR = (self.residual(zp, V) - self.residual(zm, V)) / (2 * dl)
                B[idx, :, k] = dR[idx]
                lo = idx[idx >= 1]
                C[lo - 1, :, k] = dR[lo - 1]          # row i-1 depends on cell i through C[i-1]
                hi = idx[idx <= N - 2]
                A[hi + 1, :, k] = dR[hi + 1]
        return A, B, C

    def newton(self, z, V, tol=1e-9, max_iter=60):
        kT = self.kT
        for it in range(1, max_iter + 1):
            R, parts = self.residual(z, V, parts=True)
            A, B, C = self.jacobian(z, V)
            # row scaling
            s = np.maximum(np.max(np.abs(B), axis=2), 1e-300)
            # Converged when the Newton update is tiny (below), or when Poisson is satisfied to 1 nV (residual / largest
            # diagonal derivative), every continuity equation balances to 1e-6 of the largest current plus J_CELL, and
            # the two contact currents agree to 1e-3 plus J_CONS. The second test is needed at low bias, where a
            # majority-carrier flux exceeds the net current by many orders of magnitude, the round-off of the
            # quasi-Fermi levels leaves a residual floor, and Newton keeps moving the quasi-Fermi levels of carriers
            # that are absent, which changes nothing physical.
            if it > 1 and np.all(np.abs(R[:, 0]) < 1e-9 * s[:, 0]):
                Jt = max(abs(terminal_current(parts, self.h)), float(np.max(np.abs(parts["Jn"] + parts["Jp"]))))
                Jtop = parts["Jn"][0] + parts["Jp"][0]; Jbot = parts["Jn"][-1] + parts["Jp"][-1]
                if np.all(np.abs(R[:, 1:]) < 1e-6 * Jt + J_CELL) and abs(Jtop - Jbot) < 1e-3 * Jt + J_CONS:
                    return z, True, it
            A = A / s[:, :, None]; B = B / s[:, :, None]; C = C / s[:, :, None]
            # Levenberg-Marquardt term on the continuity rows: the quasi-Fermi level of a carrier that is absent
            # from a region is almost undetermined (the Jacobian is then singular to round-off); a small diagonal
            # shift keeps those steps bounded without changing the converged solution (the residual is unchanged)
            B[:, 1, 1] += np.sign(B[:, 1, 1]) * LM_SHIFT * np.abs(B[:, 1, 1]).max()
            B[:, 2, 2] += np.sign(B[:, 2, 2]) * LM_SHIFT * np.abs(B[:, 2, 2]).max()
            dz = _block_cr(A, B, C, -R / s)
            if not np.all(np.isfinite(dz)):
                return z, False, it
            big = np.max(np.abs(dz))
            lim = 5 * kT
            if big > lim:
                # Poisson part scaled as a whole (keeps the electrostatics consistent); quasi-Fermi levels clipped per
                # cell, so that a wild step in a cell with no carriers of that type does not stall all the others
                bp = np.max(np.abs(dz[:, 0]))
                if bp > lim:
                    dz[:, 0] *= lim / bp
                dz[:, 1:] = np.clip(dz[:, 1:], -lim, lim)
            z = z + dz
            if big < tol:
                return z, True, it
        return z, False, max_iter

    def initial(self, phi_eq):
        z = np.zeros((len(phi_eq), 3)); z[:, 0] = phi_eq
        return z

    def outputs(self, z, V):
        st = self.st
        res, d = self.residual(z, V, parts=True)
        J = d["Jn"] + d["Jp"]
        ec = st["Ec"].min(axis=0) - z[:, 0]; ev = st["Ev"].max(axis=0) - z[:, 0]
        h = self.h
        Jt = terminal_current(d, h)
        return dict(V=V, J=Jt, J_top=float(J[0]), J_bot=float(J[-1]), Jn=d["Jn"], Jp=d["Jp"],
                    n=d["n"], p=d["p"], Ec=ec, Ev=ev, Fn=z[:, 1] - self.shift[1] * V, Fp=z[:, 2] - self.shift[2] * V, phi=z[:, 0], R=d["R"],
                    R_srh=float(np.sum(d["srh"] * h)), R_rad=float(np.sum(d["rad"] * h)), R_aug=float(np.sum(d["aug"] * h)),
                    resid=float(np.max(np.abs(res[:, 1:]))))


def terminal_current(d, h):
    """Device current (A/m^2, along +x). Exact identity from the continuity equations: J = Jn(top) + Jp(bottom) + q int R
    = Jp(top) + Jn(bottom) - q int R. The form whose contact currents are carried by minority carriers is used, because
    a majority-carrier current at a contact is the small difference of large drift and diffusion terms. When both
    contacts have the same majority carrier (unipolar devices) that carrier's current is the device current."""
    n, p, Jn, Jp = d["n"], d["p"], d["Jn"], d["Jp"]
    IR = Q * float(np.sum(d["R"] * h))
    ptop, pbot = p[0] > n[0], p[-1] > n[-1]
    if ptop and not pbot:
        return float(Jn[0] + Jp[-1] + IR)
    if pbot and not ptop:
        return float(Jp[0] + Jn[-1] - IR)
    J = Jn + Jp
    return float(0.5 * (J[0] + J[-1]))


def sweep(st, phi_eq, voltages, max_step=0.05):
    """Solve at each voltage in order, ramping from 0 V in steps no larger than max_step (halved on failure).

    Returns a list of outputs dicts (one per requested voltage) and the device."""
    dev = Device(st)
    z = dev.initial(phi_eq)
    z, ok, _ = dev.newton(z, 0.0)
    V = 0.0
    out = []
    for Vt in voltages:
        step = max_step
        while abs(Vt - V) > 1e-12:
            Vn = V + np.clip(Vt - V, -step, step)
            zn = z.copy()
            zn[:, 1] += 0.0
            znew, ok, _ = dev.newton(zn, Vn)
            if ok:
                z, V = znew, Vn
                step = min(max_step, step * 1.5)
            else:
                step *= 0.5
                if step < 1e-4:
                    raise RuntimeError(f"drift-diffusion did not converge at {Vn:.4f} V")
        out.append(dev.outputs(z, V))
    return out, dev
