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

Thermionic emission (design bias.thermionic, default off): at a face between two layers whose band edges differ, the
face current is the net thermionic flux over the higher edge (the "barrier" cell h), per valley v:
  Jn = q sum_v v_v Nc,v [F1/2((phi_h + Fn,b - Ec,v,h)/kT) - F1/2((phi_h + Fn,a - Ec,v,h)/kT)],  v_v = sqrt(kT/2 pi m_v)
i.e. the electrons on each side that could sit at the barrier edge, moving at the thermal velocity (q v Nc = A* T^2,
the Richardson constant). It is zero when Fn is continuous, so equilibrium is unchanged; holes likewise over the lower
valence-band edge. Off, abrupt heterojunctions are a steep drift-diffusion step over one cell spacing, which for a
barrier thinner than the mean free path lets far more current over it than the thermionic limit.

Contacts: the applied voltage V is on the top contact, the bottom contact is ground. Ohmic: Fn = Fp = -qV and the
potential that makes the contact cell neutral; Schottky: Fn = Fp = -qV at the metal (infinite surface recombination)
and Ec - (-qV) = barrier. A free top surface carries no current.

The coupled system is solved by Newton's method with a block-tridiagonal (3x3) Jacobian; voltage steps are
subdivided when Newton fails.
"""
import numpy as np

from .constants import Q, KB_EV, EPS0, HBAR, H, M0
from .fermi import fd_half, fd_half_deriv
from . import poisson as P
from .materials import INSULATORS

# --------------------------------------------------------------------------- transport parameters
# Low-field mobilities (cm^2/Vs, lightly doped, 300 K), SRH lifetimes (s), radiative B (cm^3/s), Auger C (cm^6/s).
# Nitride SRH lifetime 100 ns (blue InGaN LEDs; Y.-R. Wu group, e.g. Ho et al., Phys. Rev. Applied 17, 014033 (2022)).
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
    "GaN": dict(mu_n=1000, mu_p=30, tau=1e-7, B=2e-11, C=1e-31),
    "AlN": dict(mu_n=300, mu_p=14, tau=1e-7, B=2e-11, C=1e-31),
    "InN": dict(mu_n=3000, mu_p=30, tau=1e-7, B=2e-11, C=1e-31),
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


RESELECT_MAX = 2         # fresh channel selections per solve after the first (Device._newton_ch)
TUN_RELAX = 0.5          # fraction of the change of each transmission taken per pass after the third (Device._freeze)
OUTER_STRICT = 6         # tunnelling-geometry passes before the looser test below may end a solve (Device._newton_ch)
TUN_TOL = 0.05           # ... then: largest cell imbalance with the new geometry, as a fraction of the device current
TUN_JREL = 1e-3          # ... and change of the device current between passes, relative
OUTER_MAX = 30           # tunnelling-geometry passes per solve (Device._newton_ch)
LM_LADDER = (0.0, 1e-12, 1e-10, 1e-8)   # Levenberg-Marquardt shifts tried in turn (Device.newton)
FROZEN_ITER = 25        # Newton iterations per pass with the frozen geometry (Device.newton)
LIVE_ITER = 60          # Newton iterations per pass of the path-following tunnelling solve (successes take < 50)
LM_FROZEN = (0.0,)      # damping tried with the frozen tunnelling geometry before the live one (Device.newton)
N_REL = 1e-20            # carriers below this fraction of their peak density count as absent (Device._newton)
J_CONS = 1e-2           # A/m^2 (1e-6 A/cm^2): tolerated difference of the two contact currents
J_CELL = 1e-6           # A/m^2 (1e-10 A/cm^2): tolerated current imbalance per cell (see Device.newton)

# --------------------------------------------------------------------------- tunnelling (WKB, Tsu-Esaki)
T_MAX_NM = 15.0          # barriers thicker than this are not tunnelled through
T_MIN = 1e-40            # transmissions below this are dropped
TFE_LEN = 30e-9         # m: barrier length searched for the thermionic-field-emission factor (longer: opaque)
ORDER_LAST = True       # Device.newton: the solver that worked at the previous voltage goes first
TFE_PREDICT = True      # full tunnelling with thermionic faces: start each solve from the interface model's solution
TFE_NE = 64             # energies in its integral
ABRUPT_KT = 2.0          # kT: band step across one face above which it counts as abrupt (see _tunnel)
BARRIER_MIN = 3.0        # kT: a tunnelling barrier must rise at least this far above the energy
J_TUN_MIN = 1e-6         # A/m^2: tunnelling channels with smaller one-way currents are dropped
J_TUN_REL = 1e-2         # ... and so are the weakest ones, up to this fraction of the device current in all (Device.newton)
# index arrays are np.intp: in the browser (Pyodide, 32-bit WebAssembly) np.repeat, reduceat and take refuse int64 indices
# with "Cannot cast array data from dtype('int64') to dtype('int32')"; int64 is kept only for the combined keys
NOPAIR = (np.zeros(0, dtype=np.intp), np.zeros(0, dtype=np.intp), np.zeros(0), np.zeros(0),
          (np.zeros(0, dtype=np.intp), np.zeros(0, dtype=np.intp), np.zeros(0)), np.zeros(0), np.zeros(0))
_I0, _F0 = np.zeros(0, dtype=np.intp), np.zeros(0)
NOGEO = (_I0, _I0, _I0, _I0, _F0, _F0, _F0, _F0, np.zeros(0, dtype=np.int64))


def _overlaps(key, ref, N):
    """For channel keys (energy index, end cells a, b), whether each one matches a channel of ref: the same energy and
    overlapping ends. A frozen channel stays the same channel when the bands move and its classical turning points
    shift by a cell."""
    out = np.zeros(len(key), dtype=bool)
    if not len(key) or not len(ref):
        return out
    k, a, b = key // (N * N), (key // N) % N, key % N
    kr, ar, br = ref // (N * N), (ref // N) % N, ref % N
    o = np.argsort(kr, kind="stable"); kr, ar, br = kr[o], ar[o], br[o]
    lo = np.searchsorted(kr, k, "left"); hi = np.searchsorted(kr, k, "right")
    for i in np.nonzero(hi > lo)[0]:
        out[i] = bool(np.any((ar[lo[i]:hi[i]] < b[i]) & (a[i] < br[lo[i]:hi[i]])))
    return out


def _tunnel(E, F, m, h, kT, sgn, chan=None, jdrop=0.0, abrupt=None, geo=None, frozen_phi=False):
    """Net tunnelling current through every thin barrier of one band.

    E: band edge per cell (eV; electrons: Ec, holes: Ev), F: quasi-Fermi level per cell (eV), m: tunnelling mass per
    cell (kg), h: cell sizes (m), sgn: +1 electrons, -1 holes. For each energy, a barrier is a run of cells where the
    carrier is classically forbidden (electrons: Ec > energy; holes: Ev < energy) with allowed cells a (left) and
    b (right) on both sides. Transmission T = exp(-2 sum kappa h), kappa = sqrt(2 m |E_band - energy|)/hbar
    (WKB), and the Tsu-Esaki current per unit energy is (q m_a / 2 pi^2 hbar^3) T [S(F_a) - S(F_b)], with the
    supply function S(F) = kT ln(1 + exp(+-(F - energy)/kT)) of the emitting cells.

    abrupt: optional bool per interior face, True at a heterointerface where this band steps by more than
    ABRUPT_KT kT. Where a barrier begins or ends at such a step, WKB (which assumes a slowly varying potential) is
    corrected by the matching factor of an abrupt step, 4/(r + 1/r) with r = (kappa/m_barrier)/(k/m_outside)
    (BenDaniel-Duke conditions): for a rectangular barrier the two factors give the thick-barrier limit of the exact
    transmission, 16 r^2/(1 + r^2)^2 exp(-2 kappa d). Smooth (graded or field-induced) turning points keep plain WKB.

    chan: if given, an array of channel keys (from an earlier call) to use instead of selecting channels by the
    BARRIER_MIN and J_TUN_MIN thresholds. Newton freezes the channel set during one solve so that the residual is a
    smooth function of the unknowns (a channel switching on or off between iterations makes it jump).

    Returns (Jface, gface, keys): the tunnelling current to add to each interior face (A/m^2, along +x), and a local
    conductance per face (A/m^2 per eV) for the Jacobian. The current through a barrier depends on the quasi-Fermi
    levels at its two ends, which are not neighbours, so the exact Jacobian is not block tridiagonal. Newton uses
    instead, for each barrier, its conductance dJ/d(F_b - F_a) spread over the faces between a and b as equal
    conductances in series (M faces, M times the barrier conductance each): with the quasi-Fermi level of the absent
    carrier inside the barrier then varying linearly, this reproduces the coupling of a and b (quasi-Newton; the
    residual uses the exact nonlocal current, so the converged solution does not depend on this choice).
    """
    N = len(E)
    Jf = np.zeros(N - 1); gf = np.zeros(N - 1)
    none = np.zeros(0, dtype=np.intp)
    if geo is not None:
        # a geometry frozen by Device._newton_ch: only the supply functions follow the quasi-Fermi levels
        if not len(geo[0]):
            return Jf, gf, none, NOPAIR, geo
        out = _tunnel_supply(geo, F, kT, sgn, N)
        return out[:4] + (geo,)
    lo, hi = float(np.min(E)), float(np.max(E))
    if hi - lo < 2 * kT:
        return Jf, gf, none, NOPAIR, NOGEO
    dE = kT / 4.0
    k0 = int(np.floor(lo / dE))
    en = (np.arange(k0, int(np.ceil(hi / dE))) + 0.5) * dE   # energies (eV) on a fixed absolute grid
    # forbidden cells for each energy
    forb = (E[None, :] > en[:, None]) if sgn > 0 else (E[None, :] < en[:, None])
    depth = np.abs(E[None, :] - en[:, None]) * forb          # eV
    kap = np.sqrt(2.0 * m[None, :] * depth * Q) / HBAR * h[None, :]   # kappa h per cell
    K = np.concatenate((np.zeros((len(en), 1)), np.cumsum(kap, axis=1)), axis=1)   # K[:, i] = sum over cells < i
    X = np.concatenate(([0.0], np.cumsum(h)))
    # runs of forbidden cells strictly inside the device (allowed cells on both sides)
    pad = np.zeros((len(en), 1), dtype=bool)
    d = np.diff(np.concatenate((pad, forb, pad), axis=1).astype(np.int8), axis=1)
    ri, s0 = np.nonzero(d == 1)        # run starts (cell index)
    _, e1 = np.nonzero(d == -1)        # run ends (one past the last cell)
    ok = (s0 > 0) & (e1 < N) & ((X[e1] - X[s0]) < T_MAX_NM * 1e-9)
    ri, s0, e1 = ri[ok], s0[ok], e1[ok]
    if not len(ri):
        return Jf, gf, none, NOPAIR, NOGEO
    key = ((ri + k0).astype(np.int64) * N + (s0 - 1)) * N + e1
    if chan is not None:
        ok = _overlaps(key, chan, N)
        ri, s0, e1, key = ri[ok], s0[ok], e1[ok], key[ok]
        if not len(ri):
            return Jf, gf, none, NOPAIR, NOGEO
    # only real barriers: the band inside the run must rise at least BARRIER_MIN kT above the band edge at the nearer
    # of its two ends (shallow ripples are crossed by drift-diffusion already, and counting them twice would only
    # stiffen the system). Energies close to the top of a real barrier still count.
    flat = depth.ravel()
    idx = np.empty(2 * len(ri), dtype=np.intp); idx[0::2] = ri * N + s0; idx[1::2] = ri * N + e1
    peak = np.maximum.reduceat(np.append(flat, 0.0), idx)[0::2]
    # band edge at the lower of the two ends (an asymmetric barrier, such as a polarization-tilted AlGaN layer between a
    # depleted and an accumulated side, counts by its full height; fading by the height above the higher end cut the
    # tunnelling through a 3 nm Al0.1GaN barrier to 0.45 of the exact current): at an abrupt interface the edge outside it; elsewhere the band crosses the
    # energy inside the end cell, so the edge at the turning point is the energy itself (taking the cell's own edge
    # would make the height jump whenever the turning point moves to the next cell)
    ea = E[s0 - 1]; eb = E[e1]
    if abrupt is not None:
        ea = np.where(abrupt[s0 - 1], ea, en[ri]); eb = np.where(abrupt[e1 - 1], eb, en[ri])
    else:
        ea = eb = en[ri]
    side = np.minimum(sgn * ea, sgn * eb) * sgn
    hgt = peak + sgn * (en[ri] - side)
    ok = hgt > BARRIER_MIN * kT
    ri, s0, e1, key, hgt = ri[ok], s0[ok], e1[ok], key[ok], hgt[ok]
    if not len(ri):
        return Jf, gf, none, NOPAIR, NOGEO
    Tr = np.exp(-2.0 * (K[ri, e1] - K[ri, s0]))
    # fade channels in smoothly between BARRIER_MIN and 2 BARRIER_MIN kT of barrier height, so that no channel switches
    # on or off with a jump in current as the bands move
    u = np.clip(hgt / (BARRIER_MIN * kT) - 1.0, 0.0, 1.0)
    Tr = Tr * u * u * (3.0 - 2.0 * u)
    wbl = [np.zeros(len(ri)), np.zeros(len(ri))]       # blend weights of the abrupt factor, left and right
    if abrupt is not None:
        x = en[ri]
        for side_, (o, i, oo) in enumerate( ((s0 - 1, s0, np.maximum(s0 - 2, 0)), (e1, e1 - 1, np.minimum(e1 + 1, N - 1)))):
            # (outside allowed cell, first forbidden cell, next cell outward) per side
            f = abrupt[np.minimum(o, i)]
            if f.any():
                kk = np.sqrt(2 * m[o] * np.abs(x - E[o]) * Q) / HBAR / m[o]
                kp = np.sqrt(2 * m[i] * np.abs(E[i] - x) * Q) / HBAR / m[i]
                with np.errstate(divide="ignore", invalid="ignore"):
                    fac = np.where(kk > 0, 4.0 * kk * kp / (kk * kk + kp * kp), 0.0)
                # The factor goes to 0 as the carrier's kinetic energy in the outside cell does; once that cell turns
                # forbidden the barrier starts one cell further out, at a smooth turning point, with no factor. Within
                # one cell's band change of that point the factor is blended to 1, so the transmission is continuous
                # in the potential (the jump, up to 100x for one channel, kept Newton from settling).
                kin = sgn * (x - E[o])
                esc = np.maximum(np.abs(E[o] - E[oo]), 0.1 * kT)
                w = np.clip(1.0 - kin / esc, 0.0, 1.0); w = w * w * (3.0 - 2.0 * w)
                fac = fac * (1.0 - w) + w
                Tr = np.where(f, Tr * fac, Tr)
                wbl[side_] = np.where(f, w, 0.0)
    keep = (Tr > T_MIN) if chan is None else np.ones(len(ri), dtype=bool)
    ri, s0, e1, Tr, key = ri[keep], s0[keep], e1[keep], Tr[keep], key[keep]
    wbl = [w[keep] for w in wbl]
    a, b = s0 - 1, e1
    x = en[ri]
    # where the band crosses the energy inside a cell next to the barrier, the classical turning point lies between that
    # cell and the next one out: the current is delivered to both, in proportion (wa at a, 1 - wa at a - 1), and the
    # supply uses the quasi-Fermi level interpolated the same way. Without this the current jumps from one cell to the
    # next as the band moves. At an abrupt interface the turning point is the interface itself (weight 1).
    with np.errstate(divide="ignore", invalid="ignore"):
        wa = np.clip(sgn * (x - E[a]) / (sgn * (E[a + 1] - E[a])), 0.0, 1.0)
        wb = np.clip(sgn * (x - E[b]) / (sgn * (E[b - 1] - E[b])), 0.0, 1.0)
    wa = np.where(np.isfinite(wa) & (a > 0), wa, 1.0); wb = np.where(np.isfinite(wb) & (b < N - 1), wb, 1.0)
    if abrupt is not None:
        # at an abrupt interface the turning point is the interface (weight 1), moving to the next cell out as the
        # carrier's kinetic energy in the outside cell vanishes (the same blend as the matching factor), where the
        # barrier then starts one cell further out with weight about 1 on that cell
        wa = np.where(abrupt[a], 1.0 - wbl[0], wa); wb = np.where(abrupt[b - 1], 1.0 - wbl[1], wb)
    a2 = np.maximum(a - 1, 0); b2 = np.minimum(b + 1, N - 1)
    Fa = wa * F[a] + (1 - wa) * F[a2]; Fb = wb * F[b] + (1 - wb) * F[b2]
    kTJ = kT * Q
    Sa = kTJ * np.logaddexp(0.0, sgn * (Fa - x) / kT); Sb = kTJ * np.logaddexp(0.0, sgn * (Fb - x) / kT)
    pref = Q * m[a] / (2 * np.pi ** 2 * HBAR ** 3) * Tr * dE * Q
    # drop channels whose one-way currents are both negligible (carriers absent on both sides): they carry nothing
    # physical but make the quasi-Fermi levels of absent carriers part of the system
    if chan is None:
        # drop channels whose one-way currents are below J_TUN_MIN, and then the weakest ones for as long as their
        # one-way currents add up to less than jdrop
        c = pref * np.maximum(Sa, Sb)
        big = c > J_TUN_MIN
        if jdrop > 0 and big.any():
            o = np.nonzero(big)[0]; o = o[np.argsort(c[o])]
            big[o[np.cumsum(c[o]) < jdrop]] = False
    else:
        big = np.ones(len(a), dtype=bool)
    if not big.any():
        return Jf, gf, none, NOPAIR, NOGEO
    geo = (a[big], b[big], a2[big], b2[big], wa[big], wb[big], x[big], pref[big], key[big])
    out = _tunnel_supply(geo, F, kT, sgn, N)
    if not frozen_phi:
        # derivatives with respect to the potential inside each barrier: T = exp(-2 sum kappa_i h_i) with kappa_i =
        # sqrt(2 m q depth_i)/hbar and depth_i = sgn (E_i - phi_i - energy), so d ln T / d phi_i = sgn kappa_i h_i /
        # depth_i (the abrupt-interface factor's weak dependence is left out). Summed per pair and cell.
        a, b, ri, j, inv = geo[0], geo[1], ri[big], out[-2], out[-1]
        L = (b - a - 1).astype(np.intp)
        ch = np.repeat(np.arange(len(a)), L)
        cell = np.repeat(a + 1, L) + (np.arange(L.sum()) - np.repeat(np.cumsum(L) - L, L))
        rr = ri[ch]
        val = j[ch] * sgn * kap[rr, cell] / np.maximum(depth[rr, cell], 1e-4)
        ck = inv[ch].astype(np.int64) * N + cell
        uc, ic = np.unique(ck, return_inverse=True)
        vv = np.zeros(len(uc)); np.add.at(vv, ic, val)
        ix = lambda v: v.astype(np.intp)
        dphi = (ix(uc // N), ix(uc % N), vv)
    else:
        dphi = NOPAIR[4]
    Jf, gf, key, (pa, pb, dja, djb, _, wpa, wpb), _, _ = out
    return Jf, gf, key, (pa, pb, dja, djb, dphi, wpa, wpb), geo


def _tunnel_supply(geo, F, kT, sgn, N):
    """The tunnelling currents of a fixed set of channels (geometry from _tunnel: end cells, turning-point weights,
    energies, prefactors with the transmission) for the quasi-Fermi levels F."""
    a, b, a2, b2, wa, wb, x, pref, key = geo
    Jf = np.zeros(N - 1); gf = np.zeros(N - 1)
    Fa = wa * F[a] + (1 - wa) * F[a2]; Fb = wb * F[b] + (1 - wb) * F[b2]
    kTJ = kT * Q
    ua = sgn * (Fa - x) / kT; ub = sgn * (Fb - x) / kT
    Sa = kTJ * np.logaddexp(0.0, ua); Sb = kTJ * np.logaddexp(0.0, ub)
    # particle flux from a to b (per m^2 s, times q); electrons carry current against their motion
    j = -sgn * pref * (Sa - Sb)
    with np.errstate(over="ignore"):
        fa = 1.0 / (1.0 + np.exp(-np.clip(ua, -700, 700))); fb = 1.0 / (1.0 + np.exp(-np.clip(ub, -700, 700)))
    # dJ/d(F_b - F_a) of each barrier channel (dS/dF = sgn q f): the mean of the two one-sided derivatives
    G = pref * Q * 0.5 * (fa + fb)
    # current through every face between a and b, and the series-distributed conductance
    acc = np.zeros(N); accg = np.zeros(N)
    np.add.at(acc, a, wa * j); np.add.at(acc, a2, (1 - wa) * j)
    np.add.at(acc, b, -wb * j); np.add.at(acc, b2, -(1 - wb) * j)
    M = (b - a).astype(float)
    np.add.at(accg, a, G * M); np.add.at(accg, b, -G * M)
    Jf = np.cumsum(acc)[:-1]; gf = np.cumsum(accg)[:-1]
    # exact derivatives of each barrier current with respect to the quasi-Fermi levels at its two ends, summed over
    # the channels that share the same end cells (dS/dF = sgn q f, so dj/dF_a = -pref q f_a, dj/dF_b = +pref q f_b)
    pk = a.astype(np.int64) * N + b
    up, inv = np.unique(pk, return_inverse=True)
    dja = np.zeros(len(up)); djb = np.zeros(len(up))
    np.add.at(dja, inv, -pref * Q * fa); np.add.at(djb, inv, pref * Q * fb)
    # the turning-point weights of each pair, averaged with the channels' conductances
    swa = np.zeros(len(up)); swb = np.zeros(len(up))
    np.add.at(swa, inv, pref * Q * fa * wa); np.add.at(swb, inv, pref * Q * fb * wb)
    with np.errstate(divide="ignore", invalid="ignore"):
        wpa = np.where(dja != 0, swa / -dja, 1.0); wpb = np.where(djb != 0, swb / djb, 1.0)
    ix = lambda v: v.astype(np.intp)
    return Jf, gf, key, (ix(up // N), ix(up % N), dja, djb, NOPAIR[4], wpa, wpb), j, inv


# --------------------------------------------------------------------------- block tridiagonal solve
# ------------------------------------------------------------------------------------------- band-to-band tunnelling
BT_MAX_NM = 30.0         # interband paths longer than this (through the gap) are not counted
BT_WIN_NM = 5.0          # transverse-momentum window: band edge taken as the extreme within this distance of each end
BT_T_MIN = 1e-30         # interband transmissions below this are dropped
BT_SOFT_KT = 3.0         # kT: depth over which a band pocket on an interband path fades in as an end


def _btbt(ec, ev, Fn, Fp, mc, mv, h, kT):
    """Nonlocal band-to-band (interband, Zener/Esaki) tunnelling, direct gap, two-band (Kane) WKB.

    ec: direct (Gamma) conduction-band edge per cell, ev: top valence-band edge (eV, already minus phi); Fn, Fp:
    quasi-Fermi levels (eV); mc, mv: conduction and light-hole masses (kg; the light hole couples to the conduction
    band in the two-band model); h: cell sizes (m). For each energy E on a kT/4 grid, a path is a run of cells inside
    the gap (Ev < E < Ec) with a cell a on one side whose valence band holds states at E (Ev(a) > E) and a cell b on
    the other whose conduction band does (Ec(b) < E). Through the gap the decay constant is the imaginary branch of
    the two-band dispersion, kappa^2 = (4 m_r / hbar^2) (Ec - E)(E - Ev) / Eg, m_r = mc mv / (mc + mv), and with
    transverse momentum k conserved kappa^2 -> kappa^2 + k^2, so T(E, k) = T0(E) exp(-k^2 L), T0 = exp(-2 int kappa),
    L = int dx / kappa. Summing over k up to k_max, set by the states that exist at E in both bands (from the band
    edges within BT_WIN_NM of each end), the net current per unit energy is

        j(E) = (q / 4 pi^2 hbar) T0 (1 - exp(-k_max^2 L)) / L [f(E; Fp_a) - f(E; Fn_b)],

    electrons moving from the valence band at a to the conduction band at b (an electron generated at b, a hole at
    a; negative = recombination, as in a forward-biased Esaki diode). When the bands stop overlapping (k_max -> 0)
    the current goes to zero: this gives the Esaki peak and the negative differential resistance after it.

    Returns (Ge, Gh, pairs, total): the pair current deposited per cell (A/m^2) at the conduction-band end (Ge) and
    at the valence-band end (Gh), the path data for the Jacobian (a, b, dJ/dFp_a, dJ/dFn_b), and the total.
    """
    N = len(ec)
    Ge = np.zeros(N); Gh = np.zeros(N)
    i0, f0 = np.zeros(0, dtype=np.intp), np.zeros(0)
    empty = (i0, i0, f0, f0, i0, i0, f0, f0, (i0, i0, f0))
    lo, hi = float(np.min(ec)), float(np.max(ev))
    if hi - lo < kT / 4:
        return Ge, Gh, empty, 0.0
    dE = kT / 4.0
    k0 = int(np.floor(lo / dE))
    en = (np.arange(k0, int(np.ceil(hi / dE))) + 0.5) * dE
    vok = ev[None, :] > en[:, None]
    cok = ec[None, :] < en[:, None]
    gap = ~vok & ~cok
    mr = mc * mv / (mc + mv)
    eg = np.maximum(ec - ev, 1e-3)
    dc = np.clip(ec[None, :] - en[:, None], 0.0, None); dv = np.clip(en[:, None] - ev[None, :], 0.0, None)
    kap = np.sqrt(4.0 * mr[None, :] * Q * dc * dv / eg[None, :]) / HBAR * gap        # 1/m, zero outside the gap
    # d ln T / d phi_i = -2 h_i d kappa_i / d phi (Ec - E and E - Ev change by -/+ d phi), for the Jacobian
    with np.errstate(divide="ignore", invalid="ignore"):
        dlt = np.where(kap > 0, -2.0 * h[None, :] * (4.0 * mr[None, :] * Q / eg[None, :]) * (dc - dv)
                       / (2.0 * kap * HBAR ** 2), 0.0)
    kc = np.sqrt(4.0 * mr * Q * kT) / HBAR                                          # floor for int dx / kappa
    K = np.concatenate((np.zeros((len(en), 1)), np.cumsum(kap * h[None, :], axis=1)), axis=1)
    Lc = np.concatenate((np.zeros((len(en), 1)), np.cumsum(gap * h[None, :] / np.maximum(kap, kc[None, :]), axis=1)), axis=1)
    X = np.concatenate(([0.0], np.cumsum(h)))
    xm = 0.5 * (X[1:] + X[:-1])
    nw = max(1, int(round(BT_WIN_NM * 1e-9 / float(np.median(h)))))
    fade = lambda d: np.clip(d / (BT_SOFT_KT * kT), 0.0, 1.0) ** 2 * (3 - 2 * np.clip(d / (BT_SOFT_KT * kT), 0.0, 1.0))
    # Walk out of every valence-band region (source) through the cells where the valence band holds no states at E;
    # each conduction-band region met on the way is a destination. A thin region whose band only just crosses E (a
    # pocket, depth delta) is passed through with weight 1 - s(delta) and ended in with weight s(delta), s a smooth
    # step over BT_SOFT_KT kT, so a path does not vanish when a well's band dips through E (it would jump).
    P = []   # (energy index, a, b, direction, weight, ev_ref, ec_ref)
    for r in range(len(en)):
        lab = np.where(vok[r], 1, np.where(cok[r], 2, 0))
        if not (lab == 1).any() or not (lab == 2).any():
            continue
        cut = np.flatnonzero(np.diff(lab)) + 1
        st_ = np.concatenate(([0], cut)); nd_ = np.concatenate((cut, [N]))
        typ = lab[st_]
        E = en[r]
        dep = [float(np.max(ev[s_:e_] - E)) if t == 1 else (float(np.max(E - ec[s_:e_])) if t == 2 else 0.0)
               for s_, e_, t in zip(st_, nd_, typ)]
        for gi in np.flatnonzero(typ == 1):
            for dirn in (1, -1):
                a = nd_[gi] - 1 if dirn == 1 else st_[gi]
                cells_src = np.arange(a, a - dirn * nw, -dirn); cells_src = cells_src[(cells_src >= st_[gi]) & (cells_src < nd_[gi])]
                evr = float(np.max(ev[cells_src]))
                w = float(fade(dep[gi])) if (st_[gi] > 0 and nd_[gi] < N) else 1.0     # a pocket source counts by its depth
                g = gi + dirn
                while 0 <= g < len(typ) and w > 1e-6:
                    b = st_[g] if dirn == 1 else nd_[g] - 1
                    if abs(xm[b] - xm[a]) > BT_MAX_NM * 1e-9:
                        break
                    if typ[g] == 2:
                        bulk = (nd_[g] == N or st_[g] == 0)
                        f = 1.0 if bulk else float(fade(dep[g]))
                        cells = np.arange(b, b + dirn * nw, dirn); cells = cells[(cells >= st_[g]) & (cells < nd_[g])]
                        if f > 0:
                            P.append((r, a, b, dirn, w * f, evr, float(np.min(ec[cells]))))
                        w *= 1.0 - f
                    elif typ[g] == 1:
                        w *= 1.0 - (1.0 if (nd_[g] == N or st_[g] == 0) else float(fade(dep[g])))
                    g += dirn
    if not P:
        return Ge, Gh, empty, 0.0
    P = np.array(P)
    ri = P[:, 0].astype(np.intp); a = P[:, 1].astype(np.intp); b = P[:, 2].astype(np.intp)
    sgn = P[:, 3].astype(np.intp); wt = P[:, 4]; evr = P[:, 5]; ecr = P[:, 6]
    lo_c = np.minimum(a, b) + 1; hi_c = np.maximum(a, b)         # cells strictly between the ends
    T0 = np.exp(-2.0 * (K[ri, hi_c] - K[ri, lo_c])) * wt
    L = np.maximum(Lc[ri, hi_c] - Lc[ri, lo_c], 1e-30)
    E = en[ri]
    sel = T0 > BT_T_MIN
    ri, a, b, sgn, T0, L, E, evr, ecr = ri[sel], a[sel], b[sel], sgn[sel], T0[sel], L[sel], E[sel], evr[sel], ecr[sel]
    lo_c, hi_c = lo_c[sel], hi_c[sel]
    if not len(ri):
        return Ge, Gh, empty, 0.0
    k2 = np.minimum(2 * mc[b] * np.clip(E - ecr, 0, None), 2 * mv[a] * np.clip(evr - E, 0, None)) * Q / HBAR ** 2
    tr = T0 * -np.expm1(-k2 * L) / L                                                 # 1/m^2
    # The turning point lies between the end cell and its inner neighbour (in the gap); the pair is delivered to the end
    # cell and the next cell out in proportion (weight w at the end cell), and the occupation uses the quasi-Fermi level
    # interpolated the same way. As the band moves and the end shifts by a cell, w runs to 1 and restarts at 0 one cell
    # further in, so the current and where it goes change continuously (a plain end-cell deposit jumps).
    ia = np.clip(a + sgn, 0, N - 1); oa = np.clip(a - sgn, 0, N - 1)
    ib = np.clip(b - sgn, 0, N - 1); ob = np.clip(b + sgn, 0, N - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        wa = np.clip((ev[a] - E) / (ev[a] - ev[ia]), 0.0, 1.0); wb = np.clip((E - ec[b]) / (ec[ib] - ec[b]), 0.0, 1.0)
    wa = np.where(np.isfinite(wa) & (oa != a), wa, 1.0); wb = np.where(np.isfinite(wb) & (ob != b), wb, 1.0)
    Fa = wa * Fp[a] + (1 - wa) * Fp[oa]; Fb = wb * Fn[b] + (1 - wb) * Fn[ob]
    fa = 1.0 / (1.0 + np.exp(np.clip((E - Fa) / kT, -700, 700)))
    fb = 1.0 / (1.0 + np.exp(np.clip((E - Fb) / kT, -700, 700)))
    pref = Q / (4 * np.pi ** 2 * HBAR) * dE * Q * tr                                 # A/m^2
    J = pref * (fa - fb)
    np.add.at(Ge, b, J * wb); np.add.at(Ge, ob, J * (1 - wb))
    np.add.at(Gh, a, J * wa); np.add.at(Gh, oa, J * (1 - wa))
    dFa = pref * fa * (1 - fa) / kT; dFb = -pref * fb * (1 - fb) / kT
    # Jacobian: one rank-one update per (a, b), with the end weights averaged over its paths (quasi-Newton in the split
    # between the end cell and its outer neighbour; the residual is exact)
    u, inv = np.unique(a.astype(np.int64) * N + b, return_inverse=True)
    acc = lambda v: np.bincount(inv, weights=v, minlength=len(u))
    sa, sb = acc(dFa), acc(dFb)
    ga, gb = np.abs(dFa) + 1e-300, np.abs(dFb) + 1e-300
    wam = acc(ga * wa) / acc(ga); wbm = acc(gb * wb) / acc(gb)
    first = np.zeros(len(u), dtype=np.intp); first[inv[::-1]] = np.arange(len(inv))[::-1]
    # potential derivative of each pair current through its transmission, per cell inside the path
    ln = hi_c - lo_c
    pi_ = np.repeat(np.arange(len(J)), ln)
    cell = np.repeat(lo_c, ln) + (np.arange(ln.sum()) - np.repeat(np.cumsum(ln) - ln, ln))
    val = J[pi_] * dlt[ri[pi_], cell]
    pairs = ((u // N).astype(np.intp), (u % N).astype(np.intp), sa, sb, oa[first], ob[first], wam, wbm,
             (inv[pi_], cell, val))
    return Ge, Gh, pairs, float(J.sum())


def _block_cr(A, B, C, d):
    """Block cyclic reduction (vectorized over the blocks of each level): same system as _block_thomas.
    d: (N, 3) or (N, 3, K) for K right-hand sides."""
    if d.ndim == 2:
        return _block_crm(A, B, C, d[:, :, None])[:, :, 0]
    return _block_crm(A, B, C, d)


def _block_crm(A, B, C, d):
    N, K = B.shape[0], d.shape[2]
    if N == 1:
        return np.linalg.solve(B[0], d[0])[None]
    if N == 2:
        M = np.zeros((6, 6)); M[:3, :3] = B[0]; M[:3, 3:] = C[0]; M[3:, :3] = A[1]; M[3:, 3:] = B[1]
        return np.linalg.solve(M, d.reshape(6, K)).reshape(2, 3, K)
    ev = np.arange(0, N, 2); od = np.arange(1, N, 2)
    # B_odd^-1 [A_odd C_odd d_odd]
    rhs = np.concatenate((A[od], C[od], d[od]), axis=2)
    S = np.linalg.solve(B[od], rhs)
    SA, SC, Sd = S[:, :, :3], S[:, :, 3:6], S[:, :, 6:]
    A2 = np.zeros((len(ev), 3, 3)); B2 = B[ev].copy(); C2 = np.zeros((len(ev), 3, 3)); d2 = d[ev].copy()
    # left neighbour of even i is odd i-1 (index k-1 in od for ev[k], k >= 1)
    k = np.arange(1, len(ev)); o = k - 1
    Ai = A[ev[k]]
    A2[k] = -Ai @ SA[o]
    B2[k] -= Ai @ SC[o]
    d2[k] -= Ai @ Sd[o]
    # right neighbour of even i is odd i+1 (index k in od), when it exists
    k = np.arange(len(ev)); k = k[ev[k] + 1 < N]; o = k
    Ci = C[ev[k]]
    C2[k] = -Ci @ SC[o]
    B2[k] -= Ci @ SA[o]
    d2[k] -= Ci @ Sd[o]
    xe = _block_crm(A2, B2, C2, d2)
    x = np.empty_like(d)
    x[ev] = xe
    xl = xe[: len(od)]                                   # x[i-1] for odd i
    xr = np.zeros((len(od), 3, K)); has = od + 1 < N
    xr[has] = xe[(od[has] + 1) // 2]
    x[od] = Sd - SA @ xl - SC @ xr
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
        bo = d.get("bias") or {}
        # tunnelling model: "full" (nonlocal WKB along every path, _tunnel) or "interface" (thermionic-field emission:
        # the thermionic flux at each heterointerface times 1 + delta, _tfe_delta), which implies thermionic faces
        self.tfe = bool(bo.get("tunnel", False)) and bo.get("tunnel_model", "full") == "interface"
        # full tunnelling with thermionic faces: the interface model gives each solve its start state (predictor)
        self.tfe_pred = (bool(bo.get("tunnel", False)) and not self.tfe and bool(bo.get("thermionic", False)) and TFE_PREDICT
                         and not bool(bo.get("btbt", False)))
        self.tfe_on = self.tfe
        self._setup_te()
        self.tunnel = bool(bo.get("tunnel", False)) and not self.tfe
        # band-to-band (interband) tunnelling, _btbt: direct (Gamma) conduction band to the light-hole (or only) valence band
        self.btbt = bool(bo.get("btbt", False))
        self.bpairs = None
        if self.btbt:
            vn, hn = list(st["valley_names"]), list(st["hole_names"])
            ig = vn.index("\u0393") if "\u0393" in vn else int(np.argmin(st["Ec"].min(axis=1)))
            self.bt_ec0 = st["Ec"][ig]; self.bt_ev0 = st["Ev"].max(axis=0)
            self.bt_mc = st["mc"][ig] * M0
            self.bt_mv = (st["mv"][hn.index("lh")] * M0) if "lh" in hn else self.bt_mc     # one hole band: symmetric two-band
        self.chan = None
        self.geo = None
        self.jdrop = 0.0
        self.jlast = 0.0
        # Newton safeguards for the barrier models (see _newton); plain drift-diffusion keeps its original iteration
        self.robust = self.tunnel or self.btbt or self.te_n is not None or self.te_p is not None
        self.lm = 0.0
        self.pin = False
        self.last_ok = None
        if self.tunnel:
            kTJ = self.kT * Q
            iv = np.argmin(st["Ec"], axis=0); ih = np.argmax(st["Ev"], axis=0); c = np.arange(len(self.x))
            dosm = lambda N: (N / 2.0) ** (2.0 / 3.0) * H ** 2 / (2 * np.pi * kTJ)       # DOS mass of one band (kg)
            self.m_tn = dosm(st["Nc"][iv, c]); self.m_tp = dosm(st["Nv"][ih, c])
            # abrupt band steps: heterointerfaces (layer changes) where the band edge jumps by more than ABRUPT_KT kT
            het = st["layer"][1:] != st["layer"][:-1]
            ec0, ev0 = st["Ec"].min(axis=0), st["Ev"].max(axis=0)
            self.ab_n = het & (np.abs(np.diff(ec0)) > ABRUPT_KT * self.kT)
            self.ab_p = het & (np.abs(np.diff(ev0)) > ABRUPT_KT * self.kT)

    def _setup_te(self):
        """Faces where thermionic emission replaces the drift-diffusion flux, and per-valley constants.

        Per valley the barrier is the higher of the two edges (holes: the lower), and the Richardson constant uses the
        smaller of the two DOS masses (transverse momentum is conserved across the interface, so only carriers whose
        transverse energy fits on both sides cross); v N = sqrt(kT / 2 pi m) 2 (2 pi m kT / h^2)^1.5 is proportional to
        m, so the top cell's v N is scaled by m_min / m_top. A valley only connects to the same valley on the other
        side (no intervalley transfer at the interface)."""
        st = self.st
        self.te_n = self.te_p = None
        if not ((st["design"].get("bias") or {}).get("thermionic", False) or self.tfe):
            return
        lay = st["layer"]
        f = np.nonzero(lay[:-1] != lay[1:])[0]
        kTJ = self.kT * Q
        ecm = st["Ec"].min(axis=0); evm = st["Ev"].max(axis=0)
        mass = lambda N: (N / 2.0) ** (2.0 / 3.0) * H ** 2 / (2 * np.pi * kTJ)

        def pack(ff, E, N, sgn):
            Ea, Eb = E[:, ff], E[:, ff + 1]
            h = ff[None, :] + ((sgn * Eb) > (sgn * Ea))                     # top cell per valley
            ma, mb = mass(N[:, ff]), mass(N[:, ff + 1])
            v = np.arange(E.shape[0])[:, None]
            mt = mass(N[v, h])
            vN = np.sqrt(kTJ / (2 * np.pi * mt)) * N[v, h] * np.minimum(ma, mb) / mt
            return dict(f=ff, h=h, vN=vN, E=E[v, h])

        sel = np.abs(np.diff(ecm)[f]) > 1e-3
        if sel.any():
            self.te_n = pack(f[sel], st["Ec"], st["Nc"], 1.0)
        sel = np.abs(np.diff(evm)[f]) > 1e-3
        if sel.any():
            self.te_p = pack(f[sel], st["Ev"], st["Nv"], -1.0)
        if self.tfe or self.tfe_pred:
            for t, E, N, sgn in ((self.te_n, ecm, st["Nc"], 1.0), (self.te_p, evm, st["Nv"], -1.0)):
                if t is not None:
                    self._setup_tfe(t, E, N, sgn)

    def _setup_tfe(self, t, E, N, sgn):
        """Static data of the thermionic-field-emission factor at the faces of t: per face the cells of the barrier
        side, from the face outward (TFE_LEN at most), and the tunnelling mass of the extremal band there."""
        st = self.st
        f = t["f"]
        W0 = sgn * E                                                     # barrier height for the carrier (eV)
        up = W0[f + 1] > W0[f]                                           # barrier on the right of the face
        hb = np.where(up, f + 1, f); d = np.where(up, 1, -1); e = np.where(up, f, f + 1)
        n = len(self.x)
        nmax = 1
        while True:                                                      # cells within TFE_LEN of every face
            k = hb[:, None] + d[:, None] * np.arange(nmax)[None, :]
            if nmax > n or (np.abs(self.x[np.clip(k[:, -1], 0, n - 1)] - self.x[hb]) >= TFE_LEN).all() and nmax > 1:
                break
            nmax += 8
        k = hb[:, None] + d[:, None] * np.arange(nmax)[None, :]
        ok = (k >= 0) & (k < n)
        kc = np.clip(k, 0, n - 1)
        ok &= np.abs(self.x[kc] - self.x[hb][:, None]) <= TFE_LEN
        kTJ = self.kT * Q
        c = np.arange(n)
        iv = np.argmin(st["Ec"], axis=0) if sgn > 0 else np.argmax(st["Ev"], axis=0)
        m = (N[iv, c] / 2.0) ** (2.0 / 3.0) * H ** 2 / (2 * np.pi * kTJ)
        # segment lengths: face -> centre of hb, then centre to centre (m)
        seg = np.zeros(k.shape)
        seg[:, 0] = 0.5 * self.h[hb]
        seg[:, 1:] = np.abs(self.x[kc[:, 1:]] - self.x[kc[:, :-1]])
        t["tfe"] = dict(k=kc, ok=ok, seg=seg, e=e, hb=hb, m=m[kc], sgn=sgn, W0=W0)

    def _tfe_delta(self, t, phi):
        """delta of the thermionic-field-emission factor 1 + delta at each face of t (K. Yang, J. R. East and G. I.
        Haddad, Solid-State Electron. 36, 321 (1993)): carriers below the barrier top that tunnel through the barrier
        next to the face, from the emitting side's band edge up to the top,
          delta = (1/kT) int exp((W_top - W)/kT) T(W) dW,  T = exp(-2 int kappa dx),  kappa = sqrt(2 m (W(x) - W))/hbar,
        with the WKB integral along the actual potential from the face into the barrier until W(x) falls below W
        (barriers longer than TFE_LEN count as opaque)."""
        g = t["tfe"]; sgn = g["sgn"]; kT = self.kT
        Wc = g["W0"] - sgn * phi                                        # band seen by the carrier, eV (W0 = sgn E)
        U = Wc[g["k"]]                                                  # faces x cells
        top = U[:, 0]
        bot = Wc[g["e"]]
        span = np.maximum(top - bot, 0.0)
        u = (np.arange(TFE_NE) + 0.5) / TFE_NE                          # midpoints in (0, 1)
        Ew = top[:, None] - span[:, None] * u[None, :]                  # faces x energies
        dep = U[:, :, None] - Ew[:, None, :]                            # faces x cells x energies
        kap = np.sqrt(2.0 * g["m"][:, :, None] * np.maximum(dep, 0.0) * Q) / HBAR
        inside = np.cumprod((dep > 0) & g["ok"][:, :, None], axis=1).astype(bool)
        # face -> centre of hb: kappa grows from 0 at the face (W(face) ~ top) to kappa_hb: about 2/3 kappa_hb
        I = (2.0 / 3.0) * kap[:, 0, :] * g["seg"][:, 0, None] * inside[:, 0, :]
        # centre to centre inside the barrier: trapezoid
        both = inside[:, 1:, :]
        I = I + np.sum(0.5 * (kap[:, :-1, :] + kap[:, 1:, :]) * g["seg"][:, 1:, None] * both, axis=1)
        # last segment, up to the turning point between the last cell inside and the first one outside
        last = inside[:, :-1, :] & ~inside[:, 1:, :] & g["ok"][:, 1:, None]
        dU = dep[:, :-1, :] - dep[:, 1:, :]
        frac = np.where(last & (dU > 0), dep[:, :-1, :] / np.where(dU > 0, dU, 1.0), 0.0)
        I = I + np.sum((2.0 / 3.0) * kap[:, :-1, :] * frac * g["seg"][:, 1:, None], axis=1)
        # still inside at the window's end: opaque
        through = ~inside[np.arange(len(top)), np.maximum(g["ok"].sum(axis=1) - 1, 0), :]
        lg = (span[:, None] * u[None, :]) / kT - 2.0 * I
        Tw = np.where(through, np.exp(np.minimum(lg, 700.0)), 0.0)
        return Tw.sum(axis=1) * (span / TFE_NE) / kT

    def _te(self, phi, Fn, Fp, deriv=False):
        """Thermionic face currents (A/m^2) and derivatives: electrons w.r.t. (Fn_a, Fn_b, phi_h), holes (Fp_a, Fp_b,
        phi_h). F(x1) - F(x0) is evaluated as F(x0) expm1(dx + eta(x1) - eta(x0)), eta = ln F - x, so that a net current
        far below the one-way fluxes is not lost to round-off."""
        kT, out = self.kT, {}
        for key, F, sgn in (("n", Fn, 1.0), ("p", Fp, -1.0)):
            t = self.te_n if key == "n" else self.te_p
            if t is None:
                out[key] = None; continue
            f, h = t["f"], t["h"]
            with np.errstate(invalid="ignore", over="ignore", under="ignore", divide="ignore"):
                x0 = sgn * (phi[h] + F[f] - t["E"]) / kT
                dx = sgn * (F[f + 1] - F[f]) / kT
                x1 = x0 + dx
                f0, f1 = fd_half(x0), fd_half(x1)
                eta = np.log(np.maximum(f1, 1e-300)) - x1 - (np.log(np.maximum(f0, 1e-300)) - x0)
                # a valley that is absent on a side (step edge at infinity, vN = 0) carries nothing (its eta is nan)
                gt = 1.0 + self._tfe_delta(t, phi) if ("tfe" in t and self.tfe_on) else 1.0     # thermionic-field emission
                w = t["vN"] * f0
                J = gt * sgn * Q * np.sum(np.where(w > 0, w * np.expm1(np.clip(np.nan_to_num(dx + eta), -700, 700)), 0.0), axis=0)
                if deriv:
                    # the dependence of 1 + delta on the potential is left out of the Jacobian (the residual has it)
                    g0 = gt * Q * t["vN"] * fd_half_deriv(x0) / kT
                    g1 = gt * Q * t["vN"] * fd_half_deriv(x1) / kT
                    out[key] = (J, -g0.sum(axis=0), g1.sum(axis=0), g1 - g0)          # d/dphi per valley
                else:
                    out[key] = J
        return out

    def _tunnel_all(self, phi, Fn, Fp):
        st = self.st
        ec = st["Ec"].min(axis=0) - phi; ev = st["Ev"].max(axis=0) - phi
        cn, cp = self.chan if self.chan is not None else (None, None)
        gn, gp = self.geo if self.geo is not None else (None, None)
        fz = self.geo is not None
        tn = _tunnel(ec, Fn, self.m_tn, self.h, self.kT, +1, cn, self.jdrop, self.ab_n, gn, fz)
        tp = _tunnel(ev, Fp, self.m_tp, self.h, self.kT, -1, cp, self.jdrop, self.ab_p, gp, fz)
        return tn, tp

    def contacts(self, V):
        """(phi, F) at the top and bottom contact faces for top-contact voltage V."""
        return (self.phiT0 + V, -V), (self.phiB0, 0.0)

    def _sub(self, idx):
        st = self.st
        return {k: (v[..., idx] if isinstance(v, np.ndarray) and v.shape[-1:] == st["x"].shape else v) for k, v in st.items()}

    def residual(self, z, V, parts=False):
        """Residuals (Poisson, electron, hole) per cell for the state z = [phi, Fn, Fp] (N x 3)."""
        st, kT = self.st, self.kT
        phi, Fn, Fp = z[:, 0], z[:, 1], z[:, 2]
        n, p, ndp, nam, *_ = _carriers(st, phi + Fn, phi + Fp, deriv=False)
        (phT, FT), (phB, FB) = self.contacts(V)
        rho = Q * (p - n + ndp - nam)
        Rp = self.h * rho + self.sig
        fl = self.gf * (phi[1:] - phi[:-1])
        Rp[:-1] += fl; Rp[1:] -= fl
        Rp[0] -= self.gT * (phi[0] - phT); Rp[-1] -= self.gB * (phi[-1] - phB)
        # face currents (interior)
        Jn = _jn(kT, self.dface, self.mun_f, n[:-1], n[1:], Fn[:-1], Fn[1:])
        Jp = _jp(kT, self.dface, self.mup_f, p[:-1], p[1:], Fp[:-1], Fp[1:])
        if self.te_n is not None or self.te_p is not None:
            te = self._te(phi, Fn, Fp)
            if te["n"] is not None:
                Jn[self.te_n["f"]] = te["n"]
            if te["p"] is not None:
                Jp[self.te_p["f"]] = te["p"]
        if self.tunnel:
            (tn, *_), (tp, *_) = self._tunnel_all(phi, Fn, Fp)
            Jn = Jn + tn; Jp = Jp + tp
        # contact faces: a node at the face with the contact's potential and Fermi level, material of the edge cell
        first, last = np.array([0]), np.array([len(phi) - 1])
        cT, cB = self._contact_carriers(V)
        dT, dB = 0.5 * self.h[0], 0.5 * self.h[-1]
        JnT = _jn(kT, dT, self.cp["mu_n"][0], cT[0], n[:1], np.array([FT]), Fn[:1])[0]
        JpT = _jp(kT, dT, self.cp["mu_p"][0], cT[1], p[:1], np.array([FT]), Fp[:1])[0]
        JnB = _jn(kT, dB, self.cp["mu_n"][-1], n[-1:], cB[0], Fn[-1:], np.array([FB]))[0]
        JpB = _jp(kT, dB, self.cp["mu_p"][-1], p[-1:], cB[1], Fp[-1:], np.array([FB]))[0]
        R, srh, rad, aug = _recomb(self.cp, n, p, Fn, Fp, kT)
        Jn_all = np.concatenate(([JnT], Jn, [JnB]))      # faces 0..N
        Jp_all = np.concatenate(([JpT], Jp, [JpB]))
        Rn = Jn_all[1:] - Jn_all[:-1] - Q * self.h * R
        Rh = Jp_all[1:] - Jp_all[:-1] + Q * self.h * R
        gbt = 0.0
        if self.btbt:
            # interband pairs: an electron generated at the conduction-band end, a hole at the valence-band end
            Ge, Gh, _, gbt = _btbt(self.bt_ec0 - phi, self.bt_ev0 - phi, Fn, Fp, self.bt_mc, self.bt_mv, self.h, kT)
            Rn = Rn + Ge; Rh = Rh - Gh
        res = np.column_stack((Rp, Rn, Rh))
        if parts:
            return res, dict(n=n, p=p, Ndp=ndp, Nam=nam, Jn=Jn_all, Jp=Jp_all, R=R, srh=srh, rad=rad, aug=aug, Gbt=gbt)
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
        phi, Fn, Fp = z[:, 0], z[:, 1], z[:, 2]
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
        J, jn0, jn1, jF0, jF1 = _jn_d(kT, self.dface, self.mun_f, n[:-1], n[1:], Fn[:-1], Fn[1:])
        a_phi, a_F = jn0 * dn[:-1], jF0 + jn0 * dn[:-1]          # w.r.t. cell a = i (left)
        b_phi, b_F = jn1 * dn[1:], jF1 + jn1 * dn[1:]            # w.r.t. cell b = i+1 (right)
        te = self._te(phi, Fn, Fp, deriv=True) if (self.te_n is not None or self.te_p is not None) else None
        if te is not None and te["n"] is not None:
            f = self.te_n["f"]; a_phi[f] = a_F[f] = b_phi[f] = b_F[f] = 0.0
        # row i (left cell): + J ; row i+1 (right cell): - J
        B[:-1, 1, 0] += a_phi; B[:-1, 1, 1] += a_F; C[:-1, 1, 0] += b_phi; C[:-1, 1, 1] += b_F
        A[1:, 1, 0] -= a_phi; A[1:, 1, 1] -= a_F; B[1:, 1, 0] -= b_phi; B[1:, 1, 1] -= b_F
        J, jp0, jp1, jF0, jF1 = _jp_d(kT, self.dface, self.mup_f, p[:-1], p[1:], Fp[:-1], Fp[1:])
        a_phi, a_F = jp0 * dp[:-1], jF0 + jp0 * dp[:-1]
        b_phi, b_F = jp1 * dp[1:], jF1 + jp1 * dp[1:]
        if te is not None and te["p"] is not None:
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
            for v in range(hcell.shape[0]):
                left = hcell[v] == a; dv = dph[v]
                np.add.at(B, (a[left], k, 0), dv[left]); np.add.at(A, (b[left], k, 0), -dv[left])
                np.add.at(C, (a[~left], k, 0), dv[~left]); np.add.at(B, (b[~left], k, 0), -dv[~left])
        # tunnelling: a barrier current couples its two end cells, which are not neighbours. Those terms are kept out
        # of the block-tridiagonal part and stored as low-rank updates (rows a and b of the carrier's continuity
        # equation, columns F_a and F_b), which _newton adds exactly with the Woodbury identity. The dependence of the
        # transmission on the potential inside the barrier is left out of the Jacobian (the residual has it).
        self.tpairs = []
        self.bpairs = None
        if self.btbt:
            self.bpairs = _btbt(self.bt_ec0 - phi, self.bt_ev0 - phi, Fn, Fp, self.bt_mc, self.bt_mv, self.h, kT)[2]
        if self.tunnel:
            tt = self._tunnel_all(phi, Fn, Fp)
            for k, t in ((1, tt[0]), (2, tt[1])):
                self.tpairs.append((k,) + tuple(t[3]))
        # contact faces (the contact node is fixed)
        cT, cB = self._contact_carriers(V)
        dT, dB = 0.5 * h[0], 0.5 * h[-1]
        _, _, j1, _, jF1 = _jn_d(kT, dT, self.cp["mu_n"][0], cT[0], n[:1], np.array([FT]), Fn[:1])
        B[0, 1, 0] -= j1[0] * dn[0]; B[0, 1, 1] -= jF1[0] + j1[0] * dn[0]
        _, _, j1, _, jF1 = _jp_d(kT, dT, self.cp["mu_p"][0], cT[1], p[:1], np.array([FT]), Fp[:1])
        B[0, 2, 0] -= j1[0] * dp[0]; B[0, 2, 2] -= jF1[0] + j1[0] * dp[0]
        _, j0, _, jF0, _ = _jn_d(kT, dB, self.cp["mu_n"][-1], n[-1:], cB[0], Fn[-1:], np.array([FB]))
        B[-1, 1, 0] += j0[0] * dn[-1]; B[-1, 1, 1] += jF0[0] + j0[0] * dn[-1]
        _, j0, _, jF0, _ = _jp_d(kT, dB, self.cp["mu_p"][-1], p[-1:], cB[1], Fp[-1:], np.array([FB]))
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
        """Newton solve at voltage V; with the barrier models, retried from the start state with stronger damping
        (LM_LADDER) if it fails."""
        if not self.robust:
            zz, ok, its = self._newton_ch(z.copy(), V, tol, max_iter)
            if ok:
                return zz, ok, its
            # plain drift-diffusion failed: retry with the safeguards of the barrier models (step limited by the
            # carriers that are present, residual-based convergence, damping ladder), which handle quasi-Fermi levels
            # of absent carriers, as in broken-gap superlattices
            self.robust = True
            try:
                zz, ok, it2 = self.newton(z, V, tol, max_iter)
            finally:
                self.robust = False
            return zz, ok, its + it2
        # the barrier models' Jacobian leaves out the dependence of the transmission on the potential inside each
        # barrier, so Newton converges linearly there: allow more iterations
        max_iter = 2 * max_iter
        its = 0
        # with tunnelling, first with the geometry following the iterates (quadratic convergence where the channels
        # are stable), and if that fails with the geometry frozen per pass (Device._newton_ch), which converges where
        # channels or turning points keep changing between iterates
        # Attempts in turn, each from the start state. With tunnelling, first with the geometry frozen per pass
        # (Device._newton_ch: exact Jacobian, a few iterations), then with the geometry following the iterates. Each
        # with all unknowns free, then with the quasi-Fermi levels of absent carriers (below 1 cm^-3) held fixed in
        # each step, which keeps the linear system well conditioned (accepted only if their equations then balance).
        solvers = (self._newton_ch, self._newton_live) if self.tunnel else (self._newton_ch,)
        attempts = [(solvers[0], False, None), (solvers[0], True, (0.0,))] + [(sv, p, l) for sv, p, l in ((solvers[-1], False, None), (solvers[-1], True, (0.0,))) if len(solvers) > 1]
        starts = [(z, V)]
        tried = None
        if self.tunnel and self.tfe_pred and ORDER_LAST and self.last_ok is not None and self.last_ok[1] == 0:
            # the previous voltage converged from its own start state: try that first, and compute the predictor
            # only if it fails (the predictor costs more than it saves where the full model converges anyway, as in
            # the InAs/GaSb superlattice)
            (solve, pin), _ = self.last_ok
            self.pin = pin
            try:
                zz, ok, it = self._try(solve, z, V, tol, max_iter)
            finally:
                self.pin = False
            its += it
            if ok:
                return zz, True, its
            tried = (solve, pin)
        if self.tunnel and self.tfe_pred:
            # predictor: the same voltage with interface tunnelling (fast, a few Newton steps); the full model then
            # starts next to its own solution. The result is the full model's, to its usual convergence test.
            self.tunnel, self.tfe_on = False, True
            try:
                zp, okp, itp = self._try(self._newton_ch, z, V, tol, max_iter)
            finally:
                self.tunnel, self.tfe_on = True, False
            its += itp
            if okp:
                # under current control the predictor also gives the voltage to start from
                starts = [(z, V), (zp, self.V_cc if getattr(self, "jtarget", None) is not None else V)]
        # the attempt that worked at the previous voltage goes first (from each start state): the structure and bias
        # decide which one works, and they change little from one voltage step to the next
        # (start state index, attempt); the predictor's start state first for the frozen solve (where it helps most)
        plan = [(k, a) for a in attempts for k in ((1, 0) if a[0] == self._newton_ch else (0, 1)) if k < len(starts)]
        if self.last_ok is not None and ORDER_LAST:
            plan.sort(key=lambda sa: ((sa[1][:2], sa[0]) != self.last_ok))
        zz = z
        for k0, (solve, pin, ladder) in plan:
            if k0 == 0 and (solve, pin) == tried and ladder is None:
                continue
            z0, V0 = starts[k0]
            self.pin = pin
            try:
                zz, ok, it = self._try(solve, z0, V0, tol, max_iter, ladder)
            finally:
                self.pin = False
            its += it
            if ok:
                self.last_ok = ((solve, pin), k0)
                return zz, True, its
        return zz, False, its

    def _try(self, solve, z, V, tol, max_iter, ladder=None):
        """One solver of Device.newton, from the start state z, through its damping ladder."""
        frozen = solve == self._newton_ch and self.tunnel
        if ladder is None:
            ladder = LM_FROZEN if frozen else LM_LADDER
        its = 0
        for lm in ladder:
            self.lm = lm
            # with the geometry frozen Newton is exact and converges in a few iterations, or not at all
            zz, ok, it = solve(z.copy(), V, tol, FROZEN_ITER if frozen else (min(max_iter, LIVE_ITER) if solve == self._newton_live else max_iter))
            its += it
            if ok:
                return zz, True, its
        return zz, False, its

    def _newton_live(self, z, V, tol=1e-9, max_iter=60):
        """Newton solve at voltage V with the tunnelling geometry following every iterate (its potential dependence
        is in the Jacobian). The set of tunnelling channels is chosen at the start state and frozen for the solve; after convergence it is chosen again at the solution and, if it changed, the solve is
        repeated from there (at most 4 passes)."""
        if not self.tunnel:
            return self._newton(z, V, tol, max_iter)
        its = 0
        # the weakest channels, together carrying less than J_TUN_REL of the device current, are left out: they change
        # nothing at the solver's accuracy, and those that end where their carrier is absent make that carrier's
        # quasi-Fermi level there (which then has nothing else to fix it) part of the system. The device current is
        # taken from the last converged solution (the start state is not one at this voltage).
        self.jdrop = J_TUN_REL * self.jlast
        self.chan = None
        self.chan = tuple(t[2] for t in self._tunnel_all(z[:, 0], z[:, 1], z[:, 2]))
        for _ in range(4):
            z, ok, it = self._newton(z, V, tol, max_iter)
            its += it
            V = self.V_cc
            if not ok:
                self.chan = None
                return z, False, its
            prev = self.chan
            self.chan = None
            self.jdrop = 0.0
            _, d0 = self.residual(z, V, parts=True)
            self.jlast = abs(terminal_current(d0, self.h))
            self.jdrop = J_TUN_REL * self.jlast
            new = tuple(t[2] for t in self._tunnel_all(z[:, 0], z[:, 1], z[:, 2]))
            N = len(z)
            if all(_overlaps(a, b, N).all() and _overlaps(b, a, N).all() for a, b in zip(prev, new)):
                self.chan = prev
                return z, True, its
            self.chan = new
        self.chan = prev
        return z, True, its

    def _newton_ch(self, z, V, tol=1e-9, max_iter=60):
        """Newton solve at voltage V with tunnelling, in outer passes. Each pass freezes the tunnelling geometry (the
        channels, their end cells and turning-point weights, and their transmissions) at the pass's start state, so
        that within the pass the tunnelling currents depend only on the quasi-Fermi levels at the barrier ends,
        smoothly and with an exact Jacobian. After each pass the geometry is computed again at the solution; the solve
        is done when the residual with the new geometry passes the convergence test. (Letting the channel set and
        turning points follow every Newton iterate made the residual jump between iterations, and Newton could cycle
        without converging.)"""
        if not self.tunnel:
            return self._newton(z, V, tol, max_iter)
        its = 0
        # the weakest channels, together carrying less than J_TUN_REL of the device current, are left out: they change
        # nothing at the solver's accuracy, and those that end where their carrier is absent make that carrier's
        # quasi-Fermi level there (which then has nothing else to fix it) part of the system. The device current is
        # taken from the last converged solution (the start state is not one at this voltage).
        self.jdrop = J_TUN_REL * self.jlast
        keys = self._freeze(z, None)
        resel = 0
        jprev = None
        for npass in range(OUTER_MAX):
            z, ok, it = self._newton(z, V, tol, max_iter)
            its += it
            V = self.V_cc
            if not ok:
                self.geo = None
                return z, False, its
            # the same channels, with their geometry at the new solution (a continuous update); the keys follow the
            # channels as their end cells move, so that a channel that drifts over a few passes is not lost
            keys = self._freeze(z, keys, 1.0 if npass < 3 else TUN_RELAX)
            conv = self._converged(z, V)
            if not conv:
                # The geometry is continuous in the unknowns but steep in places: where the band is nearly flat at
                # a channel's energy, a tiny change of potential moves its classical turning point across a cell, and
                # the passes can cycle with the current changing between neighbouring cells. After OUTER_STRICT
                # passes the solution (exact for the last geometry) is accepted once the device current has settled
                # (TUN_JREL) and no cell is out of balance by more than TUN_TOL of it with the new geometry.
                _, d1 = self.residual(z, V, parts=True)
                jt = abs(terminal_current(d1, self.h))
                settled = jprev is not None and abs(jt - jprev) < TUN_JREL * jt + J_CONS
                jprev = jt
                if not (npass + 1 >= OUTER_STRICT and settled and self._converged(z, V, TUN_TOL)):
                    continue
            # converged for this channel set: select the channels again at the solution. Selection has thresholds
            # (weak channels are left out), so a channel set that keeps changing would make the passes cycle; after
            # RESELECT_MAX changes the solution for the last set is kept (the channels in question carry together
            # less than J_TUN_REL of the current).
            _, d0 = self.residual(z, V, parts=True)
            self.jlast = abs(terminal_current(d0, self.h))
            self.jdrop = J_TUN_REL * self.jlast
            new = self._freeze(z, None)
            if resel >= RESELECT_MAX or self._converged(z, V, TUN_TOL if npass + 1 >= OUTER_STRICT else None):
                self.geo = None
                return z, True, its
            keys = new; resel += 1
        self.geo = None
        return z, False, its

    def _freeze(self, z, keys, relax=1.0):
        """Freeze the tunnelling geometry at the state z (Device.geo): of the channels keys (one array per carrier),
        or of channels selected afresh if keys is None. With relax < 1, the prefactors (transmissions) and turning-
        point weights of channels that were frozen before move only that fraction of the way (geometrically for the
        prefactors) to their new values. Returns the channel keys."""
        old = self.geo
        self.geo = None
        self.chan = keys
        tt = self._tunnel_all(z[:, 0], z[:, 1], z[:, 2])
        self.chan = None
        geo = [tt[0][4], tt[1][4]]
        if relax < 1.0 and old is not None and keys is not None:
            for c in (0, 1):
                g, o = list(geo[c]), old[c]
                if not len(g[0]) or not len(o[0]):
                    continue
                # match channels by energy and end cells within one cell (their keys move as the ends move)
                ko = {}
                g[7] = g[7].copy()
                for i, (e, a, b) in enumerate(zip(o[6], o[0], o[1])):
                    ko.setdefault(round(float(e) * 1e6), []).append((int(a), int(b), i))
                for j, (e, a, b) in enumerate(zip(g[6], g[0], g[1])):
                    for a0, b0, i in ko.get(round(float(e) * 1e6), ()):
                        if abs(a0 - a) <= 1 and abs(b0 - b) <= 1:
                            g[7][j] = o[7][i] ** (1 - relax) * g[7][j] ** relax if o[7][i] > 0 and g[7][j] > 0 else g[7][j]
                            break
                geo[c] = tuple(g)
        self.geo = tuple(geo)
        return (tt[0][2], tt[1][2])

    def _converged(self, z, V, rel=None):
        """The convergence test of Device._newton for the state z (without a Newton step); rel, if given, replaces
        its tolerance of 1e-6 of the device current on the continuity equations."""
        R, parts = self.residual(z, V, parts=True)
        _, B, _ = self.jacobian(z, V)
        s = np.maximum(np.max(np.abs(B), axis=2), 1e-300)
        if not np.all(np.abs(R[:, 0]) < 1e-7 * s[:, 0]):
            return False
        Jt = abs(terminal_current(parts, self.h))
        Jtop = parts["Jn"][0] + parts["Jp"][0]; Jbot = parts["Jn"][-1] + parts["Jp"][-1]
        return bool(np.all(np.abs(R[:, 1:]) < (rel or 1e-6) * Jt + J_CELL + self._jnoise(z, parts))
                    and abs(Jtop - Jbot) < 1e-3 * Jt + J_CONS + self._cnoise(z, parts, V))

    def _cnoise(self, z, parts, V):
        """Round-off floor of the two contact-face currents (A/m^2): at a heavily doped contact the majority-carrier
        current is a tiny quasi-Fermi-level difference times a huge conductance, as in _jnoise."""
        eps = 4 * np.finfo(float).eps
        out = 0.0
        (_, FT), (_, FB) = self.contacts(V)
        for i, F in ((0, FT), (-1, FB)):
            for mu, dens, c in ((self.cp["mu_n"][i], parts["n"][i], 1), (self.cp["mu_p"][i], parts["p"][i], 2)):
                out += Q * mu / (0.5 * self.h[i]) * dens * eps * (abs(F) + abs(z[i, c]) + self.kT)
        return out

    def _jnoise(self, z, parts):
        """Round-off floor of the continuity residuals (A/m^2 per cell, columns n and p). A majority-carrier face
        current is a tiny quasi-Fermi-level difference times a huge conductance, so double-precision storage of the
        quasi-Fermi level (absolute error 2.2e-16 of its value) limits how well it can balance; at a thermionic face the
        one-way fluxes carry the relative round-off of their exponents."""
        kT, eps = self.kT, 4 * np.finfo(float).eps
        out = np.zeros((len(z), 2))
        for c, (mu, dens) in enumerate(((self.mun_f, parts["n"]), (self.mup_f, parts["p"]))):
            F = np.abs(z[:, 1 + c])
            g = Q * mu / self.dface * np.maximum(dens[:-1], dens[1:]) * eps * np.maximum(F[:-1], F[1:])
            out[:-1, c] += g; out[1:, c] += g
        if self.te_n is not None or self.te_p is not None:
            phi = z[:, 0]
            te = self._te(phi, z[:, 1], z[:, 2], deriv=True)
            for c, (key, t) in enumerate((("n", self.te_n), ("p", self.te_p))):
                if t is None:
                    continue
                f = t["f"]
                F = np.maximum(np.abs(z[f, 1 + c]), np.abs(z[f + 1, 1 + c]))
                sgn = 1.0 if c == 0 else -1.0
                x = np.abs(sgn * (phi[t["h"]] + z[f, 1 + c] - t["E"]) / kT).max(axis=0)
                g = (np.abs(te[key][1]) + np.abs(te[key][2])) * eps * (F + kT * (x + 1.0))
                np.add.at(out[:, c], f, g); np.add.at(out[:, c], f + 1, g)
        if self.tunnel:
            # tunnelling one-way currents carry the same relative round-off (dj/dF ~ one-way current / kT)
            for k, a, b, dja, djb, *_ in getattr(self, "tpairs", ()):
                c = k - 1
                F = np.maximum(np.abs(z[a, k]), np.abs(z[b, k]))
                g = (np.abs(dja) + np.abs(djb)) * eps * (F + 30 * kT)
                np.add.at(out[:, c], a, g); np.add.at(out[:, c], b, g)
        return out

    def _woodbury(self, A, B, C, s, x):
        """Add the tunnelling couplings (self.tpairs, rank one per barrier) to the solve of the scaled block-tridiagonal
        system T dz = r, whose solution x = T^-1 r is given: (T + U W^T)^-1 r = x - Y (I + W^T Y)^-1 W^T x, Y = T^-1 U.
        Each pair (a, b) of carrier k adds the column u = e(a,k) - e(b,k) (scaled by the row scales) and the row
        w = dj/dF_a e(a,k) + dj/dF_b e(b,k) + sum_i dj/dphi_i e(i,0) over the cells i inside the barrier."""
        bp = self.bpairs if (self.btbt and self.bpairs is not None) else None
        rb = len(bp[0]) if bp is not None else 0
        r = sum(len(t[1]) for t in self.tpairs) + rb
        if not r:
            return x
        N = B.shape[0]
        U = np.zeros((N, 3, r)); WF = []          # (column, cell, carrier, dja, djb)
        Wphi = np.zeros((r, N))
        c0 = 0
        if rb:
            # band-to-band: column e(b, electron) - e(a, hole), row dJ/dFp_a e(a, hole) + dJ/dFn_b e(b, electron)
            a_, b_, da_, db_, oa_, ob_, wa_, wb_, (pq, pc, pv) = bp
            c = np.arange(rb)
            np.add.at(U, (b_, 1, c), wb_ / s[b_, 1]); np.add.at(U, (ob_, 1, c), (1 - wb_) / s[ob_, 1])
            np.add.at(U, (a_, 2, c), -wa_ / s[a_, 2]); np.add.at(U, (oa_, 2, c), -(1 - wa_) / s[oa_, 2])
            WB = (c, a_, b_, da_, db_, oa_, ob_, wa_, wb_)
            c0 = rb
            WBphi = (pq, pc, pv)
        else:
            WB = None
        for k, a, b, dja, djb, (pid, cell, val), wa, wb in self.tpairs:
            c = c0 + np.arange(len(a))
            a2 = np.maximum(a - 1, 0); b2 = np.minimum(b + 1, N - 1)
            np.add.at(U, (a, k, c), wa / s[a, k]); np.add.at(U, (a2, k, c), (1 - wa) / s[a2, k])
            np.add.at(U, (b, k, c), -wb / s[b, k]); np.add.at(U, (b2, k, c), -(1 - wb) / s[b2, k])
            WF.append((c, a, b, k, dja * wa, djb * wb))
            WF.append((c, a2, b2, k, dja * (1 - wa), djb * (1 - wb)))
            np.add.at(Wphi, (c0 + pid, cell), val)
            c0 += len(a)
        if WB is not None:
            np.add.at(Wphi, WBphi[:2], WBphi[2])
        Y = _block_cr(A, B, C, U)
        Wy = Wphi @ Y[:, 0, :]; Wx = Wphi @ x[:, 0]
        if WB is not None:
            c, a_, b_, da_, db_, oa_, ob_, wa_, wb_ = WB
            ya = wa_[:, None] * Y[a_, 2] + (1 - wa_)[:, None] * Y[oa_, 2]
            yb = wb_[:, None] * Y[b_, 1] + (1 - wb_)[:, None] * Y[ob_, 1]
            Wy[c] += da_[:, None] * ya + db_[:, None] * yb
            Wx[c] += da_ * (wa_ * x[a_, 2] + (1 - wa_) * x[oa_, 2]) + db_ * (wb_ * x[b_, 1] + (1 - wb_) * x[ob_, 1])
        for c, a, b, k, da, db in WF:
            Wy[c] += da[:, None] * Y[a, k] + db[:, None] * Y[b, k]
            Wx[c] += da * x[a, k] + db * x[b, k]
        try:
            y = np.linalg.solve(np.eye(r) + Wy, Wx)
        except np.linalg.LinAlgError:
            return np.full_like(x, np.nan)          # the caller treats a non-finite step as a failed solve
        return x - Y @ y

    def _jtop(self, z0, V):
        """Current through the top contact face (A/m^2, along +x) for the top cell's unknowns z0 = (phi, Fn, Fp)."""
        kT = self.kT
        cT, _ = self._contact_carriers(V)
        (_, FT), _ = self.contacts(V)
        c = _carriers(self._sub(np.array([0])), np.array([z0[0] + z0[1]]), np.array([z0[0] + z0[2]]), deriv=False)
        dT = 0.5 * self.h[0]
        return (_jn(kT, dT, self.cp["mu_n"][0], cT[0], c[0], np.array([FT]), np.array([z0[1]]))[0]
                + _jp(kT, dT, self.cp["mu_p"][0], cT[1], c[1], np.array([FT]), np.array([z0[2]]))[0])

    def _newton(self, z, V, tol=1e-9, max_iter=60):
        """Newton solve at voltage V (Device._newton_core); a singular linear system counts as a failed solve."""
        try:
            return self._newton_core(z, V, tol, max_iter)
        except np.linalg.LinAlgError:
            self.V_cc = V
            return z, False, 1

    def _newton_core(self, z, V, tol=1e-9, max_iter=60):
        """Newton solve at voltage V. With self.jtarget set (current control), V is an unknown too, fixed by the
        current through the top contact; the final voltage is left in self.V_cc."""
        kT = self.kT
        cc = getattr(self, "jtarget", None) is not None
        self.V_cc = V
        for it in range(1, max_iter + 1):
            R, parts = self.residual(z, V, parts=True)
            A, B, C = self.jacobian(z, V)
            # row scaling, by the largest derivative in the row, the nonlocal tunnelling derivatives included (an
            # absent carrier's row can hold almost nothing else, and scaling it by its tiny local terms alone makes
            # the tunnelling update dominate and the system ill-conditioned)
            s = np.max(np.abs(B), axis=2)
            for k, a, b, dja, djb, *_ in getattr(self, "tpairs", ()) if self.tunnel else ():
                np.maximum.at(s[:, k], a, np.abs(dja)); np.maximum.at(s[:, k], b, np.abs(djb))
            if self.btbt and self.bpairs is not None and len(self.bpairs[0]):
                a_, b_, da_, db_ = self.bpairs[:4]
                np.maximum.at(s[:, 2], a_, np.abs(da_)); np.maximum.at(s[:, 1], b_, np.abs(db_))
            s = np.maximum(s, 1e-300)
            # Also converged when Poisson holds to 0.1 uV (residual / its largest derivative) and every continuity
            # equation balances to 1e-6 of the largest current plus J_CELL. Needed with tunnelling, whose Jacobian is
            # approximate (quasi-Newton, linear convergence), where the update of the quasi-Fermi level of a carrier
            # that is absent can stay above the update tolerance while changing nothing physical.
            if it > 1 and np.all(np.abs(R[:, 0]) < 1e-7 * s[:, 0]):
                Jt = abs(terminal_current(parts, self.h))
                Jtop = parts["Jn"][0] + parts["Jp"][0]; Jbot = parts["Jn"][-1] + parts["Jp"][-1]
                if (np.all(np.abs(R[:, 1:]) < 1e-6 * Jt + J_CELL + self._jnoise(z, parts))
                        and abs(Jtop - Jbot) < 1e-3 * Jt + J_CONS + self._cnoise(z, parts, V)
                        and (not cc or abs(Jtop - self.jtarget) < 1e-6 * abs(self.jtarget) + J_CONS)):
                    self.V_cc = V
                    return z, True, it
            A = A / s[:, :, None]; B = B / s[:, :, None]; C = C / s[:, :, None]
            if self.robust and self.lm:
                # Levenberg-Marquardt damping on the (scaled) continuity rows: two regions joined only by a barrier
                # whose conductance is below the round-off floor of their own currents make the Jacobian nearly
                # singular; the shift keeps the steps along those directions small (it does not change the solution)
                for k in (1, 2):
                    B[:, k, k] += np.where(B[:, k, k] < 0, -self.lm, self.lm)
            rhs = -R / s
            if getattr(self, "pin", False):
                # last resort (Device.newton): hold the quasi-Fermi levels of absent carriers (below 1 cm^-3)
                # fixed in this step. Their equations carry nothing, but rows that small leave the linear system
                # so ill-conditioned that the step of every other unknown is lost in round-off.
                for k, key in ((1, "n"), (2, "p")):
                    ab = parts[key] < 1e6
                    A[ab, k, :] = 0.0; B[ab, k, :] = 0.0; C[ab, k, :] = 0.0; B[ab, k, k] = 1.0; rhs[ab, k] = 0.0
            dz = _block_cr(A, B, C, rhs)
            if self.tunnel or self.btbt:
                dz = self._woodbury(A, B, C, s, dz)
            dV = 0.0
            if cc:
                # bordered system for (dz, dV): T dz + r_V dV = -R, g_z . dz + g_V dV = -(Jtop - jtarget); V enters
                # only the top cell's equations, and the top contact current only the top cell's unknowns
                dv = 1e-6
                rV = (self.residual(z, V + dv) - R) / dv
                y = _block_cr(A, B, C, rV / s)
                if self.tunnel or self.btbt:
                    y = self._woodbury(A, B, C, s, y)
                j0 = self._jtop(z[0], V)
                gz = np.array([(self._jtop(z[0] + dv * e, V) - j0) / dv for e in np.eye(3)])
                gV = (self._jtop(z[0], V + dv) - j0) / dv
                den = gV - gz @ y[0]
                dV = (-(j0 - self.jtarget) - gz @ dz[0]) / den if den != 0 else 0.0
                dz = dz - y * dV
            if not np.all(np.isfinite(dz)) or not np.isfinite(dV):
                return z, False, it
            big = max(np.max(np.abs(dz)), abs(dV))
            lim = 5 * kT
            if getattr(self, "trace", False):
                i = np.unravel_index(np.argmax(np.abs(dz)), dz.shape)
                rr = np.abs(R[:, 1:]) - (1e-6 * abs(terminal_current(parts, self.h)) + J_CELL + self._jnoise(z, parts))
                j = np.unravel_index(np.argmax(rr), rr.shape)
                pr = np.abs(R[:, 0]) / s[:, 0]; k = int(np.argmax(pr))
                print("  it %d big %.2e at %s | worst R excess %.2e at %s | Poisson worst %.1e V at %d | chans %s" % (it, big, i, rr[j], j,
                      pr[k], k, [len(c) for c in self.chan] if self.chan is not None else None))
            if self.robust:
                # With the barrier models a current can end where its carrier is nearly absent; there the quasi-Fermi
                # level has to climb many kT to absorb it, which under a global step limit would stall every other
                # unknown. So the step is scaled as a whole by the largest update of the potential and of the
                # quasi-Fermi levels where their carriers are present (density above N_REL of their peak and 1e6
                # m^-3), and the quasi-Fermi levels of absent carriers are then clipped on their own.
                rel = np.stack([parts["n"] > max(1e6, N_REL * parts["n"].max()),
                                parts["p"] > max(1e6, N_REL * parts["p"].max())], axis=1)
                bp = max(np.max(np.abs(dz[:, 0])), np.max(np.abs(dz[:, 1:]) * rel), abs(dV))
                if bp > lim:
                    dz = dz * (lim / bp); dV *= lim / bp
                dz[:, 1:] = np.clip(dz[:, 1:], -lim, lim)
            elif big > lim:
                dz = dz * (lim / big); dV *= lim / big
            z = z + dz
            V = V + dV
            self.V_cc = V
            if self.robust:
                # without generation, the steady-state quasi-Fermi levels lie between the contact Fermi levels; keeping
                # them there stops the level of an absent carrier from running away in the first iterations
                (_, FT), (_, FB) = self.contacts(V)
                z[:, 1:] = np.clip(z[:, 1:], min(FT, FB) - kT, max(FT, FB) + kT)
            # with the barrier models only the residual test above counts (a damped step can be tiny far from the
            # solution)
            if big < tol and not self.robust and not cc:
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
                    n=d["n"], p=d["p"], Ec=ec, Ev=ev, Fn=z[:, 1], Fp=z[:, 2], phi=z[:, 0], R=d["R"],
                    R_srh=float(np.sum(d["srh"] * h)), R_rad=float(np.sum(d["rad"] * h)), R_aug=float(np.sum(d["aug"] * h)),
                    resid=float(np.max(np.abs(res[:, 1:]))))


def terminal_current(d, h):
    """Device current (A/m^2, along +x). Exact identity from the continuity equations: J = Jn(top) + Jp(bottom) + q int R
    = Jp(top) + Jn(bottom) - q int R. The form whose contact currents are carried by minority carriers is used, because
    a majority-carrier current at a contact is the small difference of large drift and diffusion terms. When both
    contacts have the same majority carrier (unipolar devices) that carrier's current is the device current."""
    n, p, Jn, Jp = d["n"], d["p"], d["Jn"], d["Jp"]
    IR = Q * float(np.sum(d["R"] * h)) - float(d.get("Gbt", 0.0))     # band-to-band pairs are generation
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
