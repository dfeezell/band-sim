"""Nonlinear Poisson solver at thermal equilibrium (flat Fermi level, EF = 0).

Finite volumes on the cell mesh of structure.build. Unknown: electrostatic potential phi (V);
a band edge at cell i is E_i - phi_i (eV), with E_i the strained absolute band edge.

  d/dx (eps dphi/dx) = -(rho_free + rho_pol)
  rho_free = q (p - n + Nd+ - Na-)      Fermi-Dirac carriers, incomplete ionization
  rho_pol  = -dP/dx along x             sheet charges at faces where the normal polarization changes

Newton iteration with a tridiagonal Jacobian and step limiting, started from local charge neutrality.
"""
import numpy as np

from .constants import Q, KB_EV, EPS0
from .materials import VACUUM_VM
from .fermi import fd_half, fd_half_deriv

G_D, G_A = 2.0, 4.0
_EXP_MAX = 700.0


def _exp(z):
    return np.exp(np.minimum(z, _EXP_MAX))


def charge(st, phi, qm=None):
    """Free charge density rho (C/m^3) and d rho / d phi for every cell, plus n, p, Nd+, Na-.

    qm: subband terms from quantum.solve_states; inside the quantum regions they replace the classical carriers."""
    kT = KB_EV * st["T"]
    with np.errstate(invalid="ignore", over="ignore"):
        eta_n = (phi[None, :] - st["Ec"]) / kT
        eta_p = (st["Ev"] - phi[None, :]) / kT
        nk = st["Nc"] * fd_half(eta_n)
        pk = st["Nv"] * fd_half(eta_p)
        dn = np.sum(st["Nc"] * fd_half_deriv(eta_n), axis=0) / kT
        dp = -np.sum(st["Nv"] * fd_half_deriv(eta_p), axis=0) / kT
    nk = np.nan_to_num(nk); pk = np.nan_to_num(pk)
    dn = np.nan_to_num(dn); dp = np.nan_to_num(dp)
    n = nk.sum(axis=0)
    p = pk.sum(axis=0)
    if qm:
        from .quantum import apply_terms
        n = n.copy(); p = p.copy()
        apply_terms(qm, phi, kT, n, p, dn, dp)
        for t in qm:                        # per-valley arrays: the quantum density goes to the lowest band
            idx = t["idx"]
            if t["kind"] == "e":
                nk[:, idx] = 0.0
                nk[np.argmin(st["Ec"][:, idx], axis=0), idx] = n[idx]
            else:
                pk[:, idx] = 0.0
                pk[np.argmax(st["Ev"][:, idx], axis=0), idx] = p[idx]
    ec = st["Ec"].min(axis=0)
    ev = st["Ev"].max(axis=0)
    u = G_D * _exp((phi - ec + st["Ed"]) / kT)
    w = G_A * _exp((ev - phi + st["Ea"]) / kT)
    ndp = st["Nd"] / (1 + u)
    nam = st["Na"] / (1 + w)
    with np.errstate(divide="ignore", over="ignore"):
        dndp = -st["Nd"] / (u + 2.0 + 1.0 / u) / kT     # = -Nd u / (1 + u)^2 / kT, overflow-safe
        dnam = st["Na"] / (w + 2.0 + 1.0 / w) / kT
    dndp = np.nan_to_num(dndp); dnam = np.nan_to_num(dnam)
    rho = Q * (p - n + ndp - nam)
    drho = Q * (dp - dn + dndp - dnam)
    return rho, drho, dict(n=n, p=p, nk=nk, pk=pk, Ndp=ndp, Nam=nam)


def neutral_phi(st, idx=None):
    """phi that makes each cell (or the cells in idx) charge neutral, by bisection."""
    sub = st if idx is None else {k: (v[..., idx] if isinstance(v, np.ndarray) and v.shape[-1:] == st["x"].shape else v)
                                  for k, v in st.items()}
    ec = sub["Ec"].min(axis=0)
    ev = sub["Ev"].max(axis=0)
    lo = ev - 1.5
    hi = ec + 1.5
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        rho, _, _ = charge(sub, mid)
        pos = rho > 0          # too few electrons: raise phi (lower the bands)
        lo = np.where(pos, mid, lo)
        hi = np.where(pos, hi, mid)
    return 0.5 * (lo + hi)


def _thomas(a, b, c, d):
    """Solve a tridiagonal system: a sub-diagonal (a[0] unused), b diagonal, c super-diagonal (c[-1] unused)."""
    n = len(b)
    cp = np.empty(n); dp = np.empty(n)
    cp[0] = c[0] / b[0]; dp[0] = d[0] / b[0]
    for i in range(1, n):
        m = b[i] - a[i] * cp[i - 1]
        cp[i] = c[i] / m
        dp[i] = (d[i] - a[i] * dp[i - 1]) / m
    x = np.empty(n)
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


def boundary_values(st):
    """Dirichlet potentials at the top and bottom faces (None for a free / Neumann boundary)."""
    d = st["design"]
    top = d["top_contact"]; bot = d["bottom_contact"]
    first = np.array([0]); last = np.array([len(st["x"]) - 1])
    phiT = phiB = None
    if top.get("type") == "ohmic":
        phiT = float(neutral_phi(st, first)[0])
    elif top.get("type") == "schottky":
        phiT = float(st["Ec"][:, 0].min() - float(top.get("barrier", 1.0)))
    elif top.get("type") == "gate":
        # metal Fermi level at -qVG: vacuum level at the metal surface = EF,m + work function
        phiT = float(VACUUM_VM - float(top.get("workfunction", 4.1)) + float(top.get("voltage", 0.0)))
    if bot.get("type", "ohmic") == "ohmic":
        phiB = float(neutral_phi(st, last)[0])
    elif bot.get("type") == "schottky":
        phiB = float(st["Ec"][:, -1].min() - float(bot.get("barrier", 1.0)))
    return phiT, phiB


def sheet_charges(st, phiT, phiB):
    """Polarization sheet charge (C/m^2) on each face: interior faces and, for free boundaries, the surfaces."""
    Pn = st["Pn"]
    interior = Pn[1:] - Pn[:-1]           # deeper minus shallower (growth is along -x)
    top = Pn[0] if phiT is None else 0.0
    bot = -Pn[-1] if phiB is None else 0.0
    # user-defined fixed sheet charges (q cm^-2) at the top face of each layer
    for k, L in enumerate(st["layers"]):
        s = L.get("sheet", 0.0) * Q * 1e4
        if not s:
            continue
        f = st["first_cell"][k]
        if f == 0:
            top += s if phiT is None else 0.0
        else:
            interior = interior.copy()
            interior[f - 1] += s
    return interior, top, bot


SS_DEFAULTS = dict(enabled=False, model="donor", density=2e13, level=1.65, dit=1e13, cnl=1.0)


def surface_state_params(st, phiT):
    """Surface-state settings of a free top surface, or None when they are off or the top is a contact."""
    ss = st["design"]["top_contact"].get("surface_states") or {}
    if phiT is not None or not ss.get("enabled"):
        return None
    out = {**SS_DEFAULTS, **ss}
    if out["model"] not in ("donor", "acceptor", "dit"):
        out["model"] = "donor"
    return out


def surface_state_charge(st, ss, phi0):
    """Charge (C/m^2) in the surface states at the top face and its derivative d sigma / d phi0.

    Energies are measured down from the conduction-band edge at the surface, Ec,s = Ec0 - phi0, with EF = 0.
      donor:    single level Et = Ec,s - level; positive when empty,   sigma = +q Nss / (1 + exp((EF - Et)/kT))
      acceptor: single level Et = Ec,s - level; negative when filled,  sigma = -q Nss / (1 + exp((Et - EF)/kT))
      dit:      uniform density Dit (cm^-2 eV^-1) across the gap with a charge neutrality level
                E0 = Ec,s - cnl; states above E0 are acceptor-like, below donor-like:
                sigma = q Dit (E0 - EF), with EF clipped to the gap at the surface (the states end at the band edges).
    """
    kT = KB_EV * st["T"]
    ec0 = float(st["Ec"][:, 0].min())
    ev0 = float(st["Ev"][:, 0].max())
    if ss["model"] in ("donor", "acceptor"):
        N = float(ss["density"]) * 1e4 * Q
        z = (phi0 - ec0 + float(ss["level"])) / kT          # (EF - Et) / kT
        z = float(np.clip(z, -_EXP_MAX, _EXP_MAX))
        if ss["model"] == "donor":
            f = 1.0 / (1.0 + np.exp(z))                    # empty (ionized) fraction
            return N * f, -N * f * (1 - f) / kT, f
        f = 1.0 / (1.0 + np.exp(-z))                       # filled (ionized) fraction
        return -N * f, -N * f * (1 - f) / kT, f
    D = float(ss["dit"]) * 1e4 * Q                         # C m^-2 eV^-1
    ecs, evs = ec0 - phi0, ev0 - phi0
    e0 = ecs - float(ss["cnl"])
    if evs < 0.0 < ecs:
        return D * e0, -D, None
    ef = ecs if ecs <= 0.0 else evs                        # EF outside the gap: all states filled or empty
    return D * (e0 - ef), 0.0, None


def _neutral_shift(st, phi, h, sig_cell, qm, ss):
    """Uniform potential shift that makes a floating structure neutral as a whole (bisection; the total charge
    falls monotonically as phi rises)."""
    def total(c):
        q = float(np.sum(h * charge(st, phi + c, qm)[0]) + np.sum(sig_cell))
        if ss is not None:
            q += surface_state_charge(st, ss, phi[0] + c)[0]
        return q
    lo, hi = -6.0, 6.0
    if total(lo) <= 0 or total(hi) >= 0:
        return 0.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if total(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def solve(st, phi0=None, tol=1e-9, max_iter=200, qm=None):
    x = st["x"] * 1e-9
    h = st["h"] * 1e-9
    n = len(x)
    eps = st["eps"] * EPS0
    dface = x[1:] - x[:-1]
    # harmonic mean of eps over the two half cells
    epsf = dface / (0.5 * h[:-1] / eps[:-1] + 0.5 * h[1:] / eps[1:])
    gf = epsf / dface                       # face conductance
    phiT, phiB = boundary_values(st)
    sig_int, sig_top, sig_bot = sheet_charges(st, phiT, phiB)
    sig_cell = np.zeros(n)
    sig_cell[:-1] += 0.5 * sig_int
    sig_cell[1:] += 0.5 * sig_int
    sig_cell[0] += sig_top + float(st["design"]["top_contact"].get("charge", 0.0) or 0.0) * Q * 1e4 * (phiT is None)
    sig_cell[-1] += sig_bot
    ss = surface_state_params(st, phiT)
    gT = eps[0] / (0.5 * h[0]) if phiT is not None else 0.0
    gB = eps[-1] / (0.5 * h[-1]) if phiB is not None else 0.0

    phi = neutral_phi(st) if phi0 is None else phi0.copy()
    converged = False
    it = 0
    vlim = 10 * KB_EV * st["T"] + 0.25
    for it in range(1, max_iter + 1):
        rho, drho, _ = charge(st, phi, qm)
        R = h * rho + sig_cell
        dss = 0.0
        if ss is not None:
            sss, dss, _ = surface_state_charge(st, ss, phi[0])
            R[0] += sss
        R[:-1] += gf * (phi[1:] - phi[:-1])
        R[1:] -= gf * (phi[1:] - phi[:-1])
        if phiT is not None:
            R[0] -= gT * (phi[0] - phiT)
        if phiB is not None:
            R[-1] -= gB * (phi[-1] - phiB)
        diag = h * drho
        diag[0] += dss
        diag[:-1] -= gf
        diag[1:] -= gf
        diag[0] -= gT
        diag[-1] -= gB
        sub = np.zeros(n); sup = np.zeros(n)
        sub[1:] = gf
        sup[:-1] = gf
        floating = phiT is None and phiB is None
        if floating:
            # floating structure (no contact): the Jacobian is nearly singular along a uniform shift of phi. Regularize
            # it, and fix the uniform level separately below by global charge neutrality.
            diag = diag - 1e-6 * float(np.mean(gf))
        dphi = _thomas(sub, diag, sup, -R)
        big = np.max(np.abs(dphi))
        dfull = dphi
        if big > vlim:
            dphi = np.clip(dphi, -vlim, vlim)
        if (ss is not None or (big > vlim and it > 25)) and big > tol:
            # surface states make the top-cell charge a steep Fermi step, and clipped steps that have not settled after
            # 25 iterations (deep acceptors frozen out at low T) can cycle between two states: backtrack on the residual
            def resid(ph):
                rr = h * charge(st, ph, qm)[0] + sig_cell
                if ss is not None:
                    rr[0] += surface_state_charge(st, ss, ph[0])[0]
                rr[:-1] += gf * (ph[1:] - ph[:-1])
                rr[1:] -= gf * (ph[1:] - ph[:-1])
                if phiT is not None:
                    rr[0] -= gT * (ph[0] - phiT)
                if phiB is not None:
                    rr[-1] -= gB * (ph[-1] - phiB)
                return np.linalg.norm(rr)
            r0 = np.linalg.norm(R)
            # the clipped step first; if no fraction of it lowers the residual (clipping can turn the Newton step
            # away from a descent direction), the whole Newton step scaled down to the step limit
            cands = [dphi] + ([dfull * (vlim / big)] if big > vlim else [])
            for c in cands:
                lam = 1.0
                for _ in range(30):
                    if resid(phi + lam * c) < r0:
                        break
                    lam *= 0.5
                if lam > 1e-6:
                    break
            dphi = lam * c
        phi = phi + dphi
        if floating:
            shift = _neutral_shift(st, phi, h, sig_cell, qm, ss)
            phi = phi + shift
            big = max(big, abs(shift))
        if big < tol:
            converged = True
            break
    rho, drho, car = charge(st, phi, qm)
    if ss is not None:
        sss, _, occ = surface_state_charge(st, ss, phi[0])
        car["surface_states"] = dict(model=ss["model"], sigma=sss, occupancy=occ)
    return dict(phi=phi, converged=converged, iterations=it, phiT=phiT, phiB=phiB,
                sig_int=sig_int, sig_top=sig_top, sig_bot=sig_bot, gf=gf, **car)
