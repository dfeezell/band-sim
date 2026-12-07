"""Coherent strain, strained band edges and polarization.

Zinc blende: pseudomorphic growth on (001), biaxial strain; band shifts from the
deformation potentials of VM2001 (hydrostatic ac, av; shear b for the hh/lh splitting).

Wurtzite: pseudomorphic growth on a template whose surface normal makes an angle theta with
[0001] (theta = 0: Ga-polar c-plane, 180: N-polar, 90: nonpolar m/a-plane, otherwise semipolar).
The strain follows A. E. Romanov et al., J. Appl. Phys. 100, 023522 (2006): the in-plane
components of the layer strain equal those of the misfit tensor (template relative to layer),
and the three out-of-plane components relax so that the traction on the free surface is zero.
The total polarization vector (spontaneous + piezoelectric) is projected on the growth normal.
"""
import numpy as np


# --------------------------------------------------------------------------- zinc blende
def zb_strain(mat, a_sub):
    """Biaxial (001) strain of a zinc-blende layer. Returns exx, ezz and the band shifts."""
    exx = (a_sub - mat["a"]) / mat["a"]
    ezz = -2.0 * mat["C12"] / mat["C11"] * exx
    tr = 2 * exx + ezz
    dEc = mat["ac"] * tr
    dEv_h = mat["av"] * tr
    shear = mat["b"] * (ezz - exx)
    return dict(exx=exx, ezz=ezz, dEc=dEc, dEhh=dEv_h - shear, dElh=dEv_h + shear)


# --------------------------------------------------------------------------- wurtzite
def _voigt_wz(m):
    C = np.zeros((6, 6))
    C[0, 0] = C[1, 1] = m["C11"]
    C[0, 1] = C[1, 0] = m["C12"]
    C[0, 2] = C[2, 0] = C[1, 2] = C[2, 1] = m["C13"]
    C[2, 2] = m["C33"]
    C[3, 3] = C[4, 4] = m["C44"]
    C[5, 5] = 0.5 * (m["C11"] - m["C12"])
    return C


_VOIGT = {(0, 0): 0, (1, 1): 1, (2, 2): 2, (1, 2): 3, (2, 1): 3, (0, 2): 4, (2, 0): 4, (0, 1): 5, (1, 0): 5}


def _stress(C6, eps):
    """sigma_ij = C_ijkl eps_kl with the Voigt matrix (engineering shear strains)."""
    v = np.array([eps[0, 0], eps[1, 1], eps[2, 2], 2 * eps[1, 2], 2 * eps[0, 2], 2 * eps[0, 1]])
    s = C6 @ v
    sig = np.empty((3, 3))
    for (i, j), k in _VOIGT.items():
        sig[i, j] = s[k]
    return sig


def wz_normal(theta_deg):
    t = np.radians(theta_deg)
    # crystal frame: 1 = [11-20] (a), 2 = [1-100] (m), 3 = [0001] (c); the normal tilts in the m-c plane
    return np.array([0.0, np.sin(t), np.cos(t)])


def wz_strain(mat, a_sub, c_sub, theta_deg):
    """Strain tensor (crystal frame) of a coherent wurtzite layer on a template of lattice a_sub, c_sub."""
    n = wz_normal(theta_deg)
    e0 = np.diag([(a_sub - mat["a"]) / mat["a"], (a_sub - mat["a"]) / mat["a"], (c_sub - mat["c"]) / mat["c"]])
    C6 = _voigt_wz(mat)
    # eps = e0 + sym(n (x) u); choose u so that sigma . n = 0 (linear in u)
    def eps_of(u):
        return e0 + 0.5 * (np.outer(n, u) + np.outer(u, n))
    base = _stress(C6, eps_of(np.zeros(3))) @ n
    A = np.zeros((3, 3))
    for k in range(3):
        uk = np.zeros(3); uk[k] = 1.0
        A[:, k] = _stress(C6, eps_of(uk)) @ n - base
    u = np.linalg.solve(A, -base)
    return eps_of(u)


def wz_polarization(mat, eps, theta_deg):
    """Spontaneous and piezoelectric polarization (C/m^2) projected on the growth normal."""
    n = wz_normal(theta_deg)
    P_pz = np.array([2 * mat["e15"] * eps[0, 2],
                     2 * mat["e15"] * eps[1, 2],
                     mat["e31"] * (eps[0, 0] + eps[1, 1]) + mat["e33"] * eps[2, 2]])
    P_sp = np.array([0.0, 0.0, mat["Psp"]])
    return float(P_sp @ n), float(P_pz @ n)


def miller_angle(h, k, l, c_over_a):
    """Angle (deg) between the normal of the (h k -h-k l) plane and [0001]."""
    s = np.sqrt(h * h + h * k + k * k)
    if l == 0:
        return 90.0
    t = np.degrees(np.arctan2(2.0 * c_over_a * s, np.sqrt(3.0) * abs(l)))
    return t if l > 0 else 180.0 - t
