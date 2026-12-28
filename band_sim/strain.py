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


# --------------------------------------------------------------------------- group IV (diamond)
def iv_strain(mat, a_sub):
    """Biaxial (001) strain of a Si/Ge/SiGe layer and its band-edge shifts (eV).

    C. G. Van de Walle, PRB 39, 1871 (1989): with tr = 2 exx + ezz and dE = 2 b (ezz - exx),
      heavy hole   av tr - dE/2
      light hole   av tr - d0/2 + dE/4 + (1/2) sqrt(d0^2 + d0 dE + 9/4 dE^2)     (spin-orbit coupled)
      Delta2 (the two [001] valleys)  acX tr + (2/3) Xi_u (ezz - exx)
      Delta4 (the four in-plane ones) acX tr - (1/3) Xi_u (ezz - exx)
      L and Gamma                     hydrostatic only (no splitting for (001) strain)
    Shifts are relative to the unstrained band edges (valence top = Ev,av + d0/3)."""
    exx = (a_sub - mat["a"]) / mat["a"]
    ezz = -2.0 * mat["C12"] / mat["C11"] * exx
    tr = 2 * exx + ezz
    sh = ezz - exx
    dE = 2.0 * mat["b"] * sh
    d0 = mat["d0"]
    return dict(exx=exx, ezz=ezz,
                dEhh=mat["av"] * tr - dE / 2,
                dElh=mat["av"] * tr - d0 / 2 + dE / 4 + 0.5 * np.sqrt(d0 * d0 + d0 * dE + 2.25 * dE * dE),
                dED2=mat["acX"] * tr + 2.0 / 3.0 * mat["XiuX"] * sh,
                dED4=mat["acX"] * tr - 1.0 / 3.0 * mat["XiuX"] * sh,
                dEL=mat["acL"] * tr, dEG=mat["acG"] * tr)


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


def wz_polarization(mat, eps, theta_deg, shear_factor=2.0):
    """Spontaneous and piezoelectric polarization (C/m^2) projected on the growth normal.

    shear_factor = 2 is the textbook form: e15 is a Voigt constant and multiplies the engineering shear strain
    2 eps_xz. shear_factor = 1 reproduces Romanov et al., JAP 100, 023522 (2006), Eq. 14, which writes e15 eps_xz
    (and the SiLENSe-era papers that use it): their zero crossing for InGaN/GaN is ~45 deg instead of ~39 deg."""
    n = wz_normal(theta_deg)
    P_pz = np.array([shear_factor * mat["e15"] * eps[0, 2],
                     shear_factor * mat["e15"] * eps[1, 2],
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


def wz_band_shifts(mat, eps, cb="vm2003"):
    """Strain shifts (eV) of the wurtzite conduction-band edge and the three valence-band edges.

    Conduction band: dEc = acz*ezz + act*(exx + eyy) with acz = a1 + D1, act = a2 + D2 (VM2003). With
    cb = "hydrostatic", one deformation potential a_c = (acz + 2 act)/3 (the same shift under hydrostatic strain)
    multiplies the trace of the strain, so the shift does not depend on the growth plane at a given volume change.
    Valence band: eigenvalues of the 6x6 Chuang-Chang Hamiltonian at k = 0 with strain, relative to the
    unstrained top of the valence band. Returns dict(dEc, dEv=[top, 2nd, 3rd], dEv_top).
    """
    acz, act = mat["a1"] + mat["D1"], mat["a2"] + mat["D2"]
    exx, eyy, ezz = eps[0, 0], eps[1, 1], eps[2, 2]
    if cb == "hydrostatic":
        ac = (acz + 2.0 * act) / 3.0
        dEc = ac * (exx + eyy + ezz)
    else:
        dEc = acz * ezz + act * (exx + eyy)

    top0 = wz_vb_levels(mat, np.zeros((3, 3)))[0]
    lv = wz_vb_levels(mat, eps) - top0
    return dict(dEc=float(dEc), dEv=[float(v) for v in lv], dEv_top=float(lv[0]))


HB2M = 0.0380998          # hbar^2 / 2 m0, eV nm^2


def wz_vb_levels(mat, e, k=None):
    """Valence-band levels (eV, highest first, one per Kramers pair) of the 6x6 Chuang-Chang Hamiltonian
    (S. L. Chuang and C. S. Chang, PRB 54, 2491 (1996)) with strain e (crystal frame: 1 = a, 2 = m, 3 = c) at wave
    vector k (nm^-1, crystal frame; None = 0). Luttinger-like A1..A6 from Vurgaftman and Meyer, JAP 94, 3675 (2003);
    the small linear-in-k term A7 is left out."""
    kx, ky, kz = (0.0, 0.0, 0.0) if k is None else (float(k[0]), float(k[1]), float(k[2]))
    hk = HB2M * 1e0
    d1, d2 = mat["dcr"], mat["dso"] / 3.0
    kt2 = kx * kx + ky * ky
    lam = hk * (mat.get("A1", 0.0) * kz * kz + mat.get("A2", 0.0) * kt2) + mat["D1"] * e[2, 2] + mat["D2"] * (e[0, 0] + e[1, 1])
    th = hk * (mat.get("A3", 0.0) * kz * kz + mat.get("A4", 0.0) * kt2) + mat["D3"] * e[2, 2] + mat["D4"] * (e[0, 0] + e[1, 1])
    kp = kx + 1j * ky
    K = hk * mat.get("A5", 0.0) * kp * kp + mat["D5"] * (e[0, 0] - e[1, 1] + 2j * e[0, 1])
    H = hk * mat.get("A6", 0.0) * kp * kz + mat["D6"] * (e[0, 2] + 1j * e[1, 2])
    F, G, D = d1 + d2 + lam + th, d1 - d2 + lam + th, np.sqrt(2.0) * d2
    Hm = np.array([
        [F, -np.conj(K), -np.conj(H), 0, 0, 0],
        [-K, G, H, 0, 0, D],
        [-H, np.conj(H), lam, 0, D, 0],
        [0, 0, 0, F, -K, H],
        [0, 0, D, -np.conj(K), G, -np.conj(H)],
        [0, D, 0, np.conj(H), -H, lam]], dtype=complex)
    w = np.sort(np.linalg.eigvalsh(Hm))[::-1]
    return w[::2]


def wz_hole_bands(mat, e, theta_deg, e_kin=0.025):
    """The three wurtzite valence bands for a layer grown along the normal tilted theta from [0001]:
    [(E - E_top (eV), m_z, m_d)], highest first (masses in m0), from the 6x6 k.p dispersion with strain.

    The bands are far from parabolic: near k = 0 the top bands anticross within a few meV (unstrained GaN's top
    band is 0.26 m0 along m within 5 meV but ~1.8 m0 beyond). Each mass is therefore the chord mass
    hbar^2 k^2 / (2 dE) at the k where the band has dropped by e_kin (25 meV, the scale of the confinement and
    thermal energies of the holes). m_z is along the growth direction, m_d = sqrt(m1 m2) from the two in-plane
    directions."""
    n = wz_normal(theta_deg)
    d1 = np.array([1.0, 0.0, 0.0])                    # [11-20]: in the growth plane for every tilt in the m-c plane
    d2 = np.cross(n, d1)
    E0 = wz_vb_levels(mat, e)

    def chord(d, i):
        lo, hi = 0.0, 0.5
        while E0[i] - wz_vb_levels(mat, e, hi * d)[i] < e_kin and hi < 20:
            hi *= 2
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if E0[i] - wz_vb_levels(mat, e, mid * d)[i] < e_kin:
                lo = mid
            else:
                hi = mid
        k = 0.5 * (lo + hi)
        return HB2M * k * k / max(E0[i] - wz_vb_levels(mat, e, k * d)[i], 1e-12)

    out = []
    for i in range(3):
        out.append((float(E0[i] - E0[0]), float(chord(n, i)), float(np.sqrt(chord(d1, i) * chord(d2, i)))))
    return out
