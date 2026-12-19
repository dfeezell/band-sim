"""Schrodinger-Poisson: quantized electron and hole states in quantum regions (thermal equilibrium).

Inside each quantum region the carrier density is the sum over the subbands of a 1D effective-mass Schrodinger
equation (BenDaniel-Duke boundary conditions, position-dependent mass), each subband filled as a 2D electron or
hole gas:

    -hbar^2/2 d/dx (1/m_z(x) dpsi/dx) + V(x) psi = E psi,     psi = 0 at the two edges of the region
    n(x) = sum_i |psi_i(x)|^2  m_d(x) kT / (pi hbar^2)  ln(1 + exp((E_F - E_i)/kT))

m_z is the mass along the growth direction (x) and m_d the in-plane density-of-states mass of the valley (times the
number of equivalent valleys; spin is in the formula). Outside the regions the carriers stay classical (3D
Fermi-Dirac), as before.

Self-consistency uses the predictor-corrector scheme of Trellakis et al., J. Appl. Phys. 81, 7880 (1997): between
two Schrodinger solves, the Poisson Newton iteration lets each subband follow the local potential change,
E_i -> E_i - (phi - phi_ref), so the density responds to phi and the outer loop converges in a few steps.

Valleys along x for (001) cubic growth: X splits into the valley along x (m_z = m_l, in-plane m_t, 1 valley in
III-V's (X points), 2 in Si/Ge (Delta)) and the in-plane valleys (m_z = m_t, in-plane sqrt(m_l m_t), 2 or 4);
the four L valleys share m_z = 3 m_l m_t / (m_t + 2 m_l) and in-plane mass sqrt(m_t (m_t + 2 m_l) / 3).
Wurtzite and Gamma valleys are taken isotropic. Holes: heavy and light holes with their masses along [001]
(1/(g1 - 2 g2), 1/(g1 + 2 g2)) and the in-plane DOS mass of the band; one hole band for the nitrides
(no valence-band mixing: no k.p).
"""
import numpy as np


from .constants import KB_EV

HB2M = 0.0380998          # hbar^2 / (2 m0), eV nm^2
DOS2D = 4.17675e18        # m0 q / (pi hbar^2): 2D DOS per unit mass, m^-2 eV^-1 (spin included)
MARGIN = 30.0             # nm of each side of a heterointerface in the automatic quantum region
MAX_CELLS = 1500
NC1 = 2.50938e25           # m^-3: 2 (m0 kT / 2 pi hbar^2)^1.5 at 300 K (effective DOS for unit mass)
BLEND = 2.0               # nm: densities of two neighbouring regions are blended over this distance each side of the cut
PAD = 6.0                 # nm of padding beyond each artificial region edge (solved, its density not used)
SNAP = 10.0               # nm: a region this close to the surface or the substrate is extended to it
H_QUANTUM = 0.2           # nm: largest cell inside a quantum region (resolves heavy holes at 300 K; see the audit)
STATE_CUT = 25.0          # subbands up to 25 kT above E_F (and above the lowest band edge) are counted; continuum above classical

QDEFAULTS = dict(enabled=False, region="auto", x0=None, x1=None, margin=MARGIN, electrons=True, holes=True, hole_kp=False)

E_NAMES = {"G": "Γ", "Xz": "X (along x)", "Xp": "X (in plane)", "L": "L", "c": "c"}
DIA_NAMES = {"Xz": "Δ2", "Xp": "Δ4"}


def settings(design):
    q = (design.get("quantum") or {})
    out = {**QDEFAULTS, **q}
    return out


def _cell_bands(m):
    """Electron and hole bands of one cell for the Schrodinger solver: {label: (E, m_z, m_d)}."""
    el, ho = {}, {}
    cr = m["crystal"]
    vm = m.get("valley_masses") or {}
    if cr == "amorph":
        return None, None
    for v in m["valleys"]:
        nm, E, mm = v["name"], v["E"], v["m"]
        if nm in ("Γ",):
            el["G"] = (E, mm, mm)
        elif nm == "L":
            ml, mt = vm.get("Ll", 1.6), vm.get("Lt", 0.08)
            el["L"] = (E, 3 * ml * mt / (mt + 2 * ml), 4 * np.sqrt(mt * (mt + 2 * ml) / 3))
        elif nm in ("X", "Δ2", "Δ4"):
            ml, mt = vm.get("Xl", 1.0), vm.get("Xt", 0.2)
            gz, gp = (2, 4) if cr == "dia" else (1, 2)
            if nm in ("X", "Δ2"):
                el["Xz"] = (E, ml, gz * mt)
            if nm in ("X", "Δ4"):
                el["Xp"] = (E, mt, gp * np.sqrt(ml * mt))
    kp = m.get("kp_holes")
    if kp:                                      # nitrides with k.p hole masses: three bands, DOS already matched
        top = m["holes"][0]["E"]
        for lab, (dE, mz, md) in zip(("hh", "lh", "ch"), kp):
            ho[lab] = (top + dE, mz, md)
    for h in ([] if kp else m["holes"]):
        nm, E, mm = h["name"], h["E"], h["m"]
        if nm in ("hh", "h"):
            ho["hh"] = (E, m.get("mhh_z", mm), mm)
        elif nm == "lh":
            ho["lh"] = (E, m.get("mlh_z", mm), mm)
    # In-plane DOS masses scaled so that a wide region recovers the classical 3D density of states of each valley
    # or hole band exactly (3D limit of the subband sum: N ~ sum m_d sqrt(m_z) = m_dos^(3/2)); otherwise the density
    # would jump at the edge of a quantum region.
    for bands, src in ((el, m["valleys"]), (ho, [] if kp else m["holes"])):
        for v in src:
            keys = _KEYS.get(v["name"], ())
            keys = [k for k in keys if k in bands]
            tot = sum(bands[k][2] * np.sqrt(bands[k][1]) for k in keys)
            if tot > 0:
                f = v["m"] ** 1.5 / tot
                for k in keys:
                    E_, mz_, md_ = bands[k]
                    bands[k] = (E_, mz_, md_ * f)
    return el, ho


_KEYS = {"Γ": ("G",), "L": ("L",), "X": ("Xz", "Xp"), "Δ2": ("Xz",), "Δ4": ("Xp",), "hh": ("hh",), "h": ("hh",), "lh": ("lh",)}


def regions(st, q):
    """Quantum regions as (first cell, last cell) index pairs."""
    xf = np.concatenate([[0.0], np.cumsum(st["h"])])
    xc = st["x"]
    total = st["total"]
    wins = []
    if q.get("region") == "manual" and q.get("x0") is not None and q.get("x1") is not None:
        a, b = sorted((float(q["x0"]), float(q["x1"])))
        wins = [[max(0.0, a), min(total, b)]]
    else:
        M = float(q.get("margin") or MARGIN)
        L = st["layers"]
        nL = len(L)
        ec = np.array([l["mid"]["Ec"] for l in L]); ev = np.array([l["mid"]["Ev"] for l in L])
        rel = [abs(ec[k + 1] - ec[k]) > 0.05 or abs(ev[k + 1] - ev[k]) > 0.05 for k in range(nL - 1)]
        # Heterointerfaces split the stack into slabs (one or more layers: an interface that only changes doping, or
        # composition a little, is not a cut). Each window reaches M nm from its interface into the slabs on both
        # sides, or half way across a slab between two heterointerfaces (all of the way to the surface or the
        # substrate). A slab between two heterointerfaces that is a quantum well (lowest E_c or highest E_v below /
        # above both outer neighbours) up to 50 nm wide, or thin (coupled wells), joins the two windows into one.
        ks = [k for k in range(nL - 1) if rel[k]]
        joint = set()                            # index j: the slab between heterointerfaces ks[j-1] and ks[j]
        for j in range(1, len(ks)):
            a_, b_ = ks[j - 1] + 1, ks[j]        # layers of the slab
            t = L[b_]["end"] - L[a_]["start"]
            lo_c, hi_v = ec[a_:b_ + 1].min(), ev[a_:b_ + 1].max()
            well = ((lo_c < ec[a_ - 1] - 0.05 and lo_c < ec[b_ + 1] - 0.05) or
                    (hi_v > ev[a_ - 1] + 0.05 and hi_v > ev[b_ + 1] + 0.05))
            if (well and t <= 50.0) or (t <= 5.0 and t / 2 <= M):
                joint.add(j)
        for j, k in enumerate(ks):
            x = L[k]["end"]
            up = min(M, (x - L[ks[j - 1]]["end"]) / 2) if j > 0 else min(M, x)
            dn = min(M, (L[ks[j + 1]]["end"] - x) / 2) if j + 1 < len(ks) else min(M, total - x)
            if j in joint:
                up = (x - L[ks[j - 1]]["end"]) / 2       # a quantum well: always whole inside one region
            if j + 1 in joint:
                dn = (L[ks[j + 1]]["end"] - x) / 2
            wins.append([x - up, x + dn, j])
        # a Schottky contact or a free surface bends the bands and can hold an accumulation or inversion layer right
        # at the surface (holes under a high barrier on narrow-gap InGaAs): a window there too
        top = (st["design"].get("top_contact") or {}).get("type", "ohmic")
        first = L[ks[0]]["end"] if ks else total
        if top in ("schottky", "free") and (not ks or first > M):
            wins.append([0.0, min(M, first - M if ks else total), -1])
    wins.sort()
    merged = []
    for w in wins:
        if merged and (w[0] < merged[-1][1] - 1e-9 or (abs(w[0] - merged[-1][1]) < 1e-9 and
                                                       (len(w) < 3 or w[2] in joint))):
            merged[-1][1] = max(merged[-1][1], w[1])
        else:
            merged.append(list(w))
    merged = [(max(0.0, a[0]), min(total, a[1])) for a in merged]
    if q.get("region") != "manual":
        # a window that stops a few nm short of the surface or the substrate leaves a thin classical slab, where
        # carriers held at the surface (polarization charge, Fermi pinning) would be cut off: extend it to the end
        if merged and merged[0][0] < SNAP:
            merged[0] = (0.0, merged[0][1])
        if merged and merged[-1][1] > total - SNAP:
            merged[-1] = (merged[-1][0], total)
    out = []
    for a, b in merged:
        idx = np.nonzero((xc >= a) & (xc <= b))[0]
        if len(idx) >= 5:
            out.append((int(idx[0]), int(idx[-1])))
    return out


def region_intervals(st, q):
    """Quantum regions as depth intervals (a, b, h_max) in nm, for refining the mesh before the real solve: cells of
    H_QUANTUM, or coarser in a long region so that it stays below about MAX_CELLS cells (up to 0.5 nm)."""
    out = []
    for i, j in regions(st, q):
        a, b = float(st["x"][i] - st["h"][i] / 2), float(st["x"][j] + st["h"][j] / 2)
        out.append((a, b, min(0.5, max(H_QUANTUM, (b - a) / (0.85 * MAX_CELLS)))))
    return out


def _band_arrays(st, i0, i1, kind):
    """Per-label potential edge E(x), m_z(x), m_d(x) over cells i0..i1, and the labels present."""
    mats = st["mats"][i0:i1 + 1]
    per = [(_cell_bands(m)[0 if kind == "e" else 1], m) for m in mats]
    labels = []
    for b, _ in per:
        for k in (b or {}):
            if k not in labels:
                labels.append(k)
    out = {}
    for lab in labels:
        E = np.empty(len(per)); mz = np.empty(len(per)); md = np.zeros(len(per))
        for j, (b, m) in enumerate(per):
            if b and lab in b:
                E[j], mz[j], md[j] = b[lab]
            elif b is None:                     # insulator: its own band edge, a barrier for every valley
                E[j] = m["Ec"] if kind == "e" else m["Ev"]
                mz[j] = 0.5 if kind == "e" else 1.0
            else:                               # this valley does not exist here: a high barrier
                E[j] = (min(v["E"] for v in m["valleys"]) + 3.0) if kind == "e" else (max(h["E"] for h in m["holes"]) - 3.0)
                mz[j] = 0.5
        out[lab] = (E, mz, md)
    return out


def eigenstates(V, mz, h, signed=False, walls=(True, True)):
    """All eigenstates of the 1D Hamiltonian on a cell mesh (V eV, mz in m0, cell widths h nm).

    Finite volumes; hard walls (psi = 0) at the outer faces, or zero slope (Neumann) where walls[k] is False. Returns energies (ascending) and psi^2 (nm^-1) on the cells,
    normalized so that sum psi^2 h = 1. With signed=True, returns psi (nm^-1/2) instead of psi^2."""
    n = len(V)
    d = 0.5 * (h[:-1] + h[1:])
    minv = 0.5 * (1.0 / mz[:-1] + 1.0 / mz[1:])          # 1/m on faces (average of the inverse masses)
    cf = HB2M * minv / d
    cw0 = HB2M / mz[0] / (0.5 * h[0])
    cw1 = HB2M / mz[-1] / (0.5 * h[-1])
    diag = V.astype(float).copy()
    diag[:-1] += cf / h[:-1]
    diag[1:] += cf / h[1:]
    if walls[0]:
        diag[0] += cw0 / h[0]
    if walls[1]:
        diag[-1] += cw1 / h[-1]
    off = -cf / np.sqrt(h[:-1] * h[1:])
    H = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
    w, v = np.linalg.eigh(H)
    psi = v / np.sqrt(h)[:, None]                       # columns: states
    return w, (psi.T if signed else (psi ** 2).T)


def solve_states(st, phi, regs, q):
    """Subbands of every quantum region at potential phi. Returns the density terms and the state list."""
    kT = KB_EV * st["T"]
    terms, shown = [], []
    ncell = len(st["x"])
    # Which regions quantize each carrier kind: those with a well for it or carriers near E_F, and also their direct
    # neighbours across an artificial cut. Otherwise the bound states' tunnelling tails, which reach past the cut,
    # would be blended into the neighbour's classical density there, which can be many decades lower: a jump.
    want = {}
    for kind in ("e", "h"):
        for ri, (c0, c1) in enumerate(regs):
            arrs = _band_arrays(st, c0, c1, kind)
            if not arrs:
                want[ri, kind] = None
                continue
            ph = phi[c0:c1 + 1]
            vm = min(float(np.min((E - ph if kind == "e" else ph - E)[md > 0])) if np.any(md > 0) else np.inf
                     for E, mz, md in arrs.values())
            wl = _well_layers(st, kind) & set(int(v) for v in st["layer"][c0:c1 + 1])
            want[ri, kind] = bool(wl) or vm <= 20 * kT
    def quantize(ri, kind):
        if want.get((ri, kind)) is None:
            return False
        if want[ri, kind]:
            return True
        for rj in (ri - 1, ri + 1):
            if 0 <= rj < len(regs) and want.get((rj, kind)):
                a_, b_ = (regs[rj][1], regs[ri][0]) if rj < ri else (regs[ri][1], regs[rj][0])
                if b_ - a_ <= 2:
                    return True                  # the two regions meet at an artificial cut
        return False
    for ri, (c0, c1) in enumerate(regs):
        # Solve on the region padded by PAD nm at each artificial edge, and use the density of the core only. An
        # artificial wall in a strong field is a barrier the carriers pile up against (or are pushed away from); the
        # padding moves that error outside the cells whose density is used, so neighbouring regions join smoothly.
        i0, i1 = c0, c1
        while i0 > 0 and st["mats"][i0 - 1]["crystal"] != "amorph" and st["x"][c0] - st["x"][i0 - 1] <= PAD:
            i0 -= 1
        while i1 < ncell - 1 and st["mats"][i1 + 1]["crystal"] != "amorph" and st["x"][i1 + 1] - st["x"][c1] <= PAD:
            i1 += 1
        idx = np.arange(i0, i1 + 1)
        core = (idx >= c0) & (idx <= c1)
        # At an artificial edge the quantum density is blended over BLEND nm on each side with what lies beyond:
        # the neighbouring region's quantum density, or the classical density outside the regions (weights add up
        # to one), so the carrier density stays continuous across the cut.
        wgt = core.astype(float)
        xc = st["x"][idx]
        if c0 > 0 and st["mats"][c0 - 1]["crystal"] != "amorph":       # artificial top edge
            s_ = xc - (st["x"][c0] - st["h"][c0] / 2)
            wgt = np.where(np.abs(s_) < BLEND, np.clip(0.5 + s_ / (2 * BLEND), 0, 1), wgt)
        if c1 < ncell - 1 and st["mats"][c1 + 1]["crystal"] != "amorph":   # artificial bottom edge
            s_ = (st["x"][c1] + st["h"][c1] / 2) - xc
            wgt = np.where(np.abs(s_) < BLEND, np.clip(0.5 + s_ / (2 * BLEND), 0, 1), wgt)
        use = wgt > 0
        h = st["h"][idx]
        ph = phi[idx]
        dia = any(m["crystal"] == "dia" for m in st["mats"][c0:c1 + 1])
        # real walls: a free surface, a Schottky contact or an insulator. An ohmic contact (the top one when it is
        # ohmic, the substrate side always) is open: carriers pass into the metal, so a hard wall there would deplete
        # the first nanometres artificially; it is treated like an artificial edge (averaged walls, no blending).
        top_ohmic = (st["design"].get("top_contact") or {}).get("type", "ohmic") == "ohmic"
        real_top = (i0 == 0 and not top_ohmic) or (i0 > 0 and st["mats"][i0 - 1]["crystal"] == "amorph")
        real_bot = i1 < ncell - 1 and st["mats"][i1 + 1]["crystal"] == "amorph"
        for kind in ("e", "h"):
            if (kind == "e" and not q.get("electrons", True)) or (kind == "h" and not q.get("holes", True)):
                continue
            arrs = _band_arrays(st, i0, i1, kind)
            if not arrs:
                continue
            # local band edges relative to E_F; hole energies counted downward (positive into the valence band)
            Vs = {lab: ((E - ph) if kind == "e" else -(E - ph)) for lab, (E, mz, md) in arrs.items()}
            vmin = min(float(np.min(V[core & (arrs[lab][2] > 0)])) if np.any(core & (arrs[lab][2] > 0)) else np.inf for lab, V in Vs.items())
            wells_here = _well_layers(st, kind) & set(int(v) for v in st["layer"][idx[core]])
            if not quantize(ri, kind):
                continue                         # no well and no carriers of this kind here: nothing to quantize
            terms.append(dict(kind=kind, idx=idx[use], cover=wgt[use]))      # share of the classical density replaced
            for lab, (E, mz, md) in arrs.items():
                if not np.any(md > 0):
                    continue
                V = Vs[lab]
                Nv = NC1 * (st["T"] / 300.0) ** 1.5 * md * np.sqrt(mz)                 # 3D effective DOS of this valley, m^-3
                if not np.any(core & (md > 0)) or float(np.min(V[core & (md > 0)])) > vmin + max(0.3, 12 * kT):
                    # a valley far above the lowest one: classical (Boltzmann) density, as outside the region
                    terms.append(dict(kind=kind, idx=idx[use], tail=Nv[use] * wgt[use], V0=V[use].copy(), Q=np.ones(int(use.sum())),
                                      phiref=ph[use].copy()))
                    continue
                w, psi = eigenstates(V, mz, h, signed=True)
                psi2 = psi ** 2
                # Density: at an artificial edge of the region (not the surface or an insulator), average the
                # subbands of a hard wall (psi = 0) and of a zero-slope wall. For a flat band edge the two sets give
                # sin^2 and cos^2 standing waves that add up to the uniform bulk density, so a region that ends in a
                # doped layer shows no artificial dip at its edge; states bound inside the region are the same in
                # both sets.
                sets = [(w, psi2, 1.0)]
                if not (real_top and real_bot):
                    w2, p22 = eigenstates(V, mz, h, walls=(real_top, real_bot))
                    sets = [(w, psi2, 0.5), (w2, p22, 0.5)]
                # subbands up to E_F + 15 kT, and always the lowest three: when every level starts above that cutoff
                # (low temperature, levels pushed up by confinement) they must still be able to move down to E_F
                # every subband up to 15 kT above E_F and up to 15 kT above this valley's lowest edge in the region:
                # far below E_F (a well deep in a depletion region) the well's own bound states still all count as
                # subbands, so the classical continuum below only starts where it is a negligible share
                vlo = float(np.min(V[core & (md > 0)]))
                ecut = max(STATE_CUT * kT, vlo + STATE_CUT * kT, float(w[min(2, len(w) - 1)]) + 1e-9)
                for ws, ps2, wt in sets:
                    keep = np.nonzero(ws < ecut)[0]
                    A = wt * ps2[keep] * 1e9 * (md * DOS2D * kT)[None, :]      # m^-3 per unit of ln(1+e^eta)
                    if len(keep):
                        terms.append(dict(kind=kind, idx=idx[use], A=A[:, use] * wgt[use][None, :], E=ws[keep], phiref=ph[use].copy()))
                # carriers above the cutoff (the continuum far above E_F): classical, Boltzmann density of the part
                # of the band above the cutoff energy. It matters only where the band edge itself is far from E_F
                # (depleted barriers), where it keeps the density continuous with the classical one outside.
                u = np.maximum(ecut - V[use], 0.0) / kT
                Qu = erfc(np.sqrt(u)) + 2.0 * np.sqrt(u / np.pi) * np.exp(-u)            # Gamma(3/2, u) / Gamma(3/2)
                terms.append(dict(kind=kind, idx=idx[use], tail=Nv[use] * wgt[use], V0=V[use].copy(), Q=Qu, phiref=ph[use].copy()))
                # bound states for display: below both region edges, in the lowest valleys only
                if float(np.min(V[core & (md > 0)])) > vmin + 0.1:
                    continue
                dens_all = (psi2 * (h * md * DOS2D * kT)[None, :]).sum(axis=1) * np.logaddexp(0.0, -w / kT) * 1e-4
                bound = _confined(w, psi2, V, h, real_top, real_bot,
                                  st["layer"][idx], wells=wells_here, dens=dens_all, core=core)
                name = (DIA_NAMES.get(lab) if dia else None) or E_NAMES.get(lab, lab)
                quasi = _quasi_bound(V, mz, h, real_top, real_bot, st["layer"][idx], wells_here,
                                     {int(st["layer"][idx][int(np.argmax(psi2[s_]))]) for s_ in bound})
                for j, s in enumerate(bound):
                    occ = np.logaddexp(0.0, -w[s] / kT)
                    dens = float(np.sum(psi2[s] * h * 1e-9 * 1e9 * md * DOS2D * kT * occ)) * 1e-4      # cm^-2
                    p2 = psi2[s]
                    shown.append(dict(region=ri, kind=kind, band=lab, valley=name, index=j + 1,
                                      E=float(w[s] if kind == "e" else -w[s]),
                                      density=dens, centroid=float(np.sum(p2 * h * st["x"][idx])),
                                      cells=idx, psi=psi[s]))
                xa, xb = st["x"][c0] - st["h"][c0] / 2, st["x"][c1] + st["h"][c1] / 2
                for L, (Eq, pq) in quasi.items():
                    p2 = pq ** 2
                    if not xa <= float(np.sum(p2 * h * st["x"][idx])) <= xb:
                        continue                 # a resonance of the padding: the neighbouring region shows it
                    shown.append(dict(region=ri, kind=kind, band=lab, valley=name, index=1, quasi=True,
                                      E=float(Eq if kind == "e" else -Eq), density=0.0,
                                      centroid=float(np.sum(p2 * h * st["x"][idx])), cells=idx, psi=pq))
    return terms, shown


def _quasi_bound(V, mz, h, wall_top, wall_bot, layer, wells, have):
    """Lowest quasi-bound state of each well layer that has no bound state shown (display only).

    In a strong field the level of a well can lie above the far side of a thin barrier: the electron tunnels out, and
    in the finite region the resonance mixes with the states beyond, so no single eigenstate sits in the well. For the
    plot and the e1-h1 transition the barrier is held at its peak beyond the peak (V replaced by its running maximum
    going away from the well), which isolates the resonance; its energy and envelope are those of the well state."""
    out = {}
    if len(wells) != 1:
        return out                         # superlattices and coupled wells (one region, many wells): minibands, not this
    for L in sorted(wells):
        if L in have:
            continue
        cells = np.flatnonzero(layer == L)
        if not len(cells):
            continue
        a, b = int(cells[0]), int(cells[-1])
        Vc = V.copy()
        Vc[b + 1:] = np.maximum.accumulate(V[b + 1:]) if b + 1 < len(V) else Vc[b + 1:]
        Vc[:a] = np.maximum.accumulate(V[:a][::-1])[::-1] if a > 0 else Vc[:a]
        top = min(Vc[0] if a > 0 else np.inf, Vc[-1] if b + 1 < len(V) else np.inf)
        if not np.isfinite(top) or top - float(V[a:b + 1].min()) < 0.02:
            continue
        w, ps = eigenstates(Vc, mz, h, signed=True)
        for s in range(min(len(w), 6)):
            if w[s] >= top:
                break
            p2 = ps[s] ** 2 * h
            if p2[a:b + 1].sum() > 0.3:                  # held in this well (not a state of another layer)
                out[L] = (float(w[s]), ps[s])
                break
    return out


def _well_layers(st, kind):
    """Layers that are quantum wells for electrons (kind 'e') or holes ('h'): band edge beyond both neighbours."""
    L = st["layers"]
    out = set()
    for li in range(1, len(L) - 1):
        a, m, b = L[li - 1]["mid"], L[li]["mid"], L[li + 1]["mid"]
        if kind == "e" and m["Ec"] < min(a["Ec"], b["Ec"]) - 0.02:
            out.add(li)
        if kind == "h" and m["Ev"] > max(a["Ev"], b["Ev"]) + 0.02:
            out.add(li)
    return out


def _confined(w, psi2, V, h, wall_top, wall_bot, layer, per_layer=2, total=4, wells=None, dens=None, core=None):
    """Indices of the states held by the potential itself, not by the artificial walls of the region.

    At the state's energy, the classically allowed zone (V < E) that holds most of its probability must not touch
    an artificial wall (a region edge that is neither the top surface nor an insulator). Quasi-bound states of a
    well in a strong field (resonances) count as confined. At most `per_layer` states per layer and `total` per region, lowest first."""
    n = len(V)
    out, count = [], {}
    vmax = float(np.max(V))
    for s in range(len(w)):
        if w[s] >= vmax:
            break                              # above every barrier of the region: not bound (and mesh-scale states)
        allowed = V < w[s] + 0.01          # small bumps (< 10 meV) do not split a zone
        if not allowed.any():
            continue
        # contiguous allowed zones and their probabilities
        edges = np.flatnonzero(np.diff(np.concatenate([[0], allowed.astype(int), [0]])))
        starts, ends = edges[0::2], edges[1::2]                     # [start, end) cell ranges
        pw = psi2[s] * h
        probs = [pw[a:b].sum() for a, b in zip(starts, ends)]
        z = int(np.argmax(probs))
        a, b = starts[z], ends[z]
        if (a == 0 and not wall_top) or (b == n and not wall_bot):
            continue
        # spread up to an artificial wall (a bulk-like state boxed in by the region): not a bound state
        xs = np.cumsum(h) - h / 2
        edge = 0.15 * xs[-1]
        near = np.zeros(n, dtype=bool)
        if not wall_top:
            near |= xs < edge
        if not wall_bot:
            near |= xs > xs[-1] - edge
        if wells:
            near &= ~np.isin(layer, list(wells))    # a well layer next to the region edge is not "near the wall"
        if pw[near].sum() > 0.1:
            continue
        k = int((a + b - 1) // 2)
        if core is not None and (not core[int(np.argmax(pw))] or
                                 not core[int(np.clip(np.searchsorted(xs, np.sum(pw * xs) / pw.sum()), 0, n - 1))]):
            continue                         # a state of the padding (a neighbouring region's well): shown there
        L = int(layer[int(a + np.argmax(pw[a:b]))])
        if wells and L not in wells:
            continue                         # in a region with quantum wells, show only the states of the wells
        if not wells and dens is not None and dens[s] < 1e7:
            continue                         # elsewhere (2DEG channels, inversion layers) only states holding carriers
        if count.get(L, 0) >= per_layer:
            continue
        count[L] = count.get(L, 0) + 1
        out.append(s)
        if len(out) >= total:
            break
    return out


def apply_terms(terms, phi, kT, n, p, dn, dp):
    """Replace the classical densities in the quantum regions (in place). n, p, dn, dp: cell arrays."""
    cov = {"e": np.zeros(len(n)), "h": np.zeros(len(n))}
    for t in terms:                     # first remove the share of the classical density the regions replace ...
        if "cover" in t:
            cov[t["kind"]][t["idx"]] += t["cover"]
    ke, kh = 1.0 - np.minimum(cov["e"], 1.0), 1.0 - np.minimum(cov["h"], 1.0)
    n *= ke; dn *= ke; p *= kh; dp *= kh
    for t in terms:                     # ... then add the subbands and tails
        if "cover" in t:
            continue
        idx = t["idx"]
        d = phi[idx] - t["phiref"]
        if "tail" in t:
            # Boltzmann tail above the cutoff; the cutoff moves with the subbands (by -d), so Q stays fixed
            v = t["tail"] * t["Q"] * np.exp(np.minimum(-(t["V0"] - (d if t["kind"] == "e" else -d)) / kT, 700.0))
            if t["kind"] == "e":
                n[idx] += v; dn[idx] += v / kT
            else:
                p[idx] += v; dp[idx] -= v / kT
            continue
        if t["kind"] == "e":
            eta = (-t["E"][:, None] + d[None, :]) / kT
            n[idx] += np.sum(t["A"] * np.logaddexp(0.0, eta), axis=0)
            dn[idx] += np.sum(t["A"] * _sigmoid(eta), axis=0) / kT
        else:
            eta = (-t["E"][:, None] - d[None, :]) / kT
            p[idx] += np.sum(t["A"] * np.logaddexp(0.0, eta), axis=0)
            dp[idx] -= np.sum(t["A"] * _sigmoid(eta), axis=0) / kT


def erfc(x):
    """Complementary error function for x >= 0 (numpy only; Numerical Recipes erfcc, relative error < 1.2e-7)."""
    x = np.asarray(x, dtype=float)
    t = 1.0 / (1.0 + 0.5 * x)
    return t * np.exp(-x * x - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (
        0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))))


def _sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def schrodinger_poisson(st, r0, q, solve, tol=1e-6, max_outer=80):
    """Self-consistent loop starting from the classical solution r0. Returns (result, info)."""
    regs = regions(st, q)
    info = dict(regions=[(float(st["x"][a] - st["h"][a] / 2), float(st["x"][b] + st["h"][b] / 2)) for a, b in regs],
                outer=0, converged=False, warnings=[])
    if not regs:
        info["warnings"].append("Quantum mode: no quantum region found (no heterointerface). Set a region by hand.")
        info["converged"] = True
        return r0, info, []
    big = [(a, b) for a, b in regs if b - a + 1 > MAX_CELLS]
    if big:
        for a, b in big:
            info["warnings"].append(f"Quantum region {st['x'][a]:.0f}–{st['x'][b]:.0f} nm is too long to solve "
                                    f"({b - a + 1} cells; at most {MAX_CELLS}, about 750 nm): it is left classical. "
                                    "Set a shorter region by hand.")
        regs = [r for r in regs if r not in big]
        info["regions"] = [(float(st["x"][a] - st["h"][a] / 2), float(st["x"][b] + st["h"][b] / 2)) for a, b in regs]
        if not regs:
            info["converged"] = True
            return r0, info, []
    phi = r0["phi"].copy()
    r = r0
    dmax = np.inf
    for it in range(1, max_outer + 1):
        terms, _ = solve_states(st, phi, regs, q)
        r = solve(st, phi0=phi, qm=terms, tol=1e-7)
        dmax = float(np.max(np.abs(r["phi"] - phi)))
        phi = r["phi"]
        info["outer"] = it
        if dmax < tol and r["converged"]:
            info["converged"] = True
            break
    info["last_change"] = dmax
    if not info["converged"]:
        info["warnings"].append(f"Schrodinger-Poisson did not fully converge (last potential change {dmax:.1e} V).")
    terms, shown = solve_states(st, phi, regs, q)
    r = solve(st, phi0=phi, qm=terms)           # densities consistent with the final states
    r["qm_terms"] = terms
    return r, info, shown
