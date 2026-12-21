"""Independent-solver check: GAMMA-Band vs 1D-DDCC (Yuh-Renn Wu, National Taiwan University).

1D-DDCC is a free 1D Poisson / drift-diffusion / Schrodinger solver
(https://yrwu-wk.ee.ntu.edu.tw/?p=302). It is NOT shipped with this repository.
Download the package, then point DDCC_EXE at its Linux solver (user/ddcc.exe):

    DDCC_EXE=/path/to/ddcc.exe PYTHONPATH=. python3 benchmarks/ddcc_comparison.py

Each example is translated layer by layer from GAMMA-Band's own built structure
(band edges incl. strain, permittivity, DOS masses, dopant levels, polarization
sheet charges), so both codes solve the same problem and any difference comes
from the solvers. Zero bias, 300 K.

Known, understood differences (Dec 2026, DDCC version 465):
  * DDCC's uniform grid places a sheet charge to within half a grid step, so the
    potential beyond a strong polarization sheet is off by ~sigma/eps * dz/2
    (30 meV at 2 A, 10 meV at 0.5 A); it converges to GAMMA-Band as dz -> 0.
  * At an ohmic contact on UNDOPED material DDCC puts EF at midgap; GAMMA-Band
    uses the intrinsic level, Ei = midgap + kT/2 ln(Nv/Nc) (~40 meV in GaAs/GaN).
  * DDCC's Schrodinger solver only returns states bound on both sides of its
    single QM window, so tilted p-i-n wells at zero bias (semipolar/nonpolar
    LEDs, the GaAs QW laser) give no states there; GAMMA-Band marks such states
    as quasi-bound.
"""
import json, os, shutil, subprocess, sys, tempfile
import numpy as np
from band_sim import api, structure as ST

Q = 1.602176634e-19
EX = os.path.join(os.path.dirname(__file__), "..", "examples")


def write_inp(design, path, grid_A=2.0, qm=None):
    d = ST.with_defaults(design); st = ST.build(d)
    lay = np.asarray(st["layer"]); nL = lay.max() + 1; T = st["T"]; kT = 8.617333e-5 * T
    base = 2.5094e25 * (T / 300.0) ** 1.5          # 2(2 pi m0 kT/h^2)^1.5, m^-3
    rows, aff, dop, piez = [], [], [], []
    for L in range(nL):
        idx = np.nonzero(lay == L)[0]; i = idx[len(idx) // 2]
        th = st["h"][idx].sum() * 10.0               # nm -> A
        Ec = st["Ec"][:, i].min(); Ev = st["Ev"][:, i].max()
        Nce = np.sum(st["Nc"][:, i] * np.exp(-(st["Ec"][:, i] - Ec) / kT))   # all valleys
        Nve = np.sum(st["Nv"][:, i] * np.exp(-(Ev - st["Ev"][:, i]) / kT))
        me = (Nce / base) ** (2 / 3); mhh, mlh = (Nve / base) ** (2 / 3), 1e-4
        if qm and st["Ev"].shape[0] > 1:              # zinc blende: hh and lh confinement masses
            mhh, mlh = float(st["mv"][0, i]), float(st["mv"][1, i])
        rows.append((th, Ec - Ev, 0.63, st["eps"][i], me, me, mhh, mlh, 300, 10, 1e-8, 1e-8))
        aff.append(-Ec)
        if st["Nd"][i] > 0: dop.append((th, st["Nd"][i] * 1e-6, st["Ed"][i] * 1e3))
        elif st["Na"][i] > 0: dop.append((th, -st["Na"][i] * 1e-6, st["Ea"][i] * 1e3))
        else: dop.append((th, 0.0, 0.0))
        if L < nL - 1:
            j = idx[-1]; piez.append((st["Pn"][j + 1] - st["Pn"][j]) * 1e-4 / Q)   # sheet charge, q cm^-2
    aff = [a - aff[0] + 4.0 for a in aff]
    N = int(round(sum(r[0] for r in rows) / grid_A)) + 1
    tc, bc = d["top_contact"], d["bottom_contact"]
    o = ["$totallayer\n%d\n\n" % nL]
    o += ["$%s\n%s\n\n" % kv for kv in (("ivnfile", "r.ivn"), ("wvinpfile", "r.wv"), ("n2dresfile", "r.n2d"), ("outfile", "r.out"))]
    o.append("$gatebias\n0.0  0.0  0.1\n\n")
    o.append("$Schottky\n%.4f\n\n" % tc["barrier"] if tc["type"] == "schottky" else "$topdynamiccon\n\n")
    o.append("$body-V\n0.0\n\n" if bc["type"] == "schottky" else "$bottomdynamic\n\n")
    o.append("$opertemp\n%.1f\n\n$calcgrid\n%d\n\n$fermifile\nfermi.dat\n\n" % (T, N))
    o.append("$1Dparameters\n" + "".join("%13.5E %7.4f %7.4f %8.4f %13.5E %13.5E %13.5E %13.5E %13.5E %13.5E %13.5E %13.5E\n" % r for r in rows) + "\n")
    o.append("$1daffinity\n" + "".join("%8.4f\n" % a for a in aff) + "\n")
    o.append("$background\n%d\n" % nL + "".join("%13.5E %14.5E\n" % (r[0], 0.0) for r in rows) + "\n")
    o.append("$doping\n%d\n" % nL + "".join("%13.5E %14.5E %9.4f\n" % x for x in dop) + "\n")
    o.append("$piezcharge\n" + "".join("%13.5E\n" % p for p in piez) + "0.000E+00\n\n")
    o.append("$QMstart\n%.1f\n\n$QMdepth\n%.1f\n\n" % qm if qm else "$noschrodinger\n\n")
    open(path, "w").write("".join(o).replace("\n", "\r\n"))
    return np.cumsum([0] + [r[0] / 10 for r in rows])     # layer bounds, nm


def run_ddcc(design, exe, grid_A, qm=None):
    wd = tempfile.mkdtemp(prefix="ddcc_")
    shutil.copy(exe, wd); os.chmod(os.path.join(wd, os.path.basename(exe)), 0o755)
    bounds = write_inp(design, os.path.join(wd, "in.inp"), grid_A, qm)
    subprocess.run(["./" + os.path.basename(exe), "in.inp"], cwd=wd, capture_output=True, timeout=1800)
    a = np.loadtxt(os.path.join(wd, "r.out.vg_0.000-cb.res"), usecols=range(7))
    D = dict(x=a[:, 0] * 1e7, Ec=a[:, 1], Ev=a[:, 2], n=a[:, 5], p=a[:, 6])
    cw = os.path.join(wd, "r.out.vg_0.000-cw.res")
    if qm and os.path.getsize(cw):
        s = np.loadtxt(cw, ndmin=2); w = s[1:, 1:] ** 2; w /= w.sum(0)
        D["E_e"] = s[0, 1:]; D["c_e"] = (s[1:, :1] * 1e7 * w).sum(0)
    return D, bounds


def gamma(design, quantum=False):
    d = json.loads(json.dumps(design)); d["quantum"] = {"enabled": quantum}
    r = api.equilibrium(d); b = r["bands"]
    Ec = np.asarray(b["Ec"]); Ev = np.asarray(b["Ev"])
    return dict(x=np.asarray(b["x"]), Ec=Ec.min(0) if Ec.ndim > 1 else Ec, Ev=Ev.max(0) if Ev.ndim > 1 else Ev,
                n=np.asarray(b["n"]), p=np.asarray(b["p"]), q=b.get("quantum"))


def sheet(Z, k, a=-1e9, b=1e9):
    s = (Z["x"] >= a) & (Z["x"] <= b); return np.trapezoid(Z[k][s], Z["x"][s]) * 1e-7


CLASSICAL = ["algan_gan_hemt", "nplar_gan_algan_hemt", "gan_tunnel_junction", "ingan_mqw_led_cplane",
             "ingan_mqw_led_semipolar", "ingan_mqw_led_nonpolar", "gaas_pn_junction", "gaas_schottky",
             "gaas_algaas_heterojunction", "gaas_ingaas_qw", "inp_ingaas_inalas_hemt", "inp_ingaasp_mqw", "si_pn_junction"]
# 2DEG channels: (example, QM start A, QM depth A, grid A, channel window nm)
CHANNELS = [("algan_gan_hemt", 150, 600, 1.0, (20, 80)), ("gaas_algaas_heterojunction", 520, 1500, 0.5, (55, 200)),
            ("inp_ingaas_inalas_hemt", 150, 900, 0.5, (18, 60))]
CPLANE_WELLS = [(130, 133), (143, 146), (156, 159), (169, 172), (182, 185)]


def main():
    exe = os.environ.get("DDCC_EXE")
    if not exe: sys.exit("Set DDCC_EXE to 1D-DDCC's Linux solver (ddcc.exe); see the docstring.")
    print("Classical (no Schrodinger), 2 A DDCC grid; band-edge differences >1 nm from interfaces")
    for ex in CLASSICAL:
        d = json.load(open(os.path.join(EX, ex + ".band.json")))
        D, bnd = run_ddcc(d, exe, 2.0); G = gamma(d)
        far = np.min(np.abs(G["x"][:, None] - bnd[None, :]), axis=1) > 1.0
        dEc = np.interp(G["x"], D["x"], D["Ec"]) - G["Ec"]
        print(f"  {ex:28s} max|dEc| {np.max(np.abs(dEc[far]))*1e3:5.1f} meV  rms {np.sqrt(np.mean(dEc[far]**2))*1e3:4.1f} meV"
              f"  n_sheet {sheet(G,'n'):.3e} / {sheet(D,'n'):.3e}  p_sheet {sheet(G,'p'):.3e} / {sheet(D,'p'):.3e}")
    print("Schrodinger-Poisson, 2DEG channels: lowest levels vs EF (eV) and channel sheet density (cm^-2), GAMMA / DDCC")
    for ex, s0, dep, g, (a, b) in CHANNELS:
        d = json.load(open(os.path.join(EX, ex + ".band.json")))
        D, _ = run_ddcc(d, exe, g, (s0, dep)); G = gamma(d, True)
        ge = sorted(s["E"] for s in G["q"]["states"] if s["kind"] == "e" and a <= s["centroid"] <= b)[:2]
        de = sorted(E for E, c in zip(D["E_e"], D["c_e"]) if a <= c <= b)[:2]
        print(f"  {ex:28s} E1 {ge[0]:+.4f}/{de[0]:+.4f}  E2 {ge[1]:+.4f}/{de[1]:+.4f}  ns {sheet(G,'n',a,b):.3e}/{sheet(D,'n',a,b):.3e}")
    print("Schrodinger-Poisson, c-plane InGaN MQW LED (0.5 A grid): e1-hh1 per well (eV), GAMMA / DDCC")
    d = json.load(open(os.path.join(EX, "ingan_mqw_led_cplane.band.json")))
    wd = tempfile.mkdtemp(prefix="ddcc_"); shutil.copy(exe, wd); os.chmod(os.path.join(wd, os.path.basename(exe)), 0o755)
    write_inp(d, os.path.join(wd, "in.inp"), 0.5, (1250, 650))
    subprocess.run(["./" + os.path.basename(exe), "in.inp"], cwd=wd, capture_output=True, timeout=1800)
    def st(f):
        s = np.loadtxt(os.path.join(wd, f), ndmin=2); w = s[1:, 1:] ** 2; w /= w.sum(0)
        return s[0, 1:], (s[1:, :1] * 1e7 * w).sum(0)
    Ee, ce = st("r.out.vg_0.000-cw.res"); Eh, ch = st("r.out.vg_0.000-vw.res"); G = gamma(d, True)
    for k, (a, b) in enumerate(CPLANE_WELLS):
        inw = lambda c: a - 1 <= c <= b + 1
        gt = min(s["E"] for s in G["q"]["states"] if s["kind"] == "e" and inw(s["centroid"])) - \
             max(s["E"] for s in G["q"]["states"] if s["kind"] == "h" and inw(s["centroid"]))
        dt = min(E for E, c in zip(Ee, ce) if inw(c)) - max(E for E, c in zip(Eh, ch) if inw(c))
        print(f"  well {k+1}: {gt:.4f} / {dt:.4f}")


if __name__ == "__main__":
    main()
