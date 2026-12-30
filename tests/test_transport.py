"""Drift-diffusion (step 3a): zero bias = equilibrium, analytic Jacobian, linear solver, diode theory, continuity."""
import json, os
import numpy as np
import pytest

from band_sim import structure as ST, poisson as P, transport as T, api
from band_sim.constants import Q, KB_EV, HBAR, M0

EX = os.path.join(os.path.dirname(__file__), "..", "examples")


def _load(name):
    return json.load(open(os.path.join(EX, name + ".band.json")))


def _setup(d):
    st = ST.build(ST.with_defaults(d))
    return st, P.solve(st)["phi"]


@pytest.mark.parametrize("ex", ["gaas_pn_junction", "ingan_mqw_led_cplane", "algan_gan_hemt"])
def test_zero_bias_is_equilibrium(ex):
    st, phi = _setup(_load(ex))
    dev = T.Device(st)
    z = dev.initial(phi)
    z2, ok, it = dev.newton(z.copy(), 0.0)
    assert ok
    assert np.max(np.abs(z2 - z)) < 1e-6
    assert dev.outputs(z2, 0.0)["J"] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("ex", ["gaas_pn_junction", "ingan_mqw_led_cplane"])
def test_analytic_jacobian_matches_finite_differences(ex):
    st, phi = _setup(_load(ex))
    dev = T.Device(st)
    rng = np.random.default_rng(1)
    z = dev.initial(phi)
    z[:, 0] += 0.01 * rng.standard_normal(len(phi))
    z[:, 1] += 0.05 * rng.standard_normal(len(phi))
    z[:, 2] -= 0.05 * rng.standard_normal(len(phi))
    for X, Y in zip(dev.jacobian(z, 0.4), dev.jacobian_fd(z, 0.4)):
        scale = np.maximum(np.abs(Y).max(axis=2, keepdims=True), 1e-300)
        assert np.max(np.abs(X - Y) / scale) < 1e-4


def test_block_cyclic_reduction_matches_thomas():
    st, phi = _setup(_load("gaas_pn_junction"))
    dev = T.Device(st)
    A, B, C = dev.jacobian(dev.initial(phi), 0.3)
    s = np.max(np.abs(B), axis=2)
    A, B, C = A / s[:, :, None], B / s[:, :, None], C / s[:, :, None]
    r = np.random.default_rng(2).standard_normal((len(phi), 3))
    x1, x2 = T._block_cr(A, B, C, r), T._block_thomas(A, B, C, r)
    assert np.max(np.abs(x1 - x2)) / np.max(np.abs(x2)) < 1e-8


def _diode(tau):
    def lay(name, typ):
        return dict(kind="layer", name=name, material="GaAs", x=0, y=0, x_end=None, y_end=None, thickness=6000,
                    doping_type=typ, doping=1e17, Ea=None, relaxed=False, tau_n=tau, tau_p=tau, B=0.0, C=0.0)
    return dict(name="diode", temperature=300, substrate=dict(material="GaAs", x=0, y=0),
                orientation=dict(theta=0, preset="c"), top_contact=dict(type="ohmic"), bottom_contact=dict(type="ohmic"),
                mesh=dict(factor=5.0), stack=[lay("p", "p"), lay("n", "n")])


def test_gaas_diode_matches_diffusion_plus_srh_theory():
    """Long-base GaAs p/n diode (1e17 / 1e17, tau = 0.1 ns, B = C = 0): the current equals the Shockley diffusion
    current plus the SRH recombination integrated over a depletion-approximation junction (Sah-Noyce-Shockley),
    from n = 2 behaviour at 0.2 V to n = 1 at 1 V."""
    tau = 1e-10
    d = _diode(tau)
    st, phi = _setup(d)
    _, _, c = P.charge(st, phi)
    x = st["x"]; kT = KB_EV * 300
    i_p = np.argmin(abs(x - 1000)); i_n = np.argmin(abs(x - 11000))
    n0p, p0n = c["n"][i_p], c["p"][i_n]
    Na, Nd = c["Nam"][i_p], c["Ndp"][i_n]
    tp = T.layer_transport(d["stack"][0])
    Dn, Dp = tp["mu_n"] * 1e-4 * kT, tp["mu_p"] * 1e-4 * kT
    J0 = Q * (n0p * Dn / np.sqrt(Dn * tau) + p0n * Dp / np.sqrt(Dp * tau))
    out, dev = T.sweep(st, phi, [0.2, 0.4, 0.6, 0.8, 1.0])
    ni = dev.cp["ni"][i_p]; eps = st["eps"][0] * 8.8541878128e-12; Vbi = phi[i_n] - phi[i_p]
    for o in out:
        V = o["V"]
        xp = np.sqrt(2 * eps * (Vbi - V) / Q * Nd / (Na * (Na + Nd))); xn = xp * Na / Nd
        xs = np.linspace(-xp, xn, 20001)
        psi = np.where(xs < 0, Q * Na / (2 * eps) * (xs + xp) ** 2, (Vbi - V) - Q * Nd / (2 * eps) * (xn - xs) ** 2)
        p_ = (ni ** 2 / n0p) * np.exp(-psi / kT); n_ = ni ** 2 * np.exp(V / kT) / p_
        Jr = Q * np.trapezoid(ni ** 2 * np.expm1(V / kT) / (tau * (n_ + p_ + 2 * ni)), xs)
        Jth = J0 * np.expm1(V / kT) + Jr
        assert o["J"] == pytest.approx(Jth, rel=0.08), V


def test_led_current_is_continuous_at_high_bias():
    st, phi = _setup(_load("ingan_mqw_led_cplane"))
    out, _ = T.sweep(st, phi, [3.6])
    o = out[0]
    assert o["J"] > 0.1e4                       # > 0.1 A/cm^2
    assert o["J_top"] == pytest.approx(o["J_bot"], rel=1e-3)


def test_api_bias_reports_iv():
    r = api.bias(_load("gaas_pn_junction"), [0.0, 0.5, 1.0])
    J = r["J"]
    assert J[0] == pytest.approx(0.0, abs=1e-15) and 0 < J[1] < J[2]
    pt = r["points"][2]
    assert pt["Fn"][-1] == pytest.approx(0.0, abs=1e-6)     # bottom contact grounded
    assert pt["Fp"][0] == pytest.approx(-1.0, abs=0.02)     # p side at -qV


def test_series_and_contact_resistance():
    """bias.rc_top/rc_bottom (ohm cm^2) and r_ohm (ohm) x area (cm^2): the applied voltage is the device voltage plus J times their sum;
    zero resistance leaves the I-V unchanged; the device point equals the zero-resistance solution at Vd."""
    d = _load("gaas_pn_junction")
    V = [0.8, 1.1, 1.3, 1.6]
    r0 = api.bias(d, V)
    d["bias"] = dict(rc_top=0.0, rc_bottom=0.0, r_series=0.0)
    assert [p["J"] for p in api.bias(d, V)["points"]] == [p["J"] for p in r0["points"]]
    d["bias"] = dict(rc_top=1e-3, rc_bottom=1e-4, r_ohm=2.0, area=2e-4)      # 1e-3 + 1e-4 + 2 x 2e-4 = 1.5e-3 ohm cm^2
    r = api.bias(d, V)
    for p in r["points"]:
        assert p["Vd"] + 1.5e-3 * p["J"] == pytest.approx(p["V"], abs=1e-3)
    d2 = dict(d, bias=dict(r_series=1.5e-3))                                  # v0.3.26 key, ohm cm^2
    assert api.bias(d2, V[-1:])["points"][0]["J"] == pytest.approx(r["points"][-1]["J"], rel=1e-3)
    assert r["points"][-1]["J"] < 0.05 * r0["points"][-1]["J"] and r["points"][-1]["Vd"] < 1.25
    d.pop("bias")
    rd = api.bias(d, [r["points"][-1]["Vd"]])
    assert rd["points"][0]["J"] == pytest.approx(r["points"][-1]["J"], rel=0.02)


def test_reverse_bias_saturates():
    r = api.bias(_load("gaas_pn_junction"), [-0.5, -1.0, -2.0])
    J = np.array(r["J"])
    assert np.all(J < 0) and np.all(np.abs(J) < 1e-6)


# --------------------------------------------------------------------------- thermionic emission and tunnelling (3b)
KT = 0.025852


def _rect_barrier(V0, d, mw, mb, Fa, Fb, h=0.05e-9, L=20e-9):
    nL = int(L / h); nb = int(round(d / h)); N = 2 * nL + nb
    E = np.zeros(N); E[nL:nL + nb] = V0
    m = np.full(N, mw * M0); m[nL:nL + nb] = mb * M0
    F = np.where(np.arange(N) < nL + nb // 2, Fa, Fb)
    return E, F, m, np.full(N, h)


def _tsu_esaki_exact(V0, d, mw, mb, Fa, Fb):
    """Tsu-Esaki current (A/m^2) through a rectangular barrier with the exact transmission (transfer matrix,
    BenDaniel-Duke matching), energies below the top only."""
    en = np.linspace(1e-6, V0 - 1e-4, 20000); dE = en[1] - en[0]
    k = np.sqrt(2 * mw * M0 * en * Q) / HBAR
    q = np.sqrt((2 * mb * M0 * (en - V0) * Q / HBAR ** 2).astype(complex))
    r = (q / mb) / (k / mw)
    M11 = np.cos(q * d) + 0.5j * (r + 1 / r) * np.sin(q * d)
    Tr = 1 / np.abs(M11) ** 2
    S = KT * (np.logaddexp(0, (Fa - en) / KT) - np.logaddexp(0, (Fb - en) / KT))
    return -Q * mw * M0 / (2 * np.pi ** 2 * HBAR ** 3) * np.sum(Tr * S) * dE * Q * Q


@pytest.mark.parametrize("V0,d,mw,mb", [(0.3, 3e-9, 0.067, 0.092), (0.3, 5e-9, 0.067, 0.092),
                                        (1.0, 3e-9, 0.2, 0.3), (0.6, 2e-9, 0.2, 0.3)])
def test_tunnel_current_matches_exact_transmission(V0, d, mw, mb):
    """WKB with the abrupt-interface factor reproduces the exact (transfer-matrix) tunnelling current through a
    rectangular barrier; plain WKB is 1.4-2.5x too low for the AlGaAs-like cases."""
    E, F, m, h = _rect_barrier(V0, d, mw, mb, 0.05, 0.0)
    ab = np.abs(np.diff(E)) > T.ABRUPT_KT * KT
    Jf = T._tunnel(E, F, m, h, KT, +1, abrupt=ab)[0]
    assert Jf[len(E) // 2] == pytest.approx(_tsu_esaki_exact(V0, d, mw, mb, 0.05, 0.0), rel=0.03)


def _gaas_barrier(te, tn, d=5.0, x=0.4):
    lay = lambda name, mat, x_, t, typ, N: {"kind": "layer", "name": name, "material": mat, "x": x_, "y": 0,
                                           "thickness": t, "doping_type": typ, "doping": N}
    dd = {"name": "barrier", "temperature": 300, "substrate": {"material": "GaAs", "x": 0, "y": 0},
          "top_contact": {"type": "ohmic"}, "bottom_contact": {"type": "ohmic"},
          "stack": [lay("n+", "GaAs", 0, 60, "n", 2e18), lay("b", "AlGaAs", x, d, "none", 0),
                    lay("n+", "GaAs", 0, 60, "n", 2e18)],
          "bias": {"thermionic": te, "tunnel": tn}}
    st, phi = _setup(dd)
    out, _ = T.sweep(st, phi, [0.05])
    return out[0]["J"] * 1e-4


def test_gaas_barrier_thermionic_plus_tunnelling_matches_quantum_current():
    """n+ GaAs / 5 nm Al0.4GaAs / n+ GaAs at 0.05 V. The full quantum (Tsu-Esaki, exact transmission at all energies)
    current through the converged band profile is 3.59e3 A/cm^2 (computed once with a transfer matrix). Thermionic
    emission plus tunnelling gives 3.94e3; drift-diffusion alone 9.3e3 (too much current over the barrier)."""
    J = _gaas_barrier(True, True)
    assert J == pytest.approx(3.59e3, rel=0.15)
    assert _gaas_barrier(False, False) > 2 * J


def test_led_with_thermionic_and_tunnelling_reaches_high_bias():
    d = _load("ingan_mqw_led_cplane"); d["bias"] = {"thermionic": True, "tunnel": True}
    st, phi = _setup(d)
    out, _ = T.sweep(st, phi, [3.0, 3.6])
    o = out[-1]
    assert 1e-2 * 1e4 < o["J"] < 10 * 1e4            # ~1.3 A/cm^2 (100 ns SRH): polarization spikes still limit injection
    assert o["J_top"] == pytest.approx(o["J_bot"], rel=1e-3)


def test_api_passes_barrier_model_toggles():
    d = _load("gaas_algaas_heterojunction"); d["bias"] = {"thermionic": True, "tunnel": True}
    api.bias_start(d)
    dev = api._BIAS["dev"]
    assert dev.tunnel and dev.te_n is not None


# --------------------------------------------------------------------------- robustness (v0.3.21)
def _sweep_api(name, bias, voltages):
    from band_sim import api
    d = _load(name); d["bias"] = bias
    return api.bias(d, voltages)["J"]


def test_nonpolar_led_both_switches_passes_3V():
    # the tunnelling channels kept shifting between Newton iterates near 3.0 V and the solve cycled (v0.3.20)
    J = _sweep_api("ingan_mqw_led_nonpolar", {"thermionic": True, "tunnel": True}, [2.5, 2.75, 3.0, 3.25])
    assert all(np.isfinite(J)) and J[2] > 10 and J[3] > J[2]


def test_cplane_led_followed_past_fold():
    # injected carriers screen the polarization and the current runs away near 3.93 V (a fold of the I-V curve);
    # current-controlled continuation follows it
    J = _sweep_api("ingan_mqw_led_cplane", {}, [3.8, 3.9, 4.0])
    assert J[0] < J[1] < J[2] and J[2] > 1e5


def test_tunnel_junction_reverse_with_thermionic():
    # the contact-current conservation test sat below the round-off of heavily doped contacts (v0.3.20)
    J = _sweep_api("gan_tunnel_junction", {"thermionic": True}, [-1.5, -2.0, -2.5])
    assert all(np.isfinite(J))


def test_valley_missing_on_one_side_of_thermionic_face():
    # a valley absent on one side gave NaN in the thermionic flux (Si/SiGe, v0.3.20)
    J = _sweep_api("si_sige_strained_si_modfet", {"thermionic": True}, [0.1, 0.25])
    assert all(np.isfinite(J))


# --------------------------------------------------------------------------- interface tunnelling (v0.3.22)
def test_interface_tunnelling_matches_full_model_on_nonpolar_led():
    # m-plane LED: no polarization spikes to speak of; both models within 10 % (full: 104, interface: 103 A/cm^2)
    full = _sweep_api("ingan_mqw_led_nonpolar", {"thermionic": True, "tunnel": True}, [2.75, 3.0])
    tfe = _sweep_api("ingan_mqw_led_nonpolar", {"thermionic": True, "tunnel": True, "tunnel_model": "interface"},
                     [2.75, 3.0])
    assert tfe[-1] == pytest.approx(full[-1], rel=0.1)


def test_interface_tunnelling_semipolar_led_is_fast():
    # the full model needs minutes per point above ~500 A/cm^2 here; the interface model sweeps to 3.75 V in ~20 s
    import time
    t = time.time()
    J = _sweep_api("ingan_mqw_led_semipolar", {"tunnel": True, "tunnel_model": "interface"},
                   [2.75, 3.0, 3.25, 3.5, 3.75])
    assert time.time() - t < 120
    assert J[0] == pytest.approx(0.114, rel=0.3)          # full model 0.119 A/cm^2
    assert all(np.diff(J) > 0) and J[-1] > 1e3


def test_interface_tunnelling_enables_thermionic_faces_and_raises_current():
    d = _load("ingan_mqw_led_cplane")
    from band_sim import api
    d["bias"] = {"tunnel": True, "tunnel_model": "interface"}
    api.bias_start(d)
    dev = api._BIAS["dev"]
    assert dev.tfe and not dev.tunnel and dev.te_n is not None
    te = _sweep_api("ingan_mqw_led_cplane", {"thermionic": True}, [3.5])[0]
    tfe = _sweep_api("ingan_mqw_led_cplane", {"tunnel": True, "tunnel_model": "interface"}, [3.5])[0]
    assert tfe > 30 * te                                     # 7e-4 vs 0.16 A/cm^2: tunnelling through the spikes


def test_interface_tunnelling_warns_for_thin_barriers():
    from band_sim import api
    lay = lambda m, x_, t, typ, N: {"kind": "layer", "name": m, "material": m, "x": x_, "y": 0, "thickness": t,
                                    "doping_type": typ, "doping": N}
    d = {"name": "b", "temperature": 300, "substrate": {"material": "GaAs", "x": 0, "y": 0},
         "top_contact": {"type": "ohmic"}, "bottom_contact": {"type": "ohmic"},
         "stack": [lay("GaAs", 0, 60, "n", 2e18), lay("AlGaAs", 0.4, 3, "none", 0), lay("GaAs", 0, 60, "n", 2e18)],
         "bias": {"tunnel": True, "tunnel_model": "interface"}}
    assert api.bias_start(d)["notes"]
    d["stack"][1]["thickness"] = 8
    assert not api.bias_start(d)["notes"]


# --------------------------------------------------------------------------- full-model speed (v0.3.23)
def test_full_tunnelling_current_is_continuous_in_the_potential():
    # where a channel's turning point met an abrupt interface, the matching factor and the end-cell weight jumped
    # as the outside cell turned forbidden (one channel's current changed 150x for a 25 uV change of potential),
    # and Newton's outer passes could not settle (v0.3.22)
    d = _load("ingan_mqw_led_cplane"); d["bias"] = {"thermionic": True, "tunnel": True}
    from band_sim import api
    api.bias_start(d); api.bias_point(3.0)
    dev = api._BIAS["dev"]; z = api._BIAS["z"]
    dev.geo = dev.chan = None; dev.jdrop = 0.0
    rng = np.random.default_rng(0)
    dphi = rng.standard_normal(len(z)) * 1e-3
    rows = []
    for t in np.linspace(0.0, 1.0, 41):
        zz = z.copy(); zz[:, 0] += t * dphi
        tn, tp = dev._tunnel_all(zz[:, 0], zz[:, 1], zz[:, 2])
        rows.append(tn[0])
    A = np.array(rows)
    step = np.max(np.abs(np.diff(A, axis=0))) / np.max(np.abs(A))
    assert step < 3e-3                                  # was 7e-3 (a jump); smooth slopes stay below ~1e-3


def test_full_tunnelling_semipolar_led_fast_and_unchanged():
    # the 3.0 -> 3.25 V step took 155 s (v0.3.22); started from the interface model's solution it takes a few s,
    # with the full model's own current (29.8 and ~490 A/cm^2 before)
    import time
    t = time.time()
    J = _sweep_api("ingan_mqw_led_semipolar", {"thermionic": True, "tunnel": True}, [2.75, 3.0, 3.25])
    assert time.time() - t < 120
    assert J[1] == pytest.approx(29.8, rel=0.02)
    assert J[2] == pytest.approx(490, rel=0.06)


# --------------------------------------------------------------------------- band-to-band tunnelling
def test_btbt_esaki_peak_and_ndr():
    """GaAs Esaki diode (p++ 1e20 / n++ 5e19): zero current at 0 V, a forward peak of order 1e4 A/cm^2 near 0.1 V,
    negative differential resistance after it and a valley where the bands no longer overlap."""
    d = _load("gaas_esaki_diode")
    J = dict(zip([0.0, 0.05, 0.1, 0.2, 0.3, 0.5], api.bias(d, [0.0, 0.05, 0.1, 0.2, 0.3, 0.5])["J"]))
    assert J[0.0] == 0.0
    assert J[0.05] < J[0.1] and 3e3 < J[0.1] < 3e4                # rising to the peak
    assert J[0.1] > J[0.2] > J[0.3] > 100 * J[0.5]               # negative differential resistance
    assert J[0.5] < 1.0
    # reverse bias (Zener): large and growing
    Jr = api.bias(d, [-0.1, -0.3])["J"]
    assert Jr[0] < -1e4 and Jr[1] < 3 * Jr[0]
    # switched off: an ordinary diode (no tunnelling current at 0.1 V)
    d["bias"] = {}
    assert abs(api.bias(d, [0.1])["J"][0]) < 1e-3


def test_btbt_leaves_ordinary_diode_unchanged():
    d = _load("gaas_pn_junction")
    V = [0.6, 1.0, -1.0]
    J0 = api.bias(d, V)["J"]
    d["bias"] = dict(btbt=True)
    assert api.bias(d, V)["J"] == pytest.approx(J0, rel=1e-9)


def test_btbt_gan_tunnel_junction():
    """GaN/InGaN/GaN tunnel junction: Zener current of kA/cm^2 at 1 V reverse (top n positive), and a tiny Esaki peak
    in forward bias that falls by orders of magnitude (no degenerate p-GaN)."""
    d = _load("gan_tunnel_junction")
    J = api.bias(d, [1.0, -0.02, -0.3])["J"]
    assert 1e3 < J[0] < 3e4
    assert J[1] < 0 and abs(J[2]) < 1e-2 * abs(J[1])
