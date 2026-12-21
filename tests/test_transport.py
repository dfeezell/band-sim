"""Drift-diffusion (step 3a): zero bias = equilibrium, analytic Jacobian, linear solver, diode theory, continuity."""
import json, os
import numpy as np
import pytest

from band_sim import structure as ST, poisson as P, transport as T, api
from band_sim.constants import Q, KB_EV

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
    Xs, Ys = dev.jacobian(z, 0.4), dev.jacobian_fd(z, 0.4)
    # scale by the largest entry of each residual row over all three blocks (round-off of the difference quotient)
    scale = np.maximum(np.max([np.abs(Y).max(axis=2) for Y in Ys], axis=0), 1e-300)[:, :, None]
    for X, Y in zip(Xs, Ys):
        assert np.max(np.abs(X - Y) / scale) < 1e-6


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


def test_reverse_bias_saturates():
    r = api.bias(_load("gaas_pn_junction"), [-0.5, -1.0, -2.0])
    J = np.array(r["J"])
    assert np.all(J < 0) and np.all(np.abs(J) < 1e-6)
