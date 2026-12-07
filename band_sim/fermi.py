"""Fermi-Dirac integral of order 1/2 (normalized, F(eta) -> exp(eta) for eta << 0).

Approximation of D. Bednarczyk and J. Bednarczyk, Phys. Lett. A 64, 409 (1978):
relative error below 0.4 % for all eta.
"""
import numpy as np

_C = 0.75 * np.sqrt(np.pi)


def fd_half(eta):
    eta = np.asarray(eta, dtype=float)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        nu = eta ** 4 + 50.0 + 33.6 * eta * (1.0 - 0.68 * np.exp(-0.17 * (eta + 1.0) ** 2))
        out = 1.0 / (np.exp(-eta) + _C * nu ** (-0.375))
    return np.where(np.isfinite(out), out, 0.0)


def fd_half_deriv(eta, d=1e-4):
    """dF/deta, by central difference of the approximation (smooth, so this is accurate)."""
    eta = np.asarray(eta, dtype=float)
    return (fd_half(eta + d) - fd_half(eta - d)) / (2 * d)
