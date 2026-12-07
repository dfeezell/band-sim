"""Physical constants (SI) and small helpers."""
import numpy as np

Q = 1.602176634e-19        # elementary charge (C)
KB = 1.380649e-23          # Boltzmann constant (J/K)
KB_EV = 8.617333262e-5     # Boltzmann constant (eV/K)
H = 6.62607015e-34         # Planck constant (J s)
HBAR = H / (2 * np.pi)
M0 = 9.1093837015e-31      # free electron mass (kg)
EPS0 = 8.8541878128e-12    # vacuum permittivity (F/m)


def eff_dos(m_rel, T):
    """Effective density of states 2 (2 pi m kT / h^2)^(3/2), in m^-3."""
    return 2.0 * (2.0 * np.pi * m_rel * M0 * KB * T / H ** 2) ** 1.5
