"""Optically thin non-LTE level populations for RADMC-3D format line lists.

The module solves the statistical-equilibrium equations for the levels of a
RADMC-3D format-1 line list,

    dn_i/dt = sum_j (n_j R_{ji} - n_i R_{ij}) = 0,        sum_i n_i = n_tot,

with radiative rates

    R_ul = A_ul + B_ul J_nu,     R_lu = B_lu J_nu,
    B_ul = c^2 / (2 h nu^3) A_ul,   B_lu = (g_u / g_l) B_ul,

and collisional rates

    R_ul = n_H2 gamma_ul(T),     R_lu = n_H2 (g_u / g_l) exp(-h nu / k T) gamma_ul(T).

The medium is assumed **optically thin** in the lines: the only radiation
field entering the rates is the background ``J_nu`` (the CMB by default); line
trapping and line overlap are neglected.  The collisional rate coefficients
use a hard-sphere model by default (``gamma = sigma v_rel`` with
``sigma = 1e-16 cm^2``); pass your own ``gamma_ul(T)`` callable to
:class:`PopulationTable` if you have a proper H2-H2/H2-He table.

Usage
-----
>>> table = PopulationTable(q_interp, line_data)
>>> x_l = table.level_fraction("low", T_array, n_H2_array)   # n_l / n_H2

``T_array`` and ``n_H2_array`` may be any shape; the result has the same
shape.  The table is computed once on a (log T, log n) grid and interpolated
bilinearly in log-log space, so evaluating it for a full line-of-sight cube is
cheap.
"""

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

C = 2.99792458e10
H = 6.62607015e-27
K_B = 1.380649e-16
M_H2 = 2.01588 * 1.66053906660e-24  # g

#: Default hard-sphere cross-section [cm^2] and collision partner mass [g].
DEFAULT_SIGMA = 1.0e-16
DEFAULT_PARTNER_MASS = M_H2


def planck_nu(nu, temperature):
    """Planck function B_nu(T) in erg s^-1 cm^-2 Hz^-1 sr^-1."""
    temperature = np.maximum(np.asarray(temperature, dtype=np.float64), 1e-30)
    x = np.minimum(H * np.asarray(nu) / (K_B * temperature), 700.0)
    return (2.0 * H * np.asarray(nu)**3 / C**2) / np.expm1(x)


class LevelModel:
    """Levels and transitions built from a parsed RADMC-3D line list."""

    def __init__(self, line_data):
        elo = np.asarray(line_data["E_low_cm"], dtype=np.float64)
        eup = np.asarray(line_data["E_up_cm"], dtype=np.float64)
        glo = np.asarray(line_data["g_low"], dtype=np.float64)
        gup = np.asarray(line_data["g_up"], dtype=np.float64)
        ntr = elo.size
        energies, inverse = np.unique(np.round(np.concatenate([elo, eup]), 3),
                                      return_inverse=True)
        self.E_cm = energies
        self.lower = inverse[:ntr]
        self.upper = inverse[ntr:]
        self.g = np.zeros(energies.size, dtype=np.float64)
        self.g[self.lower] = glo
        self.g[self.upper] = gup
        self.A_ul = np.asarray(line_data["A_ul"], dtype=np.float64)
        lam_cm = np.asarray(line_data["lam_microns"], dtype=np.float64) * 1e-4
        self.nu = C / lam_cm
        self.line_ids = np.asarray(line_data["id"], dtype=np.float64)
        self.n_levels = energies.size
        # Radiative transitions do not connect ortho and para H2; split the
        # level set into its connected components (usually two) so that each
        # can be normalised separately.
        adj = coo_matrix((np.ones(self.A_ul.size),
                          (self.upper, self.lower)),
                         shape=(self.n_levels, self.n_levels))
        ncomp, labels = connected_components(adj, directed=False)
        self.components = [np.where(labels == c)[0] for c in range(ncomp)]

    def transition_index(self, target_id):
        idx = np.where(self.line_ids == target_id)[0]
        if idx.size == 0:
            raise ValueError(f"Line ID {target_id} not found.")
        return int(idx[0])


def hard_sphere_rates(T, sigma=DEFAULT_SIGMA, partner_mass=DEFAULT_PARTNER_MASS):
    """Collision rate coefficient gamma_ul (cm^3/s), independent of the level."""
    v_rel = np.sqrt(8.0 * K_B * max(float(T), 1e-6)
                    / (np.pi * partner_mass))
    return sigma * v_rel


class _Rates:
    """Radiative (constant in n) and collisional (linear in n) rate data."""

    def __init__(self, model, T, T_bg=2.73, J_nu=None, gamma_ul=None,
                 sigma=DEFAULT_SIGMA, partner_mass=DEFAULT_PARTNER_MASS):
        self.model = model
        self.T = float(T)
        self.up = model.upper
        self.low = model.lower
        self.A = model.A_ul
        nu = model.nu
        self.nu = nu
        self.g_up = model.g[model.upper]
        self.g_low = model.g[model.lower]
        # background radiation field (planck at T_bg unless J_nu is given)
        if J_nu is None:
            J = planck_nu(nu, T_bg)
        else:
            J = np.asarray(J_nu, dtype=np.float64)
        b_ul = C**2 / (2.0 * H * nu**3) * self.A
        b_lu = (self.g_up / self.g_low) * b_ul
        self.rad_up = self.A + b_ul * J       # u -> l (spontaneous + stimulated)
        self.rad_down = b_lu * J              # l -> u (absorption)
        # collision rates
        if gamma_ul is None:
            gamma = hard_sphere_rates(self.T, sigma=sigma,
                                      partner_mass=partner_mass)
        else:
            gamma = np.asarray(gamma_ul(self.T, model), dtype=np.float64)
        self.col_up = gamma                                   # u -> l
        self.col_down = (gamma * (self.g_up / self.g_low)
                         * np.exp(-np.minimum(H * nu / (K_B * self.T), 700.0)))
        self.boltzmann = self.g_up / self.g_low * np.exp(
            -np.minimum(H * nu / (K_B * self.T), 700.0))
        # LTE share of each unconnected component (the ortho/para ratio is
        # therefore taken at its thermal value)
        e_erg = self.model.E_cm * H * C
        weight = self.model.g * np.exp(
            -np.minimum(e_erg / (K_B * self.T), 700.0))
        self.component_weights = [
            weight[comp].sum() / weight.sum()
            for comp in self.model.components]

    def matrix(self, n_H2):
        """Sparse statistical-equilibrium matrix for one H2 density.

        ``M[i, j]`` is the rate from level ``j`` to level ``i``; the diagonal
        holds minus the total outflow rate.  The last row is replaced by the
        normalisation condition ``sum_i n_i = 1``.
        """
        m = self.model
        L = m.n_levels
        up_rate = self.rad_up + n_H2 * self.col_up        # u -> l
        down_rate = self.rad_down + n_H2 * self.col_down  # l -> u
        rows = np.concatenate([m.upper, m.lower, m.upper, m.lower])
        cols = np.concatenate([m.lower, m.upper, m.upper, m.lower])
        vals = np.concatenate([down_rate, up_rate, -up_rate, -down_rate])
        M = coo_matrix((vals, (rows, cols)), shape=(L, L)).tocsr()
        M = M.tolil()
        M[L - 1, :] = 1.0
        return M.tocsr()

    def solve(self, n_H2):
        """Level fractions (sum to 1) at one density and temperature."""
        M = self.matrix(n_H2)
        pop = np.zeros(M.shape[0])
        for comp, weight in zip(self.model.components,
                                self.component_weights):
            sub = M[comp][:, comp].tolil()
            sub[len(comp) - 1, :] = 1.0
            rhs = np.zeros(len(comp))
            rhs[-1] = weight
            part = spsolve(sub.tocsr(), rhs)
            pop[comp] = np.maximum(part, 0.0)
        return pop / pop.sum()


class PopulationTable:
    """Level populations interpolated on a (log T, log n_H2) grid.

    Parameters
    ----------
    q_interp, line_data:
        Output of :func:`linert.emission_lte.parse_radmc_linelist`.
    T_grid, n_grid:
        Temperature [K] and H2 number density [cm^-3] grids on which the
        statistical-equilibrium equations are solved (log-spaced defaults).
    T_bg:
        Temperature of the background radiation field (CMB: 2.73 K).
    J_nu:
        Optional explicit background intensity (erg s^-1 cm^-2 Hz^-1 sr^-1)
        per transition of the line list; overrides ``T_bg``.
    gamma_ul:
        Optional callable ``gamma_ul(T, model) -> array`` returning the
        collisional de-excitation rate coefficients; the hard-sphere model is
        used when it is ``None``.
    """

    def __init__(self, q_interp, line_data, T_grid=None, n_grid=None,
                 T_bg=2.73, J_nu=None, gamma_ul=None,
                 sigma=DEFAULT_SIGMA, partner_mass=DEFAULT_PARTNER_MASS):
        self.model = LevelModel(line_data)
        self.q_interp = q_interp
        if T_grid is None:
            T_grid = np.geomspace(10.0, 5000.0, 48)
        if n_grid is None:
            n_grid = np.geomspace(1.0, 1.0e14, 48)
        self.T_grid = np.asarray(T_grid, dtype=np.float64)
        self.n_grid = np.asarray(n_grid, dtype=np.float64)
        self.populations = np.empty((self.T_grid.size, self.n_grid.size,
                                     self.model.n_levels), dtype=np.float64)
        for i, T in enumerate(self.T_grid):
            rates = _Rates(self.model, T, T_bg=T_bg, J_nu=J_nu,
                           gamma_ul=gamma_ul, sigma=sigma,
                           partner_mass=partner_mass)
            for j, n in enumerate(self.n_grid):
                self.populations[i, j] = rates.solve(n)
        self._interp = {}

    def _log_interp(self, level):
        key = int(level)
        if key not in self._interp:
            logp = np.log(np.maximum(self.populations[:, :, key], 1e-300))
            self._interp[key] = RegularGridInterpolator(
                (np.log(self.T_grid), np.log(self.n_grid)), logp,
                bounds_error=False, fill_value=None)
        return self._interp[key]

    def level_fraction(self, level, temperature, density):
        """n_level / n_H2 for the given level(s); arrays of any shape."""
        T = np.asarray(temperature, dtype=np.float64)
        n = np.asarray(density, dtype=np.float64)
        shape = np.broadcast(T, n).shape
        T = np.broadcast_to(T, shape)
        n = np.broadcast_to(n, shape)
        logT = np.clip(np.log(np.clip(T, 1e-3, None)),
                       np.log(self.T_grid[0]), np.log(self.T_grid[-1])).ravel()
        logn = np.clip(np.log(np.clip(n, 1e-3, None)),
                       np.log(self.n_grid[0]), np.log(self.n_grid[-1])).ravel()
        out = np.exp(self._log_interp(level)(np.column_stack([logT, logn])))
        return out.reshape(shape)

    def line_levels(self, target_id):
        """(lower_level, upper_level) of a line ID."""
        idx = self.model.transition_index(target_id)
        return int(self.model.lower[idx]), int(self.model.upper[idx])

    def line_fractions(self, target_id, temperature, density):
        """(n_l/n_H2, n_u/n_H2) for a line ID, each with the input shape."""
        lo, up = self.line_levels(target_id)
        return (self.level_fraction(lo, temperature, density),
                self.level_fraction(up, temperature, density))
