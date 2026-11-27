"""Analytic protoplanetary-disk model and rotation-curve diagnostics.

The ``ProtoplanetaryDisk`` class provides a simple parametric density and
temperature structure, an analytic centrifugal-balance rotation curve, and
integrals for the surface density and total disk mass.  Running the script
prints global disk properties and plots the density structure and rotation
curve against the Keplerian value.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.integrate import simpson
from scipy.stats import linregress

# Physical constants in CGS units
KB = 1.380649e-16   # Boltzmann constant
MH = 1.672622e-24   # Proton mass
AU = 1.495979e13    # 1 Astronomical Unit
MSUN = 1.98847e33   # Solar mass
G = 6.67430e-8      # Gravitational constant
MU = 2.34           # Mean molecular weight

class ProtoplanetaryDisk:
    def __init__(self, r0_au=80.0, T0=28.5, nH0=1e9, M_star=1.0, 
                 rho_slope=-2.25, temp_slope=-0.5, 
                 R0_taper_au=80.0, taper_n=1.0, use_taper=True,
                 r_min_au=0.1, r_max_au=300.0):
        # Physical and geometric boundaries
        self.r_min = r_min_au * AU
        self.r_max = r_max_au * AU
        self.r0 = r0_au * AU
        self.R0_taper = R0_taper_au * AU
        
        # Physics parameters
        self.gm = G * M_star * MSUN
        self.rho_slope = rho_slope
        self.temp_slope = temp_slope
        self.taper_n = taper_n
        self.rho0 = nH0 * MH * MU
        self.p_o_rho_0 = (KB * T0) / (MU * MH)
        self.use_taper = use_taper

    def get_hydro_state(self, r, theta, apply_taper_corr=True):
        """ Returns density [g/cm^3], pressure [Ba], and analytic v_phi [cm/s] """
        sin_th = np.maximum(np.abs(np.sin(theta)), 1e-10)
        R = r * sin_th
        
        p_o_rho = self.p_o_rho_0 * (R / self.r0)**self.temp_slope
        
        with np.errstate(divide='ignore', invalid='ignore'):
            rho_eidx = (self.gm / p_o_rho) * (1.0/r - 1.0/R)
            rho_eidx = np.clip(rho_eidx, -100, 100)
            
        taper = np.exp(-(R / self.R0_taper)**self.taper_n) if self.use_taper else 1.0
        rho = self.rho0 * (R / self.r0)**self.rho_slope * np.exp(rho_eidx) * taper
        press = rho * p_o_rho
        
        A = (self.taper_n * (R / self.R0_taper)**self.taper_n) if (self.use_taper and apply_taper_corr) else 0.0
        v2_ratio = ( (self.rho_slope + self.temp_slope - A) * p_o_rho / (self.gm / R) 
                     + (1.0 + self.temp_slope) 
                     - self.temp_slope * sin_th )
        
        v_phi = np.sqrt(np.maximum(0.0, v2_ratio)) * np.sqrt(self.gm / R)
        return rho, press, v_phi

    def get_vphi_numeric(self, r, theta, dR_frac=1e-4):
        """ Direct numerical rotation balance check """
        sin_th = np.maximum(np.abs(np.sin(theta)), 1e-10)
        R = r * sin_th
        dR = R * dR_frac
        z = r * np.cos(theta)
        
        def get_p(target_R):
            curr_r = np.sqrt(target_R**2 + z**2)
            curr_th = np.arctan2(target_R, z)
            _, p, _ = self.get_hydro_state(curr_r, curr_th)
            return p
        
        rho_mid, _, _ = self.get_hydro_state(r, theta)
        dp_dR = (get_p(R + dR) - get_p(R - dR)) / (2 * dR)
        v2 = R * ((self.gm * R / r**3) + (1.0 / rho_mid) * dp_dR)
        return np.sqrt(np.maximum(0.0, v2))

    def get_column_density(self, r_au):
        """ Sigma(R) = integral(rho dz) """
        r_cgs = r_au * AU
        theta_vec = np.linspace(1e-4, np.pi - 1e-4, 500)
        rho_vec = np.array([self.get_hydro_state(r_cgs, th)[0] for th in theta_vec])
        dz_dtheta = r_cgs * np.sin(theta_vec)
        return simpson(rho_vec * dz_dtheta, x=theta_vec)

    def fit_surface_density_slope(self, r_start_au=10.0, r_end_au=60.0):
        """ Fits the surface density power-law index gamma (Sigma ~ R^gamma) """
        r_fit = np.linspace(r_start_au, r_end_au, 50)
        sigma_fit = np.array([self.get_column_density(ri) for ri in r_fit])
        slope, _, _, _, _ = linregress(np.log10(r_fit), np.log10(sigma_fit))
        return slope

    def get_total_mass_volume_integral(self, n_r=250, n_theta=250):
        """ High-precision volume integration using disk boundaries defined in __init__ """
        r_bins = np.logspace(np.log10(self.r_min), np.log10(self.r_max), n_r)
        theta_bins = np.linspace(0, np.pi, n_theta)
        RR, TT = np.meshgrid(r_bins, theta_bins)
        
        get_rho_v = np.vectorize(lambda r, th: self.get_hydro_state(r, th)[0])
        rho_grid = get_rho_v(RR, TT)
        
        # dV = 2 * pi * r^2 * sin(theta) dr dtheta
        integrand = rho_grid * (RR**2) * np.sin(TT)
        mass_r = simpson(integrand, x=theta_bins, axis=0)
        total_mass_cgs = 2 * np.pi * simpson(mass_r, x=r_bins)
        
        return total_mass_cgs / MSUN

# --- Execution Block ---
if __name__ == "__main__":
    # Define disk with specific boundaries for more accurate mass
    disk = ProtoplanetaryDisk(r0_au=80.0, T0=28.5, nH0=2.1e10, r_min_au=10., r_max_au=500.0, use_taper=True, rho_slope=-2.21, temp_slope=-0.59)

    # 1. Physical Parameter Printouts
    sigma_slope = disk.fit_surface_density_slope(10, 60)
    print(f"--- Global Disk Parameters ---")
    print(f"Mass Integration Range: {disk.r_min/AU:.1f} to {disk.r_max/AU:.1f} AU")
    print(f"Total Disk Mass: {disk.get_total_mass_volume_integral():.6f} M_sun")
    print(f"Fitted Surface Density Slope (10-60 AU): {sigma_slope:.4f}")
    print("-" * 60)
    print(f"{'Radius [AU]':<15} | {'Temp [K]':<10} | {'Sigma [g/cm2]':<15}")
    for r_au in [1.0, 80.0]:
        temp = disk.p_o_rho_0 * (r_au*AU / disk.r0)**disk.temp_slope * (MU*MH/KB)
        print(f"{r_au:<15.1f} | {temp:<10.2f} | {disk.get_column_density(r_au):<15.4e}")

    # 2. Visualization
    r_1d = np.linspace(10, 150, 300)
    v_kep = np.sqrt(disk.gm / (r_1d * AU))
    v_ana = np.array([disk.get_hydro_state(ri*AU, np.pi/2, True)[2] for ri in r_1d])
    v_num = np.array([disk.get_vphi_numeric(ri*AU, np.pi/2) for ri in r_1d])

    r_2d = np.linspace(disk.r_min, 150 * AU, 200)
    th_2d = np.linspace(0, np.pi, 200)
    R_mesh, Th_mesh = np.meshgrid(r_2d, th_2d)
    get_rho_v = np.vectorize(lambda r, th: disk.get_hydro_state(r, th)[0])
    nH_2d = get_rho_v(R_mesh, Th_mesh) / (MH * MU)

    fig = plt.figure(figsize=(16, 5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 3])

    # Left: 2D Density Map
    ax1 = fig.add_subplot(gs[0, 0])
    im = ax1.pcolormesh(R_mesh*np.sin(Th_mesh)/AU, R_mesh*np.cos(Th_mesh)/AU, nH_2d, 
                        norm=LogNorm(vmin=1e3, vmax=1e10), cmap='magma', shading='auto')
    ax1.set_aspect('equal')
    ax1.set_xlim(0, 150)
    ax1.set_ylim(-60, 60)
    ax1.set_title('2D Density Profile')

    # Right: 1D Velocity Comparison
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(r_1d, v_kep/1e5, 'k:', label='Keplerian')
    ax2.plot(r_1d, v_ana/1e5, 'r-', lw=2, label='Analytic $V_\phi$')
    ax2.scatter(r_1d[::6], v_num[::6]/1e5, color='cyan', edgecolors='k', s=20, label='Numeric Balance')
    ax2.set_xlabel('Radius [AU]')
    ax2.set_ylabel('Velocity [km/s]')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
