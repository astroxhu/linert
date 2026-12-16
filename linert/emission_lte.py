"""LTE line radiative transfer for RADMC-3D format line lists.

The module provides three levels of functionality:

* :func:`parse_radmc_linelist` reads a RADMC-3D format-1 line list and builds
  an interpolator for the molecular partition function.
* :func:`calculate_single_line_alpha` evaluates the LTE integrated absorption
  coefficient for one transition.
* :func:`ray_tracing1d` and :func:`render_2d_image_rt` solve the formal
  solution of radiative transfer along one ray and on a full image grid.

All quantities are in CGS units unless stated otherwise.  The implementation
assumes LTE, a Gaussian Doppler profile, and a Planck source function.
"""

import numpy as np
from scipy.interpolate import interp1d

def parse_radmc_linelist(filename):
    """
    Parses a RADMC-3D linelist file (Format 1).
    Strategy: Filter out all comment lines starting with '!' first, 
    then process the data sequentially.
    """
    with open(filename, 'r') as f:
        raw_lines = f.readlines()

    # 1. Pre-processing: Remove empty lines and comment lines starting with '!'
    # This creates a clean list of data-only lines.
    lines = [
        line.strip() for line in raw_lines 
        if line.strip() and not line.strip().startswith('!')
    ]
    
    # Use an iterator for sequential access
    iterator = iter(lines)
    
    try:
        # --- Read Header Information ---
        
        # Format number
        fmt = int(next(iterator))
        if fmt != 1:
            raise ValueError("Only RADMC-3D linelist format 1 is supported.")

        # Molecule Name
        mol_name = next(iterator)
        
        # Molecular Weight
        mol_weight = float(next(iterator))
        
        # Flag: Include partition sum? (0=no, 1=yes)
        has_part_sum = int(next(iterator))
        
        # Flag: Include additional info? (usually 0)
        has_add_info = int(next(iterator)) 

        q_interp = None
        
        # --- Read Partition Function (if present) ---
        if has_part_sum:
            # The next number is the number of temperature points
            n_temp = int(next(iterator))
            temp_grid = []
            part_sum = []
            
            for _ in range(n_temp):
                # Read each line: T, Q
                parts = next(iterator).split()
                temp_grid.append(float(parts[0]))
                part_sum.append(float(parts[1]))
            
            temp_grid = np.array(temp_grid)
            part_sum = np.array(part_sum)
            
            # Create a linear interpolator for Q(T)
            q_interp = interp1d(temp_grid, part_sum, kind='linear', fill_value="extrapolate")
        
        # --- Read Line List Data ---
        # The next number is the number of lines
        n_lines = int(next(iterator))
        #print('n_lines',n_lines) 
        data = []
        # Standard Format 1 contains 7 columns:
        # ID, Wavelength(um), Einstein-A, E_low, E_up, g_low, g_up
        for _ in range(n_lines):
            row_str = next(iterator)
            parts = row_str.split()
            # Convert to float and append to list
            data.append([float(x) for x in parts[:7]])
            
        data = np.array(data)
        # Store in a dictionary for easy access
        line_data = {
            'id': data[:, 0],
            'lam_microns': data[:, 1],
            'A_ul': data[:, 2],
            'E_low_cm': data[:, 3],
            'E_up_cm': data[:, 4],
            'g_low': data[:, 5],
            'g_up': data[:, 6]
        }
        
        return q_interp, line_data

    except StopIteration:
        raise ValueError("Parsing Error: Unexpected end of file or incomplete format.")
    except Exception as e:
        raise ValueError(f"An error occurred during parsing: {e}")

# --- Example Usage (Commented out) ---
# try:
#     q_func, lines = parse_radmc_linelist('linelist_h2.inp')
#     print(f"Successfully parsed {len(lines['id'])} lines.")
# except Exception as e:
#     print(e)
def calculate_h2_opacity(filename, temperature_K, density_cm3):
    """
    Calculates the integrated absorption coefficient (alpha_int) for lines.
    Units: cm^-1 Hz (integrated over frequency)
    """
    # Constants (CGS)
    h = 6.626e-27      # erg s
    c = 2.9979e10      # cm/s
    k_B = 1.3806e-16   # erg/K
    
    # Conversion factors
    cm_inv_to_erg = h * c # Multiply E(cm^-1) by this to get E(erg)
    micron_to_cm = 1e-4
    
    # 1. Load Data
    Q_func, lines = parse_radmc_linelist(filename)
    
    # 2. Get Partition Function for input Temperature
    Q_T = Q_func(temperature_K)
    
    # 3. Calculate Physics per line
    lam_cm = lines['lam_microns'] * micron_to_cm
    nu = c / lam_cm  # Frequency in Hz
    
    E_low_erg = lines['E_low_cm'] * cm_inv_to_erg
    
    # Boltzmann Factor (Fraction of molecules in lower state)
    # n_lower / n_total = (g_low / Q) * exp(-E_low / kT)
    # Note: g_low is in the numerator of population, but cancels out in the 
    # final cross-section formula if we use A_ul.
    # We'll compute the integrated cross section per molecule sigma_int [cm^2 Hz]
    # sigma_int = (c^2 / 8 pi nu^2) * A_ul * (g_up / g_low) * (n_low / n_tot) * (1 - exp(-h nu / kT))
    
    # Simplified:
    # sigma_int = (c^2 / 8 pi nu^2) * A_ul * (g_up / Q) * exp(-E_low / kT) * (1 - exp(-h nu / kT))
    
    term1 = (c**2) / (8 * np.pi * nu**2)
    term2 = lines['A_ul']
    term3 = lines['g_up'] / Q_T
    term4 = np.exp(-E_low_erg / (k_B * temperature_K))
    # expm1 avoids cancellation when h*nu << k_B*T.
    stim_emission = -np.expm1(-(h * nu) / (k_B * temperature_K))
    
    sigma_int_per_molecule = term1 * term2 * term3 * term4 * stim_emission
    
    # Absorption Coefficient (integrated) = n_density * sigma_int
    alpha_int = density_cm3 * sigma_int_per_molecule
    
    return lines['lam_microns'], alpha_int, sigma_int_per_molecule


def calculate_single_line_alpha(target_id, T, n_H2, q_interp, line_data):
    """
    Calculates the integrated absorption coefficient (alpha_int) 
    for a specific line ID.
    
    Parameters:
    - target_id: The integer ID of the line in RADMC-3D linelist.
    - T: Temperature in Kelvin.
    - n_H2: H2 number density in cm^-3.
    - q_interp: Interpolation function for the partition function Q(T).
    - line_data: Dictionary containing parsed line parameters.
    
    Returns:
    - alpha_int (cm^-1 Hz), sigma_int (cm^2 Hz), wavelength (microns)
    """
    # 1. Physical constants in CGS
    h = 6.626e-27      # erg s
    c = 2.9979e10      # cm/s
    k_B = 1.3806e-16   # erg/K
    cm_inv_to_erg = h * c 
    
    # 2. Find the array index corresponding to the target_id
    idx_array = np.where(line_data['id'] == target_id)[0]
    if len(idx_array) == 0:
        raise ValueError(f"Line ID {target_id} not found.")
    idx = idx_array[0]
    
    # 3. Extract line parameters for this specific index
    lam_cm = line_data['lam_microns'][idx] * 1e-4
    A_ul = line_data['A_ul'][idx]
    E_low_erg = line_data['E_low_cm'][idx] * cm_inv_to_erg
    g_up = line_data['g_up'][idx]
    
    # 4. Evaluate variables at given Temperature
    nu = c / lam_cm
    Q_T = q_interp(T)
    
    # 5. Calculate the cross-section and absorption coefficient
    # Formula: sigma = (c^2 / 8*pi*nu^2) * A_ul * (g_up/Q) * exp(-E_low/kT) * (1 - exp(-hnu/kT))
    
    cross_section_prefactor = (c**2) / (8 * np.pi * nu**2)
    boltzmann_factor = (g_up / Q_T) * np.exp(-E_low_erg / (k_B * T))
    stim_emission = -np.expm1(-(h * nu) / (k_B * T))
    
    # Integrated cross-section per molecule (cm^2 Hz)
    sigma_int = cross_section_prefactor * A_ul * boltzmann_factor * stim_emission
    
    # Integrated absorption coefficient (cm^-1 Hz)
    alpha_int = n_H2 * sigma_int
    
    return alpha_int, sigma_int, line_data['lam_microns'][idx]



def _nonlte_alpha_and_source(populations, target_line, T, n_H2):
    """Integrated alpha (cm^-1 Hz) and source function (erg s^-1 cm^-2 Hz^-1 sr^-1)
    for a line, from non-LTE level fractions.

    ``target_line`` is ``(lower_level, upper_level, A_ul, nu_0, g_l, g_u)``.
    """
    h = 6.62607015e-27
    c = 2.99792458e10
    low, up, A_ul, nu_0, g_l, g_u = target_line
    x_l = populations.level_fraction(low, T, n_H2)
    x_u = populations.level_fraction(up, T, n_H2)
    ratio = np.maximum(x_l * g_u / np.maximum(x_u * g_l, 1e-300), 1e-300)
    alpha_int = ((c**2) / (8.0 * np.pi * nu_0**2) * A_ul * (g_u / g_l)
                 * n_H2 * x_l * (1.0 - 1.0 / ratio))
    source = (2.0 * h * nu_0**3 / c**2) / np.maximum(ratio - 1.0, 1e-30)
    return alpha_int, source


def ray_tracing1d(target_id, s_grid, T_array, n_H2_array, v_mac_array, q_interp, line_data,
                   I_bg_nu=0.0, vkms=0.0, widthkms=20.0, nlam=200,
                   populations=None):
    """
    1D Ray-Tracing Radiative Transfer solver with flexible grid and background settings.
    
    Parameters:
    s_grid: Grid boundary positions along the line of sight (cm), length N+1
    T_array: Gas temperature in each cell (K), length N
    n_H2_array: H2 number density in each cell (cm^-3), length N
    v_mac_array: Macroscopic line-of-sight velocity relative to observer (cm/s), length N
    q_interp, line_data: Parameters for the single line alpha calculation
    I_bg_nu: Background radiation intensity. Can be a scalar or a 1D array of length 'nlam'.
    vkms: Center velocity of the grid (km/s). Default is 0.0.
    widthkms: Half-width of the velocity grid (km/s). Default is 20.0.
    nlam: Number of frequency/velocity sampling points. Default is 200.
    """
    # Physical constants (CGS units)
    c = 2.9979e10; k_B = 1.3806e-16; m_H2 = 2.01588 * 1.6726e-24; h = 6.626e-27
    
    # Fetch the central frequency using the parameters of the first cell
    alpha_int_0, _, lam_um = calculate_single_line_alpha(target_id, T_array[0], n_H2_array[0], q_interp, line_data) 
    nu_0 = c / (lam_um * 1e-4)

    target_line = None
    if populations is not None:
        mdl = populations.model
        tidx = mdl.transition_index(target_id)
        lo, up = int(mdl.lower[tidx]), int(mdl.upper[tidx])
        target_line = (lo, up, mdl.A_ul[tidx], mdl.nu[tidx],
                       mdl.g[lo], mdl.g[up])
    
    # Construct the velocity and frequency grid (RADMC-3D style)
    v_start_cm = (vkms - widthkms) * 1e5
    v_end_cm = (vkms + widthkms) * 1e5
    v_obs_grid = np.linspace(v_start_cm, v_end_cm, nlam)
    nu_grid = nu_0 * (1.0 - v_obs_grid / c) 
    
    # Handle the background radiation input (scalar vs array)
    if np.isscalar(I_bg_nu):
        # Broadcast scalar to an array matching the frequency grid shape
        I_nu_current = np.full_like(nu_grid, I_bg_nu, dtype=np.float64)
    else:
        # Check if the array length matches nlam
        if len(I_bg_nu) != nlam:
            raise ValueError(f"I_bg_nu array length ({len(I_bg_nu)}) must match nlam ({nlam}).")
        I_nu_current = np.copy(I_bg_nu)
        
    tau_nu_total = np.zeros_like(nu_grid)
    N_cells = len(T_array)
    
    # Integrate from the far end towards the observer
    for i in range(N_cells):
        ds = s_grid[i+1] - s_grid[i]
        T_local = T_array[i]
        n_local = n_H2_array[i]
        v_mac = v_mac_array[i]
        
        # Calculate local properties
        if populations is None:
            alpha_int_local, _, _ = calculate_single_line_alpha(target_id, T_local, n_local, q_interp, line_data)
        else:
            alpha_int_local = _nonlte_alpha_and_source(
                populations, target_line, T_local, n_local)[0]
        v_th_local = np.sqrt(2.0 * k_B * T_local / m_H2)
        delta_nu_D_local = (nu_0 / c) * v_th_local
        
        # Account for macroscopic Doppler shift
        nu_center_local = nu_0 * (1.0 - v_mac / c)
        
        # Calculate local line profile
        phi_nu_local = (1.0 / (delta_nu_D_local * np.sqrt(np.pi))) * \
                       np.exp(-((nu_grid - nu_center_local)**2) / (delta_nu_D_local**2))
        
        # Local optical depth
        d_tau_nu = alpha_int_local * phi_nu_local * ds
        tau_nu_total += d_tau_nu
        
        # Local Source Function (Planck function)
        # Clip the exponent to avoid overflow in very cold cells; the Planck
        # function is effectively zero there.
        planck_x = np.minimum(h * nu_0 / (k_B * T_local), 700.0)
        B_nu_local = (2.0 * h * nu_0**3 / c**2) / np.expm1(planck_x)
        
        # Step forward in radiative transfer
        exp_d_tau = np.exp(-d_tau_nu)
        one_minus_exp = -np.expm1(-d_tau_nu)
        I_nu_current = I_nu_current * exp_d_tau + B_nu_local * one_minus_exp
        
    return v_obs_grid / 1e5, I_nu_current, tau_nu_total


def render_2d_image_rt(target_id, zgridf, T3d, gas3d, v3d, q_interp, line_data,
                       I_bg_nu=0.0, vkms=0.0, widthkms=10.0, nlam=200,
                       populations=None):
    """
    Computes the 2D emergent intensity image (Data Cube) from 3D gas distributions.
    Optimized for performance.
    """
    c = 2.9979e10; k_B = 1.3806e-16; m_H2 = 2.01588 * 1.6726e-24; h = 6.626e-27
    
    Nz, nx2, nx1 = T3d.shape
    
    # Pre-compute line properties ONCE before the loop
    idx_array = np.where(line_data['id'] == target_id)[0]
    if len(idx_array) == 0:
        raise ValueError(f"Line ID {target_id} not found.")
    idx = idx_array[0]
    
    lam_cm = line_data['lam_microns'][idx] * 1e-4
    A_ul = line_data['A_ul'][idx]
    E_low_erg = line_data['E_low_cm'][idx] * (h * c)
    g_up = line_data['g_up'][idx]
    
    nu_0 = c / lam_cm
    target_line = None
    if populations is not None:
        mdl = populations.model
        lo, up = int(mdl.lower[idx]), int(mdl.upper[idx])
        target_line = (lo, up, mdl.A_ul[idx], mdl.nu[idx],
                       mdl.g[lo], mdl.g[up])
    cross_section_prefactor = (c**2) / (8 * np.pi * nu_0**2)
    B_nu_prefactor = (2.0 * h * nu_0**3 / c**2)
    h_nu_k_B = (h * nu_0) / k_B
    E_low_k_B = E_low_erg / k_B
    
    # Setup global frequency/velocity grid
    v_start_cm = (vkms - widthkms) * 1e5
    v_end_cm = (vkms + widthkms) * 1e5
    v_obs_grid = np.linspace(v_start_cm, v_end_cm, nlam)
    nu_grid_1d = nu_0 * (1.0 - v_obs_grid / c) 
    nu_grid = nu_grid_1d[:, np.newaxis, np.newaxis]
    
    tau_nu_total = np.zeros((nlam, nx2, nx1), dtype=np.float64)
    if np.isscalar(I_bg_nu):
        I_nu_current = np.full((nlam, nx2, nx1), I_bg_nu, dtype=np.float64)
    else:
        I_nu_current = I_bg_nu[:, np.newaxis, np.newaxis] * np.ones((1, nx2, nx1), dtype=np.float64)

    # Ray-Tracing loop along the Line of Sight
    for i in range(Nz):
        T_local = T3d[i, :, :][np.newaxis, :, :]
        n_local = gas3d[i, :, :][np.newaxis, :, :]
        v_mac = v3d[i, :, :][np.newaxis, :, :]
        
        # Avoid zero/negative temperatures causing division by zero
        T_local = np.maximum(T_local, 1e-10)
        
        ds = (zgridf[i+1, :, :] - zgridf[i, :, :])[np.newaxis, :, :]
        
        if populations is None:
            # Inlined calculate_single_line_alpha for speed
            Q_T = q_interp(T_local)
            boltzmann_factor = (g_up / Q_T) * np.exp(-E_low_k_B / T_local)
            stim_emission = -np.expm1(-h_nu_k_B / T_local)

            sigma_int_local = cross_section_prefactor * A_ul * boltzmann_factor * stim_emission
            alpha_int_local = n_local * sigma_int_local
        else:
            alpha_int_local, B_nu_local = _nonlte_alpha_and_source(
                populations, target_line, T_local, n_local)
        
        # Thermal broadening
        v_th_local = np.sqrt(2.0 * k_B * T_local / m_H2)
        delta_nu_D_local = (nu_0 / c) * v_th_local
        
        nu_center_local = nu_0 * (1.0 - v_mac / c)
        
        # Profile calculation
        phi_nu_local = (1.0 / (delta_nu_D_local * np.sqrt(np.pi))) * \
                       np.exp(-((nu_grid - nu_center_local)**2) / (delta_nu_D_local**2))
        
        d_tau_nu = alpha_int_local * phi_nu_local * ds
        tau_nu_total += d_tau_nu
        
        if populations is None:
            # Local Source Function (Planck function)
            planck_x = np.minimum(h_nu_k_B / T_local, 700.0)
            B_nu_local = B_nu_prefactor / np.expm1(planck_x)
        
        # Radiative transfer equation
        exp_d_tau = np.exp(-d_tau_nu)
        one_minus_exp = -np.expm1(-d_tau_nu)
        I_nu_current = I_nu_current * exp_d_tau + B_nu_local * one_minus_exp
        
    return v_obs_grid / 1e5, I_nu_current, tau_nu_total


def render_2d_image_rt_loop(target_id, ygridf, T3d, gas3d, v3d, q_interp, line_data, 
                            I_bg_nu=0.0, vkms=0.0, widthkms=20.0, nlam=200):
    """
    Computes the 2D Data Cube using an intuitive, fail-safe nested loop approach.
    It loops over all spatial pixels (nx2, nx1) and calls the 1D ray-tracing function.
    
    Parameters:
    ygridf: 3D array of cell widths (ds) along the LoS. Shape (Ny, nx2, nx1).
    T3d: 3D array of gas temperature (K). Shape (Ny, nx2, nx1).
    gas3d: 3D array of H2 number density (cm^-3). Shape (Ny, nx2, nx1).
    v3d: 3D array of macroscopic LoS velocity (cm/s). Shape (Ny, nx2, nx1).
    ... [other parameters same as the 1D version]
    """
    Ny, nx2, nx1 = T3d.shape
    
    # Initialize the output Data Cubes
    I_nu_cube = np.zeros((nlam, nx2, nx1), dtype=np.float64)
    tau_nu_cube = np.zeros((nlam, nx2, nx1), dtype=np.float64)
    v_obs_grid_global = None
    
    # Check if I_bg_nu is a scalar or an array to pass safely to the 1D function
    is_scalar_bg = np.isscalar(I_bg_nu)
    
    print(f"Starting ray-tracing loop over {nx2}x{nx1} pixels...")
    
    # Loop over the y-axis of the image plane (nx2)
    for j in range(nx2):
        # Loop over the x-axis of the image plane (nx1)
        for k in range(nx1):
            
            # 1. Extract 1D arrays for the current Line of Sight (pixel [j, k])
            T_1d = T3d[:, j, k]
            n_H2_1d = gas3d[:, j, k]
            v_mac_1d = v3d[:, j, k]
            s_grid_1d = ygridf[:, j, k]
            
            # 2. Reconstruct the 1D grid boundaries (s_grid) required by the 1D function
            # The length of s_grid must be Ny + 1
            #s_grid_1d = np.zeros(Ny + 1)
            # Use cumulative sum of cell widths to get boundary coordinates starting from 0
            #s_grid_1d[1:] = np.cumsum(dy_1d)
            
            # 3. Call the previously defined, fully tested 1D ray-tracing function
            v_obs_grid, I_nu_1d, tau_nu_1d = ray_tracing1d(
                target_id=target_id, 
                s_grid=s_grid_1d, 
                T_array=T_1d, 
                n_H2_array=n_H2_1d, 
                v_mac_array=v_mac_1d, 
                q_interp=q_interp, 
                line_data=line_data,
                I_bg_nu=I_bg_nu, 
                vkms=vkms, 
                widthkms=widthkms, 
                nlam=nlam
            )
            
            # Save the velocity grid from the first successful ray
            if v_obs_grid_global is None:
                v_obs_grid_global = v_obs_grid
                
            # 4. Store the 1D result into the corresponding pixel of the 3D Data Cube
            I_nu_cube[:, j, k] = I_nu_1d
            tau_nu_cube[:, j, k] = tau_nu_1d
            
    print("Ray-tracing rendering completed.")
    return v_obs_grid_global, I_nu_cube, tau_nu_cube

# --- Example Usage ---
# Assuming 'q_interp' and 'line_data' are already loaded in memory:
# target_line_id = 48  # For example, ID 48 is usually S(1) at ~17.03 um
# T_gas = 1000.0       # K
# n_gas = 1e10         # cm^-3
# 
# alpha, sigma, wav = calculate_single_line_alpha(target_line_id, T_gas, n_gas, q_interp, line_data)
# print(f"Line: {wav:.4f} um, Alpha_int: {alpha:.4e} cm^-1 Hz")

# --- EXAMPLE USAGE ---
# You can run this if you have the file 'linelist_h2.inp' locally
if __name__ == '__main__': 
  try:
    from pathlib import Path
    file_name = str(Path(__file__).resolve().parent / 'data' / 'linelist_h2.inp')
    temp = 1000.0   # Kelvin
    dens = 1e10     # H2 molecules per cm^3
    
    wavelengths, opacity, sigma = calculate_h2_opacity(file_name, temp, dens)
    
    print(f"Calculated {len(wavelengths)} lines for H2 at {temp} K.")
    print(f"Example Line: {wavelengths[0]:.4f} microns")
    print(f"Integrated Cross Section: {sigma[0]:.4e} cm^2 Hz")
    print(f"Absorption Coeff: {opacity[0]:.4e} cm^-1 Hz")

  except FileNotFoundError:
    print("Please ensure 'linelist_h2.inp' is in the working directory.")
  except Exception as e:
    print(f"An error occurred: {e}")
