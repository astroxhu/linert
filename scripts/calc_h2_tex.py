"""Estimate the temperature required to populate H2 upper levels.

For each of the H2 S(1)-S(9) transitions, the script finds the gas
temperature at which a chosen fraction of the total H2 population lies in
levels at or above the line's upper level.  This is useful for judging which
lines trace warm gas in an LTE calculation.
"""

import argparse

import numpy as np
from scipy.optimize import brentq

from linert import DATA_DIR
from linert.emission_lte import parse_radmc_linelist


def calculate_excitation_stats(linelist_file=None, target_fraction=0.1):
    """
    1. Extracts excitation energies (E_up) for H2 S(1)-S(9).
    2. Collects all unique energy levels from the linelist.
    3. Finds the temperature T where the sum of populations of all levels
       with E >= E_up is equal to target_fraction (e.g., 10%).
    """
    if linelist_file is None:
        linelist_file = DATA_DIR / "linelist_h2.inp"

    # Conversion from cm^-1 to Kelvin (hc/kB).
    k_B_inv = 1.438776

    # 1. Parse linelist
    print(f"Reading {linelist_file}...")
    q_interp, lines_data = parse_radmc_linelist(linelist_file)

    # 2. Extract unique energy levels (E, g)
    print("Collecting unique energy levels...")
    levels = {}
    for elo, eup, glo, gup in zip(lines_data['E_low_cm'], lines_data['E_up_cm'], 
                                   lines_data['g_low'], lines_data['g_up']):
        levels[elo] = glo
        levels[eup] = gup
    
    # Convert to sorted arrays for fast computation
    all_E_cm = np.array(sorted(levels.keys()))
    all_g = np.array([levels[e] for e in all_E_cm])
    all_E_K = all_E_cm * k_B_inv

    # 3. Define target lines
    target_lines = [
        ('S(1)', 17.035), ('S(2)', 12.279), ('S(3)', 9.665),
        ('S(4)', 8.025),  ('S(5)', 6.909),  ('S(6)', 6.109),
        ('S(7)', 5.511),  ('S(8)', 5.053),  ('S(9)', 4.695)
    ]

    def get_fraction_above(T, E_ref_K):
        """Calculates sum(g * exp(-E/T)) / Q_calc(T) for all E >= E_ref"""
        if T <= 0: return 0.0
        # Populations of ALL levels collected from the linelist
        weights = all_g * np.exp(-all_E_K / T)
        mask = all_E_K >= E_ref_K
        num = np.sum(weights[mask])
        den = np.sum(weights) # Consistent denominator
        return num / den

    print(f"\n{'Line':<5} | {'E_up [K]':<10} | {'T for >' + str(int(target_fraction*100)) + '% [K]':<15}")
    print("-" * 40)

    results = []
    for name, lam in target_lines:
        idx = np.argmin(np.abs(lines_data['lam_microns'] - lam))
        e_up_k = lines_data['E_up_cm'][idx] * k_B_inv
        
        # Find T such that get_fraction_above(T, e_up_k) == target_fraction
        # Range: 10 K to 20000 K (H2 dissociates above ~4500K anyway)
        try:
            # Check boundaries first
            f_low = get_fraction_above(10.0, e_up_k) - target_fraction
            f_high = get_fraction_above(20000.0, e_up_k) - target_fraction
            
            if f_low * f_high > 0:
                if f_high < 0:
                    t_req = "> 20000"
                else:
                    t_req = "< 10"
            else:
                t_req = brentq(lambda t: get_fraction_above(t, e_up_k) - target_fraction, 10.0, 20000.0)
                t_req = f"{t_req:.1f}"
        except Exception:
            t_req = "Error"
            
        print(f"{name:<5} | {e_up_k:<10.1f} | {t_req:<15}")
        results.append((name, e_up_k, t_req))

    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Find the temperature that populates an H2 line."
    )
    parser.add_argument(
        "--linelist",
        type=str,
        default=None,
        help="Path to the RADMC-3D line list (default: bundled H2 list).",
    )
    parser.add_argument(
        "--fraction",
        type=float,
        default=0.1,
        help="Target fraction of the population above the upper level.",
    )
    args = parser.parse_args()
    calculate_excitation_stats(args.linelist, args.fraction)
