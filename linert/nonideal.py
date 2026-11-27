"""Non-ideal MHD transport coefficients from simulation chemistry.

The main routine, :func:`getAD`, computes the Ohmic, Hall, and ambipolar
diffusivities from the local magnetic field, density, temperature, electron
abundance, grain abundances, and ion abundances.  The implementation follows
the standard multi-fluid conductivity treatment and is independent of the
radiative-transfer pipeline.
"""

import re

import numpy as np

try:
    from molmass import Formula
except ImportError:  # pragma: no cover - optional dependency
    Formula = None

# Physical constants in CGS units.
mu = 2.3
k_B = 1.380649e-16
M_P = 1.6726219e-24
c = 2.997e10
e = 4.80321e-10
G = 6.674e-8
MUNIT = 1.98e33 * 0.8
TUNIT = 31556926.0
LUNIT = 1.49597871e13
M_E = 9.1093837e-28


def getAD(rho, data2, ionlist, grsize, out="etaA",
          ebeta=True, ibeta=True, grbeta=True, save=False, debug=False):
    """Compute non-ideal MHD coefficients for one snapshot.

    Parameters
    ----------
    rho : ndarray
        Gas density in simulation units.
    data2 : dict
        Chemistry snapshot containing ``b_mag``, ``T``, ``Gr-``, ``Gr+``,
        ``e-``, and the ion species named in ``ionlist``.
    ionlist : sequence of str
        Ion names, for example ``["HCO+", "N2H+"]``.
    grsize : float
        Grain radius in cm.
    out : {"etaA", "etaAs"}
        Return the Ohmic diffusivity or the ambipolar diffusivity.
    ebeta, ibeta, grbeta : bool
        Use the full drift-dependent Hall parameters for electrons, ions,
        and grains.  If False, use the common analytic approximations.
    save : bool
        Write the intermediate abundances and Hall parameters to ``.npy``.
    debug : bool
        Print representative Hall parameters.

    Returns
    -------
    ndarray
        The requested diffusivity.
    """
    if Formula is None:
        raise ImportError("molmass is required by linert.nonideal.getAD")

    rhod = 2.5
    grmass = 4.0 / 3.0 * rhod * grsize**3
    mp = M_P

    b = data2["b_mag"]
    n_15 = rho / 1.0e15
    rhocgs = rho * M_P * mu
    rhocgs0 = rho * M_P
    T_100 = data2["T"] / 1.0e2

    # Collision-rate coefficients (cm^3 s^-1) for electrons, grains, and ions.
    sv_e = lambda T100: 8.3e-9 * np.where(T100 < 1.0, 1.0, np.sqrt(T100))
    sv_gr = lambda r_dust, T100: np.where(
        4.0e-3 * np.sqrt(T100) * (r_dust / 1.0e-4)**2 < 1.3e-9,
        1.3e-9,
        4.0e-3 * np.sqrt(T100) * (r_dust / 1.0e-4)**2,
    )
    sv_i = lambda redumass: 2.0e-9 * np.sqrt(1.0 / redumass)

    gamma_e = sv_e(T_100) / (mu * mp + M_E)
    beta_e1 = e * b / (M_E * c * gamma_e * rhocgs)

    gamma_gr = sv_gr(grsize, T_100) / (mu * mp + grmass)
    beta_gr = e * b / (grmass * c * gamma_gr * rhocgs)

    if debug:
        print("beta_gr_const", e / (c * 1.3e-9 * 1e15 * mp))
        print("beta_e_const", e / (c * 8.3e-9 * 1e15 * mp * M_E / (M_E + mp * mu)))
        print("beta_e1", beta_e1[0, -1, :])

    if not grbeta:
        beta_gr = b / n_15 * np.minimum(
            3.2e-3, 1.0e-9 / np.sqrt(T_100) / (grsize / 1.0e-4)**2
        )

    if not ebeta:
        beta_e = 2.1 * b / n_15 * np.minimum(1.0, np.sqrt(T_100))
    else:
        beta_e = beta_e1

    if not ibeta:
        beta_i = 3.3e-3 * b / n_15

    n_grn = data2["Gr-"]
    n_grp = data2["Gr+"]
    n_e = data2["e-"]

    # Conductivity components from grains and electrons.
    sig_o = e * c / b * ((n_grn + n_grp) * beta_gr + n_e * beta_e)
    sig_h = e * c / b * (
        (-n_grn + n_grp) / (1.0 + beta_gr**2)
        - n_e / (1.0 + beta_e**2)
    )
    sig_p = e * c / b * (
        (n_grn + n_grp) * beta_gr / (1.0 + beta_gr**2)
        + n_e * beta_e / (1.0 + beta_e**2)
    )

    ionp = re.compile(r".*\+")
    ionn = re.compile(r".*-")
    gamrhoi = 0.0
    ionsum = np.zeros_like(b)

    for ion in ionlist:
        matchp = ionp.match(ion)
        matchn = ionn.match(ion)
        if matchp:
            z_ion = 1.0
        elif matchn:
            z_ion = -1.0
        else:
            z_ion = 0.0

        mmol = Formula(ion).mass
        if debug:
            print(ion, mmol, z_ion)

        n_ion = data2[ion]
        ionsum += n_ion

        # Reduced mass and ion-neutral collision rate.
        redm = mmol * mu / (mmol + mu)
        gamma_i = sv_i(redm) / (redm + mu) / mp
        gamrhoi += gamma_i * rhocgs0 * n_ion * mmol * mp

        beta_i = e * b / (c * mmol * mp * gamma_i * rhocgs)
        if not ibeta:
            beta_i = 3.3e-3 * b / n_15

        sig_o += e * c / b * n_ion * beta_i
        sig_h += e * c / b * z_ion * n_ion / (1.0 + beta_i**2)
        sig_p += e * c / b * n_ion * beta_i / (1.0 + beta_i**2)

    gamrhoi += gamma_gr * rhocgs0 * (n_grn + n_grp) * grmass

    eta_o = c * c / 4.0 / np.pi / sig_o
    eta_h = c * c / 4.0 / np.pi * sig_h / (sig_h**2 + sig_p**2)
    eta_a = c * c / 4.0 / np.pi * sig_p / (sig_h**2 + sig_p**2) - eta_o
    eta_as = b * b / gamrhoi / 4.0 / np.pi

    if save:
        np.save("n_grn.npy", n_grn)
        np.save("n_grp.npy", n_grp)
        np.save("ionsum.npy", ionsum)
        np.save("n_e.npy", n_e)
        np.save("beta_e.npy", beta_e)
        np.save("beta_gr.npy", beta_gr)

    if out == "etaA":
        return eta_a
    elif out == "etaAs":
        return eta_as
    else:
        raise ValueError("out must be 'etaA' or 'etaAs'")


def vBang(data):
    """Return the angle between the velocity and magnetic-field vectors.

    Parameters
    ----------
    data : dict
        Snapshot containing ``Bcc1``, ``Bcc2``, ``Bcc3`` and ``vel1``,
        ``vel2``, ``vel3``.

    Returns
    -------
    ndarray
        Angle in radians.
    """
    br = data["Bcc1"]
    bt = data["Bcc2"]
    bf = data["Bcc3"]

    vr = data["vel1"]
    vt = data["vel2"]
    vf = data["vel3"]

    dot_product = (vr * br) + (vt * bt) + (vf * bf)

    bmag = np.sqrt(br**2 + bt**2 + bf**2)
    vmag = np.sqrt(vr**2 + vt**2 + vf**2)

    cos_gamma = np.zeros_like(dot_product)
    non_zero = (vmag > 0) & (bmag > 0)
    cos_gamma[non_zero] = dot_product[non_zero] / (
        vmag[non_zero] * bmag[non_zero]
    )

    # Guard against floating-point overshoot before arccos.
    cos_gamma = np.clip(cos_gamma, -1.0, 1.0)
    return np.arccos(cos_gamma)
