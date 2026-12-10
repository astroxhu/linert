#!/usr/bin/env python3
"""Physical constants, dust opacity and dust-distribution helpers.

Everything in this module is plain NumPy (plus one Numba binary search); no
Monte Carlo, grid geometry or I/O lives here.  It is shared by
:mod:`mc.mctherm` and :mod:`mc.scatter_camera`.
"""

import warnings

import numpy as np
from numba import njit

# Physical constants (CGS) and dust helpers shared by both drivers.
C = 2.99792458e10
H = 6.62607015e-27
K_B = 1.380649e-16
M_P = 1.6726219e-24
G = 6.67430e-8
AU = 1.49597871e13
R_SUN = 6.957e10
M_SUN = 1.98847e33


def read_dust_opacity(path, wavelength_micron):
    """Read and log-interpolate kabs, ksca and g from an OpTool table.

    The OpTool ``dustkappa`` format stores two single-value header records
    (format flag and number of wavelengths) followed by four columns:
    wavelength [micron], kabs [cm^2/g], ksca [cm^2/g] and the asymmetry
    parameter g.  Absorption and scattering are interpolated linearly in
    log(lambda)-log(kappa); g is interpolated linearly in log(lambda).
    """
    # RADMC/OpTool files contain two standalone numeric header records
    # (iformat and nlambda), so select only the four-column data records.
    rows = []
    with open(path, "r", encoding="utf-8") as stream:
        for line in stream:
            fields = line.split()
            if len(fields) < 4 or fields[0].startswith("#"):
                continue
            try:
                rows.append([float(value) for value in fields[:4]])
            except ValueError:
                continue
    table = np.asarray(rows, dtype=np.float64)
    if table.ndim != 2 or table.shape[1] < 4 or table.shape[0] < 2:
        raise ValueError(f"Expected at least two four-column rows in {path}")

    lam, kabs, ksca, g = table[:, :4].T
    order = np.argsort(lam)
    lam, kabs, ksca, g = lam[order], kabs[order], ksca[order], g[order]
    # Drop duplicated wavelengths (some tables repeat the first/last row).
    unique = np.concatenate(([True], np.diff(lam) > 0.0))
    lam, kabs, ksca, g = lam[unique], kabs[unique], ksca[unique], g[unique]
    if not np.all(np.isfinite(np.concatenate((lam, kabs, ksca, g)))):
        raise ValueError(f"non-finite value in opacity table {path}")
    if np.any(lam <= 0.0):
        raise ValueError(f"non-positive wavelength in opacity table {path}")
    if np.any(kabs < 0.0) or np.any(ksca < 0.0):
        raise ValueError(f"negative dust opacity in {path}")
    if wavelength_micron <= 0.0:
        raise ValueError("wavelength must be positive")
    if wavelength_micron < lam[0] or wavelength_micron > lam[-1]:
        raise ValueError(
            f"wavelength {wavelength_micron:g} micron is outside opacity "
            f"table range [{lam[0]:g}, {lam[-1]:g}] micron"
        )

    # A floor keeps log(0) finite for tables that vanish on either side.
    floor = np.finfo(float).tiny
    log_lam = np.log(lam)
    x = np.log(wavelength_micron)
    return (
        float(np.exp(np.interp(x, log_lam, np.log(np.maximum(kabs, floor))))),
        float(np.exp(np.interp(x, log_lam, np.log(np.maximum(ksca, floor))))),
        float(np.interp(x, log_lam, np.clip(g, -1.0, 1.0))),
    )


def stellar_lnu_blackbody(wavelength_micron, temperature, radius_rsun):
    """Blackbody spectral luminosity L_nu in erg s^-1 Hz^-1."""
    nu = C / (wavelength_micron * 1.0e-4)
    bnu = (2.0 * H * nu**3 / C**2) / np.expm1(H * nu / (K_B * temperature))
    radius = radius_rsun * R_SUN
    return 4.0 * np.pi**2 * radius**2 * bnu


def planck_bnu(temperature, wavelength_micron):
    """Blackbody specific intensity B_nu in erg s^-1 cm^-2 Hz^-1 sr^-1."""
    temperature = np.maximum(np.asarray(temperature, dtype=np.float64), 1.0e-30)
    nu = C / (wavelength_micron * 1.0e-4)
    exponent = np.minimum(H * nu / (K_B * temperature), 700.0)
    return (2.0 * H * nu**3 / C**2) / np.expm1(exponent)


def radial_optical_depth(rho_dust, rf_au, kappa_ext):
    """Optical depth from the inner radial face to each cell centre."""
    dr_cm = np.diff(rf_au) * AU
    dtau = np.maximum(rho_dust, 0.0) * kappa_ext * dr_cm[None, None, :]
    tau_before = np.cumsum(dtau, axis=-1) - dtau
    return tau_before + 0.5 * dtau


def hg_phase_function(cos_theta, g):
    """Henyey--Greenstein phase function, normalized over 4 pi sr.

    ``cos_theta`` is the cosine between the incoming and outgoing photon
    propagation directions, so g > 0 favours forward scattering.
    """
    g = float(np.clip(g, -0.999999, 0.999999))
    denominator = np.maximum(1.0 + g * g - 2.0 * g * cos_theta, 1.0e-14)
    return (1.0 - g * g) / (4.0 * np.pi * denominator**1.5)


def gas_temperature(data, field, expected_shape):
    """Read a temperature field in K and check it against the hydro grid."""
    if field not in data:
        raise KeyError(f"temperature field {field!r} not found in out2")
    temperature = np.asarray(data[field], dtype=np.float64)
    if temperature.shape != expected_shape:
        raise ValueError("out1 density and out2 temperature have different shapes")
    return temperature


def make_dust_density(gas_density, temperature, rf, thetaf, args):
    """Apply settling and survival masks to the gas density distribution."""
    # Force float64 before r**3 below; Athena coordinate arrays are commonly
    # float32, whose range is insufficient for (r * AU)**3.
    rf = np.asarray(rf, dtype=np.float64)
    thetaf = np.asarray(thetaf, dtype=np.float64)
    gas_density = np.asarray(gas_density, dtype=np.float64)
    temperature = np.asarray(temperature, dtype=np.float64)
    rc = 0.5 * (rf[:-1] + rf[1:])
    thetac = 0.5 * (thetaf[:-1] + thetaf[1:])
    rr = rc[None, None, :]
    tt = thetac[None, :, None]
    cylindrical_r = rr * np.sin(tt)
    height = rr * np.cos(tt)

    hd_over_hg = args.dust_scale_height_ratio
    ratio = np.full(gas_density.shape, args.dust_to_gas, dtype=np.float64)
    if hd_over_hg != 1.0:
        # Use the temperature in the cell nearest the midplane to define Hg.
        midplane_index = int(np.argmin(np.abs(thetac - 0.5 * np.pi)))
        temperature_mid = temperature[:, midplane_index:midplane_index + 1, :]
        hg = np.sqrt(
            K_B * np.maximum(temperature_mid, 0.0)
            * (rr * AU)**3
            / (args.mean_molecular_weight * M_P * G * args.star_mass * M_SUN)
        ) / AU
        exponent = -0.5 * (height / np.maximum(hg, np.finfo(float).tiny))**2
        exponent *= 1.0 / hd_over_hg**2 - 1.0
        enhancement = np.exp(np.clip(exponent, -745.0, 700.0))
        if getattr(args, "dust_column_conserve", True):
            # Keep the vertically integrated dust-to-gas ratio at its input
            # value, so settling concentrates dust instead of destroying it.
            enhancement /= hd_over_hg
        ratio = args.dust_to_gas * enhancement

    z_over_r = np.abs(height) / np.maximum(cylindrical_r, np.finfo(float).tiny)
    survives = ((temperature <= args.dust_temp_max)
                & (z_over_r <= args.dust_z_over_r_max))
    return np.where(survives, gas_density * ratio, 0.0)


def dust_mass(rho_dust, rf, thetaf, phif):
    """Integrate the dust mass density [g cm^-3] over the spherical grid."""
    rho_dust = np.asarray(rho_dust, dtype=np.float64)
    rf = np.asarray(rf, dtype=np.float64)
    thetaf = np.asarray(thetaf, dtype=np.float64)
    dr3 = (rf[1:]**3 - rf[:-1]**3) / 3.0
    dcos = np.cos(thetaf[:-1]) - np.cos(thetaf[1:])
    nphi = rho_dust.shape[0]
    if nphi == 1:
        dphi = np.array([2.0 * np.pi])
    else:
        phif = np.asarray(phif, dtype=np.float64)
        dphi = np.diff(phif)
    volume = dphi[:, None, None] * dcos[None, :, None] * dr3[None, None, :]
    mass = float(np.sum(rho_dust * volume) * AU**3)
    if thetaf[-1] <= 0.5 * np.pi + 1.0e-4:
        mass *= 2.0  # the grid stores only the upper half of a mirror disk
    return mass


@njit(inline="always", cache=True)
def _sample_cdf(cdf, u):
    lo = 0
    hi = cdf.shape[0] - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if cdf[mid] < u:
            lo = mid + 1
        else:
            hi = mid
    return lo


#: Blackbody presets for the ``--star`` option: T [K], R [solar radii].
STAR_PRESETS = {
    "solar": (5780.0, 1.0),
    "ttauri": (4250.0, 2.3),
}


def resolve_star(args):
    """Resolve ``--star`` / ``--star-temp`` / ``--star-radius``.

    ``--star`` picks a preset (``solar`` is the default); an explicit
    ``--star-temp`` or ``--star-radius`` overrides the preset and makes the
    ``--star`` option inert (with a warning).  The effective parameters are
    also written back into ``args`` and announced on stdout, so a run can be
    traced from its log.
    """
    explicit = (args.star_temp is not None) or (args.star_radius is not None)
    kind = args.star or "solar"
    if args.star is not None and explicit:
        warnings.warn(
            "--star is ignored because --star-temp/--star-radius were given",
            stacklevel=2)
        kind = "custom"
    elif explicit:
        kind = "custom"

    temperature, radius = STAR_PRESETS.get(kind, STAR_PRESETS["solar"])
    if args.star_temp is not None:
        temperature = args.star_temp
    if args.star_radius is not None:
        radius = args.star_radius

    args.star_temp = temperature
    args.star_radius = radius
    if kind == "solar":
        print("star: solar (5780 K, 1 Rsun); we suggest T Tauri parameters "
              "for a disk, e.g. --star ttauri "
              "(--star-temp 4250 --star-radius 2.3)")
    elif kind == "ttauri":
        print(f"star: T Tauri preset (4250 K, 2.3 Rsun)")
    else:
        print(f"star: T = {temperature:g} K, R = {radius:g} Rsun "
              f"(--star ignored)")
    return temperature, radius
