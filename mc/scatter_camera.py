#!/usr/bin/env python3
"""RADMC-3D-style scattering source function + camera ray tracing.

Two-stage algorithm, following RADMC-3D:

1. Scattering Monte Carlo accumulates the angle-averaged scattering emissivity
   j_scat = alpha_sca * J on the spherical grid.  Events are sampled in
   scattering optical depth; absorption is continuous (Lucy 1999); the source
   contribution of each path segment is dtau_sca * E_avg / (V * 4 pi).
2. A camera ray tracer integrates the formal solution along each pixel's 3-D
   line of sight:
       I <- I exp(-dtau) + (j_scat + j_therm)/alpha_ext * (1 - exp(-dtau))

The grid is the full spherical grid (nphi, ntheta, nr), with periodic phi and an
optional half-disk mirror.  For nphi=1 this is exactly RADMC-3D's 2-D
axisymmetric mode.  Scattering is isotropic (scattering_mode=1); the angle-
dependent source function of Henyey-Greenstein scattering is not implemented
here.
"""

import argparse
import math
import os
import sys
import time

import numpy as np
from numba import get_num_threads, njit, prange, set_num_threads

# Optional: only the Athena++ snapshot mode needs the local ``pypackage``.
sys.path.append("/Users/xiaohu/Google Drive/Research/pypackage")
try:
    import my_athena_read
except ImportError:  # RADMC-3D-directory mode works without it
    my_athena_read = None

# Physical constants and the small set of helpers shared with mctherm.py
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

INV_2POW53 = 1.0 / 9007199254740992.0
GOLDEN = np.uint64(0x9E3779B97F4A7C15)
MIX_A = np.uint64(0xBF58476D1CE4E5B9)
MIX_B = np.uint64(0x94D049BB133111EB)
PHOTON_SALT = np.uint64(0xD1B54A32D192ED03)


@njit(inline="always", cache=True)
def _rand(state):
    state = state + GOLDEN
    z = state
    z = (z ^ (z >> np.uint64(30))) * MIX_A
    z = (z ^ (z >> np.uint64(27))) * MIX_B
    z = z ^ (z >> np.uint64(31))
    return state, float(z >> np.uint64(11)) * INV_2POW53


@njit(inline="always", cache=True)
def _search_right(table, value):
    lo = 0
    hi = table.shape[0]
    while lo < hi:
        mid = (lo + hi) // 2
        if table[mid] <= value:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(inline="always", cache=True)
def _index(x, y, z, rf, thetaf, phif, half_disk, half_pi, pi):
    radius = math.sqrt(x * x + y * y + z * z)
    nr = rf.shape[0] - 1
    if radius < rf[0] or radius >= rf[nr]:
        return -1, -1, -1
    cos_theta = z / radius
    if cos_theta > 1.0:
        cos_theta = 1.0
    elif cos_theta < -1.0:
        cos_theta = -1.0
    theta = math.acos(cos_theta)
    if half_disk and theta > half_pi:
        theta = pi - theta
    phi = math.atan2(y, x)
    if phi < 0.0:
        phi += 2.0 * pi
    ir = _search_right(rf, radius) - 1
    it = _search_right(thetaf, theta) - 1
    nt = thetaf.shape[0] - 1
    if ir < 0 or ir >= nr or it < 0 or it >= nt:
        return -1, -1, -1
    nphi = phif.shape[0] - 1
    if nphi == 1:
        ip = 0
    else:
        ip = _search_right(phif, phi) - 1
        if ip < 0:
            ip = 0
        elif ip >= nphi:
            ip = nphi - 1
    return ir, it, ip


@njit(inline="always", cache=True)
def _two_roots(a, b, c):
    if abs(a) < 1.0e-15:
        if abs(b) < 1.0e-15:
            return -1.0, -1.0
        return -c / b, -1.0
    discriminant = b * b - 4.0 * a * c
    if discriminant < 0.0:
        return -1.0, -1.0
    root = math.sqrt(discriminant)
    return (-b - root) / (2.0 * a), (-b + root) / (2.0 * a)


@njit(inline="always", cache=True)
def _sphere_roots(x, y, z, dx, dy, dz, radius2):
    b = x * dx + y * dy + z * dz
    c = x * x + y * y + z * z - radius2
    return _two_roots(1.0, 2.0 * b, c)


@njit(inline="always", cache=True)
def _cone_roots(x, y, z, dx, dy, dz, sin2, cos2):
    a = dz * dz * sin2 - (dx * dx + dy * dy) * cos2
    b = 2.0 * (z * dz * sin2 - (x * dx + y * dy) * cos2)
    c = z * z * sin2 - (x * x + y * y) * cos2
    return _two_roots(a, b, c)


@njit(inline="always", cache=True)
def _phi_root(x, y, z, dx, dy, dz, phi0):
    # Plane through the z-axis: -sin(phi0) x + cos(phi0) y = 0
    a = -math.sin(phi0) * dx + math.cos(phi0) * dy
    b = -math.sin(phi0) * x + math.cos(phi0) * y
    if abs(a) < 1.0e-15:
        return -1.0
    t = -b / a
    return t if t > 0.0 else -1.0


@njit(inline="always", cache=True)
def _distance_to_boundary(x, y, z, dx, dy, dz, ir, it, ip,
                          rf, rf2, thetaf, ts2, tc2, phif,
                          half_disk, half_pi, pi):
    s0, s1 = _sphere_roots(x, y, z, dx, dy, dz, rf2[ir])
    s2, s3 = _sphere_roots(x, y, z, dx, dy, dz, rf2[ir + 1])
    c0, c1 = _cone_roots(x, y, z, dx, dy, dz, ts2[it], tc2[it])
    c2, c3 = _cone_roots(x, y, z, dx, dy, dz, ts2[it + 1], tc2[it + 1])
    p0 = _phi_root(x, y, z, dx, dy, dz, phif[ip])
    p1 = _phi_root(x, y, z, dx, dy, dz, phif[ip + 1])
    best = 1.0e300
    for t in (s0, s1, s2, s3, c0, c1, c2, c3, p0, p1):
        if t <= 1.0e-10 or t >= best:
            continue
        nudge = 1.0e-9 if 1.0e-9 * t < 1.0e-9 else 1.0e-9 * t
        ir2, it2, ip2 = _index(x + dx * (t + nudge),
                               y + dy * (t + nudge),
                               z + dz * (t + nudge),
                               rf, thetaf, phif, half_disk, half_pi, pi)
        if ir2 != ir or it2 != it or ip2 != ip:
            best = t
    if best >= 1.0e299:
        dr = rf[ir + 1] - rf[ir]
        radius = math.sqrt(x * x + y * y + z * z)
        dtheta = (thetaf[it + 1] - thetaf[it]) * radius
        dphi = (phif[ip + 1] - phif[ip]) * radius
        best = 0.5 * min(dr, dtheta, dphi)
        if best < 1.0e-8:
            best = 1.0e-8
    return best


@njit(inline="always", cache=True)
def _cross_cavity(x, y, z, dx, dy, dz, rf, rf2):
    pdot = x * dx + y * dy + z * dz
    discriminant = pdot * pdot + rf2[0] - (x * x + y * y + z * z)
    if discriminant <= 0.0:
        return None
    distance = -pdot + math.sqrt(discriminant)
    if distance <= 0.0:
        return None
    distance += rf[0] * 1.0e-9
    return x + dx * distance, y + dy * distance, z + dz * distance


@njit(inline="always", cache=True)
def _random_dir(dx, dy, dz, state):
    # Azimuthal rotation around the incoming direction is not needed for
    # isotropic scattering; draw a fresh isotropic direction.
    state, mu = _rand(state)
    state, phi = _rand(state)
    mu = 2.0 * mu - 1.0
    phi *= 2.0 * math.pi
    st = math.sqrt(max(0.0, 1.0 - mu * mu))
    return state, st * math.cos(phi), st * math.sin(phi), mu


@njit(parallel=True, cache=True)
def _scattering_source(nchunks, nphot, seed,
                       density, rf, rf2, thetaf, ts2, tc2, phif,
                       half_disk, kappa_abs, kappa_sca, vol,
                       packet_lnu, tau_abs_max, max_scatter,
                       src_chunks, stats_chunks):
    half_pi = 0.5 * math.pi
    pi = math.pi
    rf0 = rf[0]
    vacuum_step = 0.02 * rf[rf.shape[0] - 1]
    for chunk in prange(nchunks):
        local_src = src_chunks[chunk]
        for iphot in range(chunk, nphot, nchunks):
            state = np.uint64(seed) ^ (np.uint64(iphot + 1) * PHOTON_SALT)
            state, dx = _rand(state)
            state, dy = _rand(state)
            state, dz = _rand(state)
            dx = 2.0 * dx - 1.0
            dy = 2.0 * dy - 1.0
            dz = 2.0 * dz - 1.0
            norm = math.sqrt(dx * dx + dy * dy + dz * dz)
            if norm < 1.0e-8:
                norm = 1.0
            dx /= norm
            dy /= norm
            dz /= norm
            x = dx * rf0 * (1.0 + 1.0e-9)
            y = dy * rf0 * (1.0 + 1.0e-9)
            z = dz * rf0 * (1.0 + 1.0e-9)
            energy = packet_lnu
            tau_abs = 0.0
            escaped = False
            finished = False
            for _ in range(max_scatter):
                state, u = _rand(state)
                if u < 1.0e-300:
                    u = 1.0e-300
                remaining = -math.log(u)
                while True:
                    r2 = x * x + y * y + z * z
                    if r2 < rf2[0]:
                        pdot = x * dx + y * dy + z * dz
                        disc = pdot * pdot + rf2[0] - r2
                        if disc <= 0.0:
                            escaped = True
                            break
                        dist = -pdot + math.sqrt(disc)
                        if dist <= 0.0:
                            escaped = True
                            break
                        dist += rf[0] * 1.0e-9
                        x += dx * dist
                        y += dy * dist
                        z += dz * dist
                        continue
                    ir, it, ip = _index(x, y, z, rf, thetaf, phif,
                                        half_disk, half_pi, pi)
                    if ir < 0:
                        if r2 >= rf2[rf2.shape[0] - 1]:
                            escaped = True
                            break
                        x += dx * vacuum_step
                        y += dy * vacuum_step
                        z += dz * vacuum_step
                        continue
                    rho = density[ip, it, ir]
                    if rho < 0.0:
                        rho = 0.0
                    a_s = rho * kappa_sca
                    a_a = rho * kappa_abs
                    t_exit = _distance_to_boundary(
                        x, y, z, dx, dy, dz, ir, it, ip,
                        rf, rf2, thetaf, ts2, tc2, phif,
                        half_disk, half_pi, pi)
                    dts_full = a_s * t_exit * AU
                    dta_full = a_a * t_exit * AU
                    if dts_full >= remaining and dts_full > 0.0:
                        frac = remaining / dts_full
                        ds = t_exit * frac
                        dts = remaining
                        dta = dta_full * frac
                        if dta > 1.0e-12:
                            xp = math.exp(-dta)
                            xavg = (1.0 - xp) / dta
                        else:
                            xp = 1.0
                            xavg = 1.0
                        local_src[ip, it, ir] += (
                            dts * energy * xavg
                            / (vol[ip, it, ir] * 12.566370614359172))
                        energy *= xp
                        tau_abs += dta
                        move = ds + (1.0e-9 if 1.0e-9 * ds < 1.0e-9
                                     else 1.0e-9 * ds)
                        x += dx * move
                        y += dy * move
                        z += dz * move
                        break
                    if dts_full > 0.0:
                        if dta_full > 1.0e-12:
                            xp = math.exp(-dta_full)
                            xavg = (1.0 - xp) / dta_full
                        else:
                            xp = 1.0
                            xavg = 1.0
                        local_src[ip, it, ir] += (
                            dts_full * energy * xavg
                            / (vol[ip, it, ir] * 12.566370614359172))
                        energy *= xp
                        tau_abs += dta_full
                    move = t_exit + (1.0e-9 if 1.0e-9 * t_exit < 1.0e-9
                                     else 1.0e-9 * t_exit)
                    x += dx * move
                    y += dy * move
                    z += dz * move
                    remaining -= dts_full
                    if tau_abs >= tau_abs_max or energy < 1.0e-14:
                        finished = True
                        break
                if escaped or finished:
                    break
                state, dx, dy, dz = _random_dir(dx, dy, dz, state)
            if escaped:
                stats_chunks[chunk, 0] += 1
            elif finished:
                stats_chunks[chunk, 1] += 1
            else:
                stats_chunks[chunk, 2] += 1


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


@njit(inline="always", cache=True)
def _planck_nu(temp, nu):
    if temp <= 0.0:
        return 0.0
    x = H * nu / (K_B * temp)
    if x > 700.0:
        return 0.0
    return (2.0 * H * nu**3 / C**2) / math.expm1(x)


@njit(parallel=True, cache=True)
def _thermal_source(nchunks, nphot, seed,
                    density, bnu, rf, rf2, thetaf, ts2, tc2, phif,
                    half_disk, kappa_abs, kappa_sca, vol, cell_cdf,
                    packet_lum, max_scatter, src_chunks):
    """Emit monochromatic thermal packets and accumulate the scattering source."""
    half_pi = 0.5 * math.pi
    pi = math.pi
    rf0 = rf[0]
    vacuum_step = 0.02 * rf[rf.shape[0] - 1]
    kappa_ext = kappa_abs + kappa_sca
    albedo = kappa_sca / kappa_ext
    nr = rf.shape[0] - 1
    nt = thetaf.shape[0] - 1
    for chunk in prange(nchunks):
        local_src = src_chunks[chunk]
        for iphot in range(chunk, nphot, nchunks):
            state = np.uint64(seed) ^ (np.uint64(iphot + 1)
                                       * np.uint64(0xD1B54A32D192ED03))
            state, u = _rand(state)
            flat = _sample_cdf(cell_cdf, u)
            ir = flat % nr
            tmp = flat // nr
            it = tmp % nt
            ip = tmp // nt
            state, u = _rand(state)
            r3 = rf[ir]**3 + u * (rf[ir + 1]**3 - rf[ir]**3)
            radius = r3**(1.0 / 3.0)
            state, u = _rand(state)
            c0 = math.cos(thetaf[it + 1])
            c1 = math.cos(thetaf[it])
            cth = c0 + u * (c1 - c0)
            theta = math.acos(cth)
            state, u = _rand(state)
            phi = phif[ip] + u * (phif[ip + 1] - phif[ip])
            if half_disk:
                state, u = _rand(state)
                if u < 0.5:
                    theta = pi - theta
                    cth = math.cos(theta)
            st = math.sin(theta)
            x = radius * st * math.cos(phi)
            y = radius * st * math.sin(phi)
            z = radius * cth
            state, u = _rand(state)
            mu = 2.0 * u - 1.0
            state, u = _rand(state)
            dphi = 2.0 * pi * u
            s = math.sqrt(max(0.0, 1.0 - mu * mu))
            dx = s * math.cos(dphi)
            dy = s * math.sin(dphi)
            dz = mu
            energy = packet_lum
            escaped = False
            for _ in range(max_scatter):
                state, u = _rand(state)
                if u < 1.0e-300:
                    u = 1.0e-300
                remaining = -math.log(u)
                while True:
                    r2 = x * x + y * y + z * z
                    if r2 < rf2[0]:
                        pdot = x * dx + y * dy + z * dz
                        disc = pdot * pdot + rf2[0] - r2
                        if disc <= 0.0:
                            escaped = True
                            break
                        dist = -pdot + math.sqrt(disc)
                        if dist <= 0.0:
                            escaped = True
                            break
                        dist += rf0 * 1.0e-9
                        x += dx * dist
                        y += dy * dist
                        z += dz * dist
                        continue
                    ir2, it2, ip2 = _index(x, y, z, rf, thetaf, phif,
                                           half_disk, half_pi, pi)
                    if ir2 < 0:
                        if r2 >= rf2[rf2.shape[0] - 1]:
                            escaped = True
                            break
                        x += dx * vacuum_step
                        y += dy * vacuum_step
                        z += dz * vacuum_step
                        continue
                    rho = density[ip2, it2, ir2]
                    if rho < 0.0:
                        rho = 0.0
                    alpha = rho * kappa_ext
                    t_exit = _distance_to_boundary(
                        x, y, z, dx, dy, dz, ir2, it2, ip2,
                        rf, rf2, thetaf, ts2, tc2, phif,
                        half_disk, half_pi, pi)
                    dtau = alpha * t_exit * AU
                    if alpha > 0.0 and dtau >= remaining:
                        dta = (1.0 - albedo) * remaining
                        if dta > 1.0e-12:
                            xp = math.exp(-dta)
                            xavg = (1.0 - xp) / dta
                        else:
                            xp = 1.0
                            xavg = 1.0
                        local_src[ip2, it2, ir2] += (
                            remaining * energy * xavg
                            / (vol[ip2, it2, ir2] * 12.566370614359172))
                        energy *= xp
                        move = t_exit * remaining / dtau + 1.0e-9
                        x += dx * move
                        y += dy * move
                        z += dz * move
                        break
                    if alpha > 0.0:
                        dts = albedo * dtau
                        dta = (1.0 - albedo) * dtau
                        if dta > 1.0e-12:
                            xp = math.exp(-dta)
                            xavg = (1.0 - xp) / dta
                        else:
                            xp = 1.0
                            xavg = 1.0
                        local_src[ip2, it2, ir2] += (
                            dts * energy * xavg
                            / (vol[ip2, it2, ir2] * 12.566370614359172))
                        energy *= xp
                        remaining -= dts
                    move = t_exit + (1.0e-9 if 1.0e-9 * t_exit < 1.0e-9
                                     else 1.0e-9 * t_exit)
                    x += dx * move
                    y += dy * move
                    z += dz * move
                if escaped:
                    break
                state, mu = _rand(state)
                state, dphi = _rand(state)
                mu = 2.0 * mu - 1.0
                dphi *= 2.0 * pi
                s = math.sqrt(max(0.0, 1.0 - mu * mu))
                dx = s * math.cos(dphi)
                dy = s * math.sin(dphi)
                dz = mu


@njit(inline="always", cache=True)
def _tau_to_exit(x, y, z, dx, dy, dz,
                 density, rf, rf2, thetaf, ts2, tc2, phif,
                 half_disk, kappa_ext, cap, max_steps):
    half_pi = 0.5 * math.pi
    pi = math.pi
    vacuum_step = 0.02 * rf[rf.shape[0] - 1]
    tau = 0.0
    for _ in range(max_steps):
        r2 = x * x + y * y + z * z
        if r2 < rf2[0]:
            pdot = x * dx + y * dy + z * dz
            disc = pdot * pdot + rf2[0] - r2
            if disc <= 0.0:
                return tau
            dist = -pdot + math.sqrt(disc)
            if dist <= 0.0:
                return tau
            dist += rf[0] * 1.0e-9
            x += dx * dist
            y += dy * dist
            z += dz * dist
            continue
        ir, it, ip = _index(x, y, z, rf, thetaf, phif,
                            half_disk, half_pi, pi)
        if ir < 0:
            if r2 >= rf2[rf2.shape[0] - 1]:
                return tau
            x += dx * vacuum_step
            y += dy * vacuum_step
            z += dz * vacuum_step
            continue
        rho = density[ip, it, ir]
        if rho < 0.0:
            rho = 0.0
        t_exit = _distance_to_boundary(
            x, y, z, dx, dy, dz, ir, it, ip,
            rf, rf2, thetaf, ts2, tc2, phif, half_disk, half_pi, pi)
        alpha = rho * kappa_ext
        if alpha > 0.0:
            if tau + alpha * t_exit * AU >= cap:
                return cap
        move = t_exit + (1.0e-9 if 1.0e-9 * t_exit < 1.0e-9
                         else 1.0e-9 * t_exit)
        x += dx * move
        y += dy * move
        z += dz * move
        if alpha > 0.0:
            tau += alpha * t_exit * AU
    return cap


@njit(parallel=True, cache=True)
def _camera_image(npix, halfwidth, pixel_au, nobs, xaxis, yaxis,
                  density, src, bnu, use_thermal,
                  rf, rf2, thetaf, ts2, tc2, phif, half_disk,
                  kappa_abs, kappa_ext, max_steps, image):
    half_pi = 0.5 * math.pi
    pi = math.pi
    R = rf[rf.shape[0] - 1]
    R2 = R * R
    vacuum_step = 0.02 * R
    for j in prange(npix):
        py = -halfwidth + pixel_au * (j + 0.5)
        for i in range(npix):
            px = -halfwidth + pixel_au * (i + 0.5)
            b2 = px * px + py * py
            if b2 >= R2:
                continue
            tmax = math.sqrt(R2 - b2)
            t = -tmax + 1.0e-3
            x = px * xaxis[0] + py * yaxis[0] + t * nobs[0]
            y = px * xaxis[1] + py * yaxis[1] + t * nobs[1]
            z = px * xaxis[2] + py * yaxis[2] + t * nobs[2]
            intensity = 0.0
            for _ in range(max_steps):
                r2 = x * x + y * y + z * z
                if r2 < rf2[0]:
                    pdot = x * nobs[0] + y * nobs[1] + z * nobs[2]
                    disc = pdot * pdot + rf2[0] - r2
                    if disc <= 0.0:
                        break
                    dist = -pdot + math.sqrt(disc)
                    if dist <= 0.0:
                        break
                    dist += rf[0] * 1.0e-9
                    x += nobs[0] * dist
                    y += nobs[1] * dist
                    z += nobs[2] * dist
                    continue
                ir, it, ip = _index(x, y, z, rf, thetaf, phif,
                                    half_disk, half_pi, pi)
                if ir < 0:
                    if r2 >= R2:
                        break
                    x += nobs[0] * vacuum_step
                    y += nobs[1] * vacuum_step
                    z += nobs[2] * vacuum_step
                    continue
                rho = density[ip, it, ir]
                if rho < 0.0:
                    rho = 0.0
                t_exit = _distance_to_boundary(
                    x, y, z, nobs[0], nobs[1], nobs[2], ir, it, ip,
                    rf, rf2, thetaf, ts2, tc2, phif, half_disk, half_pi, pi)
                alpha = rho * kappa_ext
                if alpha > 0.0:
                    jnu = src[ip, it, ir]
                    if use_thermal:
                        jnu += rho * kappa_abs * bnu[ip, it, ir]
                    dtau = alpha * t_exit * AU
                    if dtau > 745.0:
                        dtau = 745.0
                    transmission = math.exp(-dtau)
                    intensity = (intensity * transmission
                                 + (jnu / alpha) * (1.0 - transmission))
                move = t_exit + (1.0e-9 if 1.0e-9 * t_exit < 1.0e-9
                                 else 1.0e-9 * t_exit)
                x += nobs[0] * move
                y += nobs[1] * move
                z += nobs[2] * move
            image[j, i] = intensity


def _float_tokens(path):
    values = []
    with open(path, "r", encoding="utf-8") as stream:
        for line in stream:
            for token in line.split("#", 1)[0].split():
                try:
                    values.append(float(token))
                except ValueError:
                    pass
    return values


def read_radmc_grid(model_dir):
    """Read amr_grid.inp (regular spherical grid). r in cm, angles in rad."""
    tokens = _float_tokens(os.path.join(model_dir, "amr_grid.inp"))
    iformat = int(tokens[0])
    grid_style = int(tokens[1])
    coord = int(tokens[2])
    nx, ny, nz = (int(tokens[7]), int(tokens[8]), int(tokens[9]))
    if grid_style != 0:
        raise ValueError("only regular RADMC-3D grids are supported")
    if coord != 100:
        raise ValueError("only spherical RADMC-3D grids are supported")
    pos = 10
    rf = np.array(tokens[pos:pos + nx + 1], dtype=np.float64)
    pos += nx + 1
    thetaf = np.array(tokens[pos:pos + ny + 1], dtype=np.float64)
    pos += ny + 1
    phif = np.array(tokens[pos:pos + nz + 1], dtype=np.float64)
    return rf, thetaf, phif


def read_radmc_field(path, shape):
    """Read a RADMC-3D regular field (dust_density.inp / dust_temperature.dat)."""
    tokens = _float_tokens(path)
    iformat = int(tokens[0])
    nrcells = int(tokens[1])
    nrspec = int(tokens[2])
    data = np.array(tokens[3:3 + nrcells * nrspec], dtype=np.float64)
    if data.size != nrcells * nrspec:
        raise ValueError(f"{path}: wrong number of values")
    nz, ny, nx = shape
    if nrcells != nx * ny * nz:
        raise ValueError(f"{path}: grid cell count does not match amr_grid.inp")
    return data.reshape(nrspec, nz, ny, nx)


def read_radmc_dustopac(model_dir):
    """Return the dustkappa extension from dustopac.inp (single species only)."""
    path = os.path.join(model_dir, "dustopac.inp")
    lines = []
    with open(path, "r", encoding="utf-8") as stream:
        for line in stream:
            line = line.split("#", 1)[0].strip()
            if not line or line.startswith("=") or line.startswith("-"):
                continue
            lines.append(line.split())
    iformat = int(lines[0][0])
    nspec = int(lines[1][0])
    entries = []
    k = 2
    for _ in range(nspec):
        way = int(lines[k][0])
        grain = int(lines[k + 1][0])
        name = lines[k + 2][0]
        entries.append((way, grain, name))
        k += 3
    return entries


def read_radmc_stars(model_dir):
    """Read stars.inp (format 2). Returns a list of star dicts."""
    tokens = _float_tokens(os.path.join(model_dir, "stars.inp"))
    iformat = int(tokens[0])
    nstars = int(tokens[1])
    nfreq = int(tokens[2])
    idx = 3
    stars = []
    for _ in range(nstars):
        radius, mass, x, y, z = tokens[idx:idx + 5]
        idx += 5
        stars.append({"radius": radius, "mass": mass, "pos": (x, y, z)})
    wavelength = np.array(tokens[idx:idx + nfreq], dtype=np.float64)
    idx += nfreq
    for star in stars:
        star["wavelength"] = wavelength
        if idx >= len(tokens):
            raise ValueError("stars.inp truncated")
        if tokens[idx] < 0.0:
            star["temperature"] = -tokens[idx]
            idx += 1
        else:
            star["spectrum"] = np.array(tokens[idx:idx + nfreq],
                                        dtype=np.float64)
            idx += nfreq
    return stars


def star_lnu(star, wavelength_micron):
    """Spectral luminosity of a RADMC-3D star at the given wavelength."""
    if "temperature" in star:
        return stellar_lnu_blackbody(wavelength_micron, star["temperature"],
                                     star["radius"] / R_SUN)
    parsecond = 3.0856775814913673e18
    flux = np.interp(np.log(wavelength_micron),
                     np.log(star["wavelength"]), star["spectrum"])
    return 4.0 * np.pi * parsecond**2 * float(flux)


def read_radmc_scattering_mode(model_dir):
    path = os.path.join(model_dir, "radmc3d.inp")
    if not os.path.exists(path):
        return 1
    mode = 1
    with open(path, "r", encoding="utf-8") as stream:
        for line in stream:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.replace("=", " ").split()
            if len(parts) >= 2 and parts[0].lower() == "scattering_mode_max":
                mode = int(float(parts[1]))
    return mode


def observer_basis(incl_deg, phi_deg, posang_deg):
    incl, phi = np.radians([incl_deg, phi_deg])
    sin_i, cos_i = np.sin(incl), np.cos(incl)
    sin_p, cos_p = np.sin(phi), np.cos(phi)
    n = np.array([-sin_i * sin_p, -sin_i * cos_p, cos_i])
    xaxis = np.array([cos_p, -sin_p, 0.0])
    yaxis = np.cross(n, xaxis)
    return n, xaxis, yaxis


def parse_args():
    p = argparse.ArgumentParser(
        description="RADMC-3D-style scattering source function + camera")
    p.add_argument("dir", nargs="?", help="Athena++ simulation directory")
    p.add_argument("name", nargs="?", help="Athena++ base name")
    p.add_argument("step", nargs="?", help="Athena++ step number")
    p.add_argument(
        "--radmc-dir", default=None,
        help="read a RADMC-3D model directory instead of an Athena snapshot "
             "(amr_grid.inp, dust_density.inp, dustopac.inp, stars.inp, "
             "dust_temperature.dat)")
    p.add_argument("--wavelength", type=float, default=1.6)
    p.add_argument("--opacity", default="dustkappa.dat")
    p.add_argument("--rho-field", default="rho")
    p.add_argument("--rho-is-mass", action="store_true")
    p.add_argument("--temperature-field", default="T")
    p.add_argument("--dust-to-gas", type=float, default=0.01)
    p.add_argument("--dust-scale-height-ratio", type=float, default=1.0)
    p.add_argument(
        "--dust-column-conserve", dest="dust_column_conserve",
        action="store_true", default=True)
    p.add_argument(
        "--no-dust-column-conserve", dest="dust_column_conserve",
        action="store_false")
    p.add_argument("--dust-temp-max", type=float, default=np.inf)
    p.add_argument("--dust-z-over-r-max", type=float, default=np.inf)
    p.add_argument("--mean-molecular-weight", type=float, default=2.3)
    p.add_argument("--star-mass", type=float, default=1.0)
    p.add_argument("--star-temp", type=float, default=4250.0)
    p.add_argument("--star-radius", type=float, default=2.3)
    p.add_argument("--stellar-lnu", type=float, default=None)
    p.add_argument("--incl", type=float, default=45.0)
    p.add_argument("--phi", type=float, default=0.0)
    p.add_argument("--posang", type=float, default=0.0)
    p.add_argument("--npix", type=int, default=300)
    p.add_argument("--halfwidth", type=float, default=500.0)
    p.add_argument("--distance", type=float, default=100.0)
    p.add_argument("--nphot", type=int, default=100000)
    p.add_argument("--max-scatter", type=int, default=10000)
    p.add_argument("--tau-abs-max", type=float, default=30.0)
    p.add_argument("--tau-cap", type=float, default=50.0)
    p.add_argument(
        "--include-direct", action="store_true",
        help="add the attenuated direct stellar point source")
    p.add_argument(
        "--include-thermal", action="store_true",
        help="add dust thermal emission (LTE, B_nu(T) from the temperature field)")
    p.add_argument(
        "--thermal-source", action="store_true",
        help="emit thermal photons in the scattering MC (full thermal, "
             "includes scattering of thermal light); implies --include-thermal")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--output", default=None)
    p.add_argument(
        "--save-npy", action="store_true",
        help="save the image array to .npy (default: do not save)")
    scale = p.add_mutually_exclusive_group()
    scale.add_argument("--log", dest="log_scale", action="store_true",
                       help="logarithmic color scale (default: linear)")
    scale.add_argument("--linear", dest="log_scale", action="store_false",
                       help="linear color scale (default)")
    p.set_defaults(log_scale=False)
    p.add_argument(
        "--mjy", action="store_true",
        help="save and plot MJy/sr instead of erg s^-1 cm^-2 Hz^-1 sr^-1")
    p.add_argument("--no-show", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    if args.nphot <= 0 or args.npix <= 0:
        raise ValueError("--nphot and --npix must be positive")
    if args.tau_abs_max <= 0.0 or args.tau_cap <= 0.0:
        raise ValueError("tau limits must be positive")
    if args.threads > 0:
        set_num_threads(args.threads)
    if args.posang != 0.0:
        print("WARNING: posang is not applied in this projector; image unrotated.")

    start = time.time()
    if args.radmc_dir:
        model_dir = args.radmc_dir
        rf_cm, thetaf, phif = read_radmc_grid(model_dir)
        rf = rf_cm / AU
        nphi = phif.shape[0] - 1
        nt = thetaf.shape[0] - 1
        nr = rf.shape[0] - 1
        fields = read_radmc_field(
            os.path.join(model_dir, "dust_density.inp"), (nphi, nt, nr))
        if fields.shape[0] != 1:
            raise ValueError("only a single dust species is supported")
        density = np.asarray(fields[0], dtype=np.float64)
        entries = read_radmc_dustopac(model_dir)
        if len(entries) != 1 or entries[0][0] != 1:
            raise ValueError("only one dustkappa_*.inp species is supported")
        opacity_name = entries[0][2]
        opacity_path = os.path.join(model_dir, f"dustkappa_{opacity_name}.inp")
        kabs, ksca, g = read_dust_opacity(opacity_path, args.wavelength)
        mode = read_radmc_scattering_mode(model_dir)
        if mode >= 2:
            print("WARNING: RADMC-3D would use anisotropic scattering; this "
                  "source function is isotropic (scattering_mode=1).")
        stars = read_radmc_stars(model_dir)
        if len(stars) != 1:
            print("WARNING: only the first star is used (central star).")
        star = stars[0]
        if np.linalg.norm(star["pos"]) > 1.0:
            print("WARNING: star is not at the origin; forcing a central star.")
        lnu = args.stellar_lnu
        if lnu is None:
            lnu = star_lnu(star, args.wavelength)
        if args.include_thermal or args.thermal_source:
            temperature = read_radmc_field(
                os.path.join(model_dir, "dust_temperature.dat"),
                (nphi, nt, nr))[0]
        else:
            temperature = np.zeros_like(density)
        print(f"RADMC-3D model: grid=({nphi},{nt},{nr}) "
              f"r={rf[0]:g}--{rf[-1]:g} AU "
              f"theta={np.degrees(thetaf[0]):.3g}--"
              f"{np.degrees(thetaf[-1]):.3g} deg")
        print(f"dust mass (full, mirrored)="
              f"{dust_mass(density, rf, thetaf, phif):.6g} g; "
              f"opacity={opacity_name}; L_nu={lnu:.6g}")
    else:
        if not (args.dir and args.name and args.step):
            raise ValueError("provide dir name step, or use --radmc-dir")
        if my_athena_read is None:
            raise RuntimeError(
                "Athena++ snapshot mode needs the local 'pypackage' "
                "(my_athena_read); use --radmc-dir for a RADMC-3D model.")
        out1 = my_athena_read.readhdf5(os.path.join(
            args.dir, f"{args.name}.out1.{args.step}.athdf"))
        gas = np.asarray(out1[args.rho_field], dtype=np.float64)
        if not args.rho_is_mass:
            gas *= M_P
        rf = np.asarray(out1["x1f"], dtype=np.float64)
        thetaf = np.asarray(out1["x2f"], dtype=np.float64)
        phif = np.asarray(out1["x3f"], dtype=np.float64)

        needs_temp = (args.dust_scale_height_ratio != 1.0
                      or np.isfinite(args.dust_temp_max)
                      or args.include_thermal or args.thermal_source)
        if needs_temp:
            out2 = my_athena_read.readhdf5(os.path.join(
                args.dir, f"{args.name}.out2.{args.step}.athdf"))
            temperature = gas_temperature(out2, args.temperature_field,
                                          gas.shape)
        else:
            temperature = np.zeros_like(gas)
        dust = make_dust_density(gas, temperature, rf, thetaf, args)
        density = np.asarray(dust, dtype=np.float64)
        if density.ndim != 3:
            density = density[None, :, :]
        print(f"dust mass={dust_mass(dust, rf, thetaf, phif):.6g} g; "
              f"grid=({density.shape[0]},{density.shape[1]},"
              f"{density.shape[2]}) nphi={phif.shape[0]-1}")
        kabs, ksca, g = read_dust_opacity(args.opacity, args.wavelength)
        lnu = args.stellar_lnu
        if lnu is None:
            lnu = stellar_lnu_blackbody(args.wavelength, args.star_temp,
                                        args.star_radius)

    if g != 0.0:
        print(f"WARNING: scattering source is isotropic; ignoring g={g:.4g}")
    kext = kabs + ksca
    if kext <= 0.0 or ksca <= 0.0:
        raise ValueError("need non-zero absorption and scattering opacity")
    half_disk = bool(thetaf[-1] <= 0.5 * np.pi + 1.0e-4)
    rf2 = rf * rf
    ts2 = np.sin(thetaf) ** 2
    tc2 = np.cos(thetaf) ** 2

    if phif.shape[0] - 1 == 1:
        dphi = np.array([2.0 * np.pi])
    else:
        dphi = np.diff(phif)
    dcos = np.cos(thetaf[:-1]) - np.cos(thetaf[1:])
    dr3 = (rf[1:]**3 - rf[:-1]**3) / 3.0
    vol = (dphi[:, None, None] * dcos[None, :, None]
           * dr3[None, None, :] * AU**3)
    if half_disk:
        vol = vol * 2.0

    bnu = None
    if args.include_thermal or args.thermal_source:
        bnu = np.asarray(planck_bnu(temperature, args.wavelength),
                         dtype=np.float64)
        if bnu.ndim != 3:
            bnu = bnu[None, :, :]

    packet_lnu = lnu / args.nphot

    ncells = int(np.prod(density.shape))
    nthreads = get_num_threads()
    max_chunks = max(1, int(4.0e8 / (8.0 * max(ncells, 1))))
    nchunks = max(1, min(4 * nthreads, args.nphot, max_chunks))
    src_chunks = np.zeros((nchunks,) + density.shape, dtype=np.float64)
    stats_chunks = np.zeros((nchunks, 3), dtype=np.int64)
    max_steps = 200000
    print(f"source MC: nphot={args.nphot}, tau-abs-max={args.tau_abs_max:g}, "
          f"threads={nthreads}, chunks={nchunks}")
    _scattering_source(
        nchunks, args.nphot, args.seed, density, rf, rf2, thetaf, ts2, tc2,
        phif, half_disk, kabs, ksca, vol, packet_lnu, args.tau_abs_max,
        args.max_scatter, src_chunks, stats_chunks)
    stats = stats_chunks.sum(axis=0)
    src = src_chunks.sum(axis=0)
    print(f"packets: escaped={stats[0]}, truncated={stats[1]}, "
          f"max-scatter={stats[2]}")
    if args.thermal_source:
        if not np.any(temperature > 0.0):
            raise ValueError("--thermal-source requires a positive temperature")
        emis = vol * density * kabs * bnu
        cdf = np.cumsum(emis.ravel())
        total = cdf[-1]
        if total <= 0.0:
            raise ValueError("thermal emissivity is zero")
        cdf /= total
        ltherm = 4.0 * math.pi * float(emis.sum())
        thermal_chunks = np.zeros_like(src_chunks)
        print(f"thermal source MC: L_therm={ltherm:.6g} erg/s")
        _thermal_source(
            nchunks, args.nphot, args.seed + 17,
            density, bnu, rf, rf2, thetaf, ts2, tc2, phif, half_disk,
            kabs, ksca, vol, cdf, ltherm / args.nphot,
            args.max_scatter, thermal_chunks)
        src += thermal_chunks.sum(axis=0)

    nobs, xaxis, yaxis = observer_basis(args.incl, args.phi, args.posang)
    pixel_au = 2.0 * args.halfwidth / args.npix
    pixel_area_cm2 = (pixel_au * AU)**2
    image_cgs = np.zeros((args.npix, args.npix), dtype=np.float64)
    _camera_image(
        args.npix, args.halfwidth, pixel_au, nobs, xaxis, yaxis,
        density, src, bnu if bnu is not None else density,
        bool(args.include_thermal or args.thermal_source),
        rf, rf2, thetaf, ts2, tc2, phif,
        half_disk, kabs, kext, max_steps, image_cgs)

    components = ["scattered"]
    if args.include_direct:
        tau_direct = _tau_to_exit(
            0.0, 0.0, 0.0, nobs[0], nobs[1], nobs[2],
            density, rf, rf2, thetaf, ts2, tc2, phif, half_disk,
            kext, args.tau_cap, max_steps)
        central = int(np.floor(args.halfwidth / pixel_au))
        if 0 <= central < args.npix:
            image_cgs[central, central] += (
                lnu * math.exp(-tau_direct) / (4.0 * math.pi * pixel_area_cm2))
        components.append("direct")
        print(f"direct stellar optical depth={tau_direct:.4g}")
    if args.include_thermal or args.thermal_source:
        components.append("thermal")
    print("image components: " + " + ".join(components))

    if args.mjy:
        image_out = image_cgs / 1.0e-17
        unit = "MJy/sr"
        unit_label = r"MJy sr$^{-1}$"
    else:
        image_out = image_cgs
        unit = "erg s^-1 cm^-2 Hz^-1 sr^-1"
        unit_label = r"erg s$^{-1}$ cm$^{-2}$ Hz$^{-1}$ sr$^{-1}$"
    if args.output or args.save_npy:
        if args.output:
            output = args.output
        elif args.radmc_dir:
            output = f"scattered_camera_{args.wavelength:g}um.npy"
        else:
            output = os.path.join(
                args.dir,
                f"scattered_camera_{args.wavelength:g}um_{args.step}.npy")
        np.save(output, image_out)
        print(f"saved {output} ({unit})")
    else:
        print(f"image not saved (use --output or --save-npy; unit={unit})")
    print(f"elapsed time: {time.time() - start:.1f} s")

    if not args.no_show:
        import matplotlib.pyplot as plt
        from matplotlib.colors import LogNorm
        extent = np.array([-args.halfwidth, args.halfwidth,
                           -args.halfwidth, args.halfwidth]) / args.distance
        positive = image_out[image_out > 0.0]
        norm = None
        shown = image_out
        if args.log_scale and positive.size:
            vmin = max(np.percentile(positive, 1.0), positive.min())
            norm = LogNorm(vmin=vmin, vmax=positive.max())
            shown = np.maximum(shown, vmin)
        fig, ax = plt.subplots()
        im = ax.imshow(shown, origin="lower", extent=extent,
                       cmap="inferno", norm=norm)
        ax.set_aspect("equal")
        ax.set_xlabel(r"$\Delta$ RA (arcsec)")
        ax.set_ylabel(r"$\Delta$ Dec (arcsec)")
        ax.set_title(f"Camera scattering at {args.wavelength:g} $\mu$m")
        fig.colorbar(im, ax=ax, label=f"Intensity ({unit_label})")
        fig.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
