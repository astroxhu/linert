#!/usr/bin/env python3
"""Monte-Carlo dust temperature for RADMC-3D-style spherical models.

This follows RADMC-3D's thermal Monte Carlo (Bjorkman & Wood 2001, Lucy 1999
continuous absorption): packets are emitted by the star(s), the absorbed
energy is deposited along every cell segment, absorption events re-emit the
packet isotropically at a new frequency drawn from the local dust emissivity,
and the dust temperature is obtained from the accumulated energy via the
Planck-mean energy-temperature relation.

The re-emission spectrum uses the current temperature estimate (lambda
iteration), so the script iterates a few times until the temperature converges.

Input (RADMC-3D format):
  amr_grid.inp, dust_density.inp, dustopac.inp + dustkappa_*.inp,
  stars.inp, wavelength_micron.inp
Output:
  dust_temperature.dat (RADMC-3D format), optionally .npy

The transport kernels live in this module; grid/field readers come from
:mod:`mc.radmc_io` and the shared helpers from :mod:`mc.rt_common`.
"""

import argparse
import math
import os
import sys
import time

import numpy as np
from numba import get_num_threads, njit, prange, set_num_threads

if __package__ in (None, ""):  # "python mc/mctherm.py" as well as "-m"
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = "mc"

from .mc_geom import _distance_to_boundary, _index, _rand  # noqa: E402
from .radmc_io import (  # noqa: E402
    read_radmc_dustopac, read_radmc_field, read_radmc_grid, read_radmc_stars,
)
from .rt_common import AU, C, _sample_cdf, planck_bnu  # noqa: E402

TWOPI = 2.0 * math.pi


def _invert_energy_vec(e, temp_grid, ener_grid):
    e = np.asarray(e, dtype=np.float64)
    out = np.zeros_like(e)
    pos = np.searchsorted(ener_grid, e, side="left")
    pos = np.clip(pos, 1, ener_grid.shape[0] - 1)
    e0 = ener_grid[pos - 1]
    e1 = ener_grid[pos]
    f = np.clip((e - e0) / np.maximum(e1 - e0, 1e-300), 0.0, 1.0)
    out = temp_grid[pos - 1] + f * (temp_grid[pos] - temp_grid[pos - 1])
    out = np.where(e <= ener_grid[0], temp_grid[0] * (e / ener_grid[0]), out)
    return np.where(e <= 0.0, 0.0, out)


@njit(parallel=True, cache=True)
def _thermal_pass(nchunks, nphot, seed,
                  density, rf, rf2, thetaf, ts2, tc2, phif, half_disk,
                  kabs_g, ksca_g, star_cdf, temp_grid, emiss_cdf,
                  tcell, packet_lum, max_scatter, acc_chunks):
    half_pi = 0.5 * math.pi
    pi = math.pi
    rf0 = rf[0]
    vacuum_step = 0.02 * rf[rf.shape[0] - 1]
    ntemp = temp_grid.shape[0]
    for chunk in prange(nchunks):
        acc = acc_chunks[chunk]
        for iphot in range(chunk, nphot, nchunks):
            state = np.uint64(seed) ^ (np.uint64(iphot + 1)
                                       * np.uint64(0xD1B54A32D192ED03))
            state, u = _rand(state)
            inu = _sample_cdf(star_cdf, u)
            state, mu = _rand(state)
            state, phi = _rand(state)
            mu = 2.0 * mu - 1.0
            phi *= TWOPI
            s = math.sqrt(max(0.0, 1.0 - mu * mu))
            dx = s * math.cos(phi)
            dy = s * math.sin(phi)
            dz = mu
            x = dx * rf0 * (1.0 + 1.0e-9)
            y = dy * rf0 * (1.0 + 1.0e-9)
            z = dz * rf0 * (1.0 + 1.0e-9)
            energy = packet_lum
            escaped = False
            for _ in range(max_scatter):
                state, u = _rand(state)
                if u < 1.0e-300:
                    u = 1.0e-300
                target = -math.log(u)
                remaining = target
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
                    a_a = rho * kabs_g[inu]
                    a_s = rho * ksca_g[inu]
                    a_tot = a_a + a_s
                    t_exit = _distance_to_boundary(
                        x, y, z, dx, dy, dz, ir, it, ip,
                        rf, rf2, thetaf, ts2, tc2, phif,
                        half_disk, half_pi, pi)
                    dtau = a_tot * t_exit * AU
                    if a_tot > 0.0 and dtau >= remaining:
                        frac = remaining / dtau
                        dta = a_a * t_exit * frac * AU
                        if dta > 0.0:
                            acc[ip, it, ir] += energy * dta
                        move = t_exit * frac + 1.0e-9
                        x += dx * move
                        y += dy * move
                        z += dz * move
                        break
                    if a_tot > 0.0:
                        dta = a_a * t_exit * AU
                        if dta > 0.0:
                            acc[ip, it, ir] += energy * dta
                        remaining -= dtau
                    move = t_exit + (1.0e-9 if 1.0e-9 * t_exit < 1.0e-9
                                     else 1.0e-9 * t_exit)
                    x += dx * move
                    y += dy * move
                    z += dz * move
                if escaped:
                    break
                albedo = a_s / a_tot if a_tot > 0.0 else 0.0
                state, rn = _rand(state)
                if rn < albedo:
                    state, mu = _rand(state)
                    state, phi = _rand(state)
                    mu = 2.0 * mu - 1.0
                    phi *= TWOPI
                    s = math.sqrt(max(0.0, 1.0 - mu * mu))
                    dx = s * math.cos(phi)
                    dy = s * math.sin(phi)
                    dz = mu
                else:
                    temp = tcell[ip, it, ir]
                    lo = 0
                    hi = ntemp - 1
                    while lo < hi:
                        mid = (lo + hi) // 2
                        if temp_grid[mid] < temp:
                            lo = mid + 1
                        else:
                            hi = mid
                    itemp = min(max(lo, 1), ntemp - 1)
                    state, rn2 = _rand(state)
                    inu = _sample_cdf(emiss_cdf[itemp], rn2)
                    state, mu = _rand(state)
                    state, phi = _rand(state)
                    mu = 2.0 * mu - 1.0
                    phi *= TWOPI
                    s = math.sqrt(max(0.0, 1.0 - mu * mu))
                    dx = s * math.cos(phi)
                    dy = s * math.sin(phi)
                    dz = mu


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


def read_wavelength_grid(model_dir):
    tokens = _float_tokens(os.path.join(model_dir, "wavelength_micron.inp"))
    nlam = int(tokens[0])
    lam = np.array(tokens[1:1 + nlam], dtype=np.float64)
    nu = C / (lam * 1.0e-4)
    order = np.argsort(nu)
    nu = nu[order]
    dnu = np.gradient(nu)
    return nu, dnu


def read_kappa_table(path):
    rows = []
    with open(path, "r", encoding="utf-8") as stream:
        for line in stream:
            fields = line.split()
            if len(fields) < 4 or fields[0].startswith("#"):
                continue
            try:
                rows.append([float(x) for x in fields[:4]])
            except ValueError:
                continue
    table = np.asarray(rows, dtype=np.float64)
    order = np.argsort(table[:, 0])
    table = table[order]
    return table[:, 0], table[:, 1], table[:, 2], table[:, 3]


def kappa_on_grid(table, nu):
    lam, kabs, ksca, g = table
    lam_target = C / (nu * 1.0e-4)
    floor = np.finfo(float).tiny
    log_lam = np.log(lam)
    log_lam_t = np.log(lam_target)
    kab = np.exp(np.interp(log_lam_t, log_lam, np.log(np.maximum(kabs, floor))))
    ksc = np.exp(np.interp(log_lam_t, log_lam, np.log(np.maximum(ksca, floor))))
    return kab, ksc


def star_lnu_grid(star, nu):
    lam = C / (nu * 1.0e-4)
    if "temperature" in star:
        radius = star["radius"]
        bnu = planck_bnu(star["temperature"], lam)
        return 4.0 * math.pi**2 * radius**2 * np.asarray(bnu)
    parsecond = 3.0856775814913673e18
    flux = np.interp(np.log(lam), np.log(star["wavelength"]),
                     star["spectrum"])
    return 4.0 * math.pi * parsecond**2 * np.asarray(flux)


def build_tables(kabs, ksca, nu, dnu, temp_min, temp_max, ntemp):
    temp_grid = np.geomspace(temp_min, temp_max, ntemp)
    nfreq = nu.shape[0]
    emiss_cdf = np.zeros((ntemp, nfreq), dtype=np.float64)
    ener_grid = np.zeros(ntemp, dtype=np.float64)
    planck_const = 2.0 * 6.62607015e-27 / C**2
    for it, temp in enumerate(temp_grid):
        bnu = planck_const * nu**3 / np.expm1(
            np.minimum(6.62607015e-27 * nu / (1.380649e-16 * temp), 700.0))
        emiss = kabs * bnu
        weight = emiss * dnu
        total = weight.sum()
        if total > 0.0:
            emiss_cdf[it] = np.cumsum(weight) / total
        ener_grid[it] = 4.0 * math.pi * total
    return temp_grid, ener_grid, emiss_cdf


def parse_args():
    p = argparse.ArgumentParser(
        description="Monte-Carlo dust temperature (RADMC-3D style)")
    p.add_argument("--radmc-dir", required=True,
                   help="RADMC-3D model directory")
    p.add_argument("--nphot", type=int, default=1000000)
    p.add_argument("--niter", type=int, default=8)
    p.add_argument("--tol", type=float, default=1.0e-3)
    p.add_argument("--max-scatter", type=int, default=100000)
    p.add_argument("--temp-min", type=float, default=10.0)
    p.add_argument("--temp-max", type=float, default=1.0e4)
    p.add_argument("--ntemp", type=int, default=200)
    p.add_argument("--temp-init", type=float, default=100.0)
    p.add_argument("--temp-floor", type=float, default=10.0)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--output", default="dust_temperature_mc.dat")
    p.add_argument("--save-npy", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    if args.threads > 0:
        set_num_threads(args.threads)
    start = time.time()
    model_dir = args.radmc_dir
    rf_cm, thetaf, phif = read_radmc_grid(model_dir)
    rf = rf_cm / AU
    nphi = phif.shape[0] - 1
    nt = thetaf.shape[0] - 1
    nr = rf.shape[0] - 1
    density = np.asarray(read_radmc_field(
        os.path.join(model_dir, "dust_density.inp"), (nphi, nt, nr))[0],
        dtype=np.float64)
    entries = read_radmc_dustopac(model_dir)
    if len(entries) != 1:
        raise ValueError("only a single dust species is supported")
    opacity_name = entries[0][2]
    table = read_kappa_table(
        os.path.join(model_dir, f"dustkappa_{opacity_name}.inp"))
    stars = read_radmc_stars(model_dir)
    star = stars[0]

    nu, dnu = read_wavelength_grid(model_dir)
    kabs, ksca = kappa_on_grid(table, nu)
    lnu = star_lnu_grid(star, nu)
    luminosity = float(np.sum(lnu * dnu))
    star_cdf = np.cumsum(lnu * dnu) / luminosity
    packet_lum = luminosity / args.nphot

    temp_grid, ener_grid, emiss_cdf = build_tables(
        kabs, ksca, nu, dnu, args.temp_min, args.temp_max, args.ntemp)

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

    tcell = np.full(density.shape, args.temp_init, dtype=np.float64)
    tcell = np.where(density > 0.0, tcell, 0.0)
    nthreads = get_num_threads()
    max_chunks = max(1, int(4.0e8 / (8.0 * max(density.size, 1))))
    nchunks = max(1, min(4 * nthreads, args.nphot, max_chunks))
    acc_chunks = np.zeros((nchunks,) + density.shape, dtype=np.float64)

    print(f"dust temperature MC: nphot={args.nphot}, niter={args.niter}, "
          f"freq={nu.shape[0]}, opacity={opacity_name}, "
          f"L={luminosity:.6g} erg/s, threads={nthreads}")
    for iteration in range(args.niter):
        acc_chunks[:] = 0.0
        _thermal_pass(
            nchunks, args.nphot, args.seed + 7919 * iteration,
            density, rf, rf2, thetaf, ts2, tc2, phif, half_disk,
            kabs, ksca, star_cdf, temp_grid, emiss_cdf,
            tcell, packet_lum, args.max_scatter, acc_chunks)
        acc = acc_chunks.sum(axis=0)
        ener = np.zeros_like(tcell)
        mask = (density > 0.0) & (vol > 0.0)
        ener[mask] = acc[mask] / (density[mask] * vol[mask])
        new_t = np.zeros_like(tcell)
        new_t[mask] = _invert_energy_vec(ener[mask], temp_grid, ener_grid)
        above = mask & (new_t > args.temp_floor * 1.001)
        abs_change = np.max(np.abs(new_t - tcell)[mask]) if np.any(mask) else 0.0
        rel_change = (np.max(np.abs(new_t - tcell)[above]
                             / np.maximum(new_t[above], 1.0))
                      if np.any(above) else 0.0)
        tcell = np.where(mask, np.maximum(new_t, args.temp_floor), 0.0)
        print(f"  iter {iteration + 1}: max |dT|={abs_change:.3g} K, "
              f"max rel(dT/T) above floor={rel_change:.3e}, "
              f"T range={tcell[mask].min():.4g}--{tcell[mask].max():.4g} K")
        if rel_change < args.tol:
            break

    nrcells = nphi * nt * nr
    out = args.output
    with open(out, "w", encoding="utf-8") as stream:
        stream.write("1\n")
        stream.write(f"{nrcells}\n")
        stream.write("1\n")
        for value in tcell.ravel():
            stream.write(f" {value:.6e}\n")
    print(f"saved {out} (RADMC-3D dust_temperature.dat format)")
    if args.save_npy:
        np.save(os.path.splitext(out)[0] + ".npy", tcell)
        print(f"saved {os.path.splitext(out)[0]}.npy")
    print(f"elapsed time: {time.time() - start:.1f} s")


if __name__ == "__main__":
    main()
