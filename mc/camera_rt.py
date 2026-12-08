#!/usr/bin/env python3
"""Scattering/thermal source-function Monte Carlo and the camera ray tracer.

Stage 1 (``_scattering_source``, ``_thermal_source``) accumulates the
angle-averaged source function on the spherical grid; stage 2
(``_camera_image``) integrates the formal solution along every pixel line of
sight.  The CLI that drives these kernels is :mod:`mc.scatter_camera`.
"""

import math

import numpy as np
from numba import njit, prange

from .mc_geom import (
    PHOTON_SALT, _distance_to_boundary, _index, _rand, _random_dir,
)
from .rt_common import AU, C, H, K_B, _sample_cdf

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
