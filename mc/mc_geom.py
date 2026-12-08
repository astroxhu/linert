#!/usr/bin/env python3
"""Numba geometry kernels shared by the Monte Carlo and the camera.

Contains the counter-based RNG, the spherical-grid cell lookup, the analytic
distances to every cell face (sphere, cone, plane) and the boundary-crossing
helpers built on top of them.  All functions are small, ``cache=True`` Numba
kernels so that they inline into the Monte Carlo loops of the callers.
"""

import math

import numpy as np
from numba import njit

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
