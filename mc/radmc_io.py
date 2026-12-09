#!/usr/bin/env python3
"""Readers for RADMC-3D model files and the observer basis.

Only regular spherical RADMC-3D grids are supported (``amr_grid.inp`` with
``grid_style = 0`` and ``coord = 100``).  Reads ``dust_density.inp``,
``dust_temperature.dat``, ``dustopac.inp``, ``stars.inp`` and
``radmc3d.inp``.
"""

import os
import shutil

import numpy as np

from .rt_common import R_SUN, stellar_lnu_blackbody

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


# ---------------------------------------------------------------------------
# Writers: the same formats, so the tools can hand a model to RADMC-3D
# ---------------------------------------------------------------------------
def write_radmc_grid(path, rf_cm, thetaf, phif):
    """Write ``amr_grid.inp`` for a regular spherical grid (r in cm)."""
    rf_cm = np.asarray(rf_cm, dtype=np.float64)
    thetaf = np.asarray(thetaf, dtype=np.float64)
    phif = np.asarray(phif, dtype=np.float64)
    with open(path, "w", encoding="utf-8") as stream:
        stream.write("1\n0\n100\n0\n1 1 0\n")
        stream.write("%d %d %d\n" % (rf_cm.size - 1, thetaf.size - 1,
                                      phif.size - 1))
        for values in (rf_cm, thetaf, phif):
            for value in values:
                stream.write(" %.12e\n" % value)


def write_radmc_field(path, data):
    """Write a single-species field (``dust_density.inp`` or temperature)."""
    data = np.asarray(data, dtype=np.float64)
    with open(path, "w", encoding="utf-8") as stream:
        stream.write("1\n%d\n1\n" % data.size)
        for value in data.ravel():
            stream.write(" %.12e\n" % value)


def write_wavelength_grid(path, wavelengths_micron):
    """Write ``wavelength_micron.inp``."""
    wavelengths_micron = np.asarray(wavelengths_micron, dtype=np.float64)
    with open(path, "w", encoding="utf-8") as stream:
        stream.write("%d\n" % wavelengths_micron.size)
        for value in wavelengths_micron:
            stream.write(" %.12e\n" % value)


def write_radmc_stars(path, temperature, radius_cm, mass_g,
                      wavelengths_micron):
    """Write ``stars.inp`` (format 2) for a single blackbody star."""
    wavelengths_micron = np.asarray(wavelengths_micron, dtype=np.float64)
    with open(path, "w", encoding="utf-8") as stream:
        stream.write("2\n1 %d\n\n" % wavelengths_micron.size)
        stream.write(" %.12e  %.12e  0.000000e+00  0.000000e+00  0.000000e+00\n\n"
                     % (radius_cm, mass_g))
        for value in wavelengths_micron:
            stream.write(" %.12e\n" % value)
        stream.write("\n%.12e\n" % (-temperature))


def write_dustopac(path, opacity_name):
    """Write ``dustopac.inp`` for one thermal grain species."""
    with open(path, "w", encoding="utf-8") as stream:
        stream.write("2               Format number of this file\n")
        stream.write("1               Number of dust species\n")
        stream.write("=" * 76 + "\n")
        stream.write("1               Way in which this dust species is read\n")
        stream.write("0               0=Thermal grain\n")
        stream.write("%-14s Extension of name of dustkappa_***.inp file\n"
                     % opacity_name)
        stream.write("-" * 76 + "\n")


def write_model(directory, rf_cm, thetaf, phif, density, opacity_name,
                opacity_path, wavelengths_micron, temperature, radius_cm,
                mass_g, radmc3d_inp="nphot = 100000\nscattering_mode_max = 1\n"
                                     "tgas_eq_tdust = 0\n"):
    """Write a complete single-species RADMC-3D model directory."""
    os.makedirs(directory, exist_ok=True)
    write_radmc_grid(os.path.join(directory, "amr_grid.inp"),
                     rf_cm, thetaf, phif)
    write_radmc_field(os.path.join(directory, "dust_density.inp"), density)
    write_dustopac(os.path.join(directory, "dustopac.inp"), opacity_name)
    shutil.copyfile(opacity_path,
                    os.path.join(directory, "dustkappa_%s.inp" % opacity_name))
    write_wavelength_grid(os.path.join(directory, "wavelength_micron.inp"),
                          wavelengths_micron)
    write_radmc_stars(os.path.join(directory, "stars.inp"), temperature,
                      radius_cm, mass_g, wavelengths_micron)
    if radmc3d_inp:
        with open(os.path.join(directory, "radmc3d.inp"), "w",
                  encoding="utf-8") as stream:
            stream.write(radmc3d_inp)


def default_wavelength_grid(nlam=160, lam_min=0.1, lam_max=1.0e4):
    """Logarithmic wavelength grid in micron (RADMC-3D style)."""
    return np.geomspace(lam_min, lam_max, int(nlam))
