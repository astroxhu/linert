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

The grid is the full spherical grid (nphi, ntheta, nr), with periodic phi and
an optional half-disk mirror.  For nphi=1 this is exactly RADMC-3D's 2-D
axisymmetric mode.  Scattering is isotropic (scattering_mode=1); the angle-
dependent source function of Henyey-Greenstein scattering is not implemented
here.

The kernels live in :mod:`mc.camera_rt` / :mod:`mc.mc_geom`, the file readers
in :mod:`mc.radmc_io`, and the dust helpers in :mod:`mc.rt_common`.
"""

import argparse
import math
import os
import sys
import time

import numpy as np
from numba import get_num_threads, set_num_threads

if __package__ in (None, ""):  # "python mc/scatter_camera.py" as well as "-m"
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = "mc"

# Optional: only the Athena++ snapshot mode needs an HDF5 snapshot reader.
# Use the copy shipped with this repository first, then a ``my_athena_read``
# module on ``PYTHONPATH`` (the author's ``pypackage``); without either, the
# RADMC-3D-directory mode still works.
try:
    from linert import my_athena_read
except ImportError:
    try:
        import my_athena_read
    except ImportError:
        my_athena_read = None

from .camera_rt import (  # noqa: E402
    _camera_image, _scattering_source, _tau_to_exit, _thermal_source,
)
from .radmc_io import (  # noqa: E402
    observer_basis, read_radmc_dustopac, read_radmc_field, read_radmc_grid,
    read_radmc_scattering_mode, read_radmc_stars, star_lnu,
    write_radmc_field,
)
from .rt_common import (  # noqa: E402
    AU, M_P, dust_mass, gas_temperature, make_dust_density, planck_bnu,
    read_dust_opacity, resolve_star, stellar_lnu_blackbody,
)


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
    p.add_argument(
        "--dust-file", default=None,
        help="RADMC-format dust density (default: <dir>/dust_density.inp); "
             "if it exists it is used instead of computing the dust")
    p.add_argument(
        "--no-save-dust", action="store_true",
        help="do not write the computed dust density file")
    p.add_argument("--mean-molecular-weight", type=float, default=2.3)
    p.add_argument("--star-mass", type=float, default=1.0)
    p.add_argument("--star", choices=("solar", "ttauri"), default=None,
                   help="stellar blackbody preset (default: solar, i.e. "
                        "5780 K and 1 Rsun); ignored if --star-temp or "
                        "--star-radius is given")
    p.add_argument("--star-temp", type=float, default=None,
                   help="stellar temperature in K (overrides --star)")
    p.add_argument("--star-radius", type=float, default=None,
                   help="stellar radius in solar radii (overrides --star)")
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
    if args.radmc_dir:
        if args.star or args.star_temp is not None or args.star_radius is not None:
            print("note: --star/--star-temp/--star-radius are ignored with "
                  "--radmc-dir (stars.inp is used)")
    else:
        resolve_star(args)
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

        shape = (phif.size - 1, thetaf.size - 1, rf.size - 1)
        dust_path = args.dust_file or os.path.join(args.dir,
                                                   "dust_density.inp")
        if os.path.exists(dust_path):
            print(f"using existing dust density file: {dust_path}")
            print("  (--dust-to-gas, --dust-scale-height-ratio and the dust "
                  "masks are ignored)")
            density = np.asarray(read_radmc_field(dust_path, shape)[0],
                                 dtype=np.float64)
        else:
            needs_temp = (args.dust_scale_height_ratio != 1.0
                          or np.isfinite(args.dust_temp_max)
                          or np.isfinite(args.dust_z_over_r_max)
                          or args.include_thermal or args.thermal_source)
            if needs_temp:
                out2 = my_athena_read.readhdf5(os.path.join(
                    args.dir, f"{args.name}.out2.{args.step}.athdf"))
                temperature = gas_temperature(out2, args.temperature_field,
                                              gas.shape)
            else:
                temperature = np.zeros_like(gas)
            density = np.asarray(
                make_dust_density(gas, temperature, rf, thetaf, args),
                dtype=np.float64)
            if not args.no_save_dust:
                write_radmc_field(dust_path, density)
                print(f"wrote dust density file: {dust_path}")
        print(f"dust mass={dust_mass(density, rf, thetaf, phif):.6g} g; "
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
