#!/usr/bin/env python3
"""Compute H2 S(1)-S(9) moment maps, fluxes, and emitting areas.

The script projects an Athena++ snapshot onto an observer grid, renders each
H2 pure rotational line with the LTE radiative-transfer solver, and reports

* velocity-integrated intensities,
* integrated fluxes in erg s^-1 cm^-2 and Jy km s^-1,
* optional contour-based emitting areas, enclosed masses, and column densities.

Example
-------
::

    python scripts/linert_flux.py <dir> <sim> <step> \
        --incl 90 --dist_pc 100 --contour --save_npy --plot --saveplot

``<sim>`` is the snapshot prefix without the ``.out1`` suffix (``tq`` for
``tq.out1.00100.athdf``); the file/dataset names are defined by
:mod:`linert.athena_outputs` and can be overridden with ``--config``.

The ``--contour`` option requires the ``radmc_input`` arrays written by
``scripts/radmc_genchem.py``.
"""

import argparse
import sys

import matplotlib

# Use a non-interactive backend unless the user explicitly asks for a window.
if "--show" in sys.argv:
    matplotlib.use("macosx" if sys.platform == "darwin" else "TkAgg")
else:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import cmasher as cmr
import numpy as np

from linert import DATA_DIR
from linert.contour_analyzer import ContourAnalyzer
from linert.edgeoncolumn import sph_los_scalar, sph_los_vector
from linert.emission_lte import parse_radmc_linelist, render_2d_image_rt
from linert import my_athena_read
from linert.snapshot import Snapshot

# Athena++ code units used by this simulation setup.
LUNIT = 1.49597871e13  # cm per length unit (1 AU)
TUNIT = 31556926.0     # s per time unit (1 yr)


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Radiative-transfer flux and emission-area generator "
                    "for H2 S lines."
    )
    parser.add_argument("dir", type=str, help="Directory containing the snapshot.")
    parser.add_argument("name", type=str,
                        help="Snapshot prefix, without '.out1' (e.g. 'tq').")
    parser.add_argument("step", type=str, help="Snapshot step number.")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Athena++ output description (default: linert/athena_outputs.py).",
    )
    parser.add_argument(
        "--lte",
        action="store_true",
        help="Use LTE level populations instead of the optically thin "
             "non-LTE solver.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print the HDF5 reader's diagnostic output (dataset lists, "
             "block ranges).",
    )
    parser.add_argument(
        "--incl",
        type=float,
        default=90.0,
        help="Inclination in degrees (0 = face-on, 90 = edge-on).",
    )
    parser.add_argument(
        "--dist_pc",
        type=float,
        default=100.0,
        help="Source distance in pc.",
    )
    parser.add_argument(
        "--save_npy",
        action="store_true",
        help="Save each line's moment-0 map as a .npy file.",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Create a 3x3 panel figure of the line moment maps.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the figure window (otherwise the Agg backend is used).",
    )
    parser.add_argument(
        "--contour",
        action="store_true",
        help="Draw contours and compute emitting areas and masses.",
    )
    parser.add_argument(
        "--area_threshold",
        type=float,
        default=10.0,
        help="Contour level as max(moment0) / threshold.",
    )
    parser.add_argument(
        "--rlim",
        type=float,
        default=5.5,
        help="Plot half-width in arcsec.",
    )
    parser.add_argument(
        "--saveplot",
        action="store_true",
        help="Save the figure to --output.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="momentspec_3x3_grid.png",
        help="Output figure name.",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Compute only the first line (S1) for a quick check.",
    )
    parser.add_argument(
        "--linelist",
        type=str,
        default=str(DATA_DIR / "linelist_h2.inp"),
        help="Path to the RADMC-3D format-1 line list.",
    )
    return parser.parse_args()


def load_snapshot(directory, name, step, config=None):
    """Open the hydro and chemistry products of one snapshot."""
    return Snapshot(directory, name, step, config=config)


def build_cubes(snap, nz, zfac, npix, incl, phi, posang, halfwidth):
    """Build density, temperature, and line-of-sight velocity cubes."""
    x1f, x2f, x3f = snap.grid()
    _, gas3d, zgridf, xpix, ypix = sph_los_scalar(
        snap.h2.astype(np.float32),
        x1f.astype(np.float32),
        x2f.astype(np.float32),
        x3f.astype(np.float32),
        Nz=nz,
        zfac=zfac,
        npix=npix,
        incl=incl,
        posang=posang,
        phi=phi,
        halfwidth=halfwidth,
    )

    _, t3d, _, _, _ = sph_los_scalar(
        snap.temperature.astype(np.float32),
        x1f.astype(np.float32),
        x2f.astype(np.float32),
        x3f.astype(np.float32),
        Nz=nz,
        zfac=zfac,
        npix=npix,
        incl=incl,
        posang=posang,
        phi=phi,
        halfwidth=halfwidth,
    )

    v1, v2, v3 = snap.velocity()
    vr_cgs = v1.astype(np.float32) * LUNIT / TUNIT
    vtheta_cgs = v2.astype(np.float32) * LUNIT / TUNIT
    vphi_cgs = v3.astype(np.float32) * LUNIT / TUNIT

    v3d = sph_los_vector(
        [vr_cgs, vtheta_cgs, vphi_cgs],
        x1f.astype(np.float32),
        x2f.astype(np.float32),
        x3f.astype(np.float32),
        Nz=nz,
        zfac=zfac,
        npix=npix,
        incl=incl,
        posang=posang,
        phi=phi,
        halfwidth=halfwidth,
    )

    zgridf = zgridf * LUNIT
    return gas3d, t3d, v3d, zgridf, xpix, ypix


def load_contour_inputs(directory, step, distance_pc):
    """Load the spherical density grid used for enclosed-mass estimates."""
    npy_folder = f"{directory}/radmc_input"
    x1f_den = np.load(npy_folder + "/x1f.npy") / distance_pc  # AU -> arcsec
    x2f_den = np.load(npy_folder + "/x2f.npy")                 # radians
    density_grid = np.load(npy_folder + "/H2" + step + ".npy")[0]
    return x1f_den, x2f_den, density_grid


def main():
    args = parse_args()
    my_athena_read.VERBOSE = args.verbose

    q_func, lines = parse_radmc_linelist(args.linelist)

    populations = None
    if not args.lte:
        from linert.populations import PopulationTable
        populations = PopulationTable(q_func, lines)
        print("non-LTE level populations (optically thin, CMB background); "
              "use --lte for LTE")

    # H2 S(1)-S(9) line IDs from the bundled h2linenumber.txt table.
    target_ids = [49, 74, 97, 120, 140, 164, 187, 209, 234]
    line_names = ["s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9"]
    wavelengths = [17.0346, 12.2786, 9.6649, 8.0251, 6.9095,
                   6.1086, 5.5112, 5.0531, 4.6947]

    if args.test:
        target_ids = target_ids[:1]
        line_names = line_names[:1]
        wavelengths = wavelengths[:1]

    au = 1.496e13              # cm
    pc_au = 206264.80624538    # au per pc
    distance_pc = args.dist_pc

    snap = load_snapshot(args.dir, args.name, args.step, args.config)

    # Image and ray parameters.  ``halfwidth`` is in code length units (AU).
    nz = 600
    zfac = 20.0
    nlam = 21
    npix = 600
    incl = args.incl
    phi = 0.0
    posang = 0.0
    halfwidth = 500.0
    widthkms = 10.0

    gas3d, t3d, v3d, zgridf, _, _ = build_cubes(
        snap, nz, zfac, npix, incl, phi, posang, halfwidth,
    )

    # Pixel area in arcsec^2 and the steradian-per-arcsec^2 conversion.
    dx_au = 2.0 * halfwidth / npix
    arcsec_per_au = 1.0 / distance_pc
    pix_area_arcsec2 = (dx_au * arcsec_per_au) ** 2
    sr_per_arcsec2 = 1.0 / (206264.806**2)

    contour_inputs = None
    if args.contour:
        contour_inputs = load_contour_inputs(args.dir, args.step, distance_pc)

    xarr = np.linspace(-halfwidth, halfwidth, npix) * arcsec_per_au
    yarr = xarr

    print(f"{'Line':<6}{'ID':<6}{'lam(um)':<10}{'flux erg/s/cm2':<20}"
          f"{'Jy km/s':<12}{'area arcsec2':<15}{'area sr':<12}")
    print("-" * 75)

    # Phase 1: render each line and store its moment-0 map.
    moment_maps = np.zeros((len(target_ids), npix, npix))
    lam_cms = np.zeros(len(target_ids))
    dnu_hz = np.zeros(len(target_ids))
    flux_arr = []

    for k, (target_id, name) in enumerate(zip(target_ids, line_names)):
        velocity_grid, image_cube, _tau_cube = render_2d_image_rt(
            target_id,
            zgridf,
            t3d,
            gas3d,
            v3d,
            q_func,
            lines,
            nlam=nlam,
            widthkms=widthkms,
            populations=populations,
        )

        idx = np.where(lines["id"] == target_id)[0][0]
        lam_cm = lines["lam_microns"][idx] * 1.0e-4
        lam_cms[k] = lam_cm
        nu_0 = 2.9979e10 / lam_cm

        dv_kms = np.abs(velocity_grid[1] - velocity_grid[0])
        dnu_hz[k] = nu_0 * (dv_kms * 1.0e5 / 2.9979e10)

        moment0_cgs = np.sum(image_cube, axis=0) * dnu_hz[k]
        moment0 = moment0_cgs * sr_per_arcsec2
        moment_maps[k] = moment0

        flux = np.sum(moment0) * pix_area_arcsec2  # erg s^-1 cm^-2
        jy_kms = flux / 1.0e-23 * lam_cm / 1.0e5
        flux_arr.append(flux)

        if args.save_npy:
            save_name = f"{args.dir}/M0H2{name}_{args.step}.npy"
            np.save(save_name, moment0)
            print(f"Saved moment-0 map to {save_name}")

    # Phase 2: optional contour analysis of the moment maps.
    area_ster = []
    col_den = []
    all_contours = {}

    for k, (target_id, name) in enumerate(zip(target_ids, line_names)):
        moment0 = moment_maps[k]
        lam_cm = lam_cms[k]
        flux = flux_arr[k]
        jy_kms = flux / 1.0e-23 * lam_cm / 1.0e5

        area_str = ""
        sr_str = ""

        if args.contour:
            # Use a hidden figure so the contour extraction does not depend on
            # the current interactive axes.
            fig_tmp, ax_tmp = plt.subplots()
            contour_set = ax_tmp.contour(
                xarr,
                yarr,
                moment0,
                levels=[np.max(moment0) / args.area_threshold],
                colors="w",
            )
            plt.close(fig_tmp)

            paths = contour_set.get_paths()
            all_contours[name] = [p.vertices for p in paths]

            analyzer = ContourAnalyzer(contour_set, show_results=False)
            x1f_den, x2f_den, density_grid = contour_inputs
            mass = analyzer.calculate_mass(x1f_den, x2f_den, density_grid,
                                           debug=False)
            mass *= (distance_pc * au)**3

            area_arcsec2 = analyzer.total_area
            area_cm2 = area_arcsec2 * (distance_pc * au)**2
            area_sr = area_arcsec2 / pc_au**2
            column_density = 2.0 * mass / area_cm2
            col_den.append(column_density)
            area_ster.append(area_sr)

            area_str = f"{area_arcsec2:.3e}"
            sr_str = f"{area_sr:.3e}"
            print(
                f"  area arcsec2={area_arcsec2:.3e} "
                f"cm2={area_cm2:.3e} mass={mass:.3e} g "
                f"Ncol={column_density:.3e} cm-2"
            )

        lam_um = lines["lam_microns"][np.where(lines["id"] == target_id)[0][0]]
        print(f"{name:<6}{target_id:<6}{lam_um:<10.4f}{flux:<20.4e}"
              f"{jy_kms:<12.4e}{area_str:<15}{sr_str:<12}")

    np.save("h2_flux_s1_s9.npy", np.array(flux_arr))
    print("Saved flux list to h2_flux_s1_s9.npy")

    # Phase 3: optional 3x3 figure of the moment maps.
    if args.plot:
        fig = plt.figure(figsize=(9.6, 8))

        for k, (target_id, name) in enumerate(zip(target_ids, line_names)):
            moment0 = moment_maps[k]
            ax = fig.add_subplot(3, 3, k + 1)
            image = ax.imshow(
                moment0,
                origin="lower",
                cmap=cmr.chroma,
                extent=[xarr[0], xarr[-1], xarr[0], xarr[-1]],
            )

            if args.contour:
                ax.contour(
                    xarr,
                    yarr,
                    moment0,
                    levels=[np.max(moment0) / args.area_threshold],
                    colors="w",
                )

            ax.set_title(
                f"H2 {name} ($\\lambda$={wavelengths[k]} $\\mu$m)",
                fontsize=11,
            )
            ax.set_xlim(-args.rlim, args.rlim)
            ax.set_ylim(-args.rlim, args.rlim)

            if k > 5:
                ax.set_xlabel("offset [arcsec]")
            else:
                ax.set_xticklabels([])

            if k in (0, 3, 6):
                ax.set_ylabel("offset [arcsec]")
            else:
                ax.set_yticklabels([])

            colorbar = plt.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
            colorbar.set_label(r"Intensity [erg/s/cm$^2$/arcsec$^2$]")

        plt.tight_layout()

        if args.saveplot:
            plt.savefig(args.output, dpi=300)
            print(f"Figure saved to {args.output}")

        plt.show()

    if args.contour:
        np.save("h2_contours.npy", all_contours)
        print("Contours saved to h2_contours.npy")
        print("list of flux (erg/s/cm2)")
        print(flux_arr)
        print("list of area in solid angle (sr)")
        print(area_ster)
        print("list of column density (cm-2)")
        print(col_den)


if __name__ == "__main__":
    main()
