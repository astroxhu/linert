#!/usr/bin/env python3
"""Render a synthetic line image from an Athena++ snapshot.

The script reads the hydrodynamic state from ``out1`` and the
chemistry/temperature fields from ``out2``, projects the gas onto an
observer-oriented line-of-sight grid, and solves the LTE radiative transfer
equation for one transition.  The output is either an interactive channel map
or a velocity-integrated (moment-0) image.

Example
-------
::

    python scripts/render_line.py <dir> <sim> <step> \
        --target_id 49 --moment0 --save_npy --incl 45 --log_scale

``<sim>`` is the snapshot prefix without the ``.out1`` suffix (``tq`` for
``tq.out1.00100.athdf``).  Which file and which datasets are read is defined
by :mod:`linert.athena_outputs` and can be overridden with ``--config``.
"""

import argparse
import time

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.widgets import Slider

from linert import DATA_DIR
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
        description="Radiative-transfer image generator for line emission."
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
        "--moment0",
        action="store_true",
        help="Render the velocity-integrated map instead of channel maps.",
    )
    parser.add_argument(
        "--save_npy",
        action="store_true",
        help="Save the moment-0 map as a .npy file.",
    )
    parser.add_argument(
        "--target_id",
        type=int,
        default=234,
        help="RADMC-3D line ID from the line list (default: 234, H2 S(9)).",
    )
    parser.add_argument(
        "--incl",
        type=float,
        default=45.0,
        help="Inclination in degrees (0 = face-on, 90 = edge-on).",
    )
    parser.add_argument(
        "--log_scale",
        action="store_true",
        help="Use a logarithmic color scale.",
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


def build_line_of_sight_cubes(snap, nz, zfac, npix, incl, phi, posang,
                              halfwidth):
    """Project density, temperature, and velocity onto the observer grid.

    Returns
    -------
    gas3d : ndarray
        H2 number density along each ray, shape ``(nz, npix, npix)``.
    t3d : ndarray
        Gas temperature cube with the same shape.
    v3d : ndarray
        Line-of-sight velocity cube in cm/s.
    zgridf : ndarray
        Ray cell faces in cm, shape ``(nz + 1, npix, npix)``.
    xpix, ypix : ndarray
        Image-plane coordinates in code length units.
    """
    x1f, x2f, x3f = snap.grid()

    gas2d, gas3d, zgridf, xpix, ypix = sph_los_scalar(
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

    # The temperature uses the same ray geometry as the density.
    t2d, t3d, _, _, _ = sph_los_scalar(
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

    # Convert the three Athena++ velocity components to cm/s.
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

    # Ray cell faces are stored in code length units; convert to cm.
    zgridf = zgridf * LUNIT
    return gas3d, t3d, v3d, zgridf, xpix, ypix


def moment0_map(image_cube, lines, target_id, velocity_grid):
    """Integrate a data cube over frequency and convert to arcsec^-2 units.

    Parameters
    ----------
    image_cube : ndarray
        Specific intensity with shape ``(n_lambda, npix, npix)`` in
        erg s^-1 cm^-2 sr^-1.
    lines : dict
        Parsed line-list dictionary.
    target_id : int
        RADMC-3D line ID.
    velocity_grid : ndarray
        Channel velocities in km/s.

    Returns
    -------
    moment0 : ndarray
        Velocity-integrated intensity in erg s^-1 cm^-2 arcsec^-2.
    """
    idx = np.where(lines["id"] == target_id)[0][0]
    wavelength_cm = lines["lam_microns"][idx] * 1.0e-4
    nu_0 = 2.9979e10 / wavelength_cm

    # Convert the channel spacing from km/s to Hz.
    dv_kms = np.abs(velocity_grid[1] - velocity_grid[0])
    dnu_hz = nu_0 * (dv_kms * 1.0e5 / 2.9979e10)

    # Integrate I_nu over frequency and convert sr^-1 to arcsec^-2.
    moment0_cgs = np.sum(image_cube, axis=0) * dnu_hz
    sr_per_arcsec2 = 1.0 / (206264.806**2)
    return moment0_cgs * sr_per_arcsec2


def main():
    args = parse_args()
    my_athena_read.VERBOSE = args.verbose

    snap = load_snapshot(args.dir, args.name, args.step, args.config)

    # Image and ray parameters.  ``halfwidth`` is in code length units (AU).
    nz = 400
    zfac = 20.0
    nlam = 21
    npix = 600
    incl = args.incl
    phi = 0.0
    posang = 0.0
    halfwidth = 500.0
    widthkms = 10.0

    q_func, lines = parse_radmc_linelist(args.linelist)
    target_id = args.target_id

    populations = None
    if not args.lte:
        from linert.populations import PopulationTable
        populations = PopulationTable(q_func, lines)
        print("non-LTE level populations (optically thin, CMB background); "
              "use --lte for LTE")

    start_time = time.time()

    gas3d, t3d, v3d, zgridf, xpix, ypix = build_line_of_sight_cubes(
        snap, nz, zfac, npix, incl, phi, posang, halfwidth,
    )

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

    elapsed = time.time() - start_time
    print(f"Code execution time: {time.strftime('%H:%M:%S', time.gmtime(elapsed))}")

    fig, ax = plt.subplots()
    ax.set_aspect("equal")

    if args.moment0:
        moment0 = moment0_map(image_cube, lines, target_id, velocity_grid)

        if args.save_npy:
            try:
                step_value = int(args.step)
                save_name = f"{args.dir}/M0H2_{step_value:05d}.npy"
            except ValueError:
                save_name = f"{args.dir}/M0H2_{args.step}.npy"
            np.save(save_name, moment0)
            print(f"Saved moment-0 map to {save_name}")

        # The plot assumes a source distance of 100 pc.
        distance_pc = 100.0
        arcsec_per_au = 1.0 / distance_pc
        extent = [
            xpix.min() * arcsec_per_au,
            xpix.max() * arcsec_per_au,
            ypix.min() * arcsec_per_au,
            ypix.max() * arcsec_per_au,
        ]

        if args.log_scale:
            positive = moment0[moment0 > 0]
            vmin = np.nanmin(positive) if positive.size else 1.0e-30
            norm = LogNorm(vmin=vmin, vmax=np.nanmax(moment0))
            plot_data = np.where(moment0 > 0, moment0, vmin)
        else:
            norm = None
            plot_data = moment0

        image = ax.imshow(
            plot_data,
            origin="lower",
            extent=extent,
            cmap="inferno",
            norm=norm,
        )
        ax.set_title(f"Moment 0 map - ID {target_id} at {distance_pc:g} pc")
        ax.set_xlabel(r"$\Delta$ RA (arcsec)")
        ax.set_ylabel(r"$\Delta$ Dec (arcsec)")
        plt.colorbar(
            image,
            label=r"Intensity (erg s$^{-1}$ cm$^{-2}$ arcsec$^{-2}$)",
        )
    else:
        channel = image_cube[nlam // 2]

        if args.log_scale:
            positive = image_cube[image_cube > 0]
            vmin = np.nanmin(positive) if positive.size else 1.0e-30
            norm = LogNorm(vmin=vmin, vmax=np.nanmax(image_cube))
            plot_data = np.where(channel > 0, channel, vmin)
        else:
            norm = None
            plot_data = channel

        image = ax.imshow(
            plot_data,
            origin="lower",
            extent=[xpix.min(), xpix.max(), ypix.min(), ypix.max()],
            cmap="inferno",
            norm=norm,
        )
        plt.colorbar(image, label="Intensity")

        # Add an interactive slider for the spectral channels.
        plt.subplots_adjust(bottom=0.25)
        slider_ax = plt.axes([0.2, 0.1, 0.65, 0.03])
        channel_slider = Slider(
            ax=slider_ax,
            label="Channel",
            valmin=0,
            valmax=max(0, nlam - 1),
            valinit=nlam // 2,
            valstep=1,
        )

        def update(value):
            channel_index = int(channel_slider.val)
            new_channel = image_cube[channel_index]
            if args.log_scale:
                new_channel = np.where(new_channel > 0, new_channel, vmin)
            image.set_data(new_channel)
            ax.set_title(
                f"Channel {channel_index} "
                f"({velocity_grid[channel_index]:.2f} km/s)"
            )
            fig.canvas.draw_idle()

        channel_slider.on_changed(update)

    plt.show()


if __name__ == "__main__":
    main()
