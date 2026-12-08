"""Monte-Carlo dust continuum tools for RADMC-3D-format disk models.

Modules
-------
rt_common
    Physical constants, dust opacity interpolation, Planck and stellar
    spectra, dust density/mass helpers.
radmc_io
    Readers for RADMC-3D model files and the observer basis.
mc_geom
    Numba geometry kernels (grid lookup, boundary distances, RNG).
camera_rt
    Scattering/thermal source-function Monte Carlo and camera ray tracer.
mctherm
    Command line: dust temperature Monte Carlo (``python -m mc.mctherm``).
scatter_camera
    Command line: dust scattering/continuum image
    (``python -m mc.scatter_camera``).

The two command line scripts also run directly, e.g.
``python mc/mctherm.py --radmc-dir MODEL``.
"""

__all__ = [
    "rt_common", "radmc_io", "mc_geom", "camera_rt", "mctherm",
    "scatter_camera",
]
