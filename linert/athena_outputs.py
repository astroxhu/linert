"""Description of the Athena++ output files read by the linert scripts.

The scripts never hard-code Athena++ file or variable names.  They ask a
:class:`linert.snapshot.Snapshot` for logical quantities such as ``"h2"`` or
``"temperature"``, and this module defines what those names mean for a given
simulation.  Edit it (or pass ``--config other_file.py`` to the scripts) when
an Athena++ setup writes different file or dataset names; this is the only
place that has to change.

Structure
---------
``PRODUCTS`` maps a product name to

``file``
    Filename template.  ``{sim}`` is the ``<sim>`` command-line argument and
    ``{step}`` the ``<step>`` argument, so ``"{sim}.out1.{step}.athdf"`` with
    ``sim="tq"`` and ``step="00100"`` resolves to ``tq.out1.00100.athdf``.
``variables``
    Mapping ``logical name -> HDF5 dataset name``.

Two products may point at the same file (several setups write the magnetic
field into ``out1``); the file is only read once.

Logical names
-------------
``hydro``
    ``x1``, ``x2``, ``x3``          grid face coordinates (``x1f``, ...)
    ``density``                     mass density in code units
    ``velocity1``, ``velocity2``, ``velocity3``
                                    velocity components in code units
``chemistry``
    ``temperature``                 gas temperature in K
    ``h2``                          H2 number density in cm^-3
``mhd``
    ``bfield1``, ``bfield2``, ``bfield3``
                                    magnetic field in code units
``radiation``
    whatever the radiation module writes (e.g. ``energy``, ``flux1``)

Only the products actually requested by a script are read.

``EXPORT_SPECIES`` lists the chemical species written by
``scripts/radmc_genchem.py`` as ``{output basename: HDF5 dataset}``; add rows
there to export more species.
"""

PRODUCTS = {
    # out1: hydrodynamics plus the spherical grid.
    "hydro": {
        "file": "{sim}.out1.{step}.athdf",
        "variables": {
            "x1": "x1f",
            "x2": "x2f",
            "x3": "x3f",
            "density": "rho",
            "velocity1": "vel1",
            "velocity2": "vel2",
            "velocity3": "vel3",
        },
    },
    # out2: chemistry and temperature.
    "chemistry": {
        "file": "{sim}.out2.{step}.athdf",
        "variables": {
            "temperature": "T",
            "h2": "H2",
        },
    },
    # Magnetic field.  This setup writes it into out1; point "file" at
    # "{sim}.out3.{step}.athdf" (or whatever applies) if yours does not.
    "mhd": {
        "file": "{sim}.out1.{step}.athdf",
        "variables": {
            "bfield1": "Bcc1",
            "bfield2": "Bcc2",
            "bfield3": "Bcc3",
        },
    },
    # Radiation / extra scalars.  Unused by the current scripts; adjust the
    # template and the variable names to match your radiation module.
    "radiation": {
        "file": "{sim}.out4.{step}.athdf",
        "variables": {},
    },
}

#: Chemical species exported to ``radmc_input/`` by
#: ``scripts/radmc_genchem.py``: ``{output basename: HDF5 dataset}``.
EXPORT_SPECIES = {
    "H2": "H2",
    "CO": "CO",
    "C": "C",
    "HCO+": "HCO+",
    "N2H+": "N2H+",
}
