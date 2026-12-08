"""Lazy reader for Athena++ snapshots described by :mod:`linert.athena_outputs`.

The three command-line drivers (:mod:`scripts.render_line`,
:mod:`scripts.linert_flux`, :mod:`scripts.pygetgassig`) take ``<dir> <sim>
<step>`` -- without the ``.out1`` suffix -- and ask a :class:`Snapshot` for
logical quantities::

    snap = Snapshot("/data/as209", "tq", "00100")
    x1f, x2f, x3f = snap.grid()
    h2 = snap.h2
    temperature = snap.temperature
    vr, vtheta, vphi = snap.velocity()

which file and which HDF5 dataset each of these maps to is defined in
:mod:`linert.athena_outputs` (or in a user-supplied configuration module passed
as ``config=``).
"""

import importlib.util
import os
import types
import warnings

from . import my_athena_read

#: Order in which products are searched when the caller does not name one.
PRODUCT_ORDER = ("hydro", "chemistry", "mhd", "radiation")


def normalise_sim(sim):
    """Drop a trailing ``.out1`` from *sim* (accepted for backwards compat)."""
    sim = str(sim)
    if sim.endswith(".out1"):
        warnings.warn(
            "the <sim> argument should not include '.out1'; "
            "pass %r instead" % sim[:-5],
            stacklevel=3,
        )
        return sim[:-5]
    return sim


def load_config(config=None):
    """Return the configuration object for *config*.

    Parameters
    ----------
    config : None, dict or path-like
        ``None`` uses :mod:`linert.athena_outputs`; a dictionary is wrapped in
        a namespace (its ``PRODUCTS`` key or itself is used as the product
        table); a path is imported as a Python module with the same layout as
        ``linert/athena_outputs.py``.

    Returns
    -------
    module or SimpleNamespace
        Object with a ``PRODUCTS`` mapping and, optionally,
        ``EXPORT_SPECIES``.
    """
    if config is None:
        from . import athena_outputs
        return athena_outputs
    if isinstance(config, dict):
        return types.SimpleNamespace(PRODUCTS=config.get("PRODUCTS", config))
    path = os.path.abspath(os.fspath(config))
    if not os.path.exists(path):
        raise FileNotFoundError(f"athena configuration not found: {path}")
    spec = importlib.util.spec_from_file_location("linert_athena_config", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "PRODUCTS"):
        raise AttributeError(f"{path} defines no PRODUCTS dictionary")
    return module


class Snapshot:
    """One ``(<sim>, <step>)`` snapshot of an Athena++ run.

    Products are read lazily and cached, so asking for the grid and the
    velocity field of the same ``out1`` file opens it only once.

    Parameters
    ----------
    directory : str
        Directory holding the ``*.athdf`` files.
    sim : str
        Snapshot prefix, *without* the ``.out1`` suffix (``"tq"``).
    step : str
        Step number as written in the file name (``"00100"``).
    config : None, dict or str, optional
        Athena++ output description, see :func:`load_config`.
    """

    def __init__(self, directory, sim, step, config=None):
        self.directory = os.fspath(directory)
        self.sim = normalise_sim(sim)
        self.step = str(step)
        self.config = load_config(config)
        self.products = self.config.PRODUCTS
        self._cache = {}

    def __repr__(self):
        return "Snapshot(%r, %r, %r)" % (self.directory, self.sim, self.step)

    # -- files -----------------------------------------------------------
    def spec(self, product):
        try:
            return self.products[product]
        except KeyError:
            raise KeyError(
                "unknown product %r; configured products: %s"
                % (product, ", ".join(self.products))
            ) from None

    def filename(self, product):
        """Absolute-ish path of the file backing *product*."""
        template = self.spec(product)["file"]
        return os.path.join(self.directory,
                            template.format(sim=self.sim, step=self.step))

    def has(self, product):
        """Whether the file backing *product* exists."""
        return product in self.products and os.path.exists(
            self.filename(product))

    # -- data ------------------------------------------------------------
    def data(self, product="hydro"):
        """Raw HDF5 dictionary of *product* (``readhdf5`` output)."""
        path = self.filename(product)
        if path not in self._cache:
            if not os.path.exists(path):
                raise FileNotFoundError(
                    "missing Athena++ file for product %r: %s"
                    % (product, path))
            self._cache[path] = my_athena_read.readhdf5(path)
        return self._cache[path]

    def variable(self, role, product=None):
        """HDF5 dataset name that *role* maps to."""
        if product is None:
            for name in PRODUCT_ORDER:
                if name in self.products and role in self.products[name].get(
                        "variables", {}):
                    return name, self.products[name]["variables"][role]
        else:
            variables = self.products[product].get("variables", {})
            if role in variables:
                return product, variables[role]
        known = sorted({key for spec in self.products.values()
                        for key in spec.get("variables", {})})
        raise KeyError(
            "logical variable %r is not configured; known names: %s"
            % (role, ", ".join(known) or "(none)"))

    def dataset(self, role, product=None):
        """HDF5 dataset name for the logical variable *role*."""
        return self.variable(role, product)[1]

    def field(self, role, product=None):
        """Array for the logical variable *role* (``"h2"``, ``"x1"``, ...)."""
        name, dataset = self.variable(role, product)
        try:
            return self.data(name)[dataset]
        except KeyError:
            raise KeyError(
                "product %r (%s) has no dataset %r; available: %s"
                % (name, self.filename(name), dataset,
                   ", ".join(sorted(self.data(name))))
            ) from None

    # -- convenience -----------------------------------------------------
    def species(self):
        """Chemical species to export, ``{output basename: dataset}``."""
        table = dict(getattr(self.config, "EXPORT_SPECIES", {}) or {})
        if not table:
            raise KeyError(
                "the configuration defines no EXPORT_SPECIES table; add one "
                "to export chemistry with radmc_genchem")
        return table

    def grid(self):
        """Grid face coordinates ``(x1f, x2f, x3f)``."""
        return self.field("x1"), self.field("x2"), self.field("x3")

    def velocity(self):
        """Velocity components in code units, ``(v1, v2, v3)``."""
        return (self.field("velocity1"), self.field("velocity2"),
                self.field("velocity3"))

    @property
    def density(self):
        """Mass density in code units (usually ``out1``)."""
        return self.field("density")

    @property
    def temperature(self):
        """Gas temperature in K (``out2``)."""
        return self.field("temperature")

    @property
    def h2(self):
        """H2 number density in cm^-3 (``out2``)."""
        return self.field("h2")
