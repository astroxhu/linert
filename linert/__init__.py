"""linert: LTE line radiative transfer for Athena++ disk simulations.

This package contains the radiative-transfer core, the line-of-sight sampler,
and the supporting readers used by the command-line scripts.
"""

from pathlib import Path

__version__ = "0.1.0"

# Directory containing the bundled H2 line list and line-number table.
DATA_DIR = Path(__file__).resolve().parent / "data"

__all__ = ["DATA_DIR", "__version__"]
