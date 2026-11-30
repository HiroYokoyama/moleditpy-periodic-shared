"""Canonical source of the modules the periodic MoleditPy plugins share.

Nothing imports this package at runtime.  Plugins are installed as
self-contained folders and cannot import from one another, so each vendors
byte-identical copies of the files it takes, materialized from a pinned
submodule of this repository.
"""

from __future__ import annotations

__version__ = "1.3.0"

#: Modules released together under the repository version.
MODULES = (
    "cell_model",
    "elements",
    "cell_preview",
    "structure_panel",
)
