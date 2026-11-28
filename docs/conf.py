"""Sphinx configuration for the ctkit documentation."""

from __future__ import annotations

import os
import sys
from importlib.metadata import PackageNotFoundError, version as _version

sys.path.insert(0, os.path.abspath(".."))

project = "ctkit"
author = "Joseph Rich"
copyright = "2026, Joseph Rich"
try:
    release = _version("ctkit")
except PackageNotFoundError:  # building from a checkout without installing
    import ctkit

    release = ctkit.__version__
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "sphinxarg.ext",
    "myst_nb",
]

source_suffix = {".rst": "restructuredtext", ".md": "myst-nb", ".ipynb": "myst-nb"}
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "**.ipynb_checkpoints"]

# --- autodoc -----------------------------------------------------------------
autosummary_generate = True
autodoc_default_options = {"members": True, "member-order": "bysource"}
autodoc_typehints = "description"
autodoc_typehints_description_target = "documented"
# Optional extras: their modules import these lazily, but mock them so the API
# pages build without torch or pyradiomics installed.
autodoc_mock_imports = ["radiomics", "totalsegmentator", "torch"]

napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_rtype = False

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "pandas": ("https://pandas.pydata.org/docs", None),
    "nibabel": ("https://nipy.org/nibabel", None),
}

# --- notebooks ---------------------------------------------------------------
# The notebooks live in notebooks/ at the repository root; copy them in so
# Sphinx can see them (and their links to each other resolve).
import shutil
from pathlib import Path

_here = Path(__file__).parent
(_here / "notebooks").mkdir(exist_ok=True)
for _nb in (_here.parent / "notebooks").glob("*.ipynb"):
    shutil.copy2(_nb, _here / "notebooks" / _nb.name)

# The notebooks download data or take minutes; render them as written.
nb_execution_mode = "off"
myst_enable_extensions = ["colon_fence", "deflist"]
myst_heading_anchors = 3

# --- HTML --------------------------------------------------------------------
html_theme = "furo"
html_title = f"ctkit {release}"
html_logo = "_static/logo.svg"
html_favicon = "_static/favicon.svg"
html_static_path = ["_static"]
html_theme_options = {
    "sidebar_hide_name": False,
    "source_repository": "https://github.com/pachterlab/ctkit",
    "source_branch": "main",
    "source_directory": "docs/",
    "light_css_variables": {
        "color-brand-primary": "#0A6F6B",
        "color-brand-content": "#0A6F6B",
    },
    "dark_css_variables": {
        "color-brand-primary": "#2FC4BE",
        "color-brand-content": "#2FC4BE",
    },
}
