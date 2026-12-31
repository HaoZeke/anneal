# Copyright (c) anneal developers
"""Sphinx configuration for the anneal documentation site."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "ext")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "scripts")))

from anneal_version import package_version

project = "anneal"
copyright = "2026--present, anneal developers"
author = "anneal developers"
release = package_version()
version = release
html_logo = "../../branding/logo/anneal_logo.png"
html_favicon = "_static/favicon.png"

extensions = [
    "sphinx.ext.autodoc",
    "sphinxcontrib_rust",
    # Restores the stock Markdown link rule after sphinxcontrib_rust.
    "markdown_links",
    "sphinx_rustdoc_postprocess",
    "anneal_docutils",
    "meerkat.sphinx_site",
]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "eindir": ("https://eindir.rgoswami.me", None),
}

rust_crates = {
    "anneal_core": os.path.abspath("../../"),
}
rust_doc_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "crates")
rust_rustdoc_fmt = "rst"
rust_generate_mode = "always"

rustdoc_postprocess_toctree_target = "reference/rust-api.rst"
rustdoc_postprocess_toctree_rst = """
Rust API (``anneal-core``)
--------------------------

.. toctree::
   :maxdepth: 2

   ../crates/anneal_core/lib
   ../crates/anneal_core/bin/anneal
"""

html_theme_options = {
    "light_logo": "_static/anneal_icon.png",
    "dark_logo": "_static/anneal_icon.png",
    "og_image_url": "https://anneal.rgoswami.me/_static/og-image.png",
    "accent_color": "teal",
    "dark_code": True,
    "globaltoc_expand_depth": 1,
}

meerkat_site_description = (
    "Typed simulated-annealing library in Rust, Python, and C with composable "
    "objective, cooling, neighbor, move, and acceptance laws."
)
meerkat_programming_languages = ["Rust", "Python", "C"]
