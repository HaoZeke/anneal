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
# The sitemap joins this address with the name of each page, so it ends with a slash.
html_baseurl = "https://anneal.rgoswami.me/"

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
    "Typed simulated-annealing components in Rust, Python, and C."
)
meerkat_programming_languages = ["Rust", "Python", "C"]

html_extra_path = ["_headers"]
html_js_files = [("js/webmcp.js", {"defer": "defer"})]


def _inject_sota_head(app, pagename, templatename, context, doctree):
    metatags = context.get("metatags", "")
    if 'name="color-scheme"' not in metatags:
        metatags += '<meta name="color-scheme" content="light dark">\n'
    if 'type="text/markdown"' not in metatags:
        metatags += '<link rel="alternate" type="text/markdown" href="/llms.txt" title="LLMs summary">\n'
    context["metatags"] = metatags


def _write_sota_well_known(app, exception):
    if exception is not None or app.builder.name != "html":
        return
    import hashlib
    import json
    from pathlib import Path

    out = Path(app.outdir)
    base = "https://anneal.rgoswami.me"
    skill_slug = "anneal"
    skill_desc = (
        "Navigate anneal documentation for bound-constrained global "
        "optimization and simulated annealing in Rust, Python, and C."
    )
    skill_md = (
        "---\n"
        f"name: {skill_slug}\n"
        f"description: {skill_desc}\n"
        "---\n\n"
        "# anneal Documentation\n\n"
        f"- Canonical docs: {base}/\n"
        "- Source repository: https://github.com/HaoZeke/anneal\n"
        f"- Concise Markdown index: {base}/llms.txt\n"
        f"- Full Markdown manual: {base}/llms-full.txt\n"
        f"- Sitemap: {base}/sitemap.xml\n"
        f"- Security contact (RFC 9116): {base}/.well-known/security.txt\n\n"
        "## Content negotiation\n\n"
        f"Request `{base}/` with `Accept: text/markdown` for Markdown output.\n"
    )
    well_known = out / ".well-known" / "agent-skills"
    skill_dir = well_known / skill_slug
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_path = skill_dir / "SKILL.md"
    skill_path.write_text(skill_md, encoding="utf-8")
    digest = hashlib.sha256(skill_path.read_bytes()).hexdigest()
    payload = {
        "$schema": "https://schemas.agentskills.io/discovery/0.2.0/schema.json",
        "skills": [
            {
                "name": skill_slug,
                "type": "skill-md",
                "description": skill_desc,
                "url": f"{base}/.well-known/agent-skills/{skill_slug}/SKILL.md",
                "digest": f"sha256:{digest}",
            }
        ],
    }
    (well_known / "index.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out / ".well-known" / "security.txt").write_text(
        "-----BEGIN PGP SIGNED MESSAGE-----\n"
        "Hash: SHA512\n"
        "\n"
        "Contact: mailto:rgoswami@ieee.org\n"
        "Expires: 2027-12-31T23:59:59Z\n"
        "Encryption: openpgp4fpr:74b1f67d8e43a94a755407689ccce36402cb49a6\n"
        "Preferred-Languages: en\n"
        "Canonical: https://anneal.rgoswami.me/.well-known/security.txt\n"
        "\n"
        "-----BEGIN PGP SIGNATURE-----\n"
        "\n"
        "iHUEARYKAB0WIQTLWnIjE7Jxfx+YNxaG0nKo6W94UwUCazc5DAAKCRCG0nKo6W94\n"
        "U3IHAP0SfOXsObc3gUTFucoV6tpD+X85Yk3KBhWN6sXNkkNgPwEA8N4NiHbC3QXz\n"
        "2peAxrxXjT5497vZRFuB5huOu++yuQY=\n"
        "=sGzE\n"
        "-----END PGP SIGNATURE-----\n",
        encoding="utf-8",
    )


def setup(app):
    app.connect("html-page-context", _inject_sota_head)
    app.connect("build-finished", _write_sota_well_known, priority=950)
