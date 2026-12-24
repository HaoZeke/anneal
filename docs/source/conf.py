# Copyright (c) anneal developers
import html
import json
import os
import re
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "ext")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "scripts")))

from anneal_version import package_version

# -- Project information -----------------------------------------------------
project = "anneal"
copyright = "2026--present, anneal developers"
author = "anneal developers"
release = package_version()
version = release
html_logo = "../../branding/logo/anneal_logo.png"

# -- General configuration ---------------------------------------------------
extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.intersphinx",
    "sphinx_sitemap",
    "sphinxcontrib_rust",
    "sphinx_rustdoc_postprocess",
    "anneal_docutils",
    "sphinx.ext.mathjax",
]

templates_path = ["_templates"]
exclude_patterns = []

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "eindir": ("https://eindir.rgoswami.me", None),
}

# -- sphinxcontrib-rust configuration ----------------------------------------
rust_crates = {
    "anneal_core": os.path.abspath("../../"),
}
rust_doc_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "crates")
rust_rustdoc_fmt = "rst"
rust_generate_mode = "always"

# -- sphinx-rustdoc-postprocess configuration --------------------------------
rustdoc_postprocess_toctree_target = "reference/rust-api.rst"
rustdoc_postprocess_toctree_rst = """
Rust API (``anneal-core``)
--------------------------

.. toctree::
   :maxdepth: 2

   ../crates/anneal_core/lib
   ../crates/anneal_core/bin/anneal
"""

# -- Options for HTML output -------------------------------------------------
html_theme = "shibuya"
html_static_path = ["_static"]
html_extra_path = ["robots.txt", "llms.txt", "llms-full.txt", "404.html"]
html_favicon = "_static/favicon.png"
html_baseurl = "https://anneal.rgoswami.me/"

sitemap_url_scheme = "{link}"
sitemap_excludes = ["search.html", "genindex.html", "404.html"]

html_theme_options = {
    "github_url": "https://github.com/HaoZeke/anneal",
    "light_logo": "_static/anneal_icon.png",
    "dark_logo": "_static/anneal_icon.png",
    "og_image_url": "https://anneal.rgoswami.me/_static/og-image.png",
    "accent_color": "teal",
    "dark_code": True,
    "globaltoc_expand_depth": 1,
    "nav_links": [
        {
            "title": "Ecosystem",
            "children": [
                {
                    "title": "Research Portal",
                    "url": "https://research.rgoswami.me/software/",
                    "summary": "Software portfolio, adoption stats, and papers",
                    "external": True,
                },
                {
                    "title": "SciMap",
                    "url": "https://scimap.rgoswami.me/",
                    "summary": "Interactive research & software map",
                    "external": True,
                },
                {
                    "title": "eindir",
                    "url": "https://eindir.rgoswami.me/",
                    "summary": "Typed primitives for ND objectives and sampling (used by anneal)",
                    "external": True,
                },
                {
                    "title": "eOn",
                    "url": "https://eondocs.org/",
                    "summary": "Long-timescale atomistic kinetics and saddle searches",
                    "external": True,
                },
                {
                    "title": "GPRidge",
                    "url": "https://gpridge.rgoswami.me/",
                    "summary": "Gaussian-process surrogate saddle-point acceleration",
                    "external": True,
                },
                {
                    "title": "rgpot",
                    "url": "https://rgpot.rgoswami.me/",
                    "summary": "Potential-energy library and Cap'n Proto RPC server",
                    "external": True,
                },
                {
                    "title": "rgsafemath",
                    "url": "https://rgsafemath.rgoswami.me/",
                    "summary": "Certified IEEE-754 kernels & Q16.112 Ozaki-II GEMM",
                    "external": True,
                },
                {
                    "title": "d-SEAMS",
                    "url": "https://docs.dseams.info/",
                    "summary": "Deferred structural elucidation for molecular trajectories",
                    "external": True,
                },
                {
                    "title": "rgpycrumbs",
                    "url": "https://rgpycrumbs.rgoswami.me/",
                    "summary": "Reproducible scientific Python CLI & plotting helpers",
                    "external": True,
                },
                {
                    "title": "chemparseplot",
                    "url": "https://chemparseplot.rgoswami.me/",
                    "summary": "Publication plots for NEB, surfaces, and trajectories",
                    "external": True,
                },
                {
                    "title": "rsx-rs",
                    "url": "https://rsx.rgoswami.me/",
                    "summary": "Exact Gram and certified statistical genetics kernels",
                    "external": True,
                },
            ],
        },
    ],
}

html_context = {
    "source_type": "github",
    "source_user": "HaoZeke",
    "source_repo": "anneal",
    "source_version": "main",
    "source_docs_path": "/docs/orgmode/",
}

html_sidebars = {
    "**": [
        "sidebars/localtoc.html",
        "sidebars/repo-stats.html",
        "sidebars/edit-this-page.html",
    ],
}

_SITE_DESCRIPTION = (
    "Bound-constrained global optimization and simulated annealing components "
    "in Rust with Python bindings, built on typed eindir primitives."
)
_OG_IMAGE_URL = "https://anneal.rgoswami.me/_static/og-image.png"
_OG_IMAGE_ALT = "anneal global optimization and simulated annealing library"
_ROHIT_PERSON = {
    "@type": "Person",
    "@id": "https://research.rgoswami.me/#person",
    "name": "Rohit Goswami",
    "url": "https://research.rgoswami.me/",
    "identifier": "https://orcid.org/0000-0002-2393-8056",
    "sameAs": [
        "https://rgoswami.me/",
        "https://research.rgoswami.me/",
        "https://orcid.org/0000-0002-2393-8056",
        "https://github.com/HaoZeke",
        "https://scholar.google.com/citations?user=36gIdJMAAAAJ",
        "https://bsky.app/profile/rgoswami.me",
    ],
}


def _clip_description(text: str, limit: int = 155) -> str:
    clean = re.sub(r"\s+", " ", text or "").strip()
    if len(clean) <= limit:
        return clean
    chunk = clean[: limit + 1]
    cut = chunk.rfind(" ")
    if cut < 40:
        cut = limit
    return chunk[:cut].rstrip(" ,;:-") + "..."


def _extract_description(context: dict, doctree) -> str:
    meta = context.get("meta")
    if isinstance(meta, dict):
        explicit = meta.get("description")
        if isinstance(explicit, str) and explicit.strip():
            return _clip_description(explicit)
    if doctree is not None:
        try:
            from docutils import nodes

            for para in doctree.findall(nodes.paragraph):
                txt = re.sub(r"\s+", " ", para.astext()).strip()
                if len(txt) >= 35:
                    return _clip_description(txt)
        except Exception:
            pass
    return _SITE_DESCRIPTION


def _canonical_url(pagename: str) -> str:
    base = html_baseurl.rstrip("/")
    if not pagename or pagename == "index":
        return f"{base}/"
    return f"{base}/{pagename}.html"


def _build_jsonld(pagename: str, title: str, description: str, url: str) -> str:
    software = {
        "@type": "SoftwareSourceCode",
        "@id": "https://anneal.rgoswami.me/#software",
        "name": "anneal",
        "description": _SITE_DESCRIPTION,
        "url": "https://anneal.rgoswami.me/",
        "codeRepository": "https://github.com/HaoZeke/anneal",
        "license": "https://spdx.org/licenses/MIT",
        "version": release,
        "identifier": "https://doi.org/10.5281/zenodo.10672746",
        "programmingLanguage": ["Rust", "Python", "C"],
        "author": [
            _ROHIT_PERSON,
            {"@type": "Person", "name": "Ruhila Goswami"},
            {"@type": "Person", "name": "Amrita Goswami"},
            {
                "@type": "Person",
                "name": "Moritz Sallermann",
                "identifier": "https://orcid.org/0000-0002-2355-9355",
            },
            {"@type": "Person", "name": "Sonaly Goswami"},
            {"@type": "Person", "name": "Debabrata Goswami"},
        ],
        "sameAs": [
            "https://github.com/HaoZeke/anneal",
            "https://crates.io/crates/anneal-core",
            "https://pypi.org/project/anneal/",
            "https://doi.org/10.5281/zenodo.10672746",
        ],
    }
    webpage = {
        "@type": "WebPage",
        "@id": f"{url}#webpage",
        "name": title,
        "description": description,
        "url": url,
        "inLanguage": "en",
        "isPartOf": {
            "@type": "WebSite",
            "@id": "https://anneal.rgoswami.me/#website",
            "name": "anneal documentation",
            "url": "https://anneal.rgoswami.me/",
        },
        "about": {"@id": "https://anneal.rgoswami.me/#software"},
    }
    graph = [software, webpage]
    if pagename == "index":
        graph.append(
            {
                "@type": "ScholarlyArticle",
                "headline": "Unified Software Design Patterns for Simulated Annealing",
                "author": _ROHIT_PERSON,
                "datePublished": "2023",
                "identifier": "https://arxiv.org/abs/2302.02811",
                "url": "https://arxiv.org/abs/2302.02811",
                "about": {"@id": "https://anneal.rgoswami.me/#software"},
            }
        )
    else:
        crumbs = [
            {
                "@type": "ListItem",
                "position": 1,
                "name": "anneal",
                "item": "https://anneal.rgoswami.me/",
            }
        ]
        parts = pagename.split("/")
        for idx, part in enumerate(parts, start=2):
            crumb_name = title if idx == len(parts) + 1 else part.replace("-", " ").replace("_", " ").title()
            crumb_item = url if idx == len(parts) + 1 else f"https://anneal.rgoswami.me/{'/'.join(parts[: idx - 1])}/"
            crumbs.append(
                {
                    "@type": "ListItem",
                    "position": idx,
                    "name": crumb_name,
                    "item": crumb_item,
                }
            )
        graph.append({"@type": "BreadcrumbList", "itemListElement": crumbs})
    return json.dumps({"@context": "https://schema.org", "@graph": graph}, ensure_ascii=True, separators=(",", ":")).replace("<", "\\u003c")


def _inject_seo_context(app, pagename, templatename, context, doctree):
    raw_title = re.sub(r"<[^>]+>", "", str(context.get("title") or project)).strip()
    seo_title = (
        f"{raw_title} -- anneal"
        if raw_title and raw_title.lower() != "anneal"
        else "anneal -- Global Optimization and Simulated Annealing in Rust"
    )
    description = _extract_description(context, doctree)
    url = _canonical_url(pagename)

    if context.get("meta") is None:
        context["meta"] = {}
    if isinstance(context["meta"], dict):
        context["meta"]["description"] = description

    context["pageurl"] = url
    context["seo_title"] = seo_title
    context["seo_description"] = description
    context["seo_url"] = url
    context["seo_image"] = _OG_IMAGE_URL
    context["seo_image_alt"] = _OG_IMAGE_ALT
    context["seo_jsonld"] = _build_jsonld(pagename, raw_title or project, description, url)

    metatags = str(context.get("metatags") or "")
    if 'name="description"' not in metatags:
        metatags += f'\n<meta name="description" content="{html.escape(description, quote=True)}" />'
    context["metatags"] = metatags


def _link_org_chapter(app, pagename, templatename, context, doctree):
    """Point the edit link at the chapter, omitting generated reference pages."""
    from pathlib import Path

    chapter = Path(app.srcdir).parent / "orgmode" / f"{pagename}.org"
    if context.get("page_source_suffix"):
        context["page_source_suffix"] = ".org" if chapter.is_file() else None


def setup(app):
    app.connect("html-page-context", _link_org_chapter)
    app.connect("html-page-context", _inject_seo_context)

