# Copyright (c) anneal developers
"""Keep undefined Markdown bracket spans as text.

``sphinxcontrib_rust.setup`` replaces markdown-it's inline ``link`` rule
with one that links every undefined ``[span]``. MyST then writes a
same-page fragment for a target that the page does not contain.
Restoring the stock rule leaves those spans as text, so a later
changelog entry cannot become a broken fragment link. Real Markdown
links and defined reference links still use the stock rule.
"""

from __future__ import annotations


def restore_stock_link_rule() -> None:
    """Put markdown-it's own link rule back in front of the parser."""
    import markdown_it.parser_inline as parser_inline
    from markdown_it.rules_inline.link import link as stock_link

    for index, (name, _rule) in enumerate(parser_inline._rules):
        if name == "link":
            parser_inline._rules[index] = ("link", stock_link)
            return
    raise RuntimeError("markdown-it inline rules have no link entry")


def setup(app):
    restore_stock_link_rule()
    app.connect("config-inited", lambda _app, _config: restore_stock_link_rule())
    return {"version": "0.1", "parallel_read_safe": True, "parallel_write_safe": True}
