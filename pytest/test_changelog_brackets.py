# Copyright (c) anneal developers
"""The docs build puts the stock Markdown link rule back."""

from __future__ import annotations

import ast
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs" / "ext"))

import markdown_links  # noqa: E402

_MODULE_NAMES = (
    "markdown_it",
    "markdown_it.parser_inline",
    "markdown_it.rules_inline",
    "markdown_it.rules_inline.link",
)


class _App:
    def __init__(self) -> None:
        self.events: dict[str, list] = {}

    def connect(self, event, callback):
        self.events.setdefault(event, []).append(callback)


def _install_rules(rules: list[tuple[str, object]]):
    """A stdlib stand-in for markdown-it's private inline rule table."""

    def stock_link(*_args, **_kwargs):
        return False

    parser_inline = types.ModuleType("markdown_it.parser_inline")
    parser_inline._rules = rules
    link_mod = types.ModuleType("markdown_it.rules_inline.link")
    link_mod.link = stock_link
    rules_inline = types.ModuleType("markdown_it.rules_inline")
    rules_inline.link = link_mod
    markdown_it = types.ModuleType("markdown_it")
    markdown_it.parser_inline = parser_inline
    markdown_it.rules_inline = rules_inline
    saved = {name: sys.modules.get(name) for name in _MODULE_NAMES}
    sys.modules["markdown_it"] = markdown_it
    sys.modules["markdown_it.parser_inline"] = parser_inline
    sys.modules["markdown_it.rules_inline"] = rules_inline
    sys.modules["markdown_it.rules_inline.link"] = link_mod
    return stock_link, saved


def _remove_rules(saved: dict[str, object]) -> None:
    for name, module in saved.items():
        if module is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = module


def _extensions() -> list[str]:
    path = ROOT / "docs/source/conf.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == "extensions":
                return [elt.value for elt in node.value.elts]
    raise AssertionError("docs/source/conf.py has no extensions list")


def test_markdown_links_is_loaded_after_sphinxcontrib_rust():
    extensions = _extensions()
    assert extensions.index("markdown_links") > extensions.index("sphinxcontrib_rust")


def test_setup_and_config_inited_restore_the_stock_link_rule():
    bad = object()
    stock, saved = _install_rules([("text", object()), ("link", bad)])
    try:
        app = _App()
        markdown_links.setup(app)
        rules = sys.modules["markdown_it.parser_inline"]._rules
        assert rules[1] == ("link", stock)
        rules[1] = ("link", bad)
        app.events["config-inited"][0](None, None)
        assert rules[1] == ("link", stock)
    finally:
        _remove_rules(saved)


def test_restore_fails_when_the_link_rule_is_absent():
    _stock, saved = _install_rules([("text", object())])
    try:
        with pytest.raises(RuntimeError, match="no link entry"):
            markdown_links.restore_stock_link_rule()
    finally:
        _remove_rules(saved)
