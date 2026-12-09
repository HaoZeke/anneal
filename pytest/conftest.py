# Copyright (c) anneal developers
"""Collection rules for checkouts without the manuscript tree.

The manuscript, its tables, the audit of both and the scripts that write
them live outside this repository. A checkout reaches that tree through
``ANNEAL_JCTC_DIR`` or through ``paper/jctc``, a link the checkout owner
makes. Without either, a test whose body names the manuscript tree or the
audit module is reported as skipped.
"""

from __future__ import annotations

import inspect
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
# Manuscript scripts find this checkout through ANNEAL_REPO_ROOT, whichever
# test file loads them first.
os.environ.setdefault("ANNEAL_REPO_ROOT", str(ROOT))
TOKENS = ("paper/jctc", "audit_mod", "RGPOT_REVISION")


def manuscript_tree() -> Path | None:
    """The manuscript tree this checkout can read, or None."""
    env = os.environ.get("ANNEAL_JCTC_DIR")
    tree = Path(env) if env else ROOT / "paper" / "jctc"
    return tree.resolve() if (tree / "manuscript.tex").is_file() else None


def pytest_collection_modifyitems(config, items):
    if manuscript_tree() is not None:
        return
    skip = pytest.mark.skip(reason="no manuscript tree: set ANNEAL_JCTC_DIR or link paper/jctc")
    for item in items:
        function = getattr(item, "function", None)
        if function is None:
            continue
        try:
            source = inspect.getsource(function)
        except (OSError, TypeError):
            continue
        if any(token in source for token in TOKENS):
            item.add_marker(skip)
