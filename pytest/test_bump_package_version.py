# Copyright (c) anneal developers
"""The version script restamps every copy before it asks cargo for the lock file.

``crates/anneal-python/Cargo.toml`` requires ``anneal-core`` by a generated
version. While that copy names the last minor version, cargo finds no
candidate for it and the script stops half way.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_the_copies_are_restamped_before_the_lock_file(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import bump_package_version as bump

    for name in ("Cargo.toml", "codemeta.json"):
        shutil.copy(ROOT / name, tmp_path / name)
    commands = []
    monkeypatch.setattr(bump, "ROOT", tmp_path)
    monkeypatch.setattr(
        bump.subprocess, "run", lambda command, **_: commands.append(command)
    )
    monkeypatch.setattr(sys, "argv", ["bump_package_version.py", "9.9.9"])

    assert bump.main() == 0

    restamp = [
        k for k, c in enumerate(commands) if "-r" in c and "@scripts/cogfiles" in c
    ]
    lock = [k for k, c in enumerate(commands) if c[:2] == ["cargo", "update"]]
    assert len(restamp) == len(lock) == 1
    assert restamp < lock
    assert 'version = "9.9.9"' in (tmp_path / "Cargo.toml").read_text(encoding="utf-8")
    assert '"version": "9.9.9"' in (tmp_path / "codemeta.json").read_text(
        encoding="utf-8"
    )
