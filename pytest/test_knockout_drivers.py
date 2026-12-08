# Copyright (c) anneal developers
"""The head-to-head drivers refuse a knockout name they do not know."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

_OFFLINE_CARGO_MARKERS = (
    "failed to get",
    "could not connect",
    "failed to fetch",
    "could not resolve host",
    "unable to access",
    "network is unreachable",
)


def test_drivers_refuse_an_unknown_knockout(tmp_path: Path):
    if shutil.which("cargo") is None:
        pytest.skip("cargo is not installed on this test host")
    if not (ROOT / "Cargo.toml").is_file():
        pytest.skip("Cargo.toml is absent in this test checkout")
    build = subprocess.run(
        [
            "cargo",
            "build",
            "--features",
            "rgpot-ex",
            "--example",
            "h2h_gmin_proof",
            "--example",
            "h2h_morse",
            "--example",
            "h2h_metal",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    if build.returncode != 0:
        err_lower = build.stderr.lower()
        if not os.environ.get("CI") and any(m in err_lower for m in _OFFLINE_CARGO_MARKERS):
            pytest.skip("cargo cannot fetch rgpot-ex dependencies on an offline test host")
        pytest.fail(f"cargo build --features rgpot-ex failed ({build.returncode}):\n{build.stderr}")
    meta = json.loads(
        subprocess.check_output(["cargo", "metadata", "--format-version", "1", "--no-deps"], cwd=ROOT, text=True)
    )
    examples_dir = Path(meta["target_directory"]) / "debug" / "examples"
    for binary, args in (
        (examples_dir / "h2h_gmin_proof", ["run", "lj38", "2000"]),
        (examples_dir / "h2h_morse", ["run", "m38r6", "2000"]),
        (examples_dir / "h2h_metal", ["coords", "zn38", "2000", str(tmp_path / "coords.txt")]),
    ):
        env = {key: value for key, value in os.environ.items() if not key.startswith("H2H_")}
        env["H2H_KNOCKOUT"] = "templates"
        proc = subprocess.run([str(binary), *args], cwd=ROOT, env=env, capture_output=True, text=True)
        assert proc.returncode != 0, binary.name
        assert "unknown knockout `templates`" in proc.stderr, (binary.name, proc.stderr)
