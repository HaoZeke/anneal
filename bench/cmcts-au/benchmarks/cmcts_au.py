# Copyright (c) anneal developers
"""Airspeed Velocity timing of one Sutton–Chen c-MCTS seed.

The stored table is the Snakemake output and is not rewritten here.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "bench"))
from h2h import smoke  # noqa: E402

# The caps copy scripts/cmcts_au/run_campaign.py PAPER_BUDGETS.
PAPER_BUDGETS = {
    "au35": 30637500,
    "au38": 30225000,
    "au55": 30237500,
}

ENTER = ROOT / "scripts" / "cmcts_au" / "enter.sh"


class SuttonChenCmcts:
    params = (["au35", "au38", "au55"], ["recommended", "for_cluster", "cmcts"])
    param_names = ["system", "arm"]
    timeout = 86400

    def setup(self, system, arm):
        if system not in PAPER_BUDGETS:
            raise RuntimeError(f"no system {system}")
        if arm not in ("recommended", "for_cluster", "cmcts"):
            raise RuntimeError(f"unknown arm {arm}")
        if not ENTER.is_file():
            raise RuntimeError(f"missing {ENTER}")

    def time_seed(self, system, arm):
        subprocess.run(
            ["bash", str(ENTER), "--only", system, "2000", arm],
            check=True,
        )


class Smoke:
    """One recommended seed at a small budget. Not a paper row."""

    timeout = 1800

    def time_smoke(self):
        smoke("cmcts_au", ["search", "recommended", "35", "2000"])
