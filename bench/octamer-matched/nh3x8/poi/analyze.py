#!/usr/bin/env python3
"""Print the NH3 polish-on-improve rows."""

import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    rows = load(HERE / "results.csv")
    calls = np.asarray([int(row["calls_to_hit"]) for row in rows], dtype=float)
    hits = sum(int(row["hit"]) for row in rows)
    print(f"hits {hits}/{len(rows)}")
    print(f"calls_to_hit_median {float(np.median(calls)):.1f}")
    for row in rows:
        print(
            "seed {seed} hit {hit} calls_to_hit {calls_to_hit} "
            "charged {charged} polish_calls {polish_calls} triggers {triggers}".format(**row)
        )
        if row["hit"] == "1" and row["calls_to_hit"] != row["first_hit_objective"]:
            print(
                f"  ledger {row['calls_to_hit']} objective {row['first_hit_objective']}"
            )


if __name__ == "__main__":
    main()
