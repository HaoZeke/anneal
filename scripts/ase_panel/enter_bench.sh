#!/usr/bin/env bash
# Copyright (c) anneal developers
# ASE basin hopping and minima hopping against Config::for_cluster,
# and the headline Config::recommended arm.
#   enter_bench.sh --system lj38 --arm recommended --seed 2000
# No --arm rewrites that system's summary from the committed rows.
# An existing seed is left untouched. An ASE seed stops at three times
# the slowest for_cluster wall. A recommended seed stops at the cap
# already stored on those ASE rows.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
WORK=/work/ase-panel
SYSTEM=""
ARM=""
SEED=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --system) SYSTEM=$2; shift 2 ;;
    --arm) ARM=$2; shift 2 ;;
    --seed) SEED=$2; shift 2 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done

case "$SYSTEM" in
  lj38|lj55|lj98|lj104|lj150|au55) ;;
  *) echo "unknown system $SYSTEM" >&2; exit 2 ;;
esac

if [[ -z "$ARM" && -z "$SEED" ]]; then
  exec python3 "$HERE/summarize.py" "$SYSTEM"
fi
case "$ARM" in
  anneal|recommended|ase_bh|ase_mh) ;;
  *) echo "unknown arm $ARM" >&2; exit 2 ;;
esac
case "$SEED" in
  2000|2001|2002|2003|2004|2005|2006|2007|2008|2009|2010|2011) ;;
  *) echo "seed $SEED is outside 2000-2011" >&2; exit 2 ;;
esac

mkdir -p "$WORK/runs" "$WORK/home" "$WORK/numba"
DEFAULT_ROWS=$ROOT/bench/ase-$SYSTEM/rows.csv
if [[ $SYSTEM == au55 ]]; then
  DEFAULT_ROWS=$ROOT/bench/ase-au55/rows-for-cluster.csv
fi
ROWS=${ASE_PANEL_ROWS:-$DEFAULT_ROWS}
: "${ASE_PANEL_REVISION:?set ASE_PANEL_REVISION to the exact revision used to build the binaries}"
REV=$ASE_PANEL_REVISION
if ! python3 "$ROOT/scripts/revision_reach.py" full-sha "$REV"; then
  echo "ASE_PANEL_REVISION must be a full lowercase commit SHA" >&2
  exit 2
fi
if [[ -f $ROWS ]]; then
  EXISTING=$(python3 - "$ROWS" "$SYSTEM" "$ARM" "$SEED" << 'PY'
import csv
import sys

path, system, arm, seed = sys.argv[1:]
with open(path, newline="") as handle:
    matches = [
        row for row in csv.DictReader(handle)
        if (row["system"], row["arm"], row["seed"]) == (system, arm, seed)
    ]
if len(matches) > 1:
    raise SystemExit(f"duplicate stored rows for {system} {arm} {seed}")
print(matches[0]["code_revision"] if matches else "")
PY
)
  if [[ -n $EXISTING ]]; then
    if [[ $EXISTING != "$REV" ]]; then
      echo "stored $SYSTEM $ARM seed $SEED is revision $EXISTING, requested $REV; use a new campaign table" >&2
      exit 2
    fi
    echo "keep existing $SYSTEM $ARM seed $SEED at revision $REV"
    exit 0
  fi
fi

PYTHONPATH="$ROOT/scripts${PYTHONPATH:+:$PYTHONPATH}" python3 - "$ROWS" << 'PY'
import sys
from pathlib import Path

from machine_provenance import require_csv_schema

require_csv_schema(
    Path(sys.argv[1]),
    "system,arm,seed,budget,hit,evals_to_hit,charged,best,wall_s,inside_s,"
    "outside_s,code_revision,host,stop,cap_s,machine_id,cpu_model".split(","),
)
PY

CAP=""
if [[ $ARM == recommended ]]; then
  CAP=$(python3 - "$ROWS" << 'PY'
import csv
import sys
from pathlib import Path

rows = list(csv.DictReader(Path(sys.argv[1]).open()))
caps = sorted({row["cap_s"] for row in rows if row["arm"] in ("ase_bh", "ase_mh") and row["cap_s"]})
if len(caps) != 1:
    raise SystemExit(f"the stored ASE wall cap is not unique: {caps}")
print(caps[0])
PY
)
elif [[ $ARM != anneal ]]; then
  CAP=$(python3 - "$ROWS" "$SYSTEM" << 'PY'
import csv
import sys
from pathlib import Path

path, system = Path(sys.argv[1]), sys.argv[2]
rows = list(csv.DictReader(path.open())) if path.exists() else []
anneal = [row for row in rows if row["arm"] == "anneal" and row["system"] == system and row["host"] == "bench"]
seeds = tuple(sorted(int(row["seed"]) for row in anneal))
if seeds != tuple(range(2000, 2012)):
    raise SystemExit(f"wall cap needs anneal seeds 2000-2011, found {seeds}")
print(f"{3.0 * max(float(row['wall_s']) for row in anneal):.6f}")
PY
)
fi

PANEL=${ASE_PANEL:-/work/target-panel/release/examples/ase_panel}
ASG=${ASG_EVAL:-/work/target-panel/release/examples/asg_eval}
PY=${PYTHON:-python3}
sudo -n unshare --uts sh -c "hostname bench; \
  export HOME=$WORK/home NUMBA_CACHE_DIR=$WORK/numba; \
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 NUMBA_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1; \
  export OMP_PROC_BIND=TRUE OMP_PLACES=cores PYTHONUNBUFFERED=1; \
  export ASE_PANEL_WORK=$WORK/runs ASE_PANEL=$PANEL ASG_EVAL=$ASG ASE_PANEL_WALL_CAP=$CAP ASE_PANEL_REVISION=$REV; \
  exec taskset -c 0 $PY $HERE/run_one.py $SYSTEM $ARM $SEED" \
  > "$WORK/runs/${SYSTEM}-${ARM}-${SEED}.stdout" 2> "$WORK/runs/${SYSTEM}-${ARM}-${SEED}.stderr"

python3 - "$SYSTEM" "$ARM" "$SEED" "$WORK/runs/${SYSTEM}-${ARM}-${SEED}.stdout" "$ROWS" << 'PY'
import csv
import sys
from pathlib import Path

system, arm, seed, stdout_path, rows_path = sys.argv[1:]
lines = Path(stdout_path).read_text().splitlines()
row = next(line for line in lines if line.startswith(system + ","))
fields = next(csv.reader([row]))
if fields[0] != system or fields[1] != arm or fields[2] != seed or fields[12] != "bench":
    raise SystemExit("row does not match the requested seed")
if len(fields) != 17:
    raise SystemExit("row is missing provenance fields")
path = Path(rows_path)
header = "system,arm,seed,budget,hit,evals_to_hit,charged,best,wall_s,inside_s,outside_s,code_revision,host,stop,cap_s,machine_id,cpu_model"
text = path.read_text() if path.exists() else ""
if f",{arm},{seed}," in text:
    print(f"keep existing {system} {arm} seed {seed}")
    raise SystemExit(0)
path.parent.mkdir(parents=True, exist_ok=True)
if not path.exists() or path.stat().st_size == 0:
    path.write_text(header + "\n" + row + "\n")
else:
    if text.splitlines()[0] != header:
        raise SystemExit(f"{path} has a legacy schema; use a new campaign table")
    with path.open("a") as handle:
        handle.write(row + "\n")
PY
