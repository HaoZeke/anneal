#!/bin/bash
# Copyright (c) anneal developers
# Depth-posterior ablation from /work, hostname bench.
# The release binary is built with --remap-path-prefix. The search itself
# runs inside one UTS namespace, one seed at a time. --held-out appends the
# posterior and uniform rows of seeds 7000-7005 to
# results/size-tiered-selection.csv and their provenance to its sidecar.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
anneal_rust=$(bash "$ROOT/scripts/rust-version.sh") || exit 1
WORK=/work/depth-posterior-ablation
BIN="$WORK/depth_ablation"
INNER="$WORK/campaign.py"
RESULTS="$ROOT/bench/depth-posterior-ablation/results.csv"
LOGS="$WORK/logs"

build_binary() {
  local cargo_home="${CARGO_HOME:-$HOME/.cargo}"
  sudo -n mkdir -p /work/target /work/rustc-tmp "$WORK" "$LOGS"
  sudo -n chown -R ubuntu:ubuntu /work
  (
    cd "$ROOT"
    CARGO_TARGET_DIR=/work/target \
      TMPDIR=/work/rustc-tmp \
      RUSTFLAGS="--remap-path-prefix=${ROOT}=/src --remap-path-prefix=${HOME}=/user --remap-path-prefix=${cargo_home}=/cargo" \
      cargo +"$anneal_rust" build --release --locked --example depth_ablation -j 4
  )
  cp -a /work/target/release/examples/depth_ablation "$BIN"
  cp -a "$HERE/campaign.py" "$WORK/campaign.py"
  python3 "$ROOT/scripts/stage_python.py" "$WORK" --from "$HERE" --from "$ROOT/scripts"
  chmod +x "$BIN" "$INNER"
}

if [[ "${1:-}" == "--build" ]]; then
  build_binary
  exit 0
fi

if [[ "$(python3 "$ROOT/scripts/machine_provenance.py" host-label)" != "bench" ]]; then
  build_binary
  if ! grep -Eq '(^|[[:space:]])bench([[:space:]]|$)' /etc/hosts; then
    echo '127.0.0.1 bench' | sudo -n tee -a /etc/hosts >/dev/null
  fi
  exec sudo -n unshare --uts sh -c \
    'hostname bench; exec sudo -u ubuntu env HOME=/work/depth-posterior-ablation/home TMPDIR=/work/depth-posterior-ablation/tmp OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 OMP_PROC_BIND=TRUE OMP_PLACES=cores RAYON_NUM_THREADS=1 "$@"' \
    _ bash "$HERE/enter_bench.sh" "$@"
fi

mkdir -p "$WORK/home" "$WORK/tmp" "$LOGS"
cd "$WORK"
if [[ "${1:-}" == "--held-out" ]]; then
  REVISION=$(git -C "$ROOT" rev-parse HEAD)
  exec python3 -u "$INNER" \
    --binary "$BIN" \
    --log-dir "$LOGS/held-out" \
    --results "$ROOT/results/size-tiered-selection.csv" \
    --provenance "$ROOT/results/size-tiered-selection-provenance.csv" \
    --code-revision "$REVISION" \
    "$@"
fi
exec python3 -u "$INNER" \
  --binary "$BIN" \
  --log-dir "$LOGS" \
  --results "$RESULTS" \
  "$@"
