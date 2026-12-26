#!/usr/bin/env bash
# Copyright (c) anneal developers
# One serial GMIN for the whole panel: the 2026-11-19 snapshot of the
# public tarball, pinned by SVNREV and sha256, the evaluator cap with the
# Lennard-Jones timer, and the timers inside Morse and binary Gupta.
# ALIGN, MPI and OpenMP stay off.
#
#   build_gmin.sh [--tarball PATH]
#
# PATH or GMIN_TARBALL is a local copy of that snapshot. Its sha256 is
# checked before the file is extracted or built. With neither set, the
# pinned dataset object is fetched. The rolling public URL is only a
# fallback, and either download is refused unless the sha256 matches.
# The build fixes SOURCE_DATE_EPOCH and maps the source and build
# prefixes, so two builds of the snapshot write the same binary.
set -euo pipefail

if ! command -v sha256sum >/dev/null 2>&1; then
  sha256sum() {
    if command -v shasum >/dev/null 2>&1; then
      shasum -a 256 "$@"
    else
      python3 -c 'import hashlib, pathlib, sys
for p in sys.argv[1:]:
    print(f"{hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()}  {p}")' "$@"
    fi
  }
fi
if ! command -v nproc >/dev/null 2>&1; then
  nproc() {
    sysctl -n hw.ncpu 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 1
  }
fi

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
PIN=$ROOT/scripts/gmin_pin.py
eval "$(python3 "$PIN" shell)"
WORK=${GMIN_PANEL_WORK:-/work/gmin-panel}
SRC=$WORK/gmin-src
TARBALL=$WORK/svn.tar.bz2
URL=$GMIN_PIN_URL
HF_REVISION=2d639566b6e9a7243bfd485aa3cb9a904c915451
HF_URL=https://huggingface.co/datasets/HaoZeke/anneal-paper-data/resolve/${HF_REVISION}/gmin/svn-20261119.tar.bz2
# Newest member mtime in the pinned archive.
SOURCE_DATE_EPOCH=1795057278
SNAPSHOT=$GMIN_PIN_SNAPSHOT
REV=$GMIN_PIN_REVISION
TARBALL_SHA256=$GMIN_PIN_TARBALL_SHA256
CAP_SOURCE=$ROOT/bench/lj104-lattice/v2/h2h_cap.f90
PATCHES=(
  "$ROOT/bench/lj104-lattice/v2/h2h-gmin.patch"
  "$ROOT/scripts/morse_h2h/morse-timer.patch"
  "$ROOT/bench/metal-cluster-h2h/gmin-bgupta.patch"
)
CMAKE_FLAGS=(
  -DWITH_ALIGN=OFF
  -DWITH_MPI=OFF
  -DWITH_OPENMP=OFF
  -DWITH_SPARSE=OFF
  -DWITH_PYTHON=OFF
  -DWITH_MYBLAS=OFF
  -DWITH_MYLAPACK=OFF
)
BUILD_KEY_FILE=$WORK/gmin-build-key

LOCAL=${GMIN_TARBALL:-}
while [[ $# -gt 0 ]]; do
  case $1 in
    --tarball)
      if [[ $# -lt 2 ]]; then
        echo "missing path after --tarball" >&2
        exit 2
      fi
      LOCAL=$2
      shift 2
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

tarball_sha256() {
  sha256sum "$1" | awk '{print $1}'
}

refuse_sha_mismatch() {
  local path=$1
  python3 "$PIN" verify-tarball "$path" >/dev/null
}

sha_matches() {
  [[ -s $1 ]] && python3 "$PIN" verify-tarball "$1" >/dev/null 2>&1
}

tmp=
cleanup_partial() {
  if [[ -n $tmp ]]; then
    rm -f "$tmp"
  fi
}
trap cleanup_partial EXIT

# A caller-supplied file is checked before any cache, download, or extract.
if [[ -n $LOCAL ]]; then
  if [[ ! -s $LOCAL ]]; then
    echo "tarball ${LOCAL} is missing" >&2
    exit 1
  fi
  refuse_sha_mismatch "$LOCAL"
fi

mkdir -p "$WORK/bin" "$SRC"
if [[ -n $LOCAL ]]; then
  if ! test "$LOCAL" -ef "$TARBALL"; then
    cp -a "$LOCAL" "$TARBALL"
  fi
  refuse_sha_mismatch "$TARBALL"
elif sha_matches "$TARBALL"; then
  :
elif sha_matches /work/svn.tar.bz2; then
  cp -a /work/svn.tar.bz2 "$TARBALL"
  refuse_sha_mismatch "$TARBALL"
else
  tmp=$(mktemp "$WORK/svn.tar.bz2.partial.XXXXXX")
  if ! curl -fL --retry 3 -o "$tmp" "$HF_URL"; then
    rm -f "$tmp"
    tmp=$(mktemp "$WORK/svn.tar.bz2.partial.XXXXXX")
    echo "pinned dataset download failed; trying rolling Wales URL" >&2
    curl -fL --retry 3 -o "$tmp" "$URL"
  fi
  if ! sha_matches "$tmp"; then
    got=$(tarball_sha256 "$tmp")
    rm -f "$tmp"
    tmp=
    echo "tarball sha256 mismatch: got ${got}, expected ${TARBALL_SHA256}" >&2
    exit 1
  fi
  mv "$tmp" "$TARBALL"
  tmp=
fi

FC_BIN=${FC:-gfortran}
CC_BIN=${CC:-gcc}
CXX_BIN=${CXX:-g++}
FFLAGS_VAL=${FFLAGS:-}
FCFLAGS_VAL=${FCFLAGS:-}
CFLAGS_VAL=${CFLAGS:-}
CXXFLAGS_VAL=${CXXFLAGS:-}
CPPFLAGS_VAL=${CPPFLAGS:-}
LDFLAGS_VAL=${LDFLAGS:-}
GFORTRAN_VER=$("$FC_BIN" -dumpfullversion)
KEY_ARGS=(
  --revision "$REV"
  --tarball "$TARBALL"
  --input "$CAP_SOURCE"
)
for patch in "${PATCHES[@]}"; do
  KEY_ARGS+=(--input "$patch")
done
KEY_ARGS+=(
  "--option=FC=$FC_BIN"
  "--option=CC=$CC_BIN"
  "--option=CXX=$CXX_BIN"
  "--option=gfortran=$GFORTRAN_VER"
  "--option=SOURCE_DATE_EPOCH=$SOURCE_DATE_EPOCH"
  "--option=prefix-map=1"
  "--option=FFLAGS=$FFLAGS_VAL"
  "--option=FCFLAGS=$FCFLAGS_VAL"
  "--option=CFLAGS=$CFLAGS_VAL"
  "--option=CXXFLAGS=$CXXFLAGS_VAL"
  "--option=CPPFLAGS=$CPPFLAGS_VAL"
  "--option=LDFLAGS=$LDFLAGS_VAL"
)
for flag in "${CMAKE_FLAGS[@]}"; do
  KEY_ARGS+=("--option=$flag")
done
BUILD_KEY=$(python3 "$PIN" build-key "${KEY_ARGS[@]}")
OLD_BUILD_KEY=$(
  python3 "$PIN" read-build-key \
    --metadata "$WORK/gmin-source.txt" \
    --key-file "$BUILD_KEY_FILE"
)

extract_tree() {
  mkdir -p "$SRC"
  tar -xjf "$TARBALL" -C "$SRC" \
    ./wales/GMIN \
    ./wales/CMakeModules \
    ./wales/INTERFACES \
    ./wales/SCRIPTS/all \
    ./wales/HiRE
}

need_rebuild=0
if [[ $OLD_BUILD_KEY != "$BUILD_KEY" || ! -x $WORK/bin/GMIN || ! -f $SRC/wales/GMIN/source/SVNREV ]]; then
  need_rebuild=1
fi
got=$(python3 "$PIN" read-svnrev "$SRC/wales/GMIN/source/SVNREV" 2>/dev/null || true)
if [[ $got != "$REV" ]]; then
  need_rebuild=1
fi

if (( need_rebuild )); then
  rm -rf "$SRC"
  rm -f "$WORK/bin/GMIN" "$BUILD_KEY_FILE"
  extract_tree
  got=$(python3 "$PIN" read-svnrev "$SRC/wales/GMIN/source/SVNREV")
  for patch in "${PATCHES[@]}"; do
    patch -p1 --forward --batch -d "$SRC/wales/GMIN" < "$patch"
  done
  cp "$CAP_SOURCE" "$SRC/wales/GMIN/source/h2h_cap.f90"
  build=$SRC/wales/GMIN/build/gfortran
  stamp_bin=$WORK/reproducible-tools
  mkdir -p "$stamp_bin"
  real_date=$(command -v date || true)
  real_uname=$(command -v uname || true)
  real_fc=$(command -v "$FC_BIN")
  python3 -c 'import sys; open(sys.argv[1], "w").write(sys.stdin.read())' "$stamp_bin/date" <<'EOF'
#!/usr/bin/env bash
if [[ $# -eq 0 ]]; then
  if "$GMIN_REAL_DATE" -u -d "@${SOURCE_DATE_EPOCH}" 2>/dev/null; then
    exit 0
  fi
  exec "$GMIN_REAL_DATE" -u -r "${SOURCE_DATE_EPOCH}"
fi
exec "$GMIN_REAL_DATE" "$@"
EOF
  python3 -c 'import sys; open(sys.argv[1], "w").write(sys.stdin.read())' "$stamp_bin/uname" <<'EOF'
#!/usr/bin/env bash
case ${1:-} in
  -o) echo reproducible-os ;;
  -m) echo reproducible-arch ;;
  *) exec "$GMIN_REAL_UNAME" "$@" ;;
esac
EOF
  python3 -c 'import sys; open(sys.argv[1], "w").write(sys.stdin.read())' "$stamp_bin/gfortran" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
relpath() {
  realpath --relative-to="$PWD" "$1" 2>/dev/null || printf '%s' "$1"
}
args=()
for arg in "$@"; do
  case $arg in
    "$GMIN_REPRO_SRC"/*)
      arg=$(relpath "$arg")
      ;;
    -I"$GMIN_REPRO_SRC"/*)
      arg=-I$(relpath "${arg#-I}")
      ;;
    -D_SVN_ROOT_=*)
      relative_src=$(relpath "$GMIN_REPRO_SRC")
      arg=${arg/"$GMIN_REPRO_SRC"/$relative_src}
      ;;
  esac
  args+=("$arg")
done
exec "$GMIN_REAL_FC" "${args[@]}"
EOF
  chmod +x "$stamp_bin/date" "$stamp_bin/uname" "$stamp_bin/gfortran"
  [[ -n $real_date ]] || rm -f "$stamp_bin/date"
  [[ -n $real_uname ]] || rm -f "$stamp_bin/uname"
  prefix_maps="-ffile-prefix-map=$SRC=/usr/src/gmin -fdebug-prefix-map=$SRC=/usr/src/gmin"
  prefix_maps+=" -ffile-prefix-map=$WORK=/build/gmin -fdebug-prefix-map=$WORK=/build/gmin"
  mkdir -p "$build"
  (
    cd "$build"
    export SOURCE_DATE_EPOCH
    export USER=builder
    export HOSTNAME=reproducible
    export PATH="$stamp_bin:$PATH"
    export GMIN_REPRO_SRC=$SRC
    export GMIN_REAL_DATE=$real_date GMIN_REAL_UNAME=$real_uname GMIN_REAL_FC=$real_fc
    FC="$stamp_bin/gfortran" CC=$CC_BIN CXX=$CXX_BIN \
      FFLAGS="$FFLAGS_VAL $prefix_maps" FCFLAGS="$FCFLAGS_VAL $prefix_maps" \
      CFLAGS="$CFLAGS_VAL $prefix_maps" CXXFLAGS="$CXXFLAGS_VAL $prefix_maps" \
      CPPFLAGS=$CPPFLAGS_VAL LDFLAGS=$LDFLAGS_VAL \
      cmake ../../source "${CMAKE_FLAGS[@]}" \
      -DCMAKE_C_FLAGS="$CFLAGS_VAL $prefix_maps" \
      -DCMAKE_CXX_FLAGS="$CXXFLAGS_VAL $prefix_maps" \
      -DCMAKE_Fortran_FLAGS="$FCFLAGS_VAL $FFLAGS_VAL $prefix_maps"
    make -j"$(nproc)" GMIN
  )
  cp -a "$build/GMIN" "$WORK/bin/GMIN"
  chmod +x "$WORK/bin/GMIN"
  printf '%s\n' "$BUILD_KEY" > "$BUILD_KEY_FILE"
fi

{
  echo "snapshot=$SNAPSHOT"
  echo "url=$HF_URL"
  echo "fallback_url=$URL"
  echo "source_date_epoch=$SOURCE_DATE_EPOCH"
  echo "revision=$REV"
  echo "svnrev=$got"
  echo "tarball_sha256=$(python3 "$PIN" verify-tarball "$TARBALL")"
  echo "build_key=$BUILD_KEY"
  echo "cap=${CAP_SOURCE#"$ROOT"/} $(sha256sum "$CAP_SOURCE" | awk '{print $1}')"
  for patch in "${PATCHES[@]}"; do
    echo "patch=${patch#"$ROOT"/} $(sha256sum "$patch" | awk '{print $1}')"
  done
  echo "cmake=${CMAKE_FLAGS[*]}"
  echo "gfortran=$GFORTRAN_VER"
  echo "fflags=$FFLAGS_VAL"
  echo "cflags=$CFLAGS_VAL"
  echo "cxxflags=$CXXFLAGS_VAL"
  echo "ldflags=$LDFLAGS_VAL"
  echo "linked=$(ldd "$WORK/bin/GMIN" 2>/dev/null | awk '/blas|lapack/ {print $3}' | while IFS= read -r lib; do [[ -n $lib ]] && readlink -f "$lib"; done | paste -sd' ' - || true)"
  echo "binary_sha256=$(sha256sum "$WORK/bin/GMIN" | awk '{print $1}')"
} > "$WORK/gmin-source.txt"
echo "gmin snapshot=$SNAPSHOT revision=$REV build_key=$BUILD_KEY binary=$WORK/bin/GMIN"
