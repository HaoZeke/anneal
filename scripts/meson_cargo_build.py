#!/usr/bin/env python3
# Source of truth: stackhands/.github/tools/native/meson_cargo_build.py
"""Build a Rust C ABI crate via Cargo for Meson and copy the built libraries.

Covers shared and static C ABI builds across native and cross targets:
- toolchain-keyed Cargo target subdirectories when build scripts cache CMake/C outputs
- locked/offline detection (tracked lockfiles, sdists, vendor trees, CARGO_NET_OFFLINE)
- Meson compiler and link-argument forwarding (including cache-wrapper stripping and MSVC cl)
- C++ runtime link flags for features that pull in C++ objects (Linux libstdc++, macOS/NDK libc++)
- separate cdylib/staticlib builds with per-crate-type features and staticlib LTO control
- reproducible archive builds (path remapping, single codegen unit, deterministic ar headers)
- Linux ELF symbol localization (retaining only a crate's exported C ABI prefix)
"""

from __future__ import annotations

import argparse
import filecmp
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

_CACHE_WRAPPERS = {"ccache", "sccache", "distcc"}
# rustc's MSVC linker is link.exe; cl.exe is only the C compiler.
_MSVC_CL = {"cl", "clang-cl"}
_UNIT_SEP = "\x1f"
_AR_MAGIC = b"!<arch>\n"
_AR_HEADER = 60
_AR_END = b"`\n"
_AR_SUPPORTS_D: dict[str, bool] = {}


def split_features(*values: str) -> list[str]:
    """Split comma- or whitespace-separated feature lists while preserving order."""
    seen: dict[str, None] = {}
    for raw in values:
        for part in raw.replace(",", " ").split():
            if part:
                seen[part] = None
    return list(seen)


def cargo_net_offline(environment: Mapping[str, str]) -> bool:
    """Return True when Cargo's offline switch is enabled in the environment."""
    return environment.get("CARGO_NET_OFFLINE", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }


def has_vendored_sources(src_root: Path) -> bool:
    """Return True when the source tree carries vendored crates."""
    if (src_root / "vendor").is_dir():
        return True
    vendor_cfg = src_root / ".cargo" / "config.toml"
    return vendor_cfg.is_file() and "vendored-sources" in vendor_cfg.read_text(
        encoding="utf-8", errors="ignore"
    )


def should_use_locked(
    src_root: Path,
    mode: str,
    environment: Mapping[str, str],
    locked_env: str = "",
) -> bool:
    """Decide whether to pass --locked to cargo.

    Modes:
    - ``always``: always pass ``--locked``.
    - ``never``: never pass ``--locked``.
    - ``auto``: pass ``--locked`` whenever ``Cargo.lock`` exists beside ``Cargo.toml``.
    - ``tracked-or-sdist``: pass ``--locked`` when ``Cargo.lock`` exists and is either
      tracked by git in ``src_root`` or unpacked from a source tarball outside git.
    """
    if locked_env:
        override = environment.get(locked_env)
        if override == "1":
            return True
        if override == "0":
            return False
    if mode == "always":
        return True
    if mode == "never":
        return False
    if not (src_root / "Cargo.lock").is_file():
        return False
    if mode == "auto":
        return True
    if mode != "tracked-or-sdist":
        raise ValueError(f"unsupported locked mode: {mode}")

    git = shutil.which("git")
    if git is None:
        return not (src_root / ".git").exists()

    in_git = subprocess.run(
        [git, "-C", str(src_root), "rev-parse", "--is-inside-work-tree"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        check=False,
    )
    if in_git.returncode != 0 or in_git.stdout.strip() != "true":
        return not (src_root / ".git").exists()

    lock_tracked = subprocess.run(
        [git, "-C", str(src_root), "ls-files", "--error-unmatch", "Cargo.lock"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if lock_tracked.returncode == 0:
        return True
    if (src_root / ".git").exists():
        return False

    manifest_tracked = subprocess.run(
        [git, "-C", str(src_root), "ls-files", "--error-unmatch", "Cargo.toml"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return manifest_tracked.returncode != 0


def toolchain_subdir(environment: Mapping[str, str], var_names: Sequence[str]) -> str:
    """Return a stable 16-hex key hashing the named toolchain environment variables."""
    snapshot = {name: environment.get(name, "") for name in var_names}
    return hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode()).hexdigest()[
        :16
    ]


def artifact_dir(target_dir: str | Path, profile: str, cargo_target: str) -> Path:
    """Return the Cargo output directory for a profile and optional CARGO_BUILD_TARGET."""
    base = Path(target_dir)
    target = cargo_target.strip()
    if not target:
        return base / profile
    subdir = Path(target).stem if target.endswith(".json") else target
    return base / subdir / profile


def default_artifact_aliases(name: str, kind: str) -> tuple[str, ...]:
    """Derive fallback filenames for a shared or static library across platforms."""
    stem = name
    for suffix in (".dll.lib", ".dylib", ".so", ".dll", ".lib", ".a"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    bare = stem[3:] if stem.startswith("lib") else stem
    if kind == "shared":
        return (
            name,
            f"{bare}.dll",
            f"lib{bare}.dll",
            f"lib{bare}.so",
            f"lib{bare}.dylib",
        )
    return (
        name,
        f"{bare}.lib",
        f"lib{bare}.a",
        f"lib{bare}.lib",
        f"{bare}.dll.lib",
    )


def copy_artifact(
    built: Path,
    wanted: str,
    dest: Path,
    aliases: Sequence[str],
    *,
    prepare: Callable[[Path], None] | None = None,
) -> None:
    """Publish a complete Cargo library and preserve unchanged Ninja outputs."""
    candidates: list[Path] = [built / wanted]
    for alias in aliases:
        path = built / alias
        if path not in candidates:
            candidates.append(path)
        dep = built / "deps" / alias
        if dep not in candidates:
            candidates.append(dep)
    for path in candidates:
        if path.is_file():
            dest.parent.mkdir(parents=True, exist_ok=True)
            # Keep the output usable through interrupted copies and archive
            # processing. The staging directory shares the destination filesystem.
            with tempfile.TemporaryDirectory(dir=dest.parent) as work:
                staged = Path(work) / dest.name
                shutil.copy2(path, staged)
                if prepare is not None:
                    prepare(staged)
                if dest.is_file() and filecmp.cmp(staged, dest, shallow=False):
                    return
                # Cargo can restore an old timestamp even when the bytes change.
                staged.touch()
                staged.replace(dest)
            return
    listing = sorted(p.name for p in built.iterdir()) if built.is_dir() else []
    raise FileNotFoundError(
        f"cargo artifact {wanted!r} not in {built} (tried {[str(p) for p in candidates]}); "
        f"directory listing: {listing}"
    )


def _tool_name(part: str) -> str:
    name = Path(part.replace("\\", "/")).name
    if name.lower().endswith(".exe"):
        name = name[:-4]
    return name.lower()


def compiler_without_cache(command: Sequence[str]) -> list[str]:
    """Drop leading ccache/sccache/distcc wrappers that are not linkers."""
    index = 0
    while index < len(command) and _tool_name(command[index]) in _CACHE_WRAPPERS:
        index += 1
    return list(command[index:])


def cargo_linker_key(triple: str) -> str:
    return "CARGO_TARGET_" + triple.upper().replace("-", "_") + "_LINKER"


def read_meson_link_args(path: str) -> list[str]:
    """Convert each newline-separated meson c_link_args entry into a rustc -Clink-arg."""
    if not path:
        return []
    file = Path(path)
    if not file.is_file():
        return []
    return [
        "-Clink-arg=" + part
        for part in file.read_text(encoding="utf-8").split("\n")
        if part
    ]


def link_args_for_static(args: Sequence[str]) -> list[str]:
    """Filter out shared-library-only soname/install_name flags for staticlib builds."""
    shared_only = (
        "-Clink-arg=-Wl,-soname,",
        "-Clink-arg=-Wl,-install_name,",
    )
    return [arg for arg in args if not arg.startswith(shared_only)]


def cargo_cc_env(
    command: Sequence[str], triple: str, host: str, wrapper: Path
) -> dict[str, str]:
    """Map Meson's C compiler argv to Cargo CC/linker environment variables."""
    real = compiler_without_cache(command)
    if not real or (len(real) == 1 and _tool_name(real[0]) == "cc"):
        return {}
    msvc = _tool_name(real[0]) in _MSVC_CL
    if msvc or len(real) == 1:
        program = real[0]
    else:
        quoted = " ".join(shlex.quote(part) for part in real)
        wrapper.parent.mkdir(parents=True, exist_ok=True)
        wrapper.write_text("#!/bin/sh\nexec " + quoted + ' "$@"\n', encoding="utf-8")
        wrapper.chmod(0o755)
        program = str(wrapper)
    assigned: dict[str, str] = {}
    if not msvc:
        assigned[cargo_linker_key(triple)] = program
    if triple == host:
        assigned["CC"] = program
    else:
        assigned[f"CC_{triple}"] = program
    return assigned


def _rustc_host(env: Mapping[str, str]) -> str:
    out = subprocess.check_output(["rustc", "-vV"], text=True, env=dict(env))
    for line in out.splitlines():
        if line.startswith("host: "):
            return line[len("host: ") :]
    raise RuntimeError("rustc did not report its host target")


def _ndk_triple(target: str) -> bool:
    parts = target.split("-")
    return "android" in parts or "androideabi" in parts


def cxx_link_args(
    active_features: Sequence[str],
    triggers: Sequence[str],
    target: str = "",
    platform: str = sys.platform,
) -> list[str]:
    """Return C++ runtime link args when active features match any trigger prefix."""
    if not triggers:
        return []
    matched = any(
        feat == trig or feat.startswith(trig)
        for feat in active_features
        for trig in triggers
    )
    if not matched:
        return []
    if _ndk_triple(target):
        return ["-Clink-arg=-lc++"]
    if platform.startswith("linux"):
        return ["-Clink-arg=-lstdc++"]
    if platform == "darwin":
        return ["-Clink-arg=-lc++"]
    return []


def host_libstdcxx_library_path(
    target: str, libdir: str | None, current: str
) -> str | None:
    """Prepend the host g++ libstdc++ directory for non-Android Linux links."""
    if not libdir or _ndk_triple(target):
        return None
    parts = [part for part in current.split(":") if part]
    if libdir in parts:
        return None
    return ":".join([libdir, *parts])


def _linux_libstdcxx_dir() -> str | None:
    if not sys.platform.startswith("linux"):
        return None
    try:
        out = subprocess.check_output(
            ["g++", "-print-file-name=libstdc++.so"], text=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    path = out.strip()
    if not path or path == "libstdc++.so":
        return None
    parent = Path(path).parent
    return str(parent) if parent.is_dir() else None


def shared_link_args(
    shared_name: str, link_style: str = "auto", install_name: str = ""
) -> list[str]:
    """Return soname/install_name rustc link args for a shared library."""
    if not shared_name or link_style == "none":
        return []
    style = link_style
    if style == "auto":
        if shared_name.endswith(".so"):
            style = "elf"
        elif shared_name.endswith(".dylib"):
            style = "macho"
        else:
            return []
    if style == "elf":
        return [f"-Clink-arg=-Wl,-soname,{shared_name}"]
    if style == "macho":
        ident = (
            install_name if install_name not in ("", "-") else f"@rpath/{shared_name}"
        )
        return [f"-Clink-arg=-Wl,-install_name,{ident}"]
    return []


def rustflags_from_env(environment: Mapping[str, str]) -> list[str]:
    """Split rustflags the way Cargo does (CARGO_ENCODED_RUSTFLAGS wins over RUSTFLAGS)."""
    if "CARGO_ENCODED_RUSTFLAGS" in environment:
        encoded = environment["CARGO_ENCODED_RUSTFLAGS"]
        if encoded == "":
            return []
        return encoded.split(_UNIT_SEP)
    raw = environment.get("RUSTFLAGS", "")
    if raw == "":
        return []
    return [flag for flag in raw.split(" ") if flag]


def _cargo_home(environment: Mapping[str, str]) -> Path:
    raw = environment.get("CARGO_HOME")
    return Path(raw).expanduser() if raw else Path.home() / ".cargo"


def reproducible_env(
    environment: Mapping[str, str],
    root: Path,
    target_dir: Path,
    env_var: str = "",
) -> dict[str, str]:
    """Return a Cargo environment with path remapping and single-CGU determinism.

    When ``env_var`` is non-empty, remapping is opt-in and activates only when
    ``environment.get(env_var) == "1"``.
    """
    env = dict(environment)
    if env_var and env.get(env_var) != "1":
        return env
    env["CARGO_INCREMENTAL"] = "0"
    flags = rustflags_from_env(env)
    prefixes = [
        (str(Path(root).resolve()), "/source"),
        (str(Path(target_dir).resolve()), "/build"),
        (str(_cargo_home(env).resolve()), "/cargo"),
    ]
    prefixes.sort(key=lambda item: len(item[0]))
    for src, dest in prefixes:
        flags.append("--remap-path-prefix")
        flags.append(f"{src}={dest}")
    flags.append("-Ccodegen-units=1")
    env["CARGO_ENCODED_RUSTFLAGS"] = _UNIT_SEP.join(flags)
    env.pop("RUSTFLAGS", None)
    return env


def resolve_archiver(environment: Mapping[str, str]) -> str | None:
    """Locate AR, ar, or llvm-ar for deterministic archive packing."""
    chosen = environment.get("AR")
    if chosen:
        return chosen
    return shutil.which("ar") or shutil.which("llvm-ar")


def archiver_supports_deterministic(ar: str) -> bool:
    """Return True when the archiver accepts the deterministic ``D`` modifier."""
    cached = _AR_SUPPORTS_D.get(ar)
    if cached is not None:
        return cached
    supported = False
    try:
        with tempfile.TemporaryDirectory(prefix="meson-cargo-ar-") as tmp:
            member = Path(tmp) / "member"
            member.write_bytes(b"member\n")
            archive = Path(tmp) / "probe.a"
            result = subprocess.run(
                [ar, "rcD", str(archive), str(member)],
                check=False,
                capture_output=True,
            )
            supported = result.returncode == 0 and archive.is_file()
    except OSError:
        supported = False
    _AR_SUPPORTS_D[ar] = supported
    return supported


def _member_mode(name: bytes) -> bytes:
    label = name.rstrip(b" ")
    if label in (b"/", b"//"):
        return b"0".ljust(8)
    return b"644".ljust(8)


def _normalize_ar_bytes(data: bytes) -> bytes:
    if not data.startswith(_AR_MAGIC):
        raise RuntimeError("not an ar archive")
    out = bytearray(_AR_MAGIC)
    index = len(_AR_MAGIC)
    total = len(data)
    while index < total:
        if total - index < _AR_HEADER:
            raise RuntimeError("truncated ar header")
        header = data[index : index + _AR_HEADER]
        if header[58:60] != _AR_END:
            raise RuntimeError("corrupt ar header")
        try:
            size = int(header[48:58])
        except ValueError as exc:
            raise RuntimeError("non-numeric ar member size") from exc
        if size < 0:
            raise RuntimeError("negative ar member size")
        payload_end = index + _AR_HEADER + size
        if payload_end > total:
            raise RuntimeError("ar member overruns the archive")
        name = header[:16]
        rewritten = (
            name
            + b"0".ljust(12)
            + b"0".ljust(6)
            + b"0".ljust(6)
            + _member_mode(name)
            + header[48:58]
            + _AR_END
        )
        if len(rewritten) != _AR_HEADER:
            raise RuntimeError("internal ar header width")
        out += rewritten
        out += data[index + _AR_HEADER : payload_end]
        index = payload_end
        if size % 2 == 1:
            if index >= total or data[index : index + 1] != b"\n":
                raise RuntimeError("ar member is missing its padding byte")
            out += b"\n"
            index += 1
    return bytes(out)


def normalize_archive(path: Path) -> bool:
    """Zero mtime, uid, and gid on an ar archive; return False for non-ar files."""
    data = path.read_bytes()
    if not data.startswith(_AR_MAGIC):
        return False
    path.write_bytes(_normalize_ar_bytes(data))
    return True


def pack_deterministic_archive(
    ar: str, out: str | Path, members: Sequence[str]
) -> None:
    """Create ``out`` and normalize all ar member headers."""
    out_path = Path(out)
    flags = "crsD" if archiver_supports_deterministic(ar) else "crs"
    subprocess.check_call([ar, flags, str(out_path), *members])
    if not normalize_archive(out_path):
        raise RuntimeError(f"{out_path} is not an ar archive")


def localize_static_archive(
    archive: Path,
    prefixes: Sequence[str],
    objcopy: str,
    nm: str,
    environment: Mapping[str, str],
) -> None:
    """Merge archive members and hide all symbols outside ``prefixes``."""
    ld = shutil.which("ld")
    ar = resolve_archiver(environment)
    if ld is None or ar is None:
        raise RuntimeError(
            "ld and ar are required to localize symbols in a static archive"
        )
    combined = archive.with_suffix(".o")
    try:
        subprocess.check_call(
            [ld, "-r", "-o", str(combined), "--whole-archive", str(archive)]
        )
        listing = subprocess.run(
            [nm, "-g", "--defined-only", str(combined)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        exported = sorted(
            {
                line.split()[-1]
                for line in listing.splitlines()
                if line.strip()
                and any(line.split()[-1].startswith(prefix) for prefix in prefixes)
            }
        )
        if exported:
            # A COMDAT group whose symbol is local must go. A linker keeps one
            # group of a name, so it would drop the one that another Rust
            # archive needs, and that archive cannot see the local symbol.
            subprocess.check_call(
                [
                    objcopy,
                    "--remove-section=.group",
                    *(f"--keep-global-symbol={sym}" for sym in exported),
                    str(combined),
                ]
            )
        archive.unlink()
        # Localizing a Rust archive creates a new object with the current
        # timestamp. Keep that clock out of the archive hash.
        pack_deterministic_archive(ar, archive, [str(combined)])
    finally:
        if combined.exists():
            combined.unlink()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a Rust C ABI crate via cargo rustc for Meson."
    )
    parser.add_argument("--cargo", default="cargo", help="Path to cargo executable.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--src-root", help="Source directory containing Cargo.toml.")
    group.add_argument("--manifest", help="Explicit path to Cargo.toml.")
    parser.add_argument("-p", "--package", default="", help="Workspace package name.")
    parser.add_argument("--target-dir", required=True, help="Cargo target directory.")
    parser.add_argument(
        "--respect-cargo-target-dir",
        action="store_true",
        help="Allow CARGO_TARGET_DIR in the environment to override --target-dir.",
    )
    parser.add_argument(
        "--toolchain-hash-vars",
        default="",
        help="Comma-separated env vars hashed into a target-dir subdirectory.",
    )
    parser.add_argument("--profile", choices=["debug", "release"], default="release")
    parser.add_argument(
        "--features", default="", help="Comma- or space-separated features."
    )
    parser.add_argument(
        "--extra-features", default="", help="Additional features to append."
    )
    parser.add_argument("--no-default-features", action="store_true")
    parser.add_argument(
        "--locked",
        choices=["auto", "always", "never", "tracked-or-sdist"],
        default="auto",
    )
    parser.add_argument(
        "--locked-env",
        default="",
        help="Optional env var (1/0) overriding --locked.",
    )
    parser.add_argument(
        "--offline",
        choices=["auto", "always", "never"],
        default="auto",
    )
    parser.add_argument(
        "--shared-name", default="", help="Built shared library filename."
    )
    parser.add_argument(
        "--out-shared", default="", help="Destination path for shared library."
    )
    parser.add_argument(
        "--static-name", default="", help="Built static library filename."
    )
    parser.add_argument(
        "--out-static", default="", help="Destination path for static library."
    )
    parser.add_argument(
        "--separate-crate-types",
        action="store_true",
        help="Invoke cargo rustc once per crate-type (safer on MSVC and split-feature builds).",
    )
    parser.add_argument(
        "--cdylib-features", default="", help="Extra features for cdylib only."
    )
    parser.add_argument(
        "--staticlib-features", default="", help="Extra features for staticlib only."
    )
    parser.add_argument(
        "--staticlib-no-lto",
        action="store_true",
        help="Set CARGO_PROFILE_<PROFILE>_LTO=off for staticlib builds.",
    )
    parser.add_argument(
        "--link-style",
        choices=["auto", "elf", "macho", "none"],
        default="auto",
    )
    parser.add_argument(
        "--install-name", default="", help="Explicit Mach-O install_name."
    )
    parser.add_argument(
        "--linker-env", default="", help="CARGO_TARGET_*_LINKER env key."
    )
    parser.add_argument("--linker", default="", help="Linker value for --linker-env.")
    parser.add_argument(
        "--meson-cc-file-env",
        default="",
        help="Env var naming a file containing newline-separated Meson C compiler argv.",
    )
    parser.add_argument(
        "--meson-link-args-file-env",
        default="",
        help="Env var naming a file containing newline-separated Meson c_link_args.",
    )
    parser.add_argument(
        "--cxx-link-features",
        default="",
        help="Comma-separated feature prefixes that require linking the C++ runtime.",
    )
    parser.add_argument(
        "--reproducible-env",
        default="",
        help="Env var (when set to '1') enabling reproducible path remapping and ar headers.",
    )
    parser.add_argument(
        "--localize-prefix",
        default="",
        help="Comma-separated symbol prefixes to keep global on Linux staticlib builds.",
    )
    parser.add_argument(
        "--objcopy", default="", help="Path to objcopy for symbol localization."
    )
    parser.add_argument("--nm", default="", help="Path to nm for symbol localization.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if bool(args.shared_name) != bool(args.out_shared):
        raise SystemExit("--shared-name and --out-shared must be supplied together")
    if bool(args.static_name) != bool(args.out_static):
        raise SystemExit("--static-name and --out-static must be supplied together")
    if not args.out_shared and not args.out_static:
        raise SystemExit("at least one of --out-shared or --out-static is required")

    if args.manifest:
        manifest_path = Path(args.manifest).resolve()
        src_root = manifest_path.parent
    else:
        src_root = Path(args.src_root).resolve()
        manifest_path = src_root / "Cargo.toml"

    env = os.environ.copy()
    target_raw = (
        env.get("CARGO_TARGET_DIR", args.target_dir)
        if args.respect_cargo_target_dir
        else args.target_dir
    )
    target_path = Path(target_raw)
    if not target_path.is_absolute():
        if args.respect_cargo_target_dir and "CARGO_TARGET_DIR" in env:
            target_path = (src_root / target_path).resolve()
        else:
            target_path = target_path.resolve()

    hash_vars = [v.strip() for v in args.toolchain_hash_vars.split(",") if v.strip()]
    if hash_vars:
        target_path = target_path / toolchain_subdir(env, hash_vars)

    out_shared = Path(args.out_shared).resolve() if args.out_shared else None
    out_static = Path(args.out_static).resolve() if args.out_static else None

    if (
        args.linker_env not in ("", "-")
        and args.linker not in ("", "-")
        and args.linker_env not in env
    ):
        env[args.linker_env] = args.linker

    if args.meson_cc_file_env:
        cc_file = env.pop(args.meson_cc_file_env, "")
        if cc_file:
            meson_cc = [
                part
                for part in Path(cc_file).read_text(encoding="utf-8").split("\n")
                if part
            ]
            if meson_cc:
                host = _rustc_host(env)
                triple = env.get("CARGO_BUILD_TARGET", "").strip() or host
                assigned = cargo_cc_env(
                    meson_cc, triple, host, target_path / "meson-cargo-cc"
                )
                env.update(assigned)
                program = assigned.get("CC", "") or next(
                    (val for key, val in assigned.items() if key.startswith("CC_")),
                    "default",
                )
                print(f"cargo cc: {program}", file=sys.stderr)

    deterministic = bool(
        args.reproducible_env and env.get(args.reproducible_env) == "1"
    )
    if deterministic:
        env = reproducible_env(env, src_root, target_path)

    base_features = split_features(args.features, args.extra_features)
    cxx_triggers = [p.strip() for p in args.cxx_link_features.split(",") if p.strip()]
    cargo_target = env.get("CARGO_BUILD_TARGET", "")
    cxx_args = cxx_link_args(base_features, cxx_triggers, cargo_target)
    if cxx_args:
        library_path = host_libstdcxx_library_path(
            cargo_target,
            _linux_libstdcxx_dir(),
            env.get("LIBRARY_PATH", ""),
        )
        if library_path is not None:
            env["LIBRARY_PATH"] = library_path

    rustc_extra: list[str] = []
    if out_shared is not None:
        rustc_extra.extend(
            shared_link_args(args.shared_name, args.link_style, args.install_name)
        )
    rustc_extra.extend(cxx_args)
    if args.meson_link_args_file_env:
        rustc_extra.extend(
            read_meson_link_args(env.pop(args.meson_link_args_file_env, ""))
        )

    base_cmd = [
        args.cargo,
        "rustc",
        "--lib",
        "--manifest-path",
        str(manifest_path),
        "--target-dir",
        str(target_path),
    ]
    if args.package:
        base_cmd.extend(["-p", args.package])
    if should_use_locked(src_root, args.locked, env, args.locked_env):
        base_cmd.append("--locked")
    use_offline = args.offline == "always" or (
        args.offline == "auto"
        and (cargo_net_offline(env) or has_vendored_sources(src_root))
    )
    if use_offline:
        base_cmd.append("--offline")
    if args.profile == "release":
        base_cmd.append("--release")
    if args.no_default_features:
        base_cmd.append("--no-default-features")

    want_shared = out_shared is not None
    want_static = out_static is not None
    separate = args.separate_crate_types or bool(
        args.cdylib_features or args.staticlib_features or args.staticlib_no_lto
    )

    built = artifact_dir(target_path, args.profile, cargo_target)

    if separate or not (want_shared and want_static):
        plan: list[tuple[str, list[str], list[str], bool]] = []
        if want_shared:
            plan.append(
                (
                    "cdylib",
                    split_features(*base_features, args.cdylib_features),
                    rustc_extra,
                    False,
                )
            )
        if want_static:
            plan.append(
                (
                    "staticlib",
                    split_features(*base_features, args.staticlib_features),
                    link_args_for_static(rustc_extra),
                    args.staticlib_no_lto,
                )
            )
        for crate_type, feats, extra, no_lto in plan:
            cmd = list(base_cmd)
            if feats:
                cmd.extend(["--features", ",".join(feats)])
            cmd.extend(["--crate-type", crate_type])
            if extra:
                cmd.extend(["--", *extra])
            crate_env = env.copy()
            if no_lto:
                cargo_profile = "RELEASE" if args.profile == "release" else "DEV"
                crate_env[f"CARGO_PROFILE_{cargo_profile}_LTO"] = "off"
            subprocess.check_call(cmd, cwd=src_root, env=crate_env)
            if crate_type == "cdylib" and out_shared is not None:
                copy_artifact(
                    built,
                    args.shared_name,
                    out_shared,
                    default_artifact_aliases(args.shared_name, "shared"),
                )
    else:
        cmd = list(base_cmd)
        if base_features:
            cmd.extend(["--features", ",".join(base_features)])
        cmd.extend(
            ["--", "--crate-type=cdylib", "--crate-type=staticlib", *rustc_extra]
        )
        subprocess.check_call(cmd, cwd=src_root, env=env)
        assert out_shared is not None and out_static is not None
        copy_artifact(
            built,
            args.shared_name,
            out_shared,
            default_artifact_aliases(args.shared_name, "shared"),
        )

    if out_static is not None:
        def prepare_archive(staged: Path) -> None:
            prefixes = [
                p.strip() for p in args.localize_prefix.split(",") if p.strip()
            ]
            if prefixes and args.objcopy and args.nm:
                localize_static_archive(staged, prefixes, args.objcopy, args.nm, env)
            elif deterministic:
                normalize_archive(staged)

        copy_artifact(
            built,
            args.static_name,
            out_static,
            default_artifact_aliases(args.static_name, "static"),
            prepare=prepare_archive,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
