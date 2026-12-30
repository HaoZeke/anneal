#!/usr/bin/env python3
# Copyright (c) anneal developers
"""Build a downstream recv_fd probe against one anneal-core tree.

The tree may be a checkout or an unpacked crate.
Pass --unify to turn the bundled nng sources back on.
"""

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

RUSTC_REQ = re.compile(
    r"(?m)^.*?\bAdding ([A-Za-z0-9_-]+) v([0-9][0-9A-Za-z.+-]*) \(requires Rust"
    r"|^ *([A-Za-z0-9_-]+)@([0-9][0-9A-Za-z.+-]*) requires rustc"
)


def nng_line(crate: Path, unify: bool) -> str:
    vendored = crate / "vendor" / "nng" / "Cargo.toml"
    packaged = (crate / "Cargo.toml.orig").is_file()
    if vendored.is_file() and not packaged:
        path = vendored.parent.as_posix()
        if unify:
            return f'nng = {{ path = "{path}" }}'
        return f'nng = {{ path = "{path}", default-features = false }}'
    if unify:
        return 'nng = "1.0"'
    return 'nng = { version = "1.0", default-features = false }'


def manifest(crate: Path, unify: bool) -> str:
    anneal = crate.as_posix()
    return "\n".join(
        [
            "[package]",
            'name = "recv-fd-count"',
            'version = "0.0.0"',
            'edition = "2021"',
            "publish = false",
            "",
            "[dependencies]",
            "anneal-core = { path = "
            + f'"{anneal}"'
            + ', default-features = false, features = ["bank-rpc"] }',
            nng_line(crate, unify),
            "tokio = { version = \"1.53.3\", features = ["
            + '"macros", "net", "rt", "sync", "time", "io-util"] }',
            "",
        ]
    )


def lock_versions(path: Path) -> dict[str, str]:
    versions: dict[str, str] = {}
    name = None
    for line in path.read_text().splitlines():
        if line.startswith("[["):
            name = None
            continue
        if line.startswith("name = "):
            name = line.split("=", 1)[1].strip().strip('"')
            continue
        if name and line.startswith("version = "):
            versions.setdefault(name, line.split("=", 1)[1].strip().strip('"'))
            name = None
    return versions


def toolchain() -> str:
    script = Path(__file__).resolve().parents[2] / "scripts/rust-version.sh"
    return "+" + subprocess.check_output(["bash", script], text=True).strip()


def cargo(root: Path, args: list[str], capture: bool) -> subprocess.CompletedProcess[str]:
    command = ["cargo", toolchain(), *args, "--manifest-path", str(root / "Cargo.toml")]
    if capture:
        return subprocess.run(command, cwd=root, text=True, capture_output=True)
    return subprocess.run(command, cwd=root)


def pin_msrv(root: Path, reference: Path | None) -> int:
    """Keep transitive crates on versions the reference lock built."""
    if reference is None or not reference.is_file():
        return 0
    pins = lock_versions(reference)
    for _ in range(20):
        probe = cargo(root, ["metadata", "--format-version", "1"], True)
        detail = probe.stderr or ""
        seen: set[tuple[str, str]] = set()
        pinned = False
        blocked = False
        for match in RUSTC_REQ.finditer(detail):
            name = match.group(1) or match.group(3)
            found = match.group(2) or match.group(4)
            if not name or not found or (name, found) in seen:
                continue
            seen.add((name, found))
            want = pins.get(name)
            if want is None:
                blocked = True
                continue
            if want == found:
                continue
            print(f"pin {name} {found} -> {want}", flush=True)
            updated = cargo(
                root,
                ["update", "-p", f"{name}@{found}", "--precise", want],
                False,
            )
            if updated.returncode != 0:
                return updated.returncode
            pinned = True
        if pinned:
            continue
        if blocked or probe.returncode != 0:
            sys.stderr.write(detail)
            return probe.returncode or 1
        return 0
    print("could not pin a lock that this rustc can build", file=sys.stderr)
    return 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--crate", type=Path, required=True)
    parser.add_argument("--target-dir", type=Path, required=True)
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--unify", action="store_true")
    args = parser.parse_args()
    if args.lock is None:
        guessed = Path(__file__).resolve().parents[2] / "Cargo.lock"
        args.lock = guessed if guessed.is_file() else None
    crate = args.crate.resolve()
    if not (crate / "Cargo.toml").is_file():
        print(f"no Cargo.toml in {crate}", file=sys.stderr)
        return 2
    probe = Path(__file__).resolve().parent / "main.rs"
    args.target_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="recv-fd-count-") as tmp:
        root = Path(tmp)
        src = root / "src"
        src.mkdir()
        shutil.copy(probe, src / "main.rs")
        (root / "Cargo.toml").write_text(manifest(crate, args.unify))
        pinned = pin_msrv(root, args.lock)
        if pinned != 0:
            return pinned
        command = [
            "cargo",
            toolchain(),
            "run",
            "--locked",
            "--manifest-path",
            str(root / "Cargo.toml"),
            "--target-dir",
            str(args.target_dir.resolve()),
        ]
        completed = subprocess.run(command, cwd=root)
        return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
