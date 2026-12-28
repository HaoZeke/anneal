# Copyright (c) anneal developers
"""Opt-in reproducible archives from scripts/meson_cargo_build.py.

The Linux tests build a tiny staticlib twice and also drive ``main`` through
an ``ar`` shim on ``PATH``. CI collects this file because it lives under
``pytest/``.
"""
from __future__ import annotations

import ast
import ctypes
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "meson_cargo_build.py"
_SPEC = importlib.util.spec_from_file_location("meson_cargo_build", SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(MODULE)

LIB_NAME = "librepro_fixture.a"
_STAMP_MTIME = b"1700000000"
_STAMP_UID = b"1234"
_STAMP_GID = b"4321"
_SPACED_FLAG = "--remap-path-prefix=/tmp/not a real prefix=/unused"


def _headers(path: Path) -> list[dict[str, bytes | int]]:
    data = path.read_bytes()
    assert data.startswith(b"!<arch>\n"), data[:16]
    rows: list[dict[str, bytes | int]] = []
    index = 8
    while index < len(data):
        header = data[index : index + 60]
        assert len(header) == 60 and header[58:60] == b"`\n", header
        size = int(header[48:58])
        rows.append(
            {
                "name": header[:16],
                "mtime": header[16:28],
                "uid": header[28:34],
                "gid": header[34:40],
                "mode": header[40:48],
                "size": size,
            }
        )
        index += 60 + size
        if size % 2 == 1:
            assert data[index : index + 1] == b"\n"
            index += 1
    assert rows, path
    return rows


def _assert_zero_owners(path: Path) -> None:
    for row in _headers(path):
        assert int(row["mtime"]) == 0, row
        assert int(row["uid"]) == 0, row
        assert int(row["gid"]) == 0, row


def _craft_archive(path: Path) -> None:
    """One odd-sized member with a non-zero mtime and uid."""
    payload = b"xyz"
    name = b"member.txt/".ljust(16)
    header = (
        name
        + _STAMP_MTIME.ljust(12)
        + _STAMP_UID.ljust(6)
        + _STAMP_GID.ljust(6)
        + b"100644".ljust(8)
        + f"{len(payload):<10d}".encode("ascii")
        + b"`\n"
    )
    assert len(header) == 60
    path.write_bytes(b"!<arch>\n" + header + payload + b"\n")


def _write_shim(path: Path, *, reject_d: bool) -> Path:
    path.write_text(
        f"""#!/usr/bin/python3
import os
import subprocess
import sys

REAL = "/usr/bin/ar"
LOG = os.environ.get("ANNEAL_TEST_AR_LOG")
REJECT = {reject_d!r}
argv = sys.argv[1:]
if LOG:
    with open(LOG, "a", encoding="utf-8") as handle:
        handle.write(repr(sys.argv) + "\\n")
op = argv[0] if argv else ""
if REJECT and op and not op.startswith("-") and "D" in op:
    sys.stderr.write("ar: deterministic mode is not supported\\n")
    sys.exit(1)
result = subprocess.run([REAL, *argv], check=False)
if result.returncode != 0:
    sys.exit(result.returncode)
writes = bool(op) and not op.startswith("-") and any(letter in op for letter in "rqs")
if writes and len(argv) > 1 and os.path.isfile(argv[1]):
    archive = argv[1]
    data = bytearray(open(archive, "rb").read())
    if data.startswith(b"!<arch>\\n"):
        index = 8
        total = len(data)
        while index + 60 <= total and data[index + 58 : index + 60] == b"`\\n":
            size = int(data[index + 48 : index + 58])
            data[index + 16 : index + 28] = {_STAMP_MTIME!r}.ljust(12)
            data[index + 28 : index + 34] = {_STAMP_UID!r}.ljust(6)
            data[index + 34 : index + 40] = {_STAMP_GID!r}.ljust(6)
            index += 60 + size
            if size % 2 == 1:
                index += 1
        open(archive, "wb").write(data)
sys.exit(0)
"""
    )
    path.chmod(0o755)
    return path


def _require_linux_toolchain() -> str:
    if sys.platform != "linux":
        pytest.skip("archive comparison runs on Linux")
    for tool in ("/usr/bin/ar", "/usr/bin/ld", "/usr/bin/nm", "/usr/bin/objcopy"):
        if not Path(tool).is_file():
            pytest.skip(f"needs {tool}")
    cargo = shutil.which("cargo")
    if cargo is None:
        pytest.skip("needs cargo")
    return cargo


def _prepare_env(monkeypatch: pytest.MonkeyPatch, **extra: str) -> None:
    monkeypatch.setenv("RUSTUP_TOOLCHAIN", "stable")
    monkeypatch.setenv("CARGO_NET_OFFLINE", "true")
    monkeypatch.setenv("CARGO_INCREMENTAL", "0")
    monkeypatch.delenv("AR", raising=False)
    monkeypatch.delenv("RUSTFLAGS", raising=False)
    monkeypatch.delenv("CARGO_ENCODED_RUSTFLAGS", raising=False)
    monkeypatch.delenv("ANNEAL_TEST_AR_LOG", raising=False)
    monkeypatch.delenv("ANNEAL_TEST_AR_REJECT_D", raising=False)
    for key, value in extra.items():
        monkeypatch.setenv(key, value)


def _write_marker(cargo_home: Path) -> None:
    dep = cargo_home / "marker_dep"
    (dep / "src").mkdir(parents=True)
    (dep / "Cargo.toml").write_text(
        "[package]\nname = \"marker_dep\"\nversion = \"0.0.0\"\nedition = \"2021\"\n",
        encoding="utf-8",
    )
    (dep / "src" / "lib.rs").write_text(
        "pub fn marker_from_cargo_home() -> &'static str {\n    file!()\n}\n",
        encoding="utf-8",
    )


def _write_crate(directory: Path, cargo_home: Path) -> None:
    (directory / "src").mkdir(parents=True)
    dep = (cargo_home / "marker_dep").resolve()
    (directory / "Cargo.toml").write_text(
        "\n".join(
            [
                "[package]",
                "name = \"repro_fixture\"",
                "version = \"0.0.0\"",
                "edition = \"2021\"",
                "",
                "[lib]",
                "crate-type = [\"staticlib\"]",
                "",
                "[dependencies]",
                f"marker_dep = {{ path = \"{dep}\" }}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (directory / "src" / "lib.rs").write_text(
        "\n".join(
            [
                "#[no_mangle]",
                "pub extern \"C\" fn repro_fixture_stamp() -> *const u8 {",
                "    file!().as_ptr()",
                "}",
                "",
                "#[no_mangle]",
                "pub extern \"C\" fn repro_marker() -> *const u8 {",
                "    marker_dep::marker_from_cargo_home().as_ptr()",
                "}",
                "",
            ]
        ),
        encoding="utf-8",
    )


def _lock(directory: Path, cargo: str) -> None:
    subprocess.check_call(
        [cargo, "generate-lockfile", "--manifest-path", str(directory / "Cargo.toml"), "--offline"],
        cwd=directory,
        env=os.environ.copy(),
    )


def _build(
    monkeypatch: pytest.MonkeyPatch,
    cargo: str,
    root: Path,
    target: Path,
    out: Path,
    *,
    opt_in: bool,
) -> None:
    if opt_in:
        monkeypatch.setenv("ANNEAL_REPRODUCIBLE_ARCHIVE", "1")
    else:
        monkeypatch.delenv("ANNEAL_REPRODUCIBLE_ARCHIVE", raising=False)
    code = MODULE.main(
        [
            "--cargo",
            cargo,
            "--src-root",
            str(root),
            "--target-dir",
            str(target),
            "--profile",
            "release",
            "--locked",
            "always",
            "--static-name",
            LIB_NAME,
            "--out-static",
            str(out),
            "--reproducible-env",
            "ANNEAL_REPRODUCIBLE_ARCHIVE",
            "--localize-prefix",
            "anneal_",
            "--objcopy",
            "/usr/bin/objcopy",
            "--nm",
            "/usr/bin/nm",
        ]
    )
    assert code == 0
    assert out.is_file()


def test_reproducible_env_is_opt_in() -> None:
    root = Path("/work/source")
    target = Path("/work/build/target")
    disabled = MODULE.reproducible_env(
        {"RUSTFLAGS": "-C opt-level=1"},
        root,
        target,
        env_var="ANNEAL_REPRODUCIBLE_ARCHIVE",
    )
    assert disabled == {"RUSTFLAGS": "-C opt-level=1"}
    enabled = MODULE.reproducible_env(
        {}, root, target, env_var="ANNEAL_REPRODUCIBLE_ARCHIVE"
    )
    assert enabled == {}
    for value in ("0", "", "true", "yes", " 1"):
        off = {"ANNEAL_REPRODUCIBLE_ARCHIVE": value, "RUSTFLAGS": "-Copt-level=1"}
        assert (
            MODULE.reproducible_env(
                off, root, target, env_var="ANNEAL_REPRODUCIBLE_ARCHIVE"
            )
            == off
        )


def test_reproducible_env_does_not_mutate_its_input() -> None:
    caller = {
        "ANNEAL_REPRODUCIBLE_ARCHIVE": "1",
        "RUSTFLAGS": "-Copt-level=1",
        "CARGO_HOME": "/opt/cargo",
    }
    snapshot = dict(caller)
    env = MODULE.reproducible_env(
        caller,
        Path("/work/source"),
        Path("/work/build"),
        env_var="ANNEAL_REPRODUCIBLE_ARCHIVE",
    )
    assert caller == snapshot
    assert env is not caller
    assert "RUSTFLAGS" not in env
    assert env["CARGO_INCREMENTAL"] == "0"


def test_encoded_rustflags_with_spaces_are_merged_not_dropped() -> None:
    root = Path("/work/source")
    target = Path("/work/source/target/deep")
    cargo_home = "/opt/cargo home"
    env = MODULE.reproducible_env(
        {
            "ANNEAL_REPRODUCIBLE_ARCHIVE": "1",
            # Cargo ignores RUSTFLAGS once the encoded form is set. The
            # space-split copy must not replace, or be merged ahead of, the
            # encoded flag that actually contains a space.
            "RUSTFLAGS": "-Cshould-not-be-read",
            "CARGO_ENCODED_RUSTFLAGS": _SPACED_FLAG + "\x1f" + "-Copt-level=z",
            "CARGO_HOME": cargo_home,
        },
        root,
        target,
        env_var="ANNEAL_REPRODUCIBLE_ARCHIVE",
    )
    flags = env["CARGO_ENCODED_RUSTFLAGS"].split("\x1f")
    assert _SPACED_FLAG in flags
    assert "-Copt-level=z" in flags
    assert "-Cshould-not-be-read" not in "".join(flags)
    assert "RUSTFLAGS" not in env
    assert env["CARGO_INCREMENTAL"] == "0"
    assert "-Ccodegen-units=1" in flags
    remaps = [
        flags[index + 1]
        for index, flag in enumerate(flags[:-1])
        if flag == "--remap-path-prefix"
    ]
    source = f"{root.resolve()}=/source"
    build = f"{target.resolve()}=/build"
    home = f"{Path(cargo_home).resolve()}=/cargo"
    # rustc applies the last matching prefix, so the nested target comes last.
    assert remaps == [source, home, build]

    spaced_only = MODULE.reproducible_env(
        {
            "ANNEAL_REPRODUCIBLE_ARCHIVE": "1",
            "RUSTFLAGS": "-C debuginfo=2  -C link-dead-code",
        },
        root,
        Path("/work/build"),
        env_var="ANNEAL_REPRODUCIBLE_ARCHIVE",
    )
    parsed = spaced_only["CARGO_ENCODED_RUSTFLAGS"].split("\x1f")
    assert parsed[:4] == ["-C", "debuginfo=2", "-C", "link-dead-code"]
    assert "" not in parsed


def _remap_flags(flags: list[str]) -> list[str]:
    return [
        f"--remap-path-prefix={flags[index + 1]}"
        for index, flag in enumerate(flags[:-1])
        if flag == "--remap-path-prefix"
    ]


def _rustc_file_path(rustc: str, source: Path, remaps: list[str], out: Path) -> bytes:
    subprocess.check_call(
        [rustc, "--crate-type=rlib", "--edition=2021", *remaps, str(source), "-o", str(out)]
    )
    return out.read_bytes()


def test_nested_target_prefix_is_emitted_last_and_rustc_maps_it_to_build(
    tmp_path: Path,
) -> None:
    root = tmp_path / "src"
    target = root / "target"
    env = MODULE.reproducible_env(
        {"ANNEAL_REPRODUCIBLE_ARCHIVE": "1", "CARGO_HOME": str(tmp_path / "home")},
        root,
        target,
        env_var="ANNEAL_REPRODUCIBLE_ARCHIVE",
    )
    remaps = _remap_flags(env["CARGO_ENCODED_RUSTFLAGS"].split("\x1f"))
    source = f"--remap-path-prefix={root.resolve()}=/source"
    build = f"--remap-path-prefix={target.resolve()}=/build"
    assert remaps.index(source) < remaps.index(build)
    lengths = [len(flag.split("=", 1)[1].rsplit("=", 1)[0]) for flag in remaps]
    assert lengths == sorted(lengths)

    rustc = shutil.which("rustc")
    if rustc is None:
        pytest.skip("needs rustc")
    generated = target / "release" / "build" / "out" / "gen.rs"
    generated.parent.mkdir(parents=True)
    generated.write_text(
        "pub fn generated_file() -> &'static str { file!() }\n", encoding="utf-8"
    )
    emitted = _rustc_file_path(rustc, generated, remaps, tmp_path / "emitted.rlib")
    assert b"/build/release/build/out/gen.rs" in emitted
    assert b"/source/target" not in emitted
    assert str(root).encode() not in emitted
    # rustc's rule, not the order of the list: the reversed list maps to /source.
    reversed_out = _rustc_file_path(
        rustc, generated, list(reversed(remaps)), tmp_path / "reversed.rlib"
    )
    assert b"/source/target/release/build/out/gen.rs" in reversed_out
    assert b"/build/release/build/out/gen.rs" not in reversed_out


def _write_out_dir_crate(directory: Path) -> None:
    (directory / "src").mkdir(parents=True)
    (directory / "Cargo.toml").write_text(
        "\n".join(
            [
                "[package]",
                "name = \"repro_fixture\"",
                "version = \"0.0.0\"",
                "edition = \"2021\"",
                "build = \"build.rs\"",
                "",
                "[lib]",
                "crate-type = [\"staticlib\"]",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (directory / "build.rs").write_text(
        "\n".join(
            [
                "fn main() {",
                "    let out = std::env::var(\"OUT_DIR\").unwrap();",
                "    std::fs::write(",
                "        std::path::Path::new(&out).join(\"gen.rs\"),",
                "        \"pub fn generated_file() -> &'static str { file!() }\\n\",",
                "    )",
                "    .unwrap();",
                "}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (directory / "src" / "lib.rs").write_text(
        "\n".join(
            [
                "include!(concat!(env!(\"OUT_DIR\"), \"/gen.rs\"));",
                "",
                "#[no_mangle]",
                "pub extern \"C\" fn repro_generated() -> *const u8 {",
                "    generated_file().as_ptr()",
                "}",
                "",
            ]
        ),
        encoding="utf-8",
    )


def test_out_dir_inside_the_source_tree_maps_to_build_not_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cargo = _require_linux_toolchain()
    root = tmp_path / "src"
    _write_out_dir_crate(root)
    _prepare_env(monkeypatch, CARGO_HOME=str(tmp_path / "cargo-home"))
    monkeypatch.setenv("RUSTFLAGS", "-Cdebuginfo=2")
    _lock(root, cargo)
    out = tmp_path / "out" / LIB_NAME
    out.parent.mkdir()
    _build(monkeypatch, cargo, root, root / "target", out, opt_in=True)
    shipped = out.read_bytes()
    # Cargo names the build-script directory repro_fixture-HASH or
    # repro_fixture/HASH depending on its version.
    assert b"/build/release/build/repro_fixture" in shipped
    assert b"gen.rs" in shipped
    assert b"/source/target" not in shipped
    assert str(root).encode() not in shipped
    _assert_zero_owners(out)


def test_normalize_archive_zeros_headers_and_is_idempotent(tmp_path: Path) -> None:
    archive = tmp_path / "lib.a"
    _craft_archive(archive)
    assert MODULE.normalize_archive(archive) is True
    _assert_zero_owners(archive)
    regular = _headers(archive)[0]
    assert regular["mode"] == b"644".ljust(8)
    once = archive.read_bytes()
    assert MODULE.normalize_archive(archive) is True
    assert archive.read_bytes() == once

    other = tmp_path / "note.txt"
    other.write_bytes(b"not an archive")
    assert MODULE.normalize_archive(other) is False
    assert other.read_bytes() == b"not an archive"


def test_resolve_archiver_prefers_ar_env_then_path_then_llvm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    ar = bindir / "ar"
    llvm = bindir / "llvm-ar"
    ar.write_text("#!/bin/sh\n", encoding="utf-8")
    llvm.write_text("#!/bin/sh\n", encoding="utf-8")
    ar.chmod(0o755)
    llvm.chmod(0o755)
    monkeypatch.setenv("PATH", str(bindir))
    monkeypatch.delenv("AR", raising=False)
    assert MODULE.resolve_archiver(dict(os.environ)) == str(ar)
    ar.unlink()
    assert MODULE.resolve_archiver(dict(os.environ)) == str(llvm)
    monkeypatch.setenv("AR", "/toolchain/bin/ar")
    assert MODULE.resolve_archiver(dict(os.environ)) == "/toolchain/bin/ar"
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    monkeypatch.delenv("AR", raising=False)
    assert MODULE.resolve_archiver(dict(os.environ)) is None


def test_early_return_does_not_call_ar_and_keeps_the_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """macOS and Windows pass an empty objcopy. ``ar sD`` must not run."""
    payload = tmp_path / "payload.a"
    _craft_archive(payload)
    src = tmp_path / "src"
    src.mkdir()
    lib_name = "libfixture.a"
    cargo = tmp_path / "cargo"
    cargo.write_text(
        "\n".join(
            [
                "#!/usr/bin/python3",
                "import shutil, sys",
                "from pathlib import Path",
                "args = sys.argv[1:]",
                "target = Path(args[args.index('--target-dir') + 1])",
                f"dest = target / 'release' / '{lib_name}'",
                "dest.parent.mkdir(parents=True, exist_ok=True)",
                f"shutil.copyfile({str(payload)!r}, dest)",
                "",
            ]
        ),
        encoding="utf-8",
    )
    cargo.chmod(0o755)
    empty = tmp_path / "empty-path"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    monkeypatch.delenv("AR", raising=False)

    def invoke(out: Path, opt_in: bool) -> int:
        if opt_in:
            monkeypatch.setenv("ANNEAL_REPRODUCIBLE_ARCHIVE", "1")
        else:
            monkeypatch.delenv("ANNEAL_REPRODUCIBLE_ARCHIVE", raising=False)
        return MODULE.main(
            [
                "--cargo",
                str(cargo),
                "--src-root",
                str(src),
                "--target-dir",
                str(tmp_path / out.name / "target"),
                "--profile",
                "release",
                "--locked",
                "always",
                "--static-name",
                lib_name,
                "--out-static",
                str(out),
                "--reproducible-env",
                "ANNEAL_REPRODUCIBLE_ARCHIVE",
                "--localize-prefix",
                "anneal_",
            ]
        )

    default_out = tmp_path / "default" / "lib.a"
    default_out.parent.mkdir()
    assert invoke(default_out, False) == 0
    default_headers = _headers(default_out)
    assert int(default_headers[0]["mtime"]) == int(_STAMP_MTIME)
    assert int(default_headers[0]["uid"]) == int(_STAMP_UID)
    assert int(default_headers[0]["gid"]) == int(_STAMP_GID)

    opt_out = tmp_path / "opt" / "lib.a"
    opt_out.parent.mkdir()
    assert invoke(opt_out, True) == 0
    _assert_zero_owners(opt_out)


def _real_ar_accepts_d(tmp_path: Path) -> bool:
    """Probe ``/usr/bin/ar`` for ``D`` without going through the build script."""
    member = tmp_path / "probe-member"
    member.write_bytes(b"member\n")
    archive = tmp_path / "probe.a"
    archive.unlink(missing_ok=True)
    result = subprocess.run(
        ["/usr/bin/ar", "rcD", str(archive), str(member)],
        check=False,
        capture_output=True,
    )
    return result.returncode == 0 and archive.is_file()


def _assemble_object(tmp_path: Path) -> Path:
    obj = tmp_path / "foo.o"
    source = tmp_path / "foo.s"
    source.write_text(".globl foo\nfoo:\nret\n", encoding="utf-8")
    # Apple's `as` is clang and does not read assembly from stdin.
    subprocess.check_call(["as", "-o", str(obj), str(source)], cwd=tmp_path)
    return obj


def _shipped_calls(log: Path, out: Path) -> list[list[str]]:
    invocations = [ast.literal_eval(line) for line in log.read_text(encoding="utf-8").splitlines()]
    # The script packs in a staging folder beside the output, then moves the file.
    final = [
        args
        for args in invocations
        if any(Path(arg).name == out.name and out.parent in Path(arg).parents for arg in args)
    ]
    assert final, invocations
    return final


def test_stamping_shim_is_cleared_only_on_the_shipped_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``ar`` on PATH writes a real mtime and uid. Opt-in zeros the archive that ships.

    ``ar sD`` before ``ld -r`` does not: the shim stamps the final ``ar crs``
    write, and that is the archive a consumer links. This shim forwards to
    ``/usr/bin/ar``, so ``D`` is passed exactly when that archiver accepts it.
    GNU ar does. Apple ar rejects ``D`` and takes the plain ``crs`` path.
    """
    if not Path("/usr/bin/ar").is_file() or shutil.which("as") is None:
        pytest.skip("needs /usr/bin/ar and as")
    accepts_d = _real_ar_accepts_d(tmp_path)
    if sys.platform.startswith("linux"):
        assert accepts_d, "GNU ar accepts D"
    shim_dir = tmp_path / "bin"
    shim_dir.mkdir()
    log = tmp_path / "ar.log"
    shim = _write_shim(shim_dir / "ar", reject_d=False)
    monkeypatch.setenv("PATH", str(shim_dir) + os.pathsep + os.environ.get("PATH", ""))
    monkeypatch.setenv("ANNEAL_TEST_AR_LOG", str(log))
    monkeypatch.delenv("AR", raising=False)
    obj = _assemble_object(tmp_path)
    out = tmp_path / "lib.a"
    MODULE._AR_SUPPORTS_D.clear()
    MODULE.pack_deterministic_archive(str(shim), str(out), [str(obj)])
    assert MODULE.archiver_supports_deterministic(str(shim)) is accepts_d
    _assert_zero_owners(out)
    subprocess.check_call(["/usr/bin/ar", "t", str(out)], stdout=subprocess.DEVNULL)
    final = _shipped_calls(log, out)
    if accepts_d:
        assert any("D" in args[1] for args in final), final
    else:
        assert all("D" not in args[1] for args in final), final


def test_archiver_rejecting_d_packs_the_shipped_archive_without_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An archiver that rejects ``D`` ships a zeroed archive packed with plain ``crs``.

    The shim rejects ``D`` on every platform, so this is the Apple ar branch
    exercised on Linux as well. The stamped mtime and uid it writes after the
    pack are cleared by the header rewrite.
    """
    if not Path("/usr/bin/ar").is_file() or shutil.which("as") is None:
        pytest.skip("needs /usr/bin/ar and as")
    shim_dir = tmp_path / "bin"
    shim_dir.mkdir()
    log = tmp_path / "ar.log"
    shim = _write_shim(shim_dir / "ar", reject_d=True)
    monkeypatch.setenv("PATH", str(shim_dir) + os.pathsep + os.environ.get("PATH", ""))
    monkeypatch.setenv("ANNEAL_TEST_AR_LOG", str(log))
    monkeypatch.delenv("AR", raising=False)
    obj = _assemble_object(tmp_path)
    out = tmp_path / "lib.a"
    MODULE._AR_SUPPORTS_D.clear()
    assert MODULE.archiver_supports_deterministic(str(shim)) is False
    MODULE._AR_SUPPORTS_D.clear()
    MODULE.pack_deterministic_archive(str(shim), str(out), [str(obj)])
    _assert_zero_owners(out)
    subprocess.check_call(["/usr/bin/ar", "t", str(out)], stdout=subprocess.DEVNULL)
    final = _shipped_calls(log, out)
    assert any(args[1] == "crs" for args in final), final
    assert all("D" not in args[1] for args in final), final


def test_linux_shim_on_path_and_merged_rustflags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cargo = _require_linux_toolchain()
    shim_dir = tmp_path / "bin"
    shim_dir.mkdir()
    _write_shim(shim_dir / "ar", reject_d=False)
    flag_log = tmp_path / "flags"
    wrapper = tmp_path / "cargo"
    wrapper.write_text(
        "\n".join(
            [
                "#!/bin/sh",
                f"printf '%s' \"${{CARGO_ENCODED_RUSTFLAGS-}}\" > {flag_log}",
                f"printf '%s' \"${{RUSTFLAGS-<unset>}}\" > {flag_log}.rustflags",
                f"exec {cargo} \"$@\"",
                "",
            ]
        ),
        encoding="utf-8",
    )
    wrapper.chmod(0o755)
    cargo_home = tmp_path / "cargo-home"
    _write_marker(cargo_home)
    root = tmp_path / "src"
    _write_crate(root, cargo_home)
    _prepare_env(
        monkeypatch,
        PATH=str(shim_dir) + os.pathsep + os.environ.get("PATH", ""),
        CARGO_HOME=str(cargo_home),
        ANNEAL_TEST_AR_LOG=str(tmp_path / "ar.log"),
    )
    _lock(root, cargo)

    default_out = tmp_path / "default" / LIB_NAME
    default_out.parent.mkdir()
    _build(
        monkeypatch,
        str(wrapper),
        root,
        tmp_path / "target-default",
        default_out,
        opt_in=False,
    )
    # Localizing writes a new object, so its archive has no dates in either mode.
    _assert_zero_owners(default_out)
    default_final = _shipped_calls(tmp_path / "ar.log", default_out)
    assert all(args[1] == "crsD" for args in default_final), default_final
    assert "/source" not in flag_log.read_text(encoding="utf-8")

    # debuginfo is what embeds the absolute source path. Release does not.
    monkeypatch.setenv(
        "CARGO_ENCODED_RUSTFLAGS", _SPACED_FLAG + "\x1f" + "-Cdebuginfo=2"
    )
    (tmp_path / "ar.log").write_text("", encoding="utf-8")
    opt_out = tmp_path / "opt" / LIB_NAME
    opt_out.parent.mkdir()
    _build(
        monkeypatch,
        str(wrapper),
        root,
        tmp_path / "target-opt",
        opt_out,
        opt_in=True,
    )
    _assert_zero_owners(opt_out)
    subprocess.check_call(["/usr/bin/nm", "-g", "--defined-only", str(opt_out)], stdout=subprocess.DEVNULL)
    recorded = flag_log.read_text(encoding="utf-8").split("\x1f")
    assert _SPACED_FLAG in recorded
    assert f"{root.resolve()}=/source" in "".join(recorded)
    assert f"{cargo_home.resolve()}=/cargo" in "".join(recorded)
    assert flag_log.with_suffix(".rustflags").read_text(encoding="utf-8") == "<unset>"
    opt_final = _shipped_calls(tmp_path / "ar.log", opt_out)
    assert any(args[1] == "crsD" for args in opt_final), opt_final
    opt_bytes = opt_out.read_bytes()
    assert str(root).encode() not in opt_bytes
    assert str(cargo_home).encode() not in opt_bytes
    assert b"/source" in opt_bytes
    assert b"/cargo/marker_dep" in opt_bytes


def test_archiver_without_d_still_ships_a_zeroed_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cargo = _require_linux_toolchain()
    shim_dir = tmp_path / "bin"
    shim_dir.mkdir()
    _write_shim(shim_dir / "ar", reject_d=True)
    log = tmp_path / "ar.log"
    cargo_home = tmp_path / "cargo-home"
    _write_marker(cargo_home)
    root = tmp_path / "src"
    _write_crate(root, cargo_home)
    _prepare_env(
        monkeypatch,
        PATH=str(shim_dir) + os.pathsep + os.environ.get("PATH", ""),
        CARGO_HOME=str(cargo_home),
        ANNEAL_TEST_AR_LOG=str(log),
        ANNEAL_REPRODUCIBLE_ARCHIVE="1",
    )
    _lock(root, cargo)
    out = tmp_path / "out" / LIB_NAME
    out.parent.mkdir()
    MODULE._AR_SUPPORTS_D.clear()
    _build(monkeypatch, cargo, root, tmp_path / "target", out, opt_in=True)
    _assert_zero_owners(out)
    final = _shipped_calls(log, out)
    assert all("D" not in args[1] for args in final), final


def test_same_path_is_already_identical_and_opt_in_strips_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cargo = _require_linux_toolchain()
    cargo_home = tmp_path / "cargo-home"
    _write_marker(cargo_home)
    root = tmp_path / "src-a"
    _write_crate(root, cargo_home)
    _prepare_env(monkeypatch, CARGO_HOME=str(cargo_home))
    # debuginfo embeds the real source path. Without it a release staticlib
    # does not mention that path, so the opt-in would have nothing to strip.
    monkeypatch.setenv("RUSTFLAGS", "-Cdebuginfo=2")
    _lock(root, cargo)
    other = tmp_path / "src-b"
    shutil.copytree(root, other)

    def fresh(name: str) -> tuple[Path, Path]:
        target = tmp_path / f"target-{name}"
        out_dir = tmp_path / f"out-{name}"
        out_dir.mkdir()
        return target, out_dir / LIB_NAME

    # Two clean builds of the same paths match with the opt-in unset, also
    # with an `ar` that stores dates. The source path stays in that archive.
    plain_target = tmp_path / "target-plain"
    plain_out = tmp_path / "out-plain" / LIB_NAME
    plain_out.parent.mkdir()
    _build(monkeypatch, cargo, root, plain_target, plain_out, opt_in=False)
    plain_a = plain_out.read_bytes()
    shutil.rmtree(plain_target)
    plain_out.unlink()
    _build(monkeypatch, cargo, root, plain_target, plain_out, opt_in=False)
    plain_b = plain_out.read_bytes()
    assert plain_a == plain_b
    assert str(root).encode() in plain_a
    _assert_zero_owners(plain_out)

    target_c, out_c = fresh("remap-a")
    _build(monkeypatch, cargo, root, target_c, out_c, opt_in=True)
    target_d, out_d = fresh("remap-b")
    _build(monkeypatch, cargo, other, target_d, out_d, opt_in=True)
    remap_a = out_c.read_bytes()
    remap_b = out_d.read_bytes()
    assert remap_a == remap_b
    assert str(root).encode() not in remap_a
    assert str(other).encode() not in remap_a
    assert str(cargo_home).encode() not in remap_a
    assert b"/source" in remap_a
    assert b"/cargo/marker_dep" in remap_a
    _assert_zero_owners(out_c)


def test_only_the_anneal_c_abi_stays_global(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A consumer links this archive beside other Rust archives.

    Every Rust static archive carries its own copy of the standard library.
    The packed object holds all of it in one member, so any global left in
    it is a second definition in a link that also takes rgmin's archive.
    """
    cargo = _require_linux_toolchain()
    cargo_home = tmp_path / "cargo-home"
    _write_marker(cargo_home)
    root = tmp_path / "src"
    _write_crate(root, cargo_home)
    with (root / "src" / "lib.rs").open("a", encoding="utf-8") as stream:
        stream.write(
            "\n#[no_mangle]\npub extern \"C\" fn anneal_fixture_probe() -> i32 {\n"
            "    std::format!(\"{}\", 7).len() as i32\n}\n"
        )
    _prepare_env(monkeypatch, CARGO_HOME=str(cargo_home))
    _lock(root, cargo)
    out = tmp_path / "out" / LIB_NAME
    out.parent.mkdir()
    _build(monkeypatch, cargo, root, tmp_path / "target", out, opt_in=False)
    listing = subprocess.run(
        ["/usr/bin/nm", "-g", "--defined-only", str(out)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    exported = {
        line.split()[-1]
        for line in listing.splitlines()
        if len(line.split()) == 3
    }
    assert exported == {"anneal_fixture_probe"}


def test_the_archive_links_beside_another_rust_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One shared library takes this archive and a second Rust static library.

    Both hold ``DW.ref.rust_eh_personality`` in a COMDAT group, and a linker
    keeps one group of a name. A group whose symbol is local must not win.
    """
    cargo = _require_linux_toolchain()
    cc = shutil.which("cc")
    rustc = shutil.which("rustc")
    if cc is None or rustc is None:
        pytest.skip("needs cc and rustc")
    guarded = (
        "\n#[no_mangle]\npub extern \"C\" fn {name}(n: usize) -> usize {{\n"
        "    std::panic::catch_unwind(|| vec![0u8; n].len()).unwrap_or(0)\n}}\n"
    )
    cargo_home = tmp_path / "cargo-home"
    _write_marker(cargo_home)
    root = tmp_path / "src"
    _write_crate(root, cargo_home)
    with (root / "src" / "lib.rs").open("a", encoding="utf-8") as stream:
        stream.write(guarded.format(name="anneal_fixture_length"))
    _prepare_env(monkeypatch, CARGO_HOME=str(cargo_home))
    _lock(root, cargo)
    out = tmp_path / "out" / LIB_NAME
    out.parent.mkdir()
    _build(monkeypatch, cargo, root, tmp_path / "target", out, opt_in=False)

    second_source = tmp_path / "second.rs"
    second_source.write_text(guarded.format(name="second_length"), encoding="utf-8")
    second = tmp_path / "libsecond.a"
    subprocess.check_call(
        [rustc, "--crate-type=staticlib", "-O", str(second_source), "-o", str(second)]
    )
    both_source = tmp_path / "both.c"
    both_source.write_text(
        "#include <stddef.h>\n"
        "size_t anneal_fixture_length(size_t n);\n"
        "size_t second_length(size_t n);\n"
        "size_t both(size_t n) { return anneal_fixture_length(n) + second_length(n); }\n",
        encoding="utf-8",
    )
    shared = tmp_path / "libboth.so"
    # The linker meets the localized archive first and keeps its groups.
    subprocess.check_call(
        [cc, "-shared", "-fPIC", "-o", str(shared), str(both_source), str(out), str(second)]
        + ["-lpthread", "-ldl", "-lm"]
    )
    both = ctypes.CDLL(str(shared)).both
    both.argtypes, both.restype = [ctypes.c_size_t], ctypes.c_size_t
    assert both(21) == 42
