# Copyright (c) anneal developers
"""Every GMIN build and row uses one verified source pin and build key."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "scripts" / "gmin_panel" / "build_gmin.sh"
sys.path.insert(0, str(ROOT / "scripts"))
from gmin_pin import (  # noqa: E402
    REVISION,
    SNAPSHOT,
    TARBALL_SHA256,
    URL,
    compute_build_key,
    default_source_metadata,
    read_build_key,
    read_built_provenance,
    read_built_revision,
    read_svnrev,
    shell_assignments,
)
from morse_gmin.run_panel import gmin_line  # noqa: E402


def test_the_build_is_path_and_stamp_reproducible() -> None:
    script = BUILD.read_text()
    assert '-ffile-prefix-map=$SRC=/usr/src/gmin' in script
    assert '-fdebug-prefix-map=$SRC=/usr/src/gmin' in script
    assert '-ffile-prefix-map=$WORK=/build/gmin' in script
    assert '-fdebug-prefix-map=$WORK=/build/gmin' in script
    assert 'realpath --relative-to="$PWD"' in script
    assert "SOURCE_DATE_EPOCH=1795057278" in script
    assert "export USER=builder" in script
    assert "export HOSTNAME=reproducible" in script
    assert "reproducible-os" in script
    assert "reproducible-arch" in script


def test_the_build_uses_file_identity_and_cleans_partial_downloads() -> None:
    script = BUILD.read_text()
    assert 'test "$LOCAL" -ef "$TARBALL"' in script
    assert "trap cleanup_partial EXIT" in script


def _mock_fetch(tmp_path: Path, fail_hf: bool = False) -> subprocess.CompletedProcess[str]:
    mock_bin = tmp_path / "bin"
    mock_bin.mkdir()
    curl = mock_bin / "curl"
    curl.write_text(
        """#!/usr/bin/env bash
printf '%s\n' "$*" >> "$MOCK_CURL_LOG"
if [[ ${MOCK_HF_FAIL:-0} == 1 && $* == *huggingface.co* ]]; then
  exit 22
fi
while [[ $# -gt 0 ]]; do
  if [[ $1 == -o ]]; then
    printf 'wrong archive\n' > "$2"
    exit 0
  fi
  shift
done
exit 2
"""
    )
    curl.chmod(0o755)
    work = tmp_path / "work"
    log = tmp_path / "curl.log"
    env = os.environ.copy()
    env["PATH"] = f"{mock_bin}:{env['PATH']}"
    env["MOCK_CURL_LOG"] = str(log)
    env["MOCK_HF_FAIL"] = "1" if fail_hf else "0"
    env["GMIN_PANEL_WORK"] = str(work)
    proc = subprocess.run(
        ["bash", str(BUILD)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    proc.curl_log = log.read_text()  # type: ignore[attr-defined]
    assert not list(work.glob("svn.tar.bz2.partial.*"))
    return proc


def test_fetch_uses_the_pinned_dataset_and_refuses_its_wrong_hash(tmp_path: Path) -> None:
    proc = _mock_fetch(tmp_path)
    assert proc.returncode == 1
    assert (
        "https://huggingface.co/datasets/HaoZeke/anneal-paper-data/resolve/"
        "2d639566b6e9a7243bfd485aa3cb9a904c915451/gmin/svn-20261119.tar.bz2"
        in proc.curl_log  # type: ignore[attr-defined]
    )
    assert "www-wales.ch.cam.ac.uk" not in proc.curl_log  # type: ignore[attr-defined]
    assert "tarball sha256 mismatch:" in proc.stderr


def test_fetch_falls_back_to_wales_after_dataset_failure(tmp_path: Path) -> None:
    proc = _mock_fetch(tmp_path, fail_hf=True)
    assert proc.returncode == 1
    assert "pinned dataset download failed" in proc.stderr
    assert "www-wales.ch.cam.ac.uk/svn.tar.bz2" in proc.curl_log  # type: ignore[attr-defined]
    assert "tarball sha256 mismatch:" in proc.stderr


def test_shared_pin_locks_concrete_snapshot_revision_and_tarball_digest() -> None:
    assert SNAPSHOT == "2026-11-19"
    assert REVISION == "9cbec1a446352bc9ef064bd2b1a5767194655919"
    assert (
        TARBALL_SHA256
        == "ec5730d5e27fd5c1ac142360278abc62bd3c7dbea8686c9a2dc9de817b58b776"
    )
    assert URL == "http://www-wales.ch.cam.ac.uk/svn.tar.bz2"
    shell = shell_assignments()
    assert "GMIN_PIN_SNAPSHOT=2026-11-19" in shell
    assert "GMIN_PIN_REVISION=9cbec1a446352bc9ef064bd2b1a5767194655919" in shell
    assert (
        "GMIN_PIN_TARBALL_SHA256="
        "ec5730d5e27fd5c1ac142360278abc62bd3c7dbea8686c9a2dc9de817b58b776"
    ) in shell


def test_every_gmin_builder_loads_the_shared_pin_and_build_key() -> None:
    builds = tuple((ROOT / "scripts").glob("**/build_gmin*.sh"))
    assert len(builds) == 6
    for build in builds:
        text = build.read_text()
        assert "gmin_pin.py" in text, build
        assert (
            "build-key" in text or 'build_gmin.sh"' in text
        ), f"{build} does not compute or delegate a shared build key"
        assert (
            "verify-tarball" in text
            or "build_gmin.sh" in text
            or "build_gmin_darby.sh" in text
        ), build


def test_h2h_patch_embeds_current_cap_module() -> None:
    cap_lines = (ROOT / "bench/lj104-lattice/v2/h2h_cap.f90").read_text().splitlines()
    patch_text = (ROOT / "bench/lj104-lattice/v2/h2h-gmin.patch").read_text()
    marker = "--- a/source/h2h_cap.f90\n+++ b/source/h2h_cap.f90\n"
    assert marker in patch_text
    after = patch_text.split(marker, 1)[1].splitlines()
    end = next(
        (idx for idx, line in enumerate(after) if line.startswith("--- ")),
        len(after),
    )
    embedded = [line[1:] for line in after[1:end] if line.startswith("+")]
    assert embedded == cap_lines


def test_compute_build_key_changes_with_every_input_and_option(tmp_path: Path) -> None:
    cap = tmp_path / "h2h_cap.f90"
    patch = tmp_path / "h2h-gmin.patch"
    cap.write_text("cap-v1\n")
    patch.write_text("patch-v1\n")
    base = compute_build_key(REVISION, TARBALL_SHA256, [cap, patch], ["FC=gfortran", "-DWITH_MPI=OFF"])

    assert base == compute_build_key(
        REVISION, TARBALL_SHA256, [cap, patch], ["FC=gfortran", "-DWITH_MPI=OFF"]
    )
    assert base != compute_build_key(
        "a" * 40, TARBALL_SHA256, [cap, patch], ["FC=gfortran", "-DWITH_MPI=OFF"]
    )
    assert base != compute_build_key(
        REVISION, "b" * 64, [cap, patch], ["FC=gfortran", "-DWITH_MPI=OFF"]
    )
    assert base != compute_build_key(
        REVISION, TARBALL_SHA256, [cap, patch], ["FC=gfortran", "-DWITH_MPI=ON"]
    )
    cap.write_text("cap-v2\n")
    after_cap = compute_build_key(
        REVISION, TARBALL_SHA256, [cap, patch], ["FC=gfortran", "-DWITH_MPI=OFF"]
    )
    assert after_cap != base
    patch.write_text("patch-v2\n")
    after_patch = compute_build_key(
        REVISION, TARBALL_SHA256, [cap, patch], ["FC=gfortran", "-DWITH_MPI=OFF"]
    )
    assert after_patch not in {base, after_cap}


def test_read_build_key_rejects_missing_or_mismatched_metadata(tmp_path: Path) -> None:
    meta = tmp_path / "gmin-source.txt"
    key_file = tmp_path / "gmin-build-key"
    valid = "c" * 64
    meta.write_text(f"revision={REVISION}\nsvnrev={REVISION}\n")
    key_file.write_text(f"{valid}\n")
    assert read_build_key(meta, key_file) == ""

    meta.write_text(f"revision={REVISION}\nbuild_key={valid}\n")
    assert read_build_key(meta, key_file) == valid

    key_file.write_text("d" * 64 + "\n")
    assert read_build_key(meta, key_file) == ""

    svnrev = tmp_path / "SVNREV"
    svnrev.write_text(f"{REVISION}\n")
    meta_missing_key = tmp_path / "gmin-source-no-key.txt"
    meta_missing_key.write_text(
        f"revision={REVISION}\nsvnrev={REVISION}\ntarball_sha256={TARBALL_SHA256}\n"
    )
    with pytest.raises(ValueError, match="build_key"):
        read_built_revision(svnrev, meta_missing_key)


def test_fake_built_svnrev_flows_into_code_revision(tmp_path: Path) -> None:
    svnrev = tmp_path / "SVNREV"
    svnrev.write_text(f"{REVISION}\n")
    revision = read_svnrev(svnrev)
    row = gmin_line(
        "h2h_row best=-1 wall_s=1 pot_s=0.5 charged=10 evals_to_hit=10",
        "m30r6",
        2000,
        400_000,
        -1.0,
        revision,
    )
    assert row["code_revision"] == REVISION


@pytest.mark.parametrize("how", ["env", "flag"])
def test_a_local_tarball_with_the_wrong_sha256_is_refused(tmp_path: Path, how: str) -> None:
    bad = tmp_path / "svn.tar.bz2"
    bad.write_bytes(b"not the pinned snapshot\n")
    work = tmp_path / "work"
    env = os.environ.copy()
    env["GMIN_PANEL_WORK"] = str(work)
    env.pop("GMIN_TARBALL", None)
    command = ["bash", str(BUILD)]
    if how == "env":
        env["GMIN_TARBALL"] = str(bad)
    else:
        command += ["--tarball", str(bad)]
    proc = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 1
    assert "tarball sha256 mismatch:" in proc.stderr
    assert "ec5730d5e27fd5c1ac142360278abc62bd3c7dbea8686c9a2dc9de817b58b776" in proc.stderr
    assert not work.exists()


def _make_builder_sandbox(tmp_path: Path) -> tuple[Path, Path, dict[str, str], Path]:
    repo = tmp_path / "repo"
    for rel in (
        "scripts/gmin_pin.py",
        "scripts/gmin_panel/build_gmin.sh",
        "scripts/gmin_panel/enter_bench.sh",
        "scripts/gmin_panel/enter_losses2.sh",
        "scripts/gmin_h2h/build_gmin.sh",
        "scripts/covalent_h2h/build_gmin.sh",
        "scripts/covalent_h2h/build_gmin_tersoff.sh",
        "scripts/covalent_h2h/sw-timer.patch",
        "scripts/covalent_h2h/tersoff_userpot.f90",
        "scripts/morse_h2h/morse-timer.patch",
        "scripts/metal_h2h/build_gmin_darby.sh",
        "scripts/metal_h2h/build_gmin_sc.sh",
        "bench/lj104-lattice/v2/h2h_cap.f90",
        "bench/lj104-lattice/v2/h2h-gmin.patch",
        "bench/metal-cluster-h2h/gmin-bgupta.patch",
        "bench/metal-cluster-h2h/gmin-sc-time.patch",
    ):
        dst = repo / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dst)

    tree = tmp_path / "tar-src"
    for rel, content in (
        ("wales/GMIN/source/SVNREV", f"{REVISION}\n"),
        ("wales/GMIN/source/SW.f90", "SUBROUTINE SWTWO\nEND SUBROUTINE SWTWO\n"),
        ("wales/GMIN/source/dummy_userpot.f90", "SUBROUTINE USERPOT\nEND SUBROUTINE USERPOT\n"),
        ("wales/CMakeModules/placeholder.cmake", "# cmake\n"),
        ("wales/INTERFACES/placeholder.txt", "interfaces\n"),
        ("wales/SCRIPTS/all/placeholder.txt", "scripts\n"),
        ("wales/HiRE/hire_interface.F90", "! hire\n"),
    ):
        target = tree / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)

    tarball = tmp_path / "svn.tar.bz2"
    with tarfile.open(tarball, "w:bz2") as archive:
        archive.add(tree / "wales", arcname="./wales")
    digest = hashlib.sha256(tarball.read_bytes()).hexdigest()

    pin_path = repo / "scripts/gmin_pin.py"
    pin_path.write_text(
        pin_path.read_text().replace(TARBALL_SHA256, digest, 1)
    )

    stubs = tmp_path / "stubs"
    stubs.mkdir()
    counter = tmp_path / "build-count.txt"
    counter.write_text("0\n")

    (stubs / "gfortran").write_text(
        "#!/usr/bin/env bash\n"
        'echo "${FAKE_GFORTRAN_VER:-13.3.0}"\n'
    )
    (stubs / "patch").write_text(
        "#!/usr/bin/env python3\n"
        "import pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "dest = pathlib.Path(args[args.index('-d') + 1])\n"
        "data = sys.stdin.read()\n"
        "log = dest / 'applied-patches.log'\n"
        "with log.open('a') as handle:\n"
        "    handle.write(data + '\\n===\\n')\n"
        "if 'SW.f90' in data:\n"
        "    sw = dest / 'source/SW.f90'\n"
        "    sw.write_text(sw.read_text() + '! H2H_POT_ENTER\\n')\n"
    )
    (stubs / "cmake").write_text(
        "#!/usr/bin/env python3\n"
        "import os, pathlib, sys\n"
        "vars_to_log = ('FC', 'CC', 'CXX', 'FFLAGS', 'FCFLAGS', 'CFLAGS', 'CXXFLAGS', 'CPPFLAGS', 'LDFLAGS')\n"
        "header = ''.join(f'{k}={os.environ.get(k, \"\")}\\n' for k in vars_to_log)\n"
        "pathlib.Path('cmake-Record.txt').write_text(\n"
        "    header + '\\n'.join(sys.argv[1:]) + '\\n'\n"
        ")\n"
    )
    (stubs / "make").write_text(
        f"#!/usr/bin/env python3\n"
        f"import hashlib, pathlib\n"
        f"count_path = pathlib.Path({str(counter)!r})\n"
        f"n = int(count_path.read_text().strip()) + 1\n"
        f"count_path.write_text(f'{{n}}\\n')\n"
        f"src = pathlib.Path('../../source')\n"
        f"cap = (src / 'h2h_cap.f90').read_bytes()\n"
        f"patches = (src.parent / 'applied-patches.log').read_bytes() if (src.parent / 'applied-patches.log').is_file() else b''\n"
        f"userpot = (src / 'dummy_userpot.f90').read_bytes()\n"
        f"cmake_rec = pathlib.Path('cmake-Record.txt').read_bytes()\n"
        f"h = hashlib.sha256(cap + b'|' + patches + b'|' + userpot + b'|' + cmake_rec).hexdigest()\n"
        f"gmin = pathlib.Path('GMIN')\n"
        f"gmin.write_text('#!/usr/bin/env bash\\n# build=' + str(n) + ' sig=' + h + '\\n')\n"
        f"gmin.chmod(0o755)\n"
    )
    fake_blas = stubs / "libopenblas.so.0"
    fake_blas.write_bytes(b"fake-openblas-v1\n")
    (stubs / "ldd").write_text(
        "#!/usr/bin/env bash\n"
        f'blas="${{FAKE_BLAS_LIB:-{fake_blas}}}"\n'
        "printf '\\tlibopenblas.so.0 => %s (0x0)\\n' \"$blas\"\n"
    )
    for tool in ("gfortran", "patch", "cmake", "make", "ldd"):
        (stubs / tool).chmod(0o755)

    env = os.environ.copy()
    for flag_var in ("FFLAGS", "FCFLAGS", "CFLAGS", "CXXFLAGS", "CPPFLAGS", "LDFLAGS"):
        env.pop(flag_var, None)
    env["PATH"] = f"{stubs}:{env['PATH']}"
    env["GMIN_TARBALL"] = str(tarball)
    return repo, tarball, env, counter


@pytest.mark.parametrize(
    ("script_rel", "work_var", "input_rel", "binary_name", "needs_lib"),
    [
        ("scripts/gmin_panel/build_gmin.sh", "GMIN_PANEL_WORK", "bench/lj104-lattice/v2/h2h_cap.f90", "GMIN", False),
        ("scripts/gmin_h2h/build_gmin.sh", "GMIN_H2H_WORK", "bench/lj104-lattice/v2/h2h-gmin.patch", "GMIN", False),
        ("scripts/metal_h2h/build_gmin_darby.sh", "GMIN_DARBY_WORK", "bench/lj104-lattice/v2/h2h_cap.f90", "GMIN", False),
        ("scripts/metal_h2h/build_gmin_sc.sh", "GMIN_SC_WORK", "bench/metal-cluster-h2h/gmin-sc-time.patch", "GMIN", False),
        ("scripts/covalent_h2h/build_gmin_tersoff.sh", "GMIN_H2H_WORK", "bench/lj104-lattice/v2/h2h_cap.f90", "GMIN-tersoff", True),
    ],
)
def test_every_gmin_builder_rebuilds_when_inputs_or_options_change_under_same_svnrev(
    tmp_path: Path,
    script_rel: str,
    work_var: str,
    input_rel: str,
    binary_name: str,
    needs_lib: bool,
) -> None:
    repo, _tarball, base_env, counter = _make_builder_sandbox(tmp_path)
    work = tmp_path / "work"
    env = dict(base_env)
    env[work_var] = str(work)
    if script_rel == "scripts/metal_h2h/build_gmin_sc.sh":
        env["GMIN_DARBY_WORK"] = str(tmp_path / "darby-work")
    lib = tmp_path / "librgpot_covalent.so"
    lib.write_bytes(b"fake-rgpot-v1\n")

    cmd = ["bash", str(repo / script_rel)]
    if needs_lib:
        cmd.append(str(lib))

    subprocess.run(cmd, cwd=repo, env=env, check=True)
    binary = work / "bin" / binary_name
    first_text = binary.read_text()
    first_count = int(counter.read_text().strip())
    assert first_count >= 1

    # Identical inputs and options reuse the cached build.
    subprocess.run(cmd, cwd=repo, env=env, check=True)
    assert int(counter.read_text().strip()) == first_count
    assert binary.read_text() == first_text

    # Mutating h2h_cap.f90 / h2h-gmin.patch without bumping SVNREV forces a rebuild.
    touched = repo / input_rel
    touched.write_text(touched.read_text() + "\n! modified under same SVNREV\n")
    subprocess.run(cmd, cwd=repo, env=env, check=True)
    second_text = binary.read_text()
    second_count = int(counter.read_text().strip())
    assert second_count > first_count
    assert second_text != first_text

    # Changing compiler/build options without changing files also forces a rebuild.
    opt_env = dict(env, FAKE_GFORTRAN_VER="14.1.0")
    subprocess.run(cmd, cwd=repo, env=opt_env, check=True)
    third_count = int(counter.read_text().strip())
    assert third_count > second_count
    assert binary.read_text() != second_text


@pytest.mark.parametrize(
    ("script_rel", "work_var", "meta_name", "key_name", "binary_name", "needs_lib"),
    [
        ("scripts/gmin_panel/build_gmin.sh", "GMIN_PANEL_WORK", "gmin-source.txt", "gmin-build-key", "GMIN", False),
        ("scripts/gmin_h2h/build_gmin.sh", "GMIN_H2H_WORK", "gmin-source.txt", "gmin-build-key", "GMIN", False),
        ("scripts/covalent_h2h/build_gmin.sh", "GMIN_H2H_WORK", "gmin-source.txt", "gmin-build-key", "GMIN", False),
        ("scripts/covalent_h2h/build_gmin_tersoff.sh", "GMIN_H2H_WORK", "gmin-tersoff-source.txt", "gmin-tersoff-build-key", "GMIN-tersoff", True),
        ("scripts/metal_h2h/build_gmin_darby.sh", "GMIN_DARBY_WORK", "gmin-source.txt", "gmin-build-key", "GMIN", False),
        ("scripts/metal_h2h/build_gmin_sc.sh", "GMIN_SC_WORK", "gmin-source.txt", "gmin-build-key", "GMIN", False),
    ],
)
def test_every_gmin_builder_keys_on_inherited_compiler_and_linker_flags(
    tmp_path: Path,
    script_rel: str,
    work_var: str,
    meta_name: str,
    key_name: str,
    binary_name: str,
    needs_lib: bool,
) -> None:
    repo, _tarball, base_env, counter = _make_builder_sandbox(tmp_path)
    work = tmp_path / "work"
    env = dict(base_env)
    env[work_var] = str(work)
    if script_rel == "scripts/metal_h2h/build_gmin_sc.sh":
        env["GMIN_DARBY_WORK"] = str(tmp_path / "darby-work")
    lib = tmp_path / "librgpot_covalent.so"
    lib.write_bytes(b"fake-rgpot-v1\n")

    cmd = ["bash", str(repo / script_rel)]
    if needs_lib:
        cmd.append(str(lib))

    subprocess.run(cmd, cwd=repo, env=env, check=True)
    binary = work / "bin" / binary_name
    seen_keys = {read_build_key(work / meta_name, work / key_name)}
    assert "" not in seen_keys
    seen_binaries = {binary.read_text()}
    prev_count = int(counter.read_text().strip())

    for flag_var, flag_val in (
        ("FFLAGS", "-O3 -ffree-line-length-none"),
        ("CFLAGS", "-O2 -fno-omit-frame-pointer"),
        ("CXXFLAGS", "-O2 -fno-exceptions"),
        ("LDFLAGS", "-Wl,--as-needed"),
    ):
        flagged_env = dict(env)
        flagged_env[flag_var] = flag_val
        subprocess.run(cmd, cwd=repo, env=flagged_env, check=True)
        new_key = read_build_key(work / meta_name, work / key_name)
        assert new_key and new_key not in seen_keys, f"{script_rel} ignored {flag_var}"
        seen_keys.add(new_key)

        new_count = int(counter.read_text().strip())
        assert new_count > prev_count, f"{script_rel} did not rebuild on {flag_var}"
        prev_count = new_count

        new_bin = binary.read_text()
        assert new_bin not in seen_binaries, f"{script_rel} binary unchanged on {flag_var}"
        seen_binaries.add(new_bin)

        # Re-running with the same flag value reuses the cached build.
        subprocess.run(cmd, cwd=repo, env=flagged_env, check=True)
        assert int(counter.read_text().strip()) == prev_count
        assert read_build_key(work / meta_name, work / key_name) == new_key


def test_gmin_panel_builder_replaces_stale_pre_build_key_tree(tmp_path: Path) -> None:
    repo, _tarball, base_env, counter = _make_builder_sandbox(tmp_path)
    work = tmp_path / "panel-work"
    stale_src = work / "gmin-src" / "wales" / "GMIN" / "source"
    stale_src.mkdir(parents=True)
    (stale_src / "SVNREV").write_text(f"{REVISION}\n")
    (stale_src / "h2h_cap.f90").write_text("! stale develop cap\n")
    (work / "bin").mkdir(parents=True)
    stale_bin = work / "bin" / "GMIN"
    stale_bin.write_text("#!/usr/bin/env bash\n# stale develop binary\n")
    stale_bin.chmod(0o755)
    (work / "gmin-source.txt").write_text(
        f"revision={REVISION}\nsvnrev={REVISION}\ntarball_sha256=legacy\n"
    )

    env = dict(base_env, GMIN_PANEL_WORK=str(work))
    subprocess.run(["bash", str(repo / "scripts/gmin_panel/build_gmin.sh")], cwd=repo, env=env, check=True)
    assert int(counter.read_text().strip()) == 1
    assert "stale develop binary" not in stale_bin.read_text()
    assert (stale_src / "h2h_cap.f90").read_text() == (
        repo / "bench/lj104-lattice/v2/h2h_cap.f90"
    ).read_text()
    assert re.search(r"^build_key=[0-9a-f]{64}$", (work / "gmin-source.txt").read_text(), re.M)


def test_gmin_panel_entry_scripts_pass_extracted_gmin_src_svnrev(tmp_path: Path) -> None:
    repo, _tarball, base_env, _counter = _make_builder_sandbox(tmp_path)
    work = tmp_path / "panel-work"
    env = dict(base_env, GMIN_PANEL_WORK=str(work))
    subprocess.run(["bash", str(repo / "scripts/gmin_panel/build_gmin.sh")], cwd=repo, env=env, check=True)

    for script_name, var_name in (
        ("enter_bench.sh", "$WORK"),
        ("enter_losses2.sh", "$OUT"),
    ):
        text = (ROOT / "scripts/gmin_panel" / script_name).read_text()
        matches = re.findall(r"--svnrev\s+(\S+)", text)
        assert len(matches) == 1, (script_name, matches)
        raw_arg = matches[0]
        assert raw_arg.startswith(f"{var_name}/"), (script_name, raw_arg)
        resolved = Path(raw_arg.replace(var_name, str(work), 1))
        assert resolved.is_file(), f"{script_name} points at missing {resolved}"
        assert read_svnrev(resolved) == REVISION


def test_default_source_metadata_resolves_to_existing_file_across_built_trees(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gmin_pin

    repo, tarball, base_env, _counter = _make_builder_sandbox(tmp_path)
    monkeypatch.setattr(
        gmin_pin,
        "TARBALL_SHA256",
        hashlib.sha256(tarball.read_bytes()).hexdigest(),
    )
    h2h_work = tmp_path / "gmin-h2h"
    panel_work = tmp_path / "gmin-panel"
    subprocess.run(
        ["bash", str(repo / "scripts/gmin_h2h/build_gmin.sh")],
        cwd=repo,
        env=dict(base_env, GMIN_H2H_WORK=str(h2h_work)),
        check=True,
    )
    subprocess.run(
        ["bash", str(repo / "scripts/gmin_panel/build_gmin.sh")],
        cwd=repo,
        env=dict(base_env, GMIN_PANEL_WORK=str(panel_work)),
        check=True,
    )

    for work, extract_dir in ((h2h_work, "src"), (panel_work, "gmin-src")):
        svnrev = work / extract_dir / "wales" / "GMIN" / "source" / "SVNREV"
        assert svnrev.is_file()
        resolved = default_source_metadata(svnrev)
        assert resolved == work / "gmin-source.txt"
        assert resolved.is_file()
        rev, key = read_built_provenance(svnrev, resolved)
        assert rev == REVISION
        assert len(key) == 64

    with pytest.raises(ValueError, match="cannot derive gmin-source\\.txt"):
        default_source_metadata(tmp_path / "flat" / "SVNREV")


def test_build_gmin_sc_records_cap_patches_compilers_flags_and_binary_sha256(
    tmp_path: Path,
) -> None:
    repo, _tarball, base_env, _counter = _make_builder_sandbox(tmp_path)
    sc_work = tmp_path / "sc-work"
    darby_work = tmp_path / "darby-work"
    env = dict(
        base_env,
        GMIN_SC_WORK=str(sc_work),
        GMIN_DARBY_WORK=str(darby_work),
        CC="clang-stub",
        CXX="clang++-stub",
        FFLAGS="-O3",
        FCFLAGS="-ffree-line-length-none",
        CFLAGS="-O2",
        CXXFLAGS="-O2 -fno-rtti",
        CPPFLAGS="-DNDEBUG",
        LDFLAGS="-Wl,--as-needed",
    )
    subprocess.run(
        ["bash", str(repo / "scripts/metal_h2h/build_gmin_sc.sh")],
        cwd=repo,
        env=env,
        check=True,
    )
    note_lines = (sc_work / "gmin-source.txt").read_text().splitlines()
    for rel_key, rel_path in (
        ("cap", "bench/lj104-lattice/v2/h2h_cap.f90"),
        ("patch", "bench/lj104-lattice/v2/h2h-gmin.patch"),
        ("patch", "bench/metal-cluster-h2h/gmin-bgupta.patch"),
        ("patch", "bench/metal-cluster-h2h/gmin-sc-time.patch"),
    ):
        digest = hashlib.sha256((repo / rel_path).read_bytes()).hexdigest()
        assert f"{rel_key}={rel_path} {digest}" in note_lines

    bin_digest = hashlib.sha256((sc_work / "bin" / "GMIN").read_bytes()).hexdigest()
    for expected_line in (
        "fc=gfortran",
        "cc=clang-stub",
        "cxx=clang++-stub",
        "fflags=-O3",
        "fcflags=-ffree-line-length-none",
        "cflags=-O2",
        "cxxflags=-O2 -fno-rtti",
        "cppflags=-DNDEBUG",
        "ldflags=-Wl,--as-needed",
        f"binary_sha256={bin_digest}",
    ):
        assert expected_line in note_lines


def test_build_gmin_sc_key_follows_the_discovered_blas(tmp_path: Path) -> None:
    repo, _tarball, base_env, counter = _make_builder_sandbox(tmp_path)
    script = repo / "scripts/metal_h2h/build_gmin_sc.sh"
    blas_a = tmp_path / "blas-a" / "libopenblas.so.0"
    blas_b = tmp_path / "blas-b" / "libopenblas.so.0"
    blas_a_new = tmp_path / "blas-a-new" / "libopenblas.so.0"
    for path, content in (
        (blas_a, b"openblas-0.3.26\n"),
        (blas_b, b"openblas-0.3.26\n"),
        (blas_a_new, b"openblas-0.3.27\n"),
    ):
        path.parent.mkdir()
        path.write_bytes(content)

    def build(work: Path, blas: Path) -> str:
        env = dict(
            base_env,
            GMIN_SC_WORK=str(work),
            GMIN_DARBY_WORK=str(tmp_path / "darby-work"),
            FAKE_BLAS_LIB=str(blas),
        )
        subprocess.run(["bash", str(script)], cwd=repo, env=env, check=True)
        key = read_build_key(work / "gmin-source.txt", work / "gmin-build-key")
        assert key
        return key

    key_a = build(tmp_path / "work-a", blas_a)
    assert build(tmp_path / "work-a-again", blas_a) == key_a

    # A different library path with identical bytes is a different BLAS.
    assert build(tmp_path / "work-b", blas_b) != key_a

    # Another library at the same path is a different BLAS too.
    work = tmp_path / "work-shared"
    shared = tmp_path / "shared" / "libopenblas.so.0"
    shared.parent.mkdir()
    shared.write_bytes(blas_a.read_bytes())
    shared_key = build(work, shared)
    rebuilds = int(counter.read_text().strip())
    assert build(work, shared) == shared_key
    assert int(counter.read_text().strip()) == rebuilds
    shared.write_bytes(blas_a_new.read_bytes())
    assert build(work, shared) != shared_key
    assert int(counter.read_text().strip()) > rebuilds

    note = (work / "gmin-source.txt").read_text().splitlines()
    new_sha = hashlib.sha256(blas_a_new.read_bytes()).hexdigest()
    assert f"blas={shared}" in note
    assert f"blas_sha256={new_sha}" in note


@pytest.mark.parametrize(
    ("script_rel", "work_var", "needs_lib"),
    [
        ("scripts/gmin_panel/build_gmin.sh", "GMIN_PANEL_WORK", False),
        ("scripts/gmin_h2h/build_gmin.sh", "GMIN_H2H_WORK", False),
        ("scripts/metal_h2h/build_gmin_darby.sh", "GMIN_DARBY_WORK", False),
        ("scripts/metal_h2h/build_gmin_sc.sh", "GMIN_SC_WORK", False),
        ("scripts/covalent_h2h/build_gmin_tersoff.sh", "GMIN_H2H_WORK", True),
    ],
)
def test_gmin_builders_work_without_gnu_sha256sum_or_nproc(
    tmp_path: Path, script_rel: str, work_var: str, needs_lib: bool
) -> None:
    repo, _tarball, base_env, _counter = _make_builder_sandbox(tmp_path)
    # Build a PATH without sha256sum or nproc to exercise the macOS fallbacks.
    filtered = tmp_path / "no-gnu-bin"
    filtered.mkdir()
    stubs_dir = Path(base_env["PATH"].split(os.pathsep)[0])
    for name in (
        "awk",
        "bash",
        "bzip2",
        "chmod",
        "cp",
        "dirname",
        "getconf",
        "grep",
        "mkdir",
        "mktemp",
        "mv",
        "paste",
        "python3",
        "readlink",
        "realpath",
        "rm",
        "sh",
        "shasum",
        "sysctl",
        "tar",
    ):
        found = shutil.which(name)
        if found is not None:
            (filtered / name).symlink_to(found)
    env = dict(base_env)
    env["PATH"] = f"{stubs_dir}{os.pathsep}{filtered}"
    work = tmp_path / "work"
    env[work_var] = str(work)
    if script_rel == "scripts/metal_h2h/build_gmin_sc.sh":
        env["GMIN_DARBY_WORK"] = str(tmp_path / "darby-work")
    cmd = ["bash", str(repo / script_rel)]
    if needs_lib:
        lib = tmp_path / "librgpot_covalent.so"
        lib.write_bytes(b"fake-rgpot\n")
        cmd.append(str(lib))
    subprocess.run(cmd, cwd=repo, env=env, check=True)
    assert any((work / "bin").iterdir())
