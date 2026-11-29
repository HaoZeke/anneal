#!/usr/bin/env python3
# Copyright (c) anneal developers
"""Behavior tests for the paper scripts that do not need a campaign run."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import io
import json
import os
import runpy
import shutil
import subprocess
import sys
import tarfile
import textwrap
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts"))

import check_cuh2_blobs
import coverage_receipts
import extract_water_logs
import figure_provenance
import hexamer_numbers
import hq_sci_tally
import lockfile_delta
import revision_reach
import replay_v127
import system_visuals
import toc_graphic
import watch_crest_steps
import write_figure_provenance_v128

RUSTUP_PROBE_TIMEOUT = 5.0


def has_coverage_toolchains() -> bool:
    rustup = shutil.which("rustup")
    if rustup is None:
        return False
    try:
        found = [
            subprocess.run(
                [rustup, "run", toolchain, "rustc", "-V"],
                capture_output=True,
                check=False,
                timeout=RUSTUP_PROBE_TIMEOUT,
            ).returncode == 0
            for toolchain in coverage_receipts.COVERAGE_TOOLCHAINS
        ]
    except (OSError, subprocess.TimeoutExpired):
        return False
    return all(found)


def figure_dependencies_skip_reason() -> str | None:
    missing: list[str] = []
    if importlib.util.find_spec("matplotlib") is None:
        missing.append("matplotlib")
    if importlib.util.find_spec("chemparseplot") is None:
        missing.append(f"chemparseplot=={system_visuals.CHEMPARSEPLOT}")
    else:
        try:
            installed = version("chemparseplot")
        except PackageNotFoundError:
            missing.append(
                f"chemparseplot=={system_visuals.CHEMPARSEPLOT} (metadata missing)"
            )
        else:
            if installed != system_visuals.CHEMPARSEPLOT:
                missing.append(
                    f"chemparseplot=={system_visuals.CHEMPARSEPLOT} (found {installed})"
                )
    if not missing:
        return None
    return "requires " + " and ".join(missing)


HAS_COVERAGE_TOOLCHAINS = has_coverage_toolchains()
FIGURE_DEPENDENCIES_SKIP_REASON = figure_dependencies_skip_reason()


def test_toc_graphic_writes_a_pdf(tmp_path: Path) -> None:
    body = toc_graphic.stream()
    assert b"potential" in body and b"hop" in body and b"bank" not in body
    raw = toc_graphic.pdf(body)
    assert raw.startswith(b"%PDF-1.4\n")
    assert b"%%EOF\n" in raw
    dest = tmp_path / "slot" / "toc.pdf"
    toc_graphic.main([str(dest)])
    assert dest.read_bytes() == raw


def test_extract_water_logs_round_trip(tmp_path: Path) -> None:
    payload = b"seed line\n"
    archive = tmp_path / "logs.tar"
    with tarfile.open(archive, "w") as packed:
        info = tarfile.TarInfo("dir")
        info.type = tarfile.DIRTYPE
        packed.addfile(info)
        info = tarfile.TarInfo("nested/a.txt")
        info.size = len(payload)
        packed.addfile(info, io.BytesIO(payload))
    digest = hashlib.sha256(payload).hexdigest()
    table = tmp_path / "map.txt"
    table.write_text(
        "member original_sha256 new_sha256\n"
        f"nested/a.txt abc {digest}\n"
    )
    dest = tmp_path / "out"
    old = sys.argv
    sys.argv = ["extract", str(archive), str(table), str(dest)]
    try:
        extract_water_logs.main()
    finally:
        sys.argv = old
    assert (dest / "nested" / "a.txt").read_bytes() == payload


def test_extract_water_logs_rejects_a_bad_call(tmp_path: Path) -> None:
    old = sys.argv
    sys.argv = ["extract"]
    try:
        with pytest.raises(SystemExit, match="usage"):
            extract_water_logs.main()
    finally:
        sys.argv = old
    missing = tmp_path / "nope.tar"
    sys.argv = ["extract", str(missing), "map", "dest"]
    try:
        with pytest.raises(SystemExit, match="missing archive"):
            extract_water_logs.main()
    finally:
        sys.argv = old
    archive = tmp_path / "one.tar"
    with tarfile.open(archive, "w") as packed:
        info = tarfile.TarInfo("a.txt")
        info.size = 1
        packed.addfile(info, io.BytesIO(b"x"))
    table = tmp_path / "map.txt"
    table.write_text("a.txt old deadbeef\n")
    sys.argv = ["extract", str(archive), str(table), str(tmp_path / "out")]
    try:
        with pytest.raises(SystemExit, match="sha mismatch"):
            extract_water_logs.main()
    finally:
        sys.argv = old


def test_lockfile_blocks_and_a_real_diff(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert lockfile_delta.minor("1.2.3+git") == ("1", "2")
    assert lockfile_delta.minor("9") == ("9", "0")
    pairs, names = lockfile_delta.blocks(
        "[[package]]\nname = \"solo\"\nversion = \"1.0.0\"\n"
    )
    assert pairs == [("solo", "1.0.0")]
    assert "solo" in names
    old = textwrap.dedent(
        """\
        [[package]]
        name = "gone"
        version = "1.0.0"

        [[package]]
        name = "moved"
        version = "1.0.0"

        [[package]]
        name = "partial"
        version = "1.0.0"

        [[package]]
        name = "partial"
        version = "1.2.0"

        [[package]]
        name = "stay"
        version = "1.0.0"
        """
    )
    new = textwrap.dedent(
        """\
        [[package]]
        name = "moved"
        version = "2.0.0"

        [[package]]
        name = "partial"
        version = "1.2.0"

        [[package]]
        name = "stay"
        version = "1.0.0"

        [[package]]
        name = "added"
        version = "3.1.0"
        """
    )
    _git_repo(tmp_path, old, new)
    monkeypatch.chdir(tmp_path)
    old_rev = subprocess.check_output(["git", "rev-parse", "HEAD~1"], text=True).strip()
    new_rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    old_argv = sys.argv
    sys.argv = ["lock", old_rev, new_rev]
    buf = io.StringIO()
    monkeypatch.setattr(sys, "stdout", buf)
    try:
        lockfile_delta.main()
    finally:
        sys.argv = old_argv
    text = buf.getvalue()
    assert "packages_leave 1" in text
    assert "leave gone 1.0.0" in text
    assert "minor moved 1.0.0 2.0.0" in text
    assert "drop partial 1.0.0 stays 1.2.0" in text
    assert "diff_check ok" in text
    sys.argv = ["lock"]
    try:
        with pytest.raises(SystemExit, match="usage"):
            lockfile_delta.main()
    finally:
        sys.argv = old_argv


def test_figure_records_mark_absence_and_equality(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = tmp_path / "one.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    tip = figure_provenance.blob(pdf)
    assert revision_reach.is_full_sha(tip)

    def fake_git(*args: str) -> subprocess.CompletedProcess[str]:
        if args[0] == "hash-object":
            return subprocess.CompletedProcess(args, 0, tip + "\n", "")
        if args[:2] == ("rev-parse", "--verify"):
            name = args[2].rsplit("/", 1)[-1]
            if name == "one.pdf":
                return subprocess.CompletedProcess(args, 0, tip + "\n", "")
            return subprocess.CompletedProcess(args, 1, "", "missing")
        return subprocess.CompletedProcess(args, 1, "", "no")

    monkeypatch.setattr(figure_provenance, "git", fake_git)
    text = figure_provenance.records(tmp_path, "abcdef")
    assert "one.pdf" in text and "equal True" in text
    other = tmp_path / "two.png"
    other.write_bytes(b"png")
    text = figure_provenance.records(tmp_path, "abcdef")
    assert "two.png" in text and "main absent" in text
    monkeypatch.setattr(
        figure_provenance,
        "git",
        lambda *args: subprocess.CompletedProcess(args, 1, "", "boom"),
    )
    with pytest.raises(SystemExit, match="boom"):
        figure_provenance.blob(pdf)
    buf = io.StringIO()
    monkeypatch.setattr(sys, "stdout", buf)
    monkeypatch.setattr(figure_provenance, "git", fake_git)
    assert figure_provenance.main([str(tmp_path), "abcdef"]) == 0
    assert "one.pdf" in buf.getvalue()


def test_tally_covers_hits_misses_and_missing(tmp_path: Path) -> None:
    hexamer = tmp_path / "hex"
    copper = tmp_path / "cu"
    hexamer.mkdir()
    copper.mkdir()
    for index in range(8):
        token = "inf" if index == 3 else f"-{1 + index * 0.001:.3f}"
        (hexamer / f"h2o6_rec_{index}.txt").write_text(f"seed {index}: best {token} eV\n")
        (hexamer / f"h2o6_rec_{index}.out").write_text(
            f"seed {index}: best {token} eV\n"
        )
    for index in range(8):
        if index == 7:
            token = "inf"
        elif index == 6:
            token = "-415.000000"
        else:
            token = "-415.971500"
        (copper / f"cuh2_fcc_rec_{index}.out").write_text(
            f"seed {index}: best {token} eV\n"
        )
    text = hq_sci_tally.tally(hexamer, copper)
    assert "hexamer hq_sci_h2o6" in text
    assert "hit=False" in text
    assert "gap_to_reference 0" in text
    assert "set_relative_0.01" in text
    assert hq_sci_tally.main([str(hexamer), str(copper)]) == 0
    empty = tmp_path / "empty"
    empty.mkdir()
    for index in range(8):
        (empty / f"h2o6_rec_{index}.out").write_text(f"seed {index}: best inf eV\n")
    with pytest.raises(SystemExit, match="no finite best"):
        hq_sci_tally.block(empty, "h2o6_rec", "hex")
    (tmp_path / "note.txt").write_text("nothing\n")
    with pytest.raises(SystemExit, match="no best line"):
        hq_sci_tally.best_token(tmp_path / "note.txt")
    with pytest.raises(SystemExit, match="missing"):
        hq_sci_tally.seed_file(empty, "absent", 0)


@pytest.mark.skipif(
    not HAS_COVERAGE_TOOLCHAINS,
    reason=(
        "requires rustup toolchains "
        + ", ".join(coverage_receipts.COVERAGE_TOOLCHAINS)
    ),
)
def test_coverage_receipt_writes_both_toolchains(tmp_path: Path) -> None:
    lines = {
        "data": [
            {
                "files": [
                    {
                        "filename": "src/methods/rigid_quench.rs",
                        "summary": {
                            "totals": {
                                "lines": {"covered": 10, "count": 10},
                                "regions": {"covered": 8, "count": 8},
                                "branches": {"covered": 0, "count": 0},
                            }
                        },
                    }
                ]
            }
        ]
    }
    branches = json.loads(json.dumps(lines))
    branches["data"][0]["files"][0]["summary"]["totals"]["lines"] = {
        "covered": 9,
        "count": 10,
    }
    branches["data"][0]["files"][0]["summary"]["totals"]["branches"] = {
        "covered": 3,
        "count": 4,
    }
    line_path = tmp_path / "lines.json"
    branch_path = tmp_path / "branches.json"
    line_path.write_text(json.dumps(lines))
    branch_path.write_text(json.dumps(branches))
    listed = tmp_path / "files.txt"
    listed.write_text("src/methods/rigid_quench.rs\nmissing.rs\n")
    out = tmp_path / "out"
    assert coverage_receipts.main([str(line_path), str(branch_path), str(out), str(listed)]) == 0
    text = (out / "src__methods__rigid_quench.rs.txt").read_text()
    assert "lines_188 10/10 100.00" in text
    assert "branches 3/4 75.00" in text
    assert "line_gap_reason" in text
    for key, toolchain, tool in (
        ("rustc_188", "1.88.0", "rustc"),
        ("cargo_188", "1.88.0", "cargo"),
        ("rustc_nightly", "nightly-2026-11-01", "rustc"),
        ("cargo_nightly", "nightly-2026-11-01", "cargo"),
    ):
        reported = subprocess.check_output(["rustup", "run", toolchain, tool, "-V"], text=True).strip()
        assert f"{key} {reported}" in text.splitlines()
    assert "rustc_188 rustc 1.88.0 (" in text
    assert (out / "missing.rs.txt").read_text().count("absent") >= 2
    with pytest.raises(SystemExit, match="usage"):
        coverage_receipts.main([])


def test_coverage_toolchains_reads_receipt_pins(tmp_path: Path) -> None:
    script = HERE / "coverage_toolchains.sh"
    body = script.read_text()
    for token in (
        coverage_receipts.PINNED_TOOLCHAIN,
        coverage_receipts.NIGHTLY_TOOLCHAIN,
        coverage_receipts.BRANCH_FLAG,
    ):
        assert token not in body

    stub_bin = tmp_path / "bin"
    stub_bin.mkdir()
    log = tmp_path / "calls.log"
    rustup = stub_bin / "rustup"
    rustup.write_text(
        "#!/bin/sh\n"
        f'printf "rustup %s\\n" "$*" >> "{log}"\n'
        'printf "stub %s\\n" "$*"\n'
    )
    rustup.chmod(0o755)
    cargo = stub_bin / "cargo"
    cargo.write_text(
        "#!/bin/sh\n"
        f'printf "cargo %s %s\\n" "$RUSTUP_TOOLCHAIN" "$*" >> "{log}"\n'
    )
    cargo.chmod(0o755)

    env = os.environ.copy()
    env["PATH"] = f"{stub_bin}:{env.get('PATH', '')}"

    out = tmp_path / "cov.json"
    lines_run = subprocess.run(
        ["sh", str(script), "lines", str(out), "--lib"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert f"rustc_188 stub run {coverage_receipts.PINNED_TOOLCHAIN} rustc -V" in lines_run.stdout
    assert f"rustc_nightly stub run {coverage_receipts.NIGHTLY_TOOLCHAIN} rustc -V" in lines_run.stdout

    branches_run = subprocess.run(
        ["sh", str(script), "branches", str(out), "--lib"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert coverage_receipts.BRANCH_FLAG in branches_run.stdout

    bad = subprocess.run(
        ["sh", str(script), "invalid", str(out)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode == 2
    assert "mode is lines or branches" in bad.stderr

    recorded = log.read_text().splitlines()
    assert (
        f"rustup run {coverage_receipts.NIGHTLY_TOOLCHAIN} rustc {coverage_receipts.BRANCH_FLAG} -V"
        in recorded
    )
    assert (
        f"cargo {coverage_receipts.PINNED_TOOLCHAIN} llvm-cov --locked --json --output-path {out} --lib"
        in recorded
    )
    assert (
        f"cargo {coverage_receipts.NIGHTLY_TOOLCHAIN} llvm-cov --locked --json --output-path {out} --branch --lib"
        in recorded
    )

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    copied = sandbox / "coverage_toolchains.sh"
    copied.write_text(body)
    copied.chmod(0o755)
    (sandbox / "coverage_receipts.py").write_text(
        'PINNED_TOOLCHAIN = "1.99.0"\n'
        'NIGHTLY_TOOLCHAIN = "nightly-2099-01-01"\n'
        'BRANCH_FLAG = "-Zcoverage-options=probe"\n'
    )
    log.write_text("")
    subprocess.run(
        ["sh", str(copied), "branches", str(out)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    sandbox_calls = log.read_text().splitlines()
    assert "rustup run 1.99.0 rustc -V" in sandbox_calls
    assert "rustup run nightly-2099-01-01 rustc -Zcoverage-options=probe -V" in sandbox_calls
    assert f"cargo nightly-2099-01-01 llvm-cov --locked --json --output-path {out} --branch" in sandbox_calls


def test_hexamer_numbers_from_a_log_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert hexamer_numbers.type7([3.0], 0.5) == 3.0
    assert hexamer_numbers.median_iqr([1.0, 2.0, 3.0, 4.0])[0] == pytest.approx(2.5)
    assert "10^{" in hexamer_numbers._sci(0.0001234)
    logs = tmp_path / "water"
    logs.mkdir()
    header = (
        "seed\tarm\tsigned_dE_polished_Eh\trmsd_label_free_A\twall_s\n"
    )
    rows = [header]
    for seed in range(6):
        for arm, gap in (("crest", "0"), ("paper4000", "1e-6"), ("fair", "2e-6")):
            rows.append(f"{seed}\t{arm}\t{gap}\t0.1\t{10 + seed}\n")
    rows.append("# comment\n")
    rows.append("summary\tnope\n")
    rows.append("\n")
    (logs / "NUMBERS.tsv").write_text("".join(rows))
    body = "\n".join(
        [
            "a",
            "b",
            "c",
            hexamer_numbers.CPU,
            "dynamics_steps=4",
            "opt_steps=5",
            "Total number of energy+grad calls: 9",
        ]
    )
    for seed in range(6):
        (logs / f"crest-hexamer-seed{seed}.log").write_text(body + "\n")
    monkeypatch.setenv("WATER_LOGS", str(logs))
    loaded = hexamer_numbers.load()
    assert loaded[0]["old"] == 9
    assert loaded[0]["engrad"] == 9
    stats = hexamer_numbers.walls(loaded)
    assert "crest" in stats
    buf = io.StringIO()
    monkeypatch.setattr(sys, "stdout", buf)
    hexamer_numbers.main()
    assert "median_iqr type-7" in buf.getvalue()
    sys.argv = ["hex", "tables"]
    buf = io.StringIO()
    monkeypatch.setattr(sys, "stdout", buf)
    hexamer_numbers.main()
    assert "counters" in buf.getvalue()
    (logs / "crest-hexamer-seed0.log").write_text(
        "a\nb\nc\n" + hexamer_numbers.CPU + "\nno counters\n"
    )
    with pytest.raises(SystemExit, match="missing step counters"):
        hexamer_numbers.load()
    (logs / "crest-hexamer-seed0.log").write_text(
        body.replace("Total number of energy+grad calls: 9", "none") + "\n"
    )
    with pytest.raises(SystemExit, match="missing energy"):
        hexamer_numbers._engrad(logs / "crest-hexamer-seed0.log")
    (logs / "crest-hexamer-seed0.log").write_text("a\nb\nc\nwrong cpu\n")
    with pytest.raises(SystemExit, match="cpu"):
        hexamer_numbers.load()
    (logs / "crest-hexamer-seed0.log").unlink()
    with pytest.raises(SystemExit, match="missing"):
        hexamer_numbers.load()
    monkeypatch.setenv("WATER_LOGS", str(tmp_path / "absent"))
    with pytest.raises(SystemExit, match="missing water logs"):
        hexamer_numbers._logs()


def test_watch_crest_counts_replacements(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "scratch"
    out = tmp_path / "out"
    seed = root / "crest-seed0"
    seed.mkdir(parents=True)
    log = seed / "crestopt.log"
    prefix = "x" * 400
    log.write_text(prefix + "\nEtot=1\n")
    empty = root / "crest-seed1"
    empty.mkdir()
    monkeypatch.setattr(watch_crest_steps, "ROOT", root)
    monkeypatch.setattr(watch_crest_steps, "OUT", out)
    phase = {"n": 0}

    def stop(_seconds: float) -> None:
        phase["n"] += 1
        if phase["n"] == 1:
            log.write_text(prefix + "\nEtot=1\nEtot=2\n")
        elif phase["n"] == 2:
            log.write_text("z" * 400 + "\nEtot=9\n")
        else:
            raise KeyboardInterrupt

    monkeypatch.setattr(watch_crest_steps.time, "sleep", stop)
    with pytest.raises(KeyboardInterrupt):
        watch_crest_steps.main()
    text = (out / "crest-seed0-optsteps.txt").read_text()
    assert "opt_steps=3" in text
    assert "last_file=1" in text


def test_replay_control_flow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REPLAY_MSGDIR", str(tmp_path))
    (tmp_path / "0001.txt").write_bytes(b"subject\n\nbody\n")
    rows = (
        b"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa "
        b"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\n"
        b"dddddddddddddddddddddddddddddddddddddddd "
        b"eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee\n"
    )

    stamps = iter([b"200", b"100"])

    def fake_git(*args, env=None, data=None):
        if args[:1] == ("log",):
            return rows
        if args[0] == "-c":
            return b"cccccccccccccccccccccccccccccccccccccccc\n"
        if args[:2] == ("cat-file", "commit") and args[2].startswith("d"):
            return b"tree eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee\n\nsecond line\n"
        if args[:2] == ("cat-file", "commit"):
            stamp = next(stamps)
            return (
                b"author Rohit Goswami <rgoswami@ieee.org> " + stamp + b" -0600\n"
            )
        raise AssertionError(args)

    monkeypatch.setattr(replay_v127, "git", fake_git)
    buf = io.StringIO()
    monkeypatch.setattr(sys, "stdout", buf)
    replay_v127.main()
    text = buf.getvalue()
    assert "earlier [2]" in text
    assert "TIP48" in text


def test_replay_git_reports_a_missing_ref() -> None:
    with pytest.raises(SystemExit):
        replay_v127.git("rev-parse", "this-ref-is-not-in-the-repo-xyz")


def test_replay_rejects_a_bad_message(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REPLAY_MSGDIR", str(tmp_path))
    (tmp_path / "0001.txt").write_bytes(b"no trailing newline")

    def fake_git(*args, env=None, data=None):
        if args[:1] == ("log",):
            return (
                b"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa "
                b"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\n"
            )
        raise AssertionError(args)

    monkeypatch.setattr(replay_v127, "git", fake_git)
    with pytest.raises(SystemExit, match="newline"):
        replay_v127.main()


def test_archived_figure_record_matches_the_blob() -> None:
    proc = subprocess.run(
        [sys.executable, str(HERE / "write_figure_provenance_v128.py")],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    blob = subprocess.check_output(
        ["git", "cat-file", "blob", write_figure_provenance_v128.BLOB],
        cwd=ROOT,
    )
    assert proc.stdout == blob


def test_check_cuh2_records_and_compare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = check_cuh2_blobs.records(ROOT / "paper/jctc/data/hq_sci_cuh2/PROVENANCE.txt")
    assert len(rows) == 8
    short = tmp_path / "PROVENANCE.txt"
    short.write_text("Log only.txt\nBlob abc\nHash def\n")
    with pytest.raises(SystemExit, match="PROVENANCE lists"):
        check_cuh2_blobs.records(short)
    root = tmp_path / "logs"
    root.mkdir()
    name, blob, sha = rows[0]
    (root / "PROVENANCE.txt").write_text(
        f"Log {name}.\nBlob {blob}.\nHash {sha}.\n" * 1
        + "".join(
            f"Log extra{i}.txt.\nBlob {blob}.\nHash {sha}.\n" for i in range(7)
        )
    )
    (root / name).write_bytes(b"not the log")
    with pytest.raises(SystemExit, match="sha256"):
        check_cuh2_blobs.main([str(root), str(tmp_path)])

    def fake_git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
        if args[:1] == ("rev-parse",):
            return subprocess.CompletedProcess(args, 1, "", "missing commit")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(check_cuh2_blobs, "git", fake_git)
    real = ROOT / "paper/jctc/data/hq_sci_cuh2"
    with pytest.raises(SystemExit, match="not available|at "):
        check_cuh2_blobs.compare(tmp_path, real)


def test_redact_main_rewrites_a_home_path(tmp_path: Path) -> None:
    import redact_paths

    raw = tmp_path / "raw.txt"
    out = tmp_path / "out.txt"
    mapped = tmp_path / "map.txt"
    home = str(Path.home())
    raw.write_text(f"see {home}/notes\n")
    old = sys.argv
    sys.argv = ["redact", str(raw), str(out), str(mapped), home]
    try:
        redact_paths.main()
    finally:
        sys.argv = old
    assert home not in out.read_text()
    assert "raw_sha256" in mapped.read_text()
    sys.argv = ["redact"]
    try:
        with pytest.raises(SystemExit, match="usage"):
            redact_paths.main()
    finally:
        sys.argv = old


@pytest.mark.skipif(
    FIGURE_DEPENDENCIES_SKIP_REASON is not None,
    reason=FIGURE_DEPENDENCIES_SKIP_REASON or "",
)
def test_house_drawers_write_pdfs(tmp_path: Path) -> None:
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["SOURCE_DATE_EPOCH"] = "0"
    import fig_algorithm_stack
    import fig_rec_arms
    import figstyle

    assert fig_algorithm_stack.RGPOT_POTENTIALS == (
        "Lennard-Jones", "Morse", "Gupta", "binary LJ",
    )
    assert fig_algorithm_stack.NATIVE_POTENTIALS == ("TIP4P", "Sutton-Chen")
    assert fig_rec_arms.ARMS == (
        "single", "surface", "sym", "burst", "soap", "dls-kernel",
    )
    stack = tmp_path / "stack.pdf"
    arms = tmp_path / "arms.pdf"
    fig_algorithm_stack.draw(stack)
    fig_rec_arms.draw(arms)
    assert stack.stat().st_size > 100
    assert arms.stat().st_size > 100
    figstyle.setup()
    assert figstyle.plain(0.5) == "0.5"
    assert "500" in figstyle.plain(1500)
    runpy.run_path(str(HERE / "tip4p_constants.py"), run_name="__main__")


def test_chemparseplot_version_defined_once() -> None:
    pinned = system_visuals.CHEMPARSEPLOT
    assert pinned
    literal_holders = [
        path.name
        for path in sorted(HERE.glob("*.py"))
        if any(
            isinstance(node, ast.Constant) and node.value == pinned
            for node in ast.walk(ast.parse(path.read_text()))
        )
    ]
    assert literal_holders == ["system_visuals.py"]
    for name in ("figstyle.py", "sketchmap_landscapes.py"):
        tree = ast.parse((HERE / name).read_text())
        assert any(
            isinstance(node, ast.ImportFrom)
            and node.module == "system_visuals"
            and any(alias.name == "CHEMPARSEPLOT" for alias in node.names)
            for node in ast.walk(tree)
        ), f"{name} must import CHEMPARSEPLOT from system_visuals"


def test_figure_dependencies_skip_reason_reports_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pinned = system_visuals.CHEMPARSEPLOT

    def set_env(specs: dict[str, object | None], cpp_version: str | None) -> None:
        monkeypatch.setattr(importlib.util, "find_spec", lambda name: specs.get(name))

        def fake_version(name: str) -> str:
            if name != "chemparseplot" or cpp_version is None:
                raise PackageNotFoundError(name)
            return cpp_version

        monkeypatch.setattr(sys.modules[__name__], "version", fake_version)

    set_env({"matplotlib": None, "chemparseplot": None}, None)
    assert (
        figure_dependencies_skip_reason()
        == f"requires matplotlib and chemparseplot=={pinned}"
    )

    set_env({"matplotlib": None, "chemparseplot": object()}, pinned)
    assert figure_dependencies_skip_reason() == "requires matplotlib"

    set_env({"matplotlib": object(), "chemparseplot": None}, None)
    assert figure_dependencies_skip_reason() == f"requires chemparseplot=={pinned}"

    set_env({"matplotlib": object(), "chemparseplot": object()}, "0.0.0")
    assert (
        figure_dependencies_skip_reason()
        == f"requires chemparseplot=={pinned} (found 0.0.0)"
    )

    set_env({"matplotlib": object(), "chemparseplot": object()}, None)
    assert (
        figure_dependencies_skip_reason()
        == f"requires chemparseplot=={pinned} (metadata missing)"
    )

    set_env({"matplotlib": object(), "chemparseplot": object()}, pinned)
    assert figure_dependencies_skip_reason() is None


def test_modules_run_as_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dest = tmp_path / "toc.pdf"
    monkeypatch.setattr(sys, "argv", ["toc_graphic.py", str(dest)])
    runpy.run_path(str(HERE / "toc_graphic.py"), run_name="__main__")
    assert dest.is_file()
    monkeypatch.setattr(
        sys,
        "argv",
        ["write_figure_provenance_v128.py"],
    )
    with pytest.raises(SystemExit) as caught:
        runpy.run_path(str(HERE / "write_figure_provenance_v128.py"), run_name="__main__")
    assert caught.value.code in (None, 0)


def test_message_newline_script(tmp_path: Path) -> None:
    _git_identity(tmp_path)
    env = os.environ.copy()
    env.pop("GIT_AUTHOR_DATE", None)
    env.pop("GIT_COMMITTER_DATE", None)
    subprocess.check_call(["git", "init"], cwd=tmp_path)
    (tmp_path / "f").write_text("x\n")
    subprocess.check_call(["git", "add", "f"], cwd=tmp_path)
    subprocess.check_call(["git", "commit", "-m", "one line\n"], cwd=tmp_path, env=env)
    base = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tmp_path, text=True).strip()
    (tmp_path / "f").write_text("y\n")
    subprocess.check_call(["git", "add", "f"], cwd=tmp_path)
    tree = subprocess.check_output(["git", "write-tree"], cwd=tmp_path, text=True).strip()
    parent = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tmp_path, text=True).strip()
    new = subprocess.check_output(
        ["git", "-c", "commit.gpgsign=false", "commit-tree", tree, "-p", parent],
        cwd=tmp_path,
        input=b"two blank lines\n\n",
        env=env,
    ).decode().strip()
    subprocess.check_call(["git", "reset", "--soft", new], cwd=tmp_path)
    script = HERE / "check_message_newlines.sh"
    bad = subprocess.run(["sh", script, base], cwd=tmp_path, capture_output=True, text=True)
    assert bad.returncode == 1
    assert "trailing_newlines" in bad.stdout
    good_repo = tmp_path / "good"
    good_repo.mkdir()
    subprocess.check_call(["git", "init"], cwd=good_repo)
    (good_repo / "f").write_text("x\n")
    subprocess.check_call(["git", "add", "f"], cwd=good_repo)
    subprocess.check_call(["git", "commit", "-m", "fine\n"], cwd=good_repo, env=env)
    parent = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=good_repo, text=True
    ).strip()
    (good_repo / "f").write_text("z\n")
    subprocess.check_call(["git", "add", "f"], cwd=good_repo)
    subprocess.check_call(["git", "commit", "-m", "also fine\n"], cwd=good_repo, env=env)
    good = subprocess.run(["sh", script, parent], cwd=good_repo, capture_output=True, text=True)
    assert good.returncode == 0
    assert "messages end in one newline" in good.stdout


def test_pack_script_refuses_a_foreign_tree(tmp_path: Path) -> None:
    _git_identity(tmp_path)
    subprocess.check_call(["git", "init"], cwd=tmp_path)
    (tmp_path / "Cargo.toml").write_text("package = {}\n")
    subprocess.check_call(["git", "add", "Cargo.toml"], cwd=tmp_path)
    subprocess.check_call(["git", "commit", "-m", "init\n"], cwd=tmp_path)
    tree = subprocess.check_output(["git", "rev-parse", "HEAD^{tree}"], cwd=tmp_path, text=True).strip()
    script = HERE / "pack_lj75_source.sh"
    refused = subprocess.run(
        ["sh", script, tree, str(tmp_path / "out.tar.xz")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert refused.returncode == 1
    assert "not present" in refused.stderr


def test_hardware_capture_reads_the_host(tmp_path: Path) -> None:
    sleep = subprocess.Popen(["sleep", "30"])
    try:
        out = tmp_path / "receipt.txt"
        env = os.environ.copy()
        env["BUILD_HEAD"] = "6146da08dbab883c21a5607bfa1da7d4677a8008"
        env["BUILD_TREE"] = "37535ec1a6e99d47a2afe0752072a33af64dccb3"
        subprocess.check_call(
            [HERE / "lj75_hardware_capture.sh", str(sleep.pid), str(out)],
            env=env,
        )
        text = out.read_text()
        assert "host " in text
        assert "host-a" not in text
        assert "sha256" in text
    finally:
        sleep.kill()


def test_build_script_rejects_a_bad_checkout(tmp_path: Path) -> None:
    script = ROOT / "scripts" / "build_librgpot_cuh2.sh"
    usage = subprocess.run([script], capture_output=True, text=True)
    assert usage.returncode == 2
    _git_identity(tmp_path)
    subprocess.check_call(["git", "init"], cwd=tmp_path)
    (tmp_path / "f").write_text("x\n")
    subprocess.check_call(["git", "add", "f"], cwd=tmp_path)
    subprocess.check_call(["git", "commit", "-m", "init\n"], cwd=tmp_path)
    mismatch = subprocess.run(
        [script, str(tmp_path), str(tmp_path / "out.so")],
        capture_output=True,
        text=True,
    )
    assert mismatch.returncode == 2
    assert "is not" in mismatch.stderr


def _git_identity(path: Path) -> None:
    subprocess.check_call(["git", "init"], cwd=path)
    subprocess.check_call(["git", "config", "user.email", "rgoswami@ieee.org"], cwd=path)
    subprocess.check_call(["git", "config", "user.name", "Rohit Goswami"], cwd=path)


def _git_repo(path: Path, old: str, new: str) -> None:
    _git_identity(path)
    lock = path / "Cargo.lock"
    lock.write_text(old)
    subprocess.check_call(["git", "add", "Cargo.lock"], cwd=path)
    subprocess.check_call(["git", "commit", "-m", "old\n"], cwd=path)
    lock.write_text(new)
    subprocess.check_call(["git", "add", "Cargo.lock"], cwd=path)
    subprocess.check_call(["git", "commit", "-m", "new\n"], cwd=path)


def _fetch_data_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("fetch_data_under_test", ROOT / "scripts" / "data" / "fetch_data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fetch_data_pins_a_dataset_commit() -> None:
    fetch = _fetch_data_module()
    if "HF_REVISION" not in os.environ:
        assert revision_reach.is_full_sha(fetch.HF_REVISION)
    if "HF_REPO" not in os.environ:
        assert fetch.HF_REPO == "HaoZeke/anneal-paper-data"


def test_fetch_data_fetches_a_prefix_and_names_absent_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fetch = _fetch_data_module()
    held = b"held\n"
    manifest = tmp_path / "hf-files.csv"
    manifest.write_text(
        "path,size,sha256\n"
        f"paper/jctc/data/a.txt,{len(held)},{hashlib.sha256(held).hexdigest()}\n"
        f"bench/x/b.log,4,{'0' * 64}\n"
    )
    monkeypatch.setattr(fetch, "MANIFEST", manifest)
    monkeypatch.setattr(fetch, "CACHE", tmp_path / "cache")
    asked = []

    def download(path: str, dest: Path) -> bool:
        asked.append(path)
        if path.startswith("bench/"):
            return False
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(held)
        return True

    monkeypatch.setattr(fetch, "download", download)
    root = tmp_path / "repo"
    fetch.ensure(root, ("paper/jctc/",))
    assert (root / "paper/jctc/data/a.txt").read_bytes() == held
    assert asked == ["paper/jctc/data/a.txt"]
    with pytest.raises(SystemExit, match=r"1 file\(s\) of hf-files.csv are not in .*bench/x \(1\)"):
        fetch.ensure(root)


def test_water_h2h_and_repolish_record_rgpot_revision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hexamer_xtb680_repolish
    import water_h2h

    monkeypatch.delenv("RGPOT_REVISION", raising=False)
    monkeypatch.delenv("RGPOT_ROOT", raising=False)
    engine = tmp_path / "libxtb_engine.so"
    engine.write_text("so\n")
    with pytest.raises(SystemExit, match="missing rgpot revision"):
        water_h2h.rgpot_revision(engine)
    (tmp_path / "rgpot.sha").write_text("8efdd246322d1f32bc1bcbd7e5dfdd7a4237960e\n")
    rev = water_h2h.rgpot_revision(engine)
    assert rev == "8efdd246322d1f32bc1bcbd7e5dfdd7a4237960e"

    log = tmp_path / "run.log"
    with log.open("w") as handle:
        water_h2h.write_header(handle, "gfn2_water_h2h 6 4000 0 out", head="a" * 40, tree="b" * 40, rgpot=rev)
    assert f"rgpot_revision={rev}" in log.read_text()

    logs = tmp_path / "water_logs"
    logs.mkdir()
    assert hexamer_xtb680_repolish.resolve_rgpot_revision(logs, None) == "unrecorded"
    (logs / "VERSIONS").write_text(f"rgpot_revision={rev}\n")
    assert hexamer_xtb680_repolish.resolve_rgpot_revision(logs, None) == rev
    csv_out = tmp_path / "repolish.csv"
    hexamer_xtb680_repolish.write_csv(csv_out, [["crest", 0, "-30.49", "-30.49", "0.0", "c" * 40, rev, "bench"]])
    lines = csv_out.read_text().splitlines()
    assert lines[0] == "structure,seed,old_energy_Eh,new_energy_Eh,gap_Eh,code_revision,rgpot_revision,host"
    assert rev in lines[1]


def test_cross_labels_counts_longtable_in_table_sequence() -> None:
    import cross_labels

    tex = (
        "\\setcounter{secnumdepth}{1}\n"
        "\\section{Provenance}\n"
        "\\subsection{Detail}\n"
        "\\label{sec:detail}\n"
        "\\begin{longtable}{ll}\n"
        "\\caption{First.}\n"
        "\\label{tab:first}\\\\\n"
        "\\end{longtable}\n"
        "\\begin{table}\n"
        "\\caption{Second.}\n"
        "\\label{tab:second}\n"
        "\\end{table}\n"
    )
    got = cross_labels.numbers(tex, "S")
    assert got["sec:detail"] == "S1"
    assert got["tab:first"] == "S1"
    assert got["tab:second"] == "S2"
