"""Recompute or reproduce the installed-wheel comparisons for AlbumentationsX #1321."""

import argparse
import csv
import importlib.metadata as meta
import importlib.util
import io
import json
import os
import platform
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
REVS = {
    "A": "14a29e9dc1f02923bbb7620baffaff18165d89db",
    "REF": "53ef701d5e50504fd3936fc79502da3a42c14c7d",
    "B": "56321f3e1af98f9c4f09017e6562cfd0459c081e",
}
MERGED_REVS = {
    "A": "b9d5c5d9b1fd8ed0c521f5606f6b3eae2c0ea181",
    "B": "9382151cba33c97b7ef49156a29af5883e7cf5fe",
}
FIELDS = "reference stage phase case pairs_or_blocks base_us candidate_us speedup paired_ratio decision".split()
RAW = "stage phase case block order side ns count".split()
CHANGED = {"issue", "fractional-origin", "rounded-deficit", "native-deficit", "overhang"}
THREADS = "OPENCV_FOR_THREADS_NUM OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS VECLIB_MAXIMUM_THREADS NUMEXPR_NUM_THREADS".split()


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def baseline(stage):
    return "A" if stage in ("B3", "controls") else "REF"


def stats(stage, phase, name, rows):
    """Each pair contains two reference/candidate blocks with alternating first side."""
    repeated = phase.endswith("-confirm")
    pairs = 20 if repeated else 10
    assert len(rows) == 2 * pairs, (name, phase, len(rows))
    values = {"A": [], "B": []}
    for i, r in enumerate(rows):
        block = i // 2
        order = "BA" if block % 2 else "AB"
        assert int(r["block"]) == block and r["order"] == order and r["side"] == order[i % 2]
        assert int(r["count"]) == 100 and int(r["ns"]) > 0
        values[r["side"]].append(int(r["ns"]) / 100000)
    a, b = values.values()
    x, y = median(a), median(b)
    different = stage == "B3" and name.split("/")[0] in CHANGED
    ratio = median(right / left for left, right in zip(a, b, strict=True))
    flag = ratio > 1.05
    decision = (
        ("confirmed" if repeated else "flagged") if flag else ("cleared" if repeated else "within_limit")
    )
    row = [
        REVS[baseline(stage)][:8],
        stage,
        phase,
        name,
        str(pairs),
        f"{x:.8f}",
        f"{y:.8f}",
        "" if different else f"{x / y:.8f}",
        "" if different else f"{ratio:.8f}",
        "diagnostic" if different else decision,
    ]
    return dict(zip(FIELDS, row, strict=True))


def verify(folder, original=True):
    samples = defaultdict(list)
    for record in read_csv(folder / "blocks.csv"):
        samples[record["stage"], record["phase"], record["case"]].append(record)
    cells = read_csv(folder / "cells.csv")
    assert len(cells) == len(samples) > 0
    if original:
        assert len(cells) == 394 and sum(map(len, samples.values())) == 7960
    expected_repeats = {
        (c["stage"], c["phase"] + "-confirm", c["case"]) for c in cells if c["decision"] == "flagged"
    }
    assert expected_repeats == {k for k in samples if k[1].endswith("-confirm")}
    for row in cells:
        key = row["stage"], row["phase"], row["case"]
        actual = stats(*key, samples.pop(key))
        assert actual == row, (row, actual)
    assert not samples
    print(
        "Verified",
        len(cells),
        "cells from",
        sum(2 * int(r["pairs_or_blocks"]) for r in cells),
        "blocks.",
        flush=True,
    )
    return cells


def install(repo, directory, tag, python):
    """Build from the named Git tree without switching the source checkout."""
    path = directory / tag
    src = path / "src"
    src.mkdir(parents=True)
    files = "albumentations pyproject.toml README.md LICENSE LICENSING.md THIRD_PARTY_NOTICES.md THIRD_PARTY_LICENSES".split()
    data = subprocess.check_output(
        ["git", "-C", repo, "archive", "--format=tar", REVS[tag], "--", *files]
    )
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        assert all(item.isfile() or item.isdir() for item in archive)
        archive.extractall(src, filter="data")
    dist = path / "dist"
    subprocess.run(["uv", "build", "--wheel", "--python", python, "--out-dir", dist, src], check=True)
    (wheel,) = dist.glob("*.whl")
    site = path / "site"
    subprocess.run(
        ["uv", "pip", "install", "--no-deps", "--python", python, "--target", site, wheel], check=True
    )

    def contents(root):
        return {p.relative_to(root): p.read_bytes() for p in (root / "albumentations").rglob("*.py")}

    assert contents(src) == contents(site)


def launch(args):
    repo = Path(
        subprocess.check_output(
            ["git", "-C", args.repo, "rev-parse", "--show-toplevel"], text=True
        ).strip()
    )
    for tag, rev in REVS.items():
        subprocess.run(["git", "-C", repo, "cat-file", "-e", rev + "^{commit}"], check=True)
        print(tag, rev, flush=True)
    out = args.output.resolve()
    if out.exists():
        raise SystemExit("Choose a new output directory.")
    for key in THREADS:
        os.environ[key] = "1"
    os.environ.update(ALBUMENTATIONS_OFFLINE="1", ALBUMENTATIONS_NO_TELEMETRY="1", UV_LINK_MODE="copy")
    with tempfile.TemporaryDirectory(prefix="bbox-thresholds-") as temp:
        directory = Path(temp).resolve()
        os.chdir(directory)
        python = directory / "profile/bin/python"
        subprocess.run(["uv", "venv", "--python", "3.11", python.parents[1]], check=True)
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                python,
                "--no-deps",
                "--torch-backend",
                "cpu",
                "-r",
                HERE / "environment.txt",
            ],
            check=True,
        )
        for tag in REVS:
            install(repo, directory, tag, python)
        out.mkdir(parents=True)
        cmd = [python, "-I", "-B", Path(__file__).resolve(), "_worker", "--output", out]
        if args.cpu is not None:
            cmd.extend(["--cpu", str(args.cpu)])
        if args.merged:
            cmd.append("--merged")
        if args.check_only:
            cmd.append("--check-only")
        if args.case:
            cmd.extend(["--case", args.case])
        subprocess.run(cmd, check=True)
    if not args.check_only:
        verify(out, False)


def measure(sides, stage, phase, name, raw, check_only):
    from cases import make_case, selector

    items, checks, calls, seen = [], [], [], []
    component = stage == "diagnostic"
    for side in sides:
        side.activate()
        item = make_case(side, name)
        observed = item.check(True)
        if component:
            call, check = selector(item, observed)
            checks.append(check)
        else:
            call = item.call
        items.append(item)
        calls.append(call)
        seen.append(observed)
    if stage != "B3" or name.split("/")[0] not in CHANGED:
        for key in ("result", "mask", "inputs", "kept"):
            assert seen[0].get(key) == seen[1].get(key), (name, key)
    samples = []
    if not check_only:
        for side, call in zip(sides, calls, strict=True):
            side.activate()
            for _ in range(20):
                call()
        for block in range(20 if phase.endswith("-confirm") else 10):
            order = "BA" if block % 2 else "AB"
            for letter in order:
                i = int(letter == "B")
                sides[i].activate()
                call = calls[i]
                start = time.perf_counter_ns()
                for _ in range(100):
                    call()
                ns = time.perf_counter_ns() - start
                row = dict(zip(RAW, [stage, phase, name, block, order, letter, ns, 100], strict=True))
                samples.append(row)
                raw.writerow(row)
    for i, item in enumerate(items):
        item.side.activate()
        if component:
            checks[i]()
        after = item.check(False)
        for key in ("result", "mask", "inputs", "kept"):
            assert seen[i].get(key) == after.get(key), (name, key)
    if samples:
        return stats(stage, phase, name, samples)


def worker(args):
    assert sys.version_info[:2] == (3, 11) and all(os.environ[x] == "1" for x in THREADS)
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    assert importlib.util.find_spec("albumentations") is None
    import albucore
    import cv2
    import torch

    cv2.setNumThreads(0)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert (
        cv2.getNumThreads() in (0, 1) and torch.get_num_threads() == torch.get_num_interop_threads() == 1
    )
    assert torch.version.cuda is None
    versions = {}
    for line in (HERE / "environment.txt").read_text().splitlines():
        name, version = line.split("==")
        versions[name] = meta.version(name)
        assert versions[name] == version, (name, versions[name], version)
    sys.path.insert(0, str(HERE))
    from cases import Installed

    packages = {tag: Installed(tag, Path.cwd()) for tag in REVS}
    info = dict(
        revisions=REVS,
        python=sys.version,
        platform=platform.platform(),
        versions=versions,
        albucore=albucore.__file__,
        ax={k: p.ax.__file__ for k, p in packages.items()},
        cpu=sorted(os.sched_getaffinity(0)),
        threads=[cv2.getNumThreads(), torch.get_num_threads(), torch.get_num_interop_threads()],
    )
    (args.output / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    cases = defaultdict(list)
    for cell in read_csv(HERE / "cells.csv"):
        if args.merged and cell["stage"] not in ("B3", "controls"):
            continue
        if cell["phase"].endswith("-confirm"):
            continue
        if args.case and cell["case"] != args.case:
            continue
        cases[cell["stage"], cell["phase"]].append(cell["case"])
    if not cases:
        raise SystemExit("No matching case in cells.csv.")
    with (
        (args.output / "blocks.csv").open("x", newline="") as f,
        (args.output / "cells.csv").open("x", newline="") as g,
    ):
        raw = csv.DictWriter(f, fieldnames=RAW, lineterminator="\n")
        summary = csv.DictWriter(g, fieldnames=FIELDS, lineterminator="\n")
        raw.writeheader()
        summary.writeheader()
        for (stage, phase), names in cases.items():
            sides = packages[baseline(stage)], packages["B"]
            repeat = []
            for current, batch in [(phase, names), (phase + "-confirm", repeat)]:
                for name in batch:
                    result = measure(sides, stage, current, name, raw, args.check_only)
                    if result is not None:
                        summary.writerow(result)
                        if result["decision"] == "flagged":
                            repeat.append(name)
            print(stage, phase, len(names), "checked,", len(repeat), "repeated", flush=True)
            f.flush()
            g.flush()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O for correctness checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["verify", "run", "_worker"])
    parser.add_argument(
        "--repo", type=Path, default=Path.cwd(), help="Git clone containing the selected revisions"
    )
    parser.add_argument("--output", type=Path, default=Path("rerun"), help="New directory for this run")
    parser.add_argument("--cpu", type=int, help="Pin the worker to an available Linux CPU")
    parser.add_argument(
        "--case", help="Run only this exact case name from cells.csv across all comparisons"
    )
    parser.add_argument(
        "--check-only", action="store_true", help="Build and check both sides without timing"
    )
    parser.add_argument(
        "--merged", action="store_true", help="Compare the merged branch to its upstream parent"
    )
    options = parser.parse_args()
    if options.mode != "_worker":
        original = verify(HERE)
    if options.merged:
        REVS = MERGED_REVS
    if options.mode == "verify" and options.merged:
        merged = verify(HERE / "merged", original=False)

        def initial(rows):
            return {
                (row["stage"], row["phase"], row["case"])
                for row in rows
                if row["stage"] in ("B3", "controls") and not row["phase"].endswith("-confirm")
            }

        assert len(merged) == 161 + sum(r["phase"].endswith("-confirm") for r in merged)
        assert initial(merged) == initial(original)
    elif options.mode == "run":
        launch(options)
    elif options.mode == "_worker":
        worker(options)
