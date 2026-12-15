"""
Check that two checkouts of this repository produce identical outputs.

Runs every synthetic scenario (see ``synthetic_data.py``) through the full
pipeline once with each checkout and compares everything written: each Excel
sheet cell by cell, each PNG and TIFF pixel by pixel, and the list of files.
Use it after a refactor that is meant to change no results:

    git worktree add ../python-scripts-before <commit-before-the-change>
    python tests/compare_versions.py --before ../python-scripts-before --after .

Each run happens in its own Python process, so the two versions never share
imported modules. Results are compared exactly, with no tolerance; both runs
use the same Python and library versions, so any difference comes from the code.
"""

from __future__ import annotations

import argparse
import os
import pickle
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TESTS_DIR)

from synthetic_data import SCENARIOS  # noqa: E402

_CHILD = """
import pickle, sys
sys.path.insert(0, {tests_dir!r})
import pipeline_runner
fingerprint = pipeline_runner.run_scenario({root!r}, {workdir!r}, {scenario!r})
with open({out!r}, "wb") as fh:
    pickle.dump(fingerprint, fh)
"""


def _run(root: str, scenario: str, tmp: str, tag: str) -> tuple[dict | None, str]:
    workdir = os.path.join(tmp, f"{tag}_{scenario}")
    os.makedirs(workdir)
    out = os.path.join(workdir, "fingerprint.pkl")
    code = _CHILD.format(
        tests_dir=TESTS_DIR, root=os.path.abspath(root), workdir=workdir, scenario=scenario, out=out
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=workdir)
    log = proc.stdout + proc.stderr
    with open(os.path.join(workdir, "run.log"), "w", encoding="utf-8") as fh:
        fh.write(log)
    if proc.returncode != 0:
        return None, log
    with open(out, "rb") as fh:
        return pickle.load(fh), log


def compare_fingerprints(before: dict, after: dict) -> list[str]:
    """Return a list of differences; an empty list means the outputs are identical."""
    import pandas as pd

    problems: list[str] = []
    for name in sorted(set(before) - set(after)):
        problems.append(f"missing after: {name}")
    for name in sorted(set(after) - set(before)):
        problems.append(f"new after: {name}")
    for name in sorted(set(before) & set(after)):
        b, a = before[name], after[name]
        if b["kind"] != a["kind"]:
            problems.append(f"{name}: kind {b['kind']} -> {a['kind']}")
        elif b["kind"] == "xlsx":
            if list(b["sheets"]) != list(a["sheets"]):
                problems.append(f"{name}: sheets {list(b['sheets'])} -> {list(a['sheets'])}")
                continue
            for sheet in b["sheets"]:
                try:
                    pd.testing.assert_frame_equal(
                        b["sheets"][sheet], a["sheets"][sheet], check_exact=True
                    )
                except AssertionError as exc:
                    problems.append(f"{name} [{sheet}]: {exc}")
        elif b != a:
            problems.append(f"{name}: contents differ")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--before", required=True, help="checkout with the original code")
    parser.add_argument("--after", default=".", help="checkout with the changed code")
    parser.add_argument(
        "--scenario", action="append", choices=SCENARIOS, help="run only these scenarios"
    )
    parser.add_argument("--keep", action="store_true", help="keep the run directories")
    args = parser.parse_args()
    scenarios = args.scenario or list(SCENARIOS)

    tmp = tempfile.mkdtemp(prefix="lipid_compare_")
    jobs = [
        (tag, root, sc)
        for sc in scenarios
        for tag, root in (("before", args.before), ("after", args.after))
    ]
    with ThreadPoolExecutor(max_workers=min(len(jobs), os.cpu_count() or 1)) as pool:
        results = dict(
            zip(
                [(tag, sc) for tag, _root, sc in jobs],
                pool.map(lambda job: _run(job[1], job[2], tmp, job[0]), jobs),
            )
        )

    failed = False
    for sc in scenarios:
        (fp_before, log_before), (fp_after, log_after) = (
            results[("before", sc)],
            results[("after", sc)],
        )
        if fp_before is None or fp_after is None:
            failed = True
            for tag, fp, log in (("before", fp_before, log_before), ("after", fp_after, log_after)):
                if fp is None:
                    print(f"[{sc}] the {tag} run failed:\n{log[-3000:]}")
            continue
        problems = compare_fingerprints(fp_before, fp_after)
        if problems:
            failed = True
            print(f"[{sc}] {len(problems)} difference(s):")
            for p in problems:
                print("  " + p)
        else:
            n_sheets = sum(len(v["sheets"]) for v in fp_after.values() if v["kind"] == "xlsx")
            n_images = sum(1 for v in fp_after.values() if v["kind"] == "image")
            print(
                f"[{sc}] identical: {len(fp_after)} output files, "
                f"{n_sheets} Excel sheets, {n_images} images"
            )

    if args.keep:
        print(f"Run directories kept in {tmp}")
    else:
        import shutil

        shutil.rmtree(tmp, ignore_errors=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
