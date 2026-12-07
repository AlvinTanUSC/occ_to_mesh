"""
Run every method test file in its own subprocess and print a summary table.

    python method/tests/run_all.py [-v]
"""

import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TEST_FILES = ["test_targets.py", "test_rings.py", "test_slots.py", "test_assemble.py"]
SUMMARY_RE = re.compile(r"^SUMMARY passed=(\d+) failed=(\d+) skipped=(\d+) errors=(\d+)")


def run_file(name, timeout):
    t0 = time.perf_counter()
    try:
        p = subprocess.run([sys.executable, "-W", "ignore", os.path.join(HERE, name)], cwd=ROOT,
                           capture_output=True, text=True, timeout=timeout)
        out, rc = p.stdout, p.returncode
        err = p.stderr
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        err, rc = f"timeout after {timeout} s", -1
    dt = time.perf_counter() - t0
    res = {"file": name, "passed": 0, "failed": 0, "skipped": 0, "errors": 0, "rc": rc, "time": dt,
           "out": out, "err": err, "notes": []}
    m = None
    for line in out.splitlines():
        m = SUMMARY_RE.match(line) or m
        if line.startswith(("FAIL ", "ERROR ")):
            res["notes"].append(line)
    if m:
        res["passed"], res["failed"], res["skipped"], res["errors"] = map(int, m.groups())
    else:
        res["passed"] = sum(l.startswith("PASS ") for l in out.splitlines())
        res["failed"] = sum(l.startswith("FAIL ") for l in out.splitlines())
        res["skipped"] = sum(l.startswith("SKIP ") for l in out.splitlines())
        res["errors"] = 1
        tail = (err or "").strip().splitlines()[-1:] or ["no output"]
        res["notes"].append(f"ERROR crashed (rc={rc}): {tail[0][:200]}")
    return res


def main():
    args = sys.argv[1:]
    files = TEST_FILES
    verbose = "-v" in args
    rows = []
    for f in files:
        print(f"running {f} ...", flush=True)
        r = run_file(f, timeout=900)
        rows.append(r)
        if verbose:
            print(r["out"], end="")
            if r["err"].strip() and (r["errors"] or r["failed"]):
                print(r["err"][-2000:])
    w = max(len(r["file"]) for r in rows)
    print()
    print(f"{'file':<{w}}  {'passed':>6}  {'failed':>6}  {'skipped':>7}  {'errors':>6}  {'time':>7}")
    print("-" * (w + 42))
    tot = [0, 0, 0, 0]
    for r in rows:
        vals = [r["passed"], r["failed"], r["skipped"], r["errors"]]
        tot = [a + b for a, b in zip(tot, vals)]
        print(f"{r['file']:<{w}}  {vals[0]:>6}  {vals[1]:>6}  {vals[2]:>7}  {vals[3]:>6}  {r['time']:>6.1f}s")
    print("-" * (w + 42))
    print(f"{'total':<{w}}  {tot[0]:>6}  {tot[1]:>6}  {tot[2]:>7}  {tot[3]:>6}")
    notes = [(r["file"], n) for r in rows for n in r["notes"]]
    if notes:
        print("\nfailures / errors:")
        for f, n in notes:
            print(f"  {f}: {n}")
    sys.exit(1 if tot[1] or tot[3] else 0)


if __name__ == "__main__":
    main()
