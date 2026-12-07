"""
Run resumable marching-cubes baselines on a dataset split.

    python baseline/scripts/run_baseline.py --data data/processed/abc --orders 63 --res 64 --workers 4
"""

import os
import sys

# Spawned workers inherit these limits before importing NumPy and SciPy.
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import argparse
import json
import multiprocessing as mp
from pathlib import Path
import time
from dataclasses import asdict

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from baseline.methods import run_baseline, standard_configs


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(value, indent=1) + "\n")
    tmp.replace(path)


def identity(data, split, sid, cfg):
    source = Path(data) / "shapes" / f"{sid}.npz"
    stat = source.stat()
    return {"id": sid, "data": data, "split": split, "config": asdict(cfg),
            "input_size": stat.st_size, "input_mtime_ns": stat.st_mtime_ns}


def run_one(job):
    data, split, sid, cfg, out = job
    dest = Path(out) / f"{sid}.ply"
    record = {"id": sid, "data": data, "split": split, "config": asdict(cfg)}
    try:
        record.update(identity(data, split, sid, cfg))
        with np.load(Path(data) / "shapes" / f"{sid}.npz") as z:
            vertices, faces, seconds = run_baseline(z, cfg)
        tmp = dest.with_suffix(".tmp.ply")
        trimesh.Trimesh(vertices, faces, process=False).export(tmp)
        tmp.replace(dest)
        record.update(status="ok", time_s=seconds, n_vertices=len(vertices),
                      n_faces=len(faces), empty=len(faces) == 0)
    except Exception as exc:
        record.update(status="error", reason=f"{type(exc).__name__}: {exc}")
        if dest.exists():
            dest.replace(dest.with_suffix(".stale.ply"))
    write_json(Path(out) / "records" / f"{sid}.json", record)
    return record


def check_inputs(data, ids, configs):
    """Catch unavailable resolutions/orders before launching the split."""
    with np.load(Path(data) / "shapes" / f"{ids[0]}.npz") as sample:
        for cfg in configs:
            if cfg.kind == "mc_field" or cfg.source == "moment":
                maximum = min(sample["moments"].shape) - 1
                if cfg.order > maximum:
                    raise ValueError(f"order {cfg.order} exceeds stored moment order {maximum}; "
                                     f"a {maximum + 1}-coefficient tensor axis stores degrees 0 through {maximum}")
            elif f"occ_exact_{cfg.res}" not in sample.files:
                raise ValueError(f"reference occupancy at resolution {cfg.res} is not stored")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", choices=["train", "dev", "test"], default="test")
    ap.add_argument("--out", default="results/baselines")
    ap.add_argument("--orders", type=int, nargs="+", default=[32])
    ap.add_argument("--res", type=int, default=32)
    ap.add_argument("--factor", type=int, default=4, help="trilinear grid upsampling factor")
    ap.add_argument("--res_field", type=int, default=128, help="continuous moment-field sampling resolution")
    ap.add_argument("--methods", nargs="+", help="subset of generated method names (default: all five variants)")
    ap.add_argument("--max_shapes", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1, help="CPU worker processes")
    ap.add_argument("--overwrite", action="store_true", help="recompute successful outputs")
    args = ap.parse_args()
    if args.workers < 1 or args.factor < 1 or min(args.res, args.res_field) < 2:
        ap.error("workers and factor must be positive; resolutions must be at least 2")
    if min(args.orders) < 0 or (args.max_shapes is not None and args.max_shapes < 1):
        ap.error("orders must be nonnegative and max_shapes must be positive")

    data = str(Path(args.data).resolve())
    with open(Path(data) / "splits.json") as f:
        ids = json.load(f)[args.split][:args.max_shapes]
    if not ids:
        ap.error(f"split {args.split} contains no shapes")
    available = {}
    for order in args.orders:
        for cfg in standard_configs(order, args.res, args.factor, args.res_field):
            available.setdefault(cfg.name, cfg)
    unknown = set(args.methods or []) - available.keys()
    if unknown:
        ap.error(f"unknown methods: {sorted(unknown)}; available: {list(available)}")
    configs = [c for name, c in available.items() if args.methods is None or name in args.methods]
    try:
        check_inputs(data, ids, configs)
    except (KeyError, ValueError, FileNotFoundError) as exc:
        ap.error(str(exc))
    print(f"{len(ids)} shapes x {len(configs)} methods, {args.workers} CPU workers: "
          f"{[c.name for c in configs]}", flush=True)
    errors = 0
    for cfg in configs:
        out = Path(args.out) / cfg.name
        (out / "records").mkdir(parents=True, exist_ok=True)
        records, jobs = {}, []
        for sid in ids:
            path = out / "records" / f"{sid}.json"
            if not args.overwrite and path.exists() and (out / f"{sid}.ply").is_file():
                try:
                    record = json.loads(path.read_text())
                    expected = identity(data, args.split, sid, cfg)
                except (OSError, ValueError):
                    record, expected = {}, None
                if expected and record.get("status") == "ok" and all(record.get(k) == v for k, v in expected.items()):
                    records[sid] = record
                    continue
            jobs.append((data, args.split, sid, cfg, str(out)))
        skipped = len(records)
        print(f"  {cfg.name}: {skipped} reused, {len(jobs)} to compute", flush=True)

        def save_meta():
            good = {sid: r for sid, r in records.items() if r["status"] == "ok"}
            write_json(out / "meta.json", {
                "config": asdict(cfg), "data": data, "split": args.split,
                "time_s": {sid: r["time_s"] for sid, r in good.items()},
                "counts": {"requested": len(ids), "ok": len(good),
                           "empty": sum(r["empty"] for r in good.values()),
                           "error": sum(r["status"] == "error" for r in records.values())},
            })

        started = time.perf_counter()

        def collect(results):
            nonlocal errors
            for i, record in enumerate(results, 1):
                records[record["id"]] = record
                if record["status"] == "error":
                    errors += 1
                    print(f"    ERROR {record['id']}: {record['reason']}", flush=True)
                if i % 10 == 0 or i == len(jobs):
                    save_meta()
                    print(f"    [{skipped + i}/{len(ids)}] "
                          f"{time.perf_counter() - started:.1f}s elapsed", flush=True)

        if args.workers > 1 and jobs:
            with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=50) as pool:
                collect(pool.imap_unordered(run_one, jobs))
        else:
            collect(map(run_one, jobs))
        save_meta()
        times = [r["time_s"] for r in records.values() if r["status"] == "ok"]
        print(f"  {cfg.name}: {np.mean(times):.3f} s/shape" if times else f"  {cfg.name}: no successful outputs",
              flush=True)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
