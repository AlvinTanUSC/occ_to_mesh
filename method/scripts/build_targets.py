"""
Build the learned method's ground-truth targets (remesh, flags, one-rings, active voxels, slots).

    python method/scripts/build_targets.py --data data/processed/abc --split all --workers 4
"""

import os
import sys

# One BLAS thread per worker; must be set before numpy is imported (spawned workers re-import this module).
if "--workers" in sys.argv and int(sys.argv[sys.argv.index("--workers") + 1]) > 1:
    for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(_var, "1")

import argparse
import json
import multiprocessing as mp
import time
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from dataset.loader import OccupancyMeshDataset
from method.targets import M_CANDIDATES, MAX_RING_LEN, RHO_OVER_E, build_targets, targets_dir


def _write_json(path: str, obj: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


_DS = None


def _run(args):
    i, cfg = args
    global _DS
    if _DS is None:
        _DS = OccupancyMeshDataset(cfg["data"], cfg["split"], res=cfg["res"], order=63, clip=False)
    sid = _DS.ids[i]
    out = cfg["out"]
    record = {"id": sid}
    t0 = time.time()
    try:
        item = _DS[i]
        arrays, rec = build_targets(item, res=cfg["res"], e_over_h=cfg["e_over_h"], k=cfg["k"],
                                    eps=cfg["eps"], feature_deg=cfg["feature_deg"], seed=cfg["seed"])
        record.update(rec)
        record["status"] = "ok" if arrays is not None else "rejected"
        if arrays is not None:
            tmp = os.path.join(out, sid + ".tmp.npz")
            np.savez_compressed(tmp, **arrays)
            os.replace(tmp, os.path.join(out, sid + ".npz"))
    except Exception as e:
        record.update({"status": "error", "ok": False, "reason": f"{type(e).__name__}: {e}"})
    record["time_total_s"] = round(time.time() - t0, 3)
    record["config"] = {k: cfg[k] for k in ("res", "e_over_h", "k", "eps", "feature_deg", "seed")}
    _write_json(os.path.join(out, "records", sid + ".json"), record)
    return record


def _pct(x, qs=(0, 5, 50, 95, 100)) -> dict:
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0:
        return {}
    d = {("min" if q == 0 else "max" if q == 100 else f"p{q}"): float(np.percentile(x, q)) for q in qs}
    d["mean"] = float(x.mean())
    return d


def _reason_class(reason: str) -> str:
    """Group reasons without their numbers ("hausdorff 0.123h" -> "hausdorff >= 0.1h")."""
    if reason.startswith("hausdorff"):
        return "hausdorff >= 0.1h"
    if reason.startswith("normal consistency"):
        return "normal consistency <= 0.99"
    return reason.split(":")[0]


def coverage_report(records: list, ids_by_split: dict, k: int) -> dict:
    """Coverage report aggregated over the given records (summed counts, not shape means)."""
    ok = [r for r in records if r.get("status") == "ok"]
    bad = [r for r in records if r.get("status") != "ok"]

    def agg(rs):
        if not rs:
            return {"n_ok": 0}
        nv = sum(r["n_vertices"] for r in rs)
        unc = sum(r["n_uncovered"] for r in rs)
        ovf = sum(r["n_overflow"] for r in rs)
        nn = sum(r["ring_n_neighbours"] for r in rs)
        n_rv = sum(r["ring_n_vertices"] for r in rs)
        return {
            "n_ok": len(rs),
            "n_vertices": nv,
            "frac_vertices_in_active": 1.0 - unc / nv,
            "worst_shape_frac_in_active": min(1.0 - r["n_uncovered"] / r["n_vertices"] for r in rs),
            "frac_vertices_overflow_k": ovf / nv,
            "ring_coverage": sum(r["ring_n_covered"] for r in rs) / nn,
            "ring_frac_within_rho": sum(r["ring_n_in_rho"] for r in rs) / nn,
            "ring_frac_in_M_nearest": sum(r["ring_n_in_M"] for r in rs) / nn,
            "worst_shape_ring_coverage": min(r["ring_coverage"] for r in rs),
            "frac_rings_fully_usable": sum(r["ring_n_full"] for r in rs) / n_rv,
            "frac_rings_longer_than_L": sum(r["ring_n_too_long"] for r in rs) / n_rv,
        }

    rep = {"settings": {"k": k, "M": M_CANDIDATES, "rho_over_e": RHO_OVER_E, "L": MAX_RING_LEN,
                        **(records[0].get("config", {}) if records else {})},
           "n_shapes": len(records), "n_ok": len(ok), "n_rejected": len(bad)}
    rep.update(agg(ok))

    hist = np.zeros(1, dtype=np.int64)
    for r in ok:
        h = np.asarray(r["per_voxel_hist"], dtype=np.int64)
        if len(h) > len(hist):
            hist = np.pad(hist, (0, len(h) - len(hist)))
        hist[: len(h)] += h
    hist[0] = 0
    if hist.sum():
        cdf = np.cumsum(hist) / hist.sum()
        rep["vertices_per_voxel"] = {
            "p99": int(np.searchsorted(cdf, 0.99)), "p99.9": int(np.searchsorted(cdf, 0.999)),
            "max": int(len(hist) - 1 - np.argmax(hist[::-1] > 0)),
            "hist_nonempty_voxels": hist[1:].tolist(),
            "frac_voxels_over_k": float(hist[k + 1:].sum() / hist.sum()),
            "n_shapes_with_overflow": sum(r["n_overflow"] > 0 for r in ok),
        }
    lh = np.zeros(1, dtype=np.int64)
    for r in ok:
        h = np.asarray(r["ring_len_hist"], dtype=np.int64)
        if len(h) > len(lh):
            lh = np.pad(lh, (0, len(h) - len(lh)))
        lh[: len(h)] += h
    rep["ring_length_hist"] = lh.tolist()

    rep["rejections"] = {
        "by_reason": dict(Counter(_reason_class(part) for r in bad
                                  for part in (r.get("reason") or r.get("status")).split("; "))),
        "shapes": {r["id"]: r.get("reason", "") for r in bad},
    }
    rep["n_faces"] = _pct([r["n_faces"] for r in ok])
    rep["n_vertices_per_shape"] = _pct([r["n_vertices"] for r in ok])
    rep["n_active"] = _pct([r["n_active"] for r in ok])
    rep["hausdorff_rel"] = _pct([r["hausdorff_rel"] for r in records if np.isfinite(r.get("hausdorff_rel", np.inf))])
    rep["normal_consistency"] = _pct([r["normal_consistency"] for r in records if "normal_consistency" in r])
    rep["time_per_shape_s"] = _pct([r["time_total_s"] for r in records])
    rep["time_per_shape_s"]["total_min"] = sum(r["time_total_s"] for r in records) / 60
    rep["flag_counts"] = np.sum([r["flag_counts"] for r in ok], axis=0).tolist() if ok else []

    by_id = {r["id"]: r for r in ok}
    rep["per_split"] = {}
    for name, ids in ids_by_split.items():
        rs = [r for r in records if r["id"] in set(ids)]
        a = agg([by_id[i] for i in ids if i in by_id])
        a["n_rejected"] = sum(r.get("status") != "ok" for r in rs)
        rep["per_split"][name] = a
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="processed dataset directory (dataset/scripts/build_dataset.py)")
    ap.add_argument("--split", default="all", help="train | dev | test | all")
    ap.add_argument("--res", type=int, default=64)
    ap.add_argument("--e_over_h", type=float, default=1.0)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--feature_deg", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="process at most this many shapes")
    ap.add_argument("--retry_failed", action="store_true", help="re-run shapes whose record is not ok")
    ap.add_argument("--report_only", action="store_true", help="only rewrite coverage.json")
    args = ap.parse_args()

    split = None if args.split == "all" else args.split
    out = targets_dir(args.data, args.res, args.e_over_h)
    os.makedirs(os.path.join(out, "records"), exist_ok=True)
    ds = OccupancyMeshDataset(args.data, split, res=args.res, order=63, clip=False)
    cfg = {"data": args.data, "split": split, "out": out, "res": args.res, "e_over_h": args.e_over_h,
           "k": args.k, "eps": args.eps, "feature_deg": args.feature_deg, "seed": args.seed}

    todo = []
    for i, sid in enumerate(ds.ids):
        rec = os.path.join(out, "records", sid + ".json")
        if os.path.exists(rec):
            if not args.retry_failed:
                continue
            with open(rec) as f:
                if json.load(f).get("status") == "ok":
                    continue
        todo.append(i)
    if args.report_only:
        todo = []
    if args.limit is not None:
        todo = todo[: args.limit]
    print(f"{len(ds)} shapes in split {args.split}, {len(todo)} to process -> {out}", flush=True)

    t0 = time.time()
    counts = Counter()
    jobs = [(i, cfg) for i in todo]
    if args.workers > 1 and jobs:
        ctx = mp.get_context("spawn")
        with ctx.Pool(args.workers, maxtasksperchild=50) as pool:
            for n, rec in enumerate(pool.imap_unordered(_run, jobs), 1):
                counts[rec["status"]] += 1
                if rec["status"] != "ok":
                    print(f"  {rec['id']}: {rec['status']} ({rec.get('reason')})", flush=True)
                if n % 10 == 0 or n == len(jobs):
                    el = time.time() - t0
                    print(f"  [{n}/{len(jobs)}] {dict(counts)}  {el / n:.2f}s/shape  "
                          f"eta {(len(jobs) - n) * el / n / 60:.1f} min", flush=True)
    else:
        for n, job in enumerate(jobs, 1):
            rec = _run(job)
            counts[rec["status"]] += 1
            msg = rec.get("reason") or f"{rec.get('n_faces')} faces, {rec['time_total_s']}s"
            print(f"  [{n}/{len(jobs)}] {rec['id']}: {rec['status']} ({msg})", flush=True)
    if jobs:
        print(f"done in {(time.time() - t0) / 60:.1f} min: {dict(counts)}")

    records = []
    for sid in ds.ids:
        p = os.path.join(out, "records", sid + ".json")
        if os.path.exists(p):
            with open(p) as f:
                records.append(json.load(f))
    ids_by_split = {}
    sp = os.path.join(args.data, "splits.json")
    if os.path.exists(sp):
        with open(sp) as f:
            ids_by_split = {k: v for k, v in json.load(f).items() if isinstance(v, list)}
        if split is not None:
            ids_by_split = {split: ids_by_split.get(split, ds.ids)}
    rep = coverage_report(records, ids_by_split, args.k)
    rep["split"] = args.split
    rep["n_missing_records"] = len(ds) - len(records)
    _write_json(os.path.join(out, "coverage.json"), rep)
    if records:
        vpv = rep.get("vertices_per_voxel", {})
        print(f"coverage ({rep['n_ok']}/{rep['n_shapes']} ok): in-active {rep.get('frac_vertices_in_active', 0):.5f}, "
              f"per-voxel p99.9 {vpv.get('p99.9')} max {vpv.get('max')}, ring coverage "
              f"{rep.get('ring_coverage', 0):.5f}, rejections {rep['rejections']['by_reason']}")


if __name__ == "__main__":
    main()
