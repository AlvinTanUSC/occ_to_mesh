"""
Evaluate predicted meshes against the dataset ground truth (all / thick / thin shapes).

    python evaluation/scripts/evaluate.py --data data/processed/abc --split test \
        --pred_dirs results/baselines/* results/method/meshes/<run> --include_gt --out results/eval
"""

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys

import numpy as np
import trimesh

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from evaluation.metrics import mesh_metrics, nmc_metrics, sample_surface
from evaluation.validity import validity_metrics

MESH_EXTS = (".ply", ".obj", ".off", ".stl")
COLUMNS = ["chamfer_l1", "chamfer_l2", "fscore", "normal_consistency", "watertight",
           "self_intersect_frac", "n_faces", "time_s",
           "nmc_cd_l1", "nmc_cd_l2", "nmc_f1", "nmc_nc", "nmc_ecd", "nmc_ef1"]


def thinness(occ: np.ndarray) -> float:
    """Fraction of occupied volume in partially filled voxels (high = thin parts)."""
    part = (occ > 1e-3) & (occ < 1 - 1e-3)
    return float(occ[part].sum() / max(occ.sum(), 1e-12))


def find_mesh(pred_dir: str, sid: str):
    for ext in MESH_EXTS:
        p = os.path.join(pred_dir, sid + ext)
        if os.path.exists(p):
            return p
    return None


def summarize(rows, ids):
    sel = [r for r in rows if r["id"] in ids]
    out = {"n": len(sel)}
    for c in COLUMNS:
        vals = np.array([r[c] for r in sel if r.get(c) is not None], dtype=float)
        out[c] = float(np.nanmean(vals)) if vals.size else float("nan")
    out["failed"] = int(sum(r["n_faces"] == 0 for r in sel))
    return out


def evaluate_shape(job):
    """Evaluate all requested methods for one shape, independently of other shapes."""
    data, sid, methods, times, n_samples, bound, tau, merge, no_nmc = job
    with np.load(os.path.join(data, "shapes", sid + ".npz")) as z:
        gv, gf = z["vertices"], z["faces"]
        if "surface_points" in z.files:
            gpts, gnrm = z["surface_points"].astype(np.float64), z["surface_normals"].astype(np.float64)
        else:
            gpts, gnrm = sample_surface(gv, gf, n_samples, seed=1)
        thickness = thinness(z["occ_exact_32"])
    result = {}
    for name, pred_dir in methods:
        if pred_dir is None:
            v, f = gv, gf
        else:
            path = find_mesh(pred_dir, sid)
            if path is None:
                v, f = np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
            else:
                mesh = trimesh.load(path, force="mesh", process=False)
                v, f = np.asarray(mesh.vertices), np.asarray(mesh.faces)
        row = {"id": sid, "thinness": thickness, "time_s": times.get(name)}
        row.update(mesh_metrics(v, f, gv, gf, gpts, gnrm, n_samples, bound, tau))
        if not no_nmc:
            row.update(nmc_metrics(v, f, gv, gf, n_samples))
        row.update(validity_metrics(v, f, merge=merge))
        result[name] = row
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--pred_dirs", nargs="*", default=[])
    ap.add_argument("--include_gt", action="store_true",
                    help="also evaluate the GT mesh itself (sampling-noise floor)")
    ap.add_argument("--n_samples", type=int, default=100_000)
    ap.add_argument("--tau", type=float, default=0.005, help="F-score threshold, fraction of bbox")
    ap.add_argument("--bound", type=float, default=0.9375, help="dataset normalisation half-extent")
    ap.add_argument("--max_shapes", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1, help="independent CPU evaluation processes")
    ap.add_argument("--merge_vertices", action="store_true",
                    help="weld coincident vertices before validity checks (for triangle-soup outputs)")
    ap.add_argument("--no_nmc", action="store_true",
                    help="skip the NMC/NDC-protocol metrics (nmc_* columns)")
    ap.add_argument("--out", default="results/eval")
    args = ap.parse_args()
    if args.workers < 1:
        ap.error("--workers must be positive")

    with open(os.path.join(args.data, "splits.json")) as f:
        ids = json.load(f)[args.split][: args.max_shapes]

    methods = [(os.path.basename(os.path.normpath(d)), d) for d in args.pred_dirs if os.path.isdir(d)]
    if args.include_gt:
        methods.insert(0, ("gt_mesh", None))
    os.makedirs(args.out, exist_ok=True)

    times = {}
    for name, pred_dir in methods:
        times[name] = {}
        if pred_dir and os.path.exists(os.path.join(pred_dir, "meta.json")):
            with open(os.path.join(pred_dir, "meta.json")) as f:
                times[name] = json.load(f).get("time_s", {})
    jobs = [(args.data, sid, methods, {name: times[name].get(sid) for name, _ in methods},
             args.n_samples, args.bound, args.tau, args.merge_vertices, args.no_nmc) for sid in ids]
    collected = {name: {} for name, _ in methods}
    thin = {}

    def collect(results):
        for i, result in enumerate(results, 1):
            for name, row in result.items():
                collected[name][row["id"]] = row
                thin[row["id"]] = row["thinness"]
            if i % 25 == 0 or i == len(ids):
                print(f"evaluated {i}/{len(ids)} shapes x {len(methods)} methods", flush=True)

    if args.workers > 1:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            collect(pool.imap_unordered(evaluate_shape, jobs))
    else:
        collect(map(evaluate_shape, jobs))
    med = float(np.median(list(thin.values())))
    groups = {"all": set(ids),
              "thick": {s for s in ids if thin[s] <= med},
              "thin": {s for s in ids if thin[s] > med}}
    summary = {}
    for name, _ in methods:
        rows = [collected[name][sid] for sid in ids]
        with open(os.path.join(args.out, f"{name}.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        summary[name] = {g: summarize(rows, s) for g, s in groups.items()}

    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump({"split": args.split, "tau": args.tau, "thin_median": med, "methods": summary}, fh, indent=1)

    for g in ("all", "thick", "thin"):
        print(f"\n[{g}] {len(groups[g])} shapes  (distances in bbox units; F-score @ {args.tau:.1%} bbox)")
        print(f"{'method':<28} {'CD-L1e3':>8} {'CD-L2e5':>8} {'F':>6} {'NC':>6} {'WT%':>5} {'SI%':>6} {'#faces':>8} {'time':>7} {'empty':>5}")
        for name, s in summary.items():
            r = s[g]
            t = f"{r['time_s']:.3f}" if np.isfinite(r["time_s"]) else "-"
            print(f"{name:<28} {1e3 * r['chamfer_l1']:8.3f} {1e5 * r['chamfer_l2']:8.3f} {r['fscore']:6.3f} "
                  f"{r['normal_consistency']:6.3f} {100 * r['watertight']:5.1f} {100 * r['self_intersect_frac']:6.2f} "
                  f"{r['n_faces']:8.0f} {t:>7} {r['failed']:5d}")
        if args.no_nmc:
            continue
        print(f"  NMC/NDC protocol (GT bbox diagonal = 1, point-to-point; F1 @ 0.003, EF1 @ 0.005)")
        print(f"  {'method':<26} {'CD1e3':>8} {'CD2e5':>8} {'F1':>6} {'NC':>6} {'ECDe5':>8} {'EF1':>6}")
        for name, s in summary.items():
            r = s[g]
            print(f"  {name:<26} {1e3 * r['nmc_cd_l1']:8.3f} {1e5 * r['nmc_cd_l2']:8.3f} {r['nmc_f1']:6.3f} "
                  f"{r['nmc_nc']:6.3f} {1e5 * r['nmc_ecd']:8.3f} {r['nmc_ef1']:6.3f}")


if __name__ == "__main__":
    main()
