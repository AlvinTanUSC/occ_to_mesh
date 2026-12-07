"""
Build the moment / occupancy / mesh dataset from a directory of meshes (resumable, shardable).

    python dataset/scripts/build_dataset.py --src data/raw/abc/abc_0000_obj_v00 --out data/processed/abc \
        --method exact --device cuda --float32 --workers 4
"""

import os
import sys

# One BLAS thread per worker; must be set before numpy is imported (spawned workers re-import this module).
if "--workers" in sys.argv and int(sys.argv[sys.argv.index("--workers") + 1]) > 1:
    for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(_var, "1")

import argparse
import glob
import json
import multiprocessing as mp
import time
from dataclasses import asdict, fields

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from dataset.pipeline import BuildConfig, process_shape, shape_id_from_path

MESH_EXTS = (".obj", ".off", ".ply", ".stl")


def find_meshes(src: str):
    paths = [p for p in glob.glob(os.path.join(src, "**", "*"), recursive=True)
             if p.lower().endswith(MESH_EXTS)]
    return sorted(paths)


def _run(args):
    path, out, cfg = args
    return process_shape(path, out, cfg)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="directory searched recursively for meshes")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="process at most this many meshes")
    ap.add_argument("--retry_failed", action="store_true", help="re-run shapes whose record is not ok")
    d = BuildConfig()
    ap.add_argument("--order", type=int, default=d.order)
    ap.add_argument("--input_order", type=int, default=d.input_order)
    ap.add_argument("--resolutions", type=int, nargs="+", default=d.resolutions)
    ap.add_argument("--n_rays", type=int, default=d.n_rays)
    ap.add_argument("--moment_rays", type=int, default=d.moment_rays)
    ap.add_argument("--method", choices=["exact", "rays"], default=d.method)
    ap.add_argument("--device", default=d.device)
    ap.add_argument("--float32", action="store_true")
    ap.add_argument("--moment_chunk_points", type=int, default=d.moment_chunk_points,
                    help="quadrature points per GPU chunk (lower to reduce GPU memory)")
    ap.add_argument("--bound", type=float, default=d.bound)
    ap.add_argument("--max_faces", type=int, default=d.max_faces)
    ap.add_argument("--n_surface", type=int, default=d.n_surface)
    ap.add_argument("--max_overlap", type=float, default=d.max_overlap,
                    help="reject meshes whose shells overlap by more than this fraction of the volume")
    args = ap.parse_args()

    cfg = BuildConfig(**{f.name: getattr(args, f.name) for f in fields(BuildConfig) if hasattr(args, f.name)})
    os.makedirs(os.path.join(args.out, "shapes"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "records"), exist_ok=True)
    with open(os.path.join(args.out, f"config_shard{args.shard}.json"), "w") as f:
        json.dump({"src": os.path.abspath(args.src), **asdict(cfg)}, f, indent=1)

    paths = find_meshes(args.src)[args.shard::args.num_shards]
    todo = []
    for p in paths:
        rec = os.path.join(args.out, "records", shape_id_from_path(p) + ".json")
        if os.path.exists(rec):
            if not args.retry_failed:
                continue
            with open(rec) as f:
                if json.load(f).get("status") == "ok":
                    continue
        todo.append(p)
    if args.limit is not None:
        todo = todo[: args.limit]
    print(f"{len(paths)} meshes in shard {args.shard}/{args.num_shards}, {len(todo)} to process "
          f"(method={cfg.method}, device={cfg.device}, order={cfg.order})", flush=True)

    t0 = time.time()
    counts = {"ok": 0, "rejected": 0, "error": 0}
    jobs = [(p, args.out, cfg) for p in todo]
    if args.workers > 1:
        ctx = mp.get_context("spawn")
        with ctx.Pool(args.workers, maxtasksperchild=50) as pool:
            results = pool.imap_unordered(_run, jobs)
            for i, rec in enumerate(results, 1):
                counts[rec["status"]] += 1
                if i % 10 == 0 or i == len(jobs):
                    el = time.time() - t0
                    print(f"  [{i}/{len(jobs)}] {counts}  {el / i:.1f}s/shape  eta {(len(jobs) - i) * el / i / 60:.1f} min",
                          flush=True)
    else:
        for i, job in enumerate(jobs, 1):
            rec = _run(job)
            counts[rec["status"]] += 1
            msg = rec.get("reason", f"{rec.get('n_faces')} faces, {rec['time_total_s']}s")
            print(f"  [{i}/{len(jobs)}] {rec['id']}: {rec['status']} ({msg})", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min: {counts}")


if __name__ == "__main__":
    main()
