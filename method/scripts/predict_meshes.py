"""
End-to-end inference (occupancy -> SlotNet -> RingNet -> assembly -> closure) on a split.

    python -m method.scripts.predict_meshes --data data/processed/abc --split test \
        --slots_ckpt <slots best.pt> --rings_ckpt <rings best.pt> --out results/method/meshes/<run>
"""

import argparse
import json
import os
import sys
import time

os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.5")
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.7")

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from method.inference import load_ring_model, load_slot_model, reconstruct  # noqa: E402


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    return x


def _save_ply(path, V, F):
    import trimesh
    trimesh.Trimesh(np.asarray(V, np.float32), np.asarray(F, np.int64), process=False).export(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/abc")
    ap.add_argument("--split", default="test")
    ap.add_argument("--slots_ckpt", required=True)
    ap.add_argument("--rings_ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else
                    ("mps" if torch.backends.mps.is_available() else "cpu"))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="first N shapes of the shard only (0 = all)")
    ap.add_argument("--res", type=int, default=64)
    ap.add_argument("--order", type=int, default=63)
    ap.add_argument("--e_over_h", type=float, default=1.0)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--merge_dist", type=float, default=None, help="vertex merge distance in units of h")
    ap.add_argument("--head_chunk", type=int, default=16384)
    ap.add_argument("--ring_chunk", type=int, default=4096)
    ap.add_argument("--beam", type=int, default=1)
    ap.add_argument("--normal_orientation", choices=["occupancy", "none"], default="occupancy")
    ap.add_argument("--no_exist_feature", action="store_true", help="exist feature = 1 (as in phase-B training)")
    ap.add_argument("--no_flags", action="store_true", help="sharp feature = (1, 0, 0)")
    ap.add_argument("--fill_holes_max", type=int, default=8)
    ap.add_argument("--min_component_frac", type=float, default=0.005)
    ap.add_argument("--close_holes", choices=["none", "fill8", "full"], default="full")
    ap.add_argument("--bridge_gap", type=float, default=1.5, help="island bridging distance in units of e (0 = off)")
    ap.add_argument("--no_chord_gate", action="store_true")
    ap.add_argument("--dp_max", type=int, default=40)
    ap.add_argument("--one_vote_min_contact", type=int, default=2)
    ap.add_argument("--join_fans", action="store_true")
    ap.add_argument("--partial_rings", action="store_true")
    ap.add_argument("--redecode_rim", type=int, default=0)
    ap.add_argument("--late_drop", action="store_true")
    args = ap.parse_args()

    device = torch.device(args.device)
    slot_model, ck_a = load_slot_model(args.slots_ckpt, device)
    ring_model, ck_b = load_ring_model(args.rings_ckpt, device)
    a_args = ck_a.get("args", {}) or {}
    tau = args.tau if args.tau is not None else float(a_args.get("extract_tau", 0.5))
    mdh = args.merge_dist if args.merge_dist is not None else float(a_args.get("extract_merge_dist_h", 0.3))
    no_flags = args.no_flags or bool((ck_b.get("args", {}) or {}).get("no_flags", False))
    cfg = {"res": args.res, "e_over_h": args.e_over_h, "eps": args.eps, "tau": tau, "merge_dist_h": mdh,
           "head_chunk": args.head_chunk, "ring_chunk": args.ring_chunk, "beam": args.beam,
           "normal_orientation": args.normal_orientation, "use_exist": not args.no_exist_feature,
           "use_sharp": not no_flags, "fill_holes_max": args.fill_holes_max,
           "min_component_frac": args.min_component_frac, "close_holes": args.close_holes,
           "bridge_gap_e": args.bridge_gap, "chord_gate": not args.no_chord_gate, "dp_max": args.dp_max,
           "one_vote_min_contact": args.one_vote_min_contact, "join_fans": args.join_fans,
           "partial_rings": args.partial_rings, "redecode_rim": args.redecode_rim, "late_drop": args.late_drop}
    config = {"slots_checkpoint": os.path.abspath(args.slots_ckpt), "slots_step": ck_a.get("step"),
              "rings_checkpoint": os.path.abspath(args.rings_ckpt), "rings_step": ck_b.get("step"),
              "order": args.order, "split": args.split, "uses_gt_at_inference": False, **cfg}

    from dataset.loader import OccupancyMeshDataset
    ds = OccupancyMeshDataset(args.data, split=args.split, res=args.res, order=args.order, clip=False,
                              load_surface=False)
    mine = list(range(args.shard, len(ds.ids), args.num_shards))
    if args.limit:
        mine = mine[:args.limit]
    os.makedirs(os.path.join(args.out, "records"), exist_ok=True)
    print(f"{len(mine)} shapes (shard {args.shard}/{args.num_shards}) on {device}; tau {tau}, merge {mdh} h, "
          f"close_holes {args.close_holes}", flush=True)
    times = {}
    t_start = time.time()
    for j, i in enumerate(mine):
        sid = ds.ids[i]
        rpath = os.path.join(args.out, "records", sid + ".json")
        if os.path.exists(rpath):
            with open(rpath) as f:
                times[sid] = json.load(f).get("time_s", 0.0)
            continue
        item = ds[i]
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        try:
            res = reconstruct(slot_model, ring_model, item["occupancy"], device, cfg)
            rec = res["record"]
            rec.pop("vertices", None)
            rec = {"id": sid, "status": "ok", "config": config, **rec}
            V, F = res["V"], res["F"]
        except Exception as ex:
            rec = {"id": sid, "status": "error", "config": config, "error": f"{type(ex).__name__}: {ex}"[:500],
                   "empty": True, "time_s": 0.0, "n_vertices": 0, "n_faces": 0}
            V, F = np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32)
        if device.type == "cuda":
            rec["cuda_peak_allocated_gb"] = torch.cuda.max_memory_allocated(device) / 1e9
        _save_ply(os.path.join(args.out, sid + ".ply"), V, F)
        with open(rpath, "w") as f:
            json.dump(_jsonable(rec), f, indent=1)
        times[sid] = rec.get("time_s", 0.0)
        cl = rec.get("closure") or {}
        print(f"[{j + 1}/{len(mine)}] {sid}: {rec['n_vertices']} vertices, {rec['n_faces']} faces, "
              f"{rec.get('time_s', 0):.2f}s, active={rec.get('n_active')}, kept rings={rec.get('n_rings_kept')}, "
              f"raw WT={rec.get('watertight_raw')}, added area {cl.get('added_area_frac', 0):.3f}", flush=True)
        if device.type == "mps":
            torch.mps.empty_cache()
    shard_meta = {"config": config, "split": args.split, "shard": args.shard, "num_shards": args.num_shards,
                  "time_s": times, "wall_s": time.time() - t_start}
    with open(os.path.join(args.out, f"meta.shard{args.shard}.json"), "w") as f:
        json.dump(_jsonable(shard_meta), f, indent=1)
    metas = [os.path.join(args.out, f"meta.shard{k}.json") for k in range(args.num_shards)]
    if all(os.path.exists(p) for p in metas):
        t_all = {}
        for p in metas:
            with open(p) as f:
                t_all.update(json.load(f)["time_s"])
        with open(os.path.join(args.out, "meta.json"), "w") as f:
            json.dump(_jsonable({"config": config, "split": args.split, "time_s": t_all,
                                 "timing_note": "Phase A+B on --device plus CPU assembly/closure, "
                                                "excluding file loading/export"}), f, indent=1)


if __name__ == "__main__":
    main()
