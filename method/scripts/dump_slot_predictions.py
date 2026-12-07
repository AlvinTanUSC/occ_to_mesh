"""
Cache SlotNet predictions, used to train the ring model on predicted vertex sets.

    python -m method.scripts.dump_slot_predictions --data data/processed/abc --splits train dev \
        --ckpt results/method/slots/<run>/best.pt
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

from method.inference import load_slot_model, predict_vertices  # noqa: E402
from method.targets import targets_dir  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/abc")
    ap.add_argument("--splits", nargs="+", default=["train", "dev"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default=None, help="default <data>/slotpred_<checkpoint run name>")
    ap.add_argument("--res", type=int, default=64)
    ap.add_argument("--e_over_h", type=float, default=1.0)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--merge_dist", type=float, default=None, help="units of h")
    ap.add_argument("--head_chunk", type=int, default=16384)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else
                    ("mps" if torch.backends.mps.is_available() else "cpu"))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    device = torch.device(args.device)
    model, ck = load_slot_model(args.ckpt, device)
    a = ck.get("args", {}) or {}
    tau = args.tau if args.tau is not None else float(a.get("extract_tau", 0.5))
    mdh = args.merge_dist if args.merge_dist is not None else float(a.get("extract_merge_dist_h", 0.3))
    run = os.path.basename(os.path.dirname(os.path.abspath(args.ckpt)))
    out = args.out or os.path.join(args.data, f"slotpred_{run}")
    os.makedirs(out, exist_ok=True)
    h = 2.0 / args.res
    tdir = targets_dir(args.data, args.res, args.e_over_h)
    from dataset.loader import OccupancyMeshDataset
    n_done = 0
    t0 = time.time()
    for split in args.splits:
        ds = OccupancyMeshDataset(args.data, split=split, res=args.res, order=63, clip=False, load_surface=False)
        ids = [i for i in range(len(ds.ids)) if os.path.exists(os.path.join(tdir, ds.ids[i] + ".npz"))]
        ids = ids[args.shard::args.num_shards]
        if args.limit:
            ids = ids[:args.limit]
        for j, i in enumerate(ids):
            sid = ds.ids[i]
            path = os.path.join(out, sid + ".npz")
            if os.path.exists(path):
                continue
            pv = predict_vertices(model, ds[i]["occupancy"], device, res=args.res, eps=args.eps, tau=tau,
                                  merge_dist=mdh * h, head_chunk=args.head_chunk)
            np.savez_compressed(path + ".tmp.npz", P=pv["P"].astype(np.float32),
                                normals=pv["normals"].astype(np.float32), exist=pv["exist"].astype(np.float32),
                                sharp=pv["sharp"].astype(np.float32))
            os.replace(path + ".tmp.npz", path)
            n_done += 1
            if (j + 1) % 50 == 0:
                print(f"[{split}] {j + 1}/{len(ids)} ({time.time() - t0:.0f}s)", flush=True)
            if device.type == "mps":
                torch.mps.empty_cache()
    if args.shard == 0:
        with open(os.path.join(out, "info.json"), "w") as f:
            json.dump({"ckpt": os.path.abspath(args.ckpt), "step": ck.get("step"), "tau": tau, "merge_dist_h": mdh,
                       "eps": args.eps, "res": args.res, "splits": args.splits,
                       "normal_orientation": "occupancy"}, f, indent=1)
    print(f"wrote {n_done} shapes to {out} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
