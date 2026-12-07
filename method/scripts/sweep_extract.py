"""
Sweep the extraction threshold tau and merge distance of SlotNet on the dev split.

    python -m method.scripts.sweep_extract --data data/processed/abc --split dev \
        --ckpt results/method/slots/<run>/best.pt [--write_ckpt]
"""

import argparse
import json
import os
import shutil
import sys
import time

os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.5")
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.7")

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from method.inference import load_slot_model, slot_outputs  # noqa: E402
from method.slots import extract_vertices, vertex_f1  # noqa: E402
from method.targets import targets_dir  # noqa: E402

RADII = (0.25, 0.5, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/abc")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--taus", type=float, nargs="+", default=[0.3, 0.35, 0.4, 0.45, 0.5])
    ap.add_argument("--merges", type=float, nargs="+", default=[0.3, 0.4, 0.5])
    ap.add_argument("--ratio_tol", type=float, default=0.05)
    ap.add_argument("--res", type=int, default=64)
    ap.add_argument("--e_over_h", type=float, default=1.0)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--n_shapes", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else
                    ("mps" if torch.backends.mps.is_available() else "cpu"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--write_ckpt", action="store_true")
    args = ap.parse_args()
    device = torch.device(args.device)
    model, ck = load_slot_model(args.ckpt, device)
    h = 2.0 / args.res
    e = args.e_over_h * h
    tdir = targets_dir(args.data, args.res, args.e_over_h)
    from dataset.loader import OccupancyMeshDataset
    ds = OccupancyMeshDataset(args.data, split=args.split, res=args.res, order=63, clip=False, load_surface=False)
    ids = [i for i in range(len(ds.ids)) if os.path.exists(os.path.join(tdir, ds.ids[i] + ".npz"))]
    if args.n_shapes:
        ids = ids[:args.n_shapes]
    grid = [(t, m) for t in args.taus for m in args.merges]
    acc = {g: [] for g in grid}
    t0 = time.time()
    for j, i in enumerate(ids):
        with np.load(os.path.join(tdir, ds.ids[i] + ".npz")) as z:
            V = z["V"].astype(np.float64)
        out, vb, vi = slot_outputs(model, ds[i]["occupancy"], device, eps=args.eps)
        for t, m in grid:
            P = extract_vertices(out, vb, vi, args.res, tau=t, merge_dist=m * h)[0]["P"]
            row = {"ratio": len(P) / max(len(V), 1)}
            for r in RADII:
                p, rc, f = vertex_f1(P, V, r * e)
                row.update({f"P@{r}e": p, f"R@{r}e": rc, f"F1@{r}e": f})
            acc[(t, m)].append(row)
        del out
        if device.type == "mps":
            torch.mps.empty_cache()
        print(f"[{j + 1}/{len(ids)}] {ds.ids[i]} ({time.time() - t0:.0f}s)", flush=True)
    table = []
    for (t, m), rows in acc.items():
        agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]} if rows else {}
        table.append({"tau": t, "merge_dist_h": m, **agg})
    ok = [r for r in table if abs(r["ratio"] - 1.0) <= args.ratio_tol] or table
    best = max(ok, key=lambda r: r["F1@1.0e"])
    res = {"ckpt": os.path.abspath(args.ckpt), "split": args.split, "n_shapes": len(ids), "ratio_tol": args.ratio_tol,
           "table": table, "chosen": best}
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.ckpt)), "extract_sweep.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    for r in sorted(table, key=lambda r: (r["tau"], r["merge_dist_h"])):
        print(f"tau {r['tau']:.2f} merge {r['merge_dist_h']:.2f}h: n_pred/n_gt {r['ratio']:.3f} "
              + " ".join(f"F1@{x}e {r[f'F1@{x}e']:.3f} (R {r[f'R@{x}e']:.3f})" for x in RADII), flush=True)
    print(f"chosen: tau {best['tau']} merge_dist {best['merge_dist_h']} h -> {out}", flush=True)
    if args.write_ckpt:
        backup = os.path.splitext(args.ckpt)[0] + ".orig.pt"
        if not os.path.exists(backup):
            shutil.copy2(args.ckpt, backup)
        ck["args"] = dict(ck.get("args", {}) or {})
        ck["args"]["extract_tau"] = float(best["tau"])
        ck["args"]["extract_merge_dist_h"] = float(best["merge_dist_h"])
        torch.save(ck, args.ckpt)
        print(f"stored in {args.ckpt} (original kept as {backup})", flush=True)


if __name__ == "__main__":
    main()
