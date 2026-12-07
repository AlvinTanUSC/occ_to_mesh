"""
Collect per-shape records into index.jsonl and a random train/dev/test split.

    python dataset/scripts/make_splits.py --out data/processed/abc --n_shapes 6000 --split 4500 750 750
"""

import argparse
import glob
import json
import os
from collections import Counter

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="dataset directory written by build_dataset.py")
    ap.add_argument("--n_shapes", type=int, default=None)
    ap.add_argument("--split", type=float, nargs=3, default=[4500, 750, 750])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    records = []
    for p in sorted(glob.glob(os.path.join(args.out, "records", "*.json"))):
        with open(p) as f:
            records.append(json.load(f))
    status = Counter(r["status"] for r in records)
    reasons = Counter(r.get("reason", "").split(" ")[0] for r in records if r["status"] != "ok")
    ok = [r for r in records if r["status"] == "ok"
          and os.path.exists(os.path.join(args.out, "shapes", r["id"] + ".npz"))]
    print(f"records: {dict(status)}; rejection reasons: {dict(reasons)}")

    with open(os.path.join(args.out, "index.jsonl"), "w") as f:
        for r in ok:
            f.write(json.dumps({k: v for k, v in r.items() if k != "config"}) + "\n")

    ids = np.array(sorted(r["id"] for r in ok))
    rng = np.random.default_rng(args.seed)
    ids = ids[rng.permutation(len(ids))]
    if args.n_shapes is not None:
        if args.n_shapes > len(ids):
            print(f"warning: only {len(ids)} valid shapes, requested {args.n_shapes}")
        ids = ids[: args.n_shapes]
        sizes = [int(s) for s in args.split]
        if sum(sizes) != len(ids):
            frac = np.array(sizes, dtype=float) / sum(sizes)
            sizes = [int(round(f * len(ids))) for f in frac[:2]]
            sizes.append(len(ids) - sum(sizes))
    else:
        frac = np.array(args.split, dtype=float) / sum(args.split)
        sizes = [int(round(f * len(ids))) for f in frac[:2]]
        sizes.append(len(ids) - sum(sizes))

    splits = {"train": ids[: sizes[0]].tolist(),
              "dev": ids[sizes[0]: sizes[0] + sizes[1]].tolist(),
              "test": ids[sizes[0] + sizes[1]:].tolist(),
              "seed": args.seed}
    with open(os.path.join(args.out, "splits.json"), "w") as f:
        json.dump(splits, f, indent=1)
    print(f"index: {len(ok)} shapes; splits: train {len(splits['train'])}, "
          f"dev {len(splits['dev'])}, test {len(splits['test'])}")


if __name__ == "__main__":
    main()
