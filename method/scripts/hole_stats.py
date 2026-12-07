"""
Boundary-loop and closure statistics of a directory of predicted meshes.

    python method/scripts/hole_stats.py --pred_dir results/method/meshes/<run> --records
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from method.assemble import boundary_loops  # noqa: E402

QS = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0)


def _faces(path):
    import trimesh
    m = trimesh.load(path, process=False, force="mesh")
    return np.asarray(getattr(m, "faces", np.zeros((0, 3))), dtype=np.int64).reshape(-1, 3)


def _mpq(x):
    """Median [p10, p90] of finite values."""
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=np.float64)
    if not len(x):
        return None
    return {"median": float(np.median(x)), "p10": float(np.quantile(x, 0.1)), "p90": float(np.quantile(x, 0.9)),
            "mean": float(np.mean(x)), "n": int(len(x))}


def loop_stats(pred_dir):
    files = sorted(glob.glob(os.path.join(pred_dir, "*.ply")))
    lens_all, per_shape, largest, n_empty, n_closed = [], [], [], 0, 0
    for f in files:
        F = _faces(f)
        if len(F) == 0:
            n_empty += 1
            continue
        L = [len(lp) for lp in boundary_loops(F)]
        lens_all += L
        per_shape.append(len(L))
        largest.append(max(L) if L else 0)
        n_closed += not L
    out = {"n_files": len(files), "n_empty": n_empty, "n_nonempty": len(per_shape),
           "n_without_open_loops": n_closed, "n_loops_total": len(lens_all)}
    if lens_all:
        out["loop_len_quantiles"] = dict(zip([f"q{int(100 * q)}" for q in QS],
                                             np.quantile(lens_all, QS).astype(float).tolist()))
        out["n_loops_le_8"] = int(sum(1 for x in lens_all if x <= 8))
        hist_edges = [3, 9, 17, 33, 65, 129, 257, 513, 1025, 10 ** 9]
        h, _ = np.histogram(lens_all, bins=hist_edges)
        out["loop_len_hist"] = {f"{hist_edges[i]}-{hist_edges[i + 1] - 1}": int(c) for i, c in enumerate(h)}
    if per_shape:
        out["loops_per_shape"] = {"median": float(np.median(per_shape)), "p90": float(np.quantile(per_shape, 0.9)),
                                  "max": int(max(per_shape))}
        out["largest_loop_per_shape"] = {"median": float(np.median(largest)),
                                         "p90": float(np.quantile(largest, 0.9)), "max": int(max(largest))}
        out["frac_shapes_largest_loop_le"] = {str(c): float(np.mean(np.asarray(largest) <= c))
                                              for c in (16, 32, 64, 128, 256)}
    return out


def record_stats(pred_dir):
    recs = []
    for p in sorted(glob.glob(os.path.join(pred_dir, "records", "*.json"))):
        with open(p) as f:
            recs.append(json.load(f))
    out = {"n_records": len(recs)}
    pm = [r.get("input_record", r) for r in recs]
    pm = [r for r in pm if isinstance(r, dict) and "assembly" in r and r.get("n_predicted_vertices")]
    if pm:
        V = np.array([r["n_predicted_vertices"] for r in pm], dtype=np.float64)
        A = [r["assembly"] for r in pm]
        g = lambda k: np.array([float(a.get(k, np.nan)) for a in A])
        r_ = lambda k: np.array([float(r.get(k, np.nan)) for r in pm])
        out["assembly"] = {
            "n": len(pm),
            "rings_kept_per_V": _mpq(r_("n_rings_kept") / V),
            "rings_winding_rejected_per_V": _mpq(r_("n_rings_winding_rejected") / V),
            "rings_empty_per_V": _mpq(r_("n_rings_empty") / V),
            "normals_flipped_per_V": _mpq(r_("n_normals_flipped") / V),
            "votes3_per_2V": _mpq(g("n_votes_3") / (2 * V)),
            "votes2_per_2V": _mpq(g("n_votes_2") / (2 * V)),
            "votes1_per_2V": _mpq(g("n_votes_1") / (2 * V)),
            "inserted_per_2V": _mpq(g("n_inserted") / (2 * V)),
            "fan_repair_removed_per_inserted": _mpq(g("n_removed_fan_repair") / np.maximum(g("n_inserted"), 1)),
            "boundary_edges_before_fill_per_V": _mpq(g("n_boundary_edges_before_fill") / V),
            "holes_filled": _mpq(g("n_filled_holes")),
            "open_loops_left": _mpq(g("n_open_loops_left")),
            "components_removed": _mpq(g("n_components_removed")),
            "watertight": int(np.nansum(g("watertight"))),
            "watertight_after_insertion": int(np.nansum(
                [float(a.get("watertight_after_insertion", a.get("watertight_before_repair", 0))) for a in A])),
        }
    cl = [r["closure"] for r in recs if isinstance(r.get("closure"), dict)]
    cl += [r["assembly"]["closure"] for r in recs
           if isinstance(r.get("assembly"), dict) and isinstance(r["assembly"].get("closure"), dict)]
    if cl:
        out["closure"] = {k: _mpq([c.get(k) for c in cl]) for k in
                          ("added_area_frac", "n_loops", "n_bridges", "n_split_chords", "n_steiner", "n_dp",
                           "n_faces_added", "max_loop_len", "time_s")}
        out["closure"]["shapes_with_steiner"] = int(sum(c.get("n_steiner", 0) > 0 for c in cl))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dir", required=True)
    ap.add_argument("--records", action="store_true", help="also aggregate records/<id>.json")
    ap.add_argument("--out", default=None, help="output json (default <pred_dir>/hole_stats.json)")
    args = ap.parse_args()
    res = {"pred_dir": os.path.abspath(args.pred_dir), "loops": loop_stats(args.pred_dir)}
    rdir = os.path.join(args.pred_dir, "records")
    if args.records or os.path.isdir(rdir):
        res["records"] = record_stats(args.pred_dir)
    out = args.out or os.path.join(args.pred_dir, "hole_stats.json")
    try:
        with open(out, "w") as f:
            json.dump(res, f, indent=1)
        res["written_to"] = out
    except OSError as ex:
        res["write_error"] = str(ex)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
