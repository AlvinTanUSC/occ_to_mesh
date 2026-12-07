"""
Train (or fine-tune with --init_ckpt) the vertex network SlotNet.

    torchrun --standalone --nproc_per_node=8 -m method.scripts.train_slots --data data/processed/abc \
        --batch 8 --epochs 10
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np

# Cap the MPS allocator before torch is imported, so a runaway batch fails instead of swapping.
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.5")
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.7")

import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from dataset.loader import OccupancyMeshDataset  # noqa: E402
from method import distributed as D  # noqa: E402
from method.slots import (SlotNet, augment, count_parameters, extract_vertices, make_input,  # noqa: E402
                          slot_loss, slot_tensors, vertex_f1)

RADII = (0.25, 0.5, 1.0)


class LazyShapes:
    """Real shapes read from disk on every access instead of held in memory."""

    def __init__(self, ds, tdir, idx):
        self.ds, self.tdir, self.idx = ds, tdir, list(idx)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, j):
        if isinstance(j, slice):
            return LazyShapes(self.ds, self.tdir, self.idx[j])
        i = self.idx[j]
        sid = self.ds.ids[i]
        item = self.ds[i]
        with np.load(os.path.join(self.tdir, sid + ".npz")) as z:
            return {"id": sid, "occupancy": item["occupancy"].astype(np.float32),
                    "V": z["V"].astype(np.float32), "normals": z["normals"].astype(np.float32),
                    "flags": z["flags"].astype(np.int8), "active_idx": z["active_idx"].astype(np.int64),
                    "slot_vid": z["slot_vid"].astype(np.int64)}

    def __iter__(self):
        return (self[j] for j in range(len(self)))


def load_real(root, split, res, e_over_h, max_shapes=None):
    tdir = os.path.join(root, f"targets_R{res}_e{e_over_h}")
    ds = OccupancyMeshDataset(root, split, res=res, order=63, clip=False, load_surface=False)
    idx, missing = [], 0
    for i, sid in enumerate(ds.ids):
        if max_shapes is not None and len(idx) >= max_shapes:
            break
        if not os.path.exists(os.path.join(tdir, sid + ".npz")):
            missing += 1
            continue
        idx.append(i)
    print(f"[data] {split}: {len(idx)} shapes with targets, {missing} skipped (no targets in {tdir})", flush=True)
    return LazyShapes(ds, tdir, idx)


def _active_soft(occ, eps):
    """Fallback band for synthetic data."""
    act = (occ > eps) & (occ < 1 - eps)
    s = occ > 0.5
    for a in range(3):
        d = np.diff(s, axis=a)
        lo = [slice(None)] * 3; hi = [slice(None)] * 3
        lo[a] = slice(0, -1); hi[a] = slice(1, None)
        act[tuple(lo)] |= d
        act[tuple(hi)] |= d
    dil = act.copy()
    for a in range(3):
        dil |= np.roll(act, 1, a) & (np.arange(occ.shape[a]) > 0).reshape([-1 if b == a else 1 for b in range(3)])
        dil |= np.roll(act, -1, a) & (np.arange(occ.shape[a]) < occ.shape[a] - 1).reshape([-1 if b == a else 1 for b in range(3)])
    return dil


def _slot_assign(V, active, res, k):
    h = 2.0 / res
    idx = np.argwhere(active)
    lin_act = np.ravel_multi_index(idx.T, active.shape)
    vox = np.clip(np.floor((V + 1) / h), 0, res - 1).astype(np.int64)
    lin = np.ravel_multi_index(vox.T, active.shape)
    row = np.searchsorted(lin_act, lin)
    ok = (row < len(lin_act)) & (lin_act[np.minimum(row, len(lin_act) - 1)] == lin)
    d = np.linalg.norm(V - (-1 + (vox + 0.5) * h), axis=1)
    sv = -np.ones((len(idx), k), np.int64)
    order = np.lexsort((d, row))
    order = order[ok[order]]
    r = row[order]
    first = np.r_[0, np.nonzero(np.diff(r))[0] + 1]
    rank = np.arange(len(r)) - np.repeat(first, np.diff(np.r_[first, len(r)]))
    keep = rank < k
    sv[r[keep], rank[keep]] = order[keep]
    return idx, sv, int((~ok).sum()), int((~keep).sum())


def synthetic_shape(seed, res=64, e_over_h=1.0, k=4, eps=0.02, ss=4):
    """Random sphere / box / torus with occupancy fractions and Poisson-disk target vertices."""
    rng = np.random.default_rng(seed)
    h = 2.0 / res
    e = e_over_h * h
    kind = ["sphere", "box", "torus"][seed % 3]
    c = rng.uniform(-0.15, 0.15, 3)
    seeds, seed_flags = np.zeros((0, 3)), np.zeros(0, np.int8)
    n_dense = 60000
    if kind == "sphere":
        r = rng.uniform(0.35, 0.75)
        sdf = lambda p: np.linalg.norm(p - c, axis=-1) - r
        u = rng.normal(size=(n_dense, 3)); u /= np.linalg.norm(u, axis=1, keepdims=True)
        X, N = c + r * u, u
    elif kind == "box":
        b = rng.uniform(0.25, 0.7, 3)
        def sdf(p):
            q = np.abs(p - c) - b
            return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0)
        area = np.array([b[1] * b[2], b[0] * b[2], b[0] * b[1]])
        ax = rng.choice(3, n_dense, p=area / area.sum())
        sg = rng.choice([-1.0, 1.0], n_dense)
        X = rng.uniform(-1, 1, (n_dense, 3)) * b
        X[np.arange(n_dense), ax] = sg * b[ax]
        N = np.zeros((n_dense, 3)); N[np.arange(n_dense), ax] = sg
        X = X + c
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float) * b
        edges = []
        for a in range(3):
            m = max(int(round(2 * b[a] / e)), 1)
            t = np.linspace(-b[a], b[a], m + 1)[1:-1]
            for s1 in (-1, 1):
                for s2 in (-1, 1):
                    o = [x for x in range(3) if x != a]
                    p = np.zeros((len(t), 3)); p[:, a] = t; p[:, o[0]] = s1 * b[o[0]]; p[:, o[1]] = s2 * b[o[1]]
                    edges.append(p)
        seeds = np.concatenate([corners, *edges]) + c
        seed_flags = np.r_[np.full(8, 2), np.ones(len(seeds) - 8)].astype(np.int8)
    else:
        R0, r0 = rng.uniform(0.4, 0.6), rng.uniform(0.12, 0.25)
        def sdf(p):
            q = p - c
            return np.sqrt((np.linalg.norm(q[..., :2], axis=-1) - R0) ** 2 + q[..., 2] ** 2) - r0
        th = rng.uniform(0, 2 * np.pi, 4 * n_dense); ph = rng.uniform(0, 2 * np.pi, 4 * n_dense)
        acc = rng.uniform(0, 1, 4 * n_dense) < (R0 + r0 * np.cos(ph)) / (R0 + r0)
        th, ph = th[acc][:n_dense], ph[acc][:n_dense]
        N = np.stack([np.cos(ph) * np.cos(th), np.cos(ph) * np.sin(th), np.sin(ph)], 1)
        X = c + np.stack([(R0 + r0 * np.cos(ph)) * np.cos(th), (R0 + r0 * np.cos(ph)) * np.sin(th), r0 * np.sin(ph)], 1)
    cc = -1 + (np.arange(res) + 0.5) * h
    sub = (np.arange(ss) + 0.5) / ss - 0.5
    occ = np.zeros((res,) * 3, np.float32)
    gy, gz = np.meshgrid(cc, cc, indexing="ij")
    for i in range(res):
        acc_ = np.zeros((res, res))
        for dx in sub:
            for dy in sub:
                for dz in sub:
                    p = np.stack(np.broadcast_arrays(cc[i] + dx * h, gy + dy * h, gz + dz * h), -1)
                    acc_ += sdf(p) < 0
        occ[i] = acc_ / ss ** 3
    from scipy.spatial import cKDTree
    allX = np.concatenate([seeds, X]); allN = np.concatenate([np.zeros_like(seeds), N])
    allF = np.concatenate([seed_flags, np.zeros(len(X), np.int8)])
    if kind == "box":
        q = (seeds - c) / b
        sn = np.where(np.abs(np.abs(q) - 1) < 1e-9, np.sign(q), 0.0)
        allN[: len(seeds)] = sn / np.linalg.norm(sn, axis=1, keepdims=True)
    nb = cKDTree(allX).query_ball_point(allX, 0.85 * e)
    alive = np.ones(len(allX), bool)
    keep = []
    for i in range(len(allX)):
        if alive[i]:
            keep.append(i)
            alive[nb[i]] = False
    keep = np.array(keep)
    V, Nv, Fl = allX[keep].astype(np.float32), allN[keep].astype(np.float32), allF[keep]
    active = _active_soft(occ, eps)
    idx, sv, n_unc, n_over = _slot_assign(V.astype(np.float64), active, res, k)
    return {"id": f"syn_{kind}_{seed}", "occupancy": occ, "V": V, "normals": Nv, "flags": Fl,
            "active_idx": idx.astype(np.int64), "slot_vid": sv, "n_uncovered": n_unc, "n_overflow": n_over}


def to_device(samples, res, device, max_active=None, rng=None):
    """List of samples -> SlotNet inputs and slot targets on `device`."""
    xs, vb, vi, to, tm, tn, tf = [], [], [], [], [], [], []
    for b, s in enumerate(samples):
        xs.append(make_input(s["occupancy"]))
        o, m, n, f = slot_tensors(s["V"], s["normals"], s["flags"], s["active_idx"], s["slot_vid"], res)
        ai = np.asarray(s["active_idx"], np.int64)
        if max_active is not None and len(ai) > max_active:
            sel = (rng or np.random).choice(len(ai), max_active, replace=False)
            ai, o, m, n, f = ai[sel], o[sel], m[sel], n[sel], f[sel]
        A = len(ai)
        vb.append(np.full(A, b)); vi.append(ai)
        to.append(o); tm.append(m); tn.append(n); tf.append(f)
    t = lambda a, dt: torch.from_numpy(np.concatenate(a) if isinstance(a, list) else a).to(device=device, dtype=dt)
    x = torch.from_numpy(np.stack(xs)).to(device)
    return (x, t(vb, torch.long), t(vi, torch.long),
            t(to, torch.float32), t(tm, torch.bool), t(tn, torch.float32), t(tf, torch.long))


def aggregate(rows):
    return {k_: float(np.mean([r[k_] for r in rows])) for k_ in rows[0] if k_ != "id"}


@torch.no_grad()
def evaluate(model, shapes, res, e_over_h, device, tau=0.5, d=None):
    """Mean dev metrics and per-shape rows."""
    model.eval()
    if d is not None and d.on:
        shapes = shapes[d.rank::d.world]
    h = 2.0 / res
    e = e_over_h * h
    rows = []
    for s in shapes:
        x, vb, vi, to, tm, tn, tf = to_device([s], res, device)
        out = model(x, vb, vi)
        L = slot_loss(out, to, tm, tn, tf)
        pv = extract_vertices(out, vb, vi, res, tau=tau)[0]
        r = {"id": s["id"], "n_pred": len(pv["P"]), "n_gt": len(s["V"])}
        for k_ in ("total", "pos", "exist", "normal", "flag"):
            r[k_] = float(L[k_])
        sv = s["slot_vid"][s["slot_vid"] >= 0]
        for rad in RADII:
            p, rc, f = vertex_f1(pv["P"], s["V"], rad * e)
            r[f"P@{rad}e"], r[f"R@{rad}e"], r[f"F1@{rad}e"] = p, rc, f
        r["ceiling_recall"] = len(sv) / max(len(s["V"]), 1)
        m = L["perm"] >= 0
        r["exist_acc"] = float(((torch.sigmoid(out["logit"]) > tau) == m).float().mean())
        rows.append(r)
        if device.type == "mps":
            torch.mps.empty_cache()
    model.train()
    if d is not None and d.on:
        rows = [r for part in D.gather_objects(rows, d) for r in part]
    return aggregate(rows), rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/abc_dev")
    ap.add_argument("--res", type=int, default=64)
    ap.add_argument("--e_over_h", type=float, default=1.0)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--epochs", type=float, default=None,
                    help="passes over the train set; overrides --steps with ceil(epochs * n_train / batch), "
                         "so the LR schedule spans the corpus whatever its size")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--init_ckpt", default=None,
                    help="fine-tune from checkpoint model weights; start a new optimizer, LR schedule and step count")
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--batch", type=int, default=None,
                    help="shapes per optimizer step, summed over GPUs (default: 1 per GPU)")
    ap.add_argument("--micro", type=int, default=1, help="shapes per forward pass (memory: ~4.5 GB MPS per shape)")
    ap.add_argument("--max_active", type=int, default=48000,
                    help="cap on active voxels per shape per training step (0 = no cap). "
                         "Bounds peak memory: shapes range from ~2k to ~130k active voxels at R=64")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None, help="default: cuda > mps > cpu; under torchrun cuda:LOCAL_RANK")
    ap.add_argument("--no_aug", action="store_true", help="disable the 48 cube symmetries")
    ap.add_argument("--overfit", type=int, default=0, help="train and evaluate on the first N train shapes")
    ap.add_argument("--synthetic", type=int, default=0, help="N synthetic train shapes (+ N//4 dev) instead of real data")
    ap.add_argument("--max_dev", type=int, default=None)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--log_every", type=int, default=25)
    ap.add_argument("--lam_n", type=float, default=0.1)
    ap.add_argument("--lam_f", type=float, default=0.1)
    ap.add_argument("--lam_match", type=float, default=1.0)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--boundary_tol", type=float, default=0.0,
                    help="voxel-boundary tolerance in units of h (0 = off): "
                         "a target this close to a voxel face may be matched by a free slot of the active neighbour")
    ap.add_argument("--out", default="results/method/slots")
    ap.add_argument("--run", default=None)
    args = ap.parse_args()
    if not args.max_active:
        args.max_active = None

    d = D.setup(args.device)
    device = d.device
    args.world_size = d.world
    args.batch = args.batch or d.world
    if args.batch < d.world:
        raise SystemExit(f"--batch {args.batch} < {d.world} GPUs: every GPU needs at least one shape per step")
    torch.manual_seed(args.seed)
    # `rng` (shape ids) must stay in lockstep on all ranks; `lrng` (augmentation) differs per rank.
    rng = np.random.default_rng(args.seed)
    lrng = np.random.default_rng([args.seed, d.rank]) if d.on else rng
    run = D.broadcast_object(args.run or time.strftime("%Y%m%d_%H%M%S"), d)
    out_dir = os.path.join(args.out, run)
    t0 = time.time()
    if args.synthetic:
        train = [synthetic_shape(args.seed * 100003 + i, args.res, args.e_over_h, args.k) for i in range(args.synthetic)]
        dev = [synthetic_shape(args.seed * 100003 + 50000 + i, args.res, args.e_over_h, args.k)
               for i in range(max(args.synthetic // 4, 3))]
        print(f"[data] synthetic: {len(train)} train, {len(dev)} dev "
              f"(uncovered {sum(s['n_uncovered'] for s in train)}, overflow {sum(s['n_overflow'] for s in train)} "
              f"of {sum(len(s['V']) for s in train)} train vertices)", flush=True)
    else:
        n_train = args.overfit if args.overfit else None
        train = load_real(args.data, "train", args.res, args.e_over_h, n_train)
        dev = load_real(args.data, "dev", args.res, args.e_over_h, args.max_dev) if not args.overfit else []
    if args.overfit:
        train = train[: args.overfit]
        dev = train
    if args.max_dev is not None:
        dev = dev[: args.max_dev]
    if not train:
        raise SystemExit("no training shapes")
    sample = train[:256]
    A_stats = [len(s["active_idx"]) for s in sample]
    print(f"[data] indexed in {time.time() - t0:.1f}s; over {len(A_stats)} train shapes: active voxels median "
          f"{int(np.median(A_stats))}, max {max(A_stats)}; vertices median "
          f"{int(np.median([len(s['V']) for s in sample]))}", flush=True)
    if args.epochs is not None:
        args.steps = max(math.ceil(args.epochs * len(train) / args.batch), 1)
    print(f"[sched] {args.steps} steps x {args.batch} shapes = {args.steps * args.batch / len(train):.2f} epochs "
          f"over {len(train)} train shapes; cosine LR reaches 5% of peak at step {args.steps}", flush=True)
    if d.main:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "args.json"), "w") as f:
            json.dump(vars(args), f, indent=1)

    model = SlotNet(k=args.k).to(device)
    if args.init_ckpt:
        ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        if d.main:
            print(f"[init] loaded weights from {args.init_ckpt} (source step {ck.get('step', '?')}); "
                  "starting a new optimizer and schedule", flush=True)
        del ck
    D.broadcast_params(model, d)
    n_params = count_parameters(model)
    print(f"[model] SlotNet {n_params / 1e6:.2f}M parameters on {device}" + (f" x {d.world} processes" if d.on else ""),
          flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    warm = min(args.warmup, max(args.steps // 10, 1))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, 1.0) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(s / args.steps, 1.0)))))

    log_f = open(os.path.join(out_dir, "log.jsonl"), "a") if d.main else None

    def log(rec):
        if d.main:
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()

    best = -1.0
    acc, n_acc, t_step = {}, 0, time.time()
    mem_peak = 0

    def do_eval(step):
        nonlocal best
        if not dev:
            return
        te = time.time()
        agg, rows = evaluate(model, dev, args.res, args.e_over_h, device, args.tau, d=d)
        if device.type == "mps":
            torch.mps.empty_cache()
        if not d.main:
            return
        msg = " ".join(f"F1@{r}e {agg[f'F1@{r}e']:.3f} (P {agg[f'P@{r}e']:.3f} R {agg[f'R@{r}e']:.3f})" for r in RADII)
        print(f"[dev {step}] loss {agg['total']:.4f} pos {agg['pos']:.4f} exist {agg['exist']:.4f} "
              f"normal {agg['normal']:.4f} flag {agg['flag']:.4f} | {msg} | n_pred/n_gt "
              f"{agg['n_pred']:.0f}/{agg['n_gt']:.0f} ceiling R {agg['ceiling_recall']:.4f} ({time.time() - te:.0f}s)",
              flush=True)
        log({"split": "dev", "step": step, **agg})
        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "args": vars(args),
              "dev": agg, "n_params": n_params}
        torch.save(ck, os.path.join(out_dir, "last.pt"))
        if agg["F1@0.25e"] > best:
            best = agg["F1@0.25e"]
            torch.save(ck, os.path.join(out_dir, "best.pt"))
            with open(os.path.join(out_dir, "best_dev.json"), "w") as f:
                json.dump({"step": step, "agg": agg, "per_shape": rows}, f, indent=1)

    model.train()
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        ids = rng.integers(0, len(train), args.batch)[d.rank::d.world]
        for c0 in range(0, len(ids), args.micro):
            chunk = []
            for i in ids[c0:c0 + args.micro]:
                s = train[i]
                if not args.no_aug:
                    s = augment(s, int(lrng.integers(0, 48)))
                chunk.append(s)
            x, vb, vi, to, tm, tn, tf = to_device(chunk, args.res, device,
                                                  max_active=args.max_active, rng=lrng)
            out = model(x, vb, vi)
            L = slot_loss(out, to, tm, tn, tf, args.lam_n, args.lam_f, args.lam_match,
                          boundary_tol=args.boundary_tol, vox_b=vb, vox_idx=vi)
            (L["total"] * len(chunk) / args.batch).backward()
            for k_ in ("total", "pos", "exist", "normal", "flag"):
                acc[k_] = acc.get(k_, 0.0) + float(L[k_].detach()) * len(chunk) / args.batch
        D.allreduce_grads(model, d)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        n_acc += 1
        mem_peak = max(mem_peak, D.peak_gb(device) * 1e9)
        if device.type == "mps":
            # Otherwise the MPS allocator keeps buffers of every active-set size.
            torch.mps.empty_cache()
        if step % args.log_every == 0 or step == 1:
            acc = dict(zip(acc, D.allreduce(acc.values(), d)))
            mem_peak = D.allreduce([mem_peak], d, op="max")[0]
            rec = {k_: v / n_acc for k_, v in acc.items()}
            dt = (time.time() - t_step) / n_acc
            print(f"[train {step}] " + " ".join(f"{k_} {v:.4f}" for k_, v in rec.items()) +
                  f" | gnorm {float(gn):.3f} lr {sched.get_last_lr()[0]:.2e} {dt:.2f}s/step {device.type} {mem_peak / 1e9:.1f}GB",
                  flush=True)
            log({"split": "train", "step": step, "lr": sched.get_last_lr()[0], "s_per_step": dt,
                 "mps_driver_peak_gb": mem_peak / 1e9, **rec})
            acc, n_acc, t_step, mem_peak = {}, 0, time.time(), 0
            D.peak_gb(device, reset=True)
        if step % args.eval_every == 0 or step == args.steps:
            do_eval(step)
    if d.main:
        log_f.close()
    print(f"[done] best dev F1@0.25e {best:.4f}; checkpoints in {out_dir}", flush=True)
    D.cleanup(d)


if __name__ == "__main__":
    main()
