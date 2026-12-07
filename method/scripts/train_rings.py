"""
Train the ring model (RingNet) on clean, simulated and predicted vertex sets.

    torchrun --standalone --nproc_per_node=8 -m method.scripts.train_rings --data data/processed/abc \
        --out results/method/rings/final --pred_sets data/processed/abc/slotpred_<run>
"""

import argparse
import json
import math
import os
import sys
import time

# Cap the MPS allocator before torch is imported, so a runaway batch fails instead of swapping.
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.5")
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.7")

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from method import distributed as D  # noqa: E402
from method import rings as R  # noqa: E402
from method.distributed import free  # noqa: E402
from method.targets import TargetDataset, collapse_vertices, one_rings, vertex_normals  # noqa: E402


def load_shapes(data, split, res, e_over_h, pred_sets=None):
    ds = TargetDataset(data, split, res=res, e_over_h=e_over_h)
    keys = ("V", "F", "flags", "ring_ptr", "ring_idx")
    out = []
    n_pred = 0
    for sid in ds.ids:
        with np.load(os.path.join(ds.dir, sid + ".npz")) as z:
            d = {k: z[k] for k in keys} | {"id": sid}
        if pred_sets:
            pp = os.path.join(pred_sets, sid + ".npz")
            if os.path.exists(pp):
                d["pred_path"] = pp
                n_pred += 1
        out.append(d)
    if pred_sets:
        print(f"[data] {split}: {n_pred} of {len(out)} shapes have cached Phase A predictions in {pred_sets}",
              flush=True)
    return out, ds.n_skipped


def _smooth_onehot(flags, ls):
    oh = R.flags_onehot(flags)
    return (1.0 - ls) * oh + ls / 3.0


def _sim_shape(shape, rng, e, a):
    """Simulated Phase A errors: collapses, spurious points, noise."""
    V0, F0 = shape["V"].astype(np.float64), shape["F"].astype(np.int64)
    p_del = rng.uniform(0.0, a.p_del_max) if a.p_del_max > 0 else 0.0
    if p_del > 0:
        V, F, km = collapse_vertices(V0, F0, p_del, seed=rng)
        surv = np.flatnonzero((V[km] == V0).all(1))
        orig = np.full(len(V), -1, np.int64)
        orig[km[surv]] = surv
        flags = shape["flags"][np.maximum(orig, 0)]
        ptr, idx = one_rings(F, len(V))
    else:
        V, F, flags, ptr, idx = V0, F0, shape["flags"], shape["ring_ptr"], shape["ring_idx"]
    N = vertex_normals(V, F)
    p_ins = rng.uniform(0.0, a.p_ins_max) if a.p_ins_max > 0 else 0.0
    V, N, sp = R.insert_spurious(V, N, p_ins, e, seed=rng)
    ns = int(sp.sum())
    if ns:
        ptr = np.r_[ptr, np.full(ns, ptr[-1])].astype(np.int64)
        flags = np.r_[flags, np.zeros(ns, flags.dtype)]
    sig = rng.uniform(0.05, a.sigma_max) * e if a.sigma_max else a.sigma * e
    V = R.perturb_vertices(V, None, sig, seed=rng)
    N = R.perturb_normals(N, np.deg2rad(a.normal_noise_deg), a.normal_flip, seed=rng)
    exist = np.where(sp, 0.5 + 0.5 * rng.beta(2.0, 2.0, len(V)), 1.0 - 0.5 * rng.beta(1.0, 4.0, len(V)))
    sharp = _smooth_onehot(flags, a.label_smooth)
    sharp[sp] = _smooth_onehot(np.zeros(ns, np.int64), a.label_smooth) if ns else sharp[sp]
    return V, N, exist, sharp, ptr, idx, np.ones(len(V), bool)


_CARRY = {}


def _pred_shape(shape, e, seed):
    """Cached Phase A prediction with rings carried over from the GT."""
    key = shape["id"]
    if key not in _CARRY:
        with np.load(shape["pred_path"]) as z:
            P, N = z["P"].astype(np.float64), z["normals"].astype(np.float64)
            exist, sharp = z["exist"].astype(np.float64), z["sharp"].astype(np.float64)
        ptr, idx, ok = R.carry_rings(P, shape["V"], shape["F"], 0.5 * e, seed=seed)
        if len(_CARRY) > 4096:
            _CARRY.clear()
        _CARRY[key] = (P, N, exist, sharp, ptr, idx, ok)
    return _CARRY[key]


def make_samples(shape, rng, n_centres, sigma, e, use_flags, M=24, rho_over_e=2.5, L=12, centres=None,
                 source="clean", a=None):
    """One shape -> (feat, valid, ring_local, ring_len) of the ok centres + counts."""
    exist = None
    if source == "sim":
        V, N, exist, sharp, ptr, idx, usable = _sim_shape(shape, rng, e, a)
    elif source == "pred":
        V, N, exist, sharp, ptr, idx, usable = _pred_shape(shape, e, seed=0)
    else:
        V = shape["V"].astype(np.float64)
        if sigma > 0:
            V = R.perturb_vertices(V, None, sigma, seed=rng)
        N = vertex_normals(V, shape["F"])
        sharp = R.flags_onehot(shape["flags"])
        ptr, idx = shape["ring_ptr"], shape["ring_idx"]
        usable = np.ones(len(V), bool)
    if not use_flags:
        sharp = None
    pool = np.flatnonzero(usable)
    if centres is None:
        centres = rng.choice(pool, size=min(n_centres, len(pool)), replace=False)
    feat, cidx, valid = R.prepare(V, N, e, M, rho_over_e, centers=centres, sharp=sharp, exist=exist)
    rl, ln, ok = R._map_rings(ptr, idx, centres, cidx, valid, L)
    return (feat[ok], valid[ok], rl[ok], ln[ok]), int((~ok).sum()), len(ok)


def source_mix(a, frac_done):
    """(p_clean, p_sim, p_pred) at a fraction of the schedule."""
    if frac_done < a.mix_warmup:
        return 1.0, 0.0, 0.0
    return max(0.0, 1.0 - a.sim_frac - a.pred_frac), a.sim_frac, a.pred_frac


def collate(parts):
    return [torch.from_numpy(np.concatenate([p[i] for p in parts])) for i in range(4)]


class Batches(torch.utils.data.IterableDataset):
    def __init__(self, shapes, args, e, rank=0):
        self.shapes, self.args, self.e, self.rank = shapes, args, e, rank

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        key = [self.args.seed, wi.id if wi else 0] + ([self.rank] if self.rank else [])
        rng = np.random.default_rng(key)
        a = self.args
        nw = max(1, wi.num_workers if wi else 1)
        count = 0
        while True:
            pick = rng.choice(len(self.shapes), size=a.shapes, replace=False)
            parts, n_bad, n_all = [], 0, 0
            pc, ps, pp = source_mix(a, count * nw / max(a.steps, 1))
            count += 1
            for s in pick:
                u = rng.random()
                src = "clean" if u < pc else ("sim" if u < pc + ps else "pred")
                if src == "pred" and "pred_path" not in self.shapes[s]:
                    src = "sim" if ps > 0 else "clean"
                p, b, t = make_samples(self.shapes[s], rng, a.centres, a.sigma * self.e, self.e, not a.no_flags,
                                       source=src, a=a)
                parts.append(p)
                n_bad += b
                n_all += t
            yield collate(parts) + [n_bad, n_all]


@torch.no_grad()
def evaluate(model, dev_set, device, bs=1024, d=None):
    """Dev metrics."""
    model.eval()
    tot = {"nll": 0.0, "tok_correct": 0, "tok": 0, "exact": 0, "n": 0}
    feat, valid, rl, ln = dev_set
    if d is not None and d.on:
        a, b = len(feat) * d.rank // d.world, len(feat) * (d.rank + 1) // d.world
        feat, valid, rl, ln = (x[a:b] for x in dev_set)
    for s in range(0, len(feat), bs):
        f, v, r, l = (x[s:s + bs].to(device) for x in (feat, valid, rl, ln))
        nll, corr, ntok = R.ring_nll_stats(model, f, v, r, l)
        dr, dl, _ = R.decode(model, f, v, max_len=r.shape[1], beam=1, chunk=bs)
        tot["nll"] += float(nll.sum())
        tot["tok_correct"] += int(corr.sum())
        tot["tok"] += int(ntok.sum())
        tot["exact"] += int(R.ring_match(dr, dl, r, l).sum())
        tot["n"] += len(f)
        del f, v, r, l, nll, corr, ntok, dr, dl
        free(device)
    if d is not None and d.on:
        tot = dict(zip(tot, D.allreduce(tot.values(), d)))
    model.train()
    return {"dev_loss": tot["nll"] / tot["n"], "dev_tok_acc": tot["tok_correct"] / tot["tok"],
            "dev_exact": tot["exact"] / tot["n"], "dev_n": tot["n"]}


@torch.no_grad()
def vote_stats(model, shapes, device, e, a, source="clean", seed=4321):
    """Dev assembly proxy: 3-vote triangles per 2V and winding-rejected / empty ring fractions."""
    from method.assemble import ring_triangles
    from method.inference import decode_rings, pack_rings
    model.eval()
    rng = np.random.default_rng(seed)
    v3, rej, emp = [], [], []
    for shp in shapes:
        if source == "sim":
            V, N, exist, sharp, _, _, _ = _sim_shape(shp, rng, e, a)
        else:
            V = R.perturb_vertices(shp["V"].astype(np.float64), None, a.sigma * e, seed=rng)
            N, exist, sharp = vertex_normals(V, shp["F"]), None, R.flags_onehot(shp["flags"])
        if a.no_flags:
            sharp = None
        rings, lens, logp = decode_rings(model, V, N, e, device, exist=exist, sharp=sharp, chunk=a.micro)
        ptr, idx, score, closed, keep, counts = pack_rings(V, N, rings, lens, logp)
        _, votes, _ = ring_triangles(ptr, idx, score)
        v3.append(float((votes >= 3).sum()) / (2.0 * len(V)))
        rej.append(counts["n_rings_winding_rejected"] / len(V))
        emp.append(counts["n_rings_empty"] / len(V))
        free(device)
    model.train()
    return {f"dev_{source}_votes3_per_2V": float(np.mean(v3)), f"dev_{source}_winding_rejected": float(np.mean(rej)),
            f"dev_{source}_empty": float(np.mean(emp))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/abc_dev")
    ap.add_argument("--res", type=int, default=64)
    ap.add_argument("--e_over_h", type=float, default=1.0)
    ap.add_argument("--out", default="results/method/rings")
    ap.add_argument("--sigma", type=float, default=0.1, help="vertex noise std in units of e")
    ap.add_argument("--shapes", type=int, default=2, help="shapes per step")
    ap.add_argument("--micro", type=int, default=1024,
                    help="rings per forward/backward (gradient accumulation); ~2.2 GB MPS at 1024")
    ap.add_argument("--log_every", type=int, default=25)
    ap.add_argument("--centres", type=int, default=2048, help="ring centres per shape per step")
    ap.add_argument("--steps", type=int, default=1400)
    ap.add_argument("--epochs", type=float, default=None,
                    help="passes over the train set; overrides --steps with ceil(epochs * n_train / (shapes * GPUs))")
    ap.add_argument("--minutes", type=float, default=None,
                    help="training wall-time budget: --steps is shrunk to the number that fits, measured over "
                         "--calib_steps steps after warm-up, so the cosine still anneals within the budget")
    ap.add_argument("--calib_steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=7e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--dev_centres", type=int, default=512)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--plateau_after", type=float, default=0.5,
                    help="fraction of the schedule before plateau evaluations count towards --patience")
    ap.add_argument("--min_delta", type=float, default=0.002)
    ap.add_argument("--workers", type=int, default=3, help="DataLoader workers per process")
    ap.add_argument("--device", default=None, help="default: cuda > mps > cpu; under torchrun cuda:LOCAL_RANK")
    ap.add_argument("--no_flags", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--p_del_max", type=float, default=0.0, help="sim: max fraction of collapsed vertices")
    ap.add_argument("--p_ins_max", type=float, default=0.0, help="sim: max fraction of spurious vertices")
    ap.add_argument("--sigma_max", type=float, default=None, help="sim: noise sigma ~ U(0.05, sigma_max) e")
    ap.add_argument("--normal_noise_deg", type=float, default=14.0, help="sim: angular normal noise (std, degrees)")
    ap.add_argument("--normal_flip", type=float, default=0.02, help="sim: fraction of flipped normals")
    ap.add_argument("--label_smooth", type=float, default=0.1, help="sim: label smoothing of the sharp feature")
    ap.add_argument("--sim_frac", type=float, default=None,
                    help="share of sim shapes (default 0.3 if any sim flag is given, else 0)")
    ap.add_argument("--pred_sets", default=None, help="cached Phase A predictions (<dir>/<id>.npz)")
    ap.add_argument("--pred_frac", type=float, default=None, help="share of pred shapes (default 0.4 with --pred_sets)")
    ap.add_argument("--mix_warmup", type=float, default=0.1, help="fraction of the schedule that is 100%% clean")
    ap.add_argument("--dev_vote_shapes", type=int, default=4,
                    help="dev shapes decoded in full for the 3-vote / 2V metric (0 = off)")
    args = ap.parse_args()
    sim_on = args.p_del_max > 0 or args.p_ins_max > 0 or args.sigma_max is not None
    if args.sim_frac is None:
        args.sim_frac = 0.3 if sim_on else 0.0
    if args.pred_frac is None:
        args.pred_frac = 0.4 if args.pred_sets else 0.0
    if args.sim_frac + args.pred_frac > 1.0:
        raise SystemExit("--sim_frac + --pred_frac > 1")

    d = D.setup(args.device)
    device = d.device
    args.world_size = d.world
    e = args.e_over_h * 2.0 / args.res
    torch.manual_seed(args.seed)

    train, sk_tr = load_shapes(args.data, "train", args.res, args.e_over_h, args.pred_sets)
    dev, sk_dev = load_shapes(args.data, "dev", args.res, args.e_over_h, args.pred_sets)
    print(f"train {len(train)} shapes ({sk_tr} without targets), dev {len(dev)} ({sk_dev})", flush=True)
    per_step = args.shapes * d.world
    if args.epochs is not None:
        args.steps = max(math.ceil(args.epochs * len(train) / per_step), 1)
    print(f"[sched] {args.steps} steps x {per_step} shapes = {args.steps * per_step / len(train):.2f} epochs "
          f"over {len(train)} train shapes; cosine LR reaches 5% of peak at step {args.steps}"
          + (f" (may shrink to fit --minutes {args.minutes})" if args.minutes else ""), flush=True)
    if d.main:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "args.json"), "w") as f:
            json.dump(vars(args), f, indent=1)

    rng = np.random.default_rng(12345)
    parts, dev_bad, dev_all = [], 0, 0
    for s in dev:
        p, b, t = make_samples(s, rng, args.dev_centres, args.sigma * e, e, not args.no_flags)
        parts.append(p)
        dev_bad += b
        dev_all += t
    dev_set = collate(parts)
    print(f"dev set {len(dev_set[0])} rings ({dev_bad} of {dev_all} excluded)", flush=True)
    extra_dev = {}
    if args.sim_frac > 0:
        rng = np.random.default_rng(12346)
        parts = [make_samples(s, rng, args.dev_centres, args.sigma * e, e, not args.no_flags, source="sim", a=args)[0]
                 for s in dev]
        extra_dev["sim"] = collate(parts)
    pdev = [s for s in dev if "pred_path" in s]
    if pdev:
        rng = np.random.default_rng(12347)
        parts = [make_samples(s, rng, args.dev_centres, args.sigma * e, e, not args.no_flags, source="pred", a=args)[0]
                 for s in pdev]
        extra_dev["pred"] = collate(parts)
    for k_, v_ in extra_dev.items():
        print(f"dev set ({k_} source) {len(v_[0])} rings, {int((v_[3] == 0).sum())} empty-ring targets", flush=True)
    vote_dev = dev[:args.dev_vote_shapes]

    def evaluate_all():
        r = evaluate(model, dev_set, device, bs=args.micro, d=d)
        for k_, v_ in extra_dev.items():
            if len(v_[0]):
                r.update({f"{kk}_{k_}": vv for kk, vv in evaluate(model, v_, device, bs=args.micro, d=d).items()})
        if vote_dev:
            r.update(vote_stats(model, vote_dev, device, e, args, "clean"))
            if args.sim_frac > 0:
                r.update(vote_stats(model, vote_dev, device, e, args, "sim"))
        return r

    model = R.RingModel(d=args.d, heads=4, enc_layers=args.layers, dec_layers=args.layers).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    D.broadcast_params(model, d)
    print(f"RingModel {n_par / 1e6:.2f}M parameters on {device}" + (f" x {d.world} processes" if d.on else ""),
          flush=True)
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2 and "step_emb" not in n]
    other = [p for n, p in model.named_parameters() if not (p.ndim >= 2 and "step_emb" not in n)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd}, {"params": other, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.98))

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        p = min(1.0, (step - args.warmup) / max(1, args.steps - args.warmup))
        return args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * p)))

    loader = torch.utils.data.DataLoader(Batches(train, args, e, d.rank), batch_size=None, num_workers=args.workers,
                                         persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers else None)
    log = open(os.path.join(args.out, "log.jsonl"), "w") if d.main else None
    best, best_step, since = -1.0, -1, 0
    t0 = time.time()
    t_last = t0
    run = {"loss": 0.0, "tok": 0, "tokc": 0, "n": 0, "bad": 0, "all": 0}
    peak = 0.0
    hist = []
    step = 0
    stop_reason = "steps"
    calib = (args.warmup, args.warmup + args.calib_steps)
    t_calib = None
    for step, (feat, valid, rl, ln, n_bad, n_all) in enumerate(loader):
        if step >= args.steps:
            break
        if args.minutes and step == calib[0]:
            t_calib = time.time()
        elif args.minutes and step == calib[1] and t_calib is not None:
            now = time.time()
            fit = step + int((args.minutes * 60 - (now - t0)) / ((now - t_calib) / args.calib_steps))
            fit = D.broadcast_object(fit, d)
            if fit < args.steps:
                print(f"[sched] {(now - t_calib) / args.calib_steps:.2f}s/step: --minutes {args.minutes} fits "
                      f"{fit} of {args.steps} steps; cosine shortened to end at step {fit} "
                      f"({fit * per_step / len(train):.2f} epochs)", flush=True)
                args.steps = max(fit, step + 1)
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        Bt = len(feat)
        Bg = int(D.allreduce([Bt], d)[0])
        tot_loss, tot_corr, tot_tok = 0.0, 0, 0
        for s0 in range(0, Bt, args.micro):
            f, v, r, l = (x[s0:s0 + args.micro].to(device) for x in (feat, valid, rl, ln))
            enc = model.encode(f, v)
            nll, corr, ntok = R._ring_nll_impl(model, enc, r, l, two_pass=True)
            (nll.sum() / Bg).backward()
            tot_loss += float(nll.detach().sum())
            tot_corr += int(corr.sum())
            tot_tok += int(ntok.sum())
            del f, v, r, l, enc, nll, corr, ntok
            peak = max(peak, D.peak_gb(device))
        D.allreduce_grads(model, d)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run["loss"] += tot_loss
        run["n"] += Bt
        run["tokc"] += tot_corr
        run["tok"] += tot_tok
        run["bad"] += int(n_bad)
        run["all"] += int(n_all)

        if (step + 1) % args.log_every == 0:
            keys = ("loss", "n", "tokc", "tok", "bad", "all")
            run.update(zip(keys, D.allreduce([run[k] for k in keys], d)))
            peak = D.allreduce([peak], d, op="max")[0]
            now = time.time()
            rec = {"step": step + 1, "time_min": (now - t0) / 60, "lr": lr_at(step),
                   "train_loss": run["loss"] / run["n"], "train_tok_acc": run["tokc"] / run["tok"],
                   "excluded_frac": run["bad"] / max(run["all"], 1), "grad_norm": float(gn),
                   "rings_per_s": run["n"] / (now - t_last), "batch": Bg, "mps_gb": peak}
            t_last = now
            run = {k: 0 for k in run}
            run["loss"] = 0.0
            if (step + 1) % args.eval_every == 0:
                free(device)
                rec.update(evaluate_all())
                hist.append(rec)
                if d.main:
                    torch.save({"model": model.state_dict(), "args": vars(args), "step": step + 1,
                                "config": {"d": args.d, "heads": 4, "enc_layers": args.layers,
                                           "dec_layers": args.layers}},
                               os.path.join(args.out, "last.pt"))
                if rec["dev_exact"] > best + args.min_delta:
                    best, best_step, since = rec["dev_exact"], step + 1, 0
                    if d.main:
                        torch.save({"model": model.state_dict(), "args": vars(args), "step": step + 1, "dev": rec,
                                    "config": {"d": args.d, "heads": 4, "enc_layers": args.layers,
                                               "dec_layers": args.layers}},
                                   os.path.join(args.out, "best.pt"))
                elif step + 1 >= args.plateau_after * args.steps:
                    since += 1
            if d.main:
                log.write(json.dumps(rec) + "\n")
                log.flush()
            msg = (f"step {rec['step']:6d} {rec['time_min']:6.1f}min lr {rec['lr']:.2e} loss {rec['train_loss']:.4f} "
                   f"tok {rec['train_tok_acc']:.4f} excl {rec['excluded_frac']:.4%} "
                   f"{rec['rings_per_s']:.0f} rings/s {rec['mps_gb']:.2f}GB")
            if "dev_exact" in rec:
                msg += f" | dev loss {rec['dev_loss']:.4f} tok {rec['dev_tok_acc']:.4f} exact {rec['dev_exact']:.4f}"
                for k_ in ("sim", "pred"):
                    if f"dev_exact_{k_}" in rec:
                        msg += f" | {k_} exact {rec[f'dev_exact_{k_}']:.4f}"
                for k_ in ("clean", "sim"):
                    if f"dev_{k_}_votes3_per_2V" in rec:
                        msg += f" | {k_} v3/2V {rec[f'dev_{k_}_votes3_per_2V']:.3f}"
            print(msg, flush=True)
            if since >= args.patience:
                stop_reason = f"plateau: dev exact match not improved by {args.min_delta} in {args.patience} evals"
                break
            # Rank 0's clock decides, so every rank leaves the loop at the same step.
            if args.minutes and D.broadcast_object((time.time() - t0) / 60 > 1.1 * args.minutes, d):
                stop_reason = "time budget"
                break
    free(device)
    final = evaluate_all()
    summary = {"steps": step + 1 if stop_reason != "steps" else args.steps, "scheduled_steps": args.steps,
               "stop_reason": stop_reason,
               "train_minutes": (time.time() - t0) / 60, "best_dev_exact": best, "best_step": best_step,
               "final_dev": final, "n_params": n_par, "mps_peak_gb": peak, "dev_excluded": [dev_bad, dev_all],
               "n_train_shapes": len(train), "n_dev_shapes": len(dev), "world_size": d.world, "history": hist}
    if d.main:
        log.close()
        with open(os.path.join(args.out, "summary.json"), "w") as f:
            json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=1), flush=True)
    D.cleanup(d)


if __name__ == "__main__":
    main()
