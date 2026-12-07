"""End-to-end inference: input occupancy -> mesh."""

import time
from typing import Dict, Optional

import numpy as np
import torch

from method import rings as R
from method.assemble import assemble, boundary_loops, close_holes, drop_small_components
from method.slots import SlotNet, extract_vertices, make_input
from method.targets import active_voxels


def load_slot_model(path: str, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck.get("args", {}) or {}
    model = SlotNet(k=int(a.get("k", 4))).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


def load_ring_model(path: str, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {}) or {}
    model = R.RingModel(d=cfg.get("d", 128), heads=cfg.get("heads", 4), enc_layers=cfg.get("enc_layers", 3),
                        dec_layers=cfg.get("dec_layers", 3)).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def slot_outputs(model, occ, device, eps: float = 0.05, head_chunk: int = 16384):
    """SlotNet head outputs over the active band of `occ`."""
    occ = np.asarray(occ, dtype=np.float32)
    act = active_voxels(occ, eps=eps)
    idx = np.argwhere(act)
    x = torch.from_numpy(make_input(occ))[None].to(device)
    vi = torch.from_numpy(idx).long().to(device)
    vb = torch.zeros(len(idx), dtype=torch.long, device=device)
    phi = model.unet(x)
    parts = [model.head_forward(phi, vb[s:s + head_chunk], vi[s:s + head_chunk])
             for s in range(0, len(idx), head_chunk)]
    out = {k: torch.cat([p[k] for p in parts]) for k in parts[0]} if parts else \
        model.head_forward(phi, vb, vi)
    out["phi"] = phi
    return out, vb, vi


def orient_normals_occupancy(P, N, occ):
    """Flip normals that point against the outward occupancy gradient."""
    from scipy.ndimage import map_coordinates

    occ = np.asarray(occ, dtype=np.float64)
    res = occ.shape[0]
    h = 2.0 / res
    P = np.asarray(P, dtype=np.float64)
    N = np.asarray(N, dtype=np.float64)
    if len(P) == 0:
        return N.copy(), 0
    g = np.gradient(occ, h)
    coords = ((P + 1.0) / h - 0.5).T
    out = -np.stack([map_coordinates(gi, coords, order=1, mode="nearest") for gi in g], 1)
    flip = np.einsum("ij,ij->i", N, out) < 0
    return np.where(flip[:, None], -N, N), int(flip.sum())


def predict_vertices(model, occ, device, res: int = 64, eps: float = 0.05, tau: float = 0.5,
                     merge_dist: Optional[float] = None, head_chunk: int = 16384,
                     orientation: str = "occupancy") -> Dict:
    """
    Phase A vertices of one shape: dict P, normals, exist, sharp (NumPy) + n_active,
    n_normals_flipped.
    """
    out, vb, vi = slot_outputs(model, occ, device, eps, head_chunk)
    pv = extract_vertices(out, vb, vi, res, tau=tau, merge_dist=merge_dist)[0]
    pv = {k: np.asarray(v) for k, v in pv.items() if k != "emb"}
    nf = 0
    if orientation == "occupancy":
        pv["normals"], nf = orient_normals_occupancy(pv["P"], pv["normals"], occ)
    pv["n_active"] = int(len(vi))
    pv["n_normals_flipped"] = nf
    return pv


@torch.no_grad()
def decode_rings(model, P, N, e: float, device, exist=None, sharp=None, M: int = 24, rho_over_e: float = 2.5,
                 chunk: int = 4096, beam: int = 1, max_len: int = 12, centers=None):
    """Greedy/beam ring decoding for `centers` (default all)."""
    n = len(P)
    c_all = np.arange(n) if centers is None else np.asarray(centers, dtype=np.int64)
    rings = np.full((len(c_all), max_len), -1, dtype=np.int64)
    lens = np.zeros(len(c_all), dtype=np.int64)
    logp = np.zeros(len(c_all))
    from scipy.spatial import cKDTree
    tree = cKDTree(np.asarray(P, dtype=np.float64)) if n > 1 else None
    for s in range(0, len(c_all), chunk):
        c = c_all[s:s + chunk]
        feat, cand, valid = R.prepare(P, N, e, M, rho_over_e, centers=c, exist=exist, sharp=sharp, tree=tree)
        ft, vt = torch.from_numpy(feat).to(device), torch.from_numpy(valid).to(device)
        rl, ln, lp = R.decode(model, ft, vt, max_len=max_len, beam=beam, chunk=chunk)
        rl, ln, lp = rl.cpu().numpy(), ln.cpu().numpy(), lp.cpu().numpy()
        glob = np.where(rl >= 0, np.take_along_axis(cand, np.maximum(rl, 0), 1), -1)
        rings[s:s + len(c), :glob.shape[1]] = glob
        lens[s:s + len(c)] = ln
        logp[s:s + len(c)] = lp
        del ft, vt
    return rings, lens, logp


def pack_rings(P, N, rings, lens, logp, partial: bool = False, min_run: int = 2):
    """Winding filter + CSR packing."""
    n = len(P)
    if partial:
        ok, rs, rl = R.winding_ok_batch(P, N, np.arange(n), rings, lens, return_partial=True, min_run=min_run)
    else:
        ok = R.winding_ok_batch(P, N, np.arange(n), rings, lens)
    keep = ok & (lens >= 3)
    out_rings = [rings[v, :lens[v]] if keep[v] else np.zeros(0, np.int64) for v in range(n)]
    closed = np.ones(n, bool)
    n_partial = 0
    if partial:
        for v in np.flatnonzero(~keep & (rl >= 2)).tolist():
            m = int(lens[v])
            out_rings[v] = rings[v, (int(rs[v]) + np.arange(int(rl[v]) + 1)) % m]
            closed[v] = False
            n_partial += 1
    ptr = np.zeros(n + 1, dtype=np.int64)
    ptr[1:] = np.cumsum([len(r) for r in out_rings])
    idx = np.concatenate(out_rings).astype(np.int32) if n else np.zeros(0, np.int32)
    score = np.where(keep | ~closed, logp, 0.0)
    counts = {"n_rings_kept": int(keep.sum()), "n_rings_empty": int((lens == 0).sum()),
              "n_rings_winding_rejected": int((~ok & (lens > 0)).sum()), "n_rings_partial": n_partial}
    return ptr, idx, score, closed, keep, counts


def _open_fan(F, v):
    """Link path x_0 -> ..."""
    nxt = {}
    for f in F:
        a, b, c = int(f[0]), int(f[1]), int(f[2])
        if a == v:
            nxt[b] = c
        elif b == v:
            nxt[c] = a
        elif c == v:
            nxt[a] = b
    if not nxt:
        return None
    starts = set(nxt) - set(nxt.values())
    if len(starts) != 1:
        return None
    u = starts.pop()
    path = [u]
    while u in nxt and len(path) <= len(nxt) + 1:
        u = nxt[u]
        path.append(u)
    return path if len(path) == len(nxt) + 1 else None


@torch.no_grad()
def redecode_rim(model, P, N, F, rings, lens, keep, e: float, device, exist=None, sharp=None, M: int = 24,
                 rho_over_e: float = 2.5, max_len: int = 12):
    """Re-decode the boundary vertices of F through their existing open fan (decode_with_prefix)."""
    rings, lens, keep = rings.copy(), lens.copy(), keep.copy()
    loops = boundary_loops(F)
    if not loops:
        return rings, lens, keep, 0
    rim = np.unique(np.concatenate(loops))
    from collections import defaultdict
    vf = defaultdict(list)
    for f in np.asarray(F).tolist():
        for x in f:
            vf[x].append(f)
    feat, cand, valid = R.prepare(P, N, e, M, rho_over_e, centers=rim, exist=exist, sharp=sharp)
    pref = np.full((len(rim), max_len), -1, dtype=np.int64)
    plen = np.zeros(len(rim), dtype=np.int64)
    for r, v in enumerate(rim.tolist()):
        path = _open_fan(vf[v], v)
        if path is None or len(path) >= max_len:
            continue
        slot = []
        for x in path:
            hit = np.flatnonzero((cand[r] == x) & valid[r])
            if len(hit) == 0:
                break
            slot.append(int(hit[0]))
        if len(slot) == len(path):
            pref[r, :len(slot)] = slot
            plen[r] = len(slot)
    sel = np.flatnonzero(plen > 0)
    if len(sel) == 0:
        return rings, lens, keep, 0
    ft = torch.from_numpy(feat[sel]).to(device)
    vt = torch.from_numpy(valid[sel]).to(device)
    rl, ln, _ = R.decode_with_prefix(model, ft, vt, torch.from_numpy(pref[sel]), torch.from_numpy(plen[sel]),
                                     max_len=max_len)
    rl, ln = rl.cpu().numpy(), ln.cpu().numpy()
    glob = np.where(rl >= 0, np.take_along_axis(cand[sel], np.maximum(rl, 0), 1), -1)
    centres = rim[sel]
    ok = R.winding_ok_batch(P, N, centres, glob, ln) & (ln >= 3)
    for i in np.flatnonzero(ok).tolist():
        v = int(centres[i])
        rings[v] = -1
        rings[v, :ln[i]] = glob[i, :ln[i]]
        lens[v] = ln[i]
        keep[v] = True
    return rings, lens, keep, int(ok.sum())


def reconstruct(slot_model, ring_model, occ, device, cfg: Dict) -> Dict:
    """Occupancy -> mesh with every step of the pipeline."""
    g = lambda k, d: cfg.get(k, d)                                  # noqa: E731
    res = g("res", 64)
    h = 2.0 / res
    e = g("e_over_h", 1.0) * h
    rec = {}
    t0 = time.perf_counter()
    pv = predict_vertices(slot_model, occ, device, res=res, eps=g("eps", 0.05), tau=g("tau", 0.5),
                          merge_dist=g("merge_dist_h", 0.3) * h, head_chunk=g("head_chunk", 16384),
                          orientation=g("normal_orientation", "occupancy"))
    _sync(device)
    t1 = time.perf_counter()
    P = pv["P"].astype(np.float64)
    N = pv["normals"].astype(np.float64)
    n = len(P)
    exist = pv["exist"] if g("use_exist", True) else None
    sharp = pv["sharp"] if g("use_sharp", True) else None
    rec.update({"n_active": pv["n_active"], "n_predicted_vertices": int(n),
                "n_normals_flipped": pv["n_normals_flipped"], "time_slots_s": t1 - t0})
    F = np.zeros((0, 3), np.int64)
    P2 = P
    if n >= 4:
        rings, lens, logp = decode_rings(ring_model, P, N, e, device, exist=exist, sharp=sharp,
                                         chunk=g("ring_chunk", 4096), beam=g("beam", 1))
        _sync(device)
        t2 = time.perf_counter()
        rec["time_rings_s"] = t2 - t1
        ptr, idx, score, closed, keep, counts = pack_rings(P, N, rings, lens, logp, partial=g("partial_rings", False))
        rec.update(counts)
        mode = g("close_holes", "full")
        late = bool(g("late_drop", False)) and mode == "full"
        mcf = 0.0 if late else g("min_component_frac", 0.005)
        akw = dict(P=P, fill_holes_max=0 if mode == "none" else g("fill_holes_max", 8), min_component_frac=mcf,
                   one_vote_min_contact=g("one_vote_min_contact", 2), normals=N, join_fans=g("join_fans", False),
                   ring_closed=closed)
        F, st = assemble(n, ptr, idx, score, **akw)
        n_redec = 0
        for _ in range(int(g("redecode_rim", 0))):
            if st["watertight"]:
                break
            rings, lens, keep, nr = redecode_rim(ring_model, P, N, F, rings, lens, keep, e, device,
                                                 exist=exist, sharp=sharp)
            if nr == 0:
                break
            n_redec += nr
            ptr, idx, score, closed, keep, counts = pack_rings(P, N, rings, lens, logp,
                                                               partial=g("partial_rings", False))
            akw["ring_closed"] = closed
            F, st = assemble(n, ptr, idx, score, **akw)
        rec["n_rings_redecoded"] = n_redec
        rec["assembly"] = st
        rec["watertight_raw"] = bool(st["watertight"])
        if mode == "full" and len(F):
            gap = g("bridge_gap_e", 1.5)
            P2, F, info = close_holes(P, F, dp_max=g("dp_max", 40), bridge_gap=gap * e if gap and gap > 0 else None,
                                      chord_gate=g("chord_gate", True))
            n_late = 0
            if late:
                F, n_late = drop_small_components(P2, F, g("min_component_frac", 0.005))
            info["n_components_dropped_late"] = int(n_late)
            rec["closure"] = info
        rec["time_assembly_s"] = time.perf_counter() - t2
    rec["time_s"] = time.perf_counter() - t0
    if len(F):
        used, inv = np.unique(F.reshape(-1), return_inverse=True)
        V_out = P2[used].astype(np.float32)
        F_out = inv.reshape(-1, 3).astype(np.int32)
    else:
        V_out, F_out = np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32)
    rec.update({"n_vertices": int(len(V_out)), "n_faces": int(len(F_out)), "empty": bool(len(F_out) == 0)})
    rec["vertices"] = pv
    return {"V": V_out, "F": F_out, "record": rec}
