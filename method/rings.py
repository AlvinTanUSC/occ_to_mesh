"""
Autoregressive one-ring model: candidates, token features, pointer transformer, loss,
decoding, winding test and training-set corruption.
"""

import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["candidates", "local_features", "prepare", "flags_onehot", "ring_targets", "RingModel", "ring_nll", "decode",
           "decode_with_prefix", "winding_ok", "winding_ok_batch", "ring_match", "winding_angle", "perturb_vertices",
           "pad_rings", "insert_spurious", "carry_rings", "perturb_normals"]

M_DEFAULT = 24
L_DEFAULT = 12
RHO_OVER_E = 2.5
N_FEAT = 14


def _knn(P, M: int = M_DEFAULT, radius: Optional[float] = None, query=None, tree=None):
    """M nearest other points of P[query] (default: all), sorted by distance."""
    from scipy.spatial import cKDTree

    P = np.asarray(P, dtype=np.float64)
    n = len(P)
    q = np.arange(n, dtype=np.int64) if query is None else np.asarray(query, dtype=np.int64)
    B = len(q)
    idx = np.zeros((B, M), dtype=np.int64)
    valid = np.zeros((B, M), dtype=bool)
    dist = np.full((B, M), np.inf)
    if n <= 1 or M <= 0 or B == 0:
        return idx, valid, dist
    k = min(M + 1, n)
    tree = cKDTree(P) if tree is None else tree
    d, nb = tree.query(P[q], k=k, workers=-1)
    d, nb = d.reshape(B, k), nb.reshape(B, k).astype(np.int64)
    o = np.argsort(nb == q[:, None], axis=1, kind="stable")
    nb = np.take_along_axis(nb, o, axis=1)[:, :k - 1]
    d = np.take_along_axis(d, o, axis=1)[:, :k - 1]
    ncol = min(M, k - 1)
    idx[:, :ncol], dist[:, :ncol] = nb[:, :ncol], d[:, :ncol]
    valid[:, :ncol] = True
    if radius is not None:
        valid &= dist <= radius
    idx[~valid] = 0
    return idx, valid, dist


def candidates(P, M: int = M_DEFAULT, radius: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    """The M nearest *other* points of each point (cKDTree), sorted by distance."""
    idx, valid, _ = _knn(P, M, radius)
    return idx, valid


def _unit(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, n, out=np.zeros_like(x), where=n > 0)


def _any_tangent(n: np.ndarray) -> np.ndarray:
    a = np.where(np.abs(n[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    return _unit(np.cross(n, a))


def local_features(P, normals, idx, valid, e: float, exist=None, sharp=None, centers=None) -> np.ndarray:
    """(N, M + 1, 14) float32 token features."""
    P = np.asarray(P, dtype=np.float64)
    Nn = _unit(np.asarray(normals, dtype=np.float64))
    idx = np.asarray(idx, dtype=np.int64)
    valid = np.asarray(valid, dtype=bool)
    B, M = idx.shape
    c = np.arange(B, dtype=np.int64) if centers is None else np.asarray(centers, dtype=np.int64)
    n_pts = len(P)
    ex = np.ones(n_pts) if exist is None else np.asarray(exist, dtype=np.float64).reshape(n_pts)
    sh = np.tile([1.0, 0.0, 0.0], (n_pts, 1)) if sharp is None else np.asarray(sharp, dtype=np.float64)

    nv = Nn[c]
    zero = np.linalg.norm(nv, axis=1) == 0
    nv[zero] = [0.0, 0.0, 1.0]
    off = P[idx] - P[c][:, None, :]
    off_n = np.einsum("bmk,bk->bm", off, nv)
    off_t = off - off_n[..., None] * nv[:, None, :]
    first = np.argmax(valid, axis=1)
    x = off_t[np.arange(B), first]
    xl = np.linalg.norm(x, axis=1)
    degenerate = ~valid.any(axis=1) | (xl <= 1e-9 * max(e, 1e-30))
    x = np.where(degenerate[:, None], _any_tangent(nv), x / np.maximum(xl, 1e-300)[:, None])
    y = np.cross(nv, x)

    out = np.zeros((B, M + 1, N_FEAT), dtype=np.float64)
    lx = np.einsum("bmk,bk->bm", off, x)
    ly = np.einsum("bmk,bk->bm", off, y)
    t = out[:, 1:]
    t[..., 0], t[..., 1], t[..., 2] = lx / e, ly / e, off_n / e
    t[..., 3] = np.linalg.norm(off, axis=2) / e
    ang = np.arctan2(ly, lx)
    t[..., 4], t[..., 5] = np.cos(ang), np.sin(ang)
    nj = Nn[idx]
    t[..., 6] = np.einsum("bmk,bk->bm", nj, nv)
    t[..., 7] = np.einsum("bmk,bk->bm", nj, x)
    t[..., 8] = np.einsum("bmk,bk->bm", nj, y)
    t[..., 9] = t[..., 6]
    t[..., 10] = ex[idx]
    t[..., 11:14] = sh[idx]
    t[~valid] = 0.0

    o = out[:, 0]
    o[:, 4] = 1.0
    o[:, 6] = 1.0
    o[:, 9] = 1.0
    o[:, 10] = ex[c]
    o[:, 11:14] = sh[c]
    return out.astype(np.float32)


def flags_onehot(flags) -> np.ndarray:
    """(N,) int8 flags 0/1/2 -> (N, 3) smooth/crease/corner one-hot (the `sharp` feature)."""
    return np.eye(3)[np.asarray(flags, dtype=np.int64)]


def prepare(P, normals, e: float, M: int = M_DEFAULT, rho_over_e: float = RHO_OVER_E, centers=None,
            exist=None, sharp=None, tree=None):
    """
    Candidates (radius rho = rho_over_e * e) and token features for the given centres (default
    all points).
    """
    idx, valid, _ = _knn(P, M, rho_over_e * e, query=centers, tree=tree)
    feat = local_features(P, normals, idx, valid, e, exist=exist, sharp=sharp, centers=centers)
    return feat, idx, valid


def _map_rings(ring_ptr, ring_idx, centers, idx_rows, valid_rows, L: int = L_DEFAULT):
    """ring_targets with candidate rows already aligned with `centers`."""
    ring_ptr = np.asarray(ring_ptr, dtype=np.int64)
    ring_idx = np.asarray(ring_idx, dtype=np.int64)
    c = np.asarray(centers, dtype=np.int64)
    B = len(c)
    start = ring_ptr[c]
    lens = ring_ptr[c + 1] - start
    Lr = max(int(lens.max()) if B else 0, 1)
    pos = start[:, None] + np.arange(Lr)[None]
    inr = np.arange(Lr)[None] < lens[:, None]
    g = np.where(inr, ring_idx[np.minimum(pos, max(len(ring_idx) - 1, 0))] if len(ring_idx) else -1, -1)
    eq = (np.asarray(idx_rows)[:, None, :] == g[:, :, None]) & np.asarray(valid_rows, bool)[:, None, :]
    found = eq.any(axis=2)
    slot = np.where(found, eq.argmax(axis=2), -1)
    ok = (lens <= L) & np.all(found | ~inr, axis=1)
    ring_local = np.full((B, L), -1, dtype=np.int64)
    w = min(L, Lr)
    ring_local[:, :w] = np.where(inr[:, :w], slot[:, :w], -1)
    return ring_local, np.minimum(lens, L).astype(np.int64), ok


def ring_targets(ring_ptr, ring_idx, centers, idx, valid, L: int = L_DEFAULT):
    """Map each centre's global ring onto its candidate slots 0..M-1."""
    c = np.asarray(centers, dtype=np.int64)
    idx = np.asarray(idx, dtype=np.int64)
    valid = np.asarray(valid, dtype=bool)
    return _map_rings(ring_ptr, ring_idx, c, idx[c], valid[c], L)


def pad_rings(ring_ptr, ring_idx, L: Optional[int] = None):
    """CSR rings -> (N, L) int64 global ids (-1 padded) and lengths (N,)."""
    ring_ptr = np.asarray(ring_ptr, dtype=np.int64)
    lens = np.diff(ring_ptr)
    L = int(lens.max()) if L is None else L
    out = np.full((len(lens), max(L, 1)), -1, dtype=np.int64)
    pos = np.arange(out.shape[1])[None]
    m = pos < np.minimum(lens, out.shape[1])[:, None]
    out[m] = np.asarray(ring_idx, dtype=np.int64)[(ring_ptr[:-1, None] + pos)[m]]
    return out, lens


class _FF(nn.Module):
    def __init__(self, d, mult=4):
        super().__init__()
        self.l1, self.l2 = nn.Linear(d, mult * d), nn.Linear(mult * d, d)

    def forward(self, x):
        return self.l2(F.gelu(self.l1(x)))


def _split_heads(x, h):
    """(..., T, d) -> (..., h, T, d / h)"""
    *lead, T, d = x.shape
    return x.reshape(*lead, T, h, d // h).transpose(-3, -2)


def _merge_heads(x):
    *lead, h, T, dh = x.shape
    return x.transpose(-3, -2).reshape(*lead, T, h * dh)


class _EncLayer(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = _FF(d)

    def forward(self, x, mask):
        q, k, v = (_split_heads(t, self.h) for t in self.qkv(self.n1(x)).chunk(3, -1))
        x = x + self.o(_merge_heads(F.scaled_dot_product_attention(q, k, v, attn_mask=mask)))
        return x + self.ff(self.n2(x))


class _DecLayer(nn.Module):
    """Pre-norm decoder block over C independent causal sequences per encoder row."""

    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o1 = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.q2, self.kv2, self.o2 = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        self.ff = _FF(d)

    def memory_kv(self, mem):
        k, v = self.kv2(mem).chunk(2, -1)
        return _split_heads(k, self.h), _split_heads(v, self.h)

    def _cross(self, x, kv, mask):
        B, C, T, d = x.shape
        q = _split_heads(self.q2(self.n2(x)).reshape(B, C * T, d), self.h)
        a = F.scaled_dot_product_attention(q, kv[0], kv[1], attn_mask=mask)
        return x + self.o2(_merge_heads(a)).reshape(B, C, T, d)

    def forward(self, x, kv, mask):
        B, C, T, d = x.shape
        q, k, v = (_split_heads(t, self.h) for t in self.qkv(self.n1(x)).chunk(3, -1))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o1(_merge_heads(a))
        x = self._cross(x, kv, mask)
        return x + self.ff(self.n3(x))

    def step(self, x, kv, mask, cache, t):
        """One incremental step."""
        q, k, v = (_split_heads(u, self.h) for u in self.qkv(self.n1(x)).chunk(3, -1))
        cache[0][:, :, :, t:t + 1] = k
        cache[1][:, :, :, t:t + 1] = v
        a = F.scaled_dot_product_attention(q, cache[0][:, :, :, :t + 1], cache[1][:, :, :, :t + 1])
        x = x + self.o1(_merge_heads(a))
        x = self._cross(x, kv, mask)
        return x + self.ff(self.n3(x))


class RingModel(nn.Module):
    """Pointer transformer for one-rings."""

    def __init__(self, in_dim: int = N_FEAT, d: int = 128, heads: int = 4, enc_layers: int = 3,
                 dec_layers: int = 3, max_len: int = L_DEFAULT, extra_dim: int = 0):
        super().__init__()
        self.d, self.max_len = d, max_len
        self.inp = nn.Sequential(nn.Linear(in_dim + extra_dim, d), nn.GELU(), nn.Linear(d, d))
        self.centre_flag = nn.Parameter(torch.zeros(d))
        self.enc = nn.ModuleList([_EncLayer(d, heads) for _ in range(enc_layers)])
        self.enc_norm = nn.LayerNorm(d)
        self.start = nn.Parameter(torch.randn(d) * 0.02)
        self.step_emb = nn.Parameter(torch.randn(max_len + 1, d) * 0.02)
        self.dec = nn.ModuleList([_DecLayer(d, heads) for _ in range(dec_layers)])
        self.dec_norm = nn.LayerNorm(d)
        self.wq, self.wk = nn.Linear(d, d), nn.Linear(d, d)
        self.stop_key = nn.Parameter(torch.randn(d) * 0.02)
        self.wstop = nn.Linear(d, d)

    def encode(self, feat, valid):
        B, S, _ = feat.shape
        x = self.inp(feat)
        x = torch.cat([x[:, :1] + self.centre_flag, x[:, 1:]], 1)
        keep = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=feat.device), valid.bool()], 1)
        mask = keep[:, None, None, :]
        for layer in self.enc:
            x = layer(x, mask)
        mem = self.enc_norm(x)
        return {"mem": mem, "mask": mask, "valid": valid.bool(),
                "kv": [layer.memory_kv(mem) for layer in self.dec],
                "keys": self.wk(mem[:, 1:]),
                "stop": self.wstop(mem[:, 0]) + self.stop_key}

    @staticmethod
    def index_enc(enc, rows):
        return {"mem": enc["mem"][rows], "mask": enc["mask"][rows], "valid": enc["valid"][rows],
                "kv": [(k[rows], v[rows]) for k, v in enc["kv"]],
                "keys": enc["keys"][rows], "stop": enc["stop"][rows]}

    def _tok_emb(self, enc, tok, t0: int = 0):
        """Decoder inputs for tokens tok (B, C, T) (-1 = START) at steps t0..t0+T-1."""
        B, C, T = tok.shape
        cand = enc["mem"][:, 1:]
        g = torch.gather(cand, 1, tok.clamp(min=0).reshape(B, C * T, 1).expand(-1, -1, self.d))
        x = torch.where((tok < 0).reshape(B, C * T, 1), self.start.expand(B, C * T, -1), g)
        return x.reshape(B, C, T, self.d) + self.step_emb[t0:t0 + T]

    def _pointer(self, enc, h, chosen, t_index):
        """H (B, C, T, d) -> masked logits (B, C, T, M+1)."""
        q = self.wq(h)
        scale = 1.0 / math.sqrt(self.d)
        lc = torch.einsum("bctd,bmd->bctm", q, enc["keys"]) * scale
        ls = torch.einsum("bctd,bd->bct", q, enc["stop"])[..., None] * scale
        ninf = torch.tensor(float("-inf"), device=h.device, dtype=lc.dtype)
        lc = torch.where(enc["valid"][:, None, None, :] & ~chosen, lc, ninf)
        stop_bad = (t_index >= 1) & (t_index < 3)
        ls = torch.where(stop_bad[None, None, :, None], ninf, ls)
        return torch.cat([lc, ls], -1)

    def decode_full(self, enc, tgt_in):
        """Teacher-forced logits for tgt_in (B, C, T) -> (B, C, T, M+1)."""
        B, C, T = tgt_in.shape
        M = enc["keys"].shape[1]
        x = self._tok_emb(enc, tgt_in)
        for layer, kv in zip(self.dec, enc["kv"]):
            x = layer(x, kv, enc["mask"])
        h = self.dec_norm(x)
        oh = F.one_hot(tgt_in.clamp(min=0), M).bool() & (tgt_in >= 0)[..., None]
        chosen = torch.cumsum(oh.to(torch.int32), dim=2) > 0
        return self._pointer(enc, h, chosen, torch.arange(T, device=tgt_in.device))

    def forward(self, feat, valid, tgt_in):
        enc = self.encode(feat, valid)
        return self.decode_full(enc, tgt_in[:, None, :])[:, 0]


def _rotation_batch(ring_local, rows, m, M):
    """
    Teacher-forcing inputs and targets of all m rotations of the rings `rows` (all of length m):
    (nb, m, m+1) each.
    """
    dev = ring_local.device
    nb = len(rows)
    if m == 0:
        return (torch.full((nb, 1, 1), -1, dtype=torch.int64, device=dev),
                torch.full((nb, 1, 1), M, dtype=torch.int64, device=dev))
    r = ring_local[rows, :m]
    j = (torch.arange(m, device=dev)[:, None] + torch.arange(m + 1, device=dev)[None]) % m
    seq = r[:, j]
    target = seq.clone()
    target[..., m] = M
    tgt_in = torch.cat([torch.full((nb, m, 1), -1, dtype=torch.int64, device=dev), seq[..., :m]], -1)
    return tgt_in, target


def _seq_scores(model, sub, tgt_in, target):
    lg = model.decode_full(sub, tgt_in)
    lg = torch.where(torch.isfinite(lg), lg, torch.full_like(lg, -1e4))
    lp = torch.log_softmax(lg, -1)
    nll = -lp.gather(-1, target[..., None]).squeeze(-1).sum(-1)
    hit = (lg.detach().argmax(-1) == target).sum(-1)
    return nll, hit


def _ring_nll_impl(model, enc, ring_local, ring_len, two_pass: bool = False):
    """
    Per row: min-over-rotations NLL, the number of correct argmax tokens of the best rotation,
    and its number of tokens (m + 1).
    """
    B = ring_local.shape[0]
    dev = ring_local.device
    M = enc["keys"].shape[1]
    nll = torch.zeros(B, device=dev)
    correct = torch.zeros(B, dtype=torch.int64, device=dev)
    lens = ring_len.clamp(min=0, max=ring_local.shape[1])
    for m in torch.unique(lens).tolist():
        rows = torch.nonzero(lens == m).squeeze(1)
        sub = model.index_enc(enc, rows)
        tgt_in, target = _rotation_batch(ring_local, rows, m, M)
        if two_pass and m > 1:
            with torch.no_grad():
                sc, _ = _seq_scores(model, {k: (v.detach() if torch.is_tensor(v) else
                                                [(a.detach(), b.detach()) for a, b in v])
                                            for k, v in sub.items()}, tgt_in, target)
                arg = sc.argmin(-1)
            ix = arg.view(-1, 1, 1).expand(-1, 1, tgt_in.shape[-1])
            best, hit = _seq_scores(model, sub, torch.gather(tgt_in, 1, ix), torch.gather(target, 1, ix))
            nll[rows] = best[:, 0]
            correct[rows] = hit[:, 0]
        else:
            seq_nll, hit = _seq_scores(model, sub, tgt_in, target)
            best, arg = seq_nll.min(-1)
            nll[rows] = best
            correct[rows] = hit.gather(1, arg[:, None]).squeeze(1)
    return nll, correct, lens + 1


def ring_nll(model, feat, valid, ring_local, ring_len):
    """(B,) minimum over cyclic rotations of the teacher-forced NLL of (ring, STOP)."""
    enc = model.encode(feat, valid)
    return _ring_nll_impl(model, enc, ring_local, ring_len)[0]


def ring_nll_stats(model, feat, valid, ring_local, ring_len):
    """ring_nll plus token accuracy counts: (nll (B,), n_correct (B,), n_tokens (B,))."""
    enc = model.encode(feat, valid)
    return _ring_nll_impl(model, enc, ring_local, ring_len)


def _new_cache(model, B, C, T, device, dtype):
    h = model.dec[0].h
    dh = model.d // h
    return [[torch.zeros(B, C, h, T, dh, device=device, dtype=dtype) for _ in range(2)] for _ in model.dec]


def _dec_step(model, enc, x, cache, t):
    for layer, kv, c in zip(model.dec, enc["kv"], cache):
        x = layer.step(x, kv, enc["mask"], c, t)
    return model.dec_norm(x)


def _step_logits(model, enc, h, chosen, t, force_stop):
    """(B, C, M+1) log-probabilities of step t (masked, NaN-free)."""
    lg = model._pointer(enc, h, chosen[:, :, None, :], torch.tensor([t], device=h.device))[:, :, 0]
    if t == 0:
        lg[..., :-1] = lg[..., :-1].masked_fill(force_stop[:, None, None], float("-inf"))
    lp = torch.log_softmax(lg, -1)
    return torch.nan_to_num(lp, nan=float("-inf"))


def _greedy(model, enc, max_len, prefix=None, prefix_len=None):
    """Greedy decoding, optionally teacher-forced through a given prefix."""
    B, M = enc["valid"].shape
    dev = enc["mem"].device
    force_stop = enc["valid"].sum(1) < 3
    if prefix is not None:
        force_stop = force_stop & (prefix_len == 0)
    cache = _new_cache(model, B, 1, max_len, dev, enc["mem"].dtype)
    seq = torch.full((B, max_len), -1, dtype=torch.int64, device=dev)
    length = torch.zeros(B, dtype=torch.int64, device=dev)
    logp = torch.zeros(B, device=dev)
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    chosen = torch.zeros(B, 1, M, dtype=torch.bool, device=dev)
    tok = torch.full((B, 1, 1), -1, dtype=torch.int64, device=dev)
    ar = torch.arange(B, device=dev)
    for t in range(max_len):
        h = _dec_step(model, enc, model._tok_emb(enc, tok, t), cache, t)
        lp = _step_logits(model, enc, h, chosen, t, force_stop)[:, 0]
        a = lp.argmax(-1)
        if prefix is not None and t < prefix.shape[1]:
            forced = t < prefix_len
            a = torch.where(forced, prefix[:, t].clamp(min=0, max=M - 1), a)
        act = ~done
        logp = logp + torch.where(act, lp[ar, a], torch.zeros_like(logp))
        add = act & (a < M)
        seq[add, t] = a[add]
        length = length + add.long()
        chosen[add, 0, a[add]] = True
        done = done | (a == M)
        if bool(done.all()):
            break
        tok = a.clamp(max=M - 1).view(B, 1, 1)
    return seq, length, logp


def _beam(model, enc, max_len, W):
    B, M = enc["valid"].shape
    dev = enc["mem"].device
    ninf = float("-inf")
    force_stop = enc["valid"].sum(1) < 3
    cache = _new_cache(model, B, W, max_len, dev, enc["mem"].dtype)
    seqs = torch.full((B, W, max_len), -1, dtype=torch.int64, device=dev)
    alive = torch.full((B, W), ninf, device=dev)
    alive[:, 0] = 0.0
    chosen = torch.zeros(B, W, M, dtype=torch.bool, device=dev)
    best_lp = torch.full((B,), ninf, device=dev)
    best_seq = torch.full((B, max_len), -1, dtype=torch.int64, device=dev)
    best_len = torch.zeros(B, dtype=torch.int64, device=dev)
    tok = torch.full((B, W, 1), -1, dtype=torch.int64, device=dev)
    ar = torch.arange(B, device=dev)
    for t in range(max_len):
        h = _dec_step(model, enc, model._tok_emb(enc, tok, t), cache, t)
        lp = _step_logits(model, enc, h, chosen, t, force_stop)
        if t == 0 or t >= 3:
            s = alive + lp[..., M]
            bs, bw = s.max(1)
            upd = bs > best_lp
            best_lp = torch.where(upd, bs, best_lp)
            best_seq[upd] = seqs[ar[upd], bw[upd]]
            best_len[upd] = t
        ext = (alive[..., None] + lp[..., :M]).reshape(B, W * M)
        vals, ids = ext.topk(W, dim=1)
        if bool((best_lp >= vals[:, 0]).all()):
            alive = vals
            break
        src, a = ids // M, ids % M
        seqs = torch.gather(seqs, 1, src[..., None].expand(-1, -1, max_len)).clone()
        seqs[:, :, t] = a
        chosen = torch.gather(chosen, 1, src[..., None].expand(-1, -1, M)).clone()
        chosen.scatter_(2, a[..., None], True)
        for c in cache:
            for i in range(2):
                ix = src.view(B, W, 1, 1, 1).expand(-1, -1, *c[i].shape[2:])
                c[i] = torch.gather(c[i], 1, ix)
        alive = vals
        tok = a[..., None]
    else:
        bs, bw = alive.max(1)
        upd = bs > best_lp
        best_lp = torch.where(upd, bs, best_lp)
        best_seq[upd] = seqs[ar[upd], bw[upd]]
        best_len[upd] = max_len
    return best_seq, best_len, best_lp


@torch.no_grad()
def decode(model, feat, valid, max_len: int = L_DEFAULT, beam: int = 1, chunk: Optional[int] = None):
    """Decode rings: greedy (beam = 1) or beam search."""
    assert max_len <= model.max_len
    B = feat.shape[0]
    chunk = chunk or max(1, 4096 // max(beam, 1))
    outs = []
    for s in range(0, B, chunk):
        enc = model.encode(feat[s:s + chunk], valid[s:s + chunk])
        outs.append(_greedy(model, enc, max_len) if beam <= 1 else _beam(model, enc, max_len, beam))
    if not outs:
        dev = feat.device
        return (torch.zeros(0, max_len, dtype=torch.int64, device=dev),
                torch.zeros(0, dtype=torch.int64, device=dev), torch.zeros(0, device=dev))
    return tuple(torch.cat([o[i] for o in outs]) for i in range(3))


@torch.no_grad()
def decode_with_prefix(model, feat, valid, prefix_local, prefix_len, max_len: int = L_DEFAULT,
                       chunk: Optional[int] = None):
    """Greedy decoding constrained to start with a given prefix."""
    assert max_len <= model.max_len
    B = feat.shape[0]
    chunk = chunk or 4096
    pl = prefix_len.to(feat.device).long().clamp(max=max_len)
    pf = prefix_local.to(feat.device).long()
    if pf.shape[1] < max_len:
        pf = torch.cat([pf, torch.full((B, max_len - pf.shape[1]), -1, dtype=torch.long, device=feat.device)], 1)
    pf = pf[:, :max_len]
    outs = []
    for s in range(0, B, chunk):
        enc = model.encode(feat[s:s + chunk], valid[s:s + chunk])
        outs.append(_greedy(model, enc, max_len, pf[s:s + chunk], pl[s:s + chunk]))
    if not outs:
        dev = feat.device
        return (torch.zeros(0, max_len, dtype=torch.int64, device=dev),
                torch.zeros(0, dtype=torch.int64, device=dev), torch.zeros(0, device=dev))
    return tuple(torch.cat([o[i] for o in outs]) for i in range(3))


def ring_match(a, a_len, b, b_len):
    """(B,) bool: ring a equals ring b up to a cyclic rotation (same direction)."""
    B = b.shape[0]
    L = max(a.shape[1], b.shape[1], 1)
    dev = b.device
    pad = lambda x: torch.cat([x, torch.full((B, L - x.shape[1]), -1, dtype=x.dtype, device=dev)], 1)
    a, b = pad(a), pad(b)
    t = torch.arange(L, device=dev)
    m = b_len.clamp(min=1)[:, None, None]
    j = (t[:, None] + t[None]) % m
    rot = torch.gather(b[:, None, :].expand(-1, L, -1), 2, j)
    inr = t[None, None] < b_len[:, None, None]
    eq = ((rot == a[:, None, :]) | ~inr).all(-1)
    cvalid = t[None] < b_len.clamp(min=1)[:, None]
    return (eq & cvalid).any(-1) & (a_len == b_len)


def _plane_basis(n):
    a = _any_tangent(n)
    return a, np.cross(n, a)


def _total_angle(D, valid, n):
    """
    Sum of wrapped signed angle increments of the offsets D (B, L, 3) (valid prefix, closing
    back to the first) around n (B, 3).
    """
    a, b = _plane_basis(n)
    ang = np.arctan2(np.einsum("blk,bk->bl", D, b), np.einsum("blk,bk->bl", D, a))
    lens = valid.sum(1)
    nxt = np.where(np.arange(D.shape[1])[None] + 1 < lens[:, None],
                   np.roll(ang, -1, axis=1), ang[:, :1])
    inc = (nxt - ang + np.pi) % (2 * np.pi) - np.pi
    return np.where(valid, inc, 0.0).sum(1)


def winding_angle(P, normals, centers, rings, lens):
    """
    Total signed winding angle (B,) of padded global rings (B, L) around their centres, in the
    tangent plane of normals[center].
    """
    P = np.asarray(P, dtype=np.float64)
    c = np.asarray(centers, dtype=np.int64)
    rings = np.asarray(rings, dtype=np.int64)
    lens = np.asarray(lens, dtype=np.int64)
    valid = np.arange(rings.shape[1])[None] < lens[:, None]
    nv = _unit(np.asarray(normals, dtype=np.float64)[c])
    Q = P[np.where(valid, rings, c[:, None])]
    D = Q - P[c][:, None]
    return _total_angle(D, valid, nv)


def _fan_direction(P, centers, rings, lens, iters: int = 50):
    """Direction that sees all of the ring's own triangles from the front as well as possible."""
    P = np.asarray(P, dtype=np.float64)
    c = np.asarray(centers, dtype=np.int64)
    rings = np.asarray(rings, dtype=np.int64)
    L = rings.shape[1]
    valid = np.arange(L)[None] < lens[:, None]
    Q = np.where(valid[..., None], P[np.where(valid, rings, c[:, None])] - P[c][:, None], 0.0)
    nxt_i = np.where(np.arange(L)[None] + 1 < lens[:, None], np.arange(L)[None] + 1, 0)
    fn = _unit(np.cross(Q, np.take_along_axis(Q, nxt_i[..., None].repeat(3, 2), 1))) * valid[..., None]
    d = _unit(fn.sum(1))
    best, best_min = d.copy(), np.full(len(d), -np.inf)
    ar = np.arange(len(d))
    for it in range(iters):
        dots = np.where(valid, np.einsum("blk,bk->bl", fn, d), np.inf)
        w = dots.argmin(1)
        m = dots[ar, w]
        better = m > best_min
        best[better], best_min[better] = d[better], m[better]
        d = _unit(d + (0.5 / (1 + it)) * fn[ar, w])
    return best, best_min


def _partial_runs(P, normals, centers, rings, lens, tol: float, min_run: int):
    """
    Longest cyclic run of ring triangles facing along n_v whose total angle stays below 2 pi -
    tol.
    """
    P = np.asarray(P, dtype=np.float64)
    B, L = rings.shape
    start = np.zeros(B, np.int64)
    run = np.zeros(B, np.int64)
    if B == 0:
        return start, run
    nv = _unit(np.asarray(normals, dtype=np.float64)[centers])
    a_, b_ = _plane_basis(nv)
    for r in range(B):
        m = int(lens[r])
        if m < 2:
            continue
        ids = rings[r, :m]
        D = P[ids] - P[centers[r]]
        nxt = np.roll(D, -1, axis=0)
        fn = np.cross(D, nxt)
        scale = np.linalg.norm(D, axis=1) * np.linalg.norm(nxt, axis=1)
        good = (fn @ nv[r]) > 1e-9 * scale
        ang = np.arctan2(D @ b_[r], D @ a_[r])
        inc = (np.roll(ang, -1) - ang + np.pi) % (2 * np.pi) - np.pi
        good &= inc > 0
        if not good.any():
            continue
        if good.all():
            s0, ln = 0, m - 1
        else:
            g2 = np.concatenate([good, good])
            best, bs, cur, cs = 0, 0, 0, 0
            for i in range(2 * m):
                if g2[i]:
                    if cur == 0:
                        cs = i
                    cur += 1
                    if cur > best and cur <= m:
                        best, bs = cur, cs
                else:
                    cur = 0
            s0, ln = bs % m, best
        tot = np.cumsum(inc[(s0 + np.arange(ln)) % m])
        ln = int(np.searchsorted(tot, 2 * np.pi - tol, side="left"))
        ln = min(ln, m - 1)
        if ln >= min_run:
            start[r], run[r] = s0, ln
    return start, run


def winding_ok_batch(P, normals, centers, rings, lens, tol: float = 0.5, fallback: bool = True,
                     return_stage: bool = False, fan_margin: float = -1.0, fan_cos: float = 0.5,
                     return_partial: bool = False, min_run: int = 2):
    """Vectorised winding_ok over padded global rings (B, L) with lengths (B,)."""
    P = np.asarray(P, dtype=np.float64)
    centers = np.asarray(centers, dtype=np.int64)
    rings = np.asarray(rings, dtype=np.int64)
    lens = np.asarray(lens, dtype=np.int64)
    ok = np.abs(winding_angle(P, normals, centers, rings, lens) - 2 * np.pi) < tol
    ok &= lens >= 3
    stage = ok.astype(np.int8)
    if fallback:
        sel = np.flatnonzero(~ok & (lens >= 3))
        if len(sel):
            c, r, ln = centers[sel], rings[sel], lens[sel]
            d, dmin = _fan_direction(P, c, r, ln)
            nv = _unit(np.asarray(normals, dtype=np.float64)[c])
            valid = np.arange(r.shape[1])[None] < ln[:, None]
            D = np.where(valid[..., None], P[np.where(valid, r, c[:, None])] - P[c][:, None], 0.0)
            ok3 = (np.abs(_total_angle(D, valid, d) - 2 * np.pi) < tol) & (np.einsum("bk,bk->b", d, nv) > fan_cos)
            ok3 &= dmin > fan_margin
            ok[sel[ok3]] = True
            stage[sel[ok3]] = 3
    if return_partial:
        rs = np.zeros(len(ok), np.int64)
        rl = np.where(ok, lens, 0).astype(np.int64)
        bad = np.flatnonzero(~ok & (lens >= 2))
        if len(bad):
            s_, l_ = _partial_runs(P, normals, centers[bad], rings[bad], lens[bad], tol, min_run)
            rs[bad], rl[bad] = s_, l_
        return (ok, stage, rs, rl) if return_stage else (ok, rs, rl)
    return (ok, stage) if return_stage else ok


def winding_ok(P, normals, center, ring_global, tol: float = 0.5, fallback: bool = True) -> bool:
    """True if the ring winds +2 pi (within tol) around normals[center] in its tangent plane."""
    r = np.asarray(ring_global, dtype=np.int64).reshape(1, -1)
    return bool(winding_ok_batch(P, normals, np.array([int(center)]), r, np.array([r.shape[1]]),
                                 tol=tol, fallback=fallback)[0])


def perturb_vertices(V, normals, sigma: float, seed) -> np.ndarray:
    """
    V + isotropic Gaussian noise of std `sigma` (absolute) per axis, so both the tangential and
    the normal component have std sigma.
    """
    V = np.asarray(V)
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    out = V.astype(np.float64) + rng.normal(0.0, float(sigma), size=V.shape)
    return out.astype(V.dtype) if np.issubdtype(V.dtype, np.floating) else out


def perturb_normals(normals, angle_std: float, flip_frac: float, seed) -> np.ndarray:
    """
    Unit normals rotated by a random tangent offset of angular std `angle_std` (radians), with a
    fraction `flip_frac` of signs flipped.
    """
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    N = _unit(np.asarray(normals, dtype=np.float64))
    if angle_std > 0:
        N = _unit(N + rng.normal(0.0, float(angle_std), size=N.shape))
    if flip_frac > 0:
        N = np.where((rng.random(len(N)) < flip_frac)[:, None], -N, N)
    return N


def insert_spurious(V, normals, frac: float, e: float, seed):
    """
    Spurious vertices (normal offsets and near-duplicates) for training on realistic vertex
    sets.
    """
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    V = np.asarray(V, dtype=np.float64)
    N = _unit(np.asarray(normals, dtype=np.float64))
    n = len(V)
    s = int(round(frac * n))
    if s <= 0 or n == 0:
        return V.copy(), N.copy(), np.zeros(n, bool)
    src = rng.integers(0, n, size=s)
    kind = rng.random(s) < 0.5
    off_n = rng.normal(0.0, 0.3 * e, size=s)[:, None] * N[src]
    u = _unit(rng.normal(size=(s, 3)))
    off_b = u * (0.3 * e * rng.random(s) ** (1.0 / 3.0))[:, None]
    Vs = V[src] + np.where(kind[:, None], off_n, off_b)
    return np.vstack([V, Vs]), np.vstack([N, N[src]]), np.r_[np.zeros(n, bool), np.ones(s, bool)]


def carry_rings(P_pred, V_gt, F_gt, radius: float, seed=0):
    """Ring targets for a *predicted* vertex set."""
    from scipy.optimize import linear_sum_assignment
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    from method.targets import collapse_into, one_rings

    Pp = np.asarray(P_pred, dtype=np.float64).reshape(-1, 3)
    Vg = np.asarray(V_gt, dtype=np.float64).reshape(-1, 3)
    Fg = np.asarray(F_gt, dtype=np.int64).reshape(-1, 3)
    n_p, n_g = len(Pp), len(Vg)
    match_g = np.full(n_p, -1, np.int64)
    match_p = np.full(n_g, -1, np.int64)
    if n_p and n_g:
        pairs = cKDTree(Pp).sparse_distance_matrix(cKDTree(Vg), radius, output_type="ndarray")
        if len(pairs):
            i, j, d = pairs["i"].astype(np.int64), pairs["j"].astype(np.int64), pairs["v"]
            g = coo_matrix((np.ones(len(i)), (i, n_p + j)), shape=(n_p + n_g, n_p + n_g))
            _, lab = connected_components(g, directed=False)
            comp = lab[i]
            order = np.argsort(comp, kind="stable")
            i, j, d, comp = i[order], j[order], d[order], comp[order]
            cuts = np.flatnonzero(np.diff(comp)) + 1
            for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(i)]):
                ii, jj, dd = i[a:b], j[a:b], d[a:b]
                ui, ri = np.unique(ii, return_inverse=True)
                uj, rj = np.unique(jj, return_inverse=True)
                big = 1e6 + radius
                C = np.full((len(ui), len(uj)), big)
                C[ri, rj] = dd
                r_, c_ = linear_sum_assignment(C)
                good = C[r_, c_] < big
                match_g[ui[r_[good]]] = uj[c_[good]]
                match_p[uj[c_[good]]] = ui[r_[good]]
    matched = match_p >= 0
    V2, F2, keep, survived = collapse_into(Vg, Fg, ~matched, prefer=matched, seed=seed)
    ptr_g, idx_g = one_rings(F2, len(V2))
    orig = np.full(len(V2), -1, np.int64)
    orig[keep[survived]] = np.flatnonzero(survived)
    ok = np.ones(n_p, bool)
    rings = [[] for _ in range(n_p)]
    for p in np.flatnonzero(match_g >= 0).tolist():
        cv = int(keep[match_g[p]])
        r = idx_g[ptr_g[cv]:ptr_g[cv + 1]]
        og = orig[r]
        if len(r) < 3 or (og < 0).any() or not matched[og].all():
            ok[p] = False
            continue
        rings[p] = match_p[og].tolist()
    ptr = np.zeros(n_p + 1, np.int64)
    ptr[1:] = np.cumsum([len(r) for r in rings])
    idx = np.asarray([x for r in rings for x in r], dtype=np.int32)
    return ptr, idx, ok
