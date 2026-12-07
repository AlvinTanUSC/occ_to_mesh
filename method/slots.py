"""
SlotNet: a dense 3D U-Net with a per-voxel slot head, its matching loss, and vertex extraction.
"""

import itertools
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree


def voxel_centres_1d(res: int) -> np.ndarray:
    h = 2.0 / res
    return (-1.0 + h * (np.arange(res) + 0.5)).astype(np.float32)


def make_input(occ) -> np.ndarray:
    """
    (R, R, R) occupancy -> (5, R, R, R) float32: unclipped occupancy, occupancy clipped to [0,
    1], voxel-centre x, y, z in [-1, 1].
    """
    if isinstance(occ, torch.Tensor):
        o = occ.float()
        R = o.shape[-1]
        c = torch.as_tensor(voxel_centres_1d(R), device=o.device)
        gx, gy, gz = torch.meshgrid(c, c, c, indexing="ij")
        return torch.stack([o, o.clamp(0.0, 1.0), gx, gy, gz], 0)
    o = np.asarray(occ, dtype=np.float32)
    R = o.shape[-1]
    assert o.shape == (R, R, R), o.shape
    c = voxel_centres_1d(R)
    out = np.empty((5, R, R, R), np.float32)
    out[0] = o
    out[1] = np.clip(o, 0.0, 1.0)
    out[2] = c[:, None, None]
    out[3] = c[None, :, None]
    out[4] = c[None, None, :]
    return out


# Symmetry s = (perm, signs): p'[a] = signs[a] * p[perm[a]]. Index 0 is the identity.
CUBE_SYMMETRIES = [(tuple(p), tuple(s)) for p in itertools.permutations(range(3))
                   for s in itertools.product((1, -1), repeat=3)]
assert len(CUBE_SYMMETRIES) == 48 and CUBE_SYMMETRIES[0] == ((0, 1, 2), (1, 1, 1))


def _sym(sym):
    return CUBE_SYMMETRIES[sym] if isinstance(sym, (int, np.integer)) else sym


def sym_points(P, sym):
    """
    Apply a cube symmetry (index 0..47 or (perm, signs)) to points or vectors (..., 3): p'[a] =
    signs[a] * p[perm[a]].
    """
    perm, signs = _sym(sym)
    if isinstance(P, torch.Tensor):
        s = torch.tensor(signs, dtype=P.dtype, device=P.device)
        return P[..., list(perm)] * s
    P = np.asarray(P)
    return P[..., list(perm)] * np.asarray(signs, dtype=P.dtype)


def sym_voxels(idx, sym, res: int):
    """Same symmetry on integer voxel indices (..., 3)."""
    perm, signs = _sym(sym)
    if isinstance(idx, torch.Tensor):
        out = idx[..., list(perm)].clone()
    else:
        out = np.asarray(idx)[..., list(perm)].copy()
    for a in range(3):
        if signs[a] < 0:
            out[..., a] = res - 1 - out[..., a]
    return out


def sym_grid(grid, sym):
    """
    Same symmetry on a grid whose last three axes are spatial (..., R, R, R): out[i'] = grid[i]
    with i' = sym_voxels(i).
    """
    perm, signs = _sym(sym)
    lead = grid.ndim - 3
    axes = list(range(lead)) + [lead + p for p in perm]
    flip = [lead + a for a in range(3) if signs[a] < 0]
    if isinstance(grid, torch.Tensor):
        g = grid.permute(*axes)
        return g.flip(flip) if flip else g.contiguous()
    g = np.transpose(np.asarray(grid), axes)
    return np.ascontiguousarray(np.flip(g, flip) if flip else g)


def augment(sample: dict, sym) -> dict:
    """Apply one cube symmetry to a training sample."""
    out = dict(sample)
    R = sample["occupancy"].shape[-1]
    out["occupancy"] = sym_grid(sample["occupancy"], sym)
    out["V"] = sym_points(sample["V"], sym)
    if "normals" in sample:
        out["normals"] = sym_points(sample["normals"], sym)
    out["active_idx"] = sym_voxels(sample["active_idx"], sym, R)
    return out


def _gn(c, groups=8):
    return nn.GroupNorm(math.gcd(groups, c), c)


class ResBlock(nn.Module):
    """Pre-activation residual block: GN-SiLU-Conv3-GN-SiLU-Conv3 + (1x1) skip."""

    def __init__(self, cin, cout):
        super().__init__()
        self.n1, self.c1 = _gn(cin), nn.Conv3d(cin, cout, 3, padding=1)
        self.n2, self.c2 = _gn(cout), nn.Conv3d(cout, cout, 3, padding=1)
        self.skip = nn.Conv3d(cin, cout, 1) if cin != cout else nn.Identity()
        nn.init.zeros_(self.c2.weight)
        nn.init.zeros_(self.c2.bias)

    def forward(self, x):
        h = self.c1(F.silu(self.n1(x)))
        h = self.c2(F.silu(self.n2(h)))
        return self.skip(x) + h


class UNet3D(nn.Module):
    """Dense 3D U-Net with residual blocks and skip concatenation, output at full resolution."""

    def __init__(self, in_ch=5, base=32, levels=4, feat=64, blocks=2):
        super().__init__()
        ch = [base * 2 ** l for l in range(levels)]
        self.stem = nn.Conv3d(in_ch, ch[0], 3, padding=1)
        self.enc = nn.ModuleList([nn.Sequential(*[ResBlock(c, c) for _ in range(blocks)]) for c in ch])
        self.down = nn.ModuleList([nn.Conv3d(ch[l], ch[l + 1], 2, stride=2) for l in range(levels - 1)])
        self.up = nn.ModuleList([nn.ConvTranspose3d(ch[l + 1], ch[l], 2, stride=2) for l in range(levels - 1)])
        self.dec = nn.ModuleList([nn.Sequential(ResBlock(2 * ch[l], ch[l]),
                                                *[ResBlock(ch[l], ch[l]) for _ in range(blocks - 1)])
                                  for l in range(levels - 1)])
        self.out_norm = _gn(ch[0])
        self.out = nn.Conv3d(ch[0], feat, 1)

    def forward(self, x):
        h = self.stem(x)
        skips = []
        for l, enc in enumerate(self.enc):
            h = enc(h)
            if l < len(self.down):
                skips.append(h)
                h = self.down[l](h)
        for l in reversed(range(len(self.up))):
            h = self.dec[l](torch.cat([self.up[l](h), skips[l]], 1))
        return self.out(F.silu(self.out_norm(h)))


NEIGHBOURS = ((0, 0, 0), (-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))


class SlotNet(nn.Module):
    """Encoder + slot head."""

    def __init__(self, in_ch=5, base=32, levels=4, feat=64, k=4, emb=64,
                 hidden=256, slot_dim=32, head_layers=2, blocks=2, exist_bias=-1.0, ckpt_chunk=16384):
        super().__init__()
        self.ckpt_chunk = ckpt_chunk
        self.k, self.feat, self.emb_dim = k, feat, emb
        self.unet = UNet3D(in_ch, base, levels, feat, blocks)
        self.slot_emb = nn.Embedding(k, slot_dim)
        self.in_vox = nn.Linear(len(NEIGHBOURS) * feat, hidden)
        self.in_slot = nn.Linear(slot_dim, hidden, bias=False)
        self.norm0 = nn.LayerNorm(hidden)
        self.layers = nn.ModuleList([nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.SiLU(),
                                                   nn.Linear(hidden, hidden)) for _ in range(head_layers)])
        self.norm_out = nn.LayerNorm(hidden)
        self.n_out = 3 + 1 + 3 + 3 + emb
        self.head = nn.Linear(hidden, self.n_out)
        with torch.no_grad():
            self.head.weight[:7].mul_(0.1)
            self.head.bias.zero_()
            self.head.bias[3] = exist_bias

    def gather(self, phi, vox_b, vox_idx):
        """(A, 7, C) features of each active voxel and its 6 neighbours."""
        B, C, R = phi.shape[0], phi.shape[1], phi.shape[-1]
        P = R + 2
        flat = F.pad(phi, (1, 1, 1, 1, 1, 1)).permute(0, 2, 3, 4, 1).reshape(B * P ** 3, C)
        off = torch.tensor(NEIGHBOURS, device=phi.device, dtype=torch.long)
        ijk = vox_idx.long()[:, None, :] + 1 + off[None]
        lin = ((vox_b.long()[:, None] * P + ijk[..., 0]) * P + ijk[..., 1]) * P + ijk[..., 2]
        return flat.index_select(0, lin.reshape(-1)).reshape(-1, len(NEIGHBOURS), C)

    def _mlp(self, g):
        sl = self.in_slot(self.slot_emb.weight)
        h = F.silu(self.norm0(self.in_vox(g)[:, None, :] + sl[None]))
        for layer in self.layers:
            h = h + layer(h)
        return self.head(F.silu(self.norm_out(h)))

    def head_forward(self, phi, vox_b, vox_idx):
        A = vox_idx.shape[0]
        g = self.gather(phi, vox_b, vox_idx).flatten(start_dim=1)
        c = self.ckpt_chunk
        if c and A > c and self.training and torch.is_grad_enabled():
            # Activation checkpointing: per-slot activations cost ~80 KB per active voxel.
            from torch.utils.checkpoint import checkpoint
            y = torch.cat([checkpoint(self._mlp, g[i:i + c], use_reentrant=False) for i in range(0, A, c)])
        else:
            y = self._mlp(g)
        return {
            "offset": 0.6 * torch.tanh(y[..., 0:3]),
            "logit": y[..., 3],
            "normal": F.normalize(y[..., 4:7], dim=-1, eps=1e-6),
            "flag_logits": y[..., 7:10],
            "emb": y[..., 10:],
        }

    def forward(self, x, vox_b, vox_idx):
        phi = self.unet(x)
        out = self.head_forward(phi, vox_b, vox_idx)
        out["phi"] = phi
        return out


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


_PERM_CACHE = {}


def _perms(k, device):
    key = (k, str(device))
    if key not in _PERM_CACHE:
        _PERM_CACHE[key] = torch.tensor(list(itertools.permutations(range(k))), dtype=torch.long, device=device)
    return _PERM_CACHE[key]


@torch.no_grad()
def match_slots(offset, logit, tgt_offset, tgt_mask, lam_match=1.0):
    """Exact min-cost matching per voxel by enumerating the k! permutations."""
    A, k = logit.shape
    pa = _perms(k, offset.device)
    d2 = ((offset.float()[:, :, None, :] - tgt_offset.float()[:, None, :, :]) ** 2).sum(-1)
    cost = d2 - lam_match * F.logsigmoid(logit.float())[:, :, None]
    cost = torch.where(tgt_mask[:, None, :], cost, torch.zeros((), device=cost.device))
    ci = cost[:, torch.arange(k, device=cost.device)[None, :], pa]
    total = ci.sum(-1)
    best = total.argmin(1)
    perm = pa[best]
    matched = torch.gather(tgt_mask, 1, perm)
    perm = torch.where(matched, perm, torch.full_like(perm, -1))
    return perm, total.gather(1, best[:, None])[:, 0]


_FACES = ((0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1))


@torch.no_grad()
def _boundary_moves(off, logit, tgt_offset, tgt_mask, perm, vox_b, vox_idx, tol, lam_match):
    """, greedy and vectorised."""
    A, k = logit.shape
    dev = off.device
    empty = None
    if A == 0 or tol <= 0:
        return empty
    G = int(vox_idx.max().item()) + 1
    R = G + 2
    lin = ((vox_b.long() * R + vox_idx[:, 0].long() + 1) * R + vox_idx[:, 1].long() + 1) * R + vox_idx[:, 2].long() + 1
    order = torch.argsort(lin)
    slin = lin[order]
    m_pred = perm >= 0
    lsig = F.logsigmoid(logit.float())
    cost_a = torch.full(tgt_mask.shape, float("inf"), device=dev)
    slot_of = torch.full(tgt_mask.shape, -1, dtype=torch.long, device=dev)
    ra, sa = torch.nonzero(m_pred, as_tuple=True)
    ca = perm[ra, sa]
    d2 = ((off.float()[ra, sa] - tgt_offset.float()[ra, ca]) ** 2).sum(-1)
    cost_a[ra, ca] = d2 - lam_match * lsig[ra, sa]
    slot_of[ra, ca] = sa
    moves = []
    for axis, side in _FACES:
        near = tgt_mask & (side * tgt_offset[..., axis].float() > 0.5 - tol)
        rows, cols = torch.nonzero(near, as_tuple=True)
        if len(rows) == 0:
            continue
        nb = vox_idx[rows].long().clone()
        nb[:, axis] += side
        inside = (nb >= 0).all(1) & (nb < G).all(1)
        q = ((vox_b[rows].long() * R + nb[:, 0] + 1) * R + nb[:, 1] + 1) * R + nb[:, 2] + 1
        pos = torch.searchsorted(slin, q).clamp(max=len(slin) - 1)
        hit = inside & (slin[pos] == q)
        if not hit.any():
            continue
        rows, cols, rb = rows[hit], cols[hit], order[pos[hit]]
        o_b = tgt_offset.float()[rows, cols].clone()
        o_b[:, axis] -= side
        free = ~m_pred[rb]
        cb = ((off.float()[rb] - o_b[:, None, :]) ** 2).sum(-1) - lam_match * lsig[rb]
        cb = torch.where(free, cb, torch.full_like(cb, float("inf")))
        best, sb = cb.min(1)
        gain = cost_a[rows, cols] - best
        ok = torch.isfinite(best) & (gain > 0)
        if ok.any():
            moves.append((rows[ok], slot_of[rows[ok], cols[ok]], cols[ok], rb[ok], sb[ok], o_b[ok], gain[ok]))
    if not moves:
        return empty
    cat = [torch.cat([mv[i] for mv in moves]) for i in range(7)]
    rows, sa_, cols, rb, sb, o_b, gain = cat
    o = torch.argsort(-gain)
    rows, sa_, cols, rb, sb, o_b = rows[o], sa_[o], cols[o], rb[o], sb[o], o_b[o]
    def first(key):
        u, inv = torch.unique(key, return_inverse=True)
        idx = torch.full((len(u),), len(key), dtype=torch.long, device=dev)
        idx = idx.scatter_reduce(0, inv, torch.arange(len(key), device=dev), "amin")
        keep = torch.zeros(len(key), dtype=torch.bool, device=dev)
        keep[idx] = True
        return keep
    keep = first(rows * k + cols)
    keep &= first(rb * k + sb)
    return rows[keep], sa_[keep], cols[keep], rb[keep], sb[keep], o_b[keep]


def slot_loss(out, tgt_offset, tgt_mask, tgt_normal, tgt_flag, lam_n=0.1, lam_f=0.1, lam_match=1.0,
              boundary_tol=0.0, vox_b=None, vox_idx=None):
    """Vertex loss."""
    off, logit = out["offset"], out["logit"]
    tgt_mask = tgt_mask.bool()
    perm, _ = match_slots(off.detach(), logit.detach(), tgt_offset, tgt_mask, lam_match)
    m = perm >= 0
    pc = perm.clamp(min=0)
    t_off = torch.gather(tgt_offset.to(off.dtype), 1, pc[..., None].expand(-1, -1, 3))
    t_nrm = torch.gather(tgt_normal.to(off.dtype), 1, pc[..., None].expand(-1, -1, 3))
    t_flg = torch.gather(tgt_flag.long(), 1, pc).clamp(0, 2)
    n_moved = 0
    if boundary_tol and boundary_tol > 0:
        if vox_b is None or vox_idx is None:
            raise ValueError("boundary_tol needs vox_b and vox_idx")
        mv = _boundary_moves(off.detach(), logit.detach(), tgt_offset, tgt_mask, perm, vox_b, vox_idx,
                             float(boundary_tol), lam_match)
        if mv is not None:
            ra, sa, ca, rb, sb, o_b = mv
            m = m.clone()
            perm = perm.clone()
            had = sa >= 0
            m[ra[had], sa[had]] = False
            perm[ra[had], sa[had]] = -1
            m[rb, sb] = True
            t_off, t_nrm, t_flg = t_off.clone(), t_nrm.clone(), t_flg.clone()
            t_off[rb, sb] = o_b.to(t_off.dtype)
            t_nrm[rb, sb] = tgt_normal.to(off.dtype)[ra, ca]
            t_flg[rb, sb] = tgt_flag.long()[ra, ca].clamp(0, 2)
            n_moved = int(len(ra))
    mf = m.to(off.dtype)
    n = mf.sum().clamp(min=1.0)
    pos = ((off - t_off).abs().sum(-1) * mf).sum() / n
    # An empty active band would make the mean BCE 0/0 = NaN; keep it 0 and in the graph.
    exist = F.binary_cross_entropy_with_logits(logit, mf) if logit.numel() else logit.sum()
    normal = ((1.0 - (out["normal"] * t_nrm).sum(-1).abs()) * mf).sum() / n
    ce = F.cross_entropy(out["flag_logits"].reshape(-1, 3), t_flg.reshape(-1), reduction="none").reshape(m.shape)
    flag = (ce * mf).sum() / n
    total = pos + exist + lam_n * normal + lam_f * flag
    return {"total": total, "pos": pos, "exist": exist, "normal": normal, "flag": flag,
            "perm": perm, "matched": m, "n_matched": int(m.sum()), "n_moved": n_moved}


def slot_tensors(V, normals, flags, active_idx, slot_vid, res: int):
    """Per-slot targets from the step-1 arrays: offset (V[vid] - centre) / h, mask, normal, flag."""
    h = 2.0 / res
    vid = np.asarray(slot_vid).astype(np.int64)
    mask = vid >= 0
    v = np.where(mask, vid, 0)
    centre = -1.0 + (np.asarray(active_idx, np.float64) + 0.5) * h
    off = (np.asarray(V, np.float64)[v] - centre[:, None, :]) / h
    off[~mask] = 0.0
    nrm = np.asarray(normals, np.float32)[v]
    nrm[~mask] = 0.0
    flg = np.asarray(flags).astype(np.int64)[v]
    flg[~mask] = 0
    return off.astype(np.float32), mask, nrm, flg


def _merge_clusters(P, r):
    """Connected components of the graph {(i, j): |P_i - P_j| < r}."""
    n = len(P)
    if n == 0 or r is None or r <= 0:
        return np.arange(n), n
    pairs = cKDTree(P).query_pairs(r, output_type="ndarray")
    if len(pairs) == 0:
        return np.arange(n), n
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    nc, lab = connected_components(g, directed=False)
    return lab, nc


def extract_vertices(out, vox_b, vox_idx, res, tau=0.5, merge_dist=None, to_numpy=True):
    """Predicted vertices per batch element."""
    h = 2.0 / res
    if merge_dist is None:
        merge_dist = 0.3 * h
    off, logit = out["offset"], out["logit"]
    B = int(out["phi"].shape[0]) if "phi" in out else int(vox_b.max().item()) + 1 if len(vox_b) else 1
    k = logit.shape[1]
    centre = -1.0 + (vox_idx.to(off.dtype) + 0.5) * h
    P_all = (centre[:, None, :] + off * h).reshape(-1, 3)
    ex_all = torch.sigmoid(logit).reshape(-1)
    nrm_all = out["normal"].reshape(-1, 3)
    sh_all = torch.softmax(out["flag_logits"], -1).reshape(-1, 3)
    emb_all = out["emb"].reshape(-1, out["emb"].shape[-1])
    b_all = vox_b.long()[:, None].expand(-1, k).reshape(-1)
    keep_all = ex_all > tau
    res_list = []
    for b in range(B):
        sel = torch.nonzero(keep_all & (b_all == b))[:, 0]
        P, ex, nrm, sh, emb = P_all[sel], ex_all[sel], nrm_all[sel], sh_all[sel], emb_all[sel]
        lab, nc = _merge_clusters(P.detach().cpu().double().numpy(), merge_dist)
        if nc < len(sel):
            dev = P.device
            lab_t = torch.as_tensor(lab, device=dev, dtype=torch.long)
            w = ex
            wsum = torch.zeros(nc, device=dev, dtype=w.dtype).index_add(0, lab_t, w)

            def wavg(x):
                acc = torch.zeros((nc,) + x.shape[1:], device=dev, dtype=x.dtype)
                return acc.index_add(0, lab_t, x * w.reshape(-1, *([1] * (x.ndim - 1)))) / \
                    wsum.reshape(-1, *([1] * (x.ndim - 1)))

            order = np.lexsort((-ex.detach().cpu().numpy(), lab))
            first = order[np.r_[True, lab[order][1:] != lab[order][:-1]]]
            ref = nrm[torch.as_tensor(first, device=dev, dtype=torch.long)][lab_t]
            sgn = torch.where((nrm * ref).sum(-1, keepdim=True) < 0, -1.0, 1.0).to(nrm.dtype)
            P, nrm, sh, emb = wavg(P), F.normalize(wavg(nrm * sgn), dim=-1, eps=1e-6), wavg(sh), wavg(emb)
            ex = torch.full((nc,), -1.0, device=dev, dtype=ex.dtype).scatter_reduce(0, lab_t, ex, "amax")
        d = {"P": P, "normals": nrm, "exist": ex, "sharp": sh, "emb": emb}
        if to_numpy:
            d = {key: v.detach().float().cpu().numpy() for key, v in d.items()}
        res_list.append(d)
    return res_list


def vertex_f1(P_pred, P_gt, radius):
    """One-to-one vertex matching within `radius` by greedy nearest pairs."""
    def _np(x):
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
        return np.asarray(x, np.float64).reshape(-1, 3)
    A, Bg = _np(P_pred), _np(P_gt)
    na, nb = len(A), len(Bg)
    if na == 0 or nb == 0:
        p = 1.0 if na == 0 and nb == 0 else 0.0
        return p, p, p
    pairs = cKDTree(A).sparse_distance_matrix(cKDTree(Bg), radius, output_type="ndarray")
    i, j, d = pairs["i"], pairs["j"], pairs["v"]
    order = np.argsort(d, kind="stable")
    used_a = np.zeros(na, bool)
    used_b = np.zeros(nb, bool)
    m = 0
    for a, b in zip(i[order], j[order]):
        if not used_a[a] and not used_b[b]:
            used_a[a] = used_b[b] = True
            m += 1
    prec, rec = m / na, m / nb
    f1 = 0.0 if m == 0 else 2 * prec * rec / (prec + rec)
    return prec, rec, f1
