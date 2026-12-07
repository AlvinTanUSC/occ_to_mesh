"""
Mesh assembly from per-vertex rings, and closure of the remaining holes.

Every ring proposes the oriented triangles (v, r_i, r_{i+1}). Triangles are inserted greedily
by vote count and score; an insertion is accepted only if the mesh stays edge-manifold,
vertex-manifold and consistently oriented. Small holes are then filled (Liepa 2003) and
`close_holes` closes every remaining boundary loop.
"""

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from evaluation.validity import _segments_hit_triangles

__all__ = ["ring_triangles", "assemble", "fill_holes", "close_holes", "boundary_loops", "mesh_report",
           "drop_small_components"]


def _unique_rows(t: np.ndarray, n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Unique rows of a (T, 3) non-negative int64 array (sorted), with the inverse map."""
    if len(t) == 0:
        return t.reshape(0, 3), np.zeros(0, dtype=np.int64)
    n = max(int(n), int(t.max()) + 1)
    if float(n) ** 3 < 2.0 ** 62:
        key = (t[:, 0] * n + t[:, 1]) * n + t[:, 2]
        uk, first, inv = np.unique(key, return_index=True, return_inverse=True)
        return t[first], inv.reshape(-1)
    u, inv = np.unique(t, axis=0, return_inverse=True)
    return u, inv.reshape(-1)


def _canonical_rotation(t: np.ndarray) -> np.ndarray:
    """Rotate each oriented triangle so that its smallest id comes first."""
    r = np.argmin(t, axis=1)
    cols = (r[:, None] + np.arange(3)[None, :]) % 3
    return np.take_along_axis(t, cols, axis=1)


def _tri_areas(P: np.ndarray, F: np.ndarray) -> np.ndarray:
    if len(F) == 0:
        return np.zeros(0)
    a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


def _halfedges(F: np.ndarray) -> np.ndarray:
    return np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])


def mesh_report(F: np.ndarray, n_vertices: Optional[int] = None) -> Dict[str, int]:
    """
    Vectorised validity check of a face array (independent of the incremental bookkeeping in
    `assemble`).
    """
    F = np.asarray(F, dtype=np.int64).reshape(-1, 3)
    out = dict(n_nonmanifold_edges=0, n_duplicate_directed=0, n_boundary_edges=0,
               n_nonmanifold_vertices=0, n_degenerate=0, n_duplicate_faces=0, watertight=0)
    if len(F) == 0:
        return out
    n = int(F.max()) + 1 if n_vertices is None else max(int(n_vertices), int(F.max()) + 1)
    out["n_degenerate"] = int(((F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 2] == F[:, 0])).sum())
    _, inv = _unique_rows(np.sort(F, axis=1), n)
    out["n_duplicate_faces"] = int(len(F) - len(np.unique(inv)))
    he = _halfedges(F)
    dkey = he[:, 0] * n + he[:, 1]
    _, dcnt = np.unique(dkey, return_counts=True)
    out["n_duplicate_directed"] = int((dcnt > 1).sum())
    ukey = np.minimum(he[:, 0], he[:, 1]) * n + np.maximum(he[:, 0], he[:, 1])
    _, ucnt = np.unique(ukey, return_counts=True)
    out["n_nonmanifold_edges"] = int((ucnt > 2).sum())
    out["n_boundary_edges"] = int((ucnt == 1).sum())
    a, b, c = F[:, 0], F[:, 1], F[:, 2]
    cv = np.concatenate([a, b, c])
    cx = np.concatenate([b, c, a])
    cy = np.concatenate([c, a, b])
    kx, ky = cv * n + cx, cv * n + cy
    nodes, ninv = np.unique(np.concatenate([kx, ky]), return_inverse=True)
    m = len(cv)
    g = coo_matrix((np.ones(m), (ninv[:m], ninv[m:])), shape=(len(nodes), len(nodes)))
    _, lab = connected_components(g, directed=False)
    node_v = nodes // n
    pairs = np.unique(node_v * (lab.max() + 1) + lab)
    fans = np.bincount(pairs // (lab.max() + 1), minlength=n)
    out["n_nonmanifold_vertices"] = int((fans > 1).sum())
    closed = out["n_boundary_edges"] == 0 and out["n_nonmanifold_edges"] == 0 and \
        out["n_duplicate_directed"] == 0
    out["watertight"] = int(closed)
    return out


def ring_triangles(ring_ptr, ring_idx, ring_score=None, closed=None):
    """All triangles (v, r_i, r_{i+1 mod m}) proposed by the rings."""
    ptr = np.asarray(ring_ptr, dtype=np.int64).reshape(-1)
    idx = np.asarray(ring_idx, dtype=np.int64).reshape(-1)
    n = len(ptr) - 1
    empty = (np.zeros((0, 3), np.int64), np.zeros(0, np.int64), np.zeros(0, np.float64))
    if n <= 0:
        return empty
    rs = np.zeros(n, np.float64) if ring_score is None else np.asarray(ring_score, np.float64).reshape(-1)
    cl = np.ones(n, bool) if closed is None else np.asarray(closed, bool).reshape(-1)
    lens = np.diff(ptr)
    good = np.where(cl, lens >= 3, lens >= 2)
    if not good.any():
        return empty
    gv = np.nonzero(good)[0]
    gl = lens[gv]
    centre = np.repeat(gv, gl)
    start = np.repeat(ptr[gv], gl)
    off = np.arange(gl.sum()) - np.repeat(np.cumsum(gl) - gl, gl)
    pos = start + off
    nxt = start + (off + 1) % np.repeat(gl, gl)
    t = np.stack([centre, idx[pos], idx[nxt]], axis=1)
    ok = (t >= 0).all(axis=1) & (t < n).all(axis=1)
    ok &= np.repeat(cl[gv], gl) | (off + 1 < np.repeat(gl, gl))
    ok &= (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])
    t, centre = t[ok], centre[ok]
    if len(t) == 0:
        return empty
    t = _canonical_rotation(t)
    tris, tid = _unique_rows(t, n)
    pk = np.unique(tid * n + centre)
    ptid, pcen = pk // n, pk % n
    votes = np.bincount(ptid, minlength=len(tris)).astype(np.int64)
    score = np.bincount(ptid, weights=rs[pcen], minlength=len(tris)).astype(np.float64)
    return tris.astype(np.int64), votes, score


class _TriHash:
    """Uniform spatial hash of inserted faces for the optional intersection test."""

    def __init__(self, P: np.ndarray, tris: np.ndarray):
        self.P = P
        self.tris = tris
        self.T = P[tris] if len(tris) else np.zeros((0, 3, 3))
        lo, hi = self.T.min(axis=1), self.T.max(axis=1)
        cell = 2.0 * float(np.median((hi - lo).max(axis=1))) if len(tris) else 1.0
        self.cell = max(cell, 1e-12)
        self.lo, self.hi = lo, hi
        self.c0 = np.floor(lo / self.cell).astype(np.int64).tolist()
        self.c1 = np.floor(hi / self.cell).astype(np.int64).tolist()
        self.grid: Dict[Tuple[int, int, int], List[int]] = {}
        self.alive = None

    def _cells(self, t: int):
        (x0, y0, z0), (x1, y1, z1) = self.c0[t], self.c1[t]
        return [(i, j, k) for i in range(x0, x1 + 1) for j in range(y0, y1 + 1) for k in range(z0, z1 + 1)]

    def add(self, t: int):
        g = self.grid
        for key in self._cells(t):
            lst = g.get(key)
            if lst is None:
                g[key] = [t]
            else:
                lst.append(t)

    def remove(self, t: int):
        for key in self._cells(t):
            lst = self.grid.get(key)
            if lst is not None and t in lst:
                lst.remove(t)

    def intersects(self, t: int) -> bool:
        """Proper intersection of candidate t with an inserted face sharing no vertex with it."""
        g, alive = self.grid, self.alive
        cand = set()
        for key in self._cells(t):
            lst = g.get(key)
            if lst:
                cand.update(lst)
        if not cand:
            return False
        c = np.fromiter((s for s in cand if alive[s]), dtype=np.int64)
        if len(c) == 0:
            return False
        lo, hi = self.lo[t], self.hi[t]
        c = c[np.all((self.lo[c] <= hi) & (self.hi[c] >= lo), axis=1)]
        if len(c) == 0:
            return False
        c = c[~np.isin(self.tris[c], self.tris[t]).any(axis=1)]
        if len(c) == 0:
            return False
        K = len(c)
        Y = self.T[c]
        X = np.broadcast_to(self.T[t], (K, 3, 3))
        p0 = np.concatenate([X[:, 0], X[:, 1], X[:, 2], Y[:, 0], Y[:, 1], Y[:, 2]])
        p1 = np.concatenate([X[:, 1], X[:, 2], X[:, 0], Y[:, 1], Y[:, 2], Y[:, 0]])
        tri = np.concatenate([np.tile(Y, (3, 1, 1)), np.tile(X, (3, 1, 1))])
        return bool(_segments_hit_triangles(p0, p1, tri[:, 0], tri[:, 1], tri[:, 2]).any())


_OK, _REJ_EDGE, _REJ_FAN, _REJ_X = 0, 1, 2, 3


class _Builder:
    """Incremental oriented, edge- and vertex-manifold triangle set over candidate triangles."""

    def __init__(self, n: int, tris: np.ndarray, votes: np.ndarray, score: np.ndarray,
                 hasher: Optional[_TriHash] = None):
        self.n = n
        self.A = tris[:, 0].tolist()
        self.B = tris[:, 1].tolist()
        self.C = tris[:, 2].tolist()
        s = np.sort(tris, axis=1)
        self.skey = ((s[:, 0].astype(object) * n + s[:, 1]) * n + s[:, 2]).tolist() if len(s) else []
        self.votes = votes.tolist()
        self.score = score.tolist()
        self.de: Dict[int, int] = {}
        self.fset = set()
        self.ncomp = [0] * n
        self.closed = bytearray(n)
        self.vfaces: List[Optional[set]] = [None] * n
        self.alive = bytearray(len(tris))
        self.tested = bytearray(len(tris))
        self.hasher = hasher
        if hasher is not None:
            hasher.alive = self.alive
        self.n_x_rejected = 0
        self.n_joined = 0

    def check(self, t: int, strict: bool):
        n, de = self.n, self.de
        a, b, c = self.A[t], self.B[t], self.C[t]
        if (a * n + b) in de or (b * n + c) in de or (c * n + a) in de:
            return _REJ_EDGE, None
        if self.skey[t] in self.fset:
            return _REJ_EDGE, None
        A, B, C, ncomp, closed = self.A, self.B, self.C, self.ncomp, self.closed
        upd = []
        for v, x, y in ((a, b, c), (b, c, a), (c, a, b)):
            if closed[v]:
                return _REJ_FAN, None
            xin = (x * n + v) in de
            yin = (v * n + y) in de
            if not xin and not yin:
                if strict and ncomp[v] > 0:
                    return _REJ_FAN, None
                upd.append((v, 1, False))
            elif xin and yin:
                u = y
                while True:
                    f = de.get(v * n + u)
                    if f is None:
                        break
                    u = A[f] + B[f] + C[f] - v - u
                if u == x:
                    if ncomp[v] != 1:
                        return _REJ_FAN, None
                    upd.append((v, 0, True))
                else:
                    upd.append((v, -1, False))
            else:
                upd.append((v, 0, False))
        if self.hasher is not None and self.hasher.intersects(t):
            self.n_x_rejected += 1
            return _REJ_X, None
        return _OK, upd

    def try_insert(self, t: int, strict: bool) -> bool:
        self.tested[t] = 1
        code, upd = self.check(t, strict)
        if code != _OK:
            return False
        n, de = self.n, self.de
        a, b, c = self.A[t], self.B[t], self.C[t]
        de[a * n + b] = t
        de[b * n + c] = t
        de[c * n + a] = t
        self.fset.add(self.skey[t])
        for v, d, cl in upd:
            self.ncomp[v] += d
            if cl:
                self.closed[v] = 1
            s = self.vfaces[v]
            if s is None:
                self.vfaces[v] = {t}
            else:
                s.add(t)
        self.alive[t] = 1
        if self.hasher is not None:
            self.hasher.add(t)
        return True

    def boundary_contact(self, t: int) -> int:
        """Number (0..3) of edges of t shared with an existing face on their other side."""
        n, de = self.n, self.de
        a, b, c = self.A[t], self.B[t], self.C[t]
        return int((b * n + a) in de) + int((c * n + b) in de) + int((a * n + c) in de)

    def closes_boundary(self, t: int) -> bool:
        """
        At least two edges of t are boundary edges of the current mesh, with t on the free
        side.
        """
        return self.boundary_contact(t) >= 2

    def _link(self, f: int, v: int) -> Tuple[int, int]:
        """Link edge x -> y of face f at its corner v (face (v, x, y) up to rotation)."""
        a, b, c = self.A[f], self.B[f], self.C[f]
        return (b, c) if a == v else ((c, a) if b == v else (a, b))

    def try_join(self, v: int, lookup: Dict[Tuple[int, int, int], int]) -> bool:
        """Try to join two open fans of v with a not-inserted candidate triangle."""
        fl = self.fans(v)
        if len(fl) < 2:
            return False
        ends = [(self._link(fan[0], v)[0], self._link(fan[-1], v)[1]) for fan in fl]
        cands = []
        for i, (_, end_i) in enumerate(ends):
            for j, (start_j, _) in enumerate(ends):
                if i == j:
                    continue
                key = tuple(int(x) for x in _canonical_rotation(np.array([[v, end_i, start_j]]))[0])
                t = lookup.get(key)
                if t is not None and not self.alive[t]:
                    cands.append(((self.votes[t], self.score[t], -t), t))
        for _, t in sorted(cands, reverse=True):
            if self.try_insert(t, strict=True):
                return True
        return False

    def fans(self, v: int) -> List[List[int]]:
        faces = self.vfaces[v]
        if not faces:
            return []
        n, de, A, B, C = self.n, self.de, self.A, self.B, self.C
        nxt = {}
        for f in faces:
            a, b, c = A[f], B[f], C[f]
            x, y = (b, c) if a == v else ((c, a) if b == v else (a, b))
            nxt[x] = (y, f)
        has_pred = {y for y, _ in nxt.values()}
        seen = set()
        out = []
        starts = [x for x in nxt if x not in has_pred]
        for s in starts + list(nxt.keys()):
            if s in seen or s not in nxt:
                continue
            fan = []
            u = s
            while u in nxt and u not in seen:
                seen.add(u)
                y, f = nxt[u]
                fan.append(f)
                u = y
            out.append(fan)
        return out

    def _recount(self, v: int):
        fl = self.fans(v)
        self.ncomp[v] = len(fl)
        closed = False
        if len(fl) == 1:
            n, de = self.n, self.de
            closed = True
            for g in fl[0]:
                a, b, c = self.A[g], self.B[g], self.C[g]
                x = b if a == v else (c if b == v else a)
                if (x * n + v) not in de:
                    closed = False
                    break
        self.closed[v] = 1 if closed else 0

    def remove(self, t: int) -> List[int]:
        n, de = self.n, self.de
        a, b, c = self.A[t], self.B[t], self.C[t]
        del de[a * n + b], de[b * n + c], de[c * n + a]
        self.fset.discard(self.skey[t])
        self.alive[t] = 0
        if self.hasher is not None:
            self.hasher.remove(t)
        for v in (a, b, c):
            self.vfaces[v].discard(t)
            self._recount(v)
        return [a, b, c]

    def repair(self, join_lookup: Optional[Dict[Tuple[int, int, int], int]] = None) -> int:
        """Keep only the largest fan of every vertex with several fans."""
        queue = [v for v in range(self.n) if self.ncomp[v] > 1]
        removed = 0
        while queue:
            v = queue.pop()
            if self.ncomp[v] <= 1:
                continue
            if join_lookup is not None:
                while self.ncomp[v] > 1 and self.try_join(v, join_lookup):
                    self.n_joined += 1
                if self.ncomp[v] <= 1:
                    continue
            fl = self.fans(v)
            if len(fl) <= 1:
                self.ncomp[v] = len(fl)
                continue

            def rank(fan):
                return (len(fan), sum(self.votes[f] for f in fan), sum(self.score[f] for f in fan),
                        -min(fan))
            best = max(range(len(fl)), key=lambda i: rank(fl[i]))
            for i, fan in enumerate(fl):
                if i == best:
                    continue
                for f in fan:
                    if self.alive[f]:
                        for u in self.remove(f):
                            if self.ncomp[u] > 1:
                                queue.append(u)
                        removed += 1
        return removed

    def faces(self) -> np.ndarray:
        idx = np.frombuffer(bytes(self.alive), dtype=np.uint8).nonzero()[0]
        if len(idx) == 0:
            return np.zeros((0, 3), np.int64), idx
        return np.stack([np.asarray(self.A)[idx], np.asarray(self.B)[idx], np.asarray(self.C)[idx]],
                        axis=1).astype(np.int64), idx


def boundary_loops(F) -> List[np.ndarray]:
    """Boundary loops of a face set."""
    F = np.asarray(F, dtype=np.int64).reshape(-1, 3)
    if len(F) == 0:
        return []
    n = int(F.max()) + 1
    he = _halfedges(F)
    key = he[:, 0] * n + he[:, 1]
    rkey = he[:, 1] * n + he[:, 0]
    bnd = he[~np.isin(key, rkey)]
    if len(bnd) == 0:
        return []
    bnd = np.unique(bnd[:, 0] * n + bnd[:, 1])
    out_of: Dict[int, List[int]] = {}
    for k in bnd.tolist():
        out_of.setdefault(k // n, []).append(k % n)
    for v in out_of:
        out_of[v].reverse()
    loops = []
    for k in bnd.tolist():
        a, b = k // n, k % n
        lst = out_of.get(a)
        if not lst or b not in lst:
            continue
        lst.remove(b)
        loop = [a]
        u = b
        ok = True
        while u != a:
            loop.append(u)
            nx = out_of.get(u)
            if not nx:
                ok = False
                break
            u = nx.pop()
        if ok:
            loops.append(np.asarray(loop, dtype=np.int64))
    return loops


def _min_area_triangulation(Q: np.ndarray, forbidden) -> Optional[List[Tuple[int, int, int]]]:
    """Minimum-area triangulation of polygon Q (k, 3) by dynamic programming (Liepa 2003)."""
    Q = np.asarray(Q, dtype=np.float64)
    k = len(Q)
    if k < 3:
        return None
    if callable(forbidden):
        forb = np.zeros((k, k), dtype=bool)
        for i in range(k):
            for j in range(i + 2, k):
                forb[i, j] = bool(forbidden(i, j))
    else:
        forb = np.asarray(forbidden, dtype=bool)
    D = Q[None, :, :] - Q[:, None, :]
    area = 0.5 * np.linalg.norm(np.cross(D[:, :, None, :], D[:, None, :, :]), axis=-1)
    W = np.full((k, k), np.inf)
    ar = np.arange(k - 1)
    W[ar, ar + 1] = 0.0
    S = np.full((k, k), -1, dtype=np.int64)
    for d in range(2, k):
        I = np.arange(0, k - d)
        J = I + d
        Mi = I[:, None] + 1 + np.arange(d - 1)[None, :]
        w = W[I[:, None], Mi] + W[Mi, J[:, None]] + area[I[:, None], Mi, J[:, None]]
        b = np.argmin(w, axis=1)
        best = w[np.arange(len(I)), b]
        bad = forb[I, J] & ~((I == 0) & (J == k - 1))
        best = np.where(bad, np.inf, best)
        W[I, J] = best
        S[I, J] = np.where(np.isfinite(best), Mi[np.arange(len(I)), b], -1)
    if not np.isfinite(W[0, k - 1]):
        return None
    tris = []
    stack = [(0, k - 1)]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        m = int(S[i, j])
        tris.append((i, m, j))
        stack.append((i, m))
        stack.append((m, j))
    return tris


def _loop_forbidden(lv: List[int], undirected: set, base: int) -> np.ndarray:
    """(k, k) bool: diagonal (i, j) of loop lv is an existing undirected edge."""
    k = len(lv)
    forb = np.zeros((k, k), dtype=bool)
    for i in range(k):
        a = lv[i]
        for j in range(i + 2, k):
            b = lv[j]
            if (min(a, b) * base + max(a, b)) in undirected:
                forb[i, j] = True
    return forb


def fill_holes(P, F, max_len: int = 8):
    """
    Fill every boundary loop with 3 <= length <= max_len by a minimum-area triangulation
    oriented consistently with the neighbouring faces.
    """
    P = np.asarray(P, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64).reshape(-1, 3)
    loops = boundary_loops(F)
    if not loops:
        return F.copy(), 0, 0
    n = max(int(F.max()) + 1, len(P))
    he = _halfedges(F)
    directed = set((he[:, 0] * n + he[:, 1]).tolist())
    undirected = set((np.minimum(he[:, 0], he[:, 1]) * n + np.maximum(he[:, 0], he[:, 1])).tolist())
    s = np.sort(F, axis=1)
    fsets = set(((s[:, 0] * n + s[:, 1]) * n + s[:, 2]).tolist()) if float(n) ** 3 < 2.0 ** 62 else \
        set(map(tuple, s.tolist()))

    def skey(x, y, z):
        s3 = sorted((x, y, z))
        return (s3[0] * n + s3[1]) * n + s3[2] if float(n) ** 3 < 2.0 ** 62 else tuple(s3)

    new = []
    n_filled = n_left = 0
    for loop in loops:
        k = len(loop)
        lv = loop.tolist()
        if k < 3 or k > max_len or len(set(lv)) != k:
            n_left += 1
            continue

        tri_idx = _min_area_triangulation(P[loop], _loop_forbidden(lv, undirected, n))
        if tri_idx is None:
            n_left += 1
            continue
        cand = [(lv[j], lv[m], lv[i]) for i, m, j in tri_idx]
        ok = True
        dset, kset = set(), set()
        for x, y, z in cand:
            for p, q in ((x, y), (y, z), (z, x)):
                e = p * n + q
                if e in directed or e in dset:
                    ok = False
                dset.add(e)
            kk = skey(x, y, z)
            if kk in fsets or kk in kset:
                ok = False
            kset.add(kk)
        if not ok:
            n_left += 1
            continue
        for x, y, z in cand:
            for p, q in ((x, y), (y, z), (z, x)):
                directed.add(p * n + q)
                undirected.add(min(p, q) * n + max(p, q))
        fsets.update(kset)
        new.extend(cand)
        n_filled += 1
    if new:
        F = np.concatenate([F, np.asarray(new, dtype=np.int64).reshape(-1, 3)])
    else:
        F = F.copy()
    return F, n_filled, n_left


def _chord_candidates(Q: np.ndarray, knn: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Candidate chords (i < j) of a loop: k nearest loop vertices plus near-antipodal ones."""
    from scipy.spatial import cKDTree

    k = len(Q)
    kk = min(knn + 1, k)
    _, nb = cKDTree(Q).query(Q, k=kk)
    nb = np.asarray(nb, dtype=np.int64).reshape(k, kk)
    I = np.repeat(np.arange(k), kk)
    J = nb.reshape(-1)
    half = k // 2
    I2 = np.repeat(np.arange(k), 3)
    J2 = (I2 + half + np.tile(np.array([-1, 0, 1]), k)) % k
    I, J = np.concatenate([I, I2]), np.concatenate([J, J2])
    keep = I < J
    a, b = I[keep], J[keep]
    return a, b, np.linalg.norm(Q[a] - Q[b], axis=1)


def _bridge_loops(P: np.ndarray, F: np.ndarray, max_gap: float, min_cos: float = 0.0):
    """
    Merge boundary loops of different components within `max_gap`, so the gap is filled as one
    hole.
    """
    from scipy.spatial import cKDTree

    F = np.asarray(F, dtype=np.int64).reshape(-1, 3)
    if len(F) == 0 or max_gap is None or max_gap <= 0:
        return F, 0
    lab = _face_components(F)
    if lab.max() == 0:
        return F, 0
    n = max(int(F.max()) + 1, len(P))
    comp_v = np.full(n, -1, dtype=np.int64)
    comp_v[F.reshape(-1)] = np.repeat(lab, 3)
    he = _halfedges(F)
    key = he[:, 0] * n + he[:, 1]
    rkey = he[:, 1] * n + he[:, 0]
    isb = ~np.isin(key, rkey)
    if not isb.any():
        return F, 0
    fid = np.tile(np.arange(len(F)), 3)
    nxt = dict(zip(he[isb, 0].tolist(), he[isb, 1].tolist()))
    face_of = dict(zip((he[isb, 0] * n + he[isb, 1]).tolist(), fid[isb].tolist()))
    undirected = set((np.minimum(he[:, 0], he[:, 1]) * n + np.maximum(he[:, 0], he[:, 1])).tolist())
    bv = np.array(sorted(nxt), dtype=np.int64)
    pairs = cKDTree(P[bv]).query_pairs(float(max_gap), output_type="ndarray")
    if len(pairs) == 0:
        return F, 0
    a_, b_ = bv[pairs[:, 0]], bv[pairs[:, 1]]
    keep = comp_v[a_] != comp_v[b_]
    a_, b_ = a_[keep], b_[keep]
    d = np.linalg.norm(P[a_] - P[b_], axis=1)
    order = np.lexsort((b_, a_, d))
    parent = list(range(int(lab.max()) + 1))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def unit_normal(x, y, z):
        nv = np.cross(P[y] - P[x], P[z] - P[x])
        ln = float(np.linalg.norm(nv))
        return nv / ln if ln > 0 else None

    def face_normal(f):
        return unit_normal(int(F[f, 0]), int(F[f, 1]), int(F[f, 2]))

    used = set()
    new = []
    for t in order.tolist():
        a, b = int(a_[t]), int(b_[t])
        ca, cb = find(int(comp_v[a])), find(int(comp_v[b]))
        if ca == cb:
            continue
        an, bn = nxt[a], nxt[b]
        if {a, b, an, bn} & used or len({a, b, an, bn}) < 4:
            continue
        if any((min(x, y) * n + max(x, y)) in undirected for x, y in ((a, b), (b, an), (a, bn))):
            continue
        n1, n2 = unit_normal(an, a, b), unit_normal(a, bn, b)
        if n1 is None or n2 is None or float(n1 @ n2) < min_cos:
            continue
        fa, fb = face_normal(face_of[a * n + an]), face_normal(face_of[b * n + bn])
        if fa is None or fb is None or float(n1 @ fa) < min_cos or float(n2 @ fb) < min_cos:
            continue
        new += [(an, a, b), (a, bn, b)]
        for x, y in ((a, b), (b, an), (a, bn)):
            undirected.add(min(x, y) * n + max(x, y))
        nxt[a], nxt[b] = bn, an
        used.update((a, b, an, bn))
        parent[ca] = cb
    if not new:
        return F, 0
    return np.concatenate([F, np.asarray(new, dtype=np.int64)]), len(new) // 2


def _boundary_frames(P: np.ndarray, F: np.ndarray, loops: List[np.ndarray]):
    """Per boundary vertex: unit vertex normal and the unit direction pointing into the hole."""
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    vn = np.zeros((max(int(F.max()) + 1, len(P)), 3))
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    nrm = vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-300)
    hole = np.zeros_like(nrm)
    for lp in loops:
        k = len(lp)
        prv, nxt = lp[np.arange(k) - 1], lp[(np.arange(k) + 1) % k]
        h = np.cross(P[nxt] - P[prv], nrm[lp])
        hole[lp] = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-300)
    return nrm, hole


def close_holes(P, F, dp_max: int = 40, split: bool = True, steiner: bool = True, knn: int = 16,
                bridge_gap: Optional[float] = None, chord_gate: bool = True, tangent_weight: float = 2.0):
    """
    Close every boundary loop of an edge- and vertex-manifold, consistently oriented mesh while
    keeping those properties.
    """
    t0 = time.perf_counter()
    P = np.array(P, dtype=np.float64).reshape(-1, 3)
    F = np.asarray(F, dtype=np.int64).reshape(-1, 3)
    info = {"n_loops": 0, "n_bridges": 0, "n_dp": 0, "n_split_chords": 0, "n_steiner": 0, "n_faces_added": 0,
            "max_loop_len": 0, "added_area": 0.0, "added_area_frac": 0.0, "watertight_before": False,
            "time_s": 0.0}
    if len(F) == 0:
        info["time_s"] = time.perf_counter() - t0
        return P, F.copy(), info
    if int(F.max()) >= len(P) or int(F.min()) < 0:
        raise ValueError("close_holes: face index out of range of P")
    rep = mesh_report(F, len(P))
    if rep["n_nonmanifold_edges"] or rep["n_nonmanifold_vertices"] or rep["n_duplicate_directed"] \
            or rep["n_degenerate"]:
        raise ValueError(f"close_holes needs an edge/vertex-manifold, oriented input: {rep}")
    info["watertight_before"] = bool(rep["watertight"])
    n_in = len(F)
    info["n_bridges"] = 0
    if bridge_gap is not None and bridge_gap > 0 and not rep["watertight"]:
        F, info["n_bridges"] = _bridge_loops(P, F, float(bridge_gap))
        if info["n_bridges"]:
            rep = mesh_report(F, len(P))
            if rep["n_nonmanifold_edges"] or rep["n_nonmanifold_vertices"] or rep["n_duplicate_directed"]:
                raise RuntimeError(f"close_holes: bridging produced an invalid mesh: {rep}")
    loops = boundary_loops(F)
    if not loops:
        info["time_s"] = time.perf_counter() - t0
        return P, F.copy(), info
    loops.sort(key=lambda lp: (len(lp), int(lp.min())))
    info["n_loops"] = len(loops)
    info["max_loop_len"] = int(max(len(lp) for lp in loops))
    n0 = len(P)
    base = n0 + rep["n_boundary_edges"] + 1
    he = _halfedges(F)
    directed = set((he[:, 0] * base + he[:, 1]).tolist())
    undirected = set((np.minimum(he[:, 0], he[:, 1]) * base + np.maximum(he[:, 0], he[:, 1])).tolist())
    fsets = set(map(tuple, np.sort(F, axis=1).tolist()))
    if chord_gate:
        nrm_v, hole_v = _boundary_frames(P, F, loops)
    newP: List[np.ndarray] = []
    new: List[Tuple[int, int, int]] = []

    def loop_pos(lv):
        return P[np.asarray(lv, dtype=np.int64)]

    def commit(cand) -> bool:
        """Add the faces if they create no duplicate directed edge / face."""
        dset, kset = set(), set()
        for x, y, z in cand:
            for p, q in ((x, y), (y, z), (z, x)):
                e = p * base + q
                if e in directed or e in dset:
                    return False
                dset.add(e)
            kk = tuple(sorted((x, y, z)))
            if kk in fsets or kk in kset:
                return False
            kset.add(kk)
        for x, y, z in cand:
            for p, q in ((x, y), (y, z), (z, x)):
                directed.add(p * base + q)
                undirected.add(min(p, q) * base + max(p, q))
        fsets.update(kset)
        new.extend(cand)
        return True

    def try_dp(lv) -> bool:
        tri = _min_area_triangulation(loop_pos(lv), _loop_forbidden(lv, undirected, base))
        if tri is None:
            return False
        return commit([(lv[j], lv[m], lv[i]) for i, m, j in tri])

    def try_split(lv):
        k = len(lv)
        Q = loop_pos(lv)
        for kn in (knn, 64):
            a, b, dist = _chord_candidates(Q, min(kn, k - 1))
            ld = b - a
            ld = np.minimum(ld, k - ld)
            ok = ld >= 2
            a, b, dist, ld = a[ok], b[ok], dist[ok], ld[ok]
            cost = dist / ld
            passes = [np.ones(len(a), bool)]
            if chord_gate and len(a):
                lva = np.asarray(lv, dtype=np.int64)
                Nv, Hv = nrm_v[lva], hole_v[lva]
                d = (Q[b] - Q[a]) / np.maximum(dist, 1e-300)[:, None]
                gate = (np.einsum("ij,ij->i", d, Hv[a]) > 0) & (np.einsum("ij,ij->i", d, Hv[b]) < 0)
                tw = np.abs(np.einsum("ij,ij->i", d, Nv[a])) + np.abs(np.einsum("ij,ij->i", d, Nv[b]))
                cost = cost * (1.0 + tangent_weight * tw)
                passes = [gate, ~gate]
            for sel in passes:
                idx = np.nonzero(sel)[0]
                for t in idx[np.lexsort((b[idx], a[idx], cost[idx]))].tolist():
                    i, j = int(a[t]), int(b[t])
                    x, y = lv[i], lv[j]
                    key = min(x, y) * base + max(x, y)
                    if key in undirected:
                        continue
                    undirected.add(key)
                    return lv[i:j + 1], lv[j:] + lv[:i + 1]
            if kn >= k - 1:
                break
        return None

    def do_steiner(lv):
        c = n0 + len(newP)
        newP.append(loop_pos(lv).mean(axis=0))
        k = len(lv)
        cand = [(lv[(t + 1) % k], lv[t], c) for t in range(k)]
        if not commit(cand):
            raise RuntimeError("close_holes: Steiner fan rejected (input precondition violated?)")

    stack = [lp.tolist() for lp in reversed(loops)]
    while stack:
        lv = stack.pop()
        k = len(lv)
        if k < 3 or len(set(lv)) != k:
            raise RuntimeError(f"close_holes: loop of length {k} is not simple")
        if k <= dp_max and try_dp(lv):
            info["n_dp"] += 1
            continue
        if split and k > 3 and (k > dp_max or k > 12):
            halves = try_split(lv)
            if halves is not None:
                info["n_split_chords"] += 1
                stack.extend(sorted(halves, key=len, reverse=True))
                continue
        if not steiner:
            raise RuntimeError(f"close_holes: loop of length {k} cannot be closed without Steiner vertices")
        do_steiner(lv)
        info["n_steiner"] += 1

    P2 = np.vstack([P] + [np.asarray(newP).reshape(-1, 3)]) if newP else P
    F2 = np.concatenate([F, np.asarray(new, dtype=np.int64).reshape(-1, 3)])
    Fn = F2[n_in:]
    rep2 = mesh_report(F2, len(P2))
    if not rep2["watertight"] or rep2["n_nonmanifold_edges"] or rep2["n_nonmanifold_vertices"] \
            or rep2["n_duplicate_directed"]:
        raise RuntimeError(f"close_holes produced an invalid mesh: {rep2}")
    added = float(_tri_areas(P2, Fn).sum())
    total = float(_tri_areas(P2, F2).sum())
    info.update({"n_faces_added": int(len(Fn)), "added_area": added,
                 "added_area_frac": added / total if total > 0 else 0.0,
                 "time_s": float(time.perf_counter() - t0)})
    return P2, F2, info


def _face_components(F: np.ndarray) -> np.ndarray:
    m = len(F)
    if m == 0:
        return np.zeros(0, np.int64)
    n = int(F.max()) + 1
    he = _halfedges(F)
    fid = np.tile(np.arange(m), 3)
    ukey = np.minimum(he[:, 0], he[:, 1]) * n + np.maximum(he[:, 0], he[:, 1])
    o = np.argsort(ukey, kind="stable")
    uk, fo = ukey[o], fid[o]
    same = uk[1:] == uk[:-1]
    g = coo_matrix((np.ones(int(same.sum())), (fo[:-1][same], fo[1:][same])), shape=(m, m))
    _, lab = connected_components(g, directed=False)
    return lab


def drop_small_components(P, F, frac: float) -> Tuple[np.ndarray, int]:
    """Drop the edge-connected components with less than `frac` of the total area."""
    return _drop_small_components(np.asarray(P, dtype=np.float64), np.asarray(F, dtype=np.int64).reshape(-1, 3),
                                  float(frac))


def _drop_small_components(P: np.ndarray, F: np.ndarray, frac: float) -> Tuple[np.ndarray, int]:
    if len(F) == 0 or frac <= 0:
        return F, 0
    lab = _face_components(F)
    area = np.bincount(lab, weights=_tri_areas(P, F))
    total = area.sum()
    small = area < frac * total
    if not small.any():
        return F, 0
    return F[~small[lab]], int(small.sum())


def _one_vote_gate(P: np.ndarray, normals: Optional[np.ndarray], tris: np.ndarray, max_edge: float,
                   min_cos: float) -> np.ndarray:
    """Geometric admissibility (T,) of candidate triangles for the relaxed 1-vote rounds."""
    if len(tris) == 0:
        return np.zeros(0, bool)
    a, b, c = P[tris[:, 0]], P[tris[:, 1]], P[tris[:, 2]]
    el = np.stack([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1),
                   np.linalg.norm(a - c, axis=1)], 1)
    ok = (el <= max_edge).all(axis=1)
    fn = np.cross(b - a, c - a)
    fl = np.linalg.norm(fn, axis=1)
    ok &= fl > 1e-12 * max(max_edge, 1e-30) ** 2
    if normals is not None:
        N = np.asarray(normals, dtype=np.float64)
        N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-300)
        fu = fn / np.maximum(fl, 1e-300)[:, None]
        for k in range(3):
            ok &= np.einsum("ij,ij->i", fu, N[tris[:, k]]) >= min_cos
    return ok


def assemble(n_vertices, ring_ptr, ring_idx, ring_score, P=None, fill_holes_max=8,
             min_component_frac=0.005, check_intersections=False, max_rounds=10,
             one_vote_min_contact=2, normals=None, gate_max_edge=None, gate_min_cos=0.5,
             join_fans=False, ring_closed=None, close="none", close_kwargs=None):
    """Greedy assembly."""
    t0 = time.perf_counter()
    if close not in ("none", "full"):
        raise ValueError(f"close must be 'none' or 'full', got {close!r}")
    if close == "full" and P is None:
        raise ValueError("close='full' needs P")
    n = int(n_vertices)
    tris, votes, score = ring_triangles(ring_ptr, ring_idx, ring_score, closed=ring_closed)
    ok = (tris < n).all(axis=1) if len(tris) else np.zeros(0, bool)
    tris, votes, score = tris[ok], votes[ok], score[ok]
    if P is not None:
        P = np.asarray(P, dtype=np.float64)
    hasher = _TriHash(P, tris) if (check_intersections and P is not None) else None
    bld = _Builder(n, tris, votes, score, hasher)

    def order(mask):
        ids = np.nonzero(mask)[0]
        return ids[np.argsort(-score[ids], kind="stable")].tolist()

    o3, o2, o1 = order(votes >= 3), order(votes == 2), order(votes == 1)
    o32 = o3 + o2

    for t in o32:
        bld.try_insert(t, strict=False)
    lookup = {tuple(r): i for i, r in enumerate(tris.tolist())} if join_fans else None
    n_repair = bld.repair(lookup)

    alive = bld.alive

    def rounds(gate=None, min_contact=2):
        inserted = 0
        for _ in range(max_rounds):
            changed = 0
            for t in o32:
                if not alive[t] and bld.try_insert(t, strict=True):
                    changed += 1
            for t in o1:
                if alive[t]:
                    continue
                c = bld.boundary_contact(t)
                if c >= 2 or (gate is not None and c >= min_contact and gate[t]):
                    if bld.try_insert(t, strict=True):
                        changed += 1
            inserted += changed
            if not changed:
                break
        return inserted

    rounds()
    n_relaxed = 0
    if one_vote_min_contact < 2 and P is not None and len(tris):
        F_ins, _ = bld.faces()
        if gate_max_edge is None:
            if len(F_ins):
                el = np.linalg.norm(P[F_ins] - P[np.roll(F_ins, -1, axis=1)], axis=2)
                gate_max_edge = 2.5 * float(np.median(el))
            else:
                gate_max_edge = 0.0
        gate = _one_vote_gate(P, normals, tris, float(gate_max_edge), float(gate_min_cos))
        n_relaxed = rounds(gate, max(int(one_vote_min_contact), 1))

    F0, fidx = bld.faces()
    tested = np.frombuffer(bytes(bld.tested), dtype=np.uint8).astype(bool)
    rep0 = mesh_report(F0, n)
    stats = {
        "n_proposed": int(len(tris)),
        "n_votes_3": int(len(o3)),
        "n_votes_2": int(len(o2)),
        "n_votes_1": int(len(o1)),
        "n_inserted": int(len(F0)),
        "n_rejected": int((tested & ~np.frombuffer(bytes(alive), dtype=np.uint8).astype(bool)).sum()),
        "n_removed_fan_repair": int(n_repair),
        "n_rejected_intersection": int(bld.n_x_rejected),
        "n_boundary_edges_before_fill": rep0["n_boundary_edges"],
        # "watertight_before_repair" is a historical name kept as an alias.
        "watertight_after_insertion": bool(rep0["watertight"]),
        "watertight_before_repair": bool(rep0["watertight"]),
        "n_fans_joined": int(bld.n_joined),
        "n_inserted_relaxed_one_vote": int(n_relaxed),
    }
    if check_intersections and P is None:
        stats["note"] = "check_intersections ignored: P is None"

    F = F0
    n_filled, n_left = 0, len(boundary_loops(F))
    if P is not None and fill_holes_max and fill_holes_max >= 3:
        F, n_filled, n_left = fill_holes(P, F, fill_holes_max)
    n_comp_removed = 0
    if P is not None and min_component_frac and min_component_frac > 0:
        F, n_comp_removed = _drop_small_components(P, F, float(min_component_frac))
        if n_comp_removed:
            n_left = len(boundary_loops(F))
    rep = mesh_report(F, n)
    stats.update({
        "n_filled_holes": int(n_filled),
        "n_open_loops_left": int(n_left),
        "n_boundary_edges_after": rep["n_boundary_edges"],
        "n_nonmanifold_edges": rep["n_nonmanifold_edges"],
        "n_nonmanifold_vertices": rep["n_nonmanifold_vertices"],
        "n_duplicate_directed_edges": rep["n_duplicate_directed"],
        "n_components_removed": int(n_comp_removed),
        "n_faces": int(len(F)),
        "n_vertices": int(len(np.unique(F))) if len(F) else 0,
        "watertight": bool(rep["watertight"]),
        "time_s": float(time.perf_counter() - t0),
    })
    if rep["n_nonmanifold_edges"] or rep["n_nonmanifold_vertices"] or rep["n_duplicate_directed"]:
        raise RuntimeError(f"assemble produced an invalid mesh: {rep}")
    if close == "full":
        P2, F2, info = close_holes(P, F, **(close_kwargs or {}))
        stats["watertight_raw"] = stats["watertight"]
        stats["closure"] = info
        stats["watertight"] = bool(len(F2) > 0 and mesh_report(F2, len(P2))["watertight"])
        stats["n_faces"] = int(len(F2))
        stats["n_vertices"] = int(len(np.unique(F2))) if len(F2) else 0
        stats["n_boundary_edges_after"] = 0 if len(F2) else stats["n_boundary_edges_after"]
        stats["n_open_loops_left"] = 0 if len(F2) else stats["n_open_loops_left"]
        stats["time_s"] = float(time.perf_counter() - t0)
        return F2, stats, P2
    return F, stats
