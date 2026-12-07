"""
Ground-truth targets for the learned method: feature-preserving remesh, vertex flags,
one-rings, active voxels and slot assignment.
"""

import json
import os
import time
from typing import Dict, Optional, Tuple

import numpy as np

H_REL_MAX = 0.1
NORMAL_CONS_MIN = 0.99
RHO_OVER_E = 2.5
M_CANDIDATES = 24
MAX_RING_LEN = 12


def _face_normals(V: np.ndarray, F: np.ndarray, unit: bool = True) -> np.ndarray:
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    if unit:
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        n = np.divide(n, ln, out=np.zeros_like(n), where=ln > 0)
    return n


def _signed_volume(V: np.ndarray, F: np.ndarray) -> float:
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def _compact(V: np.ndarray, F: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Drop degenerate (repeated-index) faces and unreferenced vertices."""
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]
    used = np.zeros(len(V), dtype=bool)
    used[F.ravel()] = True
    remap = np.cumsum(used) - 1
    return V[used], remap[F]


def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """
    Area-weighted unit vertex normals (outward for outward faces); zero for unreferenced
    vertices.
    """
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    fn = _face_normals(V, F, unit=False)
    fv = F.ravel()
    fn3 = np.repeat(fn, 3, axis=0)
    n = np.stack([np.bincount(fv, fn3[:, c], minlength=len(V)) for c in range(3)], axis=1)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return np.divide(n, ln, out=np.zeros_like(n), where=ln > 0)


def remesh_feature_preserving(V, F, target_len: float, feature_deg: float = 30.0, iterations: int = 10,
                              max_surf_dist: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Isotropic remeshing that keeps feature edges (PyMeshLab)."""
    import pymeshlab

    if max_surf_dist is None:
        max_surf_dist = 0.05 * target_len
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(np.asarray(V, dtype=np.float64), np.asarray(F, dtype=np.int32)))
    ms.meshing_isotropic_explicit_remeshing(
        iterations=iterations, targetlen=pymeshlab.PureValue(target_len), featuredeg=feature_deg,
        checksurfdist=True, maxsurfdist=pymeshlab.PureValue(max_surf_dist))
    m = ms.current_mesh()
    V2, F2 = _compact(np.asarray(m.vertex_matrix(), dtype=np.float64),
                      np.asarray(m.face_matrix(), dtype=np.int64))
    if _signed_volume(V2, F2) < 0:
        F2 = F2[:, ::-1].copy()
    return V2, F2


def _edges(F: np.ndarray):
    """
    Undirected edges of F: (E, 2) sorted endpoints, per-edge face count, and the first two
    incident faces of each edge (-1 when missing).
    """
    nf = len(F)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    fid = np.tile(np.arange(nf), 3)
    e = np.sort(e, axis=1)
    key = e[:, 0] * (int(F.max()) + 1 if nf else 1) + e[:, 1]
    order = np.argsort(key, kind="stable")
    key, e, fid = key[order], e[order], fid[order]
    start = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    count = np.diff(np.r_[start, len(key)])
    f0 = fid[start]
    f1 = np.where(count >= 2, fid[np.minimum(start + 1, len(fid) - 1)], -1)
    return e[start], count, f0, f1


def feature_flags(V, F, feature_deg: float = 30.0, corner_deg: float = 150.0) -> np.ndarray:
    """Smooth / crease / corner flags from feature edges (dihedral angle > feature_deg)."""
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    E, count, f0, f1 = _edges(F)
    fn = _face_normals(V, F)
    two = count == 2
    cosd = np.ones(len(E))
    cosd[two] = np.einsum("ij,ij->i", fn[f0[two]], fn[f1[two]])
    degenerate = two & ((np.abs(fn[f0]).sum(1) == 0) | (np.abs(fn[np.maximum(f1, 0)]).sum(1) == 0))
    feat = (~two) | (cosd < np.cos(np.deg2rad(feature_deg)))
    feat &= ~degenerate
    fe = E[feat]

    n_feat = np.bincount(fe.ravel(), minlength=len(V))
    flags = np.zeros(len(V), dtype=np.int8)
    flags[n_feat >= 1] = 1
    flags[n_feat >= 3] = 2
    ends = np.concatenate([fe, fe[:, ::-1]])
    ends = ends[n_feat[ends[:, 0]] == 2]
    ends = ends[np.argsort(ends[:, 0], kind="stable")]
    v, a, b = ends[0::2, 0], ends[0::2, 1], ends[1::2, 1]
    da, db = V[a] - V[v], V[b] - V[v]
    cosang = np.einsum("ij,ij->i", da, db) / np.maximum(
        np.linalg.norm(da, axis=1) * np.linalg.norm(db, axis=1), 1e-300)
    flags[v[cosang > np.cos(np.deg2rad(corner_deg))]] = 2
    return flags


def _corners(F: np.ndarray):
    """Corner records (vertex, from, to) of every face, so that (v, from, to) is a face."""
    F = np.asarray(F, dtype=np.int64)
    v = F.T.ravel()
    frm = F[:, [1, 2, 0]].T.ravel()
    to = F[:, [2, 0, 1]].T.ravel()
    return v, frm, to


def one_rings(F, n_vertices: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    CSR one-rings: ring of v = ring_idx[ring_ptr[v]:ring_ptr[v+1]], with every (v, r_i, r_{i+1
    mod m}) a face of F.
    """
    v, frm, to = _corners(F)
    n = int(n_vertices)
    nc = len(v)
    if nc == 0:
        return np.zeros(n + 1, dtype=np.int64), np.zeros(0, dtype=np.int32)
    key = v * n + frm
    order = np.argsort(key, kind="stable")
    v, frm, to, key = v[order], frm[order], to[order], key[order]
    valence = np.bincount(v, minlength=n)
    gstart = np.r_[0, np.cumsum(valence)[:-1]]

    bad = np.zeros(n, dtype=bool)
    bad[v[(v == frm) | (v == to)]] = True
    bad[v[1:][key[1:] == key[:-1]]] = True
    tkey = np.sort(v * n + to)
    bad[(tkey // n)[1:][tkey[1:] == tkey[:-1]]] = True
    succ = np.searchsorted(key, v * n + to)
    succ = np.minimum(succ, nc - 1)
    found = key[succ] == v * n + to
    bad[v[~found]] = True
    succ[~found] = np.arange(nc)[~found]

    verts = np.flatnonzero((valence > 0) & ~bad)
    verts = verts[np.argsort(-valence[verts], kind="stable")]
    m = valence[verts]
    start = gstart[verts]
    cur = start.copy()
    ring = np.empty(nc, dtype=np.int64)
    early = np.zeros(len(verts), dtype=bool)
    n_active = len(verts)
    for t in range(int(m.max()) if len(m) else 0):
        while n_active > 0 and m[n_active - 1] <= t:
            n_active -= 1
        s = slice(0, n_active)
        ring[start[s] + t] = frm[cur[s]]
        cur[s] = succ[cur[s]]
        early[s] |= (cur[s] == start[s]) & (t + 1 < m[s])
    ok = np.zeros(n, dtype=bool)
    ok[verts[~early & (cur == start)]] = True

    lens = np.where(ok, valence, 0)
    ring_ptr = np.r_[0, np.cumsum(lens)].astype(np.int64)
    keep = np.repeat(ok, valence)
    return ring_ptr, ring[keep].astype(np.int32)


def _collapse_engine(V, F, candidates, target: int, prefer=None, rng=None, min_cos: Optional[float] = 0.2):
    """Shared half-edge-collapse loop."""
    n = len(V)
    faces = [list(f) for f in np.asarray(F, dtype=np.int64).tolist()]
    vf = [set() for _ in range(n)]
    for i, f in enumerate(faces):
        for x in f:
            vf[x].add(i)
    into = np.full(n, -1, dtype=np.int64)
    alive_v = int((np.bincount(np.asarray(F).reshape(-1), minlength=n) > 0).sum())

    def nbrs(v):
        out = set()
        for i in vf[v]:
            out.update(faces[i])
        out.discard(v)
        return out

    def fnorm(a, b, c):
        return np.cross(V[b] - V[a], V[c] - V[a])

    done = 0
    for u in candidates:
        if done >= target:
            break
        u = int(u)
        if into[u] >= 0 or not vf[u] or alive_v <= 4:
            continue
        Nu = nbrs(u)
        cand = sorted(Nu, key=lambda w: (0 if prefer is None or prefer[w] else 1,
                                         float(np.sum((V[w] - V[u]) ** 2)),
                                         rng.random() if rng is not None else w))
        for w in cand:
            shared = [i for i in vf[u] if w in faces[i]]
            if len(shared) != 2:
                continue
            opp = set()
            for i in shared:
                opp.update(x for x in faces[i] if x not in (u, w))
            Nw = nbrs(w)
            if len(opp) != 2 or (Nu & Nw) != opp:
                continue
            if any(len(nbrs(x)) <= 3 for x in opp) or len(Nu) + len(Nw) - 4 < 3:
                continue
            ok = True
            if min_cos is not None:
                for i in vf[u]:
                    if i in shared:
                        continue
                    f = faces[i]
                    g = [w if x == u else x for x in f]
                    n0, n1 = fnorm(*f), fnorm(*g)
                    l0, l1 = np.linalg.norm(n0), np.linalg.norm(n1)
                    if l1 <= 1e-14 * max(l0, 1e-300) or l0 == 0 or float(n0 @ n1) < min_cos * l0 * l1:
                        ok = False
                        break
            if not ok:
                continue
            for i in shared:
                for x in faces[i]:
                    vf[x].discard(i)
                faces[i] = None
            for i in list(vf[u]):
                faces[i] = [w if x == u else x for x in faces[i]]
                vf[w].add(i)
            vf[u] = set()
            into[u] = w
            alive_v -= 1
            done += 1
            break
    return faces, into


def _finish_collapse(V, faces, into):
    n = len(V)
    root = np.arange(n)
    for u in range(n):
        r = u
        while into[r] >= 0:
            r = int(into[r])
        root[u] = r
    survived = into < 0
    new_id = np.full(n, -1, dtype=np.int64)
    new_id[survived] = np.arange(int(survived.sum()))
    keep_map = new_id[root]
    F2 = np.asarray([f for f in faces if f is not None], dtype=np.int64).reshape(-1, 3)
    F2 = new_id[F2] if len(F2) else F2
    return np.asarray(V)[survived], F2, keep_map, survived


def collapse_vertices(V, F, frac: float, seed, min_cos: float = 0.2):
    """
    Simulated missing vertices: random admissible half-edge collapses of about frac * n
    vertices.
    """
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    V = np.asarray(V, dtype=np.float64)
    n = len(V)
    faces, into = _collapse_engine(V, F, rng.permutation(n), int(round(frac * n)), rng=rng, min_cos=min_cos)
    V2, F2, keep_map, _ = _finish_collapse(V, faces, into)
    return V2, F2, keep_map


def collapse_into(V, F, remove, prefer=None, seed=0, min_cos: Optional[float] = 0.0):
    """
    Collapse the vertices with remove[u] True into admissible neighbours (used by
    rings.carry_rings).
    """
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    V = np.asarray(V, dtype=np.float64)
    rem = np.flatnonzero(np.asarray(remove, bool))
    rem = rem[rng.permutation(len(rem))]
    faces, into = _collapse_engine(V, F, rem, len(rem), prefer=None if prefer is None else np.asarray(prefer, bool),
                                   rng=rng, min_cos=min_cos)
    return _finish_collapse(V, faces, into)


def _canonical_tris(T: np.ndarray) -> np.ndarray:
    """Rotate each oriented triangle so its smallest id comes first (orientation kept)."""
    r = np.argmin(T, axis=1)
    idx = (r[:, None] + np.arange(3)[None, :]) % 3
    return np.take_along_axis(T, idx, axis=1)


def rings_to_faces(ring_ptr, ring_idx) -> np.ndarray:
    """
    All faces (v, r_i, r_{i+1}) implied by the rings, deduplicated up to cyclic rotation, (T, 3)
    int64.
    """
    ring_ptr = np.asarray(ring_ptr, dtype=np.int64)
    ring_idx = np.asarray(ring_idx, dtype=np.int64)
    lens = np.diff(ring_ptr)
    if lens.sum() == 0:
        return np.zeros((0, 3), dtype=np.int64)
    centre = np.repeat(np.arange(len(lens)), lens)
    pos = np.arange(len(ring_idx))
    nxt = pos + 1
    last = ring_ptr[1:][lens > 0] - 1
    nxt[last] = ring_ptr[:-1][lens > 0]
    T = np.stack([centre, ring_idx, ring_idx[nxt]], axis=1)
    return np.unique(_canonical_tris(T), axis=0)


def _edge_vertex_checks(F: np.ndarray, n_vertices: int) -> Dict[str, bool]:
    """Watertight, winding-consistent and manifold checks of a face array."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    _, count, _, _ = _edges(F)
    d = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]).astype(np.int64)
    dkey = np.sort(d[:, 0] * n_vertices + d[:, 1])
    winding = not bool(np.any(dkey[1:] == dkey[:-1]))

    v, frm, to = _corners(F)
    nc = len(v)
    cid = np.arange(nc)
    hk = np.concatenate([v * n_vertices + frm, v * n_vertices + to])
    hc = np.concatenate([cid, cid])
    o = np.argsort(hk, kind="stable")
    hk, hc = hk[o], hc[o]
    same = hk[1:] == hk[:-1]
    g = coo_matrix((np.ones(int(same.sum())), (hc[:-1][same], hc[1:][same])), shape=(nc, nc))
    _, lab = connected_components(g, directed=False)
    fans = np.unique(v * nc + lab)
    vertex_manifold = len(fans) == len(np.unique(v))
    return {"watertight": bool(np.all(count == 2)),
            "winding_consistent": winding,
            "manifold": bool(np.all(count <= 2)) and vertex_manifold}


def validate_remesh(V0, F0, V, F, h: float, n_samples: int = 20000, seed: int = 0) -> dict:
    """Compare the remesh (V, F) with the original (V0, F0)."""
    import igl
    import trimesh

    V0 = np.asarray(V0, dtype=np.float64)
    F0 = np.asarray(F0, dtype=np.int64)
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    rec = {"ok": False, "watertight": False, "winding_consistent": False, "manifold": False,
           "hausdorff": float("inf"), "hausdorff_rel": float("inf"), "normal_consistency": 0.0,
           "normal_consistency_signed": 0.0, "volume_ratio": 0.0, "reason": ""}
    if len(F) == 0:
        rec["reason"] = "empty remesh"
        return rec
    rec.update(_edge_vertex_checks(F, len(V)))

    rng = np.random.default_rng(seed)

    def sample(Vs, Fs):
        m = trimesh.Trimesh(Vs, Fs, process=False)
        pts, fidx = trimesh.sample.sample_surface(m, n_samples, seed=int(rng.integers(2 ** 31)))
        return np.ascontiguousarray(pts, dtype=np.float64), _face_normals(Vs, Fs)[fidx]

    def to_surface(P, Vs, Fs):
        sqr, fidx, _ = igl.point_mesh_squared_distance(P, Vs, np.ascontiguousarray(Fs))
        return np.sqrt(np.maximum(sqr, 0.0)), _face_normals(Vs, Fs)[np.asarray(fidx, dtype=np.int64)]

    p0, n0 = sample(V0, F0)
    p1, n1 = sample(V, F)
    d01, m01 = to_surface(p0, V, F)
    d10, m10 = to_surface(p1, V0, F0)
    dot01 = np.einsum("ij,ij->i", n0, m01)
    dot10 = np.einsum("ij,ij->i", n1, m10)
    hd = float(max(d01.max(), d10.max()))
    rec["hausdorff"] = hd
    rec["hausdorff_rel"] = hd / h
    rec["normal_consistency"] = float(0.5 * (np.abs(dot01).mean() + np.abs(dot10).mean()))
    rec["normal_consistency_signed"] = float(0.5 * (dot01.mean() + dot10.mean()))
    rec["volume_ratio"] = _signed_volume(V, F) / _signed_volume(V0, F0)

    reasons = []
    if not rec["watertight"]:
        reasons.append("not watertight")
    if not rec["manifold"]:
        reasons.append("not manifold")
    if not rec["winding_consistent"]:
        reasons.append("inconsistent winding")
    if not rec["hausdorff_rel"] < H_REL_MAX:
        reasons.append(f"hausdorff {rec['hausdorff_rel']:.3f}h")
    if not rec["normal_consistency"] > NORMAL_CONS_MIN:
        reasons.append(f"normal consistency {rec['normal_consistency']:.4f}")
    rec["reason"] = "; ".join(reasons)
    rec["ok"] = not reasons
    return rec


def active_voxels(occ, eps: float = 0.05, binary: bool = False, dilate: int = 1) -> np.ndarray:
    """Surface band of the *input* grid."""
    from scipy.ndimage import binary_dilation, generate_binary_structure

    occ = np.asarray(occ)
    inside = occ > 0.5
    binary = binary or bool(np.all((occ == 0) | (occ == 1)))
    act = np.zeros(occ.shape, dtype=bool) if binary else (occ > eps) & (occ < 1 - eps)
    for ax in range(3):
        n = occ.shape[ax]
        a = [slice(None)] * 3
        b = [slice(None)] * 3
        a[ax], b[ax] = slice(0, n - 1), slice(1, n)
        flip = inside[tuple(a)] != inside[tuple(b)]
        act[tuple(a)] |= flip
        act[tuple(b)] |= flip
    if dilate > 0:
        act = binary_dilation(act, structure=generate_binary_structure(3, 1), iterations=dilate)
    return act


def voxel_of(P, res: int) -> np.ndarray:
    """(N, 3) int64 voxel indices of points in [-1, 1]^3."""
    h = 2.0 / res
    return np.clip(np.floor((np.asarray(P, dtype=np.float64) + 1.0) / h), 0, res - 1).astype(np.int64)


def voxel_centre(ijk, res: int) -> np.ndarray:
    h = 2.0 / res
    return -1.0 + (np.asarray(ijk, dtype=np.float64) + 0.5) * h


def slot_targets(V, active, res: int, k: int) -> dict:
    """Assign each vertex to voxel_of(V)."""
    V = np.asarray(V, dtype=np.float64)
    active = np.asarray(active, dtype=bool)
    active_idx = np.argwhere(active)
    row_of = np.full(res ** 3, -1, dtype=np.int64)
    lin_act = np.ravel_multi_index(active_idx.T, (res,) * 3)
    row_of[lin_act] = np.arange(len(active_idx))

    vox = voxel_of(V, res)
    row = row_of[np.ravel_multi_index(vox.T, (res,) * 3)]
    covered = row >= 0
    vid = np.flatnonzero(covered)
    r = row[vid]
    dist = np.linalg.norm(V[vid] - voxel_centre(vox[vid], res), axis=1)
    o = np.lexsort((dist, r))
    vid, r = vid[o], r[o]
    first = np.r_[True, r[1:] != r[:-1]]
    gstart = np.maximum.accumulate(np.where(first, np.arange(len(r)), 0))
    rank = np.arange(len(r)) - gstart
    keep = rank < k
    slot_vid = np.full((len(active_idx), k), -1, dtype=np.int32)
    slot_vid[r[keep], rank[keep]] = vid[keep]
    return {"active_idx": active_idx.astype(np.int16),
            "slot_vid": slot_vid,
            "n_overflow": int((~keep).sum()),
            "n_uncovered": int((~covered).sum())}


def ring_coverage_stats(V, ring_ptr, ring_idx, e: float, M: int = M_CANDIDATES,
                        rho_over_e: float = RHO_OVER_E, L: int = MAX_RING_LEN) -> dict:
    """Ring neighbours that are among the M nearest other vertices and within rho."""
    from scipy.spatial import cKDTree

    V = np.asarray(V, dtype=np.float64)
    n = len(V)
    lens = np.diff(ring_ptr)
    centre = np.repeat(np.arange(n), lens).astype(np.int64)
    nbr = np.asarray(ring_idx, dtype=np.int64)
    kq = min(M + 1, n)
    dist, idx = cKDTree(V).query(V, k=kq)
    dist, idx = dist.reshape(n, kq), idx.reshape(n, kq)
    o = np.argsort(idx == np.arange(n)[:, None], axis=1, kind="stable")
    ncol = min(M, kq - 1)
    idx = np.take_along_axis(idx, o, axis=1)[:, :ncol]
    dist = np.take_along_axis(dist, o, axis=1)[:, :ncol]
    rho = rho_over_e * e

    def member(mask):
        keys = np.sort((np.arange(n)[:, None] * n + idx)[mask])
        q = centre * n + nbr
        pos = np.minimum(np.searchsorted(keys, q), max(len(keys) - 1, 0))
        return keys[pos] == q if len(keys) else np.zeros(len(q), dtype=bool)

    in_m = member(np.ones_like(idx, dtype=bool))
    cov = member(dist <= rho)
    in_rho = np.linalg.norm(V[nbr] - V[centre], axis=1) <= rho
    miss = np.bincount(centre[~cov], minlength=n)
    full = (lens > 0) & (miss == 0) & (lens <= L)
    has = lens > 0
    return {"ring_n_neighbours": int(len(nbr)),
            "ring_n_covered": int(cov.sum()),
            "ring_n_in_rho": int(in_rho.sum()),
            "ring_n_in_M": int(in_m.sum()),
            "ring_n_vertices": int(has.sum()),
            "ring_n_full": int(full.sum()),
            "ring_n_too_long": int((lens > L).sum()),
            "ring_len_max": int(lens.max()) if n else 0,
            "ring_len_hist": np.bincount(lens[has]).tolist() if has.any() else [],
            "ring_coverage": float(cov.mean()) if len(nbr) else 0.0,
            "ring_full_coverage": float(full.sum() / max(has.sum(), 1))}


def build_targets(item: dict, res: int = 64, e_over_h: float = 1.0, k: int = 4, eps: float = 0.05,
                  feature_deg: float = 30.0, seed: int = 0):
    """Remesh, validate and compute all targets for one dataset item."""
    t0 = time.time()
    h = 2.0 / res
    e = e_over_h * h
    V0 = np.asarray(item["vertices"], dtype=np.float64)
    F0 = np.asarray(item["faces"], dtype=np.int64)
    V, F = remesh_feature_preserving(V0, F0, e, feature_deg=feature_deg)
    # Use the stored float32 positions: CAD vertices often lie exactly on voxel planes, and
    # rounding later could move them to the neighbouring voxel.
    V = V.astype(np.float32).astype(np.float64)
    t_remesh = time.time() - t0

    record = validate_remesh(V0, F0, V, F, h, seed=seed)
    t_val = time.time() - t0 - t_remesh
    record.update({"n_vertices": int(len(V)), "n_faces": int(len(F)), "n_faces_input": int(len(F0)),
                   "time_remesh_s": round(t_remesh, 3), "time_validate_s": round(t_val, 3)})
    if not record["ok"]:
        record["time_total_s"] = round(time.time() - t0, 3)
        return None, record

    t1 = time.time()
    normals = vertex_normals(V, F)
    flags = feature_flags(V, F, feature_deg=feature_deg)
    ring_ptr, ring_idx = one_rings(F, len(V))
    active = active_voxels(item["occupancy"], eps=eps)
    slots = slot_targets(V, active, res, k)

    vox = voxel_of(V, res)
    per_voxel = np.unique(np.ravel_multi_index(vox.T, (res,) * 3), return_counts=True)[1]
    elen = np.linalg.norm(V[F] - V[np.roll(F, 1, axis=1)], axis=2).ravel() / e
    record.update({
        "n_active": int(len(slots["active_idx"])),
        "n_overflow": slots["n_overflow"],
        "n_uncovered": slots["n_uncovered"],
        "max_per_voxel": int(per_voxel.max()),
        "per_voxel_hist": np.bincount(per_voxel).tolist(),
        "n_empty_rings": int((np.diff(ring_ptr) == 0).sum()),
        "flag_counts": np.bincount(flags, minlength=3).tolist(),
        "edge_len_rel": {q: float(v) for q, v in zip(("p05", "p50", "p95"),
                                                    np.percentile(elen, [5, 50, 95]))},
    })
    record.update(ring_coverage_stats(V, ring_ptr, ring_idx, e))
    record["time_targets_s"] = round(time.time() - t1, 3)
    record["time_total_s"] = round(time.time() - t0, 3)

    arrays = {"V": V.astype(np.float32), "F": F.astype(np.int32), "normals": normals.astype(np.float32),
              "flags": flags, "ring_ptr": ring_ptr, "ring_idx": ring_idx,
              "active_idx": slots["active_idx"], "slot_vid": slots["slot_vid"]}
    return arrays, record


def targets_dir(data_root: str, res: int = 64, e_over_h: float = 1.0) -> str:
    return os.path.join(data_root, f"targets_R{res}_e{float(e_over_h)}")


class TargetDataset:
    """OccupancyMeshDataset items merged with the per-shape target arrays."""

    def __init__(self, data_root: str, split: Optional[str] = "train", res: int = 64, e_over_h: float = 1.0,
                 verbose: bool = True, **kw):
        from dataset.loader import OccupancyMeshDataset

        kw.setdefault("order", 63)
        kw.setdefault("clip", False)
        self.base = OccupancyMeshDataset(data_root, None if split in (None, "all") else split, res=res, **kw)
        self.dir = targets_dir(data_root, res, e_over_h)
        n_all = len(self.base.ids)
        self.base.ids = [s for s in self.base.ids if os.path.exists(os.path.join(self.dir, s + ".npz"))]
        self.ids = self.base.ids
        self.n_skipped = n_all - len(self.ids)
        if verbose and self.n_skipped:
            print(f"TargetDataset({split}): {self.n_skipped} of {n_all} shapes have no targets, skipped")

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int) -> dict:
        item = self.base[i]
        with np.load(os.path.join(self.dir, self.ids[i] + ".npz")) as z:
            item.update({key: z[key] for key in z.files})
        return item

    def record(self, i: int) -> dict:
        with open(os.path.join(self.dir, "records", self.ids[i] + ".json")) as f:
            return json.load(f)
