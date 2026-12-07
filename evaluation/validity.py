"""Mesh validity: watertightness, orientation, components and self-intersections."""

from typing import Dict

import numpy as np
import trimesh


def _candidate_pairs(tri: np.ndarray, max_pairs: int = 50_000_000) -> np.ndarray:
    lo, hi = tri.min(axis=1), tri.max(axis=1)
    ext = (hi - lo).max(axis=1)
    cell = max(2.0 * float(np.median(ext)), 1e-12)
    c0 = np.floor(lo / cell).astype(np.int64)
    c1 = np.floor(hi / cell).astype(np.int64)
    span = c1 - c0 + 1
    cnt = span.prod(axis=1)
    t_id = np.repeat(np.arange(len(tri)), cnt)
    local = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    sy, sz = span[t_id, 1], span[t_id, 2]
    cx = c0[t_id, 0] + local // (sy * sz)
    cy = c0[t_id, 1] + (local // sz) % sy
    cz = c0[t_id, 2] + local % sz
    cmin = np.array([cx.min(), cy.min(), cz.min()])
    dims = np.array([cx.max(), cy.max(), cz.max()]) - cmin + 1
    key = ((cx - cmin[0]) * dims[1] + (cy - cmin[1])) * dims[2] + (cz - cmin[2])
    order = np.argsort(key, kind="stable")
    key, t_id = key[order], t_id[order]

    pairs = []
    n_total = 0
    k = 1
    while True:
        same = key[:-k] == key[k:]
        if not same.any():
            break
        a, b = t_id[:-k][same], t_id[k:][same]
        pairs.append(np.stack([np.minimum(a, b), np.maximum(a, b)], axis=1))
        n_total += len(a)
        if n_total > max_pairs:
            raise MemoryError("too many candidate pairs; mesh triangles too uneven")
        k += 1
    if not pairs:
        return np.zeros((0, 2), dtype=np.int64)
    p = np.concatenate(pairs)
    p = np.unique(p[:, 0] * len(tri) + p[:, 1])
    p = np.stack([p // len(tri), p % len(tri)], axis=1)
    overlap = np.all((lo[p[:, 0]] <= hi[p[:, 1]]) & (lo[p[:, 1]] <= hi[p[:, 0]]), axis=1)
    return p[overlap]


def _segments_hit_triangles(p0, p1, v0, v1, v2, eps=1e-10) -> np.ndarray:
    d = p1 - p0
    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(d, e2)
    a = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(a) > eps * (np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1) *
                            np.linalg.norm(d, axis=1) + 1e-300)
    f = np.where(ok, 1.0 / np.where(ok, a, 1.0), 0.0)
    s = p0 - v0
    u = f * np.einsum("ij,ij->i", s, h)
    q = np.cross(s, e1)
    v = f * np.einsum("ij,ij->i", d, q)
    t = f * np.einsum("ij,ij->i", e2, q)
    tol = 1e-9
    return ok & (u > tol) & (v > tol) & (u + v < 1 - tol) & (t > tol) & (t < 1 - tol)


def self_intersecting_faces(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Boolean mask (F,) of faces involved in at least one self-intersection."""
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    mask = np.zeros(len(F), dtype=bool)
    if len(F) < 2:
        return mask
    tri = V[F]
    pairs = _candidate_pairs(tri)
    if len(pairs) == 0:
        return mask
    shared = (F[pairs[:, 0]][:, :, None] == F[pairs[:, 1]][:, None, :]).any(axis=(1, 2))
    pairs = pairs[~shared]
    for s in range(0, len(pairs), 1_000_000):
        p = pairs[s: s + 1_000_000]
        A, B = tri[p[:, 0]], tri[p[:, 1]]
        hit = np.zeros(len(p), dtype=bool)
        for X, Y in ((A, B), (B, A)):
            for i in range(3):
                hit |= _segments_hit_triangles(X[:, i], X[:, (i + 1) % 3], Y[:, 0], Y[:, 1], Y[:, 2])
        mask[p[hit, 0]] = True
        mask[p[hit, 1]] = True
    return mask


def validity_metrics(vertices: np.ndarray, faces: np.ndarray, merge: bool = False) -> Dict[str, float]:
    """Watertightness, orientation, components, self-intersection fraction, sizes."""
    if len(faces) == 0:
        return {"watertight": 0.0, "winding_consistent": 0.0, "n_components": 0,
                "self_intersect_frac": 0.0, "n_faces": 0, "n_vertices": 0}
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    if merge:
        mesh.merge_vertices()
    si = self_intersecting_faces(mesh.vertices, mesh.faces)
    return {
        "watertight": float(mesh.is_watertight),
        "winding_consistent": float(mesh.is_winding_consistent),
        "n_components": int(mesh.body_count),
        "self_intersect_frac": float(si.mean()),
        "n_faces": int(len(mesh.faces)),
        "n_vertices": int(len(mesh.vertices)),
    }
