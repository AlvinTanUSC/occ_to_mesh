"""
Ray-column integration over a closed mesh: reference voxel occupancy fractions and fast
approximate Legendre moments.
"""

from typing import Dict, Iterator, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse

from .legendre import legendre_antiderivative_table, legendre_table

_JITTER = (0.01379, 0.02917)


def ray_coords(n_rays: int, lo: float = -1.0, hi: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    d = (hi - lo) / n_rays
    r = np.arange(n_rays) + 0.5
    return lo + (r + _JITTER[0]) * d, lo + (r + _JITTER[1]) * d


def iter_ray_hits(
    vertices: np.ndarray,
    faces: np.ndarray,
    n_rays: int,
    lo: float = -1.0,
    hi: float = 1.0,
    max_candidates: int = 1 << 23,
) -> Iterator[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Intersect the n_rays x n_rays grid of +z rays with all triangles."""
    V = np.asarray(vertices, dtype=np.float64)
    tri = V[np.asarray(faces, dtype=np.int64)]
    A, B, C = tri[:, 0], tri[:, 1], tri[:, 2]
    cz = (B[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (B[:, 1] - A[:, 1]) * (C[:, 0] - A[:, 0])
    keep = cz != 0.0
    A, B, C, cz = A[keep], B[keep], C[keep], cz[keep]

    d = (hi - lo) / n_rays
    jx, jy = _JITTER

    def ray_range(cmin, cmax, j):
        r0 = np.ceil((cmin - lo) / d - 0.5 - j).astype(np.int64)
        r1 = np.floor((cmax - lo) / d - 0.5 - j).astype(np.int64)
        return np.clip(r0, 0, n_rays - 1), np.clip(r1, -1, n_rays - 1)

    xs = np.stack([A[:, 0], B[:, 0], C[:, 0]], 1)
    ys = np.stack([A[:, 1], B[:, 1], C[:, 1]], 1)
    ix0, ix1 = ray_range(xs.min(1), xs.max(1), jx)
    iy0, iy1 = ray_range(ys.min(1), ys.max(1), jy)
    ny = np.maximum(iy1 - iy0 + 1, 0)
    cnt = np.maximum(ix1 - ix0 + 1, 0) * ny

    csum = np.cumsum(cnt)
    start, F = 0, cnt.shape[0]
    while start < F:
        base = csum[start - 1] if start > 0 else 0
        stop = max(int(np.searchsorted(csum, base + max_candidates, side="right")), start + 1)
        idx = np.arange(start, stop)
        start = stop
        c = cnt[idx]
        tot = int(c.sum())
        if tot == 0:
            continue
        t_id = np.repeat(idx, c)
        local = np.arange(tot) - np.repeat(np.cumsum(c) - c, c)
        rx = ix0[t_id] + local // ny[t_id]
        ry = iy0[t_id] + local % ny[t_id]
        px = lo + (rx + 0.5 + jx) * d
        py = lo + (ry + 0.5 + jy) * d

        a, b, cc, area = A[t_id], B[t_id], C[t_id], cz[t_id]
        l0 = ((b[:, 0] - px) * (cc[:, 1] - py) - (b[:, 1] - py) * (cc[:, 0] - px)) / area
        l1 = ((cc[:, 0] - px) * (a[:, 1] - py) - (cc[:, 1] - py) * (a[:, 0] - px)) / area
        l2 = 1.0 - l0 - l1
        hit = (l0 >= 0) & (l1 >= 0) & (l2 >= 0)
        if not hit.any():
            continue
        zh = l0[hit] * a[hit, 2] + l1[hit] * b[hit, 2] + l2[hit] * cc[hit, 2]
        yield rx[hit], ry[hit], zh, -np.sign(area[hit])


def occupancy_fraction(
    vertices: np.ndarray,
    faces: np.ndarray,
    res: int = 32,
    supersample: int = 16,
    lo: float = -1.0,
    hi: float = 1.0,
) -> np.ndarray:
    """Voxel occupancy fractions, shape (res, res, res), occ[i, j, k] <-> (x, y, z)."""
    acc = _OccupancyAccumulator(res, supersample, lo, hi)
    for hits in iter_ray_hits(vertices, faces, res * supersample, lo, hi):
        acc.add(*hits)
    return acc.result()


def overlap_volume(
    vertices: np.ndarray,
    faces: np.ndarray,
    n_rays: int = 1024,
    lo: float = -1.0,
    hi: float = 1.0,
) -> float:
    """Volume where the signed crossing count exceeds 1, i.e. covered by more than one shell."""
    parts = list(iter_ray_hits(vertices, faces, n_rays, lo, hi))
    if not parts:
        return 0.0
    rx, ry, zh, sgn = (np.concatenate(p) for p in zip(*parts))
    ray = rx * n_rays + ry
    order = np.lexsort((sgn, zh, ray))
    ray, zh, sgn = ray[order], zh[order], sgn[order]
    c = np.cumsum(sgn)
    first = np.r_[True, ray[1:] != ray[:-1]]
    start = np.maximum.accumulate(np.where(first, np.arange(ray.size), 0))
    count = c - c[start] + sgn[start]
    same = ~first[1:]
    excess = np.maximum(count[:-1][same] - 1, 0)
    d = (hi - lo) / n_rays
    return float((excess * (zh[1:] - zh[:-1])[same]).sum() * d * d)


def ray_integrate(
    vertices: np.ndarray,
    faces: np.ndarray,
    n_rays: int = 512,
    resolutions: Sequence[int] = (16, 32, 64),
    order: Optional[int] = None,
) -> Tuple[Dict[int, np.ndarray], Optional[np.ndarray]]:
    """One pass of +z rays returning reference occupancy fractions and Legendre moments."""
    accs = {}
    for R in resolutions:
        if n_rays % R:
            raise ValueError(f"n_rays={n_rays} not divisible by resolution {R}")
        accs[R] = _OccupancyAccumulator(R, n_rays // R, -1.0, 1.0)
    G = None if order is None else np.zeros((n_rays * n_rays, order + 1))
    for rx, ry, zh, sgn in iter_ray_hits(vertices, faces, n_rays):
        for acc in accs.values():
            acc.add(rx, ry, zh, sgn)
        if G is not None:
            Qz = legendre_antiderivative_table(zh, order) * (-sgn)[:, None]
            S = sparse.csr_matrix((np.ones(zh.size), (rx * n_rays + ry, np.arange(zh.size))),
                                  shape=(n_rays * n_rays, zh.size))
            G += S @ Qz
    occ = {R: acc.result() for R, acc in accs.items()}
    if G is None:
        return occ, None
    xr, yr = ray_coords(n_rays)
    d = 2.0 / n_rays
    Px = legendre_table(xr, order) * d
    Py = legendre_table(yr, order) * d
    G = G.reshape(n_rays, n_rays, order + 1)
    lam = np.einsum("xm,xyp->myp", Px, G, optimize=True)
    lam = np.einsum("yn,myp->mnp", Py, lam, optimize=True)
    return occ, lam


def occupancy_and_moments_rays(
    vertices: np.ndarray,
    faces: np.ndarray,
    res: int,
    order: int,
    supersample: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Single-resolution convenience wrapper around `ray_integrate`."""
    occ, lam = ray_integrate(vertices, faces, res * supersample, (res,), order)
    return occ[res], lam


class _OccupancyAccumulator:
    def __init__(self, res: int, supersample: int, lo: float, hi: float):
        self.res, self.s, self.lo = res, supersample, lo
        self.h = (hi - lo) / res
        n_cols = res * res
        self.partial = np.zeros(n_cols * res)
        self.diff = np.zeros(n_cols * (res + 1))

    def add(self, rx, ry, zh, sgn):
        res, s, h = self.res, self.s, self.h
        col = (rx // s) * res + (ry // s)
        u = (zh - self.lo) / h
        kh = np.floor(u).astype(np.int64)
        inside = (kh >= 0) & (kh < res)
        self.partial += np.bincount(col[inside] * res + kh[inside],
                                    weights=sgn[inside] * h * (kh[inside] + 1 - u[inside]),
                                    minlength=self.partial.size)
        valid = kh < res
        kfull = np.clip(kh + 1, 0, res)
        self.diff += np.bincount(col[valid] * (res + 1) + kfull[valid],
                                 weights=sgn[valid] * h, minlength=self.diff.size)

    def result(self) -> np.ndarray:
        res, s, h = self.res, self.s, self.h
        full = np.cumsum(self.diff.reshape(res * res, res + 1), axis=1)[:, :res]
        length = self.partial.reshape(res * res, res) + full
        return (length / (s * s * h)).reshape(res, res, res)
