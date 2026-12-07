"""
Exact Legendre volume moments of a closed triangle mesh (divergence theorem + exact
triangle quadrature), in NumPy and torch.
"""

from functools import lru_cache
from typing import Tuple

import numpy as np

from .legendre import legendre_antiderivative_table, legendre_table


@lru_cache(maxsize=None)
def triangle_quadrature(degree: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Collapsed Gauss-Legendre rule on the reference triangle, exact up to total degree `degree`.
    """
    q = (degree + 3) // 2
    g, gw = np.polynomial.legendre.leggauss(q)
    g = 0.5 * (g + 1.0)
    gw = 0.5 * gw
    u, v = np.meshgrid(g, g, indexing="ij")
    wu, wv = np.meshgrid(gw, gw, indexing="ij")
    s = u.ravel()
    t = ((1.0 - u) * v).ravel()
    w = (wu * wv * (1.0 - u)).ravel()
    return np.stack([s, t], axis=1), w


def legendre_volume_moments(
    vertices: np.ndarray,
    faces: np.ndarray,
    order: int,
    chunk_points: int = 1 << 12,
    dtype=np.float64,
) -> np.ndarray:
    """Legendre volume moments lambda[m, n, p] for 0 <= m, n, p <= order."""
    V = np.asarray(vertices, dtype=np.float64)
    tri = V[np.asarray(faces, dtype=np.int64)]
    a = tri[:, 0]
    e1 = tri[:, 1] - a
    e2 = tri[:, 2] - a
    wx = e1[:, 1] * e2[:, 2] - e1[:, 2] * e2[:, 1]
    keep = wx != 0.0
    a, e1, e2, wx = a[keep], e1[keep], e2[keep], wx[keep]

    O = order + 1
    st, w = triangle_quadrature(3 * order + 1)
    Q = w.shape[0]
    faces_per_chunk = max(1, chunk_points // Q)

    lam = np.zeros((O, O * O), dtype=np.float64)
    for f0 in range(0, a.shape[0], faces_per_chunk):
        sl = slice(f0, f0 + faces_per_chunk)
        pts = (a[sl, None, :]
               + st[None, :, 0:1] * e1[sl, None, :]
               + st[None, :, 1:2] * e2[sl, None, :]).reshape(-1, 3)
        wts = (wx[sl, None] * w[None, :]).reshape(-1)
        Qx = legendre_antiderivative_table(pts[:, 0], order) * wts[:, None]
        Py = legendre_table(pts[:, 1], order).astype(dtype, copy=False)
        Pz = legendre_table(pts[:, 2], order).astype(dtype, copy=False)
        YZ = (Py[:, :, None] * Pz[:, None, :]).reshape(-1, O * O)
        lam += Qx.T.astype(dtype, copy=False) @ YZ
    return lam.reshape(O, O, O)


def legendre_volume_moments_torch(
    vertices: np.ndarray,
    faces: np.ndarray,
    order: int,
    device: str = "cuda",
    dtype=None,
    chunk_points: int = 1 << 18,
) -> np.ndarray:
    """Same as `legendre_volume_moments` on a torch device (GPU servers)."""
    import torch

    dtype = dtype or torch.float64
    # Face geometry in float64 on the host (MPS has no float64), then moved to the device.
    tri = np.asarray(vertices, dtype=np.float64)[np.asarray(faces, dtype=np.int64)]
    a_np = tri[:, 0]
    e1_np = tri[:, 1] - a_np
    e2_np = tri[:, 2] - a_np
    wx_np = e1_np[:, 1] * e2_np[:, 2] - e1_np[:, 2] * e2_np[:, 1]
    keep = wx_np != 0.0
    a, e1, e2, wx = (torch.as_tensor(t[keep], device=device, dtype=dtype)
                     for t in (a_np, e1_np, e2_np, wx_np))
    with torch.no_grad():
        lam = _moments_from_faces_torch(a, e1, e2, wx, order, chunk_points)
    return lam.cpu().double().numpy()


def volume_moments_torch(vertices, faces, order: int, chunk_points: int = 1 << 16,
                         checkpoint: bool = True):
    """
    Differentiable Legendre volume moments: torch tensors in, (N+1)^3 tensor out, on the device
    and in the dtype of `vertices`.
    """
    tri = vertices[faces.long()]
    a = tri[:, 0]
    e1 = tri[:, 1] - a
    e2 = tri[:, 2] - a
    wx = e1[:, 1] * e2[:, 2] - e1[:, 2] * e2[:, 1]
    return _moments_from_faces_torch(a, e1, e2, wx, order, chunk_points, checkpoint)


def _moments_from_faces_torch(a, e1, e2, wx, order: int, chunk_points: int,
                              checkpoint: bool = False):
    """Lambda (O, O, O) from per-face corner a, edges e1, e2 and (e1 x e2)_x (torch)."""
    import torch
    from torch.utils.checkpoint import checkpoint as ckpt

    device, dtype = a.device, a.dtype
    O = order + 1
    st_np, w_np = triangle_quadrature(3 * order + 1)
    st = torch.as_tensor(st_np, device=device, dtype=dtype)
    w = torch.as_tensor(w_np, device=device, dtype=dtype)
    faces_per_chunk = max(1, chunk_points // w.shape[0])
    k = torch.arange(1, O, device=device, dtype=dtype)

    def leg(x, n_max):
        cols = [torch.ones_like(x), x]
        for j in range(1, n_max):
            cols.append(((2 * j + 1) * x * cols[j] - j * cols[j - 1]) / (j + 1))
        return torch.stack(cols[: n_max + 1], dim=1)

    def chunk(a, e1, e2, wx):
        pts = (a[:, None, :] + st[None, :, 0:1] * e1[:, None, :]
               + st[None, :, 1:2] * e2[:, None, :]).reshape(-1, 3)
        wts = (wx[:, None] * w[None, :]).reshape(-1)
        Px = leg(pts[:, 0], order + 1)
        Qx = torch.cat([(pts[:, 0] + 1)[:, None], (Px[:, 2:] - Px[:, :-2]) / (2 * k + 1)], dim=1)
        Py = leg(pts[:, 1], order)
        Pz = leg(pts[:, 2], order)
        YZ = (Py[:, :, None] * Pz[:, None, :]).reshape(-1, O * O)
        return (Qx * wts[:, None]).T @ YZ

    lam = torch.zeros((O, O * O), device=device, dtype=dtype)
    for f0 in range(0, a.shape[0], faces_per_chunk):
        sl = slice(f0, f0 + faces_per_chunk)
        args = (a[sl], e1[sl], e2[sl], wx[sl])
        if checkpoint and torch.is_grad_enabled() and a.requires_grad:
            lam = lam + ckpt(chunk, *args, use_reentrant=False)
        else:
            lam = lam + chunk(*args)
    return lam.reshape(O, O, O)


def box_legendre_moments(lo, hi, order: int) -> np.ndarray:
    """Closed form for an axis-aligned box: lambda = prod_axis (Q_k(hi) - Q_k(lo))."""
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    d = legendre_antiderivative_table(hi, order) - legendre_antiderivative_table(lo, order)
    return np.einsum("m,n,p->mnp", d[0], d[1], d[2])
