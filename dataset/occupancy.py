"""Occupancy grids rebuilt from a Legendre moment tensor."""

from typing import Optional

import numpy as np

from .legendre import legendre_antiderivative_table, legendre_norm_factors, legendre_table


def cell_average_matrix(order: int, res: int, lo: float = -1.0, hi: float = 1.0) -> np.ndarray:
    """K[i, m] = c_m / h * int_{t_i}^{t_{i+1}} P_m(x) dx, shape (res, order + 1)."""
    t = np.linspace(lo, hi, res + 1)
    h = (hi - lo) / res
    Q = legendre_antiderivative_table(t, order)
    return legendre_norm_factors(order)[None, :] * (Q[1:] - Q[:-1]) / h


def point_eval_matrix(order: int, x: np.ndarray) -> np.ndarray:
    """E[i, m] = c_m P_m(x_i): pointwise evaluation of f_N on a tensor grid."""
    return legendre_norm_factors(order)[None, :] * legendre_table(np.asarray(x), order)


def spectral_filter(order: int, kind: str = "none", alpha: float = 36.0, p: int = 8) -> np.ndarray:
    """Per-degree damping sigma_k (sigma_0 = 1 keeps the volume exact)."""
    k = np.arange(order + 1, dtype=np.float64)
    if kind == "none":
        return np.ones(order + 1)
    if kind == "lanczos":
        return np.sinc(k / (order + 1))
    if kind == "exp":
        return np.exp(-alpha * (k / max(order, 1)) ** p)
    raise ValueError(f"unknown filter {kind!r}")


def contract3(lam: np.ndarray, Kx: np.ndarray, Ky: np.ndarray, Kz: np.ndarray) -> np.ndarray:
    """out[i,j,k] = sum_{m,n,p} Kx[i,m] Ky[j,n] Kz[k,p] lam[m,n,p] (three mode products)."""
    out = np.tensordot(Kx, lam, axes=(1, 0))
    out = np.tensordot(out, Ky, axes=(1, 1))
    out = np.tensordot(out, Kz, axes=(1, 1))
    return out


def occupancy_from_moments(
    lam: np.ndarray,
    res: int = 32,
    order: Optional[int] = None,
    mode: str = "cell",
    filter_kind: str = "none",
    clip: bool = True,
) -> np.ndarray:
    """Rebuild an occupancy grid (res, res, res) from Legendre moments."""
    N = lam.shape[0] - 1 if order is None else order
    if N > lam.shape[0] - 1:
        raise ValueError(f"order {N} exceeds stored moment order {lam.shape[0] - 1}")
    lam = lam[: N + 1, : N + 1, : N + 1]
    sig = spectral_filter(N, filter_kind)
    if filter_kind != "none":
        lam = lam * sig[:, None, None] * sig[None, :, None] * sig[None, None, :]
    if mode == "cell":
        K = cell_average_matrix(N, res)
    elif mode == "point":
        h = 2.0 / res
        K = point_eval_matrix(N, -1.0 + h * (np.arange(res) + 0.5))
    else:
        raise ValueError(f"unknown mode {mode!r}")
    occ = contract3(lam, K, K, K)
    return np.clip(occ, 0.0, 1.0) if clip else occ


def occupancy_from_moments_torch(lam, res: int = 32, order: Optional[int] = None,
                                 mode: str = "cell", clip: bool = False):
    """Differentiable `occupancy_from_moments` (no filter) for a torch moment tensor."""
    import torch

    N = lam.shape[0] - 1 if order is None else order
    if N > lam.shape[0] - 1:
        raise ValueError(f"order {N} exceeds stored moment order {lam.shape[0] - 1}")
    if mode == "cell":
        K = cell_average_matrix(N, res)
    elif mode == "point":
        h = 2.0 / res
        K = point_eval_matrix(N, -1.0 + h * (np.arange(res) + 0.5))
    else:
        raise ValueError(f"unknown mode {mode!r}")
    K = torch.as_tensor(K, device=lam.device, dtype=lam.dtype)
    occ = lam[: N + 1, : N + 1, : N + 1]
    for _ in range(3):
        occ = torch.tensordot(occ, K, dims=([0], [1]))
    return occ.clamp(0.0, 1.0) if clip else occ


def truncation_error_sq(lam: np.ndarray, order: Optional[int] = None) -> float:
    """eps_N^2 = ||1_Omega - f_N||^2 from the moments alone (Parseval)."""
    N = lam.shape[0] - 1 if order is None else order
    if N > lam.shape[0] - 1:
        raise ValueError(f"order {N} exceeds stored moment order {lam.shape[0] - 1}")
    L = lam[: N + 1, : N + 1, : N + 1]
    c = legendre_norm_factors(N)
    w = c[:, None, None] * c[None, :, None] * c[None, None, :]
    return float(lam[0, 0, 0] - np.sum(w * L * L))


def voxel_rmse_bound(lam: np.ndarray, order: Optional[int] = None) -> float:
    """Upper bound eps_N / (2 sqrt 2) on the RMS voxel error of the unclipped cell occupancy."""
    return float(np.sqrt(max(truncation_error_sq(lam, order), 0.0) / 8.0))
